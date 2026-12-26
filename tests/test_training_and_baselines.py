"""End-to-end integration tests for training, baselines, evaluation harness, and reporting."""

from __future__ import annotations

import copy
import functools
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

from open_jev.baselines import OllamaEvalSummary, OllamaExampleResult
from open_jev.data import (
    DatasetConfig,
    DecisionDataset,
    collate_decision_batch,
    flatten_bundles,
    generate_splits,
)
from open_jev.eval import (
    DEFAULT_HYBRID_THRESHOLDS,
    RESULTS_END_MARKER,
    RESULTS_START_MARKER,
    SplitEvalRecord,
    aggregate_eval_rows,
    append_jsonl,
    build_reports,
    evaluate_bayes_oracle_on_splits,
    evaluate_bow_on_splits,
    evaluate_hybrid_escalation_frontier,
    evaluate_model_on_splits,
    evaluate_option_permutation_stress,
    load_all_results,
    load_jsonl,
    predict_model_probs,
    render_results_markdown,
    update_readme_tables,
)
from open_jev.model import (
    NaiveConcatDecisionModel,
    OpenJevConfig,
    OpenJevServingEngine,
    OpenJevTransformer,
)
from open_jev.schemas import BundledState, SplitName
from open_jev.tokenizer import DecisionTokenizer
from open_jev.training import TrainConfig, TrainMethod, train_decision_model


def _build_tiny_fixture() -> tuple[
    dict[SplitName, list[BundledState]],
    DecisionTokenizer,
    OpenJevConfig,
]:
    torch.set_num_threads(4)
    ds_cfg = DatasetConfig(
        seed=42,
        n_train_states=18,
        n_val_states=8,
        n_test_id_states=8,
        n_test_ambiguous_states=8,
        n_test_ood_states=6,
        queries_per_state=3,
    )
    splits = generate_splits(ds_cfg)

    corpus: list[str] = []
    for ex in flatten_bundles(splits["train"]):
        corpus.append(ex.state_text)
        corpus.append(ex.query.prompt)
        corpus.extend(ex.query.option_texts())

    tokenizer = DecisionTokenizer.fit(corpus, max_vocab_size=1024, min_freq=1)
    model_cfg = OpenJevConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        n_state_layers=1,
        n_branch_layers=1,
        n_set_layers=1,
        ffn_mult=2,
        dropout=0.0,
        max_seq_len=256,
        pad_id=tokenizer.pad_id,
    )
    return splits, tokenizer, model_cfg


def _make_loader(
    bundles: list[BundledState],
    tokenizer: DecisionTokenizer,
    *,
    batch_size: int = 16,
    shuffle: bool = False,
) -> DataLoader[Any]:
    examples = flatten_bundles(bundles)
    ds = DecisionDataset(examples, tokenizer, pre_encode=True)
    collate_fn = functools.partial(collate_decision_batch, pad_id=tokenizer.pad_id)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)


def _assert_finite_parameters(model: torch.nn.Module) -> None:
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), f"Non-finite parameter detected: {name}"


def _assert_valid_eval_records(
    records: list[SplitEvalRecord],
    *,
    expected_method: str,
    expected_params: int,
) -> None:
    assert [r.split for r in records] == ["test_id", "test_ambiguous", "test_ood"]
    for rec in records:
        assert rec.method == expected_method
        assert rec.params == expected_params
        m = rec.metrics
        assert m.n_samples > 0
        assert 0.0 <= m.accuracy <= 1.0
        assert 0.0 <= m.ece <= 1.0
        assert math.isfinite(m.brier_score)
        assert m.brier_score >= 0.0
        assert math.isfinite(m.nll)
        assert m.nll >= 0.0
        assert math.isfinite(m.aurc)
        assert 0.0 <= m.aurc <= 1.0
        assert m.excess_brier_vs_bayes is not None
        assert m.excess_brier_vs_bayes >= -1e-9
        assert m.kl_to_bayes is not None
        assert m.kl_to_bayes >= -1e-9

        for ci in (rec.accuracy_ci, rec.brier_ci, rec.ece_ci):
            point, lo, hi = ci
            assert math.isfinite(point)
            assert math.isfinite(lo)
            assert math.isfinite(hi)
            assert lo <= hi + 1e-12

        assert len(rec.reliability_bins) == 10
        assert sum(int(b["count"]) for b in rec.reliability_bins) == m.n_samples
        assert rec.by_primitive
        assert rec.by_regime
        assert sum(int(v["n"]) for v in rec.by_primitive.values()) == m.n_samples
        assert sum(int(v["n"]) for v in rec.by_regime.values()) == m.n_samples
        for group_map in (rec.by_primitive, rec.by_regime):
            for key, stats in group_map.items():
                assert key
                assert set(stats.keys()) == {"n", "accuracy", "brier_score", "ece", "nll"}
                assert stats["n"] > 0.0
                for val in stats.values():
                    assert math.isfinite(val)


def test_open_jev_full_training_pipeline_and_eval(tmp_path: Path) -> None:
    """Verify SFT -> TempScale -> Binary-GRPO -> RLCD-Brier/Log/Hybrid train cleanly and eval."""
    splits, tokenizer, model_cfg = _build_tiny_fixture()
    train_loader = _make_loader(splits["train"], tokenizer, batch_size=16, shuffle=False)
    val_loader = _make_loader(splits["val"], tokenizer, batch_size=16, shuffle=False)
    log_path = tmp_path / "training_history.jsonl"

    torch.manual_seed(42)
    sft_model = OpenJevTransformer(model_cfg)
    sft_res = train_decision_model(
        sft_model,
        train_loader,
        val_loader,
        TrainConfig(
            method="sft",
            seed=42,
            epochs=2,
            batch_size=16,
            lr=3e-3,
            num_threads=4,
        ),
        checkpoint_path=tmp_path / "sft.pt",
        log_path=log_path,
    )
    assert sft_res.epochs_run == 2
    assert math.isfinite(sft_res.best_val_brier)
    assert math.isfinite(sft_res.best_val_ece)
    assert (tmp_path / "sft.pt").exists()
    _assert_finite_parameters(sft_model)

    sft_records = evaluate_model_on_splits(
        sft_model,
        tokenizer,
        splits,
        method="sft",
        seed=42,
        temperature=sft_res.temperature,
        batch_size=16,
    )
    _assert_valid_eval_records(
        sft_records,
        expected_method="sft",
        expected_params=sft_model.count_parameters(),
    )

    # Temperature scaling on SFT model without mutating weights.
    temp_res = train_decision_model(
        sft_model,
        train_loader,
        val_loader,
        TrainConfig(method="temp_scaled", seed=42, num_threads=4),
        log_path=log_path,
    )
    assert 0.1 <= temp_res.temperature <= 10.0
    temp_records = evaluate_model_on_splits(
        sft_model,
        tokenizer,
        splits,
        method="temp_scaled",
        seed=42,
        temperature=temp_res.temperature,
        batch_size=16,
    )
    _assert_valid_eval_records(
        temp_records,
        expected_method="temp_scaled",
        expected_params=sft_model.count_parameters(),
    )

    # RL post-training methods initialized from the SFT checkpoint.
    rl_methods: tuple[TrainMethod, ...] = (
        "binary_grpo",
        "rlcd_brier",
        "rlcd_log",
        "rlcd_hybrid",
    )
    for rl_method in rl_methods:
        rl_model = copy.deepcopy(sft_model)
        rl_res = train_decision_model(
            rl_model,
            train_loader,
            val_loader,
            TrainConfig(
                method=rl_method,
                seed=42,
                rl_epochs=1,
                batch_size=16,
                rl_lr=1e-3,
                group_size=4,
                kl_beta=0.04,
                num_threads=4,
            ),
            ref_model=sft_model,
            log_path=log_path,
        )
        assert rl_res.epochs_run == 1
        assert math.isfinite(rl_res.best_val_brier)
        assert math.isfinite(rl_res.best_val_ece)
        _assert_finite_parameters(rl_model)

        rl_records = evaluate_model_on_splits(
            rl_model,
            tokenizer,
            splits,
            method=rl_method,
            seed=42,
            temperature=1.0,
            batch_size=16,
        )
        _assert_valid_eval_records(
            rl_records,
            expected_method=rl_method,
            expected_params=rl_model.count_parameters(),
        )

    logged_history = load_jsonl(log_path)
    assert len(logged_history) == 2 + 1 + 4


def test_naive_concat_and_permutation_stress() -> None:
    """Confirm Open-Jev is permutation-invariant while NaiveConcat exhibits option-order drift."""
    splits, tokenizer, model_cfg = _build_tiny_fixture()
    train_loader = _make_loader(splits["train"], tokenizer, batch_size=16, shuffle=False)
    val_loader = _make_loader(splits["val"], tokenizer, batch_size=16, shuffle=False)

    torch.manual_seed(7)
    open_jev = OpenJevTransformer(model_cfg)
    train_decision_model(
        open_jev,
        train_loader,
        val_loader,
        TrainConfig(method="sft", seed=7, epochs=1, batch_size=16, lr=3e-3, num_threads=4),
    )

    torch.manual_seed(7)
    naive_concat = NaiveConcatDecisionModel(model_cfg, opt_token_id=tokenizer.opt_id)
    naive_res = train_decision_model(
        naive_concat,
        train_loader,
        val_loader,
        TrainConfig(
            method="naive_concat_sft",
            seed=7,
            epochs=1,
            batch_size=16,
            lr=3e-3,
            num_threads=4,
        ),
    )
    assert math.isfinite(naive_res.best_val_brier)
    _assert_finite_parameters(naive_concat)

    naive_eval = evaluate_model_on_splits(
        naive_concat,
        tokenizer,
        splits,
        method="naive_concat_sft",
        seed=7,
        batch_size=16,
    )
    _assert_valid_eval_records(
        naive_eval,
        expected_method="naive_concat_sft",
        expected_params=naive_concat.count_parameters(),
    )

    stress_examples = flatten_bundles(splits["test_id"]) + flatten_bundles(splits["test_ambiguous"])
    open_jev_stress = evaluate_option_permutation_stress(
        open_jev,
        tokenizer,
        stress_examples,
        method="sft",
        seed=42,
        max_examples=20,
        n_shuffles=4,
    )
    naive_stress = evaluate_option_permutation_stress(
        naive_concat,
        tokenizer,
        stress_examples,
        method="naive_concat_sft",
        seed=42,
        max_examples=20,
        n_shuffles=4,
    )

    assert open_jev_stress.n_examples > 0
    assert open_jev_stress.order_flip_rate == 0.0
    assert open_jev_stress.max_prob_drift < 1e-5
    assert open_jev_stress.mean_prob_drift < 1e-5

    assert naive_stress.n_examples == open_jev_stress.n_examples
    assert naive_stress.max_prob_drift > 1e-4
    assert naive_stress.mean_prob_drift > 0.0


def test_bow_and_bayes_oracle_evaluators() -> None:
    """Verify TF-IDF BoW baseline and Bayes-optimal theoretical ceiling evaluators."""
    splits, _, _ = _build_tiny_fixture()

    bow_records = evaluate_bow_on_splits(splits, seed=42)
    _assert_valid_eval_records(bow_records, expected_method="bow_tfidf", expected_params=0)

    oracle_records = evaluate_bayes_oracle_on_splits(splits)
    _assert_valid_eval_records(oracle_records, expected_method="bayes_oracle", expected_params=0)
    for rec in oracle_records:
        assert rec.metrics.excess_brier_vs_bayes == pytest.approx(0.0, abs=1e-9)
        assert rec.metrics.kl_to_bayes == pytest.approx(0.0, abs=1e-9)


def test_reports_empty_partial_and_populated_with_readme(tmp_path: Path) -> None:
    """Verify report loading, aggregation, Markdown rendering, and README table updates."""
    # 1. Empty / missing directory
    empty_dir = tmp_path / "empty_results"
    loaded_empty = load_all_results(empty_dir)
    assert loaded_empty["eval_rows"] == []
    assert loaded_empty["permutation_stress"] == []
    assert loaded_empty["parallel_bench"] == []
    assert loaded_empty["training_history"] == []
    assert loaded_empty["ollama_eval"] is None

    empty_md = render_results_markdown(empty_dir)
    assert empty_md.count("Not yet run") == 7
    empty_report_path = build_reports(empty_dir)
    assert empty_report_path.exists()

    # 2. Partial directory (only test_id split present + trailing corrupted JSONL line)
    splits, tokenizer, model_cfg = _build_tiny_fixture()
    partial_dir = tmp_path / "partial_results"
    oracle_id = evaluate_bayes_oracle_on_splits(splits, eval_splits=("test_id",))
    append_jsonl(partial_dir / "eval_rows.jsonl", oracle_id)
    with (partial_dir / "eval_rows.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("{corrupted_partial_line\n")

    partial_md = render_results_markdown(partial_dir)
    assert "Bayes Oracle (Ceiling)" in partial_md
    assert "Partial run note" in partial_md
    assert "`test_ambiguous`" in partial_md
    assert partial_md.count("Not yet run") == 5

    # 3. Populated directory with multi-seed eval rows, stress test, parallel bench, and Ollama
    pop_dir = tmp_path / "populated_results"
    oracle_all = evaluate_bayes_oracle_on_splits(splits)
    bow_seed_1 = evaluate_bow_on_splits(splits, seed=42)
    bow_seed_2 = evaluate_bow_on_splits(splits, seed=43)
    append_jsonl(pop_dir / "eval_rows.jsonl", [*oracle_all, *bow_seed_1, *bow_seed_2])
    # Re-append bow_seed_2 to confirm deduplication by (method, split, seed).
    append_jsonl(pop_dir / "eval_rows.jsonl", bow_seed_2)

    agg = aggregate_eval_rows(load_jsonl(pop_dir / "eval_rows.jsonl"))
    bow_id_agg = [r for r in agg if r["method"] == "bow_tfidf" and r["split"] == "test_id"]
    assert len(bow_id_agg) == 1
    assert bow_id_agg[0]["n_seeds"] == 2

    torch.manual_seed(11)
    model = OpenJevTransformer(model_cfg)
    stress_examples = flatten_bundles(splits["test_id"])
    stress_rec = evaluate_option_permutation_stress(
        model,
        tokenizer,
        stress_examples,
        method="sft",
        seed=42,
        max_examples=8,
        n_shuffles=2,
    )
    append_jsonl(pop_dir / "permutation_stress.jsonl", [stress_rec])

    engine = OpenJevServingEngine(model, tokenizer, temperature=1.0, device="cpu")
    parallel_rows = engine.benchmark_parallel_vs_sequential(
        splits["test_id"][:2],
        ks=(1, 2),
        repeat=1,
    )
    (pop_dir / "parallel_bench.json").write_text(
        json.dumps(parallel_rows, indent=2),
        encoding="utf-8",
    )

    sample_examples = flatten_bundles(splits["test_id"])[:3]
    ollama_summary = OllamaEvalSummary(
        model="llama3.2:latest",
        base_url="http://127.0.0.1:11434",
        num_examples=len(sample_examples),
        accuracy=2.0 / 3.0,
        parse_failures=0,
        parse_failure_rate=0.0,
        total_decode_tokens=72,
        mean_decode_tokens=24.0,
        mean_prompt_tokens=140.0,
        mean_latency_ms=420.5,
        p50_latency_ms=410.0,
        p95_latency_ms=465.0,
        rows=[
            OllamaExampleResult(
                example_id=ex.example_id,
                query_type=ex.query.query_type,
                regime=ex.regime,
                label=ex.label,
                true_probs=list(ex.true_probs),
                predicted_index=ex.label,
                probs=list(ex.true_probs),
                confidence=max(ex.true_probs),
                parse_failed=False,
                decode_tokens=24,
                prompt_tokens=140,
                latency_ms=420.5,
                raw_response='{"selected_index": 0, "confidence": 0.8}',
            )
            for ex in sample_examples
        ],
    )
    (pop_dir / "ollama_eval.json").write_text(
        ollama_summary.model_dump_json(indent=2),
        encoding="utf-8",
    )

    hybrid_points = evaluate_hybrid_escalation_frontier(
        [list(ex.true_probs) for ex in sample_examples],
        [ex.label for ex in sample_examples],
        method="rlcd_brier",
        seed=42,
        thresholds=(0.70, 0.90),
        s1_latency_ms=10.0,
        s2_accuracy_ollama=2.0 / 3.0,
        s2_decode_tokens=24.0,
        s2_latency_ms=420.5,
    )
    (pop_dir / "hybrid_escalation.json").write_text(
        json.dumps([p.model_dump(mode="json") for p in hybrid_points], indent=2),
        encoding="utf-8",
    )

    readme_path = tmp_path / "README.md"
    readme_text = (
        f"# Open-Jev\n\nIntro text.\n\n{RESULTS_START_MARKER}\n__OLD_PLACEHOLDER__\n"
        f"{RESULTS_END_MARKER}\n\nFooter.\n"
    )
    readme_path.write_text(readme_text, encoding="utf-8")

    results_md_path = build_reports(pop_dir, readme_path=readme_path)
    assert results_md_path.exists()
    rendered = results_md_path.read_text(encoding="utf-8")
    assert "Not yet run" not in rendered
    assert "### 1. Main ID / Ambiguous / OOD Comparison" in rendered
    assert "### 2. Calibration & Selective Escalation" in rendered
    assert "### 3. Option-Order Permutation Stress Test" in rendered
    assert "### 4. Parallel-K vs Sequential-K Prefill Inference Benchmark" in rendered
    assert "### 5. Per-Regime & Per-Primitive Breakdown" in rendered
    assert "### 6. System-1 -> System-2 Hybrid Escalation Pareto Frontier" in rendered
    assert "### 7. Local Ollama Autoregressive JSON Baseline" in rendered
    assert "llama3.2:latest" in rendered
    assert "+/-" in rendered

    readme_updated = readme_path.read_text(encoding="utf-8")
    assert "Intro text." in readme_updated
    assert "Footer." in readme_updated
    assert "__OLD_PLACEHOLDER__" not in readme_updated
    assert "Bayes Oracle (Ceiling)" in readme_updated
    assert "llama3.2:latest" in readme_updated

    # Missing markers and missing file return False safely.
    no_markers = tmp_path / "README_NO_MARKERS.md"
    no_markers.write_text("# No markers here\n", encoding="utf-8")
    assert update_readme_tables(no_markers, pop_dir) is False
    assert update_readme_tables(tmp_path / "missing_readme.md", pop_dir) is False


def test_sft_warmup_scheduler_and_fallback() -> None:
    """Verify LinearLR->CosineAnnealingLR warmup works on SFT and warmup_epochs=0 falls back."""
    splits, tokenizer, model_cfg = _build_tiny_fixture()
    train_loader = _make_loader(splits["train"], tokenizer, batch_size=16, shuffle=False)
    val_loader = _make_loader(splits["val"], tokenizer, batch_size=16, shuffle=False)

    torch.manual_seed(101)
    warmup_model = OpenJevTransformer(model_cfg)
    warmup_res = train_decision_model(
        warmup_model,
        train_loader,
        val_loader,
        TrainConfig(
            method="sft",
            seed=101,
            epochs=4,
            warmup_epochs=2,
            batch_size=16,
            lr=3e-3,
            num_threads=4,
        ),
    )
    assert warmup_res.epochs_run == 4
    assert len(warmup_res.history) == 4
    assert math.isfinite(warmup_res.best_val_brier)
    assert math.isfinite(warmup_res.best_val_ece)
    assert math.isfinite(warmup_res.best_val_accuracy)
    for row in warmup_res.history:
        for val in row.values():
            assert math.isfinite(val)
    _assert_finite_parameters(warmup_model)

    torch.manual_seed(101)
    fallback_model = OpenJevTransformer(model_cfg)
    fallback_res = train_decision_model(
        fallback_model,
        train_loader,
        val_loader,
        TrainConfig(
            method="sft",
            seed=101,
            epochs=4,
            warmup_epochs=0,
            batch_size=16,
            lr=3e-3,
            num_threads=4,
        ),
    )
    assert fallback_res.epochs_run == 4
    assert len(fallback_res.history) == 4
    assert math.isfinite(fallback_res.best_val_brier)
    assert math.isfinite(fallback_res.best_val_ece)
    _assert_finite_parameters(fallback_model)


def test_eval_group_breakdowns_and_hybrid_frontier() -> None:
    """Verify group breakdowns, reliability bins, predict_model_probs, and hybrid frontier."""
    splits, tokenizer, model_cfg = _build_tiny_fixture()
    torch.manual_seed(5)
    model = OpenJevTransformer(model_cfg)

    oracle_records = evaluate_bayes_oracle_on_splits(splits)
    bow_records = evaluate_bow_on_splits(splits, seed=42)
    model_records = evaluate_model_on_splits(
        model, tokenizer, splits, method="sft", seed=5, batch_size=16
    )

    for rec_group in (oracle_records, bow_records, model_records):
        for rec in rec_group:
            assert len(rec.reliability_bins) == 10
            assert [b["bin_idx"] for b in rec.reliability_bins] == list(range(10))
            assert sum(int(b["count"]) for b in rec.reliability_bins) == rec.metrics.n_samples
            for prim in ("noul", "choice", "score"):
                if prim in rec.by_primitive:
                    assert rec.by_primitive[prim]["n"] > 0.0
            for regime in ("clean", "compositional", "ambiguous", "ood"):
                if regime in rec.by_regime:
                    assert rec.by_regime[regime]["n"] > 0.0

    # Verify public predict_model_probs export returns normalized distributions.
    test_examples = flatten_bundles(splits["test_id"])
    probs = predict_model_probs(model, tokenizer, test_examples, temperature=1.0, batch_size=16)
    labels = [ex.label for ex in test_examples]
    assert len(probs) == len(test_examples)
    for row in probs:
        assert math.isclose(sum(row), 1.0, rel_tol=1e-5, abs_tol=1e-5)

    # Synthetic calibrated probability rows for deterministic monotonicity & edge checks.
    det_probs = [
        [0.98, 0.02],  # conf 0.98, correct (label=0)
        [0.82, 0.18],  # conf 0.82, wrong   (label=1)
        [0.72, 0.28],  # conf 0.72, correct (label=0)
        [0.55, 0.45],  # conf 0.55, wrong   (label=1)
    ]
    det_labels = [0, 1, 0, 1]
    thresholds = (0.0, *DEFAULT_HYBRID_THRESHOLDS, 1.0)
    points = evaluate_hybrid_escalation_frontier(
        det_probs,
        det_labels,
        method="sft",
        seed=42,
        thresholds=thresholds,
        s1_latency_ms=1.5,
        s2_accuracy_oracle=1.0,
        s2_accuracy_ollama=0.75,
        s2_decode_tokens=32.0,
        s2_latency_ms=200.0,
    )
    assert len(points) == len(thresholds)

    for i in range(len(points) - 1):
        assert points[i + 1].escalation_rate >= points[i].escalation_rate - 1e-12
        assert points[i + 1].system1_coverage <= points[i].system1_coverage + 1e-12

    for pt in points:
        assert math.isclose(pt.system1_coverage + pt.escalation_rate, 1.0, abs_tol=1e-12)
        assert pt.hybrid_accuracy_oracle_s2 >= pt.overall_accuracy_s1_only - 1e-12
        assert pt.hybrid_accuracy_ollama_s2 is not None
        if pt.escalation_rate == 0.0:
            assert pt.avg_decode_tokens == 0.0
            assert math.isclose(pt.avg_latency_ms, 1.5, abs_tol=1e-12)
        if pt.escalation_rate == 1.0:
            assert pt.system1_coverage == 0.0
            assert pt.system1_accuracy == 0.0
            assert math.isclose(pt.hybrid_accuracy_oracle_s2, 1.0, abs_tol=1e-12)
            assert math.isclose(pt.hybrid_accuracy_ollama_s2, 0.75, abs_tol=1e-12)
            assert math.isclose(pt.avg_decode_tokens, 32.0, abs_tol=1e-12)
            assert math.isclose(pt.avg_latency_ms, 201.5, abs_tol=1e-12)

    # Default s2_accuracy_ollama=None yields None in output points.
    points_no_ollama = evaluate_hybrid_escalation_frontier(
        probs,
        labels,
        method="sft",
        seed=5,
    )
    assert len(points_no_ollama) == len(DEFAULT_HYBRID_THRESHOLDS)
    assert all(pt.hybrid_accuracy_ollama_s2 is None for pt in points_no_ollama)
