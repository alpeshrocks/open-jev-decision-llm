"""Integration tests for the Open-Jev CLI, experiment runner, and report script."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from open_jev.cli import main as cli_main
from open_jev.eval.benchmark import DEFAULT_EVAL_SPLITS, load_jsonl
from open_jev.eval.hybrid import HybridPoint
from open_jev.eval.report import render_results_markdown

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_rel_path: str, module_name: str) -> ModuleType:
    script_path = REPO_ROOT / script_rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_demo_offline_and_invariance(capsys: pytest.CaptureFixture[str]) -> None:
    t0 = time.perf_counter()
    rc = cli_main(["demo"])
    elapsed = time.perf_counter() - t0

    captured = capsys.readouterr()
    assert rc == 0
    assert elapsed < 5.0
    assert "decode_tokens=0" in captured.out
    assert "Permutation equivariance verified:" in captured.out
    assert "max_prob_drift=" in captured.out
    assert "Binary GRPO:" in captured.out
    assert "RLCD-Brier:" in captured.out


def test_cli_baselines_bench_parallel_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_base = cli_main(["baselines", "--results-dir", str(tmp_path)])
    assert rc_base == 0

    eval_path = tmp_path / "eval_rows.jsonl"
    assert eval_path.exists()
    eval_rows = load_jsonl(eval_path)
    methods = {str(r["method"]) for r in eval_rows}
    splits = {str(r["split"]) for r in eval_rows}
    assert methods == {"bayes_oracle", "bow_tfidf"}
    assert set(DEFAULT_EVAL_SPLITS).issubset(splits)

    rc_bench = cli_main(["bench-parallel", "--results-dir", str(tmp_path), "--repeat", "1"])
    assert rc_bench == 0

    bench_path = tmp_path / "parallel_bench.json"
    assert bench_path.exists()
    bench_rows = json.loads(bench_path.read_text(encoding="utf-8"))
    assert isinstance(bench_rows, list)
    assert [int(r["k"]) for r in bench_rows] == [1, 2, 4, 8, 16]
    assert all(int(r["decode_tokens"]) == 0 for r in bench_rows)

    capsys.readouterr()
    rc_report = cli_main(["report", "--results-dir", str(tmp_path)])
    assert rc_report == 0
    report_out = capsys.readouterr().out.strip()
    results_md = tmp_path / "RESULTS.md"
    assert results_md.exists()
    assert str(results_md) in report_out

    md_text = results_md.read_text(encoding="utf-8")
    assert "Bayes Oracle (Ceiling)" in md_text
    assert "TF-IDF BoW + LogReg" in md_text
    assert "Parallel-K vs Sequential-K Prefill Inference Benchmark" in md_text


def test_cli_ollama_unreachable_returns_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(
        [
            "ollama",
            "--model",
            "llama3.2:latest",
            "--limit",
            "2",
            "--split",
            "test_id",
            "--results-dir",
            str(tmp_path),
            "--base-url",
            "http://127.0.0.1:1",
            "--timeout",
            "0.5",
        ]
    )
    captured = capsys.readouterr()
    assert rc != 0
    assert "Error:" in captured.err
    assert not (tmp_path / "ollama_eval.json").exists()


def test_run_experiments_quick_end_to_end_and_resume(tmp_path: Path) -> None:
    runner = _load_script_module("scripts/run_experiments.py", "open_jev_run_experiments")
    rc = runner.main(
        [
            "--quick",
            "--results-dir",
            str(tmp_path),
            "--seeds",
            "42",
            "--epochs",
            "1",
            "--rl-epochs",
            "1",
        ]
    )
    assert rc == 0

    meta_path = tmp_path / "experiment_meta.json"
    eval_path = tmp_path / "eval_rows.jsonl"
    stress_path = tmp_path / "permutation_stress.jsonl"
    history_path = tmp_path / "training_history.jsonl"
    parallel_path = tmp_path / "parallel_bench.json"
    results_md = tmp_path / "RESULTS.md"

    for artifact in (meta_path, eval_path, stress_path, history_path, parallel_path, results_md):
        assert artifact.exists(), f"Missing expected artifact: {artifact.name}"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["tokenizer_vocab_size"] > 20
    assert set(meta["split_bundle_counts"].keys()) == {
        "train",
        "val",
        "test_id",
        "test_ambiguous",
        "test_ood",
    }
    assert meta["total_wall_seconds"] > 0.0
    assert "/Users/" not in meta_path.read_text(encoding="utf-8")

    eval_rows = load_jsonl(eval_path)
    expected_methods = {
        "bayes_oracle",
        "bow_tfidf",
        "naive_concat_sft",
        "sft",
        "temp_scaled",
        "binary_grpo",
        "rlcd_brier",
        "rlcd_log",
        "rlcd_hybrid",
    }
    assert {str(r["method"]) for r in eval_rows} == expected_methods
    assert len(eval_rows) == len(expected_methods) * len(DEFAULT_EVAL_SPLITS)

    stress_rows = load_jsonl(stress_path)
    assert {str(r["method"]) for r in stress_rows} == {"naive_concat_sft", "sft", "rlcd_brier"}
    for row in stress_rows:
        if row["method"] in {"sft", "rlcd_brier"}:
            assert float(row["order_flip_rate"]) == 0.0
            assert float(row["max_prob_drift"]) < 1e-5

    history_rows = load_jsonl(history_path)
    assert len(history_rows) > 0
    assert any(r.get("event") == "run_complete" and "load_avg_1m" in r for r in history_rows)

    parallel_rows = json.loads(parallel_path.read_text(encoding="utf-8"))
    assert [int(r["k"]) for r in parallel_rows] == [1, 2, 4, 8, 16]

    md_text = results_md.read_text(encoding="utf-8")
    assert "Open-Jev (RLCD-Brier)" in md_text
    assert "Option-Order Permutation Stress Test" in md_text

    # Re-running with --resume should skip every completed pair without duplicating rows.
    rc_resume = runner.main(
        [
            "--quick",
            "--resume",
            "--results-dir",
            str(tmp_path),
            "--seeds",
            "42",
            "--epochs",
            "1",
            "--rl-epochs",
            "1",
        ]
    )
    assert rc_resume == 0
    assert len(load_jsonl(eval_path)) == len(eval_rows)
    assert len(load_jsonl(stress_path)) == len(stress_rows)

    # Also verify scripts/report.py updates a temporary README block cleanly.
    temp_readme = tmp_path / "README.md"
    temp_readme.write_text(
        "# Temp\n\n<!-- RESULTS_START -->\nold\n<!-- RESULTS_END -->\n",
        encoding="utf-8",
    )
    report_script = _load_script_module("scripts/report.py", "open_jev_report_script")
    rc_rep = report_script.main(["--results-dir", str(tmp_path), "--readme", str(temp_readme)])
    assert rc_rep == 0
    assert "Open-Jev (RLCD-Brier)" in temp_readme.read_text(encoding="utf-8")

    # Verify hybrid_escalation.json was created by run_experiments.py and by bench-hybrid CLI.
    hybrid_path = tmp_path / "hybrid_escalation.json"
    assert hybrid_path.exists()
    raw_hybrid = json.loads(hybrid_path.read_text(encoding="utf-8"))
    assert isinstance(raw_hybrid, list)
    assert len(raw_hybrid) > 0
    parsed_points = [HybridPoint.model_validate(item) for item in raw_hybrid]
    assert {p.method for p in parsed_points} == {
        "sft",
        "temp_scaled",
        "binary_grpo",
        "rlcd_brier",
        "rlcd_log",
        "rlcd_hybrid",
    }

    hybrid_path.unlink()
    rc_hybrid = cli_main(["bench-hybrid", "--results-dir", str(tmp_path)])
    assert rc_hybrid == 0
    assert hybrid_path.exists()
    cli_points = [
        HybridPoint.model_validate(item)
        for item in json.loads(hybrid_path.read_text(encoding="utf-8"))
    ]
    assert len(cli_points) == len(parsed_points)
    assert all(p.hybrid_accuracy_ollama_s2 is None for p in cli_points)

    # Re-run bench-hybrid with ollama_eval.json present to verify S2 Ollama propagation.
    (tmp_path / "ollama_eval.json").write_text(
        json.dumps(
            {
                "model": "mock-llama",
                "base_url": "http://127.0.0.1:11434",
                "num_examples": 6,
                "accuracy": 0.75,
                "parse_failures": 0,
                "parse_failure_rate": 0.0,
                "total_decode_tokens": 120,
                "mean_decode_tokens": 20.0,
                "mean_prompt_tokens": 80.0,
                "mean_latency_ms": 200.0,
                "p50_latency_ms": 195.0,
                "p95_latency_ms": 240.0,
            }
        ),
        encoding="utf-8",
    )
    rc_hybrid_oll = cli_main(["bench-hybrid", "--results-dir", str(tmp_path)])
    assert rc_hybrid_oll == 0
    oll_points = [
        HybridPoint.model_validate(item)
        for item in json.loads(hybrid_path.read_text(encoding="utf-8"))
    ]
    assert all(p.hybrid_accuracy_ollama_s2 is not None for p in oll_points)


def test_cli_ollama_balanced_with_mock_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_counter = {"n": 0}
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        idx = call_counter["n"]
        call_counter["n"] += 1
        # Alternate predicted index so canonical vs permuted predictions deterministically flip.
        pred = idx % 2
        payload = {
            "response": json.dumps({"selected_index": pred, "confidence": 0.80}),
            "eval_count": 18,
            "prompt_eval_count": 90,
        }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)

    def fake_client(*_args: Any, **_kwargs: Any) -> httpx.Client:
        return real_client(transport=transport)

    monkeypatch.setattr(httpx, "Client", fake_client)

    rc = cli_main(
        [
            "ollama",
            "--model",
            "llama3.2:latest",
            "--split",
            "balanced",
            "--limit",
            "6",
            "--perm-examples",
            "2",
            "--results-dir",
            str(tmp_path),
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    ollama_path = tmp_path / "ollama_eval.json"
    assert ollama_path.exists()
    data = json.loads(ollama_path.read_text(encoding="utf-8"))
    assert data["num_examples"] == 6
    assert data["split"] == "balanced"
    assert data["ece"] is not None
    assert data["brier_score"] is not None
    assert data["nll"] is not None
    assert set(data["split_breakdown"].keys()) == {"test_id", "test_ambiguous"}
    assert sum(int(v["n"]) for v in data["split_breakdown"].values()) == 6
    assert data["permutation_n"] == 2
    assert data["permutation_flip_rate"] is not None
    assert 0.0 <= float(data["permutation_flip_rate"]) <= 1.0
    # 6 balanced examples + 2 * 2 permutation stress requests.
    assert call_counter["n"] == 10
    assert (tmp_path / "RESULTS.md").exists()


def test_render_results_markdown_sections_empty_and_populated(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty_md = render_results_markdown(empty_dir)
    assert "### 5. Per-Regime & Per-Primitive Breakdown (`test_id`)" in empty_md
    assert "### 6. System-1 -> System-2 Hybrid Escalation Pareto Frontier" in empty_md
    assert "### 7. Local Ollama Autoregressive JSON Baseline" in empty_md
    assert "Not yet run" in empty_md

    full_dir = tmp_path / "full"
    full_dir.mkdir()
    eval_row = {
        "method": "rlcd_brier",
        "seed": 42,
        "split": "test_id",
        "params": 1000,
        "temperature": 1.0,
        "metrics": {
            "n_samples": 100,
            "accuracy": 0.90,
            "ece": 0.02,
            "mce": 0.05,
            "brier_score": 0.14,
            "nll": 0.25,
            "aurc": 0.03,
            "mean_confidence": 0.89,
            "overconfidence_gap": -0.01,
            "escalation_rate": 0.10,
            "auto_accuracy": 0.95,
            "escalated_error_capture": 0.55,
            "excess_brier_vs_bayes": 0.01,
        },
        "by_regime": {
            "clean": {"n": 60.0, "accuracy": 0.95, "brier_score": 0.09, "ece": 0.01, "nll": 0.18},
            "compositional": {
                "n": 40.0,
                "accuracy": 0.825,
                "brier_score": 0.21,
                "ece": 0.03,
                "nll": 0.35,
            },
        },
        "by_primitive": {
            "noul": {"n": 34.0, "accuracy": 0.94, "brier_score": 0.10, "ece": 0.015, "nll": 0.20},
            "choice": {"n": 33.0, "accuracy": 0.88, "brier_score": 0.16, "ece": 0.025, "nll": 0.27},
            "score": {"n": 33.0, "accuracy": 0.88, "brier_score": 0.16, "ece": 0.020, "nll": 0.28},
        },
    }
    (full_dir / "eval_rows.jsonl").write_text(json.dumps(eval_row) + "\n", encoding="utf-8")

    hybrid_rows = [
        {
            "method": "rlcd_brier",
            "seed": 42,
            "threshold": 0.80,
            "n_examples": 100,
            "system1_coverage": 0.80,
            "escalation_rate": 0.20,
            "system1_accuracy": 0.95,
            "overall_accuracy_s1_only": 0.88,
            "hybrid_accuracy_oracle_s2": 0.96,
            "hybrid_accuracy_ollama_s2": 0.91,
            "avg_decode_tokens": 4.2,
            "avg_latency_ms": 62.5,
        }
    ]
    (full_dir / "hybrid_escalation.json").write_text(json.dumps(hybrid_rows), encoding="utf-8")

    ollama_payload = {
        "model": "llama3.2:latest",
        "num_examples": 60,
        "accuracy": 0.65,
        "ece": 0.18,
        "brier_score": 0.42,
        "nll": 1.12,
        "parse_failure_rate": 0.05,
        "mean_decode_tokens": 21.0,
        "total_decode_tokens": 1260,
        "p50_latency_ms": 310.0,
        "p95_latency_ms": 540.0,
        "permutation_flip_rate": 0.25,
        "permutation_n": 12,
        "split_breakdown": {
            "test_id": {
                "n": 30.0,
                "accuracy": 0.70,
                "ece": 0.16,
                "brier_score": 0.38,
                "nll": 0.95,
                "parse_failure_rate": 0.03,
            },
            "test_ambiguous": {
                "n": 30.0,
                "accuracy": 0.60,
                "ece": 0.20,
                "brier_score": 0.46,
                "nll": 1.29,
                "parse_failure_rate": 0.07,
            },
        },
    }
    (full_dir / "ollama_eval.json").write_text(json.dumps(ollama_payload), encoding="utf-8")

    full_md = render_results_markdown(full_dir)
    assert "By Regime (`clean` vs `compositional`)" in full_md
    assert "By Decision Primitive (`noul` / `choice` / `score`)" in full_md
    assert "`compositional`" in full_md
    assert "`choice`" in full_md
    assert "Hybrid Acc (Ollama S2)" in full_md
    assert "96.00%" in full_md
    assert "91.00%" in full_md
    assert "25.00% (n=12)" in full_md
    assert "**Ollama Per-Split Breakdown**" in full_md
    assert "`test_ambiguous`" in full_md
