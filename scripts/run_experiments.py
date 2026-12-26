#!/usr/bin/env python3
"""Reproducible, resumable multi-seed experiment runner for Open-Jev Decision LLM."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import functools
import json
import os
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from open_jev.data.dataset import DecisionDataset, collate_decision_batch
from open_jev.data.generator import DatasetConfig, flatten_bundles, generate_splits
from open_jev.eval.benchmark import (
    DEFAULT_EVAL_SPLITS,
    append_jsonl,
    evaluate_bayes_oracle_on_splits,
    evaluate_bow_on_splits,
    evaluate_model_on_splits,
    evaluate_option_permutation_stress,
    load_jsonl,
    predict_model_probs,
)
from open_jev.eval.hybrid import (
    DEFAULT_HYBRID_THRESHOLDS,
    HybridPoint,
    evaluate_hybrid_escalation_frontier,
)
from open_jev.eval.report import build_reports
from open_jev.model.architecture import (
    NaiveConcatDecisionModel,
    OpenJevConfig,
    OpenJevTransformer,
)
from open_jev.model.serving import OpenJevServingEngine
from open_jev.schemas import BundledState, DecisionExample, SplitName
from open_jev.tokenizer import DecisionTokenizer
from open_jev.training.trainer import (
    DecisionModelProtocol,
    TrainConfig,
    TrainMethod,
    train_decision_model,
)

_RL_METHODS: tuple[TrainMethod, ...] = (
    "binary_grpo",
    "rlcd_brier",
    "rlcd_log",
    "rlcd_hybrid",
)


def _get_load_avg_1m() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return 0.0


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _collect_corpus_texts(bundles: Sequence[BundledState]) -> list[str]:
    texts: list[str] = []
    for bundle in bundles:
        texts.append(bundle.state_text)
        for ex in bundle.examples:
            texts.append(ex.query.prompt)
            texts.extend(ex.query.option_texts())
    return texts


def _make_loader(
    dataset: DecisionDataset,
    *,
    pad_id: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[Any]:
    collate_fn = functools.partial(collate_decision_batch, pad_id=pad_id)
    generator: torch.Generator | None = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=max(1, batch_size),
        shuffle=shuffle,
        collate_fn=collate_fn,
        generator=generator,
    )


def _completed_eval_pairs(eval_path: Path) -> set[tuple[str, int]]:
    """Return ``(method, seed)`` pairs that already have all ``DEFAULT_EVAL_SPLITS`` rows."""
    rows = load_jsonl(eval_path)
    splits_seen: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in rows:
        method = str(row.get("method", ""))
        split = str(row.get("split", ""))
        if not method or not split:
            continue
        seed = int(row.get("seed", 0))
        splits_seen[(method, seed)].add(split)
    required = set(DEFAULT_EVAL_SPLITS)
    return {pair for pair, seen in splits_seen.items() if required.issubset(seen)}


def _completed_stress_pairs(stress_path: Path) -> set[tuple[str, int]]:
    rows = load_jsonl(stress_path)
    out: set[tuple[str, int]] = set()
    for row in rows:
        method = str(row.get("method", ""))
        if not method:
            continue
        out.add((method, int(row.get("seed", 0))))
    return out


def _freeze_model(model: DecisionModelProtocol) -> DecisionModelProtocol:
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def _build_dataset_config(quick: bool) -> DatasetConfig:
    if quick:
        return DatasetConfig(
            seed=42,
            n_train_states=30,
            n_val_states=6,
            n_test_id_states=6,
            n_test_ambiguous_states=6,
            n_test_ood_states=6,
            queries_per_state=3,
        )
    return DatasetConfig(seed=42)


def _record_run_event(
    history_path: Path,
    run_timings: list[dict[str, Any]],
    *,
    method: str,
    seed: int,
    wall_seconds: float,
    train_seconds: float = 0.0,
    eval_seconds: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> None:
    row: dict[str, Any] = {
        "event": "run_complete",
        "method": method,
        "seed": int(seed),
        "wall_seconds": round(float(wall_seconds), 4),
        "train_seconds": round(float(train_seconds), 4),
        "eval_seconds": round(float(eval_seconds), 4),
        "load_avg_1m": round(_get_load_avg_1m(), 4),
    }
    if extra:
        row.update(extra)
    append_jsonl(history_path, [row])
    run_timings.append(row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run reproducible multi-seed Open-Jev experiments and build reports.",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--rl-epochs", type=int, default=6)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-state-layers", type=int, default=1)
    parser.add_argument("--n-branch-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--rl-lr", type=float, default=5e-4)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device: 'auto' uses CUDA if available else CPU.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--readme",
        type=Path,
        default=None,
        help="Optional README.md path to update (defaults to README.md for non-quick runs).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.resume and args.fresh:
        parser.error("--resume and --fresh are mutually exclusive.")

    torch.set_num_threads(max(1, int(args.num_threads)))
    if args.device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but torch.cuda.is_available() is False.")
    else:
        resolved_device = str(args.device)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "checkpoints"

    eval_path = results_dir / "eval_rows.jsonl"
    stress_path = results_dir / "permutation_stress.jsonl"
    history_path = results_dir / "training_history.jsonl"
    parallel_path = results_dir / "parallel_bench.json"
    hybrid_path = results_dir / "hybrid_escalation.json"
    meta_path = results_dir / "experiment_meta.json"

    if args.fresh:
        for artifact in (
            eval_path,
            stress_path,
            history_path,
            parallel_path,
            hybrid_path,
            meta_path,
        ):
            if artifact.exists():
                artifact.unlink()

    completed_eval = _completed_eval_pairs(eval_path) if args.resume else set()
    completed_stress = _completed_stress_pairs(stress_path) if args.resume else set()

    started_at = dt.datetime.now(dt.UTC).isoformat()
    t_total = time.perf_counter()
    load_start = _get_load_avg_1m()

    dataset_cfg = _build_dataset_config(quick=bool(args.quick))
    splits: dict[SplitName, list[BundledState]] = generate_splits(dataset_cfg)

    # Fit tokenizer strictly on train split only (zero val/test vocabulary leakage).
    tokenizer = DecisionTokenizer.fit(_collect_corpus_texts(splits["train"]))

    d_model = int(args.d_model)
    n_heads = 4 if d_model % 8 == 0 else 2
    model_cfg = OpenJevConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_state_layers=1 if args.quick else int(args.n_state_layers),
        n_branch_layers=1 if args.quick else int(args.n_branch_layers),
        n_set_layers=1,
        dropout=float(args.dropout),
        pad_id=tokenizer.pad_id,
    )

    train_examples = flatten_bundles(splits["train"])
    val_examples = flatten_bundles(splits["val"])
    stress_examples: list[DecisionExample] = flatten_bundles(splits["test_id"])

    train_dataset = DecisionDataset(train_examples, tokenizer, pre_encode=True)
    val_dataset = DecisionDataset(val_examples, tokenizer, pre_encode=True)
    val_loader = _make_loader(
        val_dataset,
        pad_id=tokenizer.pad_id,
        batch_size=int(args.batch_size),
        shuffle=False,
        seed=0,
    )

    stress_max_examples = 6 if args.quick else 120
    stress_shuffles = 2 if args.quick else 5

    run_timings: list[dict[str, Any]] = []
    meta_payload: dict[str, Any] = {
        "started_at_utc": started_at,
        "load_avg_1m_start": round(load_start, 4),
        "dataset_config": dataset_cfg.model_dump(mode="json"),
        "split_bundle_counts": {k: len(v) for k, v in splits.items()},
        "split_example_counts": {k: len(flatten_bundles(v)) for k, v in splits.items()},
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "model_config": model_cfg.model_dump(mode="json"),
        "hyperparams": {
            "seeds": [int(s) for s in args.seeds],
            "epochs": int(args.epochs),
            "warmup_epochs": int(args.warmup_epochs),
            "rl_epochs": int(args.rl_epochs),
            "d_model": d_model,
            "n_state_layers": int(model_cfg.n_state_layers),
            "n_branch_layers": int(model_cfg.n_branch_layers),
            "dropout": float(args.dropout),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "rl_lr": float(args.rl_lr),
            "kl_beta": float(args.kl_beta),
            "num_threads": int(args.num_threads),
            "device": resolved_device,
            "quick": bool(args.quick),
            "resume": bool(args.resume),
            "fresh": bool(args.fresh),
        },
    }
    meta_path.write_text(
        json.dumps(meta_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(
        f"[open-jev] Dataset ready (train={len(train_examples)} ex, val={len(val_examples)} ex, "
        f"vocab={tokenizer.vocab_size}, device={resolved_device}, load_1m={load_start:.2f})"
    )

    # 1. Baselines: Bayes Oracle & TF-IDF BoW (once)
    if ("bayes_oracle", 0) in completed_eval:
        print("[skip] bayes_oracle (seed=0) already present in eval_rows.jsonl")
    else:
        t0 = time.perf_counter()
        oracle_records = evaluate_bayes_oracle_on_splits(splits)
        append_jsonl(eval_path, oracle_records)
        elapsed = time.perf_counter() - t0
        _record_run_event(
            history_path,
            run_timings,
            method="bayes_oracle",
            seed=0,
            wall_seconds=elapsed,
            eval_seconds=elapsed,
        )
        print(f"[done] bayes_oracle in {elapsed:.2f}s (load_1m={_get_load_avg_1m():.2f})")

    if ("bow_tfidf", 42) in completed_eval:
        print("[skip] bow_tfidf (seed=42) already present in eval_rows.jsonl")
    else:
        t0 = time.perf_counter()
        bow_records = evaluate_bow_on_splits(splits, seed=42)
        append_jsonl(eval_path, bow_records)
        elapsed = time.perf_counter() - t0
        _record_run_event(
            history_path,
            run_timings,
            method="bow_tfidf",
            seed=42,
            wall_seconds=elapsed,
            eval_seconds=elapsed,
        )
        print(f"[done] bow_tfidf in {elapsed:.2f}s (load_1m={_get_load_avg_1m():.2f})")

    # 2. Multi-seed neural models
    bench_model: OpenJevTransformer | None = None

    for seed in [int(s) for s in args.seeds]:
        print(f"\n=== Seed {seed} ===")

        # 2a. Naive Concat SFT (+ permutation stress)
        naive_eval_done = ("naive_concat_sft", seed) in completed_eval
        naive_stress_done = ("naive_concat_sft", seed) in completed_stress
        if naive_eval_done and naive_stress_done:
            print(f"[skip] naive_concat_sft (seed={seed}) already completed")
        else:
            t0 = time.perf_counter()
            _set_seed(seed)
            naive_model = NaiveConcatDecisionModel(model_cfg, opt_token_id=tokenizer.opt_id)
            train_loader = _make_loader(
                train_dataset,
                pad_id=tokenizer.pad_id,
                batch_size=int(args.batch_size),
                shuffle=True,
                seed=seed,
            )
            train_res = train_decision_model(
                naive_model,
                train_loader,
                val_loader,
                TrainConfig(
                    method="naive_concat_sft",
                    seed=seed,
                    epochs=int(args.epochs),
                    warmup_epochs=int(args.warmup_epochs),
                    batch_size=int(args.batch_size),
                    lr=float(args.lr),
                    num_threads=int(args.num_threads),
                    device=resolved_device,
                ),
                log_path=history_path,
            )
            t_eval = time.perf_counter()
            if not naive_eval_done:
                eval_recs = evaluate_model_on_splits(
                    naive_model,
                    tokenizer,
                    splits,
                    method="naive_concat_sft",
                    seed=seed,
                    batch_size=int(args.batch_size),
                    device=resolved_device,
                )
                append_jsonl(eval_path, eval_recs)
            if not naive_stress_done:
                stress_rec = evaluate_option_permutation_stress(
                    naive_model,
                    tokenizer,
                    stress_examples,
                    method="naive_concat_sft",
                    seed=seed,
                    max_examples=stress_max_examples,
                    n_shuffles=stress_shuffles,
                    device=resolved_device,
                )
                append_jsonl(stress_path, [stress_rec])
            eval_s = time.perf_counter() - t_eval
            wall_s = time.perf_counter() - t0
            _record_run_event(
                history_path,
                run_timings,
                method="naive_concat_sft",
                seed=seed,
                wall_seconds=wall_s,
                train_seconds=train_res.train_seconds,
                eval_seconds=eval_s,
                extra={
                    "best_val_brier": train_res.best_val_brier,
                    "best_val_ece": train_res.best_val_ece,
                    "best_val_accuracy": train_res.best_val_accuracy,
                },
            )
            print(
                f"[done] naive_concat_sft (seed={seed}) wall={wall_s:.2f}s "
                f"val_acc={train_res.best_val_accuracy:.4f} "
                f"val_brier={train_res.best_val_brier:.4f}"
            )

        # 2b. Open-Jev SFT (+ permutation stress)
        sft_eval_done = ("sft", seed) in completed_eval
        sft_stress_done = ("sft", seed) in completed_stress
        downstream_needed = any(
            (m, seed) not in completed_eval for m in ("temp_scaled", *_RL_METHODS)
        ) or (("rlcd_brier", seed) not in completed_stress)
        sft_ckpt_path = ckpt_dir / f"sft_seed{seed}.pt"

        sft_model: OpenJevTransformer | None = None
        if sft_eval_done and sft_stress_done and not downstream_needed:
            print(f"[skip] sft and all downstream methods (seed={seed}) already completed")
            if bench_model is None and sft_ckpt_path.exists():
                loaded_ckpt = torch.load(sft_ckpt_path, map_location="cpu", weights_only=True)
                cand = OpenJevTransformer(model_cfg)
                cand.load_state_dict(loaded_ckpt["state_dict"])
                bench_model = cand
            continue

        if sft_eval_done and sft_stress_done and sft_ckpt_path.exists():
            loaded_ckpt = torch.load(sft_ckpt_path, map_location="cpu", weights_only=True)
            sft_model = OpenJevTransformer(model_cfg)
            sft_model.load_state_dict(loaded_ckpt["state_dict"])
            print(f"[skip] sft (seed={seed}) loaded from checkpoint")
        else:
            t0 = time.perf_counter()
            _set_seed(seed)
            sft_model = OpenJevTransformer(model_cfg)
            train_loader = _make_loader(
                train_dataset,
                pad_id=tokenizer.pad_id,
                batch_size=int(args.batch_size),
                shuffle=True,
                seed=seed,
            )
            train_res = train_decision_model(
                sft_model,
                train_loader,
                val_loader,
                TrainConfig(
                    method="sft",
                    seed=seed,
                    epochs=int(args.epochs),
                    warmup_epochs=int(args.warmup_epochs),
                    batch_size=int(args.batch_size),
                    lr=float(args.lr),
                    num_threads=int(args.num_threads),
                    device=resolved_device,
                ),
                checkpoint_path=sft_ckpt_path,
                log_path=history_path,
            )
            t_eval = time.perf_counter()
            if not sft_eval_done:
                eval_recs = evaluate_model_on_splits(
                    sft_model,
                    tokenizer,
                    splits,
                    method="sft",
                    seed=seed,
                    batch_size=int(args.batch_size),
                    device=resolved_device,
                )
                append_jsonl(eval_path, eval_recs)
            if not sft_stress_done:
                stress_rec = evaluate_option_permutation_stress(
                    sft_model,
                    tokenizer,
                    stress_examples,
                    method="sft",
                    seed=seed,
                    max_examples=stress_max_examples,
                    n_shuffles=stress_shuffles,
                    device=resolved_device,
                )
                append_jsonl(stress_path, [stress_rec])
            eval_s = time.perf_counter() - t_eval
            wall_s = time.perf_counter() - t0
            _record_run_event(
                history_path,
                run_timings,
                method="sft",
                seed=seed,
                wall_seconds=wall_s,
                train_seconds=train_res.train_seconds,
                eval_seconds=eval_s,
                extra={
                    "best_val_brier": train_res.best_val_brier,
                    "best_val_ece": train_res.best_val_ece,
                    "best_val_accuracy": train_res.best_val_accuracy,
                },
            )
            print(
                f"[done] sft (seed={seed}) wall={wall_s:.2f}s "
                f"val_acc={train_res.best_val_accuracy:.4f} "
                f"val_brier={train_res.best_val_brier:.4f}"
            )

        assert sft_model is not None
        if bench_model is None:
            bench_model = copy.deepcopy(sft_model)

        # 2c. Temperature Scaling (from SFT)
        temp_ckpt_path = ckpt_dir / f"temp_scaled_seed{seed}.pt"
        if ("temp_scaled", seed) in completed_eval:
            print(f"[skip] temp_scaled (seed={seed}) already completed")
        else:
            t0 = time.perf_counter()
            ts_res = train_decision_model(
                sft_model,
                val_loader,
                val_loader,
                TrainConfig(
                    method="temp_scaled",
                    seed=seed,
                    batch_size=int(args.batch_size),
                    num_threads=int(args.num_threads),
                    device=resolved_device,
                ),
                checkpoint_path=temp_ckpt_path,
                log_path=history_path,
            )
            t_eval = time.perf_counter()
            eval_recs = evaluate_model_on_splits(
                sft_model,
                tokenizer,
                splits,
                method="temp_scaled",
                seed=seed,
                temperature=ts_res.temperature,
                batch_size=int(args.batch_size),
                device=resolved_device,
            )
            append_jsonl(eval_path, eval_recs)
            eval_s = time.perf_counter() - t_eval
            wall_s = time.perf_counter() - t0
            _record_run_event(
                history_path,
                run_timings,
                method="temp_scaled",
                seed=seed,
                wall_seconds=wall_s,
                train_seconds=ts_res.train_seconds,
                eval_seconds=eval_s,
                extra={"temperature": ts_res.temperature},
            )
            print(f"[done] temp_scaled (seed={seed}) T={ts_res.temperature:.4f} wall={wall_s:.2f}s")

        # 2d. RL post-training methods (from SFT copy + frozen SFT reference)
        frozen_ref = _freeze_model(copy.deepcopy(sft_model))
        for rl_method in _RL_METHODS:
            rl_eval_done = (rl_method, seed) in completed_eval
            needs_stress = rl_method == "rlcd_brier"
            rl_stress_done = (not needs_stress) or ((rl_method, seed) in completed_stress)
            if rl_eval_done and rl_stress_done:
                print(f"[skip] {rl_method} (seed={seed}) already completed")
                continue

            t0 = time.perf_counter()
            _set_seed(seed)
            rl_model = copy.deepcopy(sft_model)
            train_loader = _make_loader(
                train_dataset,
                pad_id=tokenizer.pad_id,
                batch_size=int(args.batch_size),
                shuffle=True,
                seed=seed,
            )
            rl_ckpt_path = ckpt_dir / f"{rl_method}_seed{seed}.pt"
            rl_res = train_decision_model(
                rl_model,
                train_loader,
                val_loader,
                TrainConfig(
                    method=rl_method,
                    seed=seed,
                    rl_epochs=int(args.rl_epochs),
                    warmup_epochs=int(args.warmup_epochs),
                    batch_size=int(args.batch_size),
                    rl_lr=float(args.rl_lr),
                    kl_beta=float(args.kl_beta),
                    num_threads=int(args.num_threads),
                    device=resolved_device,
                ),
                ref_model=frozen_ref,
                checkpoint_path=rl_ckpt_path,
                log_path=history_path,
            )
            t_eval = time.perf_counter()
            if not rl_eval_done:
                eval_recs = evaluate_model_on_splits(
                    rl_model,
                    tokenizer,
                    splits,
                    method=rl_method,
                    seed=seed,
                    batch_size=int(args.batch_size),
                    device=resolved_device,
                )
                append_jsonl(eval_path, eval_recs)
            if needs_stress and not rl_stress_done:
                stress_rec = evaluate_option_permutation_stress(
                    rl_model,
                    tokenizer,
                    stress_examples,
                    method=rl_method,
                    seed=seed,
                    max_examples=stress_max_examples,
                    n_shuffles=stress_shuffles,
                    device=resolved_device,
                )
                append_jsonl(stress_path, [stress_rec])

            if rl_method == "rlcd_brier" and seed == int(args.seeds[0]):
                bench_model = copy.deepcopy(rl_model)

            eval_s = time.perf_counter() - t_eval
            wall_s = time.perf_counter() - t0
            _record_run_event(
                history_path,
                run_timings,
                method=rl_method,
                seed=seed,
                wall_seconds=wall_s,
                train_seconds=rl_res.train_seconds,
                eval_seconds=eval_s,
                extra={
                    "best_val_brier": rl_res.best_val_brier,
                    "best_val_ece": rl_res.best_val_ece,
                    "best_val_accuracy": rl_res.best_val_accuracy,
                },
            )
            print(
                f"[done] {rl_method} (seed={seed}) wall={wall_s:.2f}s "
                f"val_acc={rl_res.best_val_accuracy:.4f} val_brier={rl_res.best_val_brier:.4f}"
            )

    # 3. Parallel-K vs Sequential-K serving benchmark
    if args.resume and parallel_path.exists() and parallel_path.stat().st_size > 2:
        print("[skip] parallel_bench.json already present")
    else:
        t0 = time.perf_counter()
        if bench_model is None:
            _set_seed(int(args.seeds[0]))
            bench_model = OpenJevTransformer(model_cfg)
        engine = OpenJevServingEngine(
            bench_model, tokenizer, temperature=1.0, device=resolved_device
        )
        bench_bundles = splits["test_id"][: (2 if args.quick else 12)]
        bench_repeat = 1 if args.quick else 3
        parallel_rows = engine.benchmark_parallel_vs_sequential(
            bench_bundles,
            ks=(1, 2, 4, 8, 16),
            repeat=bench_repeat,
        )
        parallel_path.write_text(
            json.dumps(parallel_rows, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        bench_s = time.perf_counter() - t0
        _record_run_event(
            history_path,
            run_timings,
            method="parallel_bench",
            seed=int(args.seeds[0]),
            wall_seconds=bench_s,
            eval_seconds=bench_s,
        )
        print(f"[done] parallel_bench in {bench_s:.2f}s (load_1m={_get_load_avg_1m():.2f})")

    # 3b. Hybrid System-1 -> System-2 escalation Pareto frontier from saved checkpoints
    if args.resume and hybrid_path.exists() and hybrid_path.stat().st_size > 2:
        print("[skip] hybrid_escalation.json already present")
    else:
        t0 = time.perf_counter()
        s1_latency_ms = 20.0
        if parallel_path.exists():
            try:
                raw_par = json.loads(parallel_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                raw_par = None
            if isinstance(raw_par, list):
                for row in raw_par:
                    if isinstance(row, dict) and int(row.get("k", 0)) == 1:
                        s1_latency_ms = float(row.get("median_parallel_ms", s1_latency_ms))
                        break

        s2_acc_ollama: float | None = None
        s2_decode_tokens = 0.0
        s2_latency_ms = 0.0
        ollama_path = results_dir / "ollama_eval.json"
        if ollama_path.exists():
            try:
                raw_oll = json.loads(ollama_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                raw_oll = None
            if isinstance(raw_oll, dict) and int(raw_oll.get("num_examples", 0)) > 0:
                s2_acc_ollama = float(raw_oll["accuracy"]) if "accuracy" in raw_oll else None
                s2_decode_tokens = float(raw_oll.get("mean_decode_tokens", 0.0))
                s2_latency_ms = float(raw_oll.get("mean_latency_ms", 0.0))

        combined_examples: list[DecisionExample] = [
            *flatten_bundles(splits["test_id"]),
            *flatten_bundles(splits["test_ambiguous"]),
            *flatten_bundles(splits["test_ood"]),
        ]
        combined_labels = [ex.label for ex in combined_examples]
        hybrid_methods: tuple[str, ...] = (
            "sft",
            "temp_scaled",
            *_RL_METHODS,
        )
        hybrid_points: list[HybridPoint] = []
        for seed in [int(s) for s in args.seeds]:
            for method in hybrid_methods:
                ckpt_file = ckpt_dir / f"{method}_seed{seed}.pt"
                if not ckpt_file.exists():
                    continue
                payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
                state_dict = payload.get("state_dict", payload)
                temp = float(payload.get("temperature", 1.0))
                cand_model = OpenJevTransformer(model_cfg)
                cand_model.load_state_dict(state_dict)
                probs = predict_model_probs(
                    cand_model,
                    tokenizer,
                    combined_examples,
                    temperature=temp,
                    batch_size=int(args.batch_size),
                    device=resolved_device,
                )
                hybrid_points.extend(
                    evaluate_hybrid_escalation_frontier(
                        probs,
                        combined_labels,
                        method=method,
                        seed=seed,
                        thresholds=DEFAULT_HYBRID_THRESHOLDS,
                        s1_latency_ms=s1_latency_ms,
                        s2_accuracy_oracle=1.0,
                        s2_accuracy_ollama=s2_acc_ollama,
                        s2_decode_tokens=s2_decode_tokens,
                        s2_latency_ms=s2_latency_ms,
                    )
                )

        if hybrid_points:
            hybrid_path.write_text(
                json.dumps(
                    [p.model_dump(mode="json") for p in hybrid_points],
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            hybrid_s = time.perf_counter() - t0
            _record_run_event(
                history_path,
                run_timings,
                method="hybrid_escalation",
                seed=int(args.seeds[0]),
                wall_seconds=hybrid_s,
                eval_seconds=hybrid_s,
            )
            print(
                f"[done] hybrid_escalation ({len(hybrid_points)} points) "
                f"in {hybrid_s:.2f}s (load_1m={_get_load_avg_1m():.2f})"
            )

    # 4. Update experiment_meta.json and build Markdown reports
    total_wall = time.perf_counter() - t_total
    meta_payload["finished_at_utc"] = dt.datetime.now(dt.UTC).isoformat()
    meta_payload["total_wall_seconds"] = round(total_wall, 4)
    meta_payload["load_avg_1m_end"] = round(_get_load_avg_1m(), 4)
    meta_payload["run_timings"] = run_timings
    meta_path.write_text(
        json.dumps(meta_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if args.readme is not None:
        readme_path: Path | None = Path(args.readme)
    elif not args.quick:
        readme_path = Path("README.md")
    else:
        readme_path = None

    results_md = build_reports(results_dir, readme_path)
    print(f"\n[open-jev] All experiments finished in {total_wall:.2f}s.")
    print(f"[open-jev] Report written to {results_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
