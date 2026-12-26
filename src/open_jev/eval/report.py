"""Benchmark result aggregation and plain-English Markdown report generator."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from open_jev.training.calibration import compute_calibration_metrics

RESULTS_START_MARKER = "<!-- RESULTS_START -->"
RESULTS_END_MARKER = "<!-- RESULTS_END -->"

_METHOD_ORDER: tuple[str, ...] = (
    "bayes_oracle",
    "bow_tfidf",
    "naive_concat_sft",
    "sft",
    "temp_scaled",
    "binary_grpo",
    "rlcd_brier",
    "rlcd_log",
    "rlcd_hybrid",
)
_METHOD_DISPLAY: dict[str, str] = {
    "bayes_oracle": "Bayes Oracle (Ceiling)",
    "bow_tfidf": "TF-IDF BoW + LogReg",
    "naive_concat_sft": "Naive Concat (SFT)",
    "sft": "Open-Jev (SFT)",
    "temp_scaled": "Open-Jev (SFT + TempScale)",
    "binary_grpo": "Open-Jev (Binary GRPO)",
    "rlcd_brier": "Open-Jev (RLCD-Brier)",
    "rlcd_log": "Open-Jev (RLCD-Log)",
    "rlcd_hybrid": "Open-Jev (RLCD-Hybrid)",
}
_SPLIT_ORDER: tuple[str, ...] = (
    "test_id",
    "test_ambiguous",
    "test_ood",
    "val",
    "train",
)
_PRIMARY_SPLITS: tuple[str, ...] = ("test_id", "test_ambiguous", "test_ood")


def _safe_load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _safe_load_json(path: Path) -> Any:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def load_all_results(results_dir: Path) -> dict[str, Any]:
    """Load all benchmark artifacts from ``results_dir``, handling missing or partial files."""
    base = Path(results_dir)
    eval_rows = _safe_load_jsonl(base / "eval_rows.jsonl")
    permutation_stress = _safe_load_jsonl(base / "permutation_stress.jsonl")
    training_history = _safe_load_jsonl(base / "training_history.jsonl")

    raw_parallel = _safe_load_json(base / "parallel_bench.json")
    parallel_bench: list[dict[str, Any]] = []
    if isinstance(raw_parallel, list):
        parallel_bench = [item for item in raw_parallel if isinstance(item, dict)]
    elif isinstance(raw_parallel, dict):
        nested = raw_parallel.get("rows")
        if isinstance(nested, list):
            parallel_bench = [item for item in nested if isinstance(item, dict)]
        else:
            parallel_bench = [raw_parallel]

    raw_hybrid = _safe_load_json(base / "hybrid_escalation.json")
    hybrid_escalation: list[dict[str, Any]] = []
    if isinstance(raw_hybrid, list):
        hybrid_escalation = [item for item in raw_hybrid if isinstance(item, dict)]
    elif isinstance(raw_hybrid, dict):
        nested_h = raw_hybrid.get("rows")
        if isinstance(nested_h, list):
            hybrid_escalation = [item for item in nested_h if isinstance(item, dict)]

    raw_ollama = _safe_load_json(base / "ollama_eval.json")
    ollama_eval: dict[str, Any] | None = raw_ollama if isinstance(raw_ollama, dict) else None

    return {
        "eval_rows": eval_rows,
        "permutation_stress": permutation_stress,
        "parallel_bench": parallel_bench,
        "hybrid_escalation": hybrid_escalation,
        "training_history": training_history,
        "ollama_eval": ollama_eval,
    }


def _method_sort_key(method: str) -> tuple[int, str]:
    try:
        return (_METHOD_ORDER.index(method), method)
    except ValueError:
        return (len(_METHOD_ORDER), method)


def _split_sort_key(split: str) -> tuple[int, str]:
    try:
        return (_SPLIT_ORDER.index(split), split)
    except ValueError:
        return (len(_SPLIT_ORDER), split)


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if arr.shape[0] > 1 else 0.0
    return mean_val, std_val


def _mean_std_optional(values: list[float | None]) -> tuple[float | None, float | None]:
    present = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not present:
        return None, None
    mean_val, std_val = _mean_std(present)
    return mean_val, std_val


def _extract_metrics_dict(row: dict[str, Any]) -> dict[str, Any]:
    nested = row.get("metrics")
    if isinstance(nested, dict):
        return nested
    return row


def aggregate_eval_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate evaluation rows by ``(method, split)`` across seeds."""
    # Deduplicate (method, split, seed) using latest entry so resumed runs stay clean.
    deduped: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        method = str(row.get("method", ""))
        split = str(row.get("split", ""))
        if not method or not split:
            continue
        seed = int(row.get("seed", 0))
        deduped[(method, split, seed)] = row

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (method, split, _seed), row in deduped.items():
        grouped[(method, split)].append(row)

    metric_fields = (
        "accuracy",
        "ece",
        "mce",
        "brier_score",
        "nll",
        "aurc",
        "mean_confidence",
        "overconfidence_gap",
        "escalation_rate",
        "auto_accuracy",
        "escalated_error_capture",
    )
    optional_fields = ("excess_brier_vs_bayes", "kl_to_bayes")

    aggregated: list[dict[str, Any]] = []
    for (method, split), group_rows in grouped.items():
        metrics_list = [_extract_metrics_dict(r) for r in group_rows]
        seeds = sorted(int(r.get("seed", 0)) for r in group_rows)
        n_samples_vals = [int(m.get("n_samples", 0)) for m in metrics_list]
        params_vals = [int(r.get("params", 0)) for r in group_rows]
        temp_vals = [float(r.get("temperature", 1.0)) for r in group_rows]

        entry: dict[str, Any] = {
            "method": method,
            "split": split,
            "n_seeds": len(group_rows),
            "seeds": seeds,
            "n_samples": round(float(np.mean(n_samples_vals))) if n_samples_vals else 0,
            "params": round(float(np.mean(params_vals))) if params_vals else 0,
            "temperature": float(np.mean(temp_vals)) if temp_vals else 1.0,
        }

        for field in metric_fields:
            vals = [float(m[field]) for m in metrics_list if field in m and m[field] is not None]
            if vals:
                mean_v, std_v = _mean_std(vals)
            else:
                mean_v, std_v = 0.0, 0.0
            entry[field] = mean_v
            entry[f"{field}_std"] = std_v

        for field in optional_fields:
            opt_vals: list[float | None] = [
                None if m.get(field) is None else float(m[field]) for m in metrics_list
            ]
            mean_opt, std_opt = _mean_std_optional(opt_vals)
            entry[field] = mean_opt
            entry[f"{field}_std"] = std_opt

        aggregated.append(entry)

    aggregated.sort(
        key=lambda item: (
            _split_sort_key(str(item["split"])),
            _method_sort_key(str(item["method"])),
        )
    )
    return aggregated


def _display_method(method: str) -> str:
    return _METHOD_DISPLAY.get(method, method)


def _fmt_metric(
    mean: float | None,
    std: float | None,
    *,
    n_seeds: int,
    decimals: int = 4,
    as_pct: bool = False,
) -> str:
    if mean is None or not math.isfinite(mean):
        return "n/a"
    scale = 100.0 if as_pct else 1.0
    suffix = "%" if as_pct else ""
    dec = 2 if as_pct else decimals
    mean_s = f"{mean * scale:.{dec}f}{suffix}"
    if n_seeds > 1 and std is not None and math.isfinite(std):
        return f"{mean_s} +/- {std * scale:.{dec}f}{suffix}"
    return mean_s


def _render_main_comparison_section(agg_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = ["### 1. Main ID / Ambiguous / OOD Comparison", ""]
    if not agg_rows:
        lines.append("Not yet run (`eval_rows.jsonl` has no evaluation records).")
        lines.append("")
        return lines

    present_splits = {str(r["split"]) for r in agg_rows}
    missing_primary = [s for s in _PRIMARY_SPLITS if s not in present_splits]
    if missing_primary:
        lines.append(
            "Partial run note: results are not yet present for split(s): "
            + ", ".join(f"`{s}`" for s in missing_primary)
            + "."
        )
        lines.append("")

    lines.append(
        "| Split | Method | Seeds | N | Accuracy | Brier | ECE | NLL | Excess Brier vs Bayes |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in agg_rows:
        n_seeds = int(row["n_seeds"])
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['split']}`",
                    _display_method(str(row["method"])),
                    str(n_seeds),
                    str(int(row["n_samples"])),
                    _fmt_metric(row["accuracy"], row["accuracy_std"], n_seeds=n_seeds, as_pct=True),
                    _fmt_metric(row["brier_score"], row["brier_score_std"], n_seeds=n_seeds),
                    _fmt_metric(row["ece"], row["ece_std"], n_seeds=n_seeds),
                    _fmt_metric(row["nll"], row["nll_std"], n_seeds=n_seeds),
                    _fmt_metric(
                        row["excess_brier_vs_bayes"],
                        row["excess_brier_vs_bayes_std"],
                        n_seeds=n_seeds,
                    ),
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _render_calibration_escalation_section(agg_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = ["### 2. Calibration & Selective Escalation (Ambiguous + OOD Splits)", ""]
    target_rows = [r for r in agg_rows if r["split"] in ("test_ambiguous", "test_ood")]
    if not target_rows:
        lines.append(
            "Not yet run (no `test_ambiguous` or `test_ood` rows found in `eval_rows.jsonl`)."
        )
        lines.append("")
        return lines

    lines.append(
        "| Split | Method | ECE | Brier | AURC | Overconf. Gap | Excess Brier | "
        "Escalation Rate | Auto Accuracy | Error Capture |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in target_rows:
        n_seeds = int(row["n_seeds"])
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['split']}`",
                    _display_method(str(row["method"])),
                    _fmt_metric(row["ece"], row["ece_std"], n_seeds=n_seeds),
                    _fmt_metric(row["brier_score"], row["brier_score_std"], n_seeds=n_seeds),
                    _fmt_metric(row["aurc"], row["aurc_std"], n_seeds=n_seeds),
                    _fmt_metric(
                        row["overconfidence_gap"],
                        row["overconfidence_gap_std"],
                        n_seeds=n_seeds,
                    ),
                    _fmt_metric(
                        row["excess_brier_vs_bayes"],
                        row["excess_brier_vs_bayes_std"],
                        n_seeds=n_seeds,
                    ),
                    _fmt_metric(
                        row["escalation_rate"],
                        row["escalation_rate_std"],
                        n_seeds=n_seeds,
                        as_pct=True,
                    ),
                    _fmt_metric(
                        row["auto_accuracy"],
                        row["auto_accuracy_std"],
                        n_seeds=n_seeds,
                        as_pct=True,
                    ),
                    _fmt_metric(
                        row["escalated_error_capture"],
                        row["escalated_error_capture_std"],
                        n_seeds=n_seeds,
                        as_pct=True,
                    ),
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _render_permutation_stress_section(stress_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = ["### 3. Option-Order Permutation Stress Test", ""]
    if not stress_rows:
        lines.append("Not yet run (`permutation_stress.jsonl` has no records).")
        lines.append("")
        return lines

    deduped: dict[tuple[str, int], dict[str, Any]] = {}
    for row in stress_rows:
        method = str(row.get("method", ""))
        if not method:
            continue
        seed = int(row.get("seed", 0))
        deduped[(method, seed)] = row

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (method, _seed), row in deduped.items():
        grouped[method].append(row)

    lines.append(
        "| Method | Seeds | Choice Examples | Shuffles / Ex | "
        "Order Flip Rate | Mean Prob Drift | Max Prob Drift |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for method in sorted(grouped.keys(), key=_method_sort_key):
        items = grouped[method]
        n_seeds = len(items)
        n_ex = round(float(np.mean([int(x.get("n_examples", 0)) for x in items])))
        n_shuf = round(float(np.mean([int(x.get("n_permutations_per_example", 0)) for x in items])))
        flip_m, flip_s = _mean_std([float(x.get("order_flip_rate", 0.0)) for x in items])
        mean_d_m, mean_d_s = _mean_std([float(x.get("mean_prob_drift", 0.0)) for x in items])
        max_d = max(float(x.get("max_prob_drift", 0.0)) for x in items)

        lines.append(
            "| "
            + " | ".join(
                [
                    _display_method(method),
                    str(n_seeds),
                    str(n_ex),
                    str(n_shuf),
                    _fmt_metric(flip_m, flip_s, n_seeds=n_seeds, as_pct=True),
                    _fmt_metric(mean_d_m, mean_d_s, n_seeds=n_seeds, decimals=6),
                    f"{max_d:.6f}",
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _render_parallel_bench_section(parallel_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = ["### 4. Parallel-K vs Sequential-K Prefill Inference Benchmark", ""]
    if not parallel_rows:
        lines.append("Not yet run (`parallel_bench.json` not found or empty).")
        lines.append("")
        return lines

    sorted_rows = sorted(parallel_rows, key=lambda r: int(r.get("k", 0)))
    lines.append(
        "| Queries (K) | Prefill Tokens (Par / Seq) | Total Token Ops (Par / Seq) | "
        "Decode Tokens | Parallel (ms) | Sequential (ms) | Speedup |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in sorted_rows:
        k = int(row.get("k", 0))
        pf_par = int(row.get("prefill_tokens_parallel", 0))
        pf_seq = int(row.get("prefill_tokens_sequential", 0))
        tot_par = int(row.get("total_forward_token_ops_parallel", pf_par))
        tot_seq = int(row.get("total_forward_token_ops_sequential", pf_seq))
        dec = int(row.get("decode_tokens", 0))
        par_ms = float(row.get("median_parallel_ms", 0.0))
        seq_ms = float(row.get("median_sequential_ms", 0.0))
        speedup = float(row.get("speedup_ratio", 0.0))
        lines.append(
            "| "
            + " | ".join(
                [
                    str(k),
                    f"{pf_par} / {pf_seq}",
                    f"{tot_par} / {tot_seq}",
                    str(dec),
                    f"{par_ms:.2f}",
                    f"{seq_ms:.2f}",
                    f"{speedup:.2f}x",
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _render_group_breakdown_table(
    deduped_rows: list[dict[str, Any]],
    *,
    field: str,
    groups: tuple[str, ...],
    title: str,
) -> list[str]:
    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for row in deduped_rows:
        method = str(row.get("method", ""))
        mapping = row.get(field)
        if not method or not isinstance(mapping, dict):
            continue
        for group_name, metrics in mapping.items():
            if group_name in groups and isinstance(metrics, dict):
                grouped[(method, str(group_name))].append(
                    {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
                )

    if not grouped:
        return []

    lines: list[str] = [f"**{title}**", ""]
    lines.append("| Method | Group | Seeds | N | Accuracy | Brier | ECE | NLL |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    group_order = {g: idx for idx, g in enumerate(groups)}
    sorted_keys = sorted(
        grouped.keys(),
        key=lambda item: (group_order.get(item[1], len(groups)), _method_sort_key(item[0])),
    )
    for method, group_name in sorted_keys:
        items = grouped[(method, group_name)]
        n_seeds = len(items)
        n_val = round(float(np.mean([x.get("n", 0.0) for x in items])))
        acc_m, acc_s = _mean_std([x.get("accuracy", 0.0) for x in items])
        brier_m, brier_s = _mean_std([x.get("brier_score", 0.0) for x in items])
        ece_m, ece_s = _mean_std([x.get("ece", 0.0) for x in items])
        nll_m, nll_s = _mean_std([x.get("nll", 0.0) for x in items])
        lines.append(
            "| "
            + " | ".join(
                [
                    _display_method(method),
                    f"`{group_name}`",
                    str(n_seeds),
                    str(n_val),
                    _fmt_metric(acc_m, acc_s, n_seeds=n_seeds, as_pct=True),
                    _fmt_metric(brier_m, brier_s, n_seeds=n_seeds),
                    _fmt_metric(ece_m, ece_s, n_seeds=n_seeds),
                    _fmt_metric(nll_m, nll_s, n_seeds=n_seeds),
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _render_breakdown_section(raw_eval_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = ["### 5. Per-Regime & Per-Primitive Breakdown (`test_id`)", ""]
    deduped: dict[tuple[str, int], dict[str, Any]] = {}
    for row in raw_eval_rows:
        if str(row.get("split", "")) != "test_id":
            continue
        method = str(row.get("method", ""))
        if not method:
            continue
        deduped[(method, int(row.get("seed", 0)))] = row

    test_id_rows = list(deduped.values())
    regime_lines = _render_group_breakdown_table(
        test_id_rows,
        field="by_regime",
        groups=("clean", "compositional"),
        title="By Regime (`clean` vs `compositional`)",
    )
    prim_lines = _render_group_breakdown_table(
        test_id_rows,
        field="by_primitive",
        groups=("noul", "choice", "score"),
        title="By Decision Primitive (`noul` / `choice` / `score`)",
    )

    if not regime_lines and not prim_lines:
        lines.append(
            "Not yet run (per-regime/per-primitive breakdown not present in `eval_rows.jsonl`)."
        )
        lines.append("")
        return lines

    lines.extend(regime_lines)
    lines.extend(prim_lines)
    return lines


def _render_hybrid_section(hybrid_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = ["### 6. System-1 -> System-2 Hybrid Escalation Pareto Frontier", ""]
    if not hybrid_rows:
        lines.append("Not yet run (`hybrid_escalation.json` not found or empty).")
        lines.append("")
        return lines

    deduped: dict[tuple[str, int, float], dict[str, Any]] = {}
    for row in hybrid_rows:
        method = str(row.get("method", ""))
        if not method or "threshold" not in row:
            continue
        seed = int(row.get("seed", 0))
        thresh = round(float(row["threshold"]), 6)
        deduped[(method, seed, thresh)] = row

    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for (method, _seed, thresh), row in deduped.items():
        grouped[(method, thresh)].append(row)

    if not grouped:
        lines.append("Not yet run (`hybrid_escalation.json` not found or empty).")
        lines.append("")
        return lines

    has_ollama_s2 = any(
        row.get("hybrid_accuracy_ollama_s2") is not None for row in deduped.values()
    )

    headers = [
        "Method",
        "Threshold",
        "Seeds",
        "Coverage",
        "Escalation Rate",
        "S1 Auto Acc",
        "Hybrid Acc (Oracle S2)",
    ]
    aligns = ["---", "---:", "---:", "---:", "---:", "---:", "---:"]
    if has_ollama_s2:
        headers.append("Hybrid Acc (Ollama S2)")
        aligns.append("---:")
    headers.extend(["Avg Decode Tokens", "Est. Avg Latency (ms)"])
    aligns.extend(["---:", "---:"])

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(aligns) + " |")

    sorted_keys = sorted(
        grouped.keys(),
        key=lambda item: (_method_sort_key(item[0]), item[1]),
    )
    for method, thresh in sorted_keys:
        items = grouped[(method, thresh)]
        n_seeds = len(items)
        cov_m, cov_s = _mean_std([float(x.get("system1_coverage", 0.0)) for x in items])
        esc_m, esc_s = _mean_std([float(x.get("escalation_rate", 0.0)) for x in items])
        s1_acc_m, s1_acc_s = _mean_std([float(x.get("system1_accuracy", 0.0)) for x in items])
        oracle_m, oracle_s = _mean_std(
            [float(x.get("hybrid_accuracy_oracle_s2", 0.0)) for x in items]
        )
        tok_m, tok_s = _mean_std([float(x.get("avg_decode_tokens", 0.0)) for x in items])
        lat_m, lat_s = _mean_std([float(x.get("avg_latency_ms", 0.0)) for x in items])

        cells = [
            _display_method(method),
            f"{thresh:.2f}",
            str(n_seeds),
            _fmt_metric(cov_m, cov_s, n_seeds=n_seeds, as_pct=True),
            _fmt_metric(esc_m, esc_s, n_seeds=n_seeds, as_pct=True),
            _fmt_metric(s1_acc_m, s1_acc_s, n_seeds=n_seeds, as_pct=True),
            _fmt_metric(oracle_m, oracle_s, n_seeds=n_seeds, as_pct=True),
        ]
        if has_ollama_s2:
            opt_vals: list[float | None] = [
                None
                if x.get("hybrid_accuracy_ollama_s2") is None
                else float(x["hybrid_accuracy_ollama_s2"])
                for x in items
            ]
            oll_m, oll_s = _mean_std_optional(opt_vals)
            cells.append(_fmt_metric(oll_m, oll_s, n_seeds=n_seeds, as_pct=True))
        cells.append(_fmt_metric(tok_m, tok_s, n_seeds=n_seeds, decimals=2))
        cells.append(_fmt_metric(lat_m, lat_s, n_seeds=n_seeds, decimals=2))
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    return lines


def _render_ollama_section(ollama_eval: dict[str, Any] | None) -> list[str]:
    lines: list[str] = ["### 7. Local Ollama Autoregressive JSON Baseline", ""]
    if ollama_eval is None:
        lines.append("Not yet run (optional `ollama_eval.json` not present).")
        lines.append("")
        return lines

    model_name = str(ollama_eval.get("model", "unknown"))
    n_examples = int(ollama_eval.get("num_examples", 0))
    acc = float(ollama_eval.get("accuracy", 0.0))
    parse_fail_rate = float(ollama_eval.get("parse_failure_rate", 0.0))
    mean_dec = float(ollama_eval.get("mean_decode_tokens", 0.0))
    total_dec = int(ollama_eval.get("total_decode_tokens", 0))
    p50_ms = float(ollama_eval.get("p50_latency_ms", 0.0))
    p95_ms = float(ollama_eval.get("p95_latency_ms", 0.0))

    raw_ece = ollama_eval.get("ece")
    raw_brier = ollama_eval.get("brier_score")
    raw_nll = ollama_eval.get("nll")
    ece_val: float | None = float(raw_ece) if isinstance(raw_ece, (int, float)) else None
    brier_val: float | None = float(raw_brier) if isinstance(raw_brier, (int, float)) else None
    nll_val: float | None = float(raw_nll) if isinstance(raw_nll, (int, float)) else None

    if ece_val is None or brier_val is None or nll_val is None:
        raw_rows = ollama_eval.get("rows")
        if isinstance(raw_rows, list) and raw_rows:
            probs_list: list[list[float]] = []
            labels_list: list[int] = []
            true_probs_list: list[list[float]] = []
            for item in raw_rows:
                if not isinstance(item, dict):
                    continue
                p = item.get("probs")
                y = item.get("label")
                tp = item.get("true_probs")
                if isinstance(p, list) and isinstance(y, int):
                    probs_list.append([float(v) for v in p])
                    labels_list.append(y)
                    if isinstance(tp, list) and len(tp) == len(p):
                        true_probs_list.append([float(v) for v in tp])
            if probs_list:
                cal = compute_calibration_metrics(
                    probs_list,
                    labels_list,
                    true_probs=true_probs_list if len(true_probs_list) == len(probs_list) else None,
                )
                if ece_val is None:
                    ece_val = cal.ece
                if brier_val is None:
                    brier_val = cal.brier_score
                if nll_val is None:
                    nll_val = cal.nll

    ece_str = f"{ece_val:.4f}" if ece_val is not None else "n/a"
    brier_str = f"{brier_val:.4f}" if brier_val is not None else "n/a"
    nll_str = f"{nll_val:.4f}" if nll_val is not None else "n/a"

    perm_n = int(ollama_eval.get("permutation_n", 0) or 0)
    raw_flip = ollama_eval.get("permutation_flip_rate")
    if perm_n > 0 and isinstance(raw_flip, (int, float)):
        flip_str = f"{float(raw_flip) * 100.0:.2f}% (n={perm_n})"
    else:
        flip_str = "n/a"

    lines.append(
        "| Model | N | Accuracy | ECE | Brier | NLL | Parse Fail Rate | "
        "Mean / Total Decode Tokens | Latency P50 / P95 (ms) | Order Flip Rate |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        "| "
        + " | ".join(
            [
                f"`{model_name}`",
                str(n_examples),
                f"{acc * 100.0:.2f}%",
                ece_str,
                brier_str,
                nll_str,
                f"{parse_fail_rate * 100.0:.2f}%",
                f"{mean_dec:.1f} / {total_dec}",
                f"{p50_ms:.1f} / {p95_ms:.1f}",
                flip_str,
            ]
        )
        + " |"
    )
    lines.append("")

    split_breakdown = ollama_eval.get("split_breakdown")
    if isinstance(split_breakdown, dict) and split_breakdown:
        lines.append("**Ollama Per-Split Breakdown**")
        lines.append("")
        lines.append("| Split | N | Accuracy | ECE | Brier | NLL | Parse Fail Rate |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for split_name in sorted(split_breakdown.keys(), key=_split_sort_key):
            s_metrics = split_breakdown[split_name]
            if not isinstance(s_metrics, dict):
                continue
            s_n = round(float(s_metrics.get("n", 0.0)))
            s_acc = float(s_metrics.get("accuracy", 0.0))
            s_ece = float(s_metrics.get("ece", 0.0))
            s_brier = float(s_metrics.get("brier_score", 0.0))
            s_nll = float(s_metrics.get("nll", 0.0))
            s_pf = float(s_metrics.get("parse_failure_rate", 0.0))
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{split_name}`",
                        str(s_n),
                        f"{s_acc * 100.0:.2f}%",
                        f"{s_ece:.4f}",
                        f"{s_brier:.4f}",
                        f"{s_nll:.4f}",
                        f"{s_pf * 100.0:.2f}%",
                    ]
                )
                + " |"
            )
        lines.append("")

    return lines


def render_results_markdown(results_dir: Path) -> str:
    """Render all available benchmark results in ``results_dir`` as plain-English Markdown."""
    loaded = load_all_results(results_dir)
    agg_rows = aggregate_eval_rows(loaded["eval_rows"])

    lines: list[str] = ["## Benchmark Results", ""]
    lines.extend(_render_main_comparison_section(agg_rows))
    lines.extend(_render_calibration_escalation_section(agg_rows))
    lines.extend(_render_permutation_stress_section(loaded["permutation_stress"]))
    lines.extend(_render_parallel_bench_section(loaded["parallel_bench"]))
    lines.extend(_render_breakdown_section(loaded["eval_rows"]))
    lines.extend(_render_hybrid_section(loaded["hybrid_escalation"]))
    lines.extend(_render_ollama_section(loaded["ollama_eval"]))

    return "\n".join(lines).rstrip() + "\n"


def update_readme_tables(readme_path: Path, results_dir: Path) -> bool:
    """Replace content between ``<!-- RESULTS_START -->`` and ``<!-- RESULTS_END -->``."""
    path = Path(readme_path)
    if not path.exists():
        return False

    content = path.read_text(encoding="utf-8")
    start_idx = content.find(RESULTS_START_MARKER)
    if start_idx == -1:
        return False
    end_idx = content.find(RESULTS_END_MARKER, start_idx + len(RESULTS_START_MARKER))
    if end_idx == -1:
        return False

    rendered = render_results_markdown(results_dir).strip()
    before = content[: start_idx + len(RESULTS_START_MARKER)]
    after = content[end_idx:]
    updated = f"{before}\n\n{rendered}\n\n{after}"
    path.write_text(updated, encoding="utf-8")
    return True


def build_reports(results_dir: Path, readme_path: Path | None = None) -> Path:
    """Write ``results_dir / 'RESULTS.md'`` and optionally update ``readme_path`` tables."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = render_results_markdown(out_dir)

    results_md_path = out_dir / "RESULTS.md"
    results_md_path.write_text(rendered, encoding="utf-8")

    if readme_path is not None:
        update_readme_tables(Path(readme_path), out_dir)

    return results_md_path
