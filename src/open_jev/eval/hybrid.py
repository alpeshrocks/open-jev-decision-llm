"""Hybrid System-1 / System-2 confidence-threshold escalation frontier evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel

DEFAULT_HYBRID_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)


class HybridPoint(BaseModel):
    """Metrics at a single confidence threshold along the System-1 -> System-2 frontier."""

    method: str
    seed: int
    threshold: float
    n_examples: int
    system1_coverage: float
    escalation_rate: float
    system1_accuracy: float
    overall_accuracy_s1_only: float
    hybrid_accuracy_oracle_s2: float
    hybrid_accuracy_ollama_s2: float | None = None
    avg_decode_tokens: float
    avg_latency_ms: float


def _normalize_prob_row(row: Sequence[float]) -> np.ndarray:
    arr = np.clip(np.asarray(row, dtype=np.float64), 0.0, 1.0)
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Probability row must have positive sum.")
    out: np.ndarray = arr / total
    return out


def evaluate_hybrid_escalation_frontier(
    probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    method: str,
    seed: int,
    thresholds: Sequence[float] = DEFAULT_HYBRID_THRESHOLDS,
    s1_latency_ms: float = 0.0,
    s2_accuracy_oracle: float = 1.0,
    s2_accuracy_ollama: float | None = None,
    s2_decode_tokens: float = 0.0,
    s2_latency_ms: float = 0.0,
) -> list[HybridPoint]:
    """Sweep confidence thresholds and compute selective System-1 / System-2 trade-offs."""
    if not probs:
        raise ValueError("probs must be non-empty.")
    if len(probs) != len(labels):
        raise ValueError(
            f"probs and labels must have equal length (got {len(probs)}, {len(labels)})."
        )

    n = len(probs)
    confs = np.empty(n, dtype=np.float64)
    correct = np.empty(n, dtype=np.float64)

    for i, (row, y) in enumerate(zip(probs, labels, strict=True)):
        arr = _normalize_prob_row(row)
        pred = int(np.argmax(arr))
        confs[i] = float(arr[pred])
        correct[i] = 1.0 if pred == y else 0.0

    overall_acc_s1 = float(np.mean(correct))
    points: list[HybridPoint] = []

    for raw_threshold in thresholds:
        threshold = float(raw_threshold)
        auto_mask = confs >= threshold
        esc_mask = confs < threshold

        n_auto = int(np.sum(auto_mask))
        n_esc = int(np.sum(esc_mask))
        auto_correct = float(np.sum(correct[auto_mask]))

        system1_coverage = n_auto / n
        escalation_rate = n_esc / n
        system1_accuracy = (auto_correct / n_auto) if n_auto > 0 else 0.0
        hybrid_accuracy_oracle_s2 = (auto_correct + n_esc * s2_accuracy_oracle) / n
        hybrid_accuracy_ollama_s2 = (
            (auto_correct + n_esc * s2_accuracy_ollama) / n
            if s2_accuracy_ollama is not None
            else None
        )
        avg_decode_tokens = escalation_rate * s2_decode_tokens
        avg_latency_ms = s1_latency_ms + escalation_rate * s2_latency_ms

        points.append(
            HybridPoint(
                method=method,
                seed=seed,
                threshold=threshold,
                n_examples=n,
                system1_coverage=system1_coverage,
                escalation_rate=escalation_rate,
                system1_accuracy=system1_accuracy,
                overall_accuracy_s1_only=overall_acc_s1,
                hybrid_accuracy_oracle_s2=hybrid_accuracy_oracle_s2,
                hybrid_accuracy_ollama_s2=hybrid_accuracy_ollama_s2,
                avg_decode_tokens=avg_decode_tokens,
                avg_latency_ms=avg_latency_ms,
            )
        )

    return points
