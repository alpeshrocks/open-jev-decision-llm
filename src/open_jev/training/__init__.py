"""RLCD training objectives, calibration metrics, temperature scaling, and trainer."""

from open_jev.training.calibration import (
    CalibrationMetrics,
    apply_temperature,
    bootstrap_ci,
    compute_aurc,
    compute_calibration_metrics,
    fit_temperature_scaling,
    selective_risk_coverage_curve,
)
from open_jev.training.losses import (
    binary_grpo_loss,
    brier_score_loss,
    masked_log_softmax,
    masked_softmax,
    rlcd_brier_loss,
    rlcd_hybrid_loss,
    rlcd_log_score_loss,
    sft_cross_entropy_loss,
)
from open_jev.training.trainer import (
    BatchProtocol,
    DecisionModelProtocol,
    TrainConfig,
    TrainMethod,
    TrainRunResult,
    evaluate_model_logits,
    train_decision_model,
)

__all__ = [
    "BatchProtocol",
    "CalibrationMetrics",
    "DecisionModelProtocol",
    "TrainConfig",
    "TrainMethod",
    "TrainRunResult",
    "apply_temperature",
    "binary_grpo_loss",
    "bootstrap_ci",
    "brier_score_loss",
    "compute_aurc",
    "compute_calibration_metrics",
    "evaluate_model_logits",
    "fit_temperature_scaling",
    "masked_log_softmax",
    "masked_softmax",
    "rlcd_brier_loss",
    "rlcd_hybrid_loss",
    "rlcd_log_score_loss",
    "selective_risk_coverage_curve",
    "sft_cross_entropy_loss",
    "train_decision_model",
]
