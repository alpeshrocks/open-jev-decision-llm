"""Unit tests for RLCD loss functions, calibration metrics, temperature scaling, and trainer."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch import Tensor

from open_jev.training import (
    TrainConfig,
    apply_temperature,
    binary_grpo_loss,
    bootstrap_ci,
    brier_score_loss,
    compute_aurc,
    compute_calibration_metrics,
    evaluate_model_logits,
    fit_temperature_scaling,
    masked_log_softmax,
    masked_softmax,
    rlcd_brier_loss,
    rlcd_hybrid_loss,
    rlcd_log_score_loss,
    selective_risk_coverage_curve,
    sft_cross_entropy_loss,
    train_decision_model,
)

torch.set_num_threads(4)


def _optimize_bernoulli_policy(
    loss_name: str,
    *,
    p_true: float = 0.65,
    steps: int = 160,
    batch_size: int = 256,
    lr: float = 0.08,
    seed: int = 123,
    proper_weight: float = 1.0,
) -> float:
    torch.manual_seed(seed)
    logit_param = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    optimizer = torch.optim.Adam([logit_param], lr=lr)
    valid = torch.ones((batch_size, 2), dtype=torch.bool)
    probs_bern = torch.full((batch_size,), p_true, dtype=torch.float32)

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        labels = torch.bernoulli(probs_bern).to(dtype=torch.long)
        logits = logit_param.unsqueeze(0).expand(batch_size, -1)

        if loss_name == "binary_grpo":
            loss = binary_grpo_loss(logits, labels, valid, group_size=8, kl_beta=0.0)
        elif loss_name == "rlcd_brier":
            loss = rlcd_brier_loss(
                logits,
                labels,
                valid,
                group_size=8,
                kl_beta=0.0,
                proper_weight=proper_weight,
            )
        elif loss_name == "rlcd_log":
            loss = rlcd_log_score_loss(logits, labels, valid, group_size=8, kl_beta=0.0)
        elif loss_name == "rlcd_hybrid":
            loss = rlcd_hybrid_loss(logits, labels, valid, group_size=8, kl_beta=0.0)
        else:
            raise ValueError(f"Unknown loss_name: {loss_name}")

        torch.autograd.backward(loss)
        optimizer.step()

    with torch.no_grad():
        probs = torch.softmax(logit_param, dim=-1)
    return float(probs[1].item())


def test_proper_scoring_rule_optimality_vs_binary_grpo_collapse() -> None:
    """Binary GRPO collapses to overconfidence (>0.85) while RLCD converges to p*=0.65."""
    p_true = 0.65

    p_grpo = _optimize_bernoulli_policy("binary_grpo", p_true=p_true, seed=101)
    p_brier = _optimize_bernoulli_policy("rlcd_brier", p_true=p_true, seed=102)
    p_brier_sampled_only = _optimize_bernoulli_policy(
        "rlcd_brier", p_true=p_true, seed=103, proper_weight=0.0
    )
    p_log = _optimize_bernoulli_policy("rlcd_log", p_true=p_true, seed=104)
    p_hybrid = _optimize_bernoulli_policy("rlcd_hybrid", p_true=p_true, seed=105)

    assert p_grpo > 0.85, f"Expected Binary GRPO overconfidence (>0.85), got {p_grpo:.4f}"
    assert abs(p_brier - p_true) <= 0.05, (
        f"Expected RLCD-Brier near {p_true} +- 0.05, got {p_brier:.4f}"
    )
    assert abs(p_brier_sampled_only - p_true) <= 0.05, (
        f"Expected pure sampled RLCD-Brier near {p_true} +- 0.05, got {p_brier_sampled_only:.4f}"
    )
    assert abs(p_log - p_true) <= 0.05, f"Expected RLCD-Log near {p_true} +- 0.05, got {p_log:.4f}"
    assert p_brier < p_hybrid < p_grpo, (
        f"Expected hybrid ({p_hybrid:.4f}) between RLCD-Brier ({p_brier:.4f}) "
        f"and Binary GRPO ({p_grpo:.4f})"
    )


def test_masked_losses_zero_gradient_on_invalid_options_and_multiclass_calibration() -> None:
    """Invalid options get exact 0 prob, finite 0 grad, and multiclass RLCD calibrates."""
    torch.manual_seed(7)
    logits = torch.tensor([[1.2, -0.3, 0.5, 9.9], [0.4, 0.9, -4.0, 8.0]], requires_grad=True)
    ref_logits = torch.tensor([[0.1, 0.2, 0.3, 5.0], [0.0, 0.1, -1.0, 2.0]])
    valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
    labels = torch.tensor([0, 1])

    probs = masked_softmax(logits, valid)
    assert float(probs[0, 3].item()) == 0.0
    assert float(probs[1, 2].item()) == 0.0
    assert float(probs[1, 3].item()) == 0.0
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-6)

    log_probs = masked_log_softmax(logits, valid)
    assert torch.isneginf(log_probs[0, 3])
    assert torch.isneginf(log_probs[1, 2])

    loss_fns: tuple[Callable[[Tensor], Tensor], ...] = (
        lambda x: sft_cross_entropy_loss(x, labels, valid),
        lambda x: brier_score_loss(x, labels, valid),
        lambda x: binary_grpo_loss(x, labels, valid, ref_logits=ref_logits, kl_beta=0.05),
        lambda x: rlcd_brier_loss(x, labels, valid, ref_logits=ref_logits, kl_beta=0.05),
        lambda x: rlcd_log_score_loss(x, labels, valid, ref_logits=ref_logits, kl_beta=0.05),
        lambda x: rlcd_hybrid_loss(x, labels, valid, ref_logits=ref_logits, kl_beta=0.05),
    )
    for loss_fn in loss_fns:
        x = logits.detach().clone().requires_grad_(True)
        loss = loss_fn(x)
        assert torch.isfinite(loss), "Loss must be finite"
        torch.autograd.backward(loss)
        assert x.grad is not None
        assert torch.isfinite(x.grad).all(), "All gradients must be finite"
        assert float(x.grad[0, 3].item()) == 0.0
        assert float(x.grad[1, 2].item()) == 0.0
        assert float(x.grad[1, 3].item()) == 0.0

    # Multiclass RLCD-Brier calibration with a masked 4th option
    true_dist = torch.tensor([0.55, 0.30, 0.15])
    param = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    opt = torch.optim.Adam([param], lr=0.08)
    valid_mc = torch.tensor([True, True, True, False]).unsqueeze(0).expand(256, -1)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        y = torch.multinomial(true_dist, num_samples=256, replacement=True)
        loss = rlcd_brier_loss(param.unsqueeze(0).expand(256, -1), y, valid_mc, kl_beta=0.0)
        torch.autograd.backward(loss)
        opt.step()

    learned = masked_softmax(param.detach(), torch.tensor([True, True, True, False]))
    assert float(learned[3].item()) == 0.0
    assert torch.allclose(learned[:3], true_dist, atol=0.05)


def test_calibration_metrics_perfect_vs_overconfident_and_escalation() -> None:
    """Verify ECE/MCE/Brier/Bayes-gap/escalation on calibrated vs overconfident predictions."""
    # Perfectly calibrated dataset:
    # - 100 examples with conf 0.80, exactly 80 correct and 20 wrong
    # - 100 examples with conf 0.60, exactly 60 correct and 40 wrong
    cal_probs: list[list[float]] = []
    cal_labels: list[int] = []
    for i in range(100):
        cal_probs.append([0.20, 0.80])
        cal_labels.append(1 if i < 80 else 0)
    for i in range(100):
        cal_probs.append([0.40, 0.60])
        cal_labels.append(1 if i < 60 else 0)

    cal_metrics = compute_calibration_metrics(
        cal_probs,
        cal_labels,
        true_probs=cal_probs,
        n_bins=10,
        escalate_band=(0.30, 0.70),
    )
    assert cal_metrics.n_samples == 200
    assert cal_metrics.accuracy == pytest.approx(0.70, abs=1e-9)
    assert cal_metrics.mean_confidence == pytest.approx(0.70, abs=1e-9)
    assert cal_metrics.ece == pytest.approx(0.0, abs=1e-9)
    assert cal_metrics.mce == pytest.approx(0.0, abs=1e-9)
    assert cal_metrics.overconfidence_gap == pytest.approx(0.0, abs=1e-9)
    assert cal_metrics.excess_brier_vs_bayes == pytest.approx(0.0, abs=1e-9)
    assert cal_metrics.kl_to_bayes == pytest.approx(0.0, abs=1e-9)
    # Escalation threshold is 0.70: the 100 conf=0.60 items escalate (50% rate),
    # capturing 40 of the 60 total errors (66.7%), leaving 80% auto accuracy.
    assert cal_metrics.escalation_rate == pytest.approx(0.50, abs=1e-9)
    assert cal_metrics.auto_accuracy == pytest.approx(0.80, abs=1e-9)
    assert cal_metrics.escalated_error_capture == pytest.approx(40.0 / 60.0, abs=1e-9)

    # Overconfident wrong predictions across variable arities (2-way, 3-way, 5-way)
    bad_probs = [
        [0.02, 0.98],
        [0.95, 0.03, 0.02],
        [0.01, 0.01, 0.96, 0.01, 0.01],
        [0.02, 0.98],
    ]
    bad_labels = [0, 2, 0, 1]  # 1 right, 3 very confidently wrong
    bad_metrics = compute_calibration_metrics(bad_probs, bad_labels, n_bins=15)
    assert bad_metrics.accuracy == pytest.approx(0.25, abs=1e-9)
    assert bad_metrics.ece > 0.65
    assert bad_metrics.brier_score > 1.2
    assert bad_metrics.overconfidence_gap > 0.65
    assert bad_metrics.nll > 2.0


def test_temperature_scaling_strictly_reduces_validation_nll() -> None:
    """Temperature scaling recovers T > 1 and strictly reduces NLL on overconfident logits."""
    rng = np.random.default_rng(42)
    n = 400
    true_logits_np = rng.normal(loc=0.0, scale=1.0, size=(n, 3))
    true_probs = torch.softmax(torch.tensor(true_logits_np, dtype=torch.float64), dim=-1)
    torch.manual_seed(42)
    labels = torch.multinomial(true_probs, num_samples=1).squeeze(-1)

    # Artificially sharpen logits by 3.5x to simulate severe overconfidence
    overconfident_logits = torch.tensor(true_logits_np * 3.5, dtype=torch.float32)
    valid = torch.ones((n, 3), dtype=torch.bool)

    raw_nll = float(sft_cross_entropy_loss(overconfident_logits, labels, valid).item())
    temp = fit_temperature_scaling(overconfident_logits, labels, valid)
    scaled_logits = apply_temperature(overconfident_logits, temp)
    scaled_nll = float(sft_cross_entropy_loss(scaled_logits, labels, valid).item())

    assert temp > 1.5, f"Expected T > 1.5 for 3.5x sharpened logits, got {temp:.4f}"
    assert scaled_nll < raw_nll - 0.1, (
        f"Expected strictly lower NLL after scaling: raw={raw_nll:.4f}, scaled={scaled_nll:.4f}"
    )

    with pytest.raises(ValueError, match="strictly positive"):
        apply_temperature(overconfident_logits, 0.0)


def test_selective_risk_coverage_monotonicity_aurc_and_bootstrap_ci() -> None:
    """Verify risk-coverage monotonicity, AURC ordering, tie invariance, and bootstrap CI."""
    # Construct 40 examples where top-20 confident are all correct, next-10 are 50% right,
    # bottom-10 are all wrong.
    probs: list[list[float]] = []
    labels: list[int] = []
    for i in range(20):
        c = 0.99 - i * 0.005
        probs.append([1.0 - c, c])
        labels.append(1)
    for i in range(10):
        c = 0.78 - i * 0.01
        probs.append([1.0 - c, c])
        labels.append(1 if i < 5 else 0)
    for i in range(10):
        c = 0.60 - i * 0.008
        probs.append([1.0 - c, c])
        labels.append(0)

    curve = selective_risk_coverage_curve(probs, labels, n_points=20)
    assert len(curve) == 20
    coverages = [pt["coverage"] for pt in curve]
    risks = [pt["risk"] for pt in curve]
    assert coverages[-1] == pytest.approx(1.0)
    assert all(coverages[i] < coverages[i + 1] for i in range(len(coverages) - 1))
    assert all(risks[i] <= risks[i + 1] + 1e-12 for i in range(len(risks) - 1))
    assert risks[0] == pytest.approx(0.0)
    assert risks[-1] == pytest.approx(15.0 / 40.0)

    good_aurc = compute_aurc(probs, labels)
    # Inverted confidence: wrong predictions get highest confidence
    inverted_labels = [1 - y for y in labels]
    bad_aurc = compute_aurc(probs, inverted_labels)
    # Uninformative constant confidence
    const_probs = [[0.4, 0.6] for _ in range(len(labels))]
    const_aurc = compute_aurc(const_probs, labels)

    assert good_aurc < const_aurc < bad_aurc
    assert const_aurc == pytest.approx(15.0 / 40.0, abs=1e-9)

    # Permutation invariance of AURC under ties
    perm_idx = list(reversed(range(len(labels))))
    assert compute_aurc([const_probs[i] for i in perm_idx], [labels[i] for i in perm_idx]) == (
        pytest.approx(const_aurc, abs=1e-12)
    )

    mean_v, lo_v, hi_v = bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5], n_boot=300, seed=99)
    assert mean_v == pytest.approx(0.3, abs=1e-12)
    assert lo_v <= mean_v <= hi_v
    assert bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5], n_boot=300, seed=99) == (mean_v, lo_v, hi_v)


@dataclass(frozen=True)
class _SyntheticBatch:
    state_ids: Tensor
    state_mask: Tensor
    query_ids: Tensor
    query_mask: Tensor
    option_ids: Tensor
    option_mask: Tensor
    valid_options: Tensor
    query_type_ids: Tensor
    labels: Tensor
    true_probs: Tensor


class _TinyDecoupledDecisionModel(nn.Module):
    """Minimal nn.Module matching DecisionModelProtocol for fast trainer integration tests."""

    def __init__(self, vocab_size: int = 16, d_model: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.state_proj = nn.Linear(d_model, d_model)
        self.opt_proj = nn.Linear(d_model, d_model)
        self.type_bias = nn.Embedding(3, 1)

    def forward(
        self,
        state_ids: Tensor,
        state_mask: Tensor,
        query_ids: Tensor,
        query_mask: Tensor,
        option_ids: Tensor,
        option_mask: Tensor,
        valid_options: Tensor,
        query_type_ids: Tensor,
    ) -> Tensor:
        pooled = self.emb(state_ids).mean(dim=1) + self.emb(query_ids).mean(dim=1)
        state_vec = self.state_proj(pooled)
        opt_vec = self.opt_proj(self.emb(option_ids).mean(dim=2))
        logits = torch.einsum("bd,bod->bo", state_vec, opt_vec)
        logits = logits + self.type_bias(query_type_ids)
        masked_logits: Tensor = logits.masked_fill(~valid_options.to(dtype=torch.bool), -1e4)
        return masked_logits


def _make_synthetic_batches(n_batches: int, batch_size: int, seed: int) -> list[_SyntheticBatch]:
    torch.manual_seed(seed)
    batches: list[_SyntheticBatch] = []
    for b_idx in range(n_batches):
        max_opts = 3 if b_idx % 2 == 0 else 4
        state_ids = torch.randint(0, 16, (batch_size, 4))
        state_mask = torch.ones((batch_size, 4), dtype=torch.bool)
        query_ids = torch.randint(0, 16, (batch_size, 3))
        query_mask = torch.ones((batch_size, 3), dtype=torch.bool)
        option_ids = torch.randint(0, 16, (batch_size, max_opts, 2))
        option_mask = torch.ones((batch_size, max_opts, 2), dtype=torch.bool)
        valid_options = torch.ones((batch_size, max_opts), dtype=torch.bool)
        if max_opts == 4:
            valid_options[:, 3] = False
        query_type_ids = torch.zeros(batch_size, dtype=torch.long)

        true_probs = torch.zeros((batch_size, max_opts), dtype=torch.float32)
        true_probs[:, 0] = 0.65
        true_probs[:, 1] = 0.25
        true_probs[:, 2] = 0.10
        labels = torch.multinomial(true_probs[:, :3], num_samples=1).squeeze(-1)

        batches.append(
            _SyntheticBatch(
                state_ids=state_ids,
                state_mask=state_mask,
                query_ids=query_ids,
                query_mask=query_mask,
                option_ids=option_ids,
                option_mask=option_mask,
                valid_options=valid_options,
                query_type_ids=query_type_ids,
                labels=labels,
                true_probs=true_probs,
            )
        )
    return batches


def test_trainer_end_to_end_sft_temp_scale_and_rlcd_methods(tmp_path: Path) -> None:
    """Verify SFT, non-mutating temp scaling, Binary GRPO, RLCD-Brier/Log/Hybrid, and logging."""
    train_batches = _make_synthetic_batches(n_batches=2, batch_size=16, seed=11)
    val_batches = _make_synthetic_batches(n_batches=2, batch_size=16, seed=22)

    model = _TinyDecoupledDecisionModel()
    sft_ckpt = tmp_path / "sft.pt"
    sft_log = tmp_path / "train_log.jsonl"
    sft_res = train_decision_model(
        model,
        train_batches,
        val_batches,
        TrainConfig(method="sft", seed=7, epochs=2, lr=5e-3, num_threads=4),
        checkpoint_path=sft_ckpt,
        log_path=sft_log,
    )
    assert sft_res.epochs_run == 2
    assert len(sft_res.history) == 2
    assert sft_res.temperature == 1.0
    assert sft_ckpt.exists()
    assert len(sft_log.read_text(encoding="utf-8").strip().splitlines()) == 2

    # Check dynamic-arity evaluation concatenation
    val_logits, val_labels, val_valid, val_tp = evaluate_model_logits(model, val_batches, "cpu")
    assert val_logits.shape == (32, 4)
    assert val_labels.shape == (32,)
    assert val_valid.shape == (32, 4)
    assert val_tp.shape == (32, 4)

    # Temperature scaling must NOT mutate weights
    weights_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ts_res = train_decision_model(
        model,
        train_batches,
        val_batches,
        TrainConfig(method="temp_scaled", seed=7, num_threads=4),
        log_path=sft_log,
    )
    assert ts_res.epochs_run == 0
    assert 0.1 <= ts_res.temperature <= 10.0
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, weights_before[name])

    # Verify all RL post-training methods run cleanly and append valid JSONL
    for rl_method in ("binary_grpo", "rlcd_brier", "rlcd_log", "rlcd_hybrid"):
        rl_model = _TinyDecoupledDecisionModel()
        rl_model.load_state_dict(weights_before)
        rl_res = train_decision_model(
            rl_model,
            train_batches,
            val_batches,
            TrainConfig(
                method=rl_method,
                seed=7,
                rl_epochs=2,
                rl_lr=1e-3,
                group_size=4,
                kl_beta=0.04,
                num_threads=4,
            ),
            log_path=sft_log,
        )
        assert rl_res.method == rl_method
        assert rl_res.epochs_run == 2
        assert len(rl_res.history) == 2
        assert 0.0 <= rl_res.best_val_accuracy <= 1.0
        assert 0.0 <= rl_res.best_val_ece <= 1.0
        assert rl_res.best_val_brier >= 0.0

    # Ensure every logged JSONL line is valid JSON
    lines = sft_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2 + 1 + 4 * 2
    for line in lines:
        parsed = json.loads(line)
        assert "method" in parsed
        assert "val_brier" in parsed
