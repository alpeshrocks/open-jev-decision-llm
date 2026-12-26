"""Loss functions for SFT, Binary GRPO, and Reinforcement Learning for Calibrated Decisions (RLCD).

Implements masked variable-arity probability transforms, strictly proper scoring
rules (Brier score and log-score), binary correctness GRPO (which exhibits
calibration collapse under label stochasticity), and RLCD objectives anchored
to a reference policy via reverse KL divergence.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _validate_valid_options(logits: Tensor, valid_options: Tensor) -> Tensor:
    if logits.shape != valid_options.shape:
        raise ValueError(
            f"logits shape {tuple(logits.shape)} must match valid_options shape "
            f"{tuple(valid_options.shape)}"
        )
    mask = valid_options.to(dtype=torch.bool)
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("Every row in valid_options must contain at least one valid option.")
    return mask


def _validate_batch_inputs(
    logits: Tensor, labels: Tensor, valid_options: Tensor
) -> tuple[Tensor, Tensor]:
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits of shape (batch, max_options), got {logits.ndim}D.")
    mask = _validate_valid_options(logits, valid_options)
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Expected 1D labels of shape ({logits.shape[0]},), got {tuple(labels.shape)}."
        )
    target_idx = labels.to(dtype=torch.long)
    if bool((target_idx < 0).any()) or bool((target_idx >= logits.shape[-1]).any()):
        raise ValueError("labels contain out-of-range option indices.")
    chosen_valid = mask.gather(dim=-1, index=target_idx.unsqueeze(-1)).squeeze(-1)
    if not bool(chosen_valid.all()):
        raise ValueError("labels point to masked (invalid) options.")
    return mask, target_idx


def masked_softmax(logits: Tensor, valid_options: Tensor) -> Tensor:
    """Compute softmax over valid options, setting invalid option probabilities to 0."""
    mask = _validate_valid_options(logits, valid_options)
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(masked_logits, dim=-1)
    return probs.masked_fill(~mask, 0.0)


def masked_log_softmax(logits: Tensor, valid_options: Tensor) -> Tensor:
    """Compute log-softmax over valid options, setting invalid entries to -inf."""
    mask = _validate_valid_options(logits, valid_options)
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    return torch.log_softmax(masked_logits, dim=-1)


def _masked_reverse_kl(logits: Tensor, ref_logits: Tensor, valid_options: Tensor) -> Tensor:
    """Compute per-example reverse KL divergence KL(p_theta || p_ref) over valid options."""
    mask = _validate_valid_options(logits, valid_options)
    if ref_logits.shape != logits.shape:
        raise ValueError(
            f"ref_logits shape {tuple(ref_logits.shape)} must match logits shape "
            f"{tuple(logits.shape)}"
        )
    probs = masked_softmax(logits, mask)
    log_probs = masked_log_softmax(logits, mask)
    ref_log_probs = masked_log_softmax(ref_logits.detach(), mask)

    zeros = torch.zeros_like(probs)
    safe_probs = torch.where(mask, probs, zeros)
    safe_log_probs = torch.where(mask, log_probs, zeros)
    safe_ref_log_probs = torch.where(mask, ref_log_probs, zeros)
    return (safe_probs * (safe_log_probs - safe_ref_log_probs)).sum(dim=-1)


def sft_cross_entropy_loss(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
) -> Tensor:
    """Standard negative log-likelihood (cross-entropy) loss over valid options."""
    mask, target_idx = _validate_batch_inputs(logits, labels, valid_options)
    log_probs = masked_log_softmax(logits, mask)
    target_log_probs = log_probs.gather(dim=-1, index=target_idx.unsqueeze(-1)).squeeze(-1)
    return -target_log_probs.mean()


def brier_score_loss(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
) -> Tensor:
    """Exact multiclass Brier score loss: mean_i sum_j (p_{i,j} - y_{i,j})^2."""
    mask, target_idx = _validate_batch_inputs(logits, labels, valid_options)
    probs = masked_softmax(logits, mask)
    one_hot = F.one_hot(target_idx, num_classes=logits.shape[-1]).to(dtype=probs.dtype)
    sq_err = (probs - one_hot).pow(2) * mask.to(dtype=probs.dtype)
    return sq_err.sum(dim=-1).mean()


def binary_grpo_loss(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
    *,
    group_size: int = 8,
    kl_beta: float = 0.02,
    ref_logits: Tensor | None = None,
) -> Tensor:
    """Group-sampled policy gradient with binary 0/1 correctness rewards.

    Samples ``group_size`` actions per example from the current policy, assigns
    binary correctness rewards ``r_g = 1[a_g == y]``, normalizes group advantages
    ``A_g = (r_g - mean(r)) / (std(r) + 1e-6)``, and adds an optional reverse-KL
    penalty to ``ref_logits``.

    On stochastic inputs (e.g. Bernoulli with p* in (0.5, 1)), binary 0/1 RL
    rewards strictly incentivize argmax concentration (p -> 1), causing
    overconfidence and calibration collapse.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    mask, target_idx = _validate_batch_inputs(logits, labels, valid_options)

    probs = masked_softmax(logits, mask)
    log_probs = masked_log_softmax(logits, mask)

    with torch.no_grad():
        sampled_actions = torch.multinomial(
            probs.detach(), num_samples=group_size, replacement=True
        )
        rewards = (sampled_actions == target_idx.unsqueeze(-1)).to(dtype=logits.dtype)
        mean_r = rewards.mean(dim=-1, keepdim=True)
        std_r = rewards.std(dim=-1, unbiased=False, keepdim=True)
        advantages = (rewards - mean_r) / (std_r + 1e-6)

    sampled_log_probs = log_probs.gather(dim=-1, index=sampled_actions)
    pg_loss = -(advantages * sampled_log_probs).mean()

    if ref_logits is not None and kl_beta > 0.0:
        kl_loss = _masked_reverse_kl(logits, ref_logits, mask).mean()
        return pg_loss + kl_beta * kl_loss
    return pg_loss


def rlcd_brier_loss(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
    *,
    group_size: int = 8,
    kl_beta: float = 0.04,
    ref_logits: Tensor | None = None,
    proper_weight: float = 1.0,
) -> Tensor:
    """Reinforcement Learning for Calibrated Decisions (RLCD) with Brier Proper Scoring Rule.

    Combines:
      1. Group-sampled action+confidence calibration objective using the strictly
         proper Brier action reward ``R_Brier(a_g, q_g; y) = 2 * q_g * 1[a_g == y] - q_g^2``
         where ``a_g ~ p_theta(. | x)`` (detached) and ``q_g = p_theta(a_g | x)``
         propagates the reparameterized calibration gradient.
      2. Direct exact multiclass Brier proper scoring rule ``E[||p_theta - e_y||_2^2]``
         weighted by ``proper_weight`` for low-variance probability calibration.
      3. Optional reverse-KL anchor ``kl_beta * KL(p_theta || p_ref)``.

    Both the group-sampled Brier reward term and exact Brier term share the unique
    interior stationary point ``p_theta = p*`` for any arity K >= 2.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if proper_weight < 0.0:
        raise ValueError(f"proper_weight must be >= 0.0, got {proper_weight}")
    mask, target_idx = _validate_batch_inputs(logits, labels, valid_options)

    probs = masked_softmax(logits, mask)
    with torch.no_grad():
        sampled_actions = torch.multinomial(
            probs.detach(), num_samples=group_size, replacement=True
        )
        correct = (sampled_actions == target_idx.unsqueeze(-1)).to(dtype=probs.dtype)

    sampled_q = probs.gather(dim=-1, index=sampled_actions)
    brier_action_reward = 2.0 * sampled_q * correct - sampled_q.pow(2)
    # Since correct in {0, 1}, (correct - brier_action_reward) == (sampled_q - correct)^2 >= 0
    # and carries the exact negative gradient of R_Brier w.r.t. q_g.
    sampled_loss = (correct - brier_action_reward).mean()

    loss = sampled_loss
    if proper_weight > 0.0:
        loss = loss + proper_weight * brier_score_loss(logits, target_idx, mask)
    if ref_logits is not None and kl_beta > 0.0:
        loss = loss + kl_beta * _masked_reverse_kl(logits, ref_logits, mask).mean()
    return loss


def rlcd_log_score_loss(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
    *,
    group_size: int = 8,
    kl_beta: float = 0.04,
    ref_logits: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    """Reinforcement Learning for Calibrated Decisions (RLCD) with Strictly Proper Log-Score.

    Combines:
      1. Group-sampled log-score proper reward
         ``R_Log(a_g, q_g; y) = 1[a_g == y] * log(q_g + eps) + 1[a_g != y] * log(1 - q_g + eps)``
         with reparameterized calibration gradient through ``q_g = p_theta(a_g | x)``.
      2. Exact proper log-scoring rule (cross-entropy NLL over valid options).
      3. Optional reverse-KL anchor ``kl_beta * KL(p_theta || p_ref)``.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0.0, got {eps}")
    mask, target_idx = _validate_batch_inputs(logits, labels, valid_options)

    probs = masked_softmax(logits, mask)
    with torch.no_grad():
        sampled_actions = torch.multinomial(
            probs.detach(), num_samples=group_size, replacement=True
        )
        correct = (sampled_actions == target_idx.unsqueeze(-1)).to(dtype=probs.dtype)

    sampled_q = probs.gather(dim=-1, index=sampled_actions).clamp(min=0.0, max=1.0)
    log_score_reward = correct * torch.log(sampled_q + eps) + (1.0 - correct) * torch.log(
        (1.0 - sampled_q).clamp(min=0.0) + eps
    )
    sampled_loss = -log_score_reward.mean()
    exact_nll = sft_cross_entropy_loss(logits, target_idx, mask)

    loss = 0.5 * sampled_loss + 0.5 * exact_nll
    if ref_logits is not None and kl_beta > 0.0:
        loss = loss + kl_beta * _masked_reverse_kl(logits, ref_logits, mask).mean()
    return loss


def rlcd_hybrid_loss(
    logits: Tensor,
    labels: Tensor,
    valid_options: Tensor,
    *,
    group_size: int = 8,
    kl_beta: float = 0.03,
    brier_weight: float = 0.65,
    grpo_weight: float = 0.35,
    ref_logits: Tensor | None = None,
) -> Tensor:
    """Blend Brier RLCD proper scoring with accuracy-seeking Binary GRPO + KL anchor.

    Allows sweeping ``(brier_weight, grpo_weight)`` to trace the accuracy-calibration
    Pareto frontier while applying a single shared reverse-KL anchor to ``ref_logits``.
    """
    if brier_weight < 0.0 or grpo_weight < 0.0:
        raise ValueError("brier_weight and grpo_weight must be non-negative.")
    mask, target_idx = _validate_batch_inputs(logits, labels, valid_options)

    brier_part = rlcd_brier_loss(
        logits,
        target_idx,
        mask,
        group_size=group_size,
        kl_beta=0.0,
        ref_logits=None,
        proper_weight=1.0,
    )
    grpo_part = binary_grpo_loss(
        logits,
        target_idx,
        mask,
        group_size=group_size,
        kl_beta=0.0,
        ref_logits=None,
    )
    loss = brier_weight * brier_part + grpo_weight * grpo_part
    if ref_logits is not None and kl_beta > 0.0:
        loss = loss + kl_beta * _masked_reverse_kl(logits, ref_logits, mask).mean()
    return loss
