# Open-Jev Design Document

This document specifies the architecture, mathematical invariants, training objectives, benchmark design, and engineering tradeoffs of Open-Jev: a prefill-only, permutation-equivariant Decision LLM for typed programmatic decisions.

---

## 1. Problem Statement

Production software systems and agentic workflows make high-frequency routing, policy enforcement, and scoring calls over structured operational state. Standard autoregressive text LLMs are poorly suited for this workload for four structural reasons:

1. **Autoregressive decode bottleneck.** Generating JSON or label tokens requires sequential, memory-bandwidth-bound decode steps ($T_{\text{dec}} \ge 1$). Evaluating $K$ independent checks against one shared state repeats the full state prefill $K$ times unless KV-cache prefix sharing is manually orchestrated, and still serializes decode per query.
2. **Schema fragility.** Free-form text generation can emit malformed JSON, hallucinated option names, or trailing commentary. Constrained decoding fixes syntax, but adds runtime overhead and does not prevent probability mass from leaking across surface-form aliases.
3. **Option-order bias.** Linearly concatenating candidate options in a prompt assigns distinct positional offsets to each choice. Under sequential Rotary Positional Embeddings (RoPE) and cross-option token attention, permuting option order changes logits and flips predictions even when semantics are unchanged.
4. **Uncalibrated probabilities under outcome-only RL.** Post-training with binary 0/1 correctness rewards (such as standard RLHF or Binary GRPO) pushes policies toward argmax saturation ($p_\theta \to 1$) on ambiguous inputs. Overconfident probabilities break threshold-based escalation to slower System-2 models or human reviewers.

Open-Jev replaces free-form generation with a typed, prefill-only architecture that encodes shared state once, scores variable-arity candidate options with exact permutation equivariance, and trains directly for calibrated probabilities via strictly proper scoring rules.

---

## 2. Architecture Overview

`OpenJevTransformer` processes a shared state sequence $x_S$, a query prompt $x_Q$ tagged with a decision primitive type $c \in \{\text{noul}, \text{choice}, \text{score}\}$, and a variable-size set of $N$ option sequences $X_O = (x_{O,1}, \dots, x_{O,N})$ in a single forward pass with zero decode tokens (`decode_tokens = 0`).

```mermaid
flowchart LR
    S["Shared State Tokens (x_S)"] --> SE["StateEncoderBlock x L_S (Bidirectional RoPE 0..S-1)"]
    SE --> KV["Cached State Hidden & KV (Computed Once)"]
    KV --> B1["BranchCrossAttentionBlock x L_B (Query + Option Branches, Shared RoPE Offset)"]
    Q["K Parallel Queries (x_Q + QueryType Embed)"] --> B1
    O["Candidate Options (x_O,j per Query)"] --> B1
    B1 --> P["Per-Option Masked Pooling (0.5 Attn + 0.5 Mean)"]
    P --> SC["SetComparisonBlock x L_set (Position-Free Self-Attention)"]
    SC --> H["Typed Decision Heads (Noul / Choice / Score)"]
    H --> T["Temperature-Scaled Softmax (p = softmax(logits / T))"]
    T --> G["System-1 / System-2 Escalation Gate"]
```

### 2.1 Typed Decision Primitives

All inputs and outputs are defined by Pydantic schemas in `src/open_jev/schemas.py`:

- **`NoulQuery`** (`query_type="noul"`): Binary yes/no decision with fixed options `["no", "yes"]`, returning calibrated $[p_{\text{no}}, p_{\text{yes}}]$.
- **`ChoiceQuery`** (`query_type="choice"`): Variable-arity categorical selection over 2 to 8 option strings.
- **`ScoreQuery`** (`query_type="score"`): Ordinal scoring over 2 to 7 rubric levels (default `DEFAULT_SCORE_RUBRIC` anchored at `0.00`, `0.25`, `0.50`, `0.75`, `1.00`), returning both the full categorical distribution and the scalar expectation $\mathbb{E}[s] = \sum_j p_j v_j$ (`expected_score`).

Multiple queries against one shared operational context are grouped in a `BundledState`. `OpenJevServingEngine.decide_bundle` evaluates the full bundle and returns a `BatchDecisionResult` containing per-query `DecisionOutput` records (`probs`, `predicted_index`, `predicted_label`, `confidence`, `entropy`, `expected_score`, `escalate_to_system2`).

### 2.2 Tokenization and Backbone Components

- **Tokenizer (`DecisionTokenizer`):** Deterministic, zero-download word-piece tokenizer (`src/open_jev/tokenizer.py`). It splits snake_case, hyphenated, and camelCase identifiers, buckets numeric spans, includes explicit special tokens (`<pad>`, `<unk>`, `<bos>`, `<eos>`, `<state>`, `<query>`, `<opt>`, `<noul>`, `<choice>`, `<score>`, `<sep>`), and falls back to printable ASCII character tokens (`##<ch>`) for unseen out-of-distribution (OOD) terms.
- **Core layers (`src/open_jev/model/attention.py` and `src/open_jev/model/architecture.py`):**
  - Default `OpenJevConfig`: `d_model=160`, `n_heads=4` (`head_dim=40`), `n_state_layers=2`, `n_branch_layers=2`, `n_set_layers=1`, `ffn_mult=3`, `dropout=0.1`, `max_seq_len=512`.
  - Pre-norm Transformer blocks using `RMSNorm`, `SwiGLUFFN` (`SiLU` gated MLP), and `RotaryEmbedding` with explicit per-token `position_ids`.
  - Residual projections (`o_proj`, `w_down`) use fan-in initialization scaled by $1 / \sqrt{2 L_{\text{total}}}$.
- **Shared State Encoder (`encode_state`):** Runs $L_S$ `StateEncoderBlock` layers with bidirectional masked attention over state tokens $[1, S]$ at RoPE positions $0, \dots, S-1$, followed by `state_norm`.
- **Shared-Prefix Star Attention (`BranchCrossAttentionBlock`):** Projects cached `state_hidden` once per branch layer into RoPE-encoded `(K_s, V_s)` via `compute_state_kv`, then broadcasts across $K$ parallel queries and all $N$ option branches:
  - Query tokens add `query_type_embed(qtype_ids)` and attend only to `[state, query]`.
  - Each option branch $j$ attends only to `[state, query, opt_j]`. Cross-option token attention is structurally absent.
- **Per-Option Pooling and Set Comparison (`SetComparisonBlock`):** Each option sequence `[B, N, O, D]` is reduced to `[B, N, D]` by averaging masked attention pooling (`opt_pool_proj` + `_masked_softmax`) and masked mean pooling, followed by `opt_pool_norm`. Then $L_{\text{set}}$ `SetComparisonBlock` layers apply position-free multi-head self-attention across the $N$ pooled option vectors masked by `valid_options`.
- **Primitive-Conditioned Heads (`score_heads`):** Three two-layer `SiLU` MLP heads (`noul`, `choice`, `score`) map each pooled option vector to a scalar logit. Logits for masked invalid options are set to `-1e9`.

### 2.3 Prefill-Once Parallel Serving and Escalation Gate

In `OpenJevTransformer.forward_parallel_queries`, one shared state of length $S$ is encoded once (`[1, S, D]`), and $K$ queries (with lengths $Q$ and $N$ options of length $O$) are batched into `score_from_encoded_state`.

| Execution Mode | State Prefill Tokens | Attention FLOP Scaling ($K$ queries) | Decode Steps |
| :--- | :---: | :---: | :---: |
| Generative LLM (sequential) | $K \cdot S$ | $O(K L [(S+Q+NO)^2 + T_{\text{dec}}(S+Q+NO+T_{\text{dec}})] d)$ | $K \cdot T_{\text{dec}}$ |
| `NaiveConcatDecisionModel` (sequential) | $K \cdot S$ | $O(K L (S + Q + NO)^2 d)$ | $0$ |
| `OpenJevTransformer` (sequential) | $K \cdot S$ | $O(K [L_S S^2 + L_B (Q(S+Q) + NO(S+Q+O)) + L_{\text{set}} N^2] d)$ | $0$ |
| **`OpenJevTransformer` (parallel)** | **$S$** | **$O([L_S S^2 + K L_B (Q(S+Q) + NO(S+Q+O)) + K L_{\text{set}} N^2] d)$** | **$0$** |

For state-dominated requests ($S \gg Q + NO$), total forward token operations drop from $K(S + Q + NO)$ to $S + K(Q + NO)$.

At serving time (`OpenJevServingEngine.decide_bundle`), logits are divided by calibrated temperature $T > 0$ before softmax. The System-1 / System-2 escalation gate uses `escalate_band=(low_band, high_band)` (default `(0.30, 0.70)`):
- For `noul` queries, `escalate_to_system2 = (low_band <= probs[1] <= high_band)`.
- For `choice` and `score` queries, `escalate_to_system2 = (confidence <= high_band)`.

Uncertain states route to a slower System-2 reasoning model or human operator; confident states execute immediately at System-1 latency.

---

## 3. Exact Permutation Equivariance

Let $\pi \in S_N$ be any permutation of the $N$ candidate options with permutation matrix $P_\pi \in \{0,1\}^{N \times N}$. In deterministic evaluation mode (dropout disabled), `OpenJevTransformer` satisfies:

$$f_\theta(x_S, x_Q, \pi \cdot X_O, c) = P_\pi \, f_\theta(x_S, x_Q, X_O, c), \qquad p_\theta(x_S, x_Q, \pi \cdot X_O, c) = P_\pi \, p_\theta(x_S, x_Q, X_O, c).$$

Consequently, the predicted option label and its probability are invariant to option order, yielding a 0.0% option-order flip rate up to floating-point rounding.

### 3.1 Stage-by-Stage Invariance and Equivariance

1. **State Encoder (`StateEncoderBlock`):** Depends only on $(x_S, m_S)$. Strictly invariant to $\pi$.
2. **Branch Cross-Attention (`BranchCrossAttentionBlock`):**
   - Prefix lengths are computed per example from valid masks: $s = \sum_t m_{S,t}$ (`s_valid_len`) and $q = \sum_t m_{Q,t}$ (`q_valid_len`). Batch padding never shifts RoPE offsets.
   - Query positions are $\operatorname{pos}_Q = [s, \dots, s+Q-1]$ and queries attend only to `[state, query]`. Both $H_Q^{(\ell)}$ and prefix KV $(K_{\text{pre}}^{(\ell)}, V_{\text{pre}}^{(\ell)})$ are strictly invariant to $\pi$.
   - Every option branch $j \in \{1, \dots, N\}$ receives the identical RoPE range:
     $$\operatorname{pos}_O = [s + q, \; s + q + 1, \; \dots, \; s + q + O - 1],$$
     independent of branch index $j$, and attends only to $[K_{\text{pre}}^{(\ell)}, K_{O,j}^{(\ell)}]$. Because each branch applies the same function $\phi_\ell$ independently to its own token sequence and the invariant prefix KV, $H_O^{(\ell)}(\pi \cdot X_O) = \pi \cdot H_O^{(\ell)}(X_O)$.
3. **Per-Option Masked Pooling:** Masked attention pooling and masked mean pooling reduce each option sequence independently along the token axis $O$, preserving equivariance across the option axis $N$.
4. **Position-Free Set Comparison (`SetComparisonBlock`):** Self-attention operates across pooled vectors $Z \in \mathbb{R}^{N \times d}$ without positional embeddings. For permuted inputs $P_\pi Z$ and mask $P_\pi v$:
   $$\operatorname{Attn}(P_\pi Z, P_\pi v) = \operatorname{softmax}_{P_\pi v}\!\left(\frac{(P_\pi Q)(P_\pi K)^\top}{\sqrt{d_h}}\right) (P_\pi V) = P_\pi A(Z, v) P_\pi^\top P_\pi V = P_\pi \big(A(Z, v) V\big).$$
   Row-wise `RMSNorm`, residuals, and `SwiGLUFFN` preserve equivariance while allowing options to compare relative support against each other.
5. **Typed Heads and Softmax:** `score_heads[c]`, invalid-option masking (`-1e9`), and temperature-scaled softmax act equivariantly across option coordinates.

### 3.2 Contrast with `NaiveConcatDecisionModel`

`NaiveConcatDecisionModel` (`src/open_jev/model/architecture.py`) matches the total layer count ($L = L_S + L_B + L_{\text{set}}$) and parameter budget of `OpenJevTransformer`, but packs tokens linearly as `[state, query, <opt> opt_0, <opt> opt_1, ...]` with sequential RoPE positions $[0, 1, \dots, L-1]$. Option $j$'s `<opt>` marker sits at offset $p_j = s + q + \sum_{r < j}(1 + o_r)$. Reordering options alters both the rotary relative angle $\theta (p_j - t)$ to every prefix token and all pairwise inter-option attention angles, introducing structural position bias and nonzero flip rates under permutation.

---

## 4. RLCD: Reinforcement Learning for Calibrated Decisions

`src/open_jev/training/losses.py` and `src/open_jev/training/calibration.py` implement and compare supervised fine-tuning (`sft_cross_entropy_loss`), post-hoc temperature scaling (`fit_temperature_scaling`), Binary GRPO (`binary_grpo_loss`), and three RLCD objectives (`rlcd_brier_loss`, `rlcd_log_score_loss`, `rlcd_hybrid_loss`).

### 4.1 Why Binary 0/1 GRPO Causes Calibration Collapse

Let $p^*(\cdot \mid x) \in \Delta^{N-1}$ be the true conditional outcome distribution given context $x$, and let $p_\theta(\cdot \mid x)$ be the model distribution over valid options.

In `binary_grpo_loss`, the trainer samples a group of $G$ actions $a_g \sim p_\theta(\cdot \mid x)$ (`group_size=8`), assigns binary correctness reward $r_g = \mathbb{I}[a_g = y]$, normalizes group advantage $A_g = (r_g - \bar{r}) / (\sigma_r + 10^{-6})$, and minimizes:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{g=1}^{G} A_g \log p_\theta(a_g \mid x) + \beta \, D_{\mathrm{KL}}\!\left(p_\theta \,\|\, p_{\text{ref}}\right).$$

Under 0/1 correctness reward, the expected reward is:

$$\mathbb{E}_{y \sim p^*, \, a \sim p_\theta}\!\left[\mathbb{I}[a = y]\right] = \sum_{j=1}^{N} p_{\theta,j} \, p^*_j.$$

This objective is linear in $p_\theta$. Whenever $j^* = \arg\max_j p^*_j$ is unique (for example, an ambiguous binary state with $p^* = [0.38, 0.62]$), the unique maximizer without KL regularization is the degenerate vertex $p_\theta = e_{j^*}$ ($p_{\theta,j^*} = 1$). Even with a small KL anchor $\beta > 0$, Binary GRPO pushes probability mass toward the argmax, inflating `mean_confidence`, widening `overconfidence_gap`, degrading ECE/Brier/NLL, and causing ambiguous states to bypass the System-2 escalation band.

### 4.2 Strictly Proper Scoring Rules in RLCD

A scoring rule $R: \Delta^{N-1} \times \{1, \dots, N\} \to \mathbb{R}$ is strictly proper if $\mathbb{E}_{y \sim p^*}[R(p, y)]$ is uniquely maximized at $p = p^*$. RLCD replaces 0/1 outcome rewards with strictly proper scoring rewards anchored to a frozen reference policy $p_{\text{ref}}$ via reverse KL divergence `_masked_reverse_kl`:

1. **Brier RLCD (`rlcd_brier_loss`):**
   - For sampled actions $a_g \sim p_\theta(\cdot \mid x)$ (detached) with predicted probability $q_g = p_\theta(a_g \mid x)$ and indicator $c_g = \mathbb{I}[a_g = y]$, the per-action Brier reward is:
     $$R_{\text{Brier}}(a_g, q_g; y) = 2 q_g c_g - q_g^2.$$
     The loss minimizes $\mathbb{E}[c_g - R_{\text{Brier}}(a_g, q_g; y)] = \mathbb{E}[(q_g - c_g)^2]$, which carries the exact negative gradient of $R_{\text{Brier}}$ with respect to $q_g$.
   - Added to this is the exact multiclass Brier score loss weighted by `proper_weight` (default `1.0`), $\mathcal{L}_{\text{Brier}} = \frac{1}{B}\sum_i \sum_j (p_{i,j} - e_{y_i, j})^2$, plus $\beta \, D_{\mathrm{KL}}(p_\theta \,\|\, p_{\text{ref}})$.
   - Expanding the expectation yields:
     $$\mathbb{E}_{y \sim p^*}\!\left[\|p_\theta - e_y\|_2^2\right] = \|p_\theta - p^*\|_2^2 + \left(1 - \|p^*\|_2^2\right).$$
     The irreducible variance $1 - \|p^*\|_2^2$ is constant in $\theta$, so the unique stationary point is $p_\theta = p^*$ with a bounded quadratic penalty on probability error.

2. **Log-Score RLCD (`rlcd_log_score_loss`):**
   - Combines a group-sampled proper log reward $R_{\text{Log}}(a_g, q_g; y) = c_g \log(q_g + \varepsilon) + (1 - c_g) \log(1 - q_g + \varepsilon)$ (with $\varepsilon = 10^{-5}$) and exact negative log-likelihood (`sft_cross_entropy_loss`) in a `0.5 / 0.5` sum, plus $\beta \, D_{\mathrm{KL}}(p_\theta \,\|\, p_{\text{ref}})$.
   - Its expected exact score satisfies $\mathbb{E}_{y \sim p^*}[\log p_{\theta,y}] = -H(p^*) - D_{\mathrm{KL}}(p^* \,\|\, p_\theta)$, whose unique global optimum is $p_\theta = p^*$ by Gibbs' inequality.

### 4.3 Temperature Scaling and Hybrid Objectives

- **Post-hoc temperature scaling (`temp_scaled` / `fit_temperature_scaling`):** Optimizes a single scalar $T \in [0.1, 10.0]$ via bounded scalar minimization on validation NLL without updating model weights. Temperature scaling is fast and strictly preserves argmax accuracy, but it applies one global sharpness factor across all states. It cannot correct state-dependent miscalibration (such as overconfidence specifically on ambiguous or OOD inputs relative to clean inputs) and cannot improve selective ranking (`AURC`) when relative confidence ordering across states is wrong.
- **Hybrid RLCD (`rlcd_hybrid_loss`):** Blends Brier RLCD and Binary GRPO under one shared reverse-KL anchor:
  $$\mathcal{L}_{\text{hybrid}} = w_{\text{brier}} \mathcal{L}_{\text{RLCD-Brier}} + w_{\text{grpo}} \mathcal{L}_{\text{GRPO}} + \beta \, D_{\mathrm{KL}}(p_\theta \,\|\, p_{\text{ref}}),$$
  with default weights `brier_weight=0.65`, `grpo_weight=0.35`, `kl_beta=0.03`. Sweeping $(w_{\text{brier}}, w_{\text{grpo}})$ traces the accuracy-vs-calibration Pareto frontier between pure Brier calibration and accuracy-seeking GRPO.
- **Checkpoint selection (`src/open_jev/training/trainer.py`):** `sft` / `naive_concat_sft` select the lowest validation NLL checkpoint; `binary_grpo` selects the highest validation accuracy checkpoint; `rlcd_brier`, `rlcd_log`, and `rlcd_hybrid` select the lowest validation Brier checkpoint.

---

## 5. Synthetic Benchmark Design

`src/open_jev/data/generator.py` constructs a deterministic, seed-controlled multi-domain decision benchmark with known Bayes-optimal posteriors (`true_probs`) on every example.

### 5.1 Operational Domains and Compositional Rules

Each state is serialized as structured `key=value` fields plus a natural-language operational note (`_format_structured_state`). In all regimes except `clean`, field order is shuffled (`shuffle_fields=(regime != "clean")`) so models cannot rely on fixed slot indices.

- **In-distribution domains (`ID_DOMAINS`):**
  1. `incident_triage`: Production outage escalation, response action routing, and service health scoring. Compositional rules include `canary_only` negating `production`, `data_exposure` overriding approved `maintenance_window` suppression, unapproved maintenance triggering escalation, and enterprise `error_rate_pct >= 9.0` thresholds.
  2. `agent_policy_guard`: Tool-call blocking, enforcement routing, and compliance scoring. Compositional rules include `contains_pii and external_egress` without `policy_exception` blocking even under `dry_run`, `approval_status == "expired"` invalidating prior grants, `untrusted_agent` overriding granted approvals, and `budget_delta_usd >= 500` checks.
  3. `support_routing`: Tier-2 escalation, queue routing, and SLA readiness scoring. Compositional rules include unverified identity holding sensitive billing/security tickets (`must_verify_first`), VIP/high-value refund overrides, and multi-condition `self_serve_deflect` guards.
- **Held-out OOD domain (`OOD_DOMAINS`):**
  4. `cloud_finops_audit`: Unseen field schema (`cluster_fleet`, `env_class`, `spend_multiplier`, `reserved_coverage_pct`, `cross_region_leak`, `finance_signoff`, `simulation_only`) testing domain transfer and OOD calibration.

### 5.2 Regimes, Splits, and Exact Bayes Posteriors

Default `DatasetConfig` generates five splits with independent SHA-256 derived seeds: `train` (900 states), `val` (180), `test_id` (240), `test_ambiguous` (240), and `test_ood` (180), with `queries_per_state=3` (one `NoulQuery`, one `ChoiceQuery` of arity 3-5 with shuffled options, and one 5-level `ScoreQuery`; extensible up to 6 queries per state).

| Regime | Splits | Structural Characteristics | Ground-Truth Posterior Sharpness |
| :--- | :--- | :--- | :--- |
| `clean` | `train` (35%), `val` (35%), `test_id` (45%) | Fixed field order, no tricky negations/overrides, verified telemetry | Sharp: Noul log-odds $\pm[2.45, 3.15]$; Choice top-2 margin $[2.9, 3.6]$; Score $\tau = 0.020$ |
| `compositional` | `train` (40%), `val` (40%), `test_id` (55%) | Shuffled fields, negations, conjunctions, safety overrides | Sharp (same logit margins as `clean`) |
| `ambiguous` | `train` (25%), `val` (25%), `test_ambiguous` (100%) | Conflicting/partial telemetry, disputed signals, shuffled fields | Uncertain: Noul log-odds $\pm[0.18, 0.78]$; Choice top-2 delta $[0.28, 0.82]$; Score two-anchor mixture ($\tau = 0.032$, primary weight $[0.56, 0.68]$) |
| `ood` | `test_ood` (100%) | Unseen `cloud_finops_audit` schema and vocabulary, shuffled fields | Moderately uncertain: Noul log-odds $\pm[1.55, 2.25]$; Choice margin $[1.85, 2.55]$; Score $\tau = 0.034$ |

Observed labels are sampled as $y \sim \operatorname{Categorical}(p^*)$, so irreducible aleatoric uncertainty is exact and matches `true_probs`.

### 5.3 Reference Baselines: Bag-of-Words Floor and Bayes Oracle Ceiling

Evaluating neural architectures without lower and upper anchors makes calibration and accuracy numbers hard to interpret. Open-Jev includes both:

- **TF-IDF + Logistic Regression floor (`BowDecisionBaseline` in `src/open_jev/baselines/bow_baseline.py`):** Fits per-primitive 1-2 gram `TfidfVectorizer` + L2-regularized `LogisticRegression` indexed by canonical option text (making it strictly permutation-invariant on ID options), with a 5-feature pairwise lexical similarity fallback (`TfidfVectorizer` cosine + token overlap) for unseen OOD option strings. A neural model that fails to beat `BowDecisionBaseline` on `compositional` states is exploiting surface keywords rather than compositional rules.
- **Bayes Oracle ceiling (`true_probs`):** Evaluating `compute_calibration_metrics` on `true_probs` establishes the theoretical optimum for accuracy, Brier score, NLL, and AURC on every split. Knowing exact $p^*$ also enables exact excess-risk diagnostics in `CalibrationMetrics`:
  - `excess_brier_vs_bayes`: $\frac{1}{M}\sum_{i=1}^M \|p_{\theta,i} - p^*_i\|_2^2$,
  - `kl_to_bayes`: $\frac{1}{M}\sum_{i=1}^M D_{\mathrm{KL}}(p^*_i \,\|\, p_{\theta,i})$,
  alongside empirical `ece`, `mce`, `aurc`, `escalation_rate`, `auto_accuracy`, and `escalated_error_capture`.
- **Per-primitive, per-regime, and reliability diagnostics (`src/open_jev/eval/benchmark.py`):** Each `SplitEvalRecord` records `by_primitive` (`noul`, `choice`, `score`), `by_regime` (`clean`, `compositional`, `ambiguous`, `ood`), and 10 equal-width `reliability_bins`.
- **System-1 to System-2 Hybrid Escalation Pareto Frontier (`src/open_jev/eval/hybrid.py`):** `evaluate_hybrid_escalation_frontier` sweeps confidence thresholds `(0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)` over combined frozen test splits, quantifying System-1 coverage, escalation rate, System-1 auto accuracy, hybrid accuracy against both an oracle System-2 and the measured local Ollama `llama3.2:latest` baseline, average decode tokens, and estimated end-to-end latency.
- **Scaled GPU Runner (`notebooks/open_jev_colab_gpu.ipynb`):** Supports `--device auto|cpu|cuda` in `scripts/run_experiments.py` for running larger multi-seed CUDA sweeps (`d_model=192`, 3 seeds) on Colab GPUs.

---

## 6. Limitations, Tradeoffs, and Prior Work

### 6.1 Limitations and Engineering Tradeoffs

1. **Closed candidate sets.** Open-Jev scores explicitly enumerated option strings and cannot synthesize open-ended explanations, code patches, or novel action names. It is designed as a System-1 decision layer paired with a System-2 escalation target, not a replacement for generative LLMs.
2. **Bounded sequence and arity limits.** Default serving bounds are `max_state_tokens=256`, `max_query_tokens=64`, `max_option_tokens=48`, with `ChoiceQuery` capped at 8 options and `ScoreQuery` capped at 7 rubric levels. Very long option descriptions increase Star-Attention cost as $O(N \cdot O \cdot (S + Q + O))$; when $O$ approaches $S$, prefill savings shrink relative to state encoding.
3. **Zero-download compact tokenizer.** `DecisionTokenizer` guarantees offline reproducibility and fast CPU training, but lacks pretrained world knowledge. Generalization to OOD domains depends on lexical overlap and character-fallback morphology rather than pretrained semantic embeddings.
4. **Synthetic benchmark scope.** Exact Bayes posteriors enable rigorous measurement of `excess_brier_vs_bayes` and `kl_to_bayes`, which are unobservable on real datasets. However, synthetic templates do not capture full real-world linguistic variance, multi-turn conversation drift, or labeler disagreement structure.
5. **Global scalar temperature scaling.** Post-hoc temperature scaling optimizes a single scalar $T$ on validation NLL. Under severe domain shift (`test_ood`), a single ID-fitted temperature can under-correct confidence unless paired with RLCD training or domain-specific calibration.
6. **Group sampling variance in RL objectives.** Both `binary_grpo_loss` and the sampled terms of `rlcd_brier_loss` / `rlcd_log_score_loss` draw Monte Carlo samples (`group_size=8`). RLCD offsets this variance by combining sampled rewards with exact proper scoring terms (`brier_score_loss` or `sft_cross_entropy_loss`).

### 6.2 Prior Work Credits

Open-Jev builds directly on the following lines of research and systems work:

- **TypeSafe AI (Jev / System One Decision Models):** Typed decision primitives (`Noul`, `Choice`, `Score`), prefill-only parallel decision evaluation over shared state, and confidence-gated System-1 to System-2 escalation.
- **DeepSets and Set Transformer:** Zaheer et al. (2017), *Deep Sets*, and Lee et al. (2019), *Set Transformer*, establishing permutation-equivariant attention without positional encodings across set elements.
- **Rotary Positional Embeddings (RoPE):** Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*, enabling explicit shared position offsets across isolated option branches.
- **Strictly Proper Scoring Rules:** Brier (1950), *Verification of Forecasts Expressed in Terms of Probability*, and Gneiting & Raftery (2007), *Strictly Proper Scoring Rules, Prediction, and Estimation*, providing the theoretical basis for RLCD stationary-point optimality.
- **Group Relative Policy Optimization (GRPO):** Shao et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, used as the binary outcome-reward RL baseline demonstrating overconfidence collapse.
- **Neural Calibration and Selective Prediction:** Guo et al. (2017), *On Calibration of Modern Neural Networks* (ECE and temperature scaling), and Geifman & El-Yaniv (2017), *Selective Classification for Deep Neural Networks* (risk-coverage curves and AURC).
