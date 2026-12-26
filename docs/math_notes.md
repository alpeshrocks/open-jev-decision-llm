# Open-Jev Mathematical Notes

This document formalizes the three core mathematical guarantees of the Open-Jev Decision LLM:
1. **Exact permutation equivariance** under option reordering via Shared-Prefix Star Attention and position-free set comparison.
2. **Prefill-once complexity scaling** for evaluating $K$ parallel queries over one shared operational state with zero decode steps.
3. **Bayes-optimal calibration** under strictly proper scoring rules for Reinforcement Learning for Calibrated Decisions (RLCD).

---

## 1. Exact Permutation Equivariance

Let a single decision instance consist of:
- Shared state token sequence $x_S \in \mathcal{V}^S$ with valid mask $m_S \in \{0,1\}^S$ and valid length $s = \sum_{t=1}^{S} m_{S,t}$,
- Query token sequence $x_Q \in \mathcal{V}^Q$ with valid mask $m_Q \in \{0,1\}^Q$ and valid length $q = \sum_{t=1}^{Q} m_{Q,t}$,
- A set of $N$ candidate option sequences $X_O = (x_{O,1}, \dots, x_{O,N})$ with token masks $M_O = (m_{O,1}, \dots, m_{O,N})$ and option validity mask $v \in \{0,1\}^N$,
- Primitive type $c \in \{\text{noul}, \text{choice}, \text{score}\}$.

For any permutation $\pi \in S_N$ with corresponding permutation matrix $P_\pi \in \{0,1\}^{N \times N}$, define the option-permuted action
$$(\pi \cdot X_O)_j = x_{O,\pi(j)}, \qquad (\pi \cdot M_O)_j = m_{O,\pi(j)}, \qquad (\pi \cdot v)_j = v_{\pi(j)}.$$

**Theorem 1 (Permutation Equivariance of `OpenJevTransformer`).**
*In deterministic evaluation mode (dropout disabled), let $f_\theta(x_S, x_Q, X_O, c) \in \mathbb{R}^N$ denote the option logits produced by `OpenJevTransformer`, and $p_\theta = \operatorname{softmax}(f_\theta / T)$ the calibrated probability distribution over valid options. For every permutation $\pi \in S_N$,*
$$f_\theta(x_S, x_Q, \pi \cdot X_O, c) = P_\pi \, f_\theta(x_S, x_Q, X_O, c), \qquad p_\theta(x_S, x_Q, \pi \cdot X_O, c) = P_\pi \, p_\theta(x_S, x_Q, X_O, c).$$

**Proof.** We trace each stage of the network:

1. **Shared State Encoder (`StateEncoderBlock`):**
   Computes $H_S = \operatorname{Enc}_S(x_S, m_S)$ using RoPE positions $[0, \dots, S-1]$. Because $H_S$ has no dependence on $X_O$, it is strictly **invariant** to $\pi$.

2. **Shared-Prefix Star Attention (`BranchCrossAttentionBlock`):**
   At each branch layer $\ell \in \{1, \dots, L_B\}$:
   - State keys/values $(K_S^{(\ell)}, V_S^{(\ell)})$ are projected from $H_S$ at positions $[0, \dots, S-1]$ (invariant to $\pi$).
   - Query tokens $H_Q^{(\ell-1)}$ attend only to $[K_S^{(\ell)}, K_Q^{(\ell)}]$ with RoPE positions $[s, \dots, s+Q-1]$, never to any option tokens. By induction over $\ell$, both $H_Q^{(\ell)}$ and the prefix KV pair $(K_{\text{pre}}^{(\ell)}, V_{\text{pre}}^{(\ell)}) = ([K_S^{(\ell)}; K_Q^{(\ell)}], [V_S^{(\ell)}; V_Q^{(\ell)}])$ are **invariant** to $\pi$.
   - Each option branch $j \in \{1, \dots, N\}$ is assigned the **identical** RoPE position range
     $$\operatorname{pos}_O = [s+q, \; s+q+1, \; \dots, \; s+q+O-1],$$
     independent of branch index $j$, and attends strictly to $[K_{\text{pre}}^{(\ell)}, K_{O,j}^{(\ell)}]$ with zero attention weight on $K_{O,j'}^{(\ell)}$ for all $j' \neq j$. Thus there exists a shared branch map $\phi_\ell$ such that
     $$H_{O,j}^{(\ell)} = \phi_\ell\!\left(K_{\text{pre}}^{(\ell)}, V_{\text{pre}}^{(\ell)}, H_{O,j}^{(\ell-1)}, m_{O,j}\right).$$
     Applying $\phi_\ell$ identically to each coordinate commutes with any permutation $\pi$:
     $$H_O^{(\ell)}(\pi \cdot X_O) = \pi \cdot H_O^{(\ell)}(X_O).$$

3. **Per-Option Masked Pooling:**
   For each branch $j$, masked attention pooling and masked mean pooling reduce $H_{O,j}^{(L_B)} \in \mathbb{R}^{O \times d}$ into a single vector $z_j^{(0)} = \psi(H_{O,j}^{(L_B)}, m_{O,j}) \in \mathbb{R}^d$ independently across $j$. Hence $Z^{(0)}(\pi \cdot X_O) = P_\pi Z^{(0)}(X_O)$.

4. **Position-Free Set Comparison (`SetComparisonBlock`):**
   Across the option matrix $Z \in \mathbb{R}^{N \times d}$ with NO positional encodings, each attention head computes $Q = \tilde{Z} W_Q$, $K = \tilde{Z} W_K$, $V = \tilde{Z} W_V$ where $\tilde{Z} = \operatorname{RMSNorm}(Z)$ acts row-wise. Under $Z \mapsto P_\pi Z$ and mask $v \mapsto P_\pi v$:
   $$\operatorname{Attn}(P_\pi Z, P_\pi v) = \operatorname{softmax}_v\!\left(\frac{(P_\pi Q)(P_\pi K)^\top}{\sqrt{d_h}}\right) (P_\pi V) = \left(P_\pi A(Z, v) P_\pi^\top\right) P_\pi V = P_\pi \big(A(Z, v) V\big),$$
   since $P_\pi^\top P_\pi = I_N$ and row-wise softmax commutes with simultaneous row/column permutation when the key mask is permuted by $P_\pi$. Residual connections, `RMSNorm`, and `SwiGLUFFN` act row-wise, so every set layer is strictly equivariant.

5. **Primitive-Conditioned Scoring Head & Softmax:**
   The scoring head $g_c: \mathbb{R}^d \to \mathbb{R}$ and invalid-option mask ($\ell_j = -10^9$ if $v_j = 0$) act row-wise on $Z^{(L_{\text{set}})}$, yielding $f_\theta(\pi \cdot X_O) = P_\pi f_\theta(X_O)$. Because $\operatorname{softmax}(\cdot / T)$ commutes with coordinate permutations, $p_\theta(\pi \cdot X_O) = P_\pi p_\theta(X_O)$. $\blacksquare$

**Why `NaiveConcatDecisionModel` Breaks Equivariance.**
In linear concatenation $[x_S, x_Q, \langle\text{opt}\rangle x_{O,1}, \dots, \langle\text{opt}\rangle x_{O,N}]$ with sequential RoPE positions $[0, 1, \dots, L-1]$, the marker for option $j$ sits at position $p_j = s + q + \sum_{r < j}(1 + o_r)$. Reordering options changes the relative rotary angle $\theta (p_j - t)$ between option $j$ and every prefix token $t \in [0, s+q-1]$ as well as between pairs of options, inducing structural position bias even before training.

---

## 2. Prefill-Once Parallel Complexity Scaling

Consider evaluating $K$ queries on a single shared operational state of length $S$, where each query has length $Q$ and $N$ options of length $O$.

| Architecture / Mode | State Prefill Tokens | Attention FLOP Scaling ($K$ queries) | Decode Steps |
| :--- | :---: | :---: | :---: |
| Generative LLM (sequential) | $K \cdot S$ | $O\!\left(K L \big[(S+Q+NO)^2 + T_{\text{dec}}(S+Q+NO+T_{\text{dec}})\big] d\right)$ | $K \cdot T_{\text{dec}}$ |
| Naive Concat (sequential) | $K \cdot S$ | $O\!\left(K L (S + Q + NO)^2 d\right)$ | $0$ |
| Open-Jev (sequential, $K$ passes) | $K \cdot S$ | $O\!\left(K \big[L_S S^2 + L_B (Q(S+Q) + NO(S+Q+O)) + L_{\text{set}} N^2\big] d\right)$ | $0$ |
| **Open-Jev (parallel, prefill-once)** | **$S$** | **$O\!\left(\big[L_S S^2 + K L_B (Q(S+Q) + NO(S+Q+O)) + K L_{\text{set}} N^2\big] d\right)$** | **$0$** |

Three structural efficiencies follow immediately:
1. **Exact $K\times$ State Prefill Amortization:** `encode_state` and per-branch `compute_state_kv` execute once on $[1, S, d]$ and broadcast across all $K$ queries. For state-dominated workloads ($S \gg Q + NO$), total forward token-ops drop from $K(S + Q + NO)$ to $S + K(Q + NO)$, approaching a $K\times$ prefill reduction.
2. **Elimination of Cross-Option Token Attention:** Star Attention removes all $O(N^2 O^2)$ token-to-token cross-option terms, replacing cross-option interaction with pooled set attention $O(N^2 d)$ where $N \le 8$.
3. **Zero Autoregressive Decode ($D = 0$):** Standard generative decision prompting incurs $T_{\text{dec}}$ serial memory-bandwidth-bound decode steps per query. Open-Jev reads calibrated probabilities directly from a single prefill pass.

---

## 3. Proper Scoring Rules and RLCD Optimality

Let $x = (x_S, x_Q, X_O, c)$ denote a decision context with Bayes-optimal ground-truth distribution $q(\cdot \mid x) \in \Delta^{N-1}$ over valid options, and let the model emit $p_\theta(\cdot \mid x) \in \Delta^{N-1}$.

A scoring rule $R: \Delta^{N-1} \times \{1, \dots, N\} \to \mathbb{R}$ is **strictly proper** if for all $q \in \Delta^{N-1}$ and $p \in \Delta^{N-1}$,
$$\mathbb{E}_{y \sim q}[R(p, y)] \le \mathbb{E}_{y \sim q}[R(q, y)],$$
with equality **if and only if** $p = q$.

**Proposition 3 (Optimality of Log Score and Brier Score in RLCD).**
1. **Log Score:** $R_{\log}(p, y) = \log p_y$. Its expected value satisfies
   $$\mathbb{E}_{y \sim q}[\log p_y] = -H(q) - D_{\mathrm{KL}}(q \,\|\, p),$$
   which is uniquely maximized at $p = q$ by Gibbs' inequality ($D_{\mathrm{KL}}(q \| p) \ge 0$, $= 0 \iff p = q$).
2. **Brier Score:** $R_{\text{Brier}}(p, y) = -\|p - e_y\|_2^2$, where $e_y \in \{0,1\}^N$ is the one-hot indicator of $y$. Expanding the expectation gives
   $$\mathbb{E}_{y \sim q}\big[-\|p - e_y\|_2^2\big] = -\|p - q\|_2^2 - \left(1 - \|q\|_2^2\right),$$
   which is likewise uniquely maximized at $p = q$ with quadratic penalty $-\|p - q\|_2^2$ on probability miscalibration.
3. **Contrast with 0-1 Accuracy Reward:** Under $R_{0\text{-}1}(a, y) = \mathbb{I}[a = y]$ with $a \sim p$, the expected reward $\sum_j p_j q_j$ is maximized by the degenerate vertex $p^* = e_{\arg\max_j q_j}$ whenever $\arg\max_j q_j$ is unique. Thus standard RL with 0-1 outcome rewards drives policies toward overconfident spikes (destroying selective escalation on ambiguous states where $q$ is near uniform), whereas RLCD with strictly proper scoring rewards (or convex combinations $\alpha R_{\log} + (1-\alpha) R_{\text{Brier}}$) has its unique global optimum at the true calibrated posterior $p_\theta(\cdot \mid x) = q(\cdot \mid x)$. $\blacksquare$
