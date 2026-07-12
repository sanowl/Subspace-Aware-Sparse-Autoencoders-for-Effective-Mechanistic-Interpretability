# SASA Paper Walkthrough (Equation → Code)

This document maps [arXiv:2606.06333](https://arxiv.org/abs/2606.06333)
**Subspace-Aware Sparse Autoencoders** onto this codebase so you can read the
paper and the implementation side by side.

Upstream reference implementation: [arshandalili/sasa](https://github.com/arshandalili/sasa).

---

## 1. The problem in one paragraph

Standard SAEs give every latent a **single decoder direction**. If a real LLM
feature lives on a multi-dimensional manifold (circle, sphere, helix, temporal
cycle, …), the \(\ell_1\) / vector-sparsity objective prefers to **tile** that
manifold with many near-collinear atoms (feature splitting). SASA instead treats
a **decoder subspace (group)** as the unit of representation, sparsifies at the
**group** level with Top-\(s\), and uses a **nuclear-norm** penalty so each group
only keeps the rank it needs.

---

## 2. Multi-dimensional superposition (Section 3)

Paper model of an activation \(h \in \mathbb{R}^d\):

\[
h = \sum_{i=1}^{m} V_i z_i + \xi,
\quad |\{i : z_i \neq 0\}| \le s,
\quad \dim(V_i)=d_i.
\]

- Sparse: only a few features active per token.
- Features are subspaces \(V_i\), not single vectors.

Synthetic stand-in for this geometry: `scripts/run_synthetic_fig1.py`
(circle \(d_i=2\), sphere / helix \(d_i=3\) in ambient \(d=64\)).

Theory check on covering blow-up: `python -m theory.verify_covering`.

---

## 3. SASA model (Section 5)

### 3.1 Parameters

| Paper | Code (`sasa/model.py`) |
|---|---|
| \(K\) groups, rank \(r\), width \(m=Kr\) | `n_groups`, `group_rank`, `d_sae = n_groups * group_rank` |
| Encoder blocks \(E_k \in \mathbb{R}^{r \times d}\) | columns of `W_enc` reshaped to `(d, K, r)` |
| Decoder blocks \(D_k \in \mathbb{R}^{d \times r}\) | rows of `W_dec` reshaped to `(K, r, d)` |
| Top-\(s\) over group norms | `k_groups` + `_per_sample_topk_mask` |

GPT-2 paper recipe (Appendix B):

\[
(K, r, s) = (2048, 6, 10)
\quad\Rightarrow\quad m=12288,\ \ell_0 = s\cdot r = 60.
\]

### 3.2 Encode / gate / decode (Algorithm 2)

Paper:

1. \(p_k(h) = E_k h\)
2. \(T_s(h) =\) top-\(s\) groups by \(\|p_k(h)\|_2\)
3. \(a_k(h) = p_k(h)\) if \(k \in T_s\), else \(0\)
4. \(\hat h = \sum_k D_k a_k(h)\)
5. Feature intensity for group \(k\): \(\|a_k(h)\|_2\)

Code path:

```text
encode_with_hidden_pre / encode
  sae_in @ W_enc + b_enc          # all pre-activations
  .view(-1, n_groups, group_rank) # partition into groups  (p_k)
  groups.norm(dim=-1)             # ||p_k||_2
  _per_sample_topk_mask(...)      # Top-s gate
  groups * mask                   # block-sparse codes a_k
decode
  feature_acts @ W_dec + b_dec    # Σ D_k a_k
```

### 3.3 Training objective (Equation 9 + Appendix C)

Paper population / empirical objective:

\[
\min_{E,D}
\sum_i \|h_i - D a(h_i)\|_2^2
+ \lambda_{\mathrm{dim}} \sum_{k=1}^{K} \|D_k E_k\|_*
+ \lambda_{\mathrm{aux}} L_{\mathrm{aux}}.
\]

| Term | Paper | This repo |
|---|---|---|
| Reconstruction | \(\|h - Da(h)\|_2^2\) | `mse_loss` in `training_forward_pass` |
| Nuclear / rank | \(\|D_k E_k\|_*\) | `_batched_nuclear_norm` on each group's reconstruction map (see note below) |
| Dead-group aux | App C.1 residual Top-\(s_{\mathrm{aux}}\) | `calculate_aux_loss` |
| Decoder column norms | unit columns (analysis) | online column renorm of `W_dec` |

**Paper ↔ code note on the nuclear term.**
The paper regularizes the spectrum of \(W_k = D_k E_k\). Singular values of
\(D_k E_k\) equal those of the \(r\times r\) product formed from the matching
encoder/decoder blocks, which is what `_group_reconstruction_maps` +
`_batched_nuclear_norm` compute. The variational identity

\[
\|D_k E_k\|_* = \min_{D_k E_k = W_k}\tfrac12\bigl(\|D_k\|_F^2 + \|E_k\|_F^2\bigr)
\]

is why AdamW weight decay and the nuclear term together push unused group
dimensions toward zero (rank adaptation).

Auxiliary loss (dead groups):

1. Track rarely active units (`dead_neuron_mask` from SAELens).
2. Freeze residual \(r(h)=h-Da(h)\).
3. Re-encode residual with dead units, keep top-\(s_{\mathrm{aux}}\) (`k_aux`).
4. \(L_{\mathrm{aux}}=\|r(h)-D\tilde a(h)\|_2^2\).

---

## 4. Why this fixes splitting (Theorems 8 vs 11)

- **Standard SAE (Thm 8):** coordinate-wise \(\ell_1\) makes the true \(d_i\)-basis
  *unstable*; risk decreases along a path toward an exponential line cover.
- **SASA (Thm 11):** once \(r \ge d_i\) and Top-1 on a single-feature slice, a
  *single* block carrying the whole feature is the unique global minimizer
  (up to block index + rotation). Nuclear concavity makes fragmentation more
  expensive than consolidation.

See this empirically in `scripts/run_synthetic_fig1.py`: vector TopK SAEs
allocate many atoms to one manifold; SASA recovers one active group of rank
\(\approx d_i\).

---

## 5. Sample complexity (Section 6)

- Split SAE: needs \(N=\Omega((t/\varepsilon)^{d_i-1})\) atoms and coupon-collector
  samples to train all of them.
- SASA: subspace estimation, \(n = \tilde O(d_i^2 / \varepsilon^2)\) — polynomial
  in \(d_i\).

Empirically the paper trains GPT-2 SASA on **150M** tokens vs **300M** for the
standard SAE reference (Table 1).

---

## 6. End-to-end reproduction path

1. Read this walkthrough + Section 5 of the paper.
2. Run the synthetic Figure-1 demo (`scripts/run_synthetic_fig1.py`).
3. Inspect the shipped GPT-2 checkpoint under
   `checkpoints/topk_sasa_gpt2_l7_n2048_r6_k10/`.
4. Run core metrics / interpretability / temporal analysis (see README).
5. Retrain paper-scale GPT-2 with `python -m scripts.train_sasa` (defaults match
   Appendix B).

---

## 7. Hyperparameter cheat sheet (Appendix B)

| Setting | GPT-2 |
|---|---|
| Model / hook | `gpt2`, `blocks.7.hook_resid_pre` |
| \(d\) | 768 |
| \((K,r,s)\) | `(2048, 6, 10)` |
| Tokens | 150M OpenWebText (tokenized) |
| Context | 128 |
| Batch | 4096 tokens, buffer 128 |
| Optimizer | AdamW \(2\times10^{-4}\), wd \(10^{-3}\), \(\beta=(0.9,0.999)\) |
| Schedule | warmup 1000 steps, linear decay over 1/5 of training |
| Activation norm | `layer_norm` |
| Aux | \(\lambda_{\mathrm{aux}}=1\), \(s_{\mathrm{aux}}=512\) |
