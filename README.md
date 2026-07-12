# SASA: Subspace-Aware Sparse Autoencoders

Close reproduction of
[Subspace-Aware Sparse Autoencoders for Effective Mechanistic Interpretability](https://arxiv.org/abs/2606.06333)
(Dalili & Mahdavi, 2026).

Standard SAEs give each feature one decoder direction. SASA learns a small
decoder **subspace** per feature, keeps only the top groups active (Top-s on
group norms), and regularizes those subspaces with a nuclear-norm penalty so
multi-dimensional concepts stay consolidated instead of splitting.

Upstream author code: [arshandalili/sasa](https://github.com/arshandalili/sasa).
Paper ↔ code map: [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Layout

```
docs/WALKTHROUGH.md     Equation → code map (read this first)
sasa/                   TopK-SASA model (Section 5 / Algorithms 1–2)
scripts/train_sasa.py   Paper-scale GPT-2 training (Appendix B)
scripts/run_synthetic_fig1.py   Figure-1 style synthetic manifolds
eval/                   Core + interpretability metrics
analysis/               Temporal / geography / decoder-cluster analysis
theory/                 Covering-number verification
checkpoints/            Pretrained GPT-2 layer-7 SASA (K=2048, r=6, s=10)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`SASA_CACHE_ROOT` sets where HuggingFace, W&B, and temporary files are cached
(default: `~/.cache/sasa`).

## Learn the paper (recommended order)

### 1. Read the walkthrough

Open [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md). It ties Section 5, Eq. (9), and
Algorithms 1–2 to the exact functions in `sasa/model.py`.

### 2. Synthetic Figure 1 (splitting vs consolidation)

Embeds a circle (\(d_i=2\)), sphere, and helix (\(d_i=3\)) in ambient \(d=64\)
with 5% noise, then fits a vector TopK SAE and SASA at width 256:

```bash
python -m scripts.run_synthetic_fig1 --out-dir outputs/synthetic_fig1
```

Expect vector TopK to need many near-collinear atoms per manifold, while SASA
recovers roughly **one active group** with effective rank \(\approx d_i\).

### 3. Covering-number theory check

```bash
python -m theory.verify_covering
```

### 4. Use the shipped GPT-2 checkpoint

Pretrained weights live in
`checkpoints/topk_sasa_gpt2_l7_n2048_r6_k10/` (layer 7 residual stream).

Reconstruction / faithfulness (KL, CE, explained variance, L0) vs the standard
`gpt2-small-res-jb` SAE:

```bash
python -m eval.run_core \
  --topk-sasa-dir checkpoints/topk_sasa_gpt2_l7_n2048_r6_k10 \
  --hook blocks.7.hook_resid_pre
```

Sparse-probing style interpretability:

```bash
python -m eval.run_interpretability \
  --manifold-sae-dir checkpoints/topk_sasa_gpt2_l7_n2048_r6_k10 \
  --baseline-sae-release gpt2-small-res-jb \
  --model-name gpt2
```

Temporal subspace geometry (Section 7.3 style):

```bash
python -m analysis.temporal_subspace
```

Decoder redundancy / clustering:

```bash
python -m analysis.cluster_decoders \
  --sae-dir checkpoints/topk_sasa_gpt2_l7_n2048_r6_k10
```

## Paper-scale GPT-2 training (Appendix B)

Defaults already match the paper: GPT-2, `blocks.7.hook_resid_pre`,
`(K,r,s)=(2048,6,10)`, **150M** OpenWebText tokens, context 128, AdamW
\(2\times10^{-4}\) / weight decay \(10^{-3}\).

```bash
python -m scripts.train_sasa \
  --save-dir checkpoints \
  --no-wandb
```

Equivalent explicit command:

```bash
python -m scripts.train_sasa \
  --model-name gpt2 \
  --hook-name blocks.7.hook_resid_pre \
  --d-in 768 \
  --n-groups 2048 --group-rank 6 --k-groups 10 \
  --dataset apollo-research/Skylion007-openwebtext-tokenizer-gpt2 --tokenized \
  --training-tokens 150000000 \
  --context-size 128 \
  --batch-size-tokens 4096 \
  --lr 2e-4 --weight-decay 1e-3 \
  --save-dir checkpoints
```

Mistral-7B (Appendix B): hook `blocks.8.hook_resid_pre`, `(K,r,s)=(4096,8,10)`,
500M Pile tokens, context 512 — override the CLI flags accordingly.

## Citation

```bibtex
@article{dalili2026sasa,
  title={Subspace-Aware Sparse Autoencoders for Effective Mechanistic Interpretability},
  author={Dalili, Seyed Arshan and Mahdavi, Mehrdad},
  journal={arXiv preprint arXiv:2606.06333},
  year={2026}
}
```
