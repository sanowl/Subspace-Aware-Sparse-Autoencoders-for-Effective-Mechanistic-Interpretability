"""
Figure 1 style synthetic experiment from the SASA paper.

Embed circle (di=2), sphere S^2 (di=3), and helix (di=3) in ambient d=64 with
5% noise. Fit a vector TopK SAE and TopK-SASA of total width 256, then measure
how many decoder atoms / groups are needed to cover each manifold.

This is the fastest way to see feature splitting vs subspace consolidation.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


SEED = 42


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def orthonormal_basis(d: int, di: int, device: torch.device) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(d, di, device=device))
    return q[:, :di]


def sample_circle(n: int, V: torch.Tensor, radius: float = 1.0) -> torch.Tensor:
    """Unit circle in a 2D subspace, scaled by radius."""
    theta = torch.rand(n, device=V.device) * 2 * math.pi
    z = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1) * radius
    return z @ V.T


def sample_sphere(n: int, V: torch.Tensor, radius: float = 1.0) -> torch.Tensor:
    """Uniform samples on S^2 inside a 3D subspace."""
    z = torch.randn(n, 3, device=V.device)
    z = z / z.norm(dim=-1, keepdim=True).clamp(min=1e-8) * radius
    return z @ V.T


def sample_helix(n: int, V: torch.Tensor, radius: float = 1.0, turns: float = 3.0) -> torch.Tensor:
    """Helix of intrinsic dim 3 living in a 3D subspace."""
    t = torch.rand(n, device=V.device) * turns * 2 * math.pi
    z = torch.stack(
        [
            radius * torch.cos(t),
            radius * torch.sin(t),
            (t / (turns * 2 * math.pi) - 0.5) * 2 * radius,
        ],
        dim=-1,
    )
    return z @ V.T


def add_noise(x: torch.Tensor, noise_frac: float = 0.05) -> torch.Tensor:
    rms = x.pow(2).mean().sqrt().clamp(min=1e-8)
    return x + noise_frac * rms * torch.randn_like(x)


@dataclass
class ManifoldSpec:
    name: str
    di: int
    sampler: Callable[[int, torch.Tensor], torch.Tensor]


MANIFOLDS = [
    ManifoldSpec("circle", 2, sample_circle),
    ManifoldSpec("sphere", 3, sample_sphere),
    ManifoldSpec("helix", 3, sample_helix),
]


class TopKSAE(nn.Module):
    """Standard vector TopK SAE (one decoder direction per latent)."""

    def __init__(self, d: int, n_latents: int, k: int):
        super().__init__()
        self.k = k
        self.W_enc = nn.Parameter(torch.randn(d, n_latents) / math.sqrt(d))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.W_dec = nn.Parameter(torch.randn(n_latents, d) / math.sqrt(d))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self._renorm()

    def _renorm(self) -> None:
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.W_enc + self.b_enc
        pre = F.relu(pre)
        vals, idx = pre.topk(self.k, dim=-1)
        acts = torch.zeros_like(pre)
        acts.scatter_(-1, idx, vals)
        return acts

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._renorm()
        acts = self.encode(x)
        recon = acts @ self.W_dec + self.b_dec
        return recon, acts


class TopKSASA(nn.Module):
    """Minimal TopK-SASA (Section 5) without SAELens."""

    def __init__(
        self,
        d: int,
        n_groups: int,
        group_rank: int,
        k_groups: int,
        nuclear_coefficient: float = 1e-2,
    ):
        super().__init__()
        self.n_groups = n_groups
        self.group_rank = group_rank
        self.k_groups = k_groups
        self.nuclear_coefficient = nuclear_coefficient
        m = n_groups * group_rank
        self.W_enc = nn.Parameter(torch.randn(d, m) / math.sqrt(d))
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.W_dec = nn.Parameter(torch.randn(m, d) / math.sqrt(d))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self._renorm()

    def _renorm(self) -> None:
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = x @ self.W_enc + self.b_enc
        groups = pre.view(-1, self.n_groups, self.group_rank)
        norms = groups.norm(dim=-1)
        _, idx = norms.topk(self.k_groups, dim=-1)
        mask = torch.zeros_like(norms)
        mask.scatter_(-1, idx, 1.0)
        active = groups * mask.unsqueeze(-1)
        acts = active.view(-1, self.n_groups * self.group_rank)
        return acts, norms * mask

    def nuclear_loss(self) -> torch.Tensor:
        d = self.W_enc.shape[0]
        enc = self.W_enc.view(d, self.n_groups, self.group_rank).permute(1, 0, 2)
        dec = self.W_dec.view(self.n_groups, self.group_rank, d)
        maps = dec @ enc  # (K, r, r); same σ as D_k E_k
        gram = maps @ maps.transpose(-1, -2)
        eigs = torch.linalg.eigvalsh(gram.float()).clamp(min=0)
        return eigs.sqrt().sum(dim=-1).mean()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._renorm()
        acts, group_acts = self.encode(x)
        recon = acts @ self.W_dec + self.b_dec
        return recon, acts, group_acts


def train_model(
    model: nn.Module,
    data: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    is_sasa: bool,
    device: torch.device,
) -> list[float]:
    loader = DataLoader(TensorDataset(data), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []
    it = iter(loader)
    pbar = tqdm(range(steps), desc=("SASA" if is_sasa else "TopK-SAE"), leave=False)
    for _ in pbar:
        try:
            (batch,) = next(it)
        except StopIteration:
            it = iter(loader)
            (batch,) = next(it)
        batch = batch.to(device)
        opt.zero_grad()
        if is_sasa:
            recon, _, _ = model(batch)
            mse = ((recon - batch) ** 2).sum(dim=-1).mean()
            loss = mse + model.nuclear_coefficient * model.nuclear_loss()
        else:
            recon, _ = model(batch)
            loss = ((recon - batch) ** 2).sum(dim=-1).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        pbar.set_postfix(loss=losses[-1])
    return losses


@torch.no_grad()
def count_topk_atoms(
    model: TopKSAE, data: torch.Tensor, cos_thresh: float = 0.85, act_thresh: float = 0.05
) -> int:
    """
    Count near-unique decoder atoms that fire on the manifold.
    Collinear atoms (cos > thresh) collapse to one cluster — still many clusters
    under splitting, vs one group under SASA.
    """
    acts = model.encode(data)
    usage = (acts > act_thresh).float().mean(dim=0)
    active_idx = (usage > 0.01).nonzero(as_tuple=False).view(-1)
    if active_idx.numel() == 0:
        return 0
    dec = F.normalize(model.W_dec[active_idx], dim=-1)
    # Greedy clustering by cosine similarity.
    assigned = torch.zeros(dec.shape[0], dtype=torch.bool, device=dec.device)
    clusters = 0
    for i in range(dec.shape[0]):
        if assigned[i]:
            continue
        clusters += 1
        sims = (dec @ dec[i]).abs()
        assigned |= sims >= cos_thresh
    return clusters


@torch.no_grad()
def count_sasa_groups(
    model: TopKSASA, data: torch.Tensor, act_thresh: float = 0.05
) -> tuple[int, float]:
    _, group_acts = model.encode(data)
    usage = (group_acts > act_thresh).float().mean(dim=0)
    active = (usage > 0.05).nonzero(as_tuple=False).view(-1)
    if active.numel() == 0:
        return 0, 0.0
    # Effective rank of the most-used active group via decoder SVD energy.
    top = int(usage.argmax())
    d = model.W_dec.shape[1]
    block = model.W_dec.view(model.n_groups, model.group_rank, d)[top]
    s = torch.linalg.svdvals(block.float())
    s = s / s.sum().clamp(min=1e-8)
    eff_rank = float((s > 0.05).sum().item())
    return int(active.numel()), eff_rank


def pca_plot(
    points: torch.Tensor,
    labels: torch.Tensor,
    title: str,
    path: Path,
) -> None:
    x = points.cpu().numpy()
    x = x - x.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    proj = x @ vt[:2].T
    fig, ax = plt.subplots(figsize=(4, 4))
    sc = ax.scatter(proj[:, 0], proj[:, 1], c=labels.cpu().numpy(), s=6, cmap="viridis")
    fig.colorbar(sc, ax=ax, fraction=0.046)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    results: dict = {"manifolds": {}, "config": vars(args)}

    for spec in MANIFOLDS:
        V = orthonormal_basis(args.d, spec.di, device)
        clean = spec.sampler(args.n_samples, V)
        data = add_noise(clean, args.noise_frac)
        # Concept parameter for coloring (first intrinsic coord proxy).
        concept = (clean @ V[:, 0]).detach()

        # Width 256 as in Figure 1. SASA uses groups of rank ~ di.
        width = args.width
        group_rank = max(spec.di, args.group_rank)
        n_groups = width // group_rank
        k_sae = args.k_sae
        k_groups = max(1, args.k_groups)

        topk = TopKSAE(args.d, width, k=k_sae).to(device)
        sasa = TopKSASA(
            args.d,
            n_groups=n_groups,
            group_rank=group_rank,
            k_groups=k_groups,
            nuclear_coefficient=args.nuclear_coefficient,
        ).to(device)

        train_model(topk, data, args.steps, args.batch_size, args.lr, False, device)
        train_model(sasa, data, args.steps, args.batch_size, args.lr, True, device)

        n_atoms = count_topk_atoms(topk, data)
        n_groups_active, eff_rank = count_sasa_groups(sasa, data)

        with torch.no_grad():
            recon_topk, acts_topk = topk(data)
            recon_sasa, _, gacts = sasa(data)
            # Color by argmax atom / group.
            atom_id = acts_topk.argmax(dim=-1)
            group_id = gacts.argmax(dim=-1)

        pca_plot(data, concept, f"{spec.name}: concept", out / f"{spec.name}_concept.png")
        pca_plot(
            data, atom_id.float(), f"{spec.name}: TopK SAE atoms", out / f"{spec.name}_topk.png"
        )
        pca_plot(
            data,
            group_id.float(),
            f"{spec.name}: SASA groups",
            out / f"{spec.name}_sasa.png",
        )

        mse_topk = float(((recon_topk - data) ** 2).mean().cpu())
        mse_sasa = float(((recon_sasa - data) ** 2).mean().cpu())

        entry = {
            "di": spec.di,
            "topk_atoms": n_atoms,
            "sasa_active_groups": n_groups_active,
            "sasa_top_group_eff_rank": eff_rank,
            "mse_topk": mse_topk,
            "mse_sasa": mse_sasa,
            "n_groups": n_groups,
            "group_rank": group_rank,
        }
        results["manifolds"][spec.name] = entry
        print(
            f"{spec.name:8s}  di={spec.di}  "
            f"TopK atoms≈{n_atoms:4d}  "
            f"SASA groups={n_groups_active} (eff_rank≈{eff_rank:.1f})  "
            f"MSE TopK={mse_topk:.4f} SASA={mse_sasa:.4f}"
        )

    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Wrote plots + results to {out}")
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--n-samples", type=int, default=8192)
    p.add_argument("--noise-frac", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--k-sae", type=int, default=4, help="Active latents for vector TopK SAE")
    p.add_argument("--k-groups", type=int, default=1, help="Active groups for SASA (paper slice uses 1)")
    p.add_argument("--group-rank", type=int, default=3, help="Minimum SASA group rank")
    p.add_argument("--nuclear-coefficient", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="outputs/synthetic_fig1")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
