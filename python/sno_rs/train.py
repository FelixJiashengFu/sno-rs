"""Training loop with multi-step rollout loss, physics-informed penalties, and cosine scheduling."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sno_rs.pde import PdeConfig, generate_dataset, generate_trajectory_dataset, grid_dx


def select_device(preferred: Optional[str] = None) -> torch.device:
    if preferred is not None and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-6
    grad_clip: Optional[float] = 1.0
    test_fraction: float = 0.1
    device: str = "auto"
    seed: int = 42
    rollout_k: int = 1
    energy_weight: float = 0.0
    mass_weight: float = 0.0
    log_every: int = 10


def _torch_apply_d2(u: torch.Tensor, dx: float, boundary: str) -> torch.Tensor:
    inv_dx2 = 1.0 / (dx * dx)
    if boundary == "dirichlet":
        out = torch.zeros_like(u)
        out[..., 1:-1] = (u[..., 2:] - 2.0 * u[..., 1:-1] + u[..., :-2]) * inv_dx2
        return out
    return (torch.roll(u, shifts=-1, dims=-1) - 2.0 * u + torch.roll(u, shifts=1, dims=-1)) * inv_dx2


def _torch_hamiltonian_energy(u: torch.Tensor, pde: PdeConfig) -> torch.Tensor:
    """Differentiable discrete SBP Hamiltonian energy for each sample in batch ``u: [B, 2, nx]``."""
    q = u[:, 0, :]
    p = u[:, 1, :]
    dx = grid_dx(u.shape[-1], pde.boundary, pde.domain_len)
    if pde.name in ("wave", "maxwell_canonical"):
        d2q = _torch_apply_d2(q, dx, pde.boundary)
        return 0.5 * dx * torch.sum(p * p - (pde.c ** 2) * q * d2q, dim=-1)
    if pde.name == "klein_gordon":
        d2q = _torch_apply_d2(q, dx, pde.boundary)
        sign = -1.0 if pde.focusing else 1.0
        pot = sign * (0.5 * pde.mass_sq * q * q + 0.25 * pde.cubic * (q ** 4))
        return dx * torch.sum(0.5 * p * p - 0.5 * (pde.c ** 2) * q * d2q + pot, dim=-1)
    if pde.name == "sine_gordon":
        d2q = _torch_apply_d2(q, dx, pde.boundary)
        pot = pde.mass_sq * (1.0 - torch.cos(q))
        return dx * torch.sum(0.5 * p * p - 0.5 * (pde.c ** 2) * q * d2q + pot, dim=-1)
    if pde.name == "schrodinger":
        d2q = _torch_apply_d2(q, dx, pde.boundary)
        d2p = _torch_apply_d2(p, dx, pde.boundary)
        mag2 = q * q + p * p
        kin = -0.5 * pde.alpha * (q * d2q + p * d2p)
        pot = 0.25 * pde.cubic * mag2 * mag2
        return dx * torch.sum(kin + pot, dim=-1)
    return 0.5 * pde.c * dx * torch.sum(q * q + p * p, dim=-1)


def _compute_loss(
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    criterion: nn.Module,
    cfg: TrainConfig,
    pde: Optional[PdeConfig],
) -> torch.Tensor:
    # Single-step target: (B, 2, nx)
    if yb.ndim == 3:
        pred = model(xb)
        loss = criterion(pred, yb)
        if cfg.energy_weight > 0.0 and pde is not None:
            e_pred = _torch_hamiltonian_energy(pred, pde)
            e_tgt = _torch_hamiltonian_energy(yb, pde)
            loss = loss + cfg.energy_weight * torch.mean((e_pred - e_tgt) ** 2)
        if cfg.mass_weight > 0.0:
            m_pred = torch.sum(pred[:, 0] ** 2 + pred[:, 1] ** 2, dim=-1)
            m_tgt = torch.sum(yb[:, 0] ** 2 + yb[:, 1] ** 2, dim=-1)
            loss = loss + cfg.mass_weight * torch.mean(((m_pred - m_tgt) / (m_tgt + 1e-8)) ** 2)
        return loss

    # Multi-step trajectory target: (B, K, 2, nx)
    k_steps = yb.shape[1]
    state = xb
    loss = xb.new_zeros(())
    e0 = _torch_hamiltonian_energy(xb, pde) if (cfg.energy_weight > 0.0 and pde is not None) else None
    m0 = torch.sum(xb[:, 0] ** 2 + xb[:, 1] ** 2, dim=-1) if cfg.mass_weight > 0.0 else None

    for k in range(k_steps):
        state = model(state)
        loss = loss + criterion(state, yb[:, k])
        if e0 is not None and pde is not None:
            ek = _torch_hamiltonian_energy(state, pde)
            loss = loss + cfg.energy_weight * torch.mean((ek - e0) ** 2)
        if m0 is not None:
            mk = torch.sum(state[:, 0] ** 2 + state[:, 1] ** 2, dim=-1)
            loss = loss + cfg.mass_weight * torch.mean(((mk - m0) / (m0 + 1e-8)) ** 2)

    return loss / float(k_steps)


def train_model(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    cfg: TrainConfig = TrainConfig(),
    pde: Optional[PdeConfig] = None,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train any 1D neural operator on single-step ``(N, 2, nx)`` or multi-step ``(N, K, 2, nx)`` targets."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = select_device(cfg.device)
    model = model.to(device)

    n_total = len(inputs)
    n_test = max(1, int(round(n_total * cfg.test_fraction)))
    n_train = n_total - n_test

    perm = np.random.default_rng(cfg.seed).permutation(n_total)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]

    x_tr = torch.from_numpy(np.ascontiguousarray(inputs[tr_idx])).float()
    y_tr = torch.from_numpy(np.ascontiguousarray(targets[tr_idx])).float()
    x_te = torch.from_numpy(np.ascontiguousarray(inputs[te_idx])).float()
    y_te = torch.from_numpy(np.ascontiguousarray(targets[te_idx])).float()

    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=cfg.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    criterion = nn.MSELoss()

    history: Dict[str, List[float]] = {"train_loss": [], "test_loss": [], "epoch_sec": []}
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_sum = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _compute_loss(model, xb, yb, criterion, cfg, pde)
            loss.backward()
            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            tr_sum += float(loss.item())
        scheduler.step()

        model.eval()
        te_sum = 0.0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                te_sum += float(_compute_loss(model, xb, yb, criterion, cfg, pde).item())

        tr_loss = tr_sum / max(1, len(train_loader))
        te_loss = te_sum / max(1, len(test_loader))
        dt_ep = time.perf_counter() - t0
        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)
        history["epoch_sec"].append(dt_ep)

        if verbose and (epoch % cfg.log_every == 0 or epoch == 1 or epoch == cfg.epochs):
            print(
                f"Epoch {epoch:3d}/{cfg.epochs} | train={tr_loss:.3e} | test={te_loss:.3e} | {dt_ep:.2f}s"
            )

    return history


def generate_and_train(
    model: nn.Module,
    pde: PdeConfig,
    num_samples: int = 8000,
    nx: int = 100,
    dt: float = 0.001,
    train_cfg: TrainConfig = TrainConfig(),
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Convenience helper: generate single-step or multi-step dataset in Rust and train ``model``."""
    if train_cfg.rollout_k > 1:
        inputs, targets = generate_trajectory_dataset(
            pde=pde, num_samples=num_samples, rollout_k=train_cfg.rollout_k, nx=nx, dt=dt, seed=train_cfg.seed
        )
    else:
        inputs, targets = generate_dataset(
            pde=pde, num_samples=num_samples, nx=nx, dt=dt, seed=train_cfg.seed
        )
    return train_model(model, inputs, targets, cfg=train_cfg, pde=pde, verbose=verbose)
