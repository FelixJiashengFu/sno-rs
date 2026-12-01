"""Training loop with AdamW, cosine scheduling, and multi-device support (CUDA/MPS/CPU)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sno_rs.pde import PdeConfig, generate_dataset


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
    log_every: int = 10


def train_model(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    cfg: TrainConfig = TrainConfig(),
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train any 1D neural operator on `(inputs, targets)` arrays of shape `(N, 2, nx)`."""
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
            pred = model(xb)
            loss = criterion(pred, yb)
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
                te_sum += float(criterion(model(xb), yb).item())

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
    """Convenience helper: generate dataset in Rust and train `model`."""
    inputs, targets = generate_dataset(
        pde=pde, num_samples=num_samples, nx=nx, dt=dt, seed=train_cfg.seed
    )
    return train_model(model, inputs, targets, cfg=train_cfg, verbose=verbose)
