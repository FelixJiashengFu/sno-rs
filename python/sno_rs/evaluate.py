"""Long-horizon rollout evaluation against exact Rust PDE ground truth."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from sno_rs.models.sno import SymplecticFNO1d
from sno_rs.pde import (
    PdeConfig,
    calculate_energy,
    grid_dx,
    random_initial_condition,
    step_pde,
)


def evaluate_models_rollout(
    models: Dict[str, nn.Module],
    pde: PdeConfig,
    eval_steps: Sequence[int] = (1, 100, 500, 1000),
    n_trials: int = 10,
    nx: int = 100,
    dt: float = 0.001,
    max_degree: int = 20,
    scale: float = 1.0 / 3.0,
    seed: int = 0,
    use_rust_sno: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Evaluate one or more neural operators against exact PDE rollout.

    Returns ``{label: {"eval_steps": ..., "l2": (n_trials, k), "energy_rel": (n_trials, k)}}``.
    """
    eval_steps_list = [int(s) for s in eval_steps]
    max_step = max(eval_steps_list)
    dx = grid_dx(nx, pde.boundary)

    u0_batch = np.stack(
        [
            random_initial_condition(
                nx=nx,
                max_degree=max_degree,
                boundary=pde.boundary,
                scale=scale,
                seed=seed + t * 1009,
            ).astype(np.float32)
            for t in range(n_trials)
        ],
        axis=0,
    )

    results: Dict[str, Dict[str, np.ndarray]] = {}

    # Compute exact GT trajectories once if any PyTorch baseline needs them
    need_gt = any((not isinstance(m, SymplecticFNO1d)) or (not use_rust_sno) for m in models.values())
    gt_states = {}
    gt_energies = {}
    if need_gt:
        for trial in range(n_trials):
            q_gt = u0_batch[trial, 0].astype(np.float64).copy()
            p_gt = u0_batch[trial, 1].astype(np.float64).copy()
            gt_states[trial] = {}
            gt_energies[trial] = {}
            for step in range(1, max_step + 1):
                q_gt, p_gt = step_pde(pde, q_gt, p_gt, dt=dt)
                if step in eval_steps_list:
                    gt_states[trial][step] = (q_gt.copy(), p_gt.copy())
                    gt_energies[trial][step] = calculate_energy(pde, q_gt, p_gt, dx=dx)

    for label, model in models.items():
        if isinstance(model, SymplecticFNO1d) and use_rust_sno:
            eng = model.to_rust_engine(nx=nx)
            rep = eng.evaluate_against_pde(
                pde_name=pde.name,
                u0_batch=u0_batch,
                dt=dt,
                eval_steps=eval_steps_list,
                c=pde.c,
                mass_sq=pde.mass_sq,
                cubic=pde.cubic,
                focusing=pde.focusing,
                alpha=pde.alpha,
                boundary=pde.boundary,
                integrator=pde.integrator,
                domain_len=pde.domain_len,
            )
            results[label] = {
                "eval_steps": np.array(rep["eval_steps"], dtype=np.int64),
                "l2": rep["l2_errors"],
                "energy_rel": rep["energy_rel_errors"],
                "mass_rel": rep["mass_rel_errors"],
            }
            continue

        model.eval()
        dev = device if device is not None else next(model.parameters()).device
        l2_mat = np.zeros((n_trials, len(eval_steps_list)), dtype=np.float64)
        en_mat = np.zeros((n_trials, len(eval_steps_list)), dtype=np.float64)
        mass_mat = np.zeros((n_trials, len(eval_steps_list)), dtype=np.float64)
        m0_vec = np.sum(u0_batch.astype(np.float64) ** 2, axis=(1, 2)) * dx
        step_to_col = {s: idx for idx, s in enumerate(eval_steps_list)}

        state = torch.from_numpy(u0_batch).to(dev)
        with torch.no_grad():
            for step in range(1, max_step + 1):
                state = model(state)
                if step in step_to_col:
                    col = step_to_col[step]
                    arr = state.detach().cpu().numpy().astype(np.float64)
                    for trial in range(n_trials):
                        q_m, p_m = arr[trial, 0], arr[trial, 1]
                        q_gt, p_gt = gt_states[trial][step]
                        e_gt = gt_energies[trial][step]
                        e_m = calculate_energy(pde, q_m, p_m, dx=dx)
                        l2_mat[trial, col] = float(
                            np.sqrt(np.sum((q_m - q_gt) ** 2) + np.sum((p_m - p_gt) ** 2))
                        )
                        en_mat[trial, col] = abs(e_m - e_gt) / (abs(e_gt) + 1e-12)
                        m_m = float(np.sum(q_m ** 2 + p_m ** 2) * dx)
                        mass_mat[trial, col] = abs(m_m - m0_vec[trial]) / (abs(m0_vec[trial]) + 1e-12)

        results[label] = {
            "eval_steps": np.array(eval_steps_list, dtype=np.int64),
            "l2": l2_mat,
            "energy_rel": en_mat,
            "mass_rel": mass_mat,
        }

    return results


def format_evaluation_summary(
    results: Dict[str, Dict[str, np.ndarray]], metric: str = "l2"
) -> str:
    """Render a compact ASCII summary table (mean ± std across trials)."""
    labels = list(results.keys())
    steps = results[labels[0]]["eval_steps"]
    lines: List[str] = []
    header = ["Step"] + labels
    rows = []
    for col, s in enumerate(steps):
        row = [str(int(s))]
        for lbl in labels:
            vals = results[lbl][metric][:, col]
            row.append(f"{vals.mean():.3e} ± {vals.std(ddof=1) if len(vals) > 1 else 0.0:.2e}")
        rows.append(row)

    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    lines.append(" | ".join(h.ljust(w) for h, w in zip(header, widths)))
    lines.append("-+-".join("-" * w for w in widths))
    for r in rows:
        lines.append(" | ".join(c.ljust(w) for c, w in zip(r, widths)))
    return "\n".join(lines)
