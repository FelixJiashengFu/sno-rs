#!/usr/bin/env python3
"""Generate v0.2 publication figures (fig5 & fig6) from benchmarks/results_v2.json and live physics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sno_rs import (
    PdeConfig,
    calculate_energy,
    exact_sine_gordon_breather,
    grid_dx,
    rollout_pde,
    x_grid,
)

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "docs" / "figures"
RESULTS_V2_PATH = ROOT / "benchmarks" / "results_v2.json"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fcfdff",
        "savefig.dpi": 300,
    }
)


def generate_fig5(res: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), constrained_layout=True)

    # Panel (a): Differentiable Exact Spectral Folding training step speedup
    ax = axes[0]
    e1 = res["exp1_folding_training_speedup"]["rows"]
    widths = [r["width"] for r in e1]
    t_u = [r["unfolded_step_ms"] for r in e1]
    t_f = [r["folded_step_ms"] for r in e1]
    sps = [r["speedup"] for r in e1]
    x = np.arange(len(widths))
    w = 0.34
    ax.bar(x - w / 2, t_u, width=w, color="#64748b", label="PyTorch Unfolded (fwd+bwd)")
    b2 = ax.bar(x + w / 2, t_f, width=w, color="#0f8b6d", label="PyTorch Folded (fwd+bwd)")
    for i, (bar, sp) in enumerate(zip(b2, sps)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(t_u) * 0.02,
            f"{sp:.1f}×",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0f7466",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"W={wd}\n({r['real_params']:,} p)" for wd, r in zip(widths, e1)], fontsize=8.5)
    ax.set_ylabel("Step Time: fwd + bwd + AdamW (ms)", fontsize=9.5)
    ax.set_title("(a) Folded Training Speedup (Zero Approx.)", fontsize=10.4, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.94)

    # Panel (b): Symplectic composition splitting convergence order
    ax = axes[1]
    e2 = res["exp2_composition_order"]
    styles = [
        ("sequential", "#c0392b", "o", "Sequential (1st order)"),
        ("strang", "#d97706", "s", "Strang (2nd order, rev.)"),
        ("yoshida4", "#1b5e91", "^", "Yoshida4 (4th order, rev.)"),
    ]
    for key, col, mk, lbl in styles:
        dts = np.array(e2[key]["dts"])
        errs = np.array(e2[key]["splitting_l2_errors"])
        avg_ord = float(np.mean(e2[key]["empirical_orders"]))
        ax.loglog(dts, errs, marker=mk, lw=2.1, ms=5.8, color=col, label=f"{lbl} [p≈{avg_ord:.2f}]")
    ax.set_xticks(dts)
    ax.set_xticklabels([f"{d:g}" for d in dts], fontsize=8.8)
    ax.minorticks_off()
    ax.set_xlabel("Step Size Δt (fixed T = 0.4)", fontsize=9.5)
    ax.set_ylabel("Splitting Error ||Φ(T) − Φ_ref(T)||₂", fontsize=9.5)
    ax.set_title("(b) Composition Order (0 Extra Params)", fontsize=10.4, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.94)

    # Panel (c): Zero-shot resolution transfer (trained at nx=64)
    ax = axes[2]
    e5 = res["exp5_zero_shot_superres"]["rows"]
    nxs = [r["nx"] for r in e5]
    l2s = [r["grid_norm_l2_step500"] for r in e5]
    des = [r["rel_energy_err_step500"] for r in e5]
    ax.plot(nxs, l2s, "o-", lw=2.2, ms=6.2, color="#1b5e91", label="L²/√nx (step 500)")
    ax.plot(nxs, des, "s--", lw=2.0, ms=5.8, color="#0f8b6d", label="|ΔH / H₀| (step 500)")
    ax.axvline(64, color="#64748b", ls=":", lw=1.3, label="Trained nx = 64")
    ax.set_xticks(nxs)
    ax.set_yscale("log")
    ax.set_xlabel("Evaluation Grid Resolution nx", fontsize=9.5)
    ax.set_ylabel("Normalized Error (log scale)", fontsize=9.5)
    ax.set_title("(c) Zero-Shot Super-Resolution Transfer", fontsize=10.4, fontweight="bold")
    ax.legend(loc="center right", fontsize=8.0, framealpha=0.94)

    fig.suptitle(
        "sno-rs v0.2: Differentiable Exact Spectral Folding, Symmetric Compositions & Discretization Invariance",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.savefig(FIGURES_DIR / "fig5_folding_and_compositions.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def generate_fig6(res: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), constrained_layout=True)

    # Panel (a): Cubic NLS U(1) Noether Mass Drift across 1,000 steps
    ax = axes[0, 0]
    e3 = res["exp3_cubic_nls_u1"]["rollout"]
    steps = np.array([1, 100, 500, 1000])
    s_keys = ["1", "100", "500", "1000"]
    styles_nls = [
        ("U1-SNO (ours)", "#0f8b6d", "o", "-", 2.5),
        ("SNO-FFT (strang)", "#1b5e91", "s", "-", 2.0),
        ("NonSymp-Shear", "#d97706", "^", "--", 1.9),
        ("Residual-FNO", "#c0392b", "D", "-", 2.0),
    ]
    for name, col, mk, ls, lw in styles_nls:
        vals = [max(e3[name][sk]["mass_rel_mean"], 1e-8) for sk in s_keys]
        ax.plot(steps, vals, marker=mk, ls=ls, color=col, lw=lw, ms=5.8, label=name)
    ax.set_yscale("log")
    ax.set_xticks(steps)
    ax.set_xlabel("Rollout Step (Cubic NLS, Δt = 0.002)", fontsize=9.5)
    ax.set_ylabel("U(1) Mass Drift |ΔM / M₀|", fontsize=9.5)
    ax.set_title("(a) Cubic NLS · Exact U(1) Noether Mass Conservation", fontsize=10.5, fontweight="bold")
    ax.legend(loc="center right", fontsize=8.0, framealpha=0.94)

    # Panel (b): Sine-Gordon 1,000-step Energy Drift across 7 matched-param models
    ax = axes[0, 1]
    e4 = res["exp4_sine_gordon"]["rollout"]
    styles_sg = [
        ("SNO-DST (strang, k=4+H)", "#0f8b6d", "o", "-", 2.4),
        ("SNO-DST (strang, k=4)", "#1b5e91", "s", "-", 2.1),
        ("SNO-DST (strang, k=1)", "#3b82f6", "^", "--", 1.8),
        ("SNO-DST (seq, k=1)", "#6366f1", "v", ":", 1.8),
        ("Residual-FNO", "#c0392b", "D", "-", 2.0),
        ("CNO-Residual", "#d97706", "P", "--", 1.9),
        ("DeepONet-Residual", "#64748b", "X", ":", 1.8),
    ]
    for name, col, mk, ls, lw in styles_sg:
        vals = [max(e4[name][sk]["energy_rel_mean"], 1e-6) for sk in s_keys]
        ax.plot(steps, vals, marker=mk, ls=ls, color=col, lw=lw, ms=5.2, label=name)
    ax.set_yscale("log")
    ax.set_xticks(steps)
    ax.set_xlabel("Rollout Step (Sine–Gordon, Δt = 0.002)", fontsize=9.5)
    ax.set_ylabel("Relative Energy Drift |ΔH / H₀|", fontsize=9.5)
    ax.set_title("(b) Sine–Gordon · Multi-Step Loss & Baseline Ablation", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.94, ncol=2)

    # Panel (c): Analytical Sine-Gordon Standing Breather Soliton (Rust Yoshida6)
    ax = axes[1, 0]
    L = 32.0
    nx_b = 256
    dt_b = 0.01
    steps_b = 1100
    x = x_grid(nx_b, "dirichlet", domain_len=L)
    qb0, pb0 = exact_sine_gordon_breather(x, t=0.0, c=1.0, mass=1.0, omega=0.6, x0=L / 2.0)
    pde_b = PdeConfig.sine_gordon(c=1.0, mass_sq=1.0, boundary="dirichlet", integrator="yoshida6", domain_len=L)
    qh, ph = rollout_pde(pde_b, qb0, pb0, dt=dt_b, steps=steps_b, integrator="yoshida6")
    im = ax.imshow(
        qh.T,
        origin="lower",
        aspect="auto",
        extent=[0.0, steps_b * dt_b, 0.0, L],
        cmap="RdBu_r",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("q(x, t)", fontsize=8.8)
    ax.set_xlabel("Time t (Rust Yoshida6, Δt = 0.01, full cycle)", fontsize=9.5)
    ax.set_ylabel("x ∈ [0, 32]", fontsize=9.5)
    ax.set_title("(c) Sine–Gordon Standing Breather Soliton", fontsize=10.5, fontweight="bold")

    # Panel (d): Yoshida-6 vs Yoshida-4 vs Verlet energy drift on Sine-Gordon
    ax = axes[1, 1]
    dx_b = grid_dx(nx_b, "dirichlet", domain_len=L)
    s_idx = np.arange(0, steps_b + 1, 20)
    t_axis = s_idx * dt_b
    for integ, col, ls, lbl in [
        ("verlet", "#d97706", ":", "Verlet (2nd order)"),
        ("yoshida4", "#1b5e91", "--", "Yoshida4 (4th order)"),
        ("yoshida6", "#0f8b6d", "-", "Yoshida6 (6th order, 7-stage)"),
    ]:
        qhi, phi = rollout_pde(pde_b, qb0, pb0, dt=dt_b, steps=steps_b, integrator=integ)
        e0 = calculate_energy(pde_b, qhi[0], phi[0], dx=dx_b)
        ed = [max(abs(calculate_energy(pde_b, qhi[k], phi[k], dx=dx_b) - e0) / abs(e0), 1e-16) for k in s_idx]
        ax.semilogy(t_axis, ed, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_ylim(5e-17, 5e-5)
    ax.set_xlabel("Time t (Breather, Δt = 0.01, L = 32)", fontsize=9.5)
    ax.set_ylabel("Relative Energy Drift |ΔH / H₀|", fontsize=9.5)
    ax.set_title("(d) Symplectic Order Ladder on Nonlinear Soliton", fontsize=10.5, fontweight="bold")
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.27), fontsize=8.2, framealpha=0.95)

    fig.suptitle(
        "U(1)-Equivariant Operator, Nonlinear Sine–Gordon Soliton & 6th-Order Yoshida Symplectic Integrator",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.savefig(FIGURES_DIR / "fig6_u1_nls_and_sine_gordon.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULTS_V2_PATH.read_text(encoding="utf-8"))
    generate_fig5(res)
    generate_fig6(res)
    print("Generated v0.2 figures:", sorted(p.name for p in FIGURES_DIR.glob("fig[56]_*.png")))


if __name__ == "__main__":
    main()
