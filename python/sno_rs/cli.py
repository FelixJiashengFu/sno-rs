"""Command-line interface for ``sno-rs``."""

from __future__ import annotations

import argparse
import time

import numpy as np

from sno_rs.models.sno import SymplecticFNO1d
from sno_rs.models.u1_sno import U1EquivariantSNO1d
from sno_rs.pde import PdeConfig, generate_dataset
from sno_rs.verify import (
    check_folding_parity,
    check_inverse_consistency,
    check_self_adjoint,
    check_symplectic_spectrum,
    check_symplecticity,
    check_time_reversibility,
    check_u1_mass_conservation,
)


def _cmd_verify(boundary: str, sa_layers: int, composition: str, folded: bool) -> None:
    model = SymplecticFNO1d(
        n_blocks=3,
        modes=12,
        width=16,
        sa_layers=sa_layers,
        mlp_hidden=(16, 16),
        activation="gelu",
        dt=0.02,
        boundary=boundary,  # type: ignore[arg-type]
        use_linear_term=True,
        composition=composition,  # type: ignore[arg-type]
        folded=folded,
    )
    sa_rep = check_self_adjoint(model.fnos[0], nx=24, boundary=boundary)
    sym_rep = check_symplecticity(model, nx=16, boundary=boundary)
    spec_rep = check_symplectic_spectrum(model, nx=16, boundary=boundary)
    fold_rep = check_folding_parity(model.fnos[0], nx=24)
    inv_err = check_inverse_consistency(model, nx=24)
    rev_err = check_time_reversibility(model, nx=24) if composition != "sequential" else float("nan")

    u1 = U1EquivariantSNO1d(
        n_blocks=2, modes=12, width=8, sa_layers=3, dt=0.02, boundary=boundary, composition="strang"  # type: ignore[arg-type]
    )
    u1_drift = check_u1_mass_conservation(u1, steps=50, nx=24)

    print(
        f"SAFNO ({boundary}, L={sa_layers}, folded={folded}): rel_asym={sa_rep.relative_asymmetry:.3e}, "
        f"eigs=[{sa_rep.min_eigenvalue:.3e}, {sa_rep.max_eigenvalue:.3e}], is_psd={sa_rep.is_psd}"
    )
    print(
        f"Folding parity (fwd/grad): {fold_rep.max_forward_error:.3e} / {fold_rep.max_grad_error:.3e}"
    )
    print(
        f"SNO Symplecticity ({boundary}, {composition}): max_abs={sym_rep.max_abs_error:.3e}, "
        f"det_err={sym_rep.det_error:.3e}, eig_pair={spec_rep.max_pairing_error:.3e}, dof={sym_rep.active_dim}"
    )
    print(f"Inverse err: {inv_err:.3e} | Time-reversibility err: {rev_err:.3e}")
    print(f"U(1)-Equivariant SNO 50-step max mass drift: {u1_drift:.3e}")


def _cmd_benchmark(samples: int, steps: int, composition: str) -> None:
    pde = PdeConfig.wave(c=0.05, boundary="dirichlet", integrator="yoshida4")
    t0 = time.perf_counter()
    _ins, _tgts = generate_dataset(pde, num_samples=samples, nx=100, dt=0.001, seed=42)
    t_data = time.perf_counter() - t0
    print(f"Rust Yoshida4 dataset generation ({samples} x 100): {t_data:.4f}s")

    model = SymplecticFNO1d(
        n_blocks=3, modes=32, width=64, sa_layers=3, boundary="dirichlet", composition=composition  # type: ignore[arg-type]
    )
    eng = model.to_rust_engine(nx=100)
    u0 = np.random.default_rng(0).standard_normal((10, 2, 100), dtype=np.float32) * 0.1
    t1 = time.perf_counter()
    _ = eng.rollout(u0, steps=steps, record_steps=[steps])
    t_roll = time.perf_counter() - t1
    print(f"Rust SNO rollout ({composition}, 10 trials x {steps} steps): {t_roll:.4f}s")


def main() -> None:
    parser = argparse.ArgumentParser(prog="sno-rs", description="Symplectic Neural Operators with Rust")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Run self-adjointness, symplecticity, folding, and U(1) checks")
    p_ver.add_argument("--boundary", choices=["dirichlet", "periodic"], default="dirichlet")
    p_ver.add_argument("--sa-layers", type=int, default=3)
    p_ver.add_argument("--composition", choices=["sequential", "strang", "yoshida4"], default="strang")
    p_ver.add_argument("--folded", action="store_true")

    p_bench = sub.add_parser("benchmark", help="Quick Rust data-gen and rollout smoke benchmark")
    p_bench.add_argument("--samples", type=int, default=2000)
    p_bench.add_argument("--steps", type=int, default=1000)
    p_bench.add_argument("--composition", choices=["sequential", "strang", "yoshida4"], default="sequential")

    args = parser.parse_args()
    if args.cmd == "verify":
        _cmd_verify(args.boundary, args.sa_layers, args.composition, args.folded)
    elif args.cmd == "benchmark":
        _cmd_benchmark(args.samples, args.steps, args.composition)


if __name__ == "__main__":
    main()
