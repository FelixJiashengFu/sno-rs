"""Command-line interface for `sno-rs`."""

from __future__ import annotations

import argparse
import time

import numpy as np

from sno_rs.models.sno import SymplecticFNO1d
from sno_rs.pde import PdeConfig, generate_dataset
from sno_rs.verify import check_self_adjoint, check_symplecticity


def _cmd_verify(boundary: str, sa_layers: int) -> None:
    model = SymplecticFNO1d(
        n_blocks=4,
        modes=12,
        width=16,
        sa_layers=sa_layers,
        mlp_hidden=(16, 16),
        activation="gelu",
        dt=0.01,
        boundary=boundary,  # type: ignore[arg-type]
        use_linear_term=True,
    )
    sa_rep = check_self_adjoint(model.fnos[0], nx=24, boundary=boundary)
    sym_rep = check_symplecticity(model, nx=16, boundary=boundary)
    print(
        f"SAFNO ({boundary}, L={sa_layers}): rel_asym={sa_rep.relative_asymmetry:.3e}, "
        f"eigs=[{sa_rep.min_eigenvalue:.3e}, {sa_rep.max_eigenvalue:.3e}], is_psd={sa_rep.is_psd}"
    )
    print(
        f"SNO Symplecticity ({boundary}): max_abs_err={sym_rep.max_abs_error:.3e}, "
        f"rel_err={sym_rep.relative_error:.3e}, dof={sym_rep.active_dim}"
    )


def _cmd_benchmark(samples: int, steps: int) -> None:
    pde = PdeConfig.wave(c=0.05, boundary="dirichlet", integrator="rk45")
    t0 = time.perf_counter()
    _ins, _tgts = generate_dataset(pde, num_samples=samples, nx=100, dt=0.001, seed=42)
    t_data = time.perf_counter() - t0
    print(f"Rust RK45 dataset generation ({samples} x 100): {t_data:.4f}s")

    model = SymplecticFNO1d(n_blocks=3, modes=32, width=64, sa_layers=3, boundary="dirichlet")
    eng = model.to_rust_engine(nx=100)
    u0 = np.random.default_rng(0).standard_normal((10, 2, 100), dtype=np.float32) * 0.1
    t1 = time.perf_counter()
    _ = eng.rollout(u0, steps=steps, record_steps=[steps])
    t_roll = time.perf_counter() - t1
    print(f"Rust SNO rollout (10 trials x {steps} steps): {t_roll:.4f}s")


def main() -> None:
    parser = argparse.ArgumentParser(prog="sno-rs", description="Symplectic Neural Operators with Rust")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Run self-adjointness and Jacobian symplecticity checks")
    p_ver.add_argument("--boundary", choices=["dirichlet", "periodic"], default="dirichlet")
    p_ver.add_argument("--sa-layers", type=int, default=3)

    p_bench = sub.add_parser("benchmark", help="Quick Rust data-gen and rollout smoke benchmark")
    p_bench.add_argument("--samples", type=int, default=2000)
    p_bench.add_argument("--steps", type=int, default=1000)

    args = parser.parse_args()
    if args.cmd == "verify":
        _cmd_verify(args.boundary, args.sa_layers)
    elif args.cmd == "benchmark":
        _cmd_benchmark(args.samples, args.steps)


if __name__ == "__main__":
    main()
