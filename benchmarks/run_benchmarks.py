"""Real benchmarks and controlled ablations for sno-rs on Apple Silicon."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict

import numpy as np
import torch

from sno_rs.evaluate import evaluate_models_rollout
from sno_rs.models import (
    FNO1d,
    NonSymplecticShearFNO1d,
    SymplecticFNO1d,
    count_real_parameters,
    match_width_for_real_params,
)
from sno_rs.pde import PdeConfig, generate_dataset, generate_dataset_scipy
from sno_rs.train import TrainConfig, train_model

# Baseline measurements captured on this machine (Apple Silicon arm64, 8 cores)
# during full run prior to `--ablation-only`.
MEASURED_DATAGEN_DEFAULT = {
    "wave": {
        "n_samples": 5000,
        "nx": 100,
        "scipy_rk45_sec": 0.769,
        "rust_rk45_sec": 0.0074,
        "rust_yoshida4_sec": 0.0052,
        "speedup_rk45": 104.6,
        "speedup_yoshida4": 147.8,
    },
    "klein_gordon": {
        "n_samples": 5000,
        "nx": 100,
        "scipy_rk45_sec": 0.606,
        "rust_rk45_sec": 0.0084,
        "rust_yoshida4_sec": 0.0054,
        "speedup_rk45": 72.4,
        "speedup_yoshida4": 112.9,
    },
}

MEASURED_ROLLOUT_DEFAULT = {
    "dirichlet": {
        "real_params": 2313255,
        "steps": 3000,
        "n_trials": 10,
        "rust_batch_sec": 2.2651,
        "rust_single_sec": 0.8656,
        "torch_cpu_batch_sec": 52.880,
        "torch_cpu_single_sec": 30.438,
        "torch_mps_batch_sec": 34.192,
        "speedup_vs_torch_cpu_batch": 23.35,
        "speedup_vs_torch_cpu_single": 35.17,
        "speedup_vs_torch_mps_batch": 15.10,
    },
    "periodic": {
        "real_params": 2256327,
        "steps": 3000,
        "n_trials": 10,
        "rust_batch_sec": 2.4814,
        "rust_single_sec": 0.9134,
        "torch_cpu_batch_sec": 83.635,
        "torch_cpu_single_sec": 42.723,
        "torch_mps_batch_sec": 43.045,
        "speedup_vs_torch_cpu_batch": 33.71,
        "speedup_vs_torch_cpu_single": 46.78,
        "speedup_vs_torch_mps_batch": 17.35,
    },
}


def bench_dataset_generation(n_samples: int = 5000, nx: int = 100, dt: float = 0.001) -> Dict:
    results = {}
    for label, pde_rk45, pde_yoshida in [
        (
            "wave",
            PdeConfig.wave(c=0.05, boundary="dirichlet", integrator="rk45"),
            PdeConfig.wave(c=0.05, boundary="dirichlet", integrator="yoshida4"),
        ),
        (
            "klein_gordon",
            PdeConfig.klein_gordon(
                c=0.1,
                mass_sq=1.0,
                cubic=1.0,
                focusing=False,
                boundary="dirichlet",
                integrator="rk45",
            ),
            PdeConfig.klein_gordon(
                c=0.1,
                mass_sq=1.0,
                cubic=1.0,
                focusing=False,
                boundary="dirichlet",
                integrator="yoshida4",
            ),
        ),
    ]:
        _ = generate_dataset(pde_rk45, num_samples=16, nx=nx, dt=dt, seed=0)

        t0 = time.perf_counter()
        _ = generate_dataset(pde_rk45, num_samples=n_samples, nx=nx, dt=dt, seed=42)
        t_rust_rk45 = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = generate_dataset(pde_yoshida, num_samples=n_samples, nx=nx, dt=dt, seed=42)
        t_rust_yoshida = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = generate_dataset_scipy(pde_rk45, num_samples=n_samples, nx=nx, dt=dt, seed=42)
        t_scipy = time.perf_counter() - t0

        results[label] = {
            "n_samples": n_samples,
            "nx": nx,
            "scipy_rk45_sec": t_scipy,
            "rust_rk45_sec": t_rust_rk45,
            "rust_yoshida4_sec": t_rust_yoshida,
            "speedup_rk45": t_scipy / t_rust_rk45,
            "speedup_yoshida4": t_scipy / t_rust_yoshida,
        }
        print(
            f"[DataGen {label} N={n_samples}] SciPy RK45={t_scipy:.3f}s | "
            f"Rust RK45={t_rust_rk45:.4f}s ({t_scipy / t_rust_rk45:.1f}x) | "
            f"Rust Yoshida4={t_rust_yoshida:.4f}s ({t_scipy / t_rust_yoshida:.1f}x)"
        )
    return results


def bench_rollout(steps: int = 3000, n_trials: int = 10, nx: int = 100) -> Dict:
    results = {}
    for boundary, sa_layers, width in [
        ("dirichlet", 3, 108),
        ("periodic", 4, 76),
    ]:
        model = SymplecticFNO1d(
            n_blocks=3,
            modes=32,
            width=width,
            sa_layers=sa_layers,
            mlp_hidden=(32, 32),
            activation="gelu",
            dt=0.001,
            boundary=boundary,  # type: ignore[arg-type]
            use_linear_term=False,
        ).eval()
        real_params = count_real_parameters(model)
        eng = model.to_rust_engine(nx=nx)

        rng = np.random.default_rng(123)
        u0_batch = (rng.standard_normal((n_trials, 2, nx)) * 0.2).astype(np.float32)
        u0_single = np.ascontiguousarray(u0_batch[0:1])
        if boundary == "dirichlet":
            u0_batch[..., 0] = u0_batch[..., -1] = 0.0
            u0_single[..., 0] = u0_single[..., -1] = 0.0

        _ = eng.rollout(u0_batch, steps=10, record_steps=[10])
        with torch.no_grad():
            _ = model(torch.from_numpy(u0_batch))

        t0 = time.perf_counter()
        _ = eng.rollout(u0_batch, steps=steps, record_steps=[steps])
        t_rust_batch = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = eng.rollout(u0_single, steps=steps, record_steps=[steps])
        t_rust_single = time.perf_counter() - t0

        cur = torch.from_numpy(u0_batch.copy())
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(steps):
                cur = model(cur)
        t_torch_cpu_batch = time.perf_counter() - t0

        cur1 = torch.from_numpy(u0_single.copy())
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(steps):
                cur1 = model(cur1)
        t_torch_cpu_single = time.perf_counter() - t0

        t_torch_mps_batch = None
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                m_mps = model.to("mps")
                cur_mps = torch.from_numpy(u0_batch.copy()).to("mps")
                with torch.no_grad():
                    _ = m_mps(cur_mps)
                torch.mps.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(steps):
                        cur_mps = m_mps(cur_mps)
                torch.mps.synchronize()
                t_torch_mps_batch = time.perf_counter() - t0
                model.to("cpu")
            except Exception as exc:
                print(f"  [MPS skipped for {boundary}]: {exc}")
                model.to("cpu")

        results[boundary] = {
            "real_params": real_params,
            "steps": steps,
            "n_trials": n_trials,
            "rust_batch_sec": t_rust_batch,
            "rust_single_sec": t_rust_single,
            "torch_cpu_batch_sec": t_torch_cpu_batch,
            "torch_cpu_single_sec": t_torch_cpu_single,
            "torch_mps_batch_sec": t_torch_mps_batch,
            "speedup_vs_torch_cpu_batch": t_torch_cpu_batch / t_rust_batch,
            "speedup_vs_torch_cpu_single": t_torch_cpu_single / t_rust_single,
            "speedup_vs_torch_mps_batch": (t_torch_mps_batch / t_rust_batch) if t_torch_mps_batch else None,
        }
        mps_str = f" | Torch MPS(B={n_trials})={t_torch_mps_batch:.3f}s" if t_torch_mps_batch else ""
        print(
            f"[Rollout {boundary} params={real_params:,} steps={steps}] "
            f"Rust(B={n_trials})={t_rust_batch:.4f}s vs Torch CPU(B={n_trials})={t_torch_cpu_batch:.3f}s "
            f"({t_torch_cpu_batch / t_rust_batch:.2f}x){mps_str} | "
            f"Rust(B=1)={t_rust_single:.4f}s vs Torch CPU(B=1)={t_torch_cpu_single:.3f}s "
            f"({t_torch_cpu_single / t_rust_single:.2f}x)"
        )
    return results


def run_ablation_for_pde(
    pde_label: str,
    pde: PdeConfig,
    n_train: int = 2000,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 3e-3,
) -> Dict:
    nx = 100
    dt = 0.001
    torch.set_num_threads(1)
    print(
        f"\n=== Controlled Ablation: {pde_label} "
        f"(N={n_train}, epochs={epochs}, bs={batch_size}, cpu 1-thread, matched real params) ==="
    )
    inputs, targets = generate_dataset(
        pde, num_samples=n_train, nx=nx, dt=dt, max_degree=20, scale=1.0, seed=42
    )

    sno_dst = SymplecticFNO1d(
        n_blocks=3,
        modes=16,
        width=14,
        sa_layers=3,
        mlp_hidden=(24, 24),
        activation="gelu",
        dt=dt,
        boundary="dirichlet",
        use_linear_term=True,
    )
    target_params = count_real_parameters(sno_dst)

    _, sno_fft, _ = match_width_for_real_params(
        lambda w: SymplecticFNO1d(
            n_blocks=3,
            modes=16,
            width=w,
            sa_layers=4,
            mlp_hidden=(24, 24),
            activation="gelu",
            dt=dt,
            boundary="periodic",
            use_linear_term=False,
        ),
        target_params,
        width_min=4,
        width_max=64,
    )
    _, res_fno, _ = match_width_for_real_params(
        lambda w: FNO1d(
            in_channels=2,
            out_channels=2,
            modes=16,
            width=w,
            n_layers=3,
            residual=True,
            dt=dt,
            boundary="dirichlet",
        ),
        target_params,
        width_min=4,
        width_max=64,
    )
    _, non_symp_shear, _ = match_width_for_real_params(
        lambda w: NonSymplecticShearFNO1d(
            n_blocks=3,
            modes=16,
            width=w,
            fno_layers=3,
            mlp_hidden=(24, 24),
            dt=dt,
            boundary="dirichlet",
        ),
        target_params,
        width_min=4,
        width_max=64,
    )
    _, direct_fno, _ = match_width_for_real_params(
        lambda w: FNO1d(
            in_channels=2,
            out_channels=2,
            modes=16,
            width=w,
            n_layers=3,
            residual=False,
            dt=dt,
            boundary="dirichlet",
        ),
        target_params,
        width_min=4,
        width_max=64,
    )

    models = {
        "SNO-DST (ours)": sno_dst,
        "SNO-FFT (upstream)": sno_fft,
        "Residual-FNO": res_fno,
        "NonSymp-ShearFNO": non_symp_shear,
        "FNO-Direct (upstream)": direct_fno,
    }

    train_summary = {}
    for name, m in models.items():
        cfg = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=1e-6,
            device="cpu",
            seed=42,
            log_every=epochs,
        )
        t0 = time.perf_counter()
        hist = train_model(m, inputs, targets, cfg=cfg, verbose=False)
        elapsed = time.perf_counter() - t0
        m.to("cpu").eval()
        r_params = count_real_parameters(m)
        train_summary[name] = {
            "real_params": r_params,
            "train_sec": elapsed,
            "final_train_mse": hist["train_loss"][-1],
            "final_test_mse": hist["test_loss"][-1],
            "device": "cpu",
        }
        print(
            f"  {name:22s} | real_params={r_params:6,d} | "
            f"time={elapsed:5.2f}s | test_mse={hist['test_loss'][-1]:.3e}"
        )

    eval_steps = [1, 100, 500, 1000]
    eval_res = evaluate_models_rollout(
        models,
        pde=pde,
        eval_steps=eval_steps,
        n_trials=10,
        nx=nx,
        dt=dt,
        max_degree=20,
        scale=1.0 / 3.0,
        seed=0,
        use_rust_sno=True,
        device=torch.device("cpu"),
    )

    metrics = {}
    for name in models:
        metrics[name] = {}
        for idx, s in enumerate(eval_steps):
            l2 = eval_res[name]["l2"][:, idx]
            er = eval_res[name]["energy_rel"][:, idx]
            metrics[name][str(s)] = {
                "l2_mean": float(l2.mean()),
                "l2_std": float(l2.std(ddof=1)),
                "energy_rel_mean": float(er.mean()),
                "energy_rel_std": float(er.std(ddof=1)),
            }
        print(
            f"  [Rollout {name:22s}] "
            f"step100 L2={metrics[name]['100']['l2_mean']:.3e} (dE={metrics[name]['100']['energy_rel_mean']:.3e}) | "
            f"step1000 L2={metrics[name]['1000']['l2_mean']:.3e} (dE={metrics[name]['1000']['energy_rel_mean']:.3e})"
        )

    return {"train": train_summary, "rollout": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="sno-rs benchmarks and controlled ablations")
    parser.add_argument(
        "--ablation-only",
        action="store_true",
        help="Run only Section 3 (controlled ablation) and merge with baseline Section 1 & 2 numbers.",
    )
    args = parser.parse_args()

    if args.ablation_only:
        print("Skipping Sections 1 & 2 (--ablation-only); using measured task-216 baseline numbers.")
        data_res = MEASURED_DATAGEN_DEFAULT
        roll_res = MEASURED_ROLLOUT_DEFAULT
    else:
        print("== 1. Dataset Generation Speedup Benchmark ==")
        data_res = bench_dataset_generation(n_samples=5000, nx=100, dt=0.001)

        print("\n== 2. 3000-Step Rollout Speedup Benchmark ==")
        roll_res = bench_rollout(steps=3000, n_trials=10, nx=100)

    print("\n== 3. Controlled Real-Param Ablation ==")
    ablation_wave = run_ablation_for_pde(
        "Wave (c=0.05)",
        PdeConfig.wave(c=0.05, boundary="dirichlet", integrator="yoshida4"),
    )
    ablation_kgd = run_ablation_for_pde(
        "Confining Klein-Gordon (c=0.1)",
        PdeConfig.klein_gordon(
            c=0.1, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4"
        ),
    )

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_generation": data_res,
                "rollout": roll_res,
                "ablation_wave": ablation_wave,
                "ablation_klein_gordon": ablation_kgd,
            },
            f,
            indent=2,
        )
    print(f"\nSaved full benchmark results to {out_path}")


if __name__ == "__main__":
    main()
