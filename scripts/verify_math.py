#!/usr/bin/env python3
"""Independent numerical verification of every mathematical & physical claim in sno-rs.

Runs standalone checks against `sno_rs`, PyTorch autograd, SciPy/NumPy reference
implementations, and analytical formulas — printing one line per check and ending
with ``ALL PASS (<N>/<N>)`` on success (non-zero exit on any failure).
"""

from __future__ import annotations

import copy
import math
import sys
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from sno_rs import (
    FNO1d,
    NonSymplecticShearFNO1d,
    PdeConfig,
    SelfAdjointLinearFNO1d,
    SymplecticFNO1d,
    U1EquivariantSNO1d,
    calculate_energy,
    calculate_mass,
    check_folding_parity,
    check_inverse_consistency,
    check_self_adjoint,
    check_symplectic_spectrum,
    check_symplecticity,
    check_time_reversibility,
    check_u1_mass_conservation,
    count_real_parameters,
    exact_sine_gordon_breather,
    exact_wave_mode_energy,
    grid_dx,
    maxwell_eb_from_ae,
    random_initial_condition,
    rollout_pde,
    step_pde,
    x_grid,
)


def _cast_double(mod: nn.Module) -> nn.Module:
    m = copy.deepcopy(mod)
    for p in m.parameters():
        p.data = p.data.to(device="cpu", dtype=torch.complex128 if p.is_complex() else torch.float64)
    for b in m.buffers():
        if b.is_floating_point() or b.is_complex():
            b.data = b.data.to(device="cpu", dtype=torch.complex128 if b.is_complex() else torch.float64)
    return m.eval()


def _jacobian_active(model: nn.Module, nx: int, boundary: str, seed: int = 0) -> np.ndarray:
    m64 = _cast_double(model)
    zero_ep = boundary == "dirichlet"
    gen = torch.Generator().manual_seed(seed)
    u = 0.25 * torch.randn(1, 2, nx, generator=gen, dtype=torch.float64)
    if zero_ep:
        u[..., 0] = 0.0
        u[..., -1] = 0.0
    active = np.arange(1, nx - 1) if zero_ep else np.arange(nx)
    m = len(active)
    act_t = torch.tensor(active, dtype=torch.long)
    base = u[0].clone()

    def fn(z_flat: torch.Tensor) -> torch.Tensor:
        full = base.clone()
        full[0, act_t] = z_flat[:m]
        full[1, act_t] = z_flat[m:]
        out = m64(full.unsqueeze(0))[0]
        return torch.cat([out[0, act_t], out[1, act_t]], dim=0)

    z0 = torch.cat([base[0, act_t], base[1, act_t]], dim=0).requires_grad_(True)
    return torch.func.jacrev(fn)(z0).detach().cpu().numpy()


def _canonical_J(m: int) -> np.ndarray:
    J = np.zeros((2 * m, 2 * m), dtype=np.float64)
    J[:m, m:] = np.eye(m)
    J[m:, :m] = -np.eye(m)
    return J


def _build_dst_basis(interior: int, k_modes: int) -> np.ndarray:
    m = np.arange(1, k_modes + 1, dtype=np.float64)[:, None]
    j = np.arange(1, interior + 1, dtype=np.float64)[None, :]
    return math.sqrt(2.0 / (interior + 1)) * np.sin(math.pi * m * j / (interior + 1))


def _dirichlet_d2_matrix(nx: int, h: float) -> np.ndarray:
    m = nx - 2
    D2 = (-2.0 * np.eye(m) + np.eye(m, k=1) + np.eye(m, k=-1)) / (h * h)
    return D2


def _extract_safno_layers_f64(op: SelfAdjointLinearFNO1d) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    P = op.P.detach().cpu().to(torch.float64).numpy().reshape(-1)
    Ws: List[np.ndarray] = []
    Rs: List[np.ndarray] = []
    with torch.no_grad():
        for k in range(op.N_LAYERS):
            Wk, Rk = op._layer_params(k)
            Ws.append(Wk.detach().cpu().to(torch.float64).numpy())
            rdtype = torch.complex128 if Rk.is_complex() else torch.float64
            Rs.append(Rk.detach().resolve_conj().cpu().to(rdtype).numpy())
    return P, Ws, Rs


def _independent_folded_multipliers(op: SelfAdjointLinearFNO1d, nx: int) -> Tuple[float, np.ndarray]:
    P, Ws, Rs = _extract_safno_layers_f64(op)
    # lambda_hi = P^T (W_{L-1} ... W_0) P
    u = P.copy()
    for W in Ws:
        u = W @ u
    lambda_hi = float(P @ u)

    if op.boundary == "dirichlet":
        eff_modes = min(op.N_MODES, nx - 2)
    else:
        eff_modes = min(op.N_MODES, nx // 2 + 1)

    lambdas = np.zeros(eff_modes, dtype=np.float64)
    for m in range(eff_modes):
        is_real_mode = (op.boundary == "dirichlet") or (m == 0) or (nx % 2 == 0 and m == nx // 2)
        if is_real_mode:
            uc = P.copy()
            for W, R in zip(Ws, Rs):
                Rm = R[:, :, m].real if np.iscomplexobj(R) else R[:, :, m]
                uc = (W + Rm) @ uc
            lambdas[m] = float(P @ uc)
        else:
            uc = P.astype(np.complex128)
            for W, R in zip(Ws, Rs):
                uc = (W.astype(np.complex128) + R[:, :, m]) @ uc
            lambdas[m] = float(np.real(np.vdot(P, uc)))
    return lambda_hi, lambdas


def _apply_d2_np(u: np.ndarray, dx: float, boundary: str) -> np.ndarray:
    out = np.zeros_like(u, dtype=np.float64)
    inv_dx2 = 1.0 / (dx * dx)
    if boundary == "dirichlet":
        out[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) * inv_dx2
    else:
        out[:] = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) * inv_dx2
    return out


def _apply_d1_np(u: np.ndarray, dx: float, boundary: str) -> np.ndarray:
    out = np.zeros_like(u, dtype=np.float64)
    inv_2dx = 0.5 / dx
    if boundary == "dirichlet":
        out[1:-1] = (u[2:] - u[:-2]) * inv_2dx
    else:
        out[:] = (np.roll(u, -1) - np.roll(u, 1)) * inv_2dx
    return out


def main() -> int:
    results: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, bool(ok), detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    # 1. Canonical symplectic matrix J axioms: J^T = -J, J^2 = -I
    J10 = _canonical_J(10)
    err_jt = float(np.max(np.abs(J10.T + J10)))
    err_j2 = float(np.max(np.abs(J10 @ J10 + np.eye(20))))
    check("01_canonical_J_axioms", err_jt == 0.0 and err_j2 == 0.0, f"|J^T+J|={err_jt:.1e}, |J^2+I|={err_j2:.1e}")

    # 2. SymplecticFNO1d Jacobian symplecticity & Liouville det=1 (Dirichlet, GELU, linear=True)
    torch.manual_seed(42)
    sno_dir = SymplecticFNO1d(
        n_blocks=4, modes=8, width=6, sa_layers=3, mlp_hidden=(8, 8), activation="gelu", dt=0.05, boundary="dirichlet", use_linear_term=True
    )
    jac_dir = _jacobian_active(sno_dir, nx=14, boundary="dirichlet", seed=0)
    J_dir = _canonical_J(12)
    symp_dir = float(np.max(np.abs(jac_dir.T @ J_dir @ jac_dir - J_dir)))
    det_dir = float(np.linalg.det(jac_dir))
    check(
        "02_sno_dirichlet_symplectic_liouville",
        symp_dir < 1e-12 and abs(det_dir - 1.0) < 1e-12,
        f"||DPhi^T J DPhi - J||_inf={symp_dir:.3e}, det={det_dir:.15f}",
    )

    # 3. SymplecticFNO1d Jacobian symplecticity & Liouville det=1 (Periodic, SiLU/Tanh)
    for idx, act in enumerate(("silu", "tanh"), start=3):
        torch.manual_seed(10 + idx)
        sno_per = SymplecticFNO1d(
            n_blocks=4, modes=6, width=6, sa_layers=3, mlp_hidden=(8, 8), activation=act, dt=0.05, boundary="periodic", use_linear_term=True
        )
        jac_per = _jacobian_active(sno_per, nx=12, boundary="periodic", seed=idx)
        J_per = _canonical_J(12)
        symp_per = float(np.max(np.abs(jac_per.T @ J_per @ jac_per - J_per)))
        det_per = float(np.linalg.det(jac_per))
        check(
            f"0{idx}_sno_periodic_{act}_symplectic",
            symp_per < 1e-12 and abs(det_per - 1.0) < 1e-12,
            f"||DPhi^T J DPhi - J||_inf={symp_per:.3e}, det={det_per:.15f}",
        )

    # 5. Single shear block Jacobian structure & NonSymplecticShearFNO1d violation
    torch.manual_seed(7)
    single_blk = SymplecticFNO1d(
        n_blocks=1, modes=6, width=6, sa_layers=3, mlp_hidden=(8, 8), activation="gelu", dt=0.2, boundary="dirichlet", use_linear_term=True, alternating_start="q"
    )
    J1 = _jacobian_active(single_blk, nx=12, boundary="dirichlet", seed=1)
    m1 = 10
    top_left_err = float(np.max(np.abs(J1[:m1, :m1] - np.eye(m1))))
    bot_left_err = float(np.max(np.abs(J1[m1:, :m1])))
    bot_right_err = float(np.max(np.abs(J1[m1:, m1:] - np.eye(m1))))
    H_blk = J1[:m1, m1:]
    H_asym = float(np.max(np.abs(H_blk - H_blk.T)))
    non_symp = NonSymplecticShearFNO1d(n_blocks=4, modes=8, width=6, fno_layers=3, mlp_hidden=(8, 8), dt=1.0, boundary="dirichlet")
    rep_ns = check_symplecticity(non_symp, nx=14, boundary="dirichlet", dtype=torch.float64)
    check(
        "05_shear_hessian_symmetry_and_nonsymp_violation",
        top_left_err < 1e-12 and bot_left_err < 1e-12 and bot_right_err < 1e-12 and H_asym < 1e-12 and rep_ns.max_abs_error > 1e-3,
        f"|H-H^T|_inf={H_asym:.3e}, NonSympShear err={rep_ns.max_abs_error:.3e}",
    )

    # 6. Exact generating functional antiderivative identity:
    #    F[v] = sum_j \int_0^{(G v)_j} sigma(s) ds + 0.5 v^T A v  ==>  \nabla_v F[v] = G(sigma(G v)) + A v
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(24)
    for idx, boundary in enumerate(("dirichlet", "periodic"), start=6):
        torch.manual_seed(90 + idx)
        blk_model = _cast_double(
            SymplecticFNO1d(
                n_blocks=1, modes=6, width=6, sa_layers=3, mlp_hidden=(8, 8), activation="gelu", dt=1.0, boundary=boundary, use_linear_term=True
            )
        )
        G_op = blk_model.fnos[0]
        mlp = blk_model.mlps[0]
        A_op = blk_model.linear_fnos[0]
        nx = 14
        active = np.arange(1, nx - 1) if boundary == "dirichlet" else np.arange(nx)
        rng = np.random.default_rng(idx)
        v_np = np.zeros(nx, dtype=np.float64)
        v_np[active] = rng.normal(0.0, 0.4, size=len(active))

        def eval_Sigma(z_vec: np.ndarray) -> float:
            # Antiderivative \int_0^z sigma(s) ds via 24-pt Gauss-Legendre on [0, z_j]
            s = 0.5 * z_vec[:, None] * (gl_nodes[None, :] + 1.0)  # (len, 24)
            s_t = torch.from_numpy(s.reshape(1, 1, -1)).to(torch.float64)
            with torch.no_grad():
                sig = mlp(s_t).numpy().reshape(len(z_vec), -1)
            return float(np.sum(0.5 * z_vec * (sig @ gl_weights)))

        def eval_F(v_full: np.ndarray) -> float:
            vt = torch.from_numpy(v_full).reshape(1, 1, nx)
            with torch.no_grad():
                gv = G_op(vt).numpy().reshape(-1)
                av = A_op(vt).numpy().reshape(-1)
            return eval_Sigma(gv[active]) + 0.5 * float(np.dot(v_full[active], av[active]))

        vt0 = torch.from_numpy(v_np).reshape(1, 1, nx)
        with torch.no_grad():
            grad_exact = (G_op(mlp(G_op(vt0))) + A_op(vt0)).numpy().reshape(-1)[active]

        eps = 1e-6
        grad_fd = np.zeros(len(active), dtype=np.float64)
        for k, a_idx in enumerate(active):
            vp = v_np.copy()
            vm = v_np.copy()
            vp[a_idx] += eps
            vm[a_idx] -= eps
            grad_fd[k] = (eval_F(vp) - eval_F(vm)) / (2.0 * eps)

        grad_err = float(np.max(np.abs(grad_exact - grad_fd)))
        check(f"0{idx}_generating_functional_antiderivative_{boundary}", grad_err < 1e-9, f"max |grad_F - (G(sigma(Gv))+Av)|={grad_err:.3e}")

    # 8. Orthonormal DST-I involution & exact discrete Dirichlet D2 diagonalization
    nx_dst = 32
    M = nx_dst - 2
    h_dst = 1.0 / float(nx_dst - 1)
    S = _build_dst_basis(M, M)
    dst_sym = float(np.max(np.abs(S - S.T)))
    dst_inv = float(np.max(np.abs(S @ S - np.eye(M))))
    D2 = _dirichlet_d2_matrix(nx_dst, h_dst)
    spec_mat = S @ D2 @ S
    m_idx = np.arange(1, M + 1, dtype=np.float64)
    mu_exact = -(4.0 / (h_dst * h_dst)) * np.sin(math.pi * m_idx / (2.0 * (M + 1))) ** 2
    d2_diag_err = float(np.max(np.abs(spec_mat - np.diag(mu_exact))))
    check(
        "08_dst1_orthonormal_and_d2_diagonalization",
        dst_sym < 1e-14 and dst_inv < 1e-14 and d2_diag_err < 1e-9,
        f"|S^2-I|={dst_inv:.3e}, |S D2 S - diag(mu)|={d2_diag_err:.3e}",
    )

    # 9. Discrete summation by parts: -h <q, D2 q> == h sum ((q_{j+1}-q_j)/h)^2
    u_dir = random_initial_condition(nx=50, max_degree=10, boundary="dirichlet", scale=0.8, seed=19)[0]
    h_d = grid_dx(50, "dirichlet")
    lhs_d = -h_d * float(np.dot(u_dir, _apply_d2_np(u_dir, h_d, "dirichlet")))
    rhs_d = h_d * float(np.sum(((u_dir[1:] - u_dir[:-1]) / h_d) ** 2))
    u_per = random_initial_condition(nx=50, max_degree=10, boundary="periodic", scale=0.8, seed=23)[0]
    h_p = grid_dx(50, "periodic")
    lhs_p = -h_p * float(np.dot(u_per, _apply_d2_np(u_per, h_p, "periodic")))
    rhs_p = h_p * float(np.sum(((np.roll(u_per, -1) - u_per) / h_p) ** 2))
    sbp_err = max(abs(lhs_d - rhs_d), abs(lhs_p - rhs_p))
    check("09_summation_by_parts_dirichlet_periodic", sbp_err < 1e-12, f"max |LHS - RHS|={sbp_err:.3e}")

    # 10. Dirichlet DST-I zero endpoint leakage vs Periodic FFT wrap-around leakage
    torch.manual_seed(5)
    safno_d = _cast_double(SelfAdjointLinearFNO1d(modes=16, width=8, n_layers=3, boundary="dirichlet"))
    safno_p = _cast_double(SelfAdjointLinearFNO1d(modes=16, width=8, n_layers=3, boundary="periodic"))
    x_grid_d = x_grid(64, "dirichlet")
    # Asymmetric Dirichlet field with steep left pulse so periodic wrap-around leaks into right boundary
    pulse = np.exp(-((x_grid_d - 0.12) / 0.05) ** 2) * x_grid_d * (1.0 - x_grid_d)
    pulse[0] = pulse[-1] = 0.0
    in_t = torch.from_numpy(pulse).reshape(1, 1, 64)
    with torch.no_grad():
        out_d = safno_d(in_t).numpy().reshape(-1)
        out_p = safno_p(in_t).numpy().reshape(-1)
    leak_dst = max(abs(out_d[0]), abs(out_d[-1]))
    leak_fft = max(abs(out_p[0]), abs(out_p[-1]))
    check(
        "10_dirichlet_zero_leakage_vs_fft_leakage",
        leak_dst == 0.0 and leak_fft > 1e-4,
        f"DST endpoint max={leak_dst:.1e}, FFT endpoint leakage={leak_fft:.3e}",
    )

    # 11. Even-layer PSD trap (lambda_m = ||B(m) P||^2 >= 0) vs Odd-layer indefinite spectrum
    torch.manual_seed(123)
    op_even = _cast_double(SelfAdjointLinearFNO1d(modes=12, width=8, n_layers=4, boundary="dirichlet"))
    P4, W4, R4 = _extract_safno_layers_f64(op_even)
    rep_even = check_self_adjoint(op_even, nx=20, boundary="dirichlet", dtype=torch.float64)
    # Check lambda_m == ||B(m) P||^2 directly
    b_norms = []
    for m in range(12):
        B_m = (W4[1] + R4[1][:, :, m]) @ (W4[0] + R4[0][:, :, m])
        bp = B_m @ P4
        b_norms.append(float(np.dot(bp, bp)))
    _, folded_eigs_even = _independent_folded_multipliers(op_even, nx=20)
    psd_formula_err = float(np.max(np.abs(np.array(b_norms) - folded_eigs_even)))

    seen_indef = False
    indef_detail = ""
    for s in range(10):
        torch.manual_seed(500 + s)
        op_odd = _cast_double(SelfAdjointLinearFNO1d(modes=12, width=8, n_layers=3, boundary="dirichlet"))
        rep_odd = check_self_adjoint(op_odd, nx=20, boundary="dirichlet", dtype=torch.float64)
        if rep_odd.min_eigenvalue < -1e-3 and rep_odd.max_eigenvalue > 1e-3:
            seen_indef = True
            indef_detail = f"odd_eigs=[{rep_odd.min_eigenvalue:.3e}, {rep_odd.max_eigenvalue:.3e}]"
            break
    check(
        "11_even_psd_theorem_vs_odd_indefinite",
        rep_even.is_psd and psd_formula_err < 1e-12 and seen_indef,
        f"even min_eig={rep_even.min_eigenvalue:.3e}, ||BP||^2 diff={psd_formula_err:.3e}, {indef_detail}",
    )

    # 12. Variance-preserving P initialization: E[||P||^2] == 1 vs naive W
    norms = []
    for seed in range(200):
        torch.manual_seed(seed)
        op_w = SelfAdjointLinearFNO1d(modes=4, width=64, n_layers=3, in_channels=1, boundary="dirichlet")
        norms.append(float(torch.sum(op_w.P.detach() ** 2).item()))
    mean_norm = float(np.mean(norms))
    check("12_variance_preserving_P_init", 0.85 <= mean_norm <= 1.15, f"E[||P||_2^2] across 200 seeds (W=64)={mean_norm:.4f} (target=1.0)")

    # 13 & 14. Exact Spectral Folding Theorem (Dirichlet & Periodic, L=3 & L=4) in float64
    for idx, (boundary, n_layers) in enumerate([("dirichlet", 3), ("periodic", 3), ("dirichlet", 4), ("periodic", 4)], start=13):
        torch.manual_seed(77 + idx)
        nx_f = 32
        op = _cast_double(SelfAdjointLinearFNO1d(modes=10, width=8, n_layers=n_layers, boundary=boundary))
        lhi, lam_m = _independent_folded_multipliers(op, nx=nx_f)
        delta_lam = lam_m - lhi

        rng = np.random.default_rng(idx)
        a_np = rng.normal(0.0, 1.0, size=nx_f)
        if boundary == "dirichlet":
            a_np[0] = a_np[-1] = 0.0
            S_k = _build_dst_basis(nx_f - 2, len(delta_lam))
            a_int = a_np[1:-1]
            y_fold = np.zeros_like(a_np)
            y_fold[1:-1] = lhi * a_int + S_k.T @ (delta_lam * (S_k @ a_int))
        else:
            a_hat = np.fft.rfft(a_np)
            out_hat = np.zeros_like(a_hat)
            out_hat[: len(delta_lam)] = delta_lam * a_hat[: len(delta_lam)]
            y_fold = lhi * a_np + np.fft.irfft(out_hat, n=nx_f)

        with torch.no_grad():
            y_unfold = op(torch.from_numpy(a_np).reshape(1, 1, nx_f)).numpy().reshape(-1)
        fold_err = float(np.max(np.abs(y_fold - y_unfold)))
        check(
            f"{idx}_exact_spectral_folding_{boundary}_L{n_layers}",
            fold_err < 1e-12,
            f"max |folded - unfolded| (float64)={fold_err:.3e}",
        )

    # 17. PyTorch vs Rust RustSNOEngine single-step parity in float32
    torch.manual_seed(2026)
    sno32 = SymplecticFNO1d(
        n_blocks=3, modes=16, width=16, sa_layers=3, mlp_hidden=(16, 16), activation="gelu", dt=0.001, boundary="dirichlet", use_linear_term=True
    ).eval()
    eng = sno32.to_rust_engine(nx=64)
    u_test = (np.random.default_rng(9).standard_normal((4, 2, 64)) * 0.25).astype(np.float32)
    u_test[..., 0] = u_test[..., -1] = 0.0
    with torch.no_grad():
        y_t = sno32(torch.from_numpy(u_test)).numpy()
    y_r = eng.forward(u_test)
    rust_diff = float(np.max(np.abs(y_t - y_r)))
    check("17_rust_vs_pytorch_f32_parity", rust_diff < 1e-5, f"max |Rust - PyTorch| (f32)={rust_diff:.3e}")

    # 18-22. Discrete Hamiltonian variational derivatives & Yoshida4 energy conservation for all canonical PDEs
    canonical_cases = [
        ("18_wave_hamiltonian_yoshida4", PdeConfig.wave(c=0.2, boundary="dirichlet", integrator="yoshida4")),
        ("19_kg_confining_hamiltonian_yoshida4", PdeConfig.klein_gordon(c=0.15, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4")),
        ("20_kg_focusing_hamiltonian_yoshida4", PdeConfig.klein_gordon(c=0.15, mass_sq=1.0, cubic=1.0, focusing=True, boundary="dirichlet", integrator="yoshida4")),
        ("21_nls_hamiltonian_yoshida4", PdeConfig.schrodinger(alpha=0.1, cubic=0.5, boundary="periodic", integrator="yoshida4")),
        ("22_maxwell_canonical_hamiltonian_yoshida4", PdeConfig.maxwell_canonical(c=1.0, boundary="dirichlet", integrator="yoshida4")),
    ]
    nx_p = 64
    for cname, pde in canonical_cases:
        u0 = random_initial_condition(nx=nx_p, max_degree=8, boundary=pde.boundary, scale=0.25, seed=31)
        q0, p0 = u0[0].copy(), u0[1].copy()
        dx = grid_dx(nx_p, pde.boundary)
        active = np.arange(1, nx_p - 1) if pde.boundary == "dirichlet" else np.arange(nx_p)

        # Verify discrete Hamilton's equations: q_t = (1/dx) dH/dp, p_t = -(1/dx) dH/dq
        eps = 1e-5
        dH_dq = np.zeros_like(q0)
        dH_dp = np.zeros_like(p0)
        for idx_i in active:
            qp, qm = q0.copy(), q0.copy()
            qp[idx_i] += eps
            qm[idx_i] -= eps
            dH_dq[idx_i] = (calculate_energy(pde, qp, p0, dx=dx) - calculate_energy(pde, qm, p0, dx=dx)) / (2.0 * eps * dx)
            pp, pm = p0.copy(), p0.copy()
            pp[idx_i] += eps
            pm[idx_i] -= eps
            dH_dp[idx_i] = (calculate_energy(pde, q0, pp, dx=dx) - calculate_energy(pde, q0, pm, dx=dx)) / (2.0 * eps * dx)

        if pde.name in ("wave", "maxwell_canonical"):
            qt_rhs = p0.copy()
            pt_rhs = (pde.c ** 2) * _apply_d2_np(q0, dx, pde.boundary)
        elif pde.name == "klein_gordon":
            sign = 1.0 if pde.focusing else -1.0
            qt_rhs = p0.copy()
            pt_rhs = (pde.c ** 2) * _apply_d2_np(q0, dx, pde.boundary) + sign * (pde.mass_sq * q0 + pde.cubic * (q0 ** 3))
        else:
            mag2 = q0 ** 2 + p0 ** 2
            qt_rhs = -pde.alpha * _apply_d2_np(p0, dx, pde.boundary) + pde.cubic * mag2 * p0
            pt_rhs = pde.alpha * _apply_d2_np(q0, dx, pde.boundary) - pde.cubic * mag2 * q0

        ham_eq_err = max(
            float(np.max(np.abs(qt_rhs[active] - dH_dp[active]))),
            float(np.max(np.abs(pt_rhs[active] + dH_dq[active]))),
        )
        e0 = calculate_energy(pde, q0, p0, dx=dx)
        qh, ph = rollout_pde(pde, q0, p0, dt=0.001, steps=1000, integrator="yoshida4")
        e_end = calculate_energy(pde, qh[-1], ph[-1], dx=dx)
        rel_drift = abs(e_end - e0) / (abs(e0) + 1e-12)
        check(
            cname,
            ham_eq_err < 1e-8 and rel_drift < 1e-8,
            f"Hamilton eq err={ham_eq_err:.3e}, 1000-step rel |dE/E0|={rel_drift:.3e}",
        )

    # 23. Upstream Klein-Gordon energy sign bug proof (focusing dynamics evaluated with positive potential drifts badly)
    pde_kg_foc = PdeConfig.klein_gordon(c=0.1, mass_sq=1.0, cubic=1.0, focusing=True, boundary="dirichlet", integrator="yoshida4")
    u_kg = random_initial_condition(nx=64, max_degree=8, boundary="dirichlet", scale=0.35, seed=7)
    dx_kg = grid_dx(64, "dirichlet")
    qh_k, ph_k = rollout_pde(pde_kg_foc, u_kg[0], u_kg[1], dt=0.001, steps=1000, integrator="yoshida4")
    pde_kg_conf = PdeConfig.klein_gordon(c=0.1, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet")
    e_wrong_0 = calculate_energy(pde_kg_conf, qh_k[0], ph_k[0], dx=dx_kg)
    e_wrong_end = calculate_energy(pde_kg_conf, qh_k[-1], ph_k[-1], dx=dx_kg)
    wrong_drift = abs(e_wrong_end - e_wrong_0) / (abs(e_wrong_0) + 1e-12)
    e_right_0 = calculate_energy(pde_kg_foc, qh_k[0], ph_k[0], dx=dx_kg)
    e_right_end = calculate_energy(pde_kg_foc, qh_k[-1], ph_k[-1], dx=dx_kg)
    right_drift = abs(e_right_end - e_right_0) / (abs(e_right_0) + 1e-12)
    check(
        "23_upstream_kg_sign_bug_vs_fixed_hamiltonian",
        wrong_drift > 1e-2 and right_drift < 1e-8,
        f"mismatched-sign drift={wrong_drift:.3e}, consistent-sign drift={right_drift:.3e}",
    )

    # 24. Cubic NLS U(1) Noether mass invariant M = dx * sum(q^2 + p^2)
    pde_nls = PdeConfig.schrodinger(alpha=0.1, cubic=0.5, boundary="periodic", integrator="yoshida4")
    u_nls = random_initial_condition(nx=64, max_degree=8, boundary="periodic", scale=0.35, seed=13)
    dx_nls = grid_dx(64, "periodic")
    qh_n, ph_n = rollout_pde(pde_nls, u_nls[0], u_nls[1], dt=0.001, steps=1000, integrator="yoshida4")
    mass0 = dx_nls * float(np.sum(qh_n[0] ** 2 + ph_n[0] ** 2))
    mass1 = dx_nls * float(np.sum(qh_n[-1] ** 2 + ph_n[-1] ** 2))
    mass_drift = abs(mass1 - mass0) / mass0
    check("24_nls_u1_noether_mass_conservation", mass_drift < 1e-8, f"1000-step rel |dM/M0|={mass_drift:.3e}")

    # 25. Proof that Maxwell (E,B) is non-canonical Poisson with exact d(omega_0)/dt formula, while (A,E) is canonical
    nx_m = 64
    dx_m = grid_dx(nx_m, "dirichlet")
    u1 = random_initial_condition(nx=nx_m, max_degree=6, boundary="dirichlet", scale=0.3, seed=101)
    u2 = random_initial_condition(nx=nx_m, max_degree=6, boundary="dirichlet", scale=0.3, seed=202)
    E1, B1 = u1[0], u1[1]
    E2, B2 = u2[0], u2[1]
    # Exact analytic rate d/dt omega_0((E1,B1),(E2,B2)) = c * dx * (<E1, D1 E2> - <D1 E1, E2> + <B1, D1 B2> - <D1 B1, B2>)
    # Wait: under central difference D1 (skew-symmetric on interior):
    # d/dt (E1·B2 - B1·E2) = c * [(D1 B1)·B2 + E1·(D1 E2) - (D1 E1)·E2 - B1·(D1 B2)]
    # Because D1^T = -D1 on interior, this equals 2 c (<E1, D1 E2> + <D1 B1, B2>).
    dE1 = _apply_d1_np(E1, dx_m, "dirichlet")
    dE2 = _apply_d1_np(E2, dx_m, "dirichlet")
    dB1 = _apply_d1_np(B1, dx_m, "dirichlet")
    dB2 = _apply_d1_np(B2, dx_m, "dirichlet")
    c_m = 1.0
    analytic_rate = dx_m * c_m * float(np.dot(dB1, B2) + np.dot(E1, dE2) - np.dot(dE1, E2) - np.dot(B1, dB2))
    eps_t = 1e-5
    pde_eb = PdeConfig.maxwell_eb(c=c_m, boundary="dirichlet", integrator="rk45")
    E1p, B1p = step_pde(pde_eb, E1, B1, dt=eps_t)
    E2p, B2p = step_pde(pde_eb, E2, B2, dt=eps_t)
    w0_0 = dx_m * float(np.dot(E1, B2) - np.dot(B1, E2))
    w0_t = dx_m * float(np.dot(E1p, B2p) - np.dot(B1p, E2p))
    fd_rate = (w0_t - w0_0) / eps_t
    rate_err = abs(fd_rate - analytic_rate)

    # Canonical (A, E) preserves canonical omega_0 and recovers E_t = c B_x on interior
    pde_ae = PdeConfig.maxwell_canonical(c=c_m, boundary="dirichlet", integrator="yoshida4")
    a1n, e1n = step_pde(pde_ae, u1[0], u1[1], dt=0.001)
    a2n, e2n = step_pde(pde_ae, u2[0], u2[1], dt=0.001)
    w_ae_0 = dx_m * float(np.dot(u1[0], u2[1]) - np.dot(u1[1], u2[0]))
    w_ae_1 = dx_m * float(np.dot(a1n, e2n) - np.dot(e1n, a2n))
    ae_symp_err = abs(w_ae_1 - w_ae_0)
    e_rec, b_rec = maxwell_eb_from_ae(a1n, e1n, c=c_m, boundary="dirichlet")
    check(
        "25_maxwell_noncanonical_eb_proof_vs_canonical_ae",
        abs(analytic_rate) > 1e-2 and rate_err < 1e-5 and ae_symp_err < 1e-11 and np.allclose(e_rec, e1n),
        f"EB d(omega0)/dt analytic={analytic_rate:.5f} vs FD={fd_rate:.5f} (diff={rate_err:.2e}), AE drift={ae_symp_err:.2e}",
    )

    # 26. Yoshida-4 order conditions (2*w1 + w0 = 1, 2*w1^3 + w0^3 = 0) & empirical convergence order ~ 4.0 vs Verlet ~ 2.0
    cbrt2 = 2.0 ** (1.0 / 3.0)
    w1 = 1.0 / (2.0 - cbrt2)
    w0 = -cbrt2 / (2.0 - cbrt2)
    oc1 = abs(2.0 * w1 + w0 - 1.0)
    oc3 = abs(2.0 * (w1 ** 3) + (w0 ** 3))

    pde_conv = PdeConfig.klein_gordon(c=0.1, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet")
    u_c = random_initial_condition(nx=40, max_degree=6, boundary="dirichlet", scale=0.4, seed=55)
    # High-resolution reference at T=0.2
    T_final = 0.2
    qh_ref, ph_ref = rollout_pde(pde_conv, u_c[0], u_c[1], dt=0.0005, steps=400, integrator="yoshida4")
    q_ref, p_ref = qh_ref[-1], ph_ref[-1]

    def run_err(integ: str, dt_step: float) -> float:
        n_steps = int(round(T_final / dt_step))
        qh_i, ph_i = rollout_pde(pde_conv, u_c[0], u_c[1], dt=dt_step, steps=n_steps, integrator=integ)
        return float(np.sqrt(np.sum((qh_i[-1] - q_ref) ** 2 + (ph_i[-1] - p_ref) ** 2)))

    # Use coarse dt=0.02 vs 0.01 (CFL for c=0.1, dx=1/39 is ~0.015 so 2*c/dx * 0.02 = 0.15 -> 2 substeps; use nx=20 where CFL<=0.12 at dt=0.02)
    u_c2 = random_initial_condition(nx=20, max_degree=6, boundary="dirichlet", scale=0.4, seed=55)
    qh_r2, ph_r2 = rollout_pde(pde_conv, u_c2[0], u_c2[1], dt=0.00025, steps=800, integrator="yoshida4")
    qr2, pr2 = qh_r2[-1], ph_r2[-1]

    def run_err2(integ: str, dt_step: float) -> float:
        n_steps = int(round(T_final / dt_step))
        qh_i, ph_i = rollout_pde(pde_conv, u_c2[0], u_c2[1], dt=dt_step, steps=n_steps, integrator=integ)
        return float(np.sqrt(np.sum((qh_i[-1] - qr2) ** 2 + (ph_i[-1] - pr2) ** 2)))

    e_v1 = run_err2("verlet", 0.02)
    e_v2 = run_err2("verlet", 0.01)
    ord_verlet = math.log2(e_v1 / e_v2)

    e_y1 = run_err2("yoshida4", 0.02)
    e_y2 = run_err2("yoshida4", 0.01)
    ord_yoshida = math.log2(e_y1 / e_y2)
    check(
        "26_yoshida4_order_conditions_and_convergence",
        oc1 < 1e-15 and oc3 < 1e-15 and 1.9 <= ord_verlet <= 2.15 and 3.85 <= ord_yoshida <= 4.2,
        f"order_cond=({oc1:.1e}, {oc3:.1e}), emp_order Verlet={ord_verlet:.3f}, Yoshida4={ord_yoshida:.3f}",
    )

    # 27. Exact real parameter counting for complex vs real models
    m_per = SymplecticFNO1d(n_blocks=2, modes=8, width=8, sa_layers=3, mlp_hidden=(8,), boundary="periodic", use_linear_term=False)
    m_dir = SymplecticFNO1d(n_blocks=2, modes=8, width=8, sa_layers=3, mlp_hidden=(8,), boundary="dirichlet", use_linear_term=False)
    naive_per = sum(p.numel() for p in m_per.parameters())
    real_per = count_real_parameters(m_per)
    real_dir = count_real_parameters(m_dir)
    # Periodic has 2 complex R tensors of shape (8, 8, 8) per block * 2 blocks => 2 * 2 * 512 = 2048 extra real scalars
    check(
        "27_real_parameter_counting",
        real_per - naive_per == 2048 and real_dir == naive_per,
        f"periodic real={real_per} vs naive={naive_per} (+{real_per - naive_per}), dirichlet real={real_dir}",
    )

    # 28 & 29. Differentiable Exact Spectral Folding forward + backward autograd gradient parity
    for idx, bnd in ((28, "dirichlet"), (29, "periodic")):
        torch.manual_seed(300 + idx)
        op_f = SelfAdjointLinearFNO1d(modes=10, width=8, n_layers=3, boundary=bnd)
        frep = check_folding_parity(op_f, nx=24, dtype=torch.float64)
        check(
            f"{idx}_folded_autograd_grad_parity_{bnd}",
            frep.max_forward_error < 1e-12 and frep.max_grad_error < 1e-12,
            f"fwd={frep.max_forward_error:.3e}, grad={frep.max_grad_error:.3e}",
        )

    # 30. Strang symmetric composition: exact time-reversibility, closed-form inverse & symplecticity
    torch.manual_seed(130)
    m_strang = SymplecticFNO1d(
        n_blocks=3, modes=8, width=6, sa_layers=3, mlp_hidden=(8, 8), activation="gelu",
        dt=0.05, boundary="dirichlet", use_linear_term=True, composition="strang", folded=True,
    )
    sr_str = check_symplecticity(m_strang, nx=14, boundary="dirichlet", dtype=torch.float64)
    rev_str = check_time_reversibility(m_strang, nx=20, dtype=torch.float64)
    inv_str = check_inverse_consistency(m_strang, nx=20, dtype=torch.float64)
    check(
        "30_strang_composition_reversibility_inverse",
        sr_str.max_abs_error < 1e-12 and sr_str.det_error < 1e-12 and rev_str < 1e-12 and inv_str < 1e-12,
        f"symp={sr_str.max_abs_error:.3e}, det_err={sr_str.det_error:.3e}, rev={rev_str:.3e}, inv={inv_str:.3e}",
    )

    # 31. Yoshida-4 composition of Strang shear blocks
    torch.manual_seed(131)
    m_y4 = SymplecticFNO1d(
        n_blocks=3, modes=8, width=6, sa_layers=3, mlp_hidden=(8, 8), activation="silu",
        dt=0.05, boundary="dirichlet", use_linear_term=True, composition="yoshida4", folded=True,
    )
    sr_y4 = check_symplecticity(m_y4, nx=14, boundary="dirichlet", dtype=torch.float64)
    rev_y4 = check_time_reversibility(m_y4, nx=20, dtype=torch.float64)
    check(
        "31_yoshida4_composition_reversibility_symplectic",
        sr_y4.max_abs_error < 1e-12 and sr_y4.det_error < 1e-12 and rev_y4 < 1e-12,
        f"symp={sr_y4.max_abs_error:.3e}, det_err={sr_y4.det_error:.3e}, rev={rev_y4:.3e}",
    )

    # 32. Symplectic Eigenvalue Pairing Theorem (mu <-> 1/mu) vs Residual-FNO violation
    spec_sno = check_symplectic_spectrum(m_strang, nx=14, boundary="dirichlet", dtype=torch.float64)
    rfno_p = FNO1d(in_channels=2, out_channels=2, modes=6, width=8, n_layers=3, residual=True, dt=1.0)
    spec_rfno = check_symplectic_spectrum(rfno_p, nx=14, boundary="periodic", dtype=torch.float64)
    check(
        "32_symplectic_eigenvalue_pairing_theorem",
        spec_sno.max_pairing_error < 1e-11 and spec_rfno.max_pairing_error > 1e-3,
        f"SNO pair_err={spec_sno.max_pairing_error:.3e}, Residual-FNO pair_err={spec_rfno.max_pairing_error:.3e}",
    )

    # 33. RustSNOEngineF64 double-precision parity & folded_spectrum() exact match
    m_strang64 = _cast_double(m_strang)
    eng64 = m_strang64.to_rust_engine_f64(nx=24)
    u64 = (np.random.default_rng(33).standard_normal((2, 2, 24)) * 0.2).astype(np.float64)
    u64[..., 0] = u64[..., -1] = 0.0
    with torch.no_grad():
        y64_pt = m_strang64(torch.from_numpy(u64)).numpy()
        lhi_pt, lmodes_pt = m_strang64.fnos[0].fold_multipliers(24)
    y64_rs = eng64.forward(u64)
    fspec = eng64.folded_spectrum()[0]
    p64_err = float(np.max(np.abs(y64_pt - y64_rs)))
    sp_err = max(abs(fspec["lambda_hi"] - float(lhi_pt.item())), float(np.max(np.abs(fspec["lambda_modes"] - lmodes_pt.numpy()))))
    check(
        "33_rust_f64_engine_and_folded_spectrum_parity",
        p64_err < 1e-12 and sp_err < 1e-12,
        f"f64 fwd_err={p64_err:.3e}, spectrum_err={sp_err:.3e}",
    )

    # 34 & 35. U(1)-Equivariant Symplectic Neural Operator (periodic & dirichlet)
    for idx, bnd in ((34, "periodic"), (35, "dirichlet")):
        torch.manual_seed(200 + idx)
        u1_m = U1EquivariantSNO1d(
            n_blocks=2, modes=6, width=6, sa_layers=3, mlp_hidden=(8, 8),
            activation="gelu", dt=0.05, boundary=bnd, composition="strang",
        )
        u1_sym = check_symplecticity(u1_m, nx=14, boundary=bnd, dtype=torch.float64)
        u1_mass = check_u1_mass_conservation(u1_m, steps=50, nx=20, dtype=torch.float64)
        u1_64 = _cast_double(u1_m)
        u1_eng = u1_64.to_rust_engine_f64(nx=20)
        u_t = (np.random.default_rng(idx).standard_normal((2, 2, 20)) * 0.2).astype(np.float64)
        if bnd == "dirichlet":
            u_t[..., 0] = u_t[..., -1] = 0.0
        with torch.no_grad():
            yt_u1 = u1_64(torch.from_numpy(u_t)).numpy()
        yr_u1 = u1_eng.forward(u_t)
        u1_par = float(np.max(np.abs(yt_u1 - yr_u1)))
        check(
            f"{idx}_u1_equivariant_sno_{bnd}",
            u1_sym.max_abs_error < 1e-12 and u1_mass < 1e-12 and u1_par < 1e-12,
            f"symp={u1_sym.max_abs_error:.3e}, mass_drift={u1_mass:.3e}, rust_f64={u1_par:.3e}",
        )

    # 36. Sine-Gordon discrete Hamiltonian variational derivative & Yoshida6 1000-step conservation
    pde_sg = PdeConfig.sine_gordon(c=0.2, mass_sq=1.0, boundary="dirichlet", integrator="yoshida6")
    u_sg = random_initial_condition(nx=64, max_degree=8, boundary="dirichlet", scale=0.8, seed=41)
    q_sg, p_sg = u_sg[0].copy(), u_sg[1].copy()
    dx_sg = grid_dx(64, "dirichlet")
    act_sg = np.arange(1, 63)
    eps = 1e-5
    dH_dq = np.zeros_like(q_sg)
    for ii in act_sg:
        qp, qm = q_sg.copy(), q_sg.copy()
        qp[ii] += eps
        qm[ii] -= eps
        dH_dq[ii] = (calculate_energy(pde_sg, qp, p_sg, dx=dx_sg) - calculate_energy(pde_sg, qm, p_sg, dx=dx_sg)) / (2.0 * eps * dx_sg)
    pt_sg = (pde_sg.c ** 2) * _apply_d2_np(q_sg, dx_sg, "dirichlet") - pde_sg.mass_sq * np.sin(q_sg)
    sg_ham_err = float(np.max(np.abs(pt_sg[act_sg] + dH_dq[act_sg])))
    e0_sg = calculate_energy(pde_sg, q_sg, p_sg, dx=dx_sg)
    qh_sg, ph_sg = rollout_pde(pde_sg, q_sg, p_sg, dt=0.001, steps=1000, integrator="yoshida6")
    e1_sg = calculate_energy(pde_sg, qh_sg[-1], ph_sg[-1], dx=dx_sg)
    sg_drift = abs(e1_sg - e0_sg) / (abs(e0_sg) + 1e-12)
    check(
        "36_sine_gordon_hamiltonian_yoshida6",
        sg_ham_err < 1e-8 and sg_drift < 1e-10,
        f"Hamilton eq err={sg_ham_err:.3e}, 1000-step rel |dE/E0|={sg_drift:.3e}",
    )

    # 37. Exact analytical Sine-Gordon standing breather soliton check on [0, 32]
    L_b = 32.0
    nx_b = 256
    x_b = x_grid(nx_b, "dirichlet", domain_len=L_b)
    qb0, pb0 = exact_sine_gordon_breather(x_b, t=0.0, c=1.0, mass=1.0, omega=0.6, x0=16.0)
    qb_ref, pb_ref = exact_sine_gordon_breather(x_b, t=2.0, c=1.0, mass=1.0, omega=0.6, x0=16.0)
    pde_b = PdeConfig.sine_gordon(c=1.0, mass_sq=1.0, boundary="dirichlet", integrator="yoshida6", domain_len=L_b)
    qh_b, ph_b = rollout_pde(pde_b, qb0, pb0, dt=0.01, steps=200, integrator="yoshida6")
    br_err = max(float(np.max(np.abs(qh_b[-1] - qb_ref))), float(np.max(np.abs(ph_b[-1] - pb_ref))))
    check("37_sine_gordon_analytical_breather_soliton", br_err < 1.5e-2, f"max soliton err (T=2.0, nx=256)={br_err:.3e}")

    # 38. Yoshida-6 order conditions & empirical order ~6.0
    y6_w = [
        0.7845136104775573, 0.23557321335935813, -1.177679984178871,
        1.3151863206839112,
        -1.177679984178871, 0.23557321335935813, 0.7845136104775573,
    ]
    s1 = abs(sum(y6_w) - 1.0)
    s3 = abs(sum(w ** 3 for w in y6_w))
    s5 = abs(sum(w ** 5 for w in y6_w))
    pde_y6 = PdeConfig.sine_gordon(c=0.05, mass_sq=4.0, boundary="dirichlet")
    u_y6 = random_initial_condition(nx=16, max_degree=6, boundary="dirichlet", scale=0.6, seed=55)
    qhr, phr = rollout_pde(pde_y6, u_y6[0], u_y6[1], dt=0.002, steps=400, integrator="yoshida6")
    def _sg_err(dt_s: float) -> float:
        ns = int(round(0.8 / dt_s))
        qi, pi = rollout_pde(pde_y6, u_y6[0], u_y6[1], dt=dt_s, steps=ns, integrator="yoshida6")
        return float(np.sqrt(np.sum((qi[-1] - qhr[-1]) ** 2 + (pi[-1] - phr[-1]) ** 2)))
    ey1, ey2 = _sg_err(0.08), _sg_err(0.04)
    ord_y6 = math.log2(ey1 / ey2)
    check(
        "38_yoshida6_order_conditions_and_convergence",
        s1 < 1e-15 and s3 < 1e-14 and s5 < 1e-14 and 5.7 <= ord_y6 <= 6.3,
        f"S1={s1:.1e}, S3={s3:.1e}, S5={s5:.1e}, emp_order={ord_y6:.3f}",
    )

    # 39. exact_wave_mode_energy vs discrete SBP energy
    x_w = x_grid(64, "dirichlet")
    qw = np.sin(4.0 * math.pi * x_w)
    pw = np.zeros_like(qw)
    ew_num = calculate_energy(PdeConfig.wave(c=0.35, boundary="dirichlet"), qw, pw)
    ew_ana = exact_wave_mode_energy(k=4, c=0.35, nx=64, boundary="dirichlet")
    ew_err = abs(ew_num - ew_ana)
    check("39_exact_wave_mode_energy_sbp", ew_err < 1e-12, f"|E_SBP - E_formula|={ew_err:.3e}")

    # 40. Fast O(M log M) odd-extension FFT DST-I kernel triggered at nx=256 (modes=64)
    torch.manual_seed(404)
    m_big = _cast_double(
        SymplecticFNO1d(
            n_blocks=1, modes=64, width=6, sa_layers=3, mlp_hidden=(8,),
            dt=0.01, boundary="dirichlet", use_linear_term=False, folded=True,
        )
    )
    eng_big = m_big.to_rust_engine_f64(nx=256)
    big_spec = eng_big.folded_spectrum()[0]
    u_big = (np.random.default_rng(40).standard_normal((1, 2, 256)) * 0.15).astype(np.float64)
    u_big[..., 0] = u_big[..., -1] = 0.0
    with torch.no_grad():
        yb_pt = m_big(torch.from_numpy(u_big)).numpy()
    yb_rs = eng_big.forward(u_big)
    big_err = float(np.max(np.abs(yb_pt - yb_rs)))
    check(
        "40_fast_fft_dst1_large_grid_parity",
        bool(big_spec["uses_fast_dst"]) and big_err < 1e-12,
        f"nx=256 uses_fast_dst={big_spec['uses_fast_dst']}, f64 err={big_err:.3e}",
    )

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_total = len(results)
    print(f"\nSUMMARY: {n_pass}/{n_total} checks passed.")
    if n_pass == n_total:
        print(f"ALL PASS ({n_pass}/{n_total})")
        return 0
    print("SOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
