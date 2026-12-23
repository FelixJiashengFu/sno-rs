"""Tests for v0.2 deepening features: folded autograd, compositions, U(1)-SNO, Sine-Gordon, Yoshida-6, f64 Rust."""

import numpy as np
import pytest
import torch

from sno_rs.verify import _cast_module_precision
from sno_rs import (
    FNO1d,
    PdeConfig,
    SelfAdjointLinearFNO1d,
    SymplecticFNO1d,
    TrainConfig,
    U1EquivariantSNO1d,
    calculate_energy,
    calculate_mass,
    check_folding_parity,
    check_inverse_consistency,
    check_symplectic_spectrum,
    check_symplecticity,
    check_time_reversibility,
    check_u1_mass_conservation,
    exact_sine_gordon_breather,
    exact_wave_mode_energy,
    generate_trajectory_dataset,
    grid_dx,
    random_initial_condition,
    rollout_pde,
    step_pde,
    step_pde_scipy,
    train_model,
    x_grid,
)


@pytest.mark.parametrize("boundary", ["dirichlet", "periodic"])
@pytest.mark.parametrize("n_layers", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("nx", [17, 18, 32])
def test_differentiable_spectral_folding_forward_and_grad_parity(boundary, n_layers, nx):
    torch.manual_seed(123 + n_layers)
    op = SelfAdjointLinearFNO1d(modes=8, width=6, n_layers=n_layers, boundary=boundary, folded=False)
    rep = check_folding_parity(op, nx=nx, dtype=torch.float64)
    assert rep.max_forward_error < 1e-12, f"Forward mismatch: {rep}"
    assert rep.max_grad_error < 1e-12, f"Grad mismatch: {rep}"


def test_folding_edge_case_modes_larger_than_grid():
    for boundary in ("dirichlet", "periodic"):
        torch.manual_seed(55)
        op = SelfAdjointLinearFNO1d(modes=40, width=5, n_layers=3, boundary=boundary)
        rep = check_folding_parity(op, nx=12, dtype=torch.float64)
        assert rep.max_forward_error < 1e-12
        assert rep.max_grad_error < 1e-12


@pytest.mark.parametrize("boundary", ["dirichlet", "periodic"])
@pytest.mark.parametrize("composition", ["sequential", "strang", "yoshida4"])
def test_compositions_symplecticity_spectrum_inverse_and_rust_f64_parity(boundary, composition):
    torch.manual_seed(77)
    nx = 16
    model = _cast_module_precision(
        SymplecticFNO1d(
            n_blocks=3,
            modes=6,
            width=6,
            sa_layers=3,
            mlp_hidden=(8, 8),
            activation="gelu",
            dt=0.05,
            boundary=boundary,
            use_linear_term=True,
            composition=composition,
            folded=True,
        ),
        torch.float64,
    ).eval()

    sym_rep = check_symplecticity(model, nx=nx, boundary=boundary, dtype=torch.float64)
    assert sym_rep.max_abs_error < 1e-12
    assert sym_rep.det_error < 1e-12

    spec_rep = check_symplectic_spectrum(model, nx=nx, boundary=boundary, dtype=torch.float64)
    assert spec_rep.max_pairing_error < 1e-11

    inv_err = check_inverse_consistency(model, nx=nx, dtype=torch.float64)
    assert inv_err < 1e-12

    if composition in ("strang", "yoshida4"):
        rev_err = check_time_reversibility(model, nx=nx, dtype=torch.float64)
        assert rev_err < 1e-12

    # Rust f64 engine parity & folded spectrum inspection
    eng64 = model.to_rust_engine_f64(nx=nx)
    assert eng64.composition == composition
    u0 = (np.random.default_rng(13).standard_normal((3, 2, nx)) * 0.2).astype(np.float64)
    if boundary == "dirichlet":
        u0[..., 0] = u0[..., -1] = 0.0
    with torch.no_grad():
        y_torch = model(torch.from_numpy(u0)).numpy()
    y_rust = eng64.forward(u0)
    assert np.max(np.abs(y_torch - y_rust)) < 1e-12

    u_back = eng64.inverse(y_rust)
    assert np.max(np.abs(u_back - u0)) < 1e-12

    # Check folded_spectrum matches PyTorch fold_multipliers exactly
    spectra = eng64.folded_spectrum()
    assert len(spectra) == 2 * model.n_blocks
    with torch.no_grad():
        lhi_pt, lmodes_pt = model.fnos[0].fold_multipliers(nx)
    assert abs(spectra[0]["lambda_hi"] - float(lhi_pt.item())) < 1e-12
    assert np.max(np.abs(spectra[0]["lambda_modes"] - lmodes_pt.numpy())) < 1e-12


def test_non_symplectic_baseline_violates_symplectic_eigenvalue_pairing():
    torch.manual_seed(9)
    res_fno = FNO1d(in_channels=2, out_channels=2, modes=6, width=8, n_layers=3, residual=True, dt=1.0)
    spec_rep = check_symplectic_spectrum(res_fno, nx=14, boundary="periodic", dtype=torch.float64)
    assert spec_rep.max_pairing_error > 1e-3


@pytest.mark.parametrize("boundary", ["periodic", "dirichlet"])
@pytest.mark.parametrize("composition", ["strang", "yoshida4"])
def test_u1_equivariant_sno_symplectic_mass_and_rust_f64_parity(boundary, composition):
    torch.manual_seed(33)
    nx = 16
    model = _cast_module_precision(
        U1EquivariantSNO1d(
            n_blocks=2,
            modes=6,
            width=6,
            sa_layers=3,
            mlp_hidden=(8, 8),
            activation="gelu",
            dt=0.05,
            boundary=boundary,
            composition=composition,
        ),
        torch.float64,
    ).eval()

    sym_rep = check_symplecticity(model, nx=nx, boundary=boundary, dtype=torch.float64)
    assert sym_rep.max_abs_error < 1e-12
    assert sym_rep.det_error < 1e-12

    drift = check_u1_mass_conservation(model, steps=50, nx=nx, dtype=torch.float64)
    assert drift < 1e-12

    rev_err = check_time_reversibility(model, nx=nx, dtype=torch.float64)
    assert rev_err < 1e-12

    eng64 = model.to_rust_engine_f64(nx=nx)
    u0 = (np.random.default_rng(21).standard_normal((2, 2, nx)) * 0.25).astype(np.float64)
    if boundary == "dirichlet":
        u0[..., 0] = u0[..., -1] = 0.0
    with torch.no_grad():
        y_pt = model(torch.from_numpy(u0)).numpy()
    y_rs = eng64.forward(u0)
    assert np.max(np.abs(y_pt - y_rs)) < 1e-12


def test_sine_gordon_scipy_parity_breather_and_yoshida6_order():
    # 1. SciPy RK45 parity
    pde_sg = PdeConfig.sine_gordon(c=0.3, mass_sq=1.0, boundary="dirichlet", integrator="rk45")
    u0 = random_initial_condition(nx=48, max_degree=10, boundary="dirichlet", scale=0.6, seed=4)
    q_rs, p_rs = step_pde(pde_sg, u0[0], u0[1], dt=0.002, integrator="rk45")
    q_sp, p_sp = step_pde_scipy(pde_sg, u0[0], u0[1], dt=0.002)
    assert np.max(np.abs(q_rs - q_sp)) < 1e-6
    assert np.max(np.abs(p_rs - p_sp)) < 1e-6

    # 2. Exact analytical standing breather soliton
    L = 32.0
    nx_b = 256
    x = x_grid(nx_b, "dirichlet", domain_len=L)
    qb0, pb0 = exact_sine_gordon_breather(x, t=0.0, c=1.0, mass=1.0, omega=0.6, x0=L / 2.0)
    qb1, pb1 = exact_sine_gordon_breather(x, t=1.5, c=1.0, mass=1.0, omega=0.6, x0=L / 2.0)
    pde_b = PdeConfig.sine_gordon(c=1.0, mass_sq=1.0, boundary="dirichlet", integrator="yoshida6", domain_len=L)
    qh, ph = rollout_pde(pde_b, qb0, pb0, dt=0.01, steps=150, integrator="yoshida6")
    assert np.max(np.abs(qh[-1] - qb1)) < 1e-2
    assert np.max(np.abs(ph[-1] - pb1)) < 1e-2

    # 3. exact_wave_mode_energy matches discrete SBP energy
    nx_w = 50
    x_w = x_grid(nx_w, "dirichlet")
    q_w = np.sin(3.0 * np.pi * x_w)
    p_w = np.zeros_like(q_w)
    e_num = calculate_energy(PdeConfig.wave(c=0.4, boundary="dirichlet"), q_w, p_w)
    e_ana = exact_wave_mode_energy(k=3, c=0.4, nx=nx_w, boundary="dirichlet")
    assert abs(e_num - e_ana) < 1e-12


def test_multistep_trajectory_training_and_zero_shot_superres():
    pde = PdeConfig.klein_gordon(c=0.08, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4")
    ins, tgts = generate_trajectory_dataset(pde, num_samples=64, rollout_k=3, nx=32, dt=0.002, seed=7)
    assert ins.shape == (64, 2, 32)
    assert tgts.shape == (64, 3, 2, 32)

    model = SymplecticFNO1d(
        n_blocks=2, modes=8, width=8, sa_layers=3, mlp_hidden=(8,), dt=0.002,
        boundary="dirichlet", composition="strang", folded=True,
    )
    cfg = TrainConfig(epochs=3, batch_size=32, lr=5e-3, device="cpu", rollout_k=3, energy_weight=1e-3, seed=7)
    hist = train_model(model, ins, tgts, cfg=cfg, pde=pde, verbose=False)
    assert len(hist["train_loss"]) == 3
    assert np.isfinite(hist["train_loss"][-1])

    # Zero-shot evaluation at higher resolution nx=96 & compilation to RustSNOEngine
    model.eval()
    eng96 = model.to_rust_engine(nx=96)
    u96 = random_initial_condition(nx=96, max_degree=8, boundary="dirichlet", scale=0.3, seed=11).astype(np.float32)
    y_rs = eng96.forward(u96)
    with torch.no_grad():
        y_pt = model(torch.from_numpy(u96).unsqueeze(0))[0].numpy()
    assert y_rs.shape == (2, 96)
    assert np.max(np.abs(y_rs - y_pt)) < 1e-5
