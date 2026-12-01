"""Tests for Rust PDE integrators, SciPy RK45 parity, Maxwell coordinates, and determinism."""

import numpy as np
import pytest

from sno_rs.pde import (
    PdeConfig,
    calculate_energy,
    generate_dataset,
    grid_dx,
    maxwell_eb_from_ae,
    random_initial_condition,
    rollout_pde,
    step_pde,
    step_pde_scipy,
)


@pytest.mark.parametrize(
    "pde",
    [
        PdeConfig.wave(c=0.05, boundary="dirichlet", integrator="rk45"),
        PdeConfig.klein_gordon(c=0.1, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="rk45"),
        PdeConfig.klein_gordon(c=0.1, mass_sq=1.0, cubic=1.0, focusing=True, boundary="dirichlet", integrator="rk45"),
        PdeConfig.schrodinger(alpha=0.1, cubic=0.5, boundary="periodic", integrator="rk45"),
        PdeConfig.maxwell_canonical(c=1.0, boundary="dirichlet", integrator="rk45"),
        PdeConfig.maxwell_eb(c=1.0, boundary="dirichlet", integrator="rk45"),
    ],
)
def test_rust_rk45_matches_scipy_solve_ivp(pde):
    nx = 64
    dt = 0.001
    u0 = random_initial_condition(nx=nx, max_degree=12, boundary=pde.boundary, scale=0.35, seed=11)
    q_rs, p_rs = step_pde(pde, u0[0], u0[1], dt=dt, integrator="rk45")
    q_sp, p_sp = step_pde_scipy(pde, u0[0], u0[1], dt=dt)

    err_q = float(np.max(np.abs(q_rs - q_sp)))
    err_p = float(np.max(np.abs(p_rs - p_sp)))
    assert err_q < 1e-6, f"{pde.name}: max |dq|={err_q}"
    assert err_p < 1e-6, f"{pde.name}: max |dp|={err_p}"


def test_symplectic_yoshida4_energy_conservation_and_noncanonical_guard():
    nx = 64
    dt = 0.001
    steps = 1000
    for pde in [
        PdeConfig.wave(c=0.2, boundary="dirichlet", integrator="yoshida4"),
        PdeConfig.klein_gordon(c=0.15, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4"),
        PdeConfig.schrodinger(alpha=0.1, cubic=0.5, boundary="periodic", integrator="yoshida4"),
        PdeConfig.maxwell_canonical(c=1.0, boundary="dirichlet", integrator="yoshida4"),
    ]:
        u0 = random_initial_condition(nx=nx, max_degree=8, boundary=pde.boundary, scale=0.3, seed=5)
        dx = grid_dx(nx, pde.boundary)
        e0 = calculate_energy(pde, u0[0], u0[1], dx=dx)
        qh, ph = rollout_pde(pde, u0[0], u0[1], dt=dt, steps=steps, integrator="yoshida4")
        e_end = calculate_energy(pde, qh[-1], ph[-1], dx=dx)
        rel_err = abs(e_end - e0) / (abs(e0) + 1e-12)
        assert rel_err < 1e-8, f"{pde.name} rel energy drift={rel_err}"

    # Non-canonical MaxwellEB explicitly rejects Verlet/Yoshida4
    with pytest.raises(ValueError):
        u0 = random_initial_condition(nx=32, boundary="dirichlet", seed=0)
        step_pde(PdeConfig.maxwell_eb(c=1.0), u0[0], u0[1], dt=0.001, integrator="yoshida4")


def test_maxwell_canonical_ae_recovers_eb_and_preserves_canonical_symplectic_form():
    # Verify MaxwellEB does NOT preserve canonical symplectic form omega0, while MaxwellCanonical DOES.
    nx = 50
    dt = 0.001
    u1 = random_initial_condition(nx=nx, max_degree=8, boundary="dirichlet", scale=0.3, seed=1)
    u2 = random_initial_condition(nx=nx, max_degree=8, boundary="dirichlet", scale=0.3, seed=2)

    # Canonical (A, E)
    pde_ae = PdeConfig.maxwell_canonical(c=1.0, boundary="dirichlet", integrator="yoshida4")
    a1n, e1n = step_pde(pde_ae, u1[0], u1[1], dt=dt)
    a2n, e2n = step_pde(pde_ae, u2[0], u2[1], dt=dt)
    w0_ae = float(np.dot(u1[0], u2[1]) - np.dot(u1[1], u2[0]))
    w1_ae = float(np.dot(a1n, e2n) - np.dot(e1n, a2n))
    assert abs(w1_ae - w0_ae) < 1e-10

    # Non-canonical (E, B)
    pde_eb = PdeConfig.maxwell_eb(c=1.0, boundary="dirichlet", integrator="rk45")
    eb1n_e, eb1n_b = step_pde(pde_eb, u1[0], u1[1], dt=dt)
    eb2n_e, eb2n_b = step_pde(pde_eb, u2[0], u2[1], dt=dt)
    w0_eb = float(np.dot(u1[0], u2[1]) - np.dot(u1[1], u2[0]))
    w1_eb = float(np.dot(eb1n_e, eb2n_b) - np.dot(eb1n_b, eb2n_e))
    assert abs(w1_eb - w0_eb) > 1e-3

    # Recover (E, B) from (A, E)
    e_rec, b_rec = maxwell_eb_from_ae(a1n, e1n, c=1.0, boundary="dirichlet")
    assert e_rec.shape == (nx,) and b_rec.shape == (nx,)
    assert np.allclose(e_rec, e1n)


def test_parallel_dataset_determinism_and_exact_dt():
    pde = PdeConfig.wave(c=0.05, boundary="dirichlet", integrator="yoshida4")
    ins1, tgts1 = generate_dataset(pde, num_samples=64, nx=50, dt=0.001, seed=777)
    ins2, tgts2 = generate_dataset(pde, num_samples=64, nx=50, dt=0.001, seed=777)
    assert ins1.shape == (64, 2, 50)
    assert tgts1.shape == (64, 2, 50)
    assert np.array_equal(ins1, ins2)
    assert np.array_equal(tgts1, tgts2)
    # Check dt=0.001 matches step_pde exactly (not 1/999)
    q_s, p_s = step_pde(pde, ins1[0, 0], ins1[0, 1], dt=0.001)
    assert np.allclose(tgts1[0, 0], q_s, atol=1e-6)
    assert np.allclose(tgts1[0, 1], p_s, atol=1e-6)
