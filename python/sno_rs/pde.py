"""Unified Hamiltonian PDE configurations, Rust-accelerated integrators, and SciPy references."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

from sno_rs import _core

BoundaryType = Literal["dirichlet", "periodic"]
IntegratorType = Literal["rk4", "rk45", "verlet", "yoshida4", "yoshida6"]
PdeName = Literal[
    "wave",
    "klein_gordon",
    "sine_gordon",
    "schrodinger",
    "maxwell_canonical",
    "maxwell_eb",
]


@dataclass(frozen=True)
class PdeConfig:
    """Configuration for a 1D Hamiltonian PDE on ``[0, domain_len]``."""

    name: PdeName = "wave"
    c: float = 0.05
    mass_sq: float = 1.0
    cubic: float = 1.0
    focusing: bool = False
    alpha: float = 0.1
    boundary: BoundaryType = "dirichlet"
    integrator: IntegratorType = "yoshida4"
    domain_len: float = 1.0

    @classmethod
    def wave(
        cls,
        c: float = 0.05,
        boundary: BoundaryType = "dirichlet",
        integrator: IntegratorType = "yoshida4",
        domain_len: float = 1.0,
    ) -> "PdeConfig":
        return cls(name="wave", c=c, boundary=boundary, integrator=integrator, domain_len=domain_len)

    @classmethod
    def klein_gordon(
        cls,
        c: float = 0.1,
        mass_sq: float = 1.0,
        cubic: float = 1.0,
        focusing: bool = False,
        boundary: BoundaryType = "dirichlet",
        integrator: IntegratorType = "yoshida4",
        domain_len: float = 1.0,
    ) -> "PdeConfig":
        return cls(
            name="klein_gordon",
            c=c,
            mass_sq=mass_sq,
            cubic=cubic,
            focusing=focusing,
            boundary=boundary,
            integrator=integrator,
            domain_len=domain_len,
        )

    @classmethod
    def sine_gordon(
        cls,
        c: float = 1.0,
        mass_sq: float = 1.0,
        boundary: BoundaryType = "dirichlet",
        integrator: IntegratorType = "yoshida4",
        domain_len: float = 1.0,
    ) -> "PdeConfig":
        return cls(
            name="sine_gordon",
            c=c,
            mass_sq=mass_sq,
            boundary=boundary,
            integrator=integrator,
            domain_len=domain_len,
        )

    @classmethod
    def schrodinger(
        cls,
        alpha: float = 0.1,
        cubic: float = 0.0,
        boundary: BoundaryType = "dirichlet",
        integrator: IntegratorType = "yoshida4",
        domain_len: float = 1.0,
    ) -> "PdeConfig":
        return cls(
            name="schrodinger",
            alpha=alpha,
            cubic=cubic,
            boundary=boundary,
            integrator=integrator,
            domain_len=domain_len,
        )

    @classmethod
    def maxwell_canonical(
        cls,
        c: float = 1.0,
        boundary: BoundaryType = "dirichlet",
        integrator: IntegratorType = "yoshida4",
        domain_len: float = 1.0,
    ) -> "PdeConfig":
        return cls(
            name="maxwell_canonical",
            c=c,
            boundary=boundary,
            integrator=integrator,
            domain_len=domain_len,
        )

    @classmethod
    def maxwell_eb(
        cls,
        c: float = 1.0,
        boundary: BoundaryType = "dirichlet",
        integrator: IntegratorType = "rk45",
        domain_len: float = 1.0,
    ) -> "PdeConfig":
        return cls(
            name="maxwell_eb",
            c=c,
            boundary=boundary,
            integrator=integrator,
            domain_len=domain_len,
        )


def x_grid(nx: int, boundary: BoundaryType = "dirichlet", domain_len: float = 1.0) -> np.ndarray:
    """Return 1D grid matching the boundary condition (no duplicate periodic endpoint)."""
    if boundary == "dirichlet":
        return np.linspace(0.0, domain_len, nx, dtype=np.float64)
    if boundary == "periodic":
        return np.arange(nx, dtype=np.float64) * (domain_len / float(nx))
    raise ValueError(f"Unknown boundary condition: {boundary}")


def grid_dx(nx: int, boundary: BoundaryType = "dirichlet", domain_len: float = 1.0) -> float:
    if boundary == "dirichlet":
        return domain_len / float(nx - 1)
    if boundary == "periodic":
        return domain_len / float(nx)
    raise ValueError(f"Unknown boundary condition: {boundary}")


def random_initial_condition(
    nx: int,
    max_degree: int = 20,
    boundary: BoundaryType = "dirichlet",
    scale: float = 1.0,
    seed: int = 0,
    domain_len: float = 1.0,
) -> np.ndarray:
    """Deterministic initial condition of shape ``(2, nx)`` in float64 via Rust."""
    return _core.random_initial_condition(
        nx=nx,
        max_degree=max_degree,
        boundary=boundary,
        scale=scale,
        seed=seed,
        domain_len=domain_len,
    )


def generate_dataset(
    pde: PdeConfig,
    num_samples: int,
    nx: int = 100,
    dt: float = 0.001,
    max_degree: int = 20,
    scale: float = 1.0,
    seed: int = 42,
    integrator: Optional[IntegratorType] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate ``(inputs, targets)`` of shape ``(num_samples, 2, nx)`` in parallel via Rust."""
    return _core.generate_dataset(
        pde_name=pde.name,
        num_samples=num_samples,
        nx=nx,
        dt=dt,
        c=pde.c,
        mass_sq=pde.mass_sq,
        cubic=pde.cubic,
        focusing=pde.focusing,
        alpha=pde.alpha,
        boundary=pde.boundary,
        integrator=integrator or pde.integrator,
        max_degree=max_degree,
        scale=scale,
        seed=seed,
        domain_len=pde.domain_len,
    )


def generate_trajectory_dataset(
    pde: PdeConfig,
    num_samples: int,
    rollout_k: int = 5,
    nx: int = 100,
    dt: float = 0.001,
    max_degree: int = 20,
    scale: float = 1.0,
    seed: int = 42,
    integrator: Optional[IntegratorType] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate ``(inputs, targets)`` with ``targets`` of shape ``(num_samples, rollout_k, 2, nx)``."""
    return _core.generate_trajectory_dataset(
        pde_name=pde.name,
        num_samples=num_samples,
        rollout_k=rollout_k,
        nx=nx,
        dt=dt,
        c=pde.c,
        mass_sq=pde.mass_sq,
        cubic=pde.cubic,
        focusing=pde.focusing,
        alpha=pde.alpha,
        boundary=pde.boundary,
        integrator=integrator or pde.integrator,
        max_degree=max_degree,
        scale=scale,
        seed=seed,
        domain_len=pde.domain_len,
    )


def step_pde(
    pde: PdeConfig,
    q: np.ndarray,
    p: np.ndarray,
    dt: float = 0.001,
    integrator: Optional[IntegratorType] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Advance ``(q, p)`` by one step ``dt`` using the Rust backend."""
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    return _core.step_pde(
        pde_name=pde.name,
        q=q_arr,
        p=p_arr,
        dt=dt,
        c=pde.c,
        mass_sq=pde.mass_sq,
        cubic=pde.cubic,
        focusing=pde.focusing,
        alpha=pde.alpha,
        boundary=pde.boundary,
        integrator=integrator or pde.integrator,
        domain_len=pde.domain_len,
    )


def rollout_pde(
    pde: PdeConfig,
    q0: np.ndarray,
    p0: np.ndarray,
    dt: float = 0.001,
    steps: int = 1000,
    integrator: Optional[IntegratorType] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Roll out exact/numerical PDE trajectory for ``steps`` steps via Rust."""
    q_arr = np.ascontiguousarray(q0, dtype=np.float64)
    p_arr = np.ascontiguousarray(p0, dtype=np.float64)
    return _core.rollout_pde(
        pde_name=pde.name,
        q0=q_arr,
        p0=p_arr,
        dt=dt,
        steps=steps,
        c=pde.c,
        mass_sq=pde.mass_sq,
        cubic=pde.cubic,
        focusing=pde.focusing,
        alpha=pde.alpha,
        boundary=pde.boundary,
        integrator=integrator or pde.integrator,
        domain_len=pde.domain_len,
    )


def calculate_energy(
    pde: PdeConfig,
    q: np.ndarray,
    p: np.ndarray,
    dx: Optional[float] = None,
) -> float:
    """Compute exact discrete Hamiltonian energy consistent with ``D2``."""
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    if dx is None:
        dx = grid_dx(len(q_arr), pde.boundary, pde.domain_len)
    return float(
        _core.calculate_energy(
            pde_name=pde.name,
            q=q_arr,
            p=p_arr,
            dx=float(dx),
            c=pde.c,
            mass_sq=pde.mass_sq,
            cubic=pde.cubic,
            focusing=pde.focusing,
            alpha=pde.alpha,
            boundary=pde.boundary,
        )
    )


def calculate_mass(q: np.ndarray, p: np.ndarray, dx: float = 1.0) -> float:
    """Compute discrete U(1) Noether mass ``dx * sum(q^2 + p^2)``."""
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    return float(_core.calculate_mass(q_arr, p_arr, float(dx)))


def calculate_momentum(
    q: np.ndarray, p: np.ndarray, dx: float = 1.0, boundary: BoundaryType = "periodic"
) -> float:
    """Compute discrete canonical field momentum ``-dx * sum(p * D1(q))``."""
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    return float(_core.calculate_momentum(q_arr, p_arr, float(dx), boundary))


def exact_sine_gordon_breather(
    x: np.ndarray,
    t: float,
    c: float = 1.0,
    mass: float = 1.0,
    omega: float = 0.6,
    x0: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact analytical standing breather solution for ``q_tt - c^2 q_xx + m^2 sin(q) = 0``."""
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    return _core.exact_sine_gordon_breather(x_arr, float(t), float(c), float(mass), float(omega), float(x0))


def exact_wave_mode_energy(
    k: int, c: float, nx: int, boundary: BoundaryType = "dirichlet", domain_len: float = 1.0
) -> float:
    """Exact discrete SBP eigenmode energy for the linear wave equation on mode ``k``."""
    return float(_core.exact_wave_mode_energy(int(k), float(c), int(nx), boundary, float(domain_len)))


def maxwell_eb_from_ae(
    a: np.ndarray,
    e: np.ndarray,
    dx: Optional[float] = None,
    c: float = 1.0,
    boundary: BoundaryType = "dirichlet",
) -> Tuple[np.ndarray, np.ndarray]:
    """Recover physical ``(E, B = c dA/dx)`` from canonical ``(A, E)`` coordinates."""
    a_arr = np.ascontiguousarray(a, dtype=np.float64)
    e_arr = np.ascontiguousarray(e, dtype=np.float64)
    if dx is None:
        dx = grid_dx(len(a_arr), boundary)
    return _core.maxwell_eb_from_ae(a=a_arr, e=e_arr, dx=float(dx), c=c, boundary=boundary)


# ---------------------------------------------------------------------------
# Pure Python / SciPy Reference Implementations (for Parity & Benchmarking)
# ---------------------------------------------------------------------------


def _apply_d2_py(u: np.ndarray, dx: float, boundary: BoundaryType) -> np.ndarray:
    out = np.zeros_like(u, dtype=np.float64)
    inv_dx2 = 1.0 / (dx * dx)
    if boundary == "dirichlet":
        out[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) * inv_dx2
    else:
        out[:] = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) * inv_dx2
    return out


def _apply_d1_py(u: np.ndarray, dx: float, boundary: BoundaryType) -> np.ndarray:
    out = np.zeros_like(u, dtype=np.float64)
    inv_2dx = 0.5 / dx
    if boundary == "dirichlet":
        out[1:-1] = (u[2:] - u[:-2]) * inv_2dx
    else:
        out[:] = (np.roll(u, -1) - np.roll(u, 1)) * inv_2dx
    return out


def step_pde_scipy(
    pde: PdeConfig,
    q: np.ndarray,
    p: np.ndarray,
    dt: float = 0.001,
    rtol: float = 1e-8,
    atol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure Python / SciPy ``solve_ivp(RK45)`` reference step."""
    from scipy.integrate import solve_ivp

    q = np.asarray(q, dtype=np.float64).copy()
    p = np.asarray(p, dtype=np.float64).copy()
    nx = len(q)
    dx = grid_dx(nx, pde.boundary, pde.domain_len)
    if pde.boundary == "dirichlet":
        q[0] = q[-1] = 0.0
        p[0] = p[-1] = 0.0

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        qq, pp = y[:nx], y[nx:]
        if pde.name in ("wave", "maxwell_canonical"):
            dq = pp.copy()
            dp = (pde.c ** 2) * _apply_d2_py(qq, dx, pde.boundary)
        elif pde.name == "klein_gordon":
            dq = pp.copy()
            sign = 1.0 if pde.focusing else -1.0
            dp = (pde.c ** 2) * _apply_d2_py(qq, dx, pde.boundary) + sign * (
                pde.mass_sq * qq + pde.cubic * (qq ** 3)
            )
        elif pde.name == "sine_gordon":
            dq = pp.copy()
            dp = (pde.c ** 2) * _apply_d2_py(qq, dx, pde.boundary) - pde.mass_sq * np.sin(qq)
        elif pde.name == "schrodinger":
            mag2 = qq ** 2 + pp ** 2
            dq = -pde.alpha * _apply_d2_py(pp, dx, pde.boundary) + pde.cubic * mag2 * pp
            dp = pde.alpha * _apply_d2_py(qq, dx, pde.boundary) - pde.cubic * mag2 * qq
        elif pde.name == "maxwell_eb":
            dq = pde.c * _apply_d1_py(pp, dx, pde.boundary)
            dp = pde.c * _apply_d1_py(qq, dx, pde.boundary)
        else:
            raise ValueError(f"Unknown PDE: {pde.name}")
        if pde.boundary == "dirichlet":
            dq[0] = dq[-1] = 0.0
            dp[0] = dp[-1] = 0.0
        return np.concatenate([dq, dp])

    sol = solve_ivp(rhs, [0.0, dt], np.concatenate([q, p]), method="RK45", rtol=rtol, atol=atol)
    y_end = sol.y[:, -1]
    return y_end[:nx], y_end[nx:]


def generate_dataset_scipy(
    pde: PdeConfig,
    num_samples: int,
    nx: int = 100,
    dt: float = 0.001,
    max_degree: int = 20,
    scale: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure Python + SciPy dataset generator baseline for benchmarking."""
    inputs = np.zeros((num_samples, 2, nx), dtype=np.float32)
    targets = np.zeros((num_samples, 2, nx), dtype=np.float32)
    for i in range(num_samples):
        u0 = random_initial_condition(
            nx=nx,
            max_degree=max_degree,
            boundary=pde.boundary,
            scale=scale,
            seed=seed + i * 17 + 1,
            domain_len=pde.domain_len,
        )
        qn, pn = step_pde_scipy(pde, u0[0], u0[1], dt=dt)
        inputs[i] = u0.astype(np.float32)
        targets[i, 0] = qn.astype(np.float32)
        targets[i, 1] = pn.astype(np.float32)
    return inputs, targets
