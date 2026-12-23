"""Mathematical verification diagnostics: self-adjointness, symplecticity, reversibility, folding & U(1)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class SelfAdjointReport:
    relative_asymmetry: float
    min_eigenvalue: float
    max_eigenvalue: float
    is_psd: bool
    boundary: str


@dataclass(frozen=True)
class SymplecticReport:
    max_abs_error: float
    relative_error: float
    det_error: float
    active_dim: int


@dataclass(frozen=True)
class SymplecticSpectrumReport:
    max_pairing_error: float
    max_unit_circle_dev: float
    num_eigenvalues: int


@dataclass(frozen=True)
class FoldingParityReport:
    max_forward_error: float
    max_grad_error: float
    boundary: str
    n_layers: int


def _cast_module_precision(mod: nn.Module, real_dtype: torch.dtype) -> nn.Module:
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    for p in mod.parameters():
        p.data = p.data.to(device="cpu", dtype=complex_dtype if p.is_complex() else real_dtype)
    for b in mod.buffers():
        if b.is_floating_point() or b.is_complex():
            b.data = b.data.to(device="cpu", dtype=complex_dtype if b.is_complex() else real_dtype)
    return mod


def check_self_adjoint(
    operator: nn.Module,
    nx: int = 32,
    boundary: str = "dirichlet",
    dtype: torch.dtype = torch.float64,
) -> SelfAdjointReport:
    """Construct the exact discrete matrix of ``operator`` on R^{nx} and verify symmetry."""
    op_copy = _cast_module_precision(copy.deepcopy(operator), dtype)
    op_copy.eval()

    with torch.no_grad():
        eye = torch.eye(nx, dtype=dtype).unsqueeze(1)  # (nx, 1, nx)
        cols = op_copy(eye).squeeze(1)  # (nx, nx), row j is output for e_j
        M = cols.T.cpu().numpy()

    M_sub = M[1:-1, 1:-1] if boundary == "dirichlet" else M
    norm = float(np.linalg.norm(M_sub)) + 1e-15
    rel_asym = float(np.linalg.norm(M_sub - M_sub.T) / norm)
    evals = np.linalg.eigvalsh(0.5 * (M_sub + M_sub.T))
    min_eig = float(evals.min())
    max_eig = float(evals.max())

    return SelfAdjointReport(
        relative_asymmetry=rel_asym,
        min_eigenvalue=min_eig,
        max_eigenvalue=max_eig,
        is_psd=bool(min_eig >= -1e-7 * max(1.0, abs(max_eig))),
        boundary=boundary,
    )


def _compute_active_jacobian(
    model: nn.Module,
    u: Optional[torch.Tensor],
    nx: int,
    boundary: Optional[str],
    dtype: torch.dtype,
) -> tuple[np.ndarray, int]:
    m_copy = _cast_module_precision(copy.deepcopy(model), dtype)
    m_copy.eval()

    if boundary is None:
        boundary = getattr(m_copy, "boundary", "periodic")
    zero_ep = boundary == "dirichlet"

    if u is None:
        gen = torch.Generator().manual_seed(0)
        u_test = 0.25 * torch.randn(1, 2, nx, generator=gen, dtype=dtype)
        if zero_ep:
            u_test[..., 0] = 0.0
            u_test[..., -1] = 0.0
    else:
        u_test = u.detach().cpu().to(dtype=dtype).clone()
        if u_test.ndim == 2:
            u_test = u_test.unsqueeze(0)
        nx = u_test.shape[-1]

    active = np.arange(1, nx - 1) if zero_ep else np.arange(nx)
    m = len(active)
    active_t = torch.tensor(active, dtype=torch.long)
    base = u_test[0].clone()

    def map_active(z_flat: torch.Tensor) -> torch.Tensor:
        full = base.clone()
        full[0, active_t] = z_flat[:m]
        full[1, active_t] = z_flat[m:]
        out = m_copy(full.unsqueeze(0))[0]
        return torch.cat([out[0, active_t], out[1, active_t]], dim=0)

    z0 = torch.cat([base[0, active_t], base[1, active_t]], dim=0).requires_grad_(True)
    jac = torch.func.jacrev(map_active)(z0).detach().cpu().numpy()
    return jac, m


def check_symplecticity(
    model: nn.Module,
    u: Optional[torch.Tensor] = None,
    nx: int = 16,
    boundary: Optional[str] = None,
    dtype: torch.dtype = torch.float64,
) -> SymplecticReport:
    """Compute exact autograd Jacobian D Phi(u) and test ``||J_Phi^T J J_Phi - J||_inf`` & ``|det - 1|``."""
    jac, m = _compute_active_jacobian(model, u, nx, boundary, dtype)

    J = np.zeros((2 * m, 2 * m), dtype=np.float64)
    J[:m, m:] = np.eye(m)
    J[m:, :m] = -np.eye(m)

    symp_err = jac.T @ J @ jac - J
    max_abs = float(np.max(np.abs(symp_err)))
    rel = float(np.linalg.norm(symp_err) / np.linalg.norm(J))
    det_err = float(abs(np.linalg.det(jac) - 1.0))
    return SymplecticReport(max_abs_error=max_abs, relative_error=rel, det_error=det_err, active_dim=2 * m)


def check_symplectic_spectrum(
    model: nn.Module,
    u: Optional[torch.Tensor] = None,
    nx: int = 16,
    boundary: Optional[str] = None,
    dtype: torch.dtype = torch.float64,
) -> SymplecticSpectrumReport:
    """Verify the symplectic eigenvalue pairing theorem: every ``mu`` pairs with ``1 / mu``."""
    jac, _ = _compute_active_jacobian(model, u, nx, boundary, dtype)
    eigs = np.linalg.eigvals(jac)
    inv_eigs = 1.0 / eigs
    # For every eigenvalue mu, find nearest eigenvalue to 1/mu (symmetric pairing check)
    max_pair = 0.0
    for inv_mu in inv_eigs:
        d = float(np.min(np.abs(eigs - inv_mu)))
        if d > max_pair:
            max_pair = d
    max_uc = float(np.max(np.abs(np.abs(eigs) - 1.0)))
    return SymplecticSpectrumReport(
        max_pairing_error=max_pair,
        max_unit_circle_dev=max_uc,
        num_eigenvalues=len(eigs),
    )


def check_time_reversibility(
    model: nn.Module,
    u: Optional[torch.Tensor] = None,
    nx: int = 24,
    dtype: torch.dtype = torch.float64,
) -> float:
    """Test ``||Phi_{-dt}(Phi_{+dt}(u)) - u||_inf`` (must be ~0 for Strang / Yoshida4)."""
    m_copy = _cast_module_precision(copy.deepcopy(model), dtype).eval()
    boundary = getattr(m_copy, "boundary", "dirichlet")
    if u is None:
        gen = torch.Generator().manual_seed(3)
        u_test = 0.25 * torch.randn(2, 2, nx, generator=gen, dtype=dtype)
        if boundary == "dirichlet":
            u_test[..., 0] = 0.0
            u_test[..., -1] = 0.0
    else:
        u_test = u.detach().cpu().to(dtype=dtype)
    with torch.no_grad():
        y1 = m_copy.forward_scaled(u_test, 1.0)
        y_back = m_copy.forward_scaled(y1, -1.0)
    return float(torch.max(torch.abs(y_back - u_test)).item())


def check_inverse_consistency(
    model: nn.Module,
    u: Optional[torch.Tensor] = None,
    nx: int = 24,
    dtype: torch.dtype = torch.float64,
) -> float:
    """Test ``||Phi^{-1}(Phi(u)) - u||_inf`` using closed-form inverse."""
    m_copy = _cast_module_precision(copy.deepcopy(model), dtype).eval()
    boundary = getattr(m_copy, "boundary", "dirichlet")
    if u is None:
        gen = torch.Generator().manual_seed(5)
        u_test = 0.25 * torch.randn(2, 2, nx, generator=gen, dtype=dtype)
        if boundary == "dirichlet":
            u_test[..., 0] = 0.0
            u_test[..., -1] = 0.0
    else:
        u_test = u.detach().cpu().to(dtype=dtype)
    with torch.no_grad():
        y1 = m_copy(u_test)
        y_back = m_copy.inverse(y1)
    return float(torch.max(torch.abs(y_back - u_test)).item())


def check_folding_parity(
    operator: nn.Module,
    nx: int = 32,
    dtype: torch.dtype = torch.float64,
) -> FoldingParityReport:
    """Verify forward AND backward autograd gradient parity between unfolded and folded SAFNO."""
    op_u = _cast_module_precision(copy.deepcopy(operator), dtype)
    op_f = _cast_module_precision(copy.deepcopy(operator), dtype)
    op_u.folded = False
    op_f.folded = True

    gen = torch.Generator().manual_seed(17)
    x = torch.randn(3, 1, nx, generator=gen, dtype=dtype)
    if op_u.boundary == "dirichlet":
        x[..., 0] = 0.0
        x[..., -1] = 0.0
    w_loss = torch.randn(3, 1, nx, generator=gen, dtype=dtype)

    y_u = op_u(x)
    y_f = op_f(x)
    fwd_err = float(torch.max(torch.abs(y_u - y_f)).item())

    loss_u = torch.sum(y_u * w_loss)
    loss_f = torch.sum(y_f * w_loss)
    loss_u.backward()
    loss_f.backward()

    max_grad_err = 0.0
    for (_, pu), (_, pf) in zip(op_u.named_parameters(), op_f.named_parameters()):
        assert pu.grad is not None and pf.grad is not None
        g_err = float(torch.max(torch.abs(pu.grad - pf.grad)).item())
        if g_err > max_grad_err:
            max_grad_err = g_err

    return FoldingParityReport(
        max_forward_error=fwd_err,
        max_grad_error=max_grad_err,
        boundary=str(op_u.boundary),
        n_layers=int(op_u.N_LAYERS),
    )


def check_u1_mass_conservation(
    model: nn.Module,
    steps: int = 50,
    nx: int = 32,
    dtype: torch.dtype = torch.float64,
) -> float:
    """Roll out a U(1)-equivariant model and return max relative L2 mass drift."""
    m_copy = _cast_module_precision(copy.deepcopy(model), dtype).eval()
    boundary = getattr(m_copy, "boundary", "periodic")
    gen = torch.Generator().manual_seed(19)
    u = 0.3 * torch.randn(2, 2, nx, generator=gen, dtype=dtype)
    if boundary == "dirichlet":
        u[..., 0] = 0.0
        u[..., -1] = 0.0
    m0 = torch.sum(u[:, 0] ** 2 + u[:, 1] ** 2, dim=-1)
    max_drift = 0.0
    state = u
    with torch.no_grad():
        for _ in range(steps):
            state = m_copy(state)
            mk = torch.sum(state[:, 0] ** 2 + state[:, 1] ** 2, dim=-1)
            rel = float(torch.max(torch.abs(mk - m0) / (m0 + 1e-15)).item())
            if rel > max_drift:
                max_drift = rel
    return max_drift
