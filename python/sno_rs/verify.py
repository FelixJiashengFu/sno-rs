"""Mathematical verification diagnostics: self-adjointness and Jacobian symplecticity."""

from __future__ import annotations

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
    active_dim: int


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
    """Construct the exact discrete matrix of `operator` on R^{nx} and verify symmetry."""
    import copy

    op_copy = _cast_module_precision(copy.deepcopy(operator), dtype)
    op_copy.eval()

    with torch.no_grad():
        eye = torch.eye(nx, dtype=dtype).unsqueeze(1)  # (nx, 1, nx)
        cols = op_copy(eye).squeeze(1)  # (nx, nx), row j is output for e_j
        M = cols.T.cpu().numpy()

    if boundary == "dirichlet":
        M_sub = M[1:-1, 1:-1]
    else:
        M_sub = M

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


def check_symplecticity(
    model: nn.Module,
    u: Optional[torch.Tensor] = None,
    nx: int = 16,
    boundary: Optional[str] = None,
    dtype: torch.dtype = torch.float64,
) -> SymplecticReport:
    """Compute the exact autograd Jacobian D Phi(u) and test ||J_Phi^T J J_Phi - J||_inf."""
    import copy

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

    # Function mapping flattened active DOFs (2m,) -> flattened active DOFs (2m,)
    base = u_test[0].clone()

    def map_active(z_flat: torch.Tensor) -> torch.Tensor:
        full = base.clone()
        full[0, active_t] = z_flat[:m]
        full[1, active_t] = z_flat[m:]
        out = m_copy(full.unsqueeze(0))[0]
        return torch.cat([out[0, active_t], out[1, active_t]], dim=0)

    z0 = torch.cat([base[0, active_t], base[1, active_t]], dim=0).requires_grad_(True)
    jac = torch.func.jacrev(map_active)(z0).detach().cpu().numpy()

    J = np.zeros((2 * m, 2 * m), dtype=np.float64)
    J[:m, m:] = np.eye(m)
    J[m:, :m] = -np.eye(m)

    symp_err = jac.T @ J @ jac - J
    max_abs = float(np.max(np.abs(symp_err)))
    rel = float(np.linalg.norm(symp_err) / np.linalg.norm(J))
    return SymplecticReport(max_abs_error=max_abs, relative_error=rel, active_dim=2 * m)
