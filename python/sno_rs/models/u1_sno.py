"""U(1)-Equivariant Symplectic Neural Operator (simultaneous symplectic + Noether mass conservation)."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from sno_rs._core import RustU1SNOEngine, RustU1SNOEngineF64
from sno_rs.models.safno import BoundaryType, SelfAdjointLinearFNO1d
from sno_rs.models.sno import (
    ActivationType,
    CompositionType,
    _YOSHIDA4_W0,
    _YOSHIDA4_W1,
    _create_pointwise_mlp,
    _export_mlp_weights,
)


class U1EquivariantSNO1d(nn.Module):
    """Symplectic AND U(1)-equivariant splitting operator for Schrödinger / GP-type PDEs.

    Represents ``i psi_t = L psi + V(|psi|^2) psi`` (``psi = q + i p``) via Strang splitting:
    - Nonlinear potential kick: ``psi <- exp(-i * dt/2 * V(|psi|^2)) * psi``
    - Linear dispersion flow: ``psi_hat[m] <- exp(-i * dt * lambda[m]) * psi_hat[m]``
      where ``lambda[m]`` are the exact folded real eigenvalues of ``SelfAdjointLinearFNO1d``.
    - Nonlinear potential kick: ``psi <- exp(-i * dt/2 * V(|psi|^2)) * psi``

    Properties holding identically for *any* parameters:
    1. Canonical symplecticity: ``(D Phi)^T J (D Phi) = J``, ``det D Phi = +1``.
    2. Exact U(1) Noether mass conservation: ``||psi_{t+dt}||_2^2 = ||psi_t||_2^2``.
    3. Exact time-reversibility under ``composition="strang"`` or ``"yoshida4"``.
    4. Exact spectral folding (0-approximation, fast autograd training & Rust rollout).
    """

    def __init__(
        self,
        n_blocks: int = 2,
        modes: int = 32,
        width: int = 16,
        sa_layers: int = 3,
        mlp_hidden: Sequence[int] = (24, 24),
        activation: ActivationType = "gelu",
        dt: float = 0.001,
        boundary: BoundaryType = "periodic",
        composition: CompositionType = "strang",
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
        if composition not in ("sequential", "strang", "yoshida4"):
            raise ValueError(f"Unsupported composition='{composition}'")

        self.n_blocks = int(n_blocks)
        self.modes = int(modes)
        self.width = int(width)
        self.sa_layers = int(sa_layers)
        self.mlp_hidden = tuple(int(c) for c in mlp_hidden)
        self.activation: ActivationType = activation
        self.dt = float(dt)
        self.boundary: BoundaryType = boundary
        self.composition: CompositionType = composition

        self.dispersions = nn.ModuleList(
            [
                SelfAdjointLinearFNO1d(
                    modes=self.modes,
                    width=self.width,
                    n_layers=self.sa_layers,
                    in_channels=1,
                    boundary=self.boundary,
                    folded=True,
                )
                for _ in range(self.n_blocks)
            ]
        )
        self.potentials = nn.ModuleList(
            [_create_pointwise_mlp(self.mlp_hidden, self.activation) for _ in range(self.n_blocks)]
        )

    def _apply_nonlinear_phase(
        self, q: torch.Tensor, p: torch.Tensor, k: int, dt_rot: float, zero_ep: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mag2 = q * q + p * p
        v = self.potentials[k](mag2)
        theta = -dt_rot * v
        c = torch.cos(theta)
        s = torch.sin(theta)
        qn = c * q - s * p
        pn = s * q + c * p
        if zero_ep:
            qn = qn.clone()
            pn = pn.clone()
            qn[..., 0] = 0.0
            qn[..., -1] = 0.0
            pn[..., 0] = 0.0
            pn[..., -1] = 0.0
        return qn, pn

    def _apply_linear_phase(
        self, q: torch.Tensor, p: torch.Tensor, k: int, dt_eff: float, zero_ep: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        disp = self.dispersions[k]
        assert isinstance(disp, SelfAdjointLinearFNO1d)
        nx = q.shape[-1]
        lam_hi, lam_modes = disp.fold_multipliers(nx)

        if self.boundary == "dirichlet":
            interior = nx - 2
            k_modes = lam_modes.shape[0]
            q_int = q[..., 1:-1]
            p_int = p[..., 1:-1]

            # Rotate all points by high-frequency angle theta_hi = dt_eff * lam_hi
            theta_hi = -dt_eff * lam_hi
            c_hi = torch.cos(theta_hi)
            s_hi = torch.sin(theta_hi)
            qr = c_hi * q_int - s_hi * p_int
            pr = s_hi * q_int + c_hi * p_int

            if k_modes > 0:
                S_K = disp._get_dst_basis(interior, k_modes, q.device, q.dtype)
                q_hat = torch.matmul(qr, S_K.transpose(0, 1))
                p_hat = torch.matmul(pr, S_K.transpose(0, 1))
                dtheta = -dt_eff * (lam_modes - lam_hi)
                dr = torch.cos(dtheta) - 1.0
                di = torch.sin(dtheta)
                dq_hat = dr * q_hat - di * p_hat
                dp_hat = di * q_hat + dr * p_hat
                qr = qr + torch.matmul(dq_hat, S_K)
                pr = pr + torch.matmul(dp_hat, S_K)

            q_out = torch.zeros_like(q)
            p_out = torch.zeros_like(p)
            q_out[..., 1:-1] = qr
            p_out[..., 1:-1] = pr
            return q_out, p_out

        # Periodic unitary complex FFT rotation using symmetric real multipliers
        psi = torch.complex(q, p)
        psi_hat = torch.fft.fft(psi, dim=-1)
        modes = lam_modes.shape[0]
        lam_full = lam_hi.expand(nx).clone()
        if modes > 0:
            lam_full[:modes] = lam_modes
            # Mirror negative frequencies so eigenvalue matches real rFFT SAFNO
            m_pos = torch.arange(1, modes, device=q.device)
            valid = m_pos < nx - m_pos
            m_pos = m_pos[valid]
            lam_full[nx - m_pos] = lam_modes[m_pos]
        phase = torch.exp(torch.complex(torch.zeros_like(lam_full), -dt_eff * lam_full))
        psi_out = torch.fft.ifft(psi_hat * phase, dim=-1)
        return psi_out.real, psi_out.imag

    def _step_block(
        self, q: torch.Tensor, p: torch.Tensor, k: int, dt_factor: float, zero_ep: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dt_eff = self.dt * dt_factor
        q, p = self._apply_nonlinear_phase(q, p, k, 0.5 * dt_eff, zero_ep)
        q, p = self._apply_linear_phase(q, p, k, dt_eff, zero_ep)
        q, p = self._apply_nonlinear_phase(q, p, k, 0.5 * dt_eff, zero_ep)
        return q, p

    def _step_strang(
        self, q: torch.Tensor, p: torch.Tensor, dt_factor: float, zero_ep: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = self.n_blocks
        if n == 1:
            return self._step_block(q, p, 0, dt_factor, zero_ep)
        for k in range(n - 1):
            q, p = self._step_block(q, p, k, 0.5 * dt_factor, zero_ep)
        q, p = self._step_block(q, p, n - 1, dt_factor, zero_ep)
        for k in range(n - 2, -1, -1):
            q, p = self._step_block(q, p, k, 0.5 * dt_factor, zero_ep)
        return q, p

    def forward_scaled(self, u: torch.Tensor, dt_factor: float = 1.0) -> torch.Tensor:
        q = u[:, 0:1, :]
        p = u[:, 1:2, :]
        zero_ep = self.boundary == "dirichlet"
        if self.composition == "sequential":
            for k in range(self.n_blocks):
                q, p = self._step_block(q, p, k, dt_factor, zero_ep)
        elif self.composition == "strang":
            q, p = self._step_strang(q, p, dt_factor, zero_ep)
        else:
            q, p = self._step_strang(q, p, _YOSHIDA4_W1 * dt_factor, zero_ep)
            q, p = self._step_strang(q, p, _YOSHIDA4_W0 * dt_factor, zero_ep)
            q, p = self._step_strang(q, p, _YOSHIDA4_W1 * dt_factor, zero_ep)
        return torch.cat([q, p], dim=1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.forward_scaled(u, 1.0)

    def inverse(self, u: torch.Tensor) -> torch.Tensor:
        if self.composition in ("strang", "yoshida4"):
            return self.forward_scaled(u, -1.0)
        q = u[:, 0:1, :]
        p = u[:, 1:2, :]
        zero_ep = self.boundary == "dirichlet"
        for k in range(self.n_blocks - 1, -1, -1):
            q, p = self._step_block(q, p, k, -1.0, zero_ep)
        return torch.cat([q, p], dim=1)

    def real_parameter_count(self) -> int:
        total = 0
        for p in self.parameters():
            total += (2 * p.numel()) if p.is_complex() else p.numel()
        return int(total)

    def _export_rust_config_dtype(self, nx: int, dtype: torch.dtype) -> Dict[str, object]:
        is_f64 = dtype == torch.float64
        blocks = []
        for k in range(self.n_blocks):
            disp = self.dispersions[k]
            mlp = self.potentials[k]
            assert isinstance(disp, SelfAdjointLinearFNO1d)
            assert isinstance(mlp, nn.Sequential)
            blocks.append(
                {
                    "dt_scale": float(self.dt),
                    "dispersion": disp.export_weights_f64() if is_f64 else disp.export_weights(),
                    "potential_mlp": _export_mlp_weights(mlp, self.activation, dtype=dtype),
                }
            )
        return {
            "nx": int(nx),
            "boundary": self.boundary,
            "composition": self.composition,
            "blocks": blocks,
        }

    def to_rust_engine(self, nx: int = 100) -> RustU1SNOEngine:
        return RustU1SNOEngine(self._export_rust_config_dtype(nx=nx, dtype=torch.float32))

    def to_rust_engine_f64(self, nx: int = 100) -> RustU1SNOEngineF64:
        return RustU1SNOEngineF64(self._export_rust_config_dtype(nx=nx, dtype=torch.float64))
