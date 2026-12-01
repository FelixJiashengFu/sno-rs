"""Upgraded Symplectic Neural Operator (SNO) architecture and Rust engine exporter."""

from __future__ import annotations

from typing import Dict, Literal, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from sno_rs._core import RustSNOEngine
from sno_rs.models.safno import BoundaryType, SelfAdjointLinearFNO1d

ActivationType = Literal["gelu", "silu", "tanh", "relu"]


def _make_activation(name: ActivationType) -> nn.Module:
    key = name.lower()
    if key == "gelu":
        return nn.GELU()
    if key in ("silu", "swish"):
        return nn.SiLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation '{name}', expected gelu, silu, tanh, or relu")


def _create_pointwise_mlp(
    hidden_channels: Sequence[int], activation: ActivationType
) -> nn.Sequential:
    layers = []
    prev = 1
    for ch in hidden_channels:
        layers.append(nn.Conv1d(prev, int(ch), kernel_size=1))
        layers.append(_make_activation(activation))
        prev = int(ch)
    layers.append(nn.Conv1d(prev, 1, kernel_size=1))
    return nn.Sequential(*layers)


def _export_mlp_weights(mlp: nn.Sequential, activation: str) -> Dict[str, object]:
    layers = []
    for mod in mlp:
        if isinstance(mod, nn.Conv1d):
            w = np.ascontiguousarray(
                mod.weight.detach().cpu().to(torch.float32).squeeze(-1).numpy()
            )
            assert mod.bias is not None
            b = np.ascontiguousarray(mod.bias.detach().cpu().to(torch.float32).numpy())
            layers.append([w, b])
    return {"activation": activation, "layers": layers}


class SymplecticFNO1d(nn.Module):
    """Upgraded Symplectic Neural Operator for 1D canonical Hamiltonian PDEs.

    Improvements over the original Yeangmakara/SNO prototype:
    1. Proper boundary treatment: ``boundary="dirichlet"`` uses orthonormal DST-I
       and strictly preserves homogeneous Dirichlet endpoints without periodic wrap-around.
    2. Odd-layer indefinite SAFNO (default ``sa_layers=3``) + optional direct
       indefinite linear self-adjoint operator ``use_linear_term=True``.
    3. Smooth ``GELU``/``SiLU``/``Tanh`` activations matching the ``C^2``/``C^{m+2}``
       regularity hypotheses required by modified-Hamiltonian stability theory.
    4. Explicit configurable time-step scale ``dt`` and clean ``nn.ModuleList`` storage.
    5. Direct compilation to zero-allocation multi-threaded ``RustSNOEngine``.
    """

    def __init__(
        self,
        n_blocks: int = 4,
        modes: int = 32,
        width: int = 64,
        sa_layers: int = 3,
        mlp_hidden: Sequence[int] = (32, 32),
        activation: ActivationType = "gelu",
        dt: float = 0.001,
        boundary: BoundaryType = "dirichlet",
        use_linear_term: bool = True,
        alternating_start: Literal["q", "p"] = "q",
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
        if alternating_start not in ("q", "p"):
            raise ValueError("alternating_start must be 'q' or 'p'")

        self.n_blocks = int(n_blocks)
        self.modes = int(modes)
        self.width = int(width)
        self.sa_layers = int(sa_layers)
        self.mlp_hidden = tuple(int(c) for c in mlp_hidden)
        self.activation: ActivationType = activation
        self.dt = float(dt)
        self.boundary: BoundaryType = boundary
        self.use_linear_term = bool(use_linear_term)
        self.alternating_start = alternating_start

        self.updates_q: Tuple[bool, ...] = tuple(
            ((k % 2 == 0) if alternating_start == "q" else (k % 2 == 1))
            for k in range(self.n_blocks)
        )

        self.fnos = nn.ModuleList(
            [
                SelfAdjointLinearFNO1d(
                    modes=self.modes,
                    width=self.width,
                    n_layers=self.sa_layers,
                    in_channels=1,
                    boundary=self.boundary,
                )
                for _ in range(self.n_blocks)
            ]
        )
        self.mlps = nn.ModuleList(
            [_create_pointwise_mlp(self.mlp_hidden, self.activation) for _ in range(self.n_blocks)]
        )
        self.linear_fnos = (
            nn.ModuleList(
                [
                    SelfAdjointLinearFNO1d(
                        modes=self.modes,
                        width=self.width,
                        n_layers=self.sa_layers,
                        in_channels=1,
                        boundary=self.boundary,
                    )
                    for _ in range(self.n_blocks)
                ]
            )
            if self.use_linear_term
            else None
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        q = u[:, 0:1, :]
        p = u[:, 1:2, :]
        zero_ep = self.boundary == "dirichlet"

        for k in range(self.n_blocks):
            src = p if self.updates_q[k] else q
            fno = self.fnos[k]
            mlp = self.mlps[k]

            tmp = fno(src)
            tmp = mlp(tmp)
            if zero_ep:
                tmp = tmp.clone()
                tmp[..., 0] = 0.0
                tmp[..., -1] = 0.0
            delta = fno(tmp)

            if self.linear_fnos is not None:
                delta = delta + self.linear_fnos[k](src)

            if zero_ep:
                delta = delta.clone()
                delta[..., 0] = 0.0
                delta[..., -1] = 0.0

            if self.updates_q[k]:
                q = q + delta * self.dt
                if zero_ep:
                    q = q.clone()
                    q[..., 0] = 0.0
                    q[..., -1] = 0.0
            else:
                p = p + delta * self.dt
                if zero_ep:
                    p = p.clone()
                    p[..., 0] = 0.0
                    p[..., -1] = 0.0

        return torch.cat([q, p], dim=1)

    def real_parameter_count(self) -> int:
        """Count true real scalar parameters (complex tensors count as 2 * numel)."""
        total = 0
        for param in self.parameters():
            total += (2 * param.numel()) if param.is_complex() else param.numel()
        return int(total)

    def export_rust_config(self, nx: int) -> Dict[str, object]:
        blocks = []
        for k in range(self.n_blocks):
            fno_mod = self.fnos[k]
            mlp_mod = self.mlps[k]
            assert isinstance(fno_mod, SelfAdjointLinearFNO1d)
            assert isinstance(mlp_mod, nn.Sequential)
            lin_cfg = None
            if self.linear_fnos is not None:
                lf_mod = self.linear_fnos[k]
                assert isinstance(lf_mod, SelfAdjointLinearFNO1d)
                lin_cfg = lf_mod.export_weights()
            blocks.append(
                {
                    "updates_q": bool(self.updates_q[k]),
                    "dt_scale": float(self.dt),
                    "fno": fno_mod.export_weights(),
                    "mlp": _export_mlp_weights(mlp_mod, self.activation),
                    "linear_fno": lin_cfg,
                }
            )
        return {
            "nx": int(nx),
            "boundary": self.boundary,
            "blocks": blocks,
        }

    def to_rust_engine(self, nx: int = 100) -> RustSNOEngine:
        """Compile this PyTorch SNO model into a zero-allocation parallel RustSNOEngine."""
        return RustSNOEngine(self.export_rust_config(nx=nx))
