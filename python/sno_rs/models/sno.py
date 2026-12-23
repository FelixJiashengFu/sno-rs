"""Upgraded Symplectic Neural Operator (SNO) architecture and Rust engine exporter."""

from __future__ import annotations

from typing import Dict, Literal, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from sno_rs._core import RustSNOEngine, RustSNOEngineF64
from sno_rs.models.safno import BoundaryType, SelfAdjointLinearFNO1d

ActivationType = Literal["gelu", "silu", "tanh", "relu"]
CompositionType = Literal["sequential", "strang", "yoshida4"]

_YOSHIDA4_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_YOSHIDA4_W0 = -(2.0 ** (1.0 / 3.0)) / (2.0 - 2.0 ** (1.0 / 3.0))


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


def _export_mlp_weights(
    mlp: nn.Sequential, activation: str, dtype: torch.dtype = torch.float32
) -> Dict[str, object]:
    layers = []
    for mod in mlp:
        if isinstance(mod, nn.Conv1d):
            w = np.ascontiguousarray(
                mod.weight.detach().cpu().to(dtype).squeeze(-1).numpy()
            )
            assert mod.bias is not None
            b = np.ascontiguousarray(mod.bias.detach().cpu().to(dtype).numpy())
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
    4. Symmetric time-reversible compositions (``composition="strang"`` / ``"yoshida4"``)
       with zero extra parameters and exact closed-form ``inverse(u)``.
    5. Differentiable **Exact Spectral Folding** during PyTorch training & inference
       (``folded=True``) eliminating >95% of forward/backward channel FLOPs.
    6. Direct compilation to zero-allocation multi-threaded ``RustSNOEngine`` (`f32`)
       and ``RustSNOEngineF64`` (`f64`).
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
        composition: CompositionType = "sequential",
        folded: bool = False,
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {n_blocks}")
        if alternating_start not in ("q", "p"):
            raise ValueError("alternating_start must be 'q' or 'p'")
        if composition not in ("sequential", "strang", "yoshida4"):
            raise ValueError(
                f"Unsupported composition='{composition}', expected 'sequential', 'strang', or 'yoshida4'"
            )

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
        self.composition: CompositionType = composition
        self.folded: bool = bool(folded)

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
                    folded=self.folded,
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
                        folded=self.folded,
                    )
                    for _ in range(self.n_blocks)
                ]
            )
            if self.use_linear_term
            else None
        )

    def set_folded(self, enabled: bool) -> None:
        """Toggle differentiable Exact Spectral Folding across all SAFNO blocks."""
        self.folded = bool(enabled)
        for mod in self.fnos:
            assert isinstance(mod, SelfAdjointLinearFNO1d)
            mod.folded = self.folded
        if self.linear_fnos is not None:
            for mod in self.linear_fnos:
                assert isinstance(mod, SelfAdjointLinearFNO1d)
                mod.folded = self.folded

    def _apply_block(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        k: int,
        scale: float,
        zero_ep: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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

        dt_eff = self.dt * scale
        if self.updates_q[k]:
            q = q + delta * dt_eff
            if zero_ep:
                q = q.clone()
                q[..., 0] = 0.0
                q[..., -1] = 0.0
        else:
            p = p + delta * dt_eff
            if zero_ep:
                p = p.clone()
                p[..., 0] = 0.0
                p[..., -1] = 0.0
        return q, p

    def _apply_strang(
        self, q: torch.Tensor, p: torch.Tensor, dt_factor: float, zero_ep: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = self.n_blocks
        if n == 1:
            return self._apply_block(q, p, 0, dt_factor, zero_ep)
        half = 0.5 * dt_factor
        for k in range(n - 1):
            q, p = self._apply_block(q, p, k, half, zero_ep)
        q, p = self._apply_block(q, p, n - 1, dt_factor, zero_ep)
        for k in range(n - 2, -1, -1):
            q, p = self._apply_block(q, p, k, half, zero_ep)
        return q, p

    def forward_scaled(self, u: torch.Tensor, dt_factor: float = 1.0) -> torch.Tensor:
        """Advance state ``u = [q, p]`` with multiplicative time-step scale ``dt_factor``."""
        q = u[:, 0:1, :]
        p = u[:, 1:2, :]
        zero_ep = self.boundary == "dirichlet"

        if self.composition == "sequential":
            for k in range(self.n_blocks):
                q, p = self._apply_block(q, p, k, dt_factor, zero_ep)
        elif self.composition == "strang":
            q, p = self._apply_strang(q, p, dt_factor, zero_ep)
        else:
            w1 = _YOSHIDA4_W1 * dt_factor
            w0 = _YOSHIDA4_W0 * dt_factor
            q, p = self._apply_strang(q, p, w1, zero_ep)
            q, p = self._apply_strang(q, p, w0, zero_ep)
            q, p = self._apply_strang(q, p, w1, zero_ep)

        return torch.cat([q, p], dim=1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.forward_scaled(u, 1.0)

    def inverse(self, u: torch.Tensor) -> torch.Tensor:
        """Exact closed-form inverse ``Phi^{-1}(u)`` of the symplectic shear composition."""
        if self.composition in ("strang", "yoshida4"):
            return self.forward_scaled(u, -1.0)
        q = u[:, 0:1, :]
        p = u[:, 1:2, :]
        zero_ep = self.boundary == "dirichlet"
        for k in range(self.n_blocks - 1, -1, -1):
            q, p = self._apply_block(q, p, k, -1.0, zero_ep)
        return torch.cat([q, p], dim=1)

    def block_generating_functional(
        self, block_idx: int, v: torch.Tensor, n_quad: int = 32
    ) -> torch.Tensor:
        """Evaluate exact generating functional ``F_k[v] = sum_j int_0^{(G_k v)_j} sigma_k(s) ds + 0.5 <v, A_k v>``."""
        fno = self.fnos[block_idx]
        mlp = self.mlps[block_idx]
        if v.ndim == 2:
            v = v.unsqueeze(1)
        gv = fno(v)
        active_gv = gv[..., 1:-1] if self.boundary == "dirichlet" else gv
        active_v = v[..., 1:-1] if self.boundary == "dirichlet" else v

        nodes_np, weights_np = np.polynomial.legendre.leggauss(n_quad)
        nodes = torch.tensor(nodes_np, device=v.device, dtype=v.dtype)
        weights = torch.tensor(weights_np, device=v.device, dtype=v.dtype)
        # s shape: (B, 1, M * Q)
        b_sz, _, m_len = active_gv.shape
        s = (0.5 * active_gv.unsqueeze(-1) * (nodes + 1.0)).reshape(b_sz, 1, m_len * n_quad)
        sig = mlp(s).reshape(b_sz, m_len, n_quad)
        pot = torch.sum(0.5 * active_gv.squeeze(1) * torch.matmul(sig, weights), dim=-1)

        if self.linear_fnos is not None:
            av = self.linear_fnos[block_idx](v)
            active_av = av[..., 1:-1] if self.boundary == "dirichlet" else av
            pot = pot + 0.5 * torch.sum(active_v.squeeze(1) * active_av.squeeze(1), dim=-1)
        return pot

    def real_parameter_count(self) -> int:
        """Count true real scalar parameters (complex tensors count as 2 * numel)."""
        total = 0
        for param in self.parameters():
            total += (2 * param.numel()) if param.is_complex() else param.numel()
        return int(total)

    def _export_rust_config_dtype(self, nx: int, dtype: torch.dtype) -> Dict[str, object]:
        is_f64 = dtype == torch.float64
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
                lin_cfg = lf_mod.export_weights_f64() if is_f64 else lf_mod.export_weights()
            blocks.append(
                {
                    "updates_q": bool(self.updates_q[k]),
                    "dt_scale": float(self.dt),
                    "fno": fno_mod.export_weights_f64() if is_f64 else fno_mod.export_weights(),
                    "mlp": _export_mlp_weights(mlp_mod, self.activation, dtype=dtype),
                    "linear_fno": lin_cfg,
                }
            )
        return {
            "nx": int(nx),
            "boundary": self.boundary,
            "composition": self.composition,
            "blocks": blocks,
        }

    def export_rust_config(self, nx: int) -> Dict[str, object]:
        return self._export_rust_config_dtype(nx=nx, dtype=torch.float32)

    def export_rust_config_f64(self, nx: int) -> Dict[str, object]:
        return self._export_rust_config_dtype(nx=nx, dtype=torch.float64)

    def to_rust_engine(self, nx: int = 100) -> RustSNOEngine:
        """Compile this PyTorch SNO model into a zero-allocation parallel RustSNOEngine (`f32`)."""
        return RustSNOEngine(self.export_rust_config(nx=nx))

    def to_rust_engine_f64(self, nx: int = 100) -> RustSNOEngineF64:
        """Compile this PyTorch SNO model into a double-precision RustSNOEngineF64 (`f64`)."""
        return RustSNOEngineF64(self.export_rust_config_f64(nx=nx))
