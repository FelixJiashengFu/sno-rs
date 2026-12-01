"""Self-contained baseline operators and fair real-parameter matching utilities."""

from __future__ import annotations

import math
from typing import Callable, Literal, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sno_rs.models.safno import BoundaryType


def count_real_parameters(model: nn.Module) -> int:
    """Count total real scalar degrees of freedom (complex params count as 2x numel)."""
    total = 0
    for p in model.parameters():
        total += (2 * p.numel()) if p.is_complex() else p.numel()
    return int(total)


class _SpectralConv1d(nn.Module):
    """Standard unconstrained 1D spectral convolution layer (periodic FFT)."""

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)
        scale = 1.0 / (self.in_channels * self.out_channels)
        self.weights = nn.Parameter(
            scale * torch.randn(self.in_channels, self.out_channels, self.modes, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, nx = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(
            batch, self.out_channels, x_ft.shape[-1], dtype=torch.cfloat, device=x.device
        )
        m = min(self.modes, x_ft.shape[-1])
        out_ft[..., :m] = torch.einsum("bim,iom->bom", x_ft[..., :m], self.weights[..., :m])
        return torch.fft.irfft(out_ft, n=nx, dim=-1)


class FNO1d(nn.Module):
    """Fourier Neural Operator with optional ``u + dt * FNO(u)`` residual connection.

    Setting ``residual=True`` yields **ResidualFNO1d**, the essential controlled ablation
    missing from the original SNO paper.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        modes: int = 32,
        width: int = 64,
        n_layers: int = 4,
        residual: bool = False,
        dt: float = 0.001,
        boundary: BoundaryType = "dirichlet",
    ) -> None:
        super().__init__()
        self.modes = int(modes)
        self.width = int(width)
        self.n_layers = int(n_layers)
        self.residual = bool(residual)
        self.dt = float(dt)
        self.boundary: BoundaryType = boundary

        self.lift = nn.Conv1d(in_channels, self.width, kernel_size=1)
        self.convs = nn.ModuleList(
            [_SpectralConv1d(self.width, self.width, self.modes) for _ in range(self.n_layers)]
        )
        self.ws = nn.ModuleList(
            [nn.Conv1d(self.width, self.width, kernel_size=1) for _ in range(self.n_layers)]
        )
        self.proj = nn.Sequential(
            nn.Conv1d(self.width, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(128, out_channels, kernel_size=1),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h = self.lift(u)
        for idx, (conv, w) in enumerate(zip(self.convs, self.ws)):
            h = conv(h) + w(h)
            if idx + 1 < self.n_layers:
                h = F.gelu(h)
        delta = self.proj(h)
        if self.residual:
            if self.boundary == "dirichlet":
                delta = delta.clone()
                delta[..., 0] = 0.0
                delta[..., -1] = 0.0
            return u + self.dt * delta
        return delta


class _UnconstrainedLinearFNO1d(nn.Module):
    """Linear FNO block with the exact same topology as SAFNO, but NO self-adjointness."""

    def __init__(
        self,
        modes: int = 32,
        width: int = 64,
        n_layers: int = 3,
        boundary: BoundaryType = "dirichlet",
    ) -> None:
        super().__init__()
        self.modes = int(modes)
        self.width = int(width)
        self.n_layers = int(n_layers)
        self.boundary: BoundaryType = boundary
        self.P = nn.Parameter(torch.randn(self.width, 1))
        self.Q = nn.Parameter(torch.randn(self.width, 1))
        self.Ws = nn.ParameterList(
            [nn.Parameter(torch.randn(self.width, self.width) / math.sqrt(self.width)) for _ in range(self.n_layers)]
        )
        if boundary == "periodic":
            self.Rs = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(self.width, self.width, self.modes, dtype=torch.cfloat) * 0.02)
                    for _ in range(self.n_layers)
                ]
            )
        else:
            self.Rs = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(self.width, self.width, self.modes, dtype=torch.float32) * 0.02)
                    for _ in range(self.n_layers)
                ]
            )
        self._dst_cache: dict = {}

    def _get_dst_basis(
        self, interior: int, k_modes: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (interior, k_modes, str(device), dtype)
        cached = self._dst_cache.get(key)
        if cached is not None:
            return cached
        m = torch.arange(1, k_modes + 1, device="cpu", dtype=torch.float64).unsqueeze(1)
        j = torch.arange(1, interior + 1, device="cpu", dtype=torch.float64).unsqueeze(0)
        basis = (math.sqrt(2.0 / (interior + 1)) * torch.sin(math.pi * m * j / (interior + 1))).to(
            device=device, dtype=dtype
        )
        self._dst_cache[key] = basis
        return basis

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        _, _, N = a.shape
        if self.boundary == "periodic":
            v = torch.einsum("bcn,mc->bmn", a, self.P)
            for W, R in zip(self.Ws, self.Rs):
                v_lin = torch.einsum("ij,bjn->bin", W, v)
                v_hat = torch.fft.rfft(v, dim=-1)
                out_hat = torch.zeros_like(v_hat)
                m = min(self.modes, v_hat.shape[-1])
                out_hat[..., :m] = torch.einsum("ijm,bjm->bim", R[..., :m], v_hat[..., :m])
                v = v_lin + torch.fft.irfft(out_hat, n=N, dim=-1)
            return torch.einsum("mc,bmn->bcn", self.Q, v)

        interior = N - 2
        k_modes = min(self.modes, interior)
        S_K = self._get_dst_basis(interior, k_modes, a.device, a.dtype)
        v_int = torch.einsum("bcn,mc->bmn", a[..., 1:-1], self.P)
        for W, R in zip(self.Ws, self.Rs):
            v_lin = torch.einsum("ij,bjn->bin", W, v_int)
            v_hat = torch.einsum("bjn,mn->bjm", v_int, S_K)
            out_hat = torch.einsum("ijm,bjm->bim", R[..., :k_modes], v_hat)
            v_int = v_lin + torch.einsum("bim,mn->bin", out_hat, S_K)
        out = torch.zeros_like(a)
        out[..., 1:-1] = torch.einsum("mc,bmn->bcn", self.Q, v_int)
        return out


class NonSymplecticShearFNO1d(nn.Module):
    """Alternating shear ablation *without* self-adjoint constraints.

    Keeps the exact alternating ``q <- q + dt * F(p)`` / ``p <- p + dt * G(q)``
    architecture and ``dt`` scaling of SNO, while breaking self-adjointness and the
    gradient-functional sandwich ``K^* sigma(K x)`` (using separate linear maps ``F_in``
    and ``F_out``). Used to isolate the effect of strict symplecticity from residual
    shear topology.
    """

    def __init__(
        self,
        n_blocks: int = 4,
        modes: int = 32,
        width: int = 64,
        fno_layers: int = 3,
        mlp_hidden: Sequence[int] = (32, 32),
        dt: float = 0.001,
        boundary: BoundaryType = "dirichlet",
    ) -> None:
        super().__init__()
        self.n_blocks = int(n_blocks)
        self.dt = float(dt)
        self.boundary: BoundaryType = boundary

        self.in_fnos = nn.ModuleList(
            [_UnconstrainedLinearFNO1d(modes, width, fno_layers, boundary) for _ in range(self.n_blocks)]
        )
        self.out_fnos = nn.ModuleList(
            [_UnconstrainedLinearFNO1d(modes, width, fno_layers, boundary) for _ in range(self.n_blocks)]
        )
        mlps = []
        for _ in range(self.n_blocks):
            layers = []
            prev = 1
            for ch in mlp_hidden:
                layers.append(nn.Conv1d(prev, int(ch), kernel_size=1))
                layers.append(nn.GELU())
                prev = int(ch)
            layers.append(nn.Conv1d(prev, 1, kernel_size=1))
            mlps.append(nn.Sequential(*layers))
        self.mlps = nn.ModuleList(mlps)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        q = u[:, 0:1, :]
        p = u[:, 1:2, :]
        zero_ep = self.boundary == "dirichlet"
        for k in range(self.n_blocks):
            src = p if (k % 2 == 0) else q
            delta = self.out_fnos[k](self.mlps[k](self.in_fnos[k](src)))
            if zero_ep:
                delta = delta.clone()
                delta[..., 0] = 0.0
                delta[..., -1] = 0.0
            if k % 2 == 0:
                q = q + self.dt * delta
            else:
                p = p + self.dt * delta
        return torch.cat([q, p], dim=1)


class _ConvBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, circular: bool = False) -> None:
        super().__init__()
        pad = kernel_size // 2
        pad_mode = "circular" if circular else "zeros"
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, padding_mode=pad_mode),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, padding_mode=pad_mode),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNO1d(nn.Module):
    """1D Convolutional U-Net operator matching upstream CNO, with optional residual scaling."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        width: int = 64,
        depth: int = 4,
        kernel_size: int = 5,
        circular: bool = False,
        residual: bool = False,
        dt: float = 0.001,
    ) -> None:
        super().__init__()
        self.depth = int(depth)
        self.residual = bool(residual)
        self.dt = float(dt)
        pad = kernel_size // 2
        pad_mode = "circular" if circular else "zeros"
        self.lift = nn.Conv1d(in_channels, width, kernel_size, padding=pad, padding_mode=pad_mode)
        self.down_blocks = nn.ModuleList(
            [_ConvBlock1d(width, width, kernel_size, circular) for _ in range(self.depth)]
        )
        self.downsamplers = nn.ModuleList(
            [nn.Conv1d(width, width, kernel_size=2, stride=2) for _ in range(self.depth)]
        )
        self.bottleneck = _ConvBlock1d(width, width, kernel_size, circular)
        self.up_blocks = nn.ModuleList(
            [_ConvBlock1d(width * 2, width, kernel_size, circular) for _ in range(self.depth)]
        )
        self.proj = nn.Conv1d(width, out_channels, kernel_size=1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h = self.lift(u)
        skips = []
        for level in range(self.depth):
            h = self.down_blocks[level](h)
            skips.append(h)
            h = self.downsamplers[level](h)
        h = self.bottleneck(h)
        for level in range(self.depth - 1, -1, -1):
            target_len = int(skips[level].shape[-1])
            h = F.interpolate(h, size=target_len, mode="linear", align_corners=False)
            h = torch.cat([h, skips[level]], dim=1)
            h = self.up_blocks[self.depth - 1 - level](h)
        out = self.proj(h)
        return (u + self.dt * out) if self.residual else out


class _GNOLayer1d(nn.Module):
    def __init__(self, hidden: int, kernel_hidden: Sequence[int]) -> None:
        super().__init__()
        layers = []
        prev = 1
        for kh in kernel_hidden:
            layers.append(nn.Linear(prev, int(kh)))
            layers.append(nn.GELU())
            prev = int(kh)
        layers.append(nn.Linear(prev, hidden * hidden))
        self.kernel_net = nn.Sequential(*layers)
        self.linear = nn.Linear(hidden, hidden)
        self.hidden = hidden

    def forward(self, f: torch.Tensor, neighbor_idx: torch.Tensor, delta_x: torch.Tensor) -> torch.Tensor:
        # neighbor_idx: (NX, K), delta_x: (NX, K, 1)
        B, NX, C = f.shape
        K = neighbor_idx.shape[1]
        k_weights = self.kernel_net(delta_x).reshape(NX, K, C, C)
        f_neigh = f[:, neighbor_idx, :]  # (B, NX, K, C)
        msg = torch.einsum("nkoi,bnki->bno", k_weights, f_neigh) / float(K)
        return F.gelu(self.linear(f) + msg)


class GNO1d(nn.Module):
    """1D Graph Neural Operator on fixed radius graph, with optional residual scaling."""

    def __init__(
        self,
        nx: int = 100,
        in_channels: int = 2,
        out_channels: int = 2,
        hidden: int = 64,
        n_layers: int = 4,
        neighbor_radius: int = 6,
        kernel_hidden: Sequence[int] = (64, 64),
        periodic: bool = False,
        residual: bool = False,
        dt: float = 0.001,
    ) -> None:
        super().__init__()
        self.residual = bool(residual)
        self.dt = float(dt)
        coords = torch.arange(nx, dtype=torch.float32) / float(nx if periodic else (nx - 1))
        offsets = torch.arange(-neighbor_radius, neighbor_radius + 1, dtype=torch.long)
        idx = torch.arange(nx, dtype=torch.long).unsqueeze(1) + offsets.unsqueeze(0)
        if periodic:
            idx = idx % nx
            dx = coords[idx] - coords.unsqueeze(1)
            dx = torch.where(dx > 0.5, dx - 1.0, dx)
            dx = torch.where(dx < -0.5, dx + 1.0, dx)
        else:
            idx = torch.clamp(idx, 0, nx - 1)
            dx = coords[idx] - coords.unsqueeze(1)

        self.register_buffer("neighbor_index", idx)
        self.register_buffer("delta_x", dx.unsqueeze(-1))
        self.in_linear = nn.Linear(in_channels, hidden)
        self.layers = nn.ModuleList([_GNOLayer1d(hidden, kernel_hidden) for _ in range(n_layers)])
        self.out_linear = nn.Linear(hidden, out_channels)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_linear(u.permute(0, 2, 1)))
        for layer in self.layers:
            h = layer(h, self.neighbor_index, self.delta_x)
        out = self.out_linear(h).permute(0, 2, 1)
        return (u + self.dt * out) if self.residual else out


class DeepONet1d(nn.Module):
    """Deep Operator Network for 1D fields with optional residual connection."""

    def __init__(
        self,
        nx: int = 100,
        in_channels: int = 2,
        out_channels: int = 2,
        latent_dim: int = 64,
        branch_hidden: Sequence[int] = (256, 256, 256),
        trunk_hidden: Sequence[int] = (256, 256, 256),
        residual: bool = False,
        dt: float = 0.001,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.latent_dim = int(latent_dim)
        self.nx = int(nx)
        self.residual = bool(residual)
        self.dt = float(dt)

        def mlp(in_d: int, h_dims: Sequence[int], out_d: int) -> nn.Sequential:
            layers = []
            prev = in_d
            for h in h_dims:
                layers.append(nn.Linear(prev, int(h)))
                layers.append(nn.GELU())
                prev = int(h)
            layers.append(nn.Linear(prev, out_d))
            return nn.Sequential(*layers)

        self.branch = mlp(in_channels * nx, branch_hidden, out_channels * latent_dim)
        self.trunk = mlp(1, trunk_hidden, latent_dim)
        self.register_buffer("coords", torch.linspace(0.0, 1.0, nx).unsqueeze(-1))
        self.bias = nn.Parameter(torch.zeros(1, out_channels, 1))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b = u.shape[0]
        br = self.branch(u.reshape(b, self.in_channels * self.nx)).reshape(
            b, self.out_channels, self.latent_dim
        )
        tr = self.trunk(self.coords)
        out = torch.einsum("bcl,nl->bcn", br, tr) + self.bias
        return (u + self.dt * out) if self.residual else out


def match_width_for_real_params(
    builder: Callable[[int], nn.Module],
    target_real_params: int,
    width_min: int = 8,
    width_max: int = 256,
) -> Tuple[int, nn.Module, int]:
    """Find integer width minimizing ``|count_real_parameters(model) - target_real_params|``."""
    best_w = width_min
    best_model = builder(width_min)
    best_count = count_real_parameters(best_model)
    best_diff = abs(best_count - target_real_params)

    lo, hi = width_min, width_max
    while lo <= hi:
        mid = (lo + hi) // 2
        m = builder(mid)
        cnt = count_real_parameters(m)
        diff = abs(cnt - target_real_params)
        if diff < best_diff:
            best_diff = diff
            best_w = mid
            best_model = m
            best_count = cnt
        if cnt < target_real_params:
            lo = mid + 1
        elif cnt > target_real_params:
            hi = mid - 1
        else:
            break
    return best_w, best_model, best_count
