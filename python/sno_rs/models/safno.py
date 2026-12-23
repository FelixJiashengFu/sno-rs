"""Self-Adjoint Linear Fourier and Discrete-Sine Neural Operators (SAFNO)."""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

BoundaryType = Literal["dirichlet", "periodic"]


class SelfAdjointLinearFNO1d(nn.Module):
    """Self-adjoint linear neural operator on 1D periodic or Dirichlet grids.

    - ``boundary="periodic"``: uses 1D ``rfft``/``irfft`` with Hermitian conjugate
      pairing ``W_{L-1-k} = W_k^T`` and ``R_{L-1-k} = R_k^H``.
    - ``boundary="dirichlet"``: uses the orthonormal Type-I Discrete Sine Transform
      (DST-I) on interior points ``1:-1``, strictly clamping endpoints ``0`` and ``-1``
      to zero and using strictly real spectral weights ``R_k`` (100% MPS/CUDA/CPU native).
    - Supports both even and odd ``n_layers``: an odd ``n_layers`` explicitly
      symmetrizes the middle layer, removing the positive-semidefinite restriction of
      even-layer architectures so indefinite self-adjoint operators are representable.
    - Supports differentiable **Exact Spectral Folding** (``folded=True``): when
      ``in_channels == 1``, collapses all ``L`` width-``W`` layers algebraically into
      ``lambda_hi`` and ``K`` scalar multipliers *inside the autograd graph*, yielding
      identical forward outputs and backward gradients at a fraction of the FLOPs.
    """

    def __init__(
        self,
        modes: int = 32,
        width: int = 64,
        n_layers: int = 3,
        in_channels: int = 1,
        boundary: BoundaryType = "dirichlet",
        folded: bool = False,
    ) -> None:
        super().__init__()
        if boundary not in ("dirichlet", "periodic"):
            raise ValueError(f"Unsupported boundary='{boundary}', expected 'dirichlet' or 'periodic'")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if folded and in_channels != 1:
            raise ValueError(f"Exact spectral folding requires in_channels=1, got {in_channels}")

        self.N_MODES = int(modes)
        self.WIDTH = int(width)
        self.N_LAYERS = int(n_layers)
        self.IN_CHANNELS = int(in_channels)
        self.boundary: BoundaryType = boundary
        self.folded: bool = bool(folded)

        self.P = nn.Parameter(
            torch.randn(self.WIDTH, self.IN_CHANNELS) * (1.0 / math.sqrt(self.WIDTH))
        )

        half = self.N_LAYERS // 2
        self.W_free = nn.ParameterList()
        self.R_free = nn.ParameterList()
        r_scale = 0.5 / math.sqrt(self.WIDTH)

        for _ in range(half):
            self.W_free.append(
                nn.Parameter(torch.randn(self.WIDTH, self.WIDTH) * (1.0 / math.sqrt(self.WIDTH)))
            )
            if self.boundary == "periodic":
                self.R_free.append(
                    nn.Parameter(
                        torch.randn(self.WIDTH, self.WIDTH, self.N_MODES, dtype=torch.cfloat) * r_scale
                    )
                )
            else:
                self.R_free.append(
                    nn.Parameter(
                        torch.randn(self.WIDTH, self.WIDTH, self.N_MODES, dtype=torch.float32) * r_scale
                    )
                )

        if self.N_LAYERS % 2 == 1:
            self.W_mid_raw = nn.Parameter(
                torch.randn(self.WIDTH, self.WIDTH) * (1.0 / math.sqrt(self.WIDTH))
            )
            if self.boundary == "periodic":
                self.R_mid_raw = nn.Parameter(
                    torch.randn(self.WIDTH, self.WIDTH, self.N_MODES, dtype=torch.cfloat) * r_scale
                )
            else:
                self.R_mid_raw = nn.Parameter(
                    torch.randn(self.WIDTH, self.WIDTH, self.N_MODES, dtype=torch.float32) * r_scale
                )
        else:
            self.register_parameter("W_mid_raw", None)
            self.register_parameter("R_mid_raw", None)

        # Dynamic cache for orthonormal DST-I basis matrices keyed by (interior, k_modes, device, dtype)
        self._dst_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def _get_dst_basis(
        self, interior: int, k_modes: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (interior, k_modes, str(device), dtype)
        cached = self._dst_cache.get(key)
        if cached is not None:
            return cached
        m = torch.arange(1, k_modes + 1, device="cpu", dtype=torch.float64).unsqueeze(1)
        j = torch.arange(1, interior + 1, device="cpu", dtype=torch.float64).unsqueeze(0)
        scale = math.sqrt(2.0 / float(interior + 1))
        basis = (scale * torch.sin(math.pi * m * j / float(interior + 1))).to(
            device=device, dtype=dtype
        )
        self._dst_cache[key] = basis
        return basis

    def _layer_params(self, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        L = self.N_LAYERS
        half = L // 2
        if k < half:
            return self.W_free[k], self.R_free[k]
        if (L % 2 == 1) and (k == half):
            assert self.W_mid_raw is not None and self.R_mid_raw is not None
            W = 0.5 * (self.W_mid_raw + self.W_mid_raw.transpose(0, 1))
            if self.boundary == "periodic":
                R = 0.5 * (self.R_mid_raw + self.R_mid_raw.conj().transpose(0, 1))
            else:
                R = 0.5 * (self.R_mid_raw + self.R_mid_raw.transpose(0, 1))
            return W, R
        j = L - 1 - k
        W = self.W_free[j].transpose(0, 1)
        if self.boundary == "periodic":
            R = self.R_free[j].conj().transpose(0, 1)
        else:
            R = self.R_free[j].transpose(0, 1)
        return W, R

    def fold_multipliers(self, nx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable Exact Spectral Folding multipliers ``(lambda_hi, lambda_modes)``.

        Returns a scalar tensor ``lambda_hi`` and a 1D real tensor ``lambda_modes`` of length
        ``effective_modes`` connected directly to the PyTorch autograd graph.
        """
        if self.IN_CHANNELS != 1:
            raise RuntimeError("fold_multipliers requires in_channels=1")
        p = self.P[:, 0]  # (W,)
        layers = [self._layer_params(k) for k in range(self.N_LAYERS)]

        # 1. High-frequency scalar multiplier: lambda_hi = P^T (W_{L-1} ... W_0) P
        u_hi = p
        for W, _ in layers:
            u_hi = W @ u_hi
        lambda_hi = torch.dot(p, u_hi)

        if self.boundary == "dirichlet":
            if nx < 3:
                raise RuntimeError(f"Dirichlet DST-I requires grid length N >= 3, got {nx}")
            k_modes = min(self.N_MODES, nx - 2)
            if k_modes == 0:
                return lambda_hi, p.new_zeros((0,))
            # Batched real matrix-vector products over all k_modes simultaneously: u shape (W, K)
            u = p.unsqueeze(1).expand(self.WIDTH, k_modes)
            for W, R in layers:
                # A_k(m) u(m) = (W + R[..., m]) @ u(m) -> einsum
                u = torch.matmul(W, u) + torch.einsum("ijm,jm->im", R[..., :k_modes], u)
            lambda_modes = torch.einsum("i,im->m", p, u)
            return lambda_hi, lambda_modes

        # Periodic rFFT path with exact real-mode projection on DC (m=0) and even Nyquist (m=nx//2)
        k_modes = min(self.N_MODES, nx // 2 + 1)
        if k_modes == 0:
            return lambda_hi, p.new_zeros((0,))

        # Compute complex modes across all m in one batched pass
        cdtype = torch.complex128 if p.dtype == torch.float64 else torch.complex64
        p_c = p.to(dtype=cdtype)
        u_c = p_c.unsqueeze(1).expand(self.WIDTH, k_modes)
        for W, R in layers:
            W_c = W.to(dtype=cdtype)
            u_c = torch.matmul(W_c, u_c) + torch.einsum("ijm,jm->im", R[..., :k_modes], u_c)
        lambda_modes = torch.einsum("i,im->m", p_c, u_c).real

        # Override DC (m=0) and even Nyquist (m=nx//2) with exact layer-wise real projections
        real_idx = [0]
        if (nx % 2 == 0) and (nx // 2 < k_modes):
            real_idx.append(nx // 2)
        u_r = p.unsqueeze(1).expand(self.WIDTH, len(real_idx))
        for W, R in layers:
            Rm = R[..., real_idx].real
            u_r = torch.matmul(W, u_r) + torch.einsum("ijm,jm->im", Rm, u_r)
        lam_r = torch.einsum("i,im->m", p, u_r)
        # Out-of-place scatter so autograd stays clean without in-place mutation of expanded views
        lambda_modes = lambda_modes.clone()
        for pos, m_idx in enumerate(real_idx):
            lambda_modes[m_idx] = lam_r[pos]
        return lambda_hi, lambda_modes

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        B, C, N = a.shape
        if C != self.IN_CHANNELS:
            raise RuntimeError(f"Expected {self.IN_CHANNELS} channels, got {C}")

        if self.folded:
            return self._forward_folded(a)
        return self._forward_unfolded(a)

    def _forward_folded(self, a: torch.Tensor) -> torch.Tensor:
        _, _, N = a.shape
        lambda_hi, lambda_modes = self.fold_multipliers(N)
        delta_lam = lambda_modes - lambda_hi

        if self.boundary == "periodic":
            a_hat = torch.fft.rfft(a, dim=-1)
            out_hat = torch.zeros_like(a_hat)
            modes = delta_lam.shape[0]
            if modes > 0:
                out_hat[..., :modes] = a_hat[..., :modes] * delta_lam
            return lambda_hi * a + torch.fft.irfft(out_hat, n=N, dim=-1)

        interior = N - 2
        k_modes = delta_lam.shape[0]
        out = torch.zeros_like(a)
        a_int = a[..., 1:-1]
        if k_modes == 0:
            out[..., 1:-1] = lambda_hi * a_int
            return out
        S_K = self._get_dst_basis(interior, k_modes, a.device, a.dtype)  # (k_modes, interior)
        # a_hat = a_int @ S_K^T ; out_int = lambda_hi * a_int + (a_hat * delta_lam) @ S_K
        a_hat = torch.matmul(a_int, S_K.transpose(0, 1))
        out[..., 1:-1] = lambda_hi * a_int + torch.matmul(a_hat * delta_lam, S_K)
        return out

    def _forward_unfolded(self, a: torch.Tensor) -> torch.Tensor:
        _, _, N = a.shape
        if self.boundary == "periodic":
            v = torch.einsum("bcn,mc->bmn", a, self.P)
            for k in range(self.N_LAYERS):
                W, R = self._layer_params(k)
                v_lin = torch.einsum("ij,bjn->bin", W, v)
                v_hat = torch.fft.rfft(v, dim=-1)
                out_hat = torch.zeros_like(v_hat)
                modes = min(self.N_MODES, v_hat.shape[-1])
                out_hat[..., :modes] = torch.einsum("ijm,bjm->bim", R[..., :modes], v_hat[..., :modes])
                v_fourier = torch.fft.irfft(out_hat, n=N, dim=-1)
                v = v_lin + v_fourier
            return torch.einsum("mc,bmn->bcn", self.P, v)

        # Dirichlet DST-I path: act strictly on interior 1:-1 and pad endpoints with 0
        if N < 3:
            raise RuntimeError(f"Dirichlet DST-I requires grid length N >= 3, got {N}")
        interior = N - 2
        k_modes = min(self.N_MODES, interior)
        S_K = self._get_dst_basis(interior, k_modes, a.device, a.dtype)  # (k_modes, interior)

        v_int = torch.einsum("bcn,mc->bmn", a[..., 1:-1], self.P)  # (B, width, interior)
        for k in range(self.N_LAYERS):
            W, R = self._layer_params(k)
            v_lin = torch.einsum("ij,bjn->bin", W, v_int)
            v_hat = torch.einsum("bjn,mn->bjm", v_int, S_K)
            out_hat = torch.einsum("ijm,bjm->bim", R[..., :k_modes], v_hat)
            v_spec = torch.einsum("bim,mn->bin", out_hat, S_K)
            v_int = v_lin + v_spec

        out_int = torch.einsum("mc,bmn->bcn", self.P, v_int)
        out = torch.zeros_like(a)
        out[..., 1:-1] = out_int
        return out

    def export_weights(self) -> Dict[str, object]:
        """Export free parameters in C-contiguous float32 NumPy format for RustSNOEngine."""
        with torch.no_grad():
            p_proj = np.ascontiguousarray(
                self.P.detach().cpu().to(torch.float32).reshape(-1).numpy()
            )
            w_free = [
                np.ascontiguousarray(w.detach().cpu().to(torch.float32).numpy())
                for w in self.W_free
            ]
            r_free_re = []
            r_free_im = []
            for r in self.R_free:
                r_cpu = r.detach().cpu()
                if r_cpu.is_complex():
                    r_free_re.append(np.ascontiguousarray(r_cpu.real.to(torch.float32).numpy()))
                    r_free_im.append(np.ascontiguousarray(r_cpu.imag.to(torch.float32).numpy()))
                else:
                    re = np.ascontiguousarray(r_cpu.to(torch.float32).numpy())
                    r_free_re.append(re)
                    r_free_im.append(np.zeros_like(re))

            w_mid_raw: Optional[np.ndarray] = None
            r_mid_re: Optional[np.ndarray] = None
            r_mid_im: Optional[np.ndarray] = None
            if self.W_mid_raw is not None and self.R_mid_raw is not None:
                w_mid_raw = np.ascontiguousarray(
                    self.W_mid_raw.detach().cpu().to(torch.float32).numpy()
                )
                rm = self.R_mid_raw.detach().cpu()
                if rm.is_complex():
                    r_mid_re = np.ascontiguousarray(rm.real.to(torch.float32).numpy())
                    r_mid_im = np.ascontiguousarray(rm.imag.to(torch.float32).numpy())
                else:
                    r_mid_re = np.ascontiguousarray(rm.to(torch.float32).numpy())
                    r_mid_im = np.zeros_like(r_mid_re)

        return {
            "modes": self.N_MODES,
            "width": self.WIDTH,
            "n_layers": self.N_LAYERS,
            "p_proj": p_proj,
            "w_free": w_free,
            "r_free_re": r_free_re,
            "r_free_im": r_free_im,
            "w_mid_raw": w_mid_raw,
            "r_mid_re": r_mid_re,
            "r_mid_im": r_mid_im,
        }

    def export_weights_f64(self) -> Dict[str, object]:
        """Export free parameters in C-contiguous float64 NumPy format for RustSNOEngineF64."""
        with torch.no_grad():
            p_proj = np.ascontiguousarray(
                self.P.detach().cpu().to(torch.float64).reshape(-1).numpy()
            )
            w_free = [
                np.ascontiguousarray(w.detach().cpu().to(torch.float64).numpy())
                for w in self.W_free
            ]
            r_free_re = []
            r_free_im = []
            for r in self.R_free:
                r_cpu = r.detach().cpu()
                if r_cpu.is_complex():
                    r_free_re.append(np.ascontiguousarray(r_cpu.real.to(torch.float64).numpy()))
                    r_free_im.append(np.ascontiguousarray(r_cpu.imag.to(torch.float64).numpy()))
                else:
                    re = np.ascontiguousarray(r_cpu.to(torch.float64).numpy())
                    r_free_re.append(re)
                    r_free_im.append(np.zeros_like(re))

            w_mid_raw: Optional[np.ndarray] = None
            r_mid_re: Optional[np.ndarray] = None
            r_mid_im: Optional[np.ndarray] = None
            if self.W_mid_raw is not None and self.R_mid_raw is not None:
                w_mid_raw = np.ascontiguousarray(
                    self.W_mid_raw.detach().cpu().to(torch.float64).numpy()
                )
                rm = self.R_mid_raw.detach().cpu()
                if rm.is_complex():
                    r_mid_re = np.ascontiguousarray(rm.real.to(torch.float64).numpy())
                    r_mid_im = np.ascontiguousarray(rm.imag.to(torch.float64).numpy())
                else:
                    r_mid_re = np.ascontiguousarray(rm.to(torch.float64).numpy())
                    r_mid_im = np.zeros_like(r_mid_re)

        return {
            "modes": self.N_MODES,
            "width": self.WIDTH,
            "n_layers": self.N_LAYERS,
            "p_proj": p_proj,
            "w_free": w_free,
            "r_free_re": r_free_re,
            "r_free_im": r_free_im,
            "w_mid_raw": w_mid_raw,
            "r_mid_re": r_mid_re,
            "r_mid_im": r_mid_im,
        }
