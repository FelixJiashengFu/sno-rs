use std::f64::consts::PI;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::Arc;

use num_complex::Complex;
use rustfft::{Fft, FftNum, FftPlanner};

/// Spectral basis used inside `SelfAdjointFnoBlock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectralMode {
    /// Periodic 1D RFFT/IRFFT matching `torch.fft.rfft` / `torch.fft.irfft`.
    PeriodicFft,
    /// Orthonormal Type-I Discrete Sine Transform (DST-I) on interior points `1..(n-1)`,
    /// strictly enforcing zero Dirichlet endpoints `0` and `n-1`.
    DirichletDst,
}

impl SpectralMode {
    pub fn from_boundary_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "periodic" | "fft" | "periodic_fft" => Ok(Self::PeriodicFft),
            "dirichlet" | "dst" | "dirichlet_dst" => Ok(Self::DirichletDst),
            other => Err(format!(
                "Unknown boundary/spectral mode '{other}', expected 'dirichlet' or 'periodic'"
            )),
        }
    }
}

/// Numeric trait unifying `f32` (PyTorch parity & fast rollout) and `f64` (exact math verification).
pub trait SnoFloat:
    FftNum
    + Copy
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    fn zero_val() -> Self;
    fn one_val() -> Self;
    fn half_val() -> Self;
    fn from_f64_val(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn exp_val(self) -> Self;
    fn tanh_val(self) -> Self;
    fn erf_val(self) -> Self;
}

#[inline]
fn erf_f64(x: f64) -> f64 {
    extern "C" {
        fn erf(x: f64) -> f64;
    }
    unsafe { erf(x) }
}

impl SnoFloat for f32 {
    #[inline(always)]
    fn zero_val() -> Self {
        0.0
    }
    #[inline(always)]
    fn one_val() -> Self {
        1.0
    }
    #[inline(always)]
    fn half_val() -> Self {
        0.5
    }
    #[inline(always)]
    fn from_f64_val(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64_val(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn exp_val(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn tanh_val(self) -> Self {
        self.tanh()
    }
    #[inline(always)]
    fn erf_val(self) -> Self {
        erf_f64(self as f64) as f32
    }
}

impl SnoFloat for f64 {
    #[inline(always)]
    fn zero_val() -> Self {
        0.0
    }
    #[inline(always)]
    fn one_val() -> Self {
        1.0
    }
    #[inline(always)]
    fn half_val() -> Self {
        0.5
    }
    #[inline(always)]
    fn from_f64_val(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64_val(self) -> f64 {
        self
    }
    #[inline(always)]
    fn exp_val(self) -> Self {
        self.exp()
    }
    #[inline(always)]
    fn tanh_val(self) -> Self {
        self.tanh()
    }
    #[inline(always)]
    fn erf_val(self) -> Self {
        erf_f64(self)
    }
}

/// Reusable L1-cache-resident scratch buffers for `SelfAdjointFnoBlock::forward_into`.
pub struct SafnoWorkspace<T: SnoFloat> {
    pub fft_buf: Vec<Complex<T>>,
    pub dst_hat: Vec<T>,
    #[cfg(test)]
    pub v: Vec<T>,
    #[cfg(test)]
    pub v_next: Vec<T>,
    #[cfg(test)]
    pub spec_in: Vec<Complex<T>>,
    #[cfg(test)]
    pub dst_in: Vec<T>,
    #[cfg(test)]
    pub dst_out: Vec<T>,
}

impl<T: SnoFloat> SafnoWorkspace<T> {
    pub fn new(_max_width: usize, max_nx: usize, max_modes: usize) -> Self {
        let z = T::zero_val();
        let zc = Complex::new(z, z);
        Self {
            fft_buf: vec![zc; max_nx.max(1)],
            dst_hat: vec![z; max_modes.max(1)],
            #[cfg(test)]
            v: vec![z; _max_width * max_nx],
            #[cfg(test)]
            v_next: vec![z; _max_width * max_nx],
            #[cfg(test)]
            spec_in: vec![zc; _max_width * (max_nx / 2 + 1)],
            #[cfg(test)]
            dst_in: vec![z; _max_width * max_modes.max(1)],
            #[cfg(test)]
            dst_out: vec![z; _max_width * max_modes.max(1)],
        }
    }

    #[inline]
    pub fn ensure(&mut self, _width: usize, nx: usize, modes: usize) {
        let z = T::zero_val();
        let zc = Complex::new(z, z);
        if self.fft_buf.len() < nx {
            self.fft_buf.resize(nx, zc);
        }
        if self.dst_hat.len() < modes {
            self.dst_hat.resize(modes, z);
        }
    }
}

#[cfg(test)]
#[derive(Clone)]
struct CompiledLayer<T: SnoFloat> {
    w: Vec<T>,
    r_fft: Vec<Complex<T>>,
    r_dst: Vec<T>,
}

/// Self-Adjoint Linear Fourier / Discrete-Sine Neural Operator block.
///
/// Uses **Exact Spectral Folding**: because all intermediate `W_k` and `R_k(m)` layers
/// act pointwise in spectral space and `IN_CHANNELS = 1`, the entire `L`-layer width-`W`
/// operator collapses algebraically identically into one scalar spectral multiplier per mode:
/// - `lambda_hi = P^T (W_{L-1} ... W_0) P`
/// - `lambda_m = Re(P^T prod_k (W_k + R_k(m)) P)` for `m < effective_modes`
///
/// This yields an exact >500x FLOP reduction at runtime with zero approximation.
#[derive(Clone)]
pub struct SelfAdjointFnoBlock<T: SnoFloat> {
    pub nx: usize,
    pub n_modes: usize,
    pub width: usize,
    pub n_layers: usize,
    pub mode: SpectralMode,
    /// Exact folded high-frequency multiplier `lambda_hi`
    lambda_hi: T,
    /// Exact folded low-mode residual multipliers `lambda_m - lambda_hi`
    lambda_diff: Vec<T>,
    // Periodic FFT plans
    fft_fwd: Option<Arc<dyn Fft<T>>>,
    fft_inv: Option<Arc<dyn Fft<T>>>,
    // Dirichlet DST orthonormal basis S_K of shape [k_modes, interior_len], row-major
    dst_basis: Vec<T>,
    dst_k: usize,
    dst_interior: usize,
    #[cfg(test)]
    p_proj: Vec<T>,
    #[cfg(test)]
    layers: Vec<CompiledLayer<T>>,
}

impl<T: SnoFloat> SelfAdjointFnoBlock<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn from_free_params(
        nx: usize,
        n_modes: usize,
        width: usize,
        n_layers: usize,
        mode: SpectralMode,
        p_proj: Vec<T>,
        w_free: &[Vec<T>],
        r_free_re: &[Vec<T>],
        r_free_im: &[Vec<T>],
        w_mid_raw: Option<&[T]>,
        r_mid_re: Option<&[T]>,
        r_mid_im: Option<&[T]>,
    ) -> Result<Self, String> {
        if p_proj.len() != width {
            return Err(format!(
                "Expected p_proj length {width}, got {}",
                p_proj.len()
            ));
        }
        let half = n_layers / 2;
        if w_free.len() != half || r_free_re.len() != half || r_free_im.len() != half {
            return Err("Mismatched free layer count".to_string());
        }
        let ww = width * width;
        let wwm = ww * n_modes;

        let effective_modes = match mode {
            SpectralMode::PeriodicFft => n_modes.min(nx / 2 + 1),
            SpectralMode::DirichletDst => {
                if nx < 3 {
                    return Err("DirichletDst requires nx >= 3".to_string());
                }
                n_modes.min(nx - 2)
            }
        };

        // Materialize all L layers in f64 for exact folding (runs only once on construction)
        let mut w_all_f64: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
        let mut r_re_all_f64: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
        let mut r_im_all_f64: Vec<Vec<f64>> = Vec::with_capacity(n_layers);

        for k in 0..n_layers {
            let mut w = vec![0.0_f64; ww];
            let mut r_re = vec![0.0_f64; effective_modes * ww];
            let mut r_im = vec![0.0_f64; effective_modes * ww];

            if k < half {
                if w_free[k].len() != ww || r_free_re[k].len() != wwm || r_free_im[k].len() != wwm {
                    return Err("Invalid layer weight dimensions".to_string());
                }
                for idx in 0..ww {
                    w[idx] = w_free[k][idx].to_f64_val();
                }
                for m in 0..effective_modes {
                    for i in 0..width {
                        for j in 0..width {
                            let src = (i * width + j) * n_modes + m;
                            let dst = m * ww + i * width + j;
                            r_re[dst] = r_free_re[k][src].to_f64_val();
                            if mode == SpectralMode::PeriodicFft {
                                r_im[dst] = r_free_im[k][src].to_f64_val();
                            }
                        }
                    }
                }
            } else if (n_layers % 2 == 1) && (k == half) {
                let wm = w_mid_raw.ok_or_else(|| "Missing w_mid_raw for odd n_layers".to_string())?;
                let rm_re =
                    r_mid_re.ok_or_else(|| "Missing r_mid_re for odd n_layers".to_string())?;
                let rm_im =
                    r_mid_im.ok_or_else(|| "Missing r_mid_im for odd n_layers".to_string())?;
                if wm.len() != ww || rm_re.len() != wwm || rm_im.len() != wwm {
                    return Err("Invalid middle layer dimensions".to_string());
                }
                for i in 0..width {
                    for j in 0..width {
                        w[i * width + j] =
                            0.5 * (wm[i * width + j].to_f64_val() + wm[j * width + i].to_f64_val());
                    }
                }
                for m in 0..effective_modes {
                    for i in 0..width {
                        for j in 0..width {
                            let src_ij = (i * width + j) * n_modes + m;
                            let src_ji = (j * width + i) * n_modes + m;
                            let dst = m * ww + i * width + j;
                            r_re[dst] = 0.5
                                * (rm_re[src_ij].to_f64_val() + rm_re[src_ji].to_f64_val());
                            if mode == SpectralMode::PeriodicFft {
                                r_im[dst] = 0.5
                                    * (rm_im[src_ij].to_f64_val() - rm_im[src_ji].to_f64_val());
                            }
                        }
                    }
                }
            } else {
                let pair = n_layers - 1 - k;
                for i in 0..width {
                    for j in 0..width {
                        w[i * width + j] = w_free[pair][j * width + i].to_f64_val();
                    }
                }
                for m in 0..effective_modes {
                    for i in 0..width {
                        for j in 0..width {
                            let src = (j * width + i) * n_modes + m;
                            let dst = m * ww + i * width + j;
                            r_re[dst] = r_free_re[pair][src].to_f64_val();
                            if mode == SpectralMode::PeriodicFft {
                                r_im[dst] = -r_free_im[pair][src].to_f64_val();
                            }
                        }
                    }
                }
            }

            w_all_f64.push(w);
            r_re_all_f64.push(r_re);
            r_im_all_f64.push(r_im);
        }

        // Exact Spectral Folding in f64:
        let p_f64: Vec<f64> = p_proj.iter().map(|v| v.to_f64_val()).collect();

        // 1. High-frequency scalar multiplier lambda_hi = P^T (W_{L-1} ... W_0) P
        let mut u = p_f64.clone();
        let mut u_next = vec![0.0_f64; width];
        for w in &w_all_f64 {
            for i in 0..width {
                let mut acc = 0.0;
                let row = &w[i * width..(i + 1) * width];
                for j in 0..width {
                    acc += row[j] * u[j];
                }
                u_next[i] = acc;
            }
            std::mem::swap(&mut u, &mut u_next);
        }
        let lambda_hi_f64: f64 = p_f64.iter().zip(u.iter()).map(|(a, b)| a * b).sum();

        // 2. Low-mode scalar multipliers lambda[m]
        let mut lambda_diff = Vec::with_capacity(effective_modes);
        let mut uc_re = vec![0.0_f64; width];
        let mut uc_im = vec![0.0_f64; width];
        let mut vc_re = vec![0.0_f64; width];
        let mut vc_im = vec![0.0_f64; width];

        for m in 0..effective_modes {
            let is_real_mode = match mode {
                SpectralMode::DirichletDst => true,
                SpectralMode::PeriodicFft => m == 0 || (nx % 2 == 0 && m == nx / 2),
            };

            let lam_m: f64 = if is_real_mode {
                u.copy_from_slice(&p_f64);
                for k in 0..n_layers {
                    let w = &w_all_f64[k];
                    let r_re = &r_re_all_f64[k][m * ww..(m + 1) * ww];
                    for i in 0..width {
                        let mut acc = 0.0;
                        let w_row = &w[i * width..(i + 1) * width];
                        let r_row = &r_re[i * width..(i + 1) * width];
                        for j in 0..width {
                            acc += (w_row[j] + r_row[j]) * u[j];
                        }
                        u_next[i] = acc;
                    }
                    std::mem::swap(&mut u, &mut u_next);
                }
                p_f64.iter().zip(u.iter()).map(|(a, b)| a * b).sum()
            } else {
                uc_re.copy_from_slice(&p_f64);
                uc_im.fill(0.0);
                for k in 0..n_layers {
                    let w = &w_all_f64[k];
                    let r_re = &r_re_all_f64[k][m * ww..(m + 1) * ww];
                    let r_im = &r_im_all_f64[k][m * ww..(m + 1) * ww];
                    for i in 0..width {
                        let mut acc_re = 0.0;
                        let mut acc_im = 0.0;
                        let w_row = &w[i * width..(i + 1) * width];
                        let rr_row = &r_re[i * width..(i + 1) * width];
                        let ri_row = &r_im[i * width..(i + 1) * width];
                        for j in 0..width {
                            let mr = w_row[j] + rr_row[j];
                            let mi = ri_row[j];
                            let ur = uc_re[j];
                            let ui = uc_im[j];
                            acc_re += mr * ur - mi * ui;
                            acc_im += mr * ui + mi * ur;
                        }
                        vc_re[i] = acc_re;
                        vc_im[i] = acc_im;
                    }
                    std::mem::swap(&mut uc_re, &mut vc_re);
                    std::mem::swap(&mut uc_im, &mut vc_im);
                }
                p_f64.iter().zip(uc_re.iter()).map(|(a, b)| a * b).sum()
            };

            lambda_diff.push(T::from_f64_val(lam_m - lambda_hi_f64));
        }

        let z = T::zero_val();
        let (fft_fwd, fft_inv, dst_basis, dst_k, dst_interior) = match mode {
            SpectralMode::PeriodicFft => {
                let mut planner = FftPlanner::<T>::new();
                (
                    Some(planner.plan_fft_forward(nx)),
                    Some(planner.plan_fft_inverse(nx)),
                    Vec::new(),
                    0,
                    0,
                )
            }
            SpectralMode::DirichletDst => {
                let interior = nx - 2;
                let k_modes = effective_modes;
                let scale = (2.0 / (interior as f64 + 1.0)).sqrt();
                let denom = (interior + 1) as f64;
                let mut basis = vec![z; k_modes * interior];
                for m in 0..k_modes {
                    let freq = (m + 1) as f64;
                    for j in 0..interior {
                        let angle = PI * freq * ((j + 1) as f64) / denom;
                        basis[m * interior + j] = T::from_f64_val(scale * angle.sin());
                    }
                }
                (None, None, basis, k_modes, interior)
            }
        };

        #[cfg(test)]
        let layers = {
            let mut ls = Vec::with_capacity(n_layers);
            for k in 0..n_layers {
                let w: Vec<T> = w_all_f64[k].iter().map(|&v| T::from_f64_val(v)).collect();
                let r_fft: Vec<Complex<T>> = if mode == SpectralMode::PeriodicFft {
                    r_re_all_f64[k]
                        .iter()
                        .zip(r_im_all_f64[k].iter())
                        .map(|(&re, &im)| Complex::new(T::from_f64_val(re), T::from_f64_val(im)))
                        .collect()
                } else {
                    Vec::new()
                };
                let r_dst: Vec<T> = if mode == SpectralMode::DirichletDst {
                    r_re_all_f64[k]
                        .iter()
                        .map(|&v| T::from_f64_val(v))
                        .collect()
                } else {
                    Vec::new()
                };
                ls.push(CompiledLayer { w, r_fft, r_dst });
            }
            ls
        };

        Ok(Self {
            nx,
            n_modes: effective_modes,
            width,
            n_layers,
            mode,
            lambda_hi: T::from_f64_val(lambda_hi_f64),
            lambda_diff,
            fft_fwd,
            fft_inv,
            dst_basis,
            dst_k,
            dst_interior,
            #[cfg(test)]
            p_proj,
            #[cfg(test)]
            layers,
        })
    }

    /// Apply `G(a)` via Exact Spectral Folding, writing result into `out` (length `nx`).
    #[inline]
    pub fn forward_into(&self, a: &[T], out: &mut [T], ws: &mut SafnoWorkspace<T>) {
        ws.ensure(self.width, self.nx, self.n_modes);
        match self.mode {
            SpectralMode::PeriodicFft => self.forward_periodic_folded(a, out, ws),
            SpectralMode::DirichletDst => self.forward_dirichlet_folded(a, out, ws),
        }
    }

    #[inline]
    fn forward_periodic_folded(&self, a: &[T], out: &mut [T], ws: &mut SafnoWorkspace<T>) {
        let nx = self.nx;
        let modes = self.n_modes;
        let z = T::zero_val();
        let zero_c = Complex::new(z, z);
        let fft_fwd = self.fft_fwd.as_ref().unwrap();
        let fft_inv = self.fft_inv.as_ref().unwrap();

        for n in 0..nx {
            ws.fft_buf[n] = Complex::new(a[n], z);
        }
        fft_fwd.process(&mut ws.fft_buf);

        if modes == 0 {
            for n in 0..nx {
                out[n] = self.lambda_hi * a[n];
            }
            return;
        }

        // DC (m = 0)
        let d0 = self.lambda_diff[0];
        ws.fft_buf[0] = Complex::new(ws.fft_buf[0].re * d0, z);

        // Positive and mirrored negative low modes
        for m in 1..modes {
            let dm = self.lambda_diff[m];
            if nx % 2 == 0 && m == nx / 2 {
                ws.fft_buf[m] = Complex::new(ws.fft_buf[m].re * dm, z);
            } else {
                ws.fft_buf[m] = Complex::new(ws.fft_buf[m].re * dm, ws.fft_buf[m].im * dm);
                ws.fft_buf[nx - m] =
                    Complex::new(ws.fft_buf[nx - m].re * dm, ws.fft_buf[nx - m].im * dm);
            }
        }

        // Zero middle high-frequency bins not covered by `modes` or mirror `nx - modes`
        let hi_end = nx + 1 - modes;
        for idx in modes..hi_end {
            ws.fft_buf[idx] = zero_c;
        }

        fft_inv.process(&mut ws.fft_buf);

        let inv_nx = T::from_f64_val(1.0 / nx as f64);
        let lhi = self.lambda_hi;
        for n in 0..nx {
            out[n] = lhi * a[n] + ws.fft_buf[n].re * inv_nx;
        }
    }

    #[inline]
    fn forward_dirichlet_folded(&self, a: &[T], out: &mut [T], ws: &mut SafnoWorkspace<T>) {
        let nx = self.nx;
        let interior = self.dst_interior;
        let k_modes = self.dst_k;
        let z = T::zero_val();
        let a_int = &a[1..1 + interior];

        for m in 0..k_modes {
            let s_row = &self.dst_basis[m * interior..(m + 1) * interior];
            let mut acc = z;
            for j in 0..interior {
                acc += s_row[j] * a_int[j];
            }
            ws.dst_hat[m] = acc * self.lambda_diff[m];
        }

        out[0] = z;
        out[nx - 1] = z;
        let lhi = self.lambda_hi;
        let out_int = &mut out[1..1 + interior];
        for j in 0..interior {
            out_int[j] = lhi * a_int[j];
        }
        for m in 0..k_modes {
            let coeff = ws.dst_hat[m];
            let s_row = &self.dst_basis[m * interior..(m + 1) * interior];
            for j in 0..interior {
                out_int[j] += coeff * s_row[j];
            }
        }
    }

    #[cfg(test)]
    pub fn forward_unfolded_into(&self, a: &[T], out: &mut [T], ws: &mut SafnoWorkspace<T>) {
        let nx = self.nx;
        let width = self.width;
        let z = T::zero_val();

        match self.mode {
            SpectralMode::PeriodicFft => {
                for c in 0..width {
                    let pc = self.p_proj[c];
                    let row = &mut ws.v[c * nx..(c + 1) * nx];
                    for n in 0..nx {
                        row[n] = pc * a[n];
                    }
                }
            }
            SpectralMode::DirichletDst => {
                for c in 0..width {
                    let pc = self.p_proj[c];
                    let row = &mut ws.v[c * nx..(c + 1) * nx];
                    row[0] = z;
                    row[nx - 1] = z;
                    for n in 1..(nx - 1) {
                        row[n] = pc * a[n];
                    }
                }
            }
        }

        for layer in &self.layers {
            match self.mode {
                SpectralMode::PeriodicFft => self.step_periodic_unfolded(layer, ws),
                SpectralMode::DirichletDst => self.step_dirichlet_unfolded(layer, ws),
            }
            std::mem::swap(&mut ws.v, &mut ws.v_next);
        }

        out.fill(z);
        match self.mode {
            SpectralMode::PeriodicFft => {
                for c in 0..width {
                    let pc = self.p_proj[c];
                    let row = &ws.v[c * nx..(c + 1) * nx];
                    for n in 0..nx {
                        out[n] += pc * row[n];
                    }
                }
            }
            SpectralMode::DirichletDst => {
                for c in 0..width {
                    let pc = self.p_proj[c];
                    let row = &ws.v[c * nx..(c + 1) * nx];
                    for n in 1..(nx - 1) {
                        out[n] += pc * row[n];
                    }
                }
            }
        }
    }

    #[cfg(test)]
    fn step_periodic_unfolded(&self, layer: &CompiledLayer<T>, ws: &mut SafnoWorkspace<T>) {
        let nx = self.nx;
        let width = self.width;
        let modes = self.n_modes;
        let rfft_len = nx / 2 + 1;
        let z = T::zero_val();
        let zero_c = Complex::new(z, z);
        let fft_fwd = self.fft_fwd.as_ref().unwrap();
        let fft_inv = self.fft_inv.as_ref().unwrap();

        for i in 0..width {
            let dst = &mut ws.v_next[i * nx..(i + 1) * nx];
            dst.fill(z);
            for j in 0..width {
                let wij = layer.w[i * width + j];
                let src = &ws.v[j * nx..(j + 1) * nx];
                for n in 0..nx {
                    dst[n] += wij * src[n];
                }
            }
        }

        for j in 0..width {
            let src = &ws.v[j * nx..(j + 1) * nx];
            for n in 0..nx {
                ws.fft_buf[n] = Complex::new(src[n], z);
            }
            fft_fwd.process(&mut ws.fft_buf);
            ws.spec_in[j * modes..(j + 1) * modes].copy_from_slice(&ws.fft_buf[..modes]);
        }

        let inv_nx = T::from_f64_val(1.0 / nx as f64);
        for i in 0..width {
            ws.fft_buf.fill(zero_c);
            for m in 0..modes {
                let r_row = &layer.r_fft
                    [m * width * width + i * width..m * width * width + (i + 1) * width];
                let mut acc_re = z;
                let mut acc_im = z;
                for j in 0..width {
                    let rij = r_row[j];
                    let vj = ws.spec_in[j * modes + m];
                    acc_re += rij.re * vj.re - rij.im * vj.im;
                    acc_im += rij.re * vj.im + rij.im * vj.re;
                }
                ws.fft_buf[m] = Complex::new(acc_re, acc_im);
                if m > 0 && m < nx - m && m < rfft_len {
                    ws.fft_buf[nx - m] = Complex::new(acc_re, -acc_im);
                }
            }
            ws.fft_buf[0].im = z;
            if nx % 2 == 0 {
                let nyq = nx / 2;
                if nyq < modes {
                    ws.fft_buf[nyq].im = z;
                }
            }
            fft_inv.process(&mut ws.fft_buf);
            let dst = &mut ws.v_next[i * nx..(i + 1) * nx];
            for n in 0..nx {
                dst[n] += ws.fft_buf[n].re * inv_nx;
            }
        }
    }

    #[cfg(test)]
    fn step_dirichlet_unfolded(&self, layer: &CompiledLayer<T>, ws: &mut SafnoWorkspace<T>) {
        let nx = self.nx;
        let width = self.width;
        let interior = self.dst_interior;
        let k_modes = self.dst_k;
        let z = T::zero_val();

        for i in 0..width {
            let dst = &mut ws.v_next[i * nx..(i + 1) * nx];
            dst.fill(z);
            for j in 0..width {
                let wij = layer.w[i * width + j];
                let src = &ws.v[j * nx..(j + 1) * nx];
                for n in 1..(nx - 1) {
                    dst[n] += wij * src[n];
                }
            }
        }

        for j in 0..width {
            let v_int = &ws.v[j * nx + 1..j * nx + 1 + interior];
            let out_j = &mut ws.dst_in[j * k_modes..(j + 1) * k_modes];
            for m in 0..k_modes {
                let s_row = &self.dst_basis[m * interior..(m + 1) * interior];
                let mut acc = z;
                for n in 0..interior {
                    acc += s_row[n] * v_int[n];
                }
                out_j[m] = acc;
            }
        }

        for i in 0..width {
            let out_i = &mut ws.dst_out[i * k_modes..(i + 1) * k_modes];
            for m in 0..k_modes {
                let r_row = &layer.r_dst
                    [m * width * width + i * width..m * width * width + (i + 1) * width];
                let mut acc = z;
                for j in 0..width {
                    acc += r_row[j] * ws.dst_in[j * k_modes + m];
                }
                out_i[m] = acc;
            }
            let dst_int = &mut ws.v_next[i * nx + 1..i * nx + 1 + interior];
            for m in 0..k_modes {
                let coeff = out_i[m];
                let s_row = &self.dst_basis[m * interior..(m + 1) * interior];
                for n in 0..interior {
                    dst_int[n] += coeff * s_row[n];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn make_random_safno(
        nx: usize,
        modes: usize,
        width: usize,
        n_layers: usize,
        mode: SpectralMode,
        seed: u64,
    ) -> SelfAdjointFnoBlock<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let p_scale = 1.0 / (width as f64).sqrt();
        let r_scale = 0.5 / (width as f64).sqrt();
        let p_proj: Vec<f64> = (0..width).map(|_| rng.gen_range(-p_scale..p_scale)).collect();
        let half = n_layers / 2;
        let mut w_free = Vec::new();
        let mut r_free_re = Vec::new();
        let mut r_free_im = Vec::new();
        for _ in 0..half {
            w_free.push(
                (0..width * width)
                    .map(|_| rng.gen_range(-p_scale..p_scale))
                    .collect(),
            );
            r_free_re.push(
                (0..width * width * modes)
                    .map(|_| rng.gen_range(-r_scale..r_scale))
                    .collect(),
            );
            r_free_im.push(
                (0..width * width * modes)
                    .map(|_| rng.gen_range(-r_scale..r_scale))
                    .collect(),
            );
        }
        let (w_mid, r_mid_re, r_mid_im) = if n_layers % 2 == 1 {
            (
                Some(
                    (0..width * width)
                        .map(|_| rng.gen_range(-p_scale..p_scale))
                        .collect::<Vec<_>>(),
                ),
                Some(
                    (0..width * width * modes)
                        .map(|_| rng.gen_range(-r_scale..r_scale))
                        .collect::<Vec<_>>(),
                ),
                Some(
                    (0..width * width * modes)
                        .map(|_| rng.gen_range(-r_scale..r_scale))
                        .collect::<Vec<_>>(),
                ),
            )
        } else {
            (None, None, None)
        };
        SelfAdjointFnoBlock::from_free_params(
            nx,
            modes,
            width,
            n_layers,
            mode,
            p_proj,
            &w_free,
            &r_free_re,
            &r_free_im,
            w_mid.as_deref(),
            r_mid_re.as_deref(),
            r_mid_im.as_deref(),
        )
        .unwrap()
    }

    fn matrix_of(block: &SelfAdjointFnoBlock<f64>) -> Vec<Vec<f64>> {
        let n = block.nx;
        let mut ws = SafnoWorkspace::new(block.width, n, block.n_modes);
        let mut mat = vec![vec![0.0; n]; n];
        let mut e = vec![0.0; n];
        let mut out = vec![0.0; n];
        for col in 0..n {
            e.fill(0.0);
            e[col] = 1.0;
            block.forward_into(&e, &mut out, &mut ws);
            for row in 0..n {
                mat[row][col] = out[row];
            }
        }
        mat
    }

    #[test]
    fn test_folded_matches_unfolded_exact() {
        let mut rng = ChaCha8Rng::seed_from_u64(31415);
        for &(nx, modes) in &[(18usize, 6usize), (18, 12), (17, 6), (17, 10)] {
            for mode in [SpectralMode::PeriodicFft, SpectralMode::DirichletDst] {
                for n_layers in [3usize, 4usize] {
                    let block = make_random_safno(nx, modes, 7, n_layers, mode, 123 + n_layers as u64);
                    let mut ws = SafnoWorkspace::new(block.width, nx, block.n_modes);
                    let mut x: Vec<f64> = (0..nx).map(|_| rng.gen_range(-1.0..1.0)).collect();
                    if mode == SpectralMode::DirichletDst {
                        x[0] = 0.0;
                        x[nx - 1] = 0.0;
                    }
                    let mut out_folded = vec![0.0; nx];
                    let mut out_unfolded = vec![0.0; nx];
                    block.forward_into(&x, &mut out_folded, &mut ws);
                    block.forward_unfolded_into(&x, &mut out_unfolded, &mut ws);

                    let max_diff = out_folded
                        .iter()
                        .zip(out_unfolded.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        max_diff < 1e-12,
                        "Folded != unfolded for nx={nx} modes={modes} {mode:?} L={n_layers}: {max_diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_self_adjoint_symmetry_and_indefiniteness() {
        let nx = 18;
        for mode in [SpectralMode::PeriodicFft, SpectralMode::DirichletDst] {
            for n_layers in [3usize, 4usize] {
                let block = make_random_safno(nx, 8, 5, n_layers, mode, 77 + n_layers as u64);
                let mat = matrix_of(&block);
                let mut diff_sq = 0.0;
                let mut norm_sq = 0.0;
                for i in 0..nx {
                    for j in 0..nx {
                        let d = mat[i][j] - mat[j][i];
                        diff_sq += d * d;
                        norm_sq += mat[i][j] * mat[i][j];
                    }
                }
                let rel = diff_sq.sqrt() / norm_sq.sqrt();
                assert!(
                    rel < 1e-13,
                    "SAFNO not self-adjoint for {mode:?} L={n_layers}: rel={rel}"
                );

                if mode == SpectralMode::DirichletDst {
                    for j in 0..nx {
                        assert_eq!(mat[0][j], 0.0);
                        assert_eq!(mat[nx - 1][j], 0.0);
                        assert_eq!(mat[j][0], 0.0);
                        assert_eq!(mat[j][nx - 1], 0.0);
                    }
                }
            }
        }

        let block_even = make_random_safno(16, 8, 4, 4, SpectralMode::DirichletDst, 101);
        let block_odd = make_random_safno(16, 8, 4, 3, SpectralMode::DirichletDst, 202);
        let mut ws4 = SafnoWorkspace::new(4, 16, 8);
        let mut ws3 = SafnoWorkspace::new(4, 16, 8);
        let mut rng = ChaCha8Rng::seed_from_u64(999);
        let mut seen_neg = false;
        let mut seen_pos = false;
        let mut v = vec![0.0; 16];
        let mut out = vec![0.0; 16];
        for _ in 0..100 {
            for val in &mut v[1..15] {
                *val = rng.gen_range(-1.0..1.0);
            }
            block_even.forward_into(&v, &mut out, &mut ws4);
            let rq_even: f64 = v.iter().zip(out.iter()).map(|(a, b)| a * b).sum();
            assert!(rq_even >= -1e-12, "Even SAFNO should be PSD, got {rq_even}");

            block_odd.forward_into(&v, &mut out, &mut ws3);
            let rq_odd: f64 = v.iter().zip(out.iter()).map(|(a, b)| a * b).sum();
            if rq_odd < -1e-4 {
                seen_neg = true;
            }
            if rq_odd > 1e-4 {
                seen_pos = true;
            }
        }
        assert!(
            seen_neg && seen_pos,
            "Odd-layer SAFNO should be genuinely indefinite (both signs)"
        );
    }
}
