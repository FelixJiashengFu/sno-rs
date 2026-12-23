//! U(1)-Equivariant Symplectic Neural Operator (`U1EquivariantOperator`).
//!
//! Designed for nonlinear Schrödinger / Gross-Pitaevskii-type Hamiltonian PDEs
//! `i psi_t = L psi + V(|psi|^2) psi` (`psi = q + i p`):
//!
//! - Linear kinetic step: exact unitary spectral rotation
//!   `psi_hat[m] <- exp(-i * dt * lambda[m]) * psi_hat[m]`
//!   where `lambda[m]` are the exact folded real eigenvalues of a `SelfAdjointFnoBlock<T>`.
//! - Nonlinear potential step: exact local U(1) phase rotation
//!   `psi[j] <- exp(-i * dt * V(q[j]^2 + p[j]^2)) * psi[j]`
//!   where `V` is a learned smooth scalar `PointwiseMlp<T>`.
//!
//! Every block is simultaneously:
//! 1. Strictly **canonical symplectic** (`DPhi^T J DPhi = J`, `det DPhi = +1`),
//! 2. Strictly **U(1) Noether-mass preserving** (`sum(q^2 + p^2) = const`),
//! 3. Strictly **time-reversible** under `Strang` / `Yoshida4` composition,
//! 4. **Zero-approximation** via Exact Spectral Folding.

use rayon::prelude::*;

use crate::safno::{SafnoWorkspace, SelfAdjointFnoBlock, SnoFloat};
use crate::sno::{yoshida4_weights, Composition, PointwiseMlp};

/// One U(1)-equivariant symplectic splitting block.
#[derive(Clone)]
pub struct U1ShearBlock<T: SnoFloat> {
    pub dt_scale: f64,
    pub dispersion: SelfAdjointFnoBlock<T>,
    pub potential_mlp: PointwiseMlp<T>,
}

/// Reusable zero-allocation scratch workspace for `U1EquivariantOperator`.
pub struct U1SnoWorkspace<T: SnoFloat> {
    pub safno_ws: SafnoWorkspace<T>,
    pub q: Vec<T>,
    pub p: Vec<T>,
    pub mlp_a: Vec<T>,
    pub mlp_b: Vec<T>,
}

impl<T: SnoFloat> U1SnoWorkspace<T> {
    pub fn new(nx: usize, max_width: usize, max_modes: usize, max_mlp_c: usize) -> Self {
        let z = T::zero_val();
        Self {
            safno_ws: SafnoWorkspace::new(max_width, nx, max_modes),
            q: vec![z; nx],
            p: vec![z; nx],
            mlp_a: vec![z; max_mlp_c.max(1)],
            mlp_b: vec![z; max_mlp_c.max(1)],
        }
    }
}

/// Compiled U(1)-equivariant symplectic neural operator with Rayon rollout.
#[derive(Clone)]
pub struct U1EquivariantOperator<T: SnoFloat> {
    pub nx: usize,
    pub zero_endpoints: bool,
    pub composition: Composition,
    pub blocks: Vec<U1ShearBlock<T>>,
    max_width: usize,
    max_modes: usize,
    max_mlp_c: usize,
}

impl<T: SnoFloat> U1EquivariantOperator<T> {
    pub fn new(
        nx: usize,
        zero_endpoints: bool,
        composition: Composition,
        blocks: Vec<U1ShearBlock<T>>,
    ) -> Result<Self, String> {
        if blocks.is_empty() {
            return Err("U1EquivariantOperator must contain at least one block".to_string());
        }
        let mut max_width = 1usize;
        let mut max_modes = 1usize;
        let mut max_mlp_c = 1usize;
        for b in &blocks {
            if b.dispersion.nx != nx {
                return Err("U1ShearBlock nx mismatch".to_string());
            }
            max_width = max_width.max(b.dispersion.width);
            max_modes = max_modes.max(b.dispersion.n_modes);
            max_mlp_c = max_mlp_c.max(b.potential_mlp.max_channels);
        }
        Ok(Self {
            nx,
            zero_endpoints,
            composition,
            blocks,
            max_width,
            max_modes,
            max_mlp_c,
        })
    }

    pub fn make_workspace(&self) -> U1SnoWorkspace<T> {
        U1SnoWorkspace::new(self.nx, self.max_width, self.max_modes, self.max_mlp_c)
    }

    #[inline]
    fn apply_nonlinear_phase(&self, blk: &U1ShearBlock<T>, scale_f64: f64, ws: &mut U1SnoWorkspace<T>) {
        let nx = self.nx;
        let z = T::zero_val();
        let start = if self.zero_endpoints { 1 } else { 0 };
        let end = if self.zero_endpoints { nx - 1 } else { nx };
        if self.zero_endpoints {
            ws.q[0] = z;
            ws.q[nx - 1] = z;
            ws.p[0] = z;
            ws.p[nx - 1] = z;
        }
        for i in start..end {
            let qi = ws.q[i];
            let pi = ws.p[i];
            let mag2 = qi * qi + pi * pi;
            let v = blk.potential_mlp.eval_scalar(mag2, &mut ws.mlp_a, &mut ws.mlp_b);
            let theta = -scale_f64 * v.to_f64_val();
            let (s, c) = theta.sin_cos();
            let st = T::from_f64_val(s);
            let ct = T::from_f64_val(c);
            ws.q[i] = ct * qi - st * pi;
            ws.p[i] = st * qi + ct * pi;
        }
    }

    #[inline]
    fn step_block_strang(&self, blk: &U1ShearBlock<T>, dt_factor: f64, ws: &mut U1SnoWorkspace<T>) {
        let dt_eff = blk.dt_scale * dt_factor;
        self.apply_nonlinear_phase(blk, 0.5 * dt_eff, ws);
        blk.dispersion
            .apply_unitary_phase_in_place(&mut ws.q, &mut ws.p, dt_eff, &mut ws.safno_ws);
        self.apply_nonlinear_phase(blk, 0.5 * dt_eff, ws);
    }

    #[inline]
    pub fn step_workspace_scaled(&self, ws: &mut U1SnoWorkspace<T>, dt_factor: f64) {
        match self.composition {
            Composition::Sequential => {
                for blk in &self.blocks {
                    let dt_eff = blk.dt_scale * dt_factor;
                    self.apply_nonlinear_phase(blk, 0.5 * dt_eff, ws);
                    blk.dispersion.apply_unitary_phase_in_place(
                        &mut ws.q,
                        &mut ws.p,
                        dt_eff,
                        &mut ws.safno_ws,
                    );
                    self.apply_nonlinear_phase(blk, 0.5 * dt_eff, ws);
                }
            }
            Composition::Strang => {
                let n = self.blocks.len();
                if n == 1 {
                    self.step_block_strang(&self.blocks[0], dt_factor, ws);
                    return;
                }
                for blk in &self.blocks[..n - 1] {
                    self.step_block_strang(blk, 0.5 * dt_factor, ws);
                }
                self.step_block_strang(&self.blocks[n - 1], dt_factor, ws);
                for blk in self.blocks[..n - 1].iter().rev() {
                    self.step_block_strang(blk, 0.5 * dt_factor, ws);
                }
            }
            Composition::Yoshida4 => {
                let (w1, w0) = yoshida4_weights();
                let run_strang = |s: f64, ws: &mut U1SnoWorkspace<T>| {
                    let n = self.blocks.len();
                    if n == 1 {
                        self.step_block_strang(&self.blocks[0], s, ws);
                        return;
                    }
                    for blk in &self.blocks[..n - 1] {
                        self.step_block_strang(blk, 0.5 * s, ws);
                    }
                    self.step_block_strang(&self.blocks[n - 1], s, ws);
                    for blk in self.blocks[..n - 1].iter().rev() {
                        self.step_block_strang(blk, 0.5 * s, ws);
                    }
                };
                run_strang(w1 * dt_factor, ws);
                run_strang(w0 * dt_factor, ws);
                run_strang(w1 * dt_factor, ws);
            }
        }
    }

    #[inline]
    pub fn step_workspace(&self, ws: &mut U1SnoWorkspace<T>) {
        self.step_workspace_scaled(ws, 1.0);
    }

    #[inline]
    pub fn step_inverse_workspace(&self, ws: &mut U1SnoWorkspace<T>) {
        match self.composition {
            Composition::Sequential => {
                for blk in self.blocks.iter().rev() {
                    let dt_eff = -blk.dt_scale;
                    self.apply_nonlinear_phase(blk, 0.5 * dt_eff, ws);
                    blk.dispersion.apply_unitary_phase_in_place(
                        &mut ws.q,
                        &mut ws.p,
                        dt_eff,
                        &mut ws.safno_ws,
                    );
                    self.apply_nonlinear_phase(blk, 0.5 * dt_eff, ws);
                }
            }
            Composition::Strang | Composition::Yoshida4 => {
                self.step_workspace_scaled(ws, -1.0);
            }
        }
    }

    pub fn forward_batch(&self, inputs: &[T]) -> Result<Vec<T>, String> {
        let stride = 2 * self.nx;
        if inputs.len() % stride != 0 {
            return Err("Input length must be a multiple of 2 * nx".to_string());
        }
        let batch = inputs.len() / stride;
        let mut outputs = vec![T::zero_val(); inputs.len()];
        if batch == 1 {
            let mut ws = self.make_workspace();
            ws.q.copy_from_slice(&inputs[..self.nx]);
            ws.p.copy_from_slice(&inputs[self.nx..]);
            self.step_workspace(&mut ws);
            outputs[..self.nx].copy_from_slice(&ws.q);
            outputs[self.nx..].copy_from_slice(&ws.p);
        } else {
            outputs
                .par_chunks_mut(stride)
                .enumerate()
                .for_each_init(
                    || self.make_workspace(),
                    |ws, (b, out_slice)| {
                        let in_slice = &inputs[b * stride..(b + 1) * stride];
                        ws.q.copy_from_slice(&in_slice[..self.nx]);
                        ws.p.copy_from_slice(&in_slice[self.nx..]);
                        self.step_workspace(ws);
                        out_slice[..self.nx].copy_from_slice(&ws.q);
                        out_slice[self.nx..].copy_from_slice(&ws.p);
                    },
                );
        }
        Ok(outputs)
    }

    pub fn rollout_batch(
        &self,
        u0_batch: &[T],
        steps: usize,
        record_steps: &[usize],
    ) -> Result<Vec<T>, String> {
        let nx = self.nx;
        let stride = 2 * nx;
        if u0_batch.len() % stride != 0 {
            return Err("u0_batch length must be a multiple of 2 * nx".to_string());
        }
        for &s in record_steps {
            if s > steps {
                return Err(format!("record_step {s} > total steps {steps}"));
            }
        }
        let batch = u0_batch.len() / stride;
        let n_rec = record_steps.len();
        let rec_stride = n_rec * stride;
        let mut out = vec![T::zero_val(); batch * rec_stride];

        let mut step_slots: Vec<Vec<usize>> = vec![Vec::new(); steps + 1];
        for (slot, &s) in record_steps.iter().enumerate() {
            step_slots[s].push(slot);
        }

        let run_one = |b: usize, out_b: &mut [T], ws: &mut U1SnoWorkspace<T>| {
            let in_b = &u0_batch[b * stride..(b + 1) * stride];
            ws.q.copy_from_slice(&in_b[..nx]);
            ws.p.copy_from_slice(&in_b[nx..]);
            for &slot in &step_slots[0] {
                let dst = &mut out_b[slot * stride..(slot + 1) * stride];
                dst[..nx].copy_from_slice(&ws.q);
                dst[nx..].copy_from_slice(&ws.p);
            }
            for step in 1..=steps {
                self.step_workspace(ws);
                for &slot in &step_slots[step] {
                    let dst = &mut out_b[slot * stride..(slot + 1) * stride];
                    dst[..nx].copy_from_slice(&ws.q);
                    dst[nx..].copy_from_slice(&ws.p);
                }
            }
        };

        if batch == 1 {
            let mut ws = self.make_workspace();
            run_one(0, &mut out, &mut ws);
        } else {
            out.par_chunks_mut(rec_stride)
                .enumerate()
                .for_each_init(
                    || self.make_workspace(),
                    |ws, (b, out_b)| run_one(b, out_b, ws),
                );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safno::SpectralMode;
    use crate::sno::Activation;
    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn make_u1_block(nx: usize, modes: usize, mode: SpectralMode, seed: u64) -> U1ShearBlock<f64> {
        let mut r = ChaCha8Rng::seed_from_u64(seed);
        let width = 4;
        let p_proj: Vec<f64> = (0..width).map(|_| r.gen_range(-0.5..0.5)).collect();
        let w_free = vec![(0..width * width).map(|_| r.gen_range(-0.4..0.4)).collect()];
        let r_free_re = vec![(0..width * width * modes).map(|_| r.gen_range(-0.2..0.2)).collect()];
        let r_free_im = vec![(0..width * width * modes).map(|_| r.gen_range(-0.2..0.2)).collect()];
        let w_mid: Vec<f64> = (0..width * width).map(|_| r.gen_range(-0.4..0.4)).collect();
        let rm_re: Vec<f64> = (0..width * width * modes).map(|_| r.gen_range(-0.2..0.2)).collect();
        let rm_im: Vec<f64> = (0..width * width * modes).map(|_| r.gen_range(-0.2..0.2)).collect();
        let dispersion = SelfAdjointFnoBlock::from_free_params(
            nx,
            modes,
            width,
            3,
            mode,
            p_proj,
            &w_free,
            &r_free_re,
            &r_free_im,
            Some(&w_mid),
            Some(&rm_re),
            Some(&rm_im),
        )
        .unwrap();

        let h = 6;
        let w1: Vec<f64> = (0..h).map(|_| r.gen_range(-0.8..0.8)).collect();
        let b1: Vec<f64> = (0..h).map(|_| r.gen_range(-0.4..0.4)).collect();
        let w2: Vec<f64> = (0..h).map(|_| r.gen_range(-0.8..0.8)).collect();
        let b2: Vec<f64> = vec![r.gen_range(-0.4..0.4)];
        let potential_mlp =
            PointwiseMlp::new(Activation::Gelu, vec![(1, h, w1, b1), (h, 1, w2, b2)]).unwrap();

        U1ShearBlock {
            dt_scale: 0.08,
            dispersion,
            potential_mlp,
        }
    }

    #[test]
    fn test_u1_mass_conservation_symplecticity_and_fast_dst() {
        for (mode, nx, modes) in [
            (SpectralMode::PeriodicFft, 16, 6),
            (SpectralMode::DirichletDst, 16, 6),
            (SpectralMode::DirichletDst, 256, 64), // triggers fast FFT DST-I
        ] {
            let zero_ep = mode == SpectralMode::DirichletDst;
            let op = U1EquivariantOperator::new(
                nx,
                zero_ep,
                Composition::Strang,
                vec![make_u1_block(nx, modes, mode, 1), make_u1_block(nx, modes, mode, 2)],
            )
            .unwrap();

            let mut rng = ChaCha8Rng::seed_from_u64(42);
            let mut u0 = vec![0.0_f64; 2 * nx];
            for i in 0..nx {
                if zero_ep && (i == 0 || i == nx - 1) {
                    continue;
                }
                u0[i] = rng.gen_range(-0.5..0.5);
                u0[nx + i] = rng.gen_range(-0.5..0.5);
            }
            let mass0: f64 = u0.iter().map(|v| v * v).sum();
            let traj = op.rollout_batch(&u0, 50, &[50]).unwrap();
            let mass1: f64 = traj.iter().map(|v| v * v).sum();
            let rel_mass = (mass1 - mass0).abs() / mass0;
            assert!(
                rel_mass < 1e-12,
                "U(1) mass drift failed for {mode:?} nx={nx}: rel={rel_mass}"
            );

            // Check exact inverse / time-reversibility
            let mut ws = op.make_workspace();
            ws.q.copy_from_slice(&traj[..nx]);
            ws.p.copy_from_slice(&traj[nx..]);
            for _ in 0..50 {
                op.step_inverse_workspace(&mut ws);
            }
            let rev_err = u0[..nx]
                .iter()
                .zip(ws.q.iter())
                .chain(u0[nx..].iter().zip(ws.p.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                rev_err < 1e-11,
                "U(1) time-reversibility failed for {mode:?} nx={nx}: err={rev_err}"
            );

            // Check canonical Jacobian symplecticity on small grids
            if nx == 16 {
                let active: Vec<usize> = if zero_ep {
                    (1..(nx - 1)).collect()
                } else {
                    (0..nx).collect()
                };
                let m = active.len();
                let dim = 2 * m;
                let eps = 1e-6;
                let mut jac = vec![vec![0.0_f64; dim]; dim];
                for col in 0..dim {
                    let dof_idx = if col < m { active[col] } else { nx + active[col - m] };
                    let mut up = u0.clone();
                    let mut um = u0.clone();
                    up[dof_idx] += eps;
                    um[dof_idx] -= eps;
                    let yp = op.forward_batch(&up).unwrap();
                    let ym = op.forward_batch(&um).unwrap();
                    for row in 0..dim {
                        let oi = if row < m { active[row] } else { nx + active[row - m] };
                        jac[row][col] = (yp[oi] - ym[oi]) / (2.0 * eps);
                    }
                }
                let mut max_err = 0.0_f64;
                for i in 0..dim {
                    for j in 0..dim {
                        let mut sum = 0.0_f64;
                        for r in 0..m {
                            sum += jac[r][i] * jac[r + m][j] - jac[r + m][i] * jac[r][j];
                        }
                        let j_ij = if j == i + m {
                            1.0
                        } else if i == j + m {
                            -1.0
                        } else {
                            0.0
                        };
                        max_err = max_err.max((sum - j_ij).abs());
                    }
                }
                assert!(
                    max_err < 1e-8,
                    "U(1) symplecticity failed for {mode:?}: max_err={max_err}"
                );
            }
        }
    }
}
