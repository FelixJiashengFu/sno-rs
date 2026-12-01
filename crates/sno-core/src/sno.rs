use std::f64::consts::FRAC_1_SQRT_2;

use rayon::prelude::*;

use crate::pde::{
    calculate_energy, step_pde_in_place, BoundaryCondition, Integrator, PdeKind, PdeWorkspace,
};
use crate::safno::{SafnoWorkspace, SelfAdjointFnoBlock, SnoFloat};

/// Smooth and legacy pointwise activations supported by `PointwiseMlp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Gelu,
    Silu,
    Tanh,
    Relu,
}

impl Activation {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gelu" => Ok(Self::Gelu),
            "silu" | "swish" => Ok(Self::Silu),
            "tanh" => Ok(Self::Tanh),
            "relu" => Ok(Self::Relu),
            other => Err(format!(
                "Unknown activation '{other}', expected gelu, silu, tanh, or relu"
            )),
        }
    }

    #[inline(always)]
    pub fn apply<T: SnoFloat>(self, x: T) -> T {
        match self {
            Self::Gelu => {
                let s = T::from_f64_val(FRAC_1_SQRT_2);
                let one = T::one_val();
                T::half_val() * x * (one + (x * s).erf_val())
            }
            Self::Silu => {
                let one = T::one_val();
                x / (one + (-x).exp_val())
            }
            Self::Tanh => x.tanh_val(),
            Self::Relu => {
                if x.to_f64_val() > 0.0 {
                    x
                } else {
                    T::zero_val()
                }
            }
        }
    }
}

/// Pointwise scalar MLP (`1x1` Conv1d stack from `1 -> hidden... -> 1`).
#[derive(Clone)]
pub struct PointwiseMlp<T: SnoFloat> {
    pub activation: Activation,
    pub layers: Vec<(usize, usize, Vec<T>, Vec<T>)>,
    pub max_channels: usize,
}

impl<T: SnoFloat> PointwiseMlp<T> {
    pub fn new(
        activation: Activation,
        layers: Vec<(usize, usize, Vec<T>, Vec<T>)>,
    ) -> Result<Self, String> {
        let mut max_c = 1usize;
        for (ic, oc, w, b) in &layers {
            if w.len() != ic * oc || b.len() != *oc {
                return Err("Invalid PointwiseMlp layer dimensions".to_string());
            }
            max_c = max_c.max(*ic).max(*oc);
        }
        Ok(Self {
            activation,
            layers,
            max_channels: max_c,
        })
    }

    /// Evaluate pointwise MLP on scalar field `input` (len `nx`) into `output` (len `nx`).
    pub fn forward_into(
        &self,
        input: &[T],
        output: &mut [T],
        zero_endpoints: bool,
        buf_a: &mut [T],
        buf_b: &mut [T],
    ) {
        let nx = input.len();
        let z = T::zero_val();
        let start = if zero_endpoints { 1 } else { 0 };
        let end = if zero_endpoints { nx - 1 } else { nx };
        if zero_endpoints {
            output[0] = z;
            output[nx - 1] = z;
        }

        let n_layers = self.layers.len();
        for n in start..end {
            buf_a[0] = input[n];
            for (l_idx, (ic, oc, w, b)) in self.layers.iter().enumerate() {
                let is_last = l_idx + 1 == n_layers;
                for o in 0..*oc {
                    let mut acc = b[o];
                    let w_row = &w[o * *ic..(o + 1) * *ic];
                    for i in 0..*ic {
                        acc += w_row[i] * buf_a[i];
                    }
                    buf_b[o] = if is_last {
                        acc
                    } else {
                        self.activation.apply(acc)
                    };
                }
                buf_a[..*oc].copy_from_slice(&buf_b[..*oc]);
            }
            output[n] = buf_a[0];
        }
    }
}

/// One symplectic shear block: updates either `q` or `p`.
#[derive(Clone)]
pub struct ShearBlock<T: SnoFloat> {
    pub updates_q: bool,
    pub dt_scale: T,
    pub fno: SelfAdjointFnoBlock<T>,
    pub mlp: PointwiseMlp<T>,
    pub linear_fno: Option<SelfAdjointFnoBlock<T>>,
}

/// Reusable thread-local workspace for zero-allocation SNO inference and rollout.
pub struct SnoWorkspace<T: SnoFloat> {
    pub safno_ws: SafnoWorkspace<T>,
    pub q: Vec<T>,
    pub p: Vec<T>,
    pub tmp1: Vec<T>,
    pub tmp2: Vec<T>,
    pub tmp3: Vec<T>,
    pub mlp_a: Vec<T>,
    pub mlp_b: Vec<T>,
}

impl<T: SnoFloat> SnoWorkspace<T> {
    pub fn new(nx: usize, max_width: usize, max_modes: usize, max_mlp_c: usize) -> Self {
        let z = T::zero_val();
        Self {
            safno_ws: SafnoWorkspace::new(max_width, nx, max_modes),
            q: vec![z; nx],
            p: vec![z; nx],
            tmp1: vec![z; nx],
            tmp2: vec![z; nx],
            tmp3: vec![z; nx],
            mlp_a: vec![z; max_mlp_c.max(1)],
            mlp_b: vec![z; max_mlp_c.max(1)],
        }
    }
}

/// Full compiled Symplectic Neural Operator ready for zero-allocation Rust rollouts.
#[derive(Clone)]
pub struct SymplecticOperator<T: SnoFloat> {
    pub nx: usize,
    pub zero_endpoints: bool,
    pub blocks: Vec<ShearBlock<T>>,
    max_width: usize,
    max_modes: usize,
    max_mlp_c: usize,
}

impl<T: SnoFloat> SymplecticOperator<T> {
    pub fn new(
        nx: usize,
        zero_endpoints: bool,
        blocks: Vec<ShearBlock<T>>,
    ) -> Result<Self, String> {
        if blocks.is_empty() {
            return Err("SymplecticOperator must contain at least one shear block".to_string());
        }
        let mut max_width = 1usize;
        let mut max_modes = 1usize;
        let mut max_mlp_c = 1usize;
        for b in &blocks {
            if b.fno.nx != nx {
                return Err("ShearBlock nx mismatch".to_string());
            }
            max_width = max_width.max(b.fno.width);
            max_modes = max_modes.max(b.fno.n_modes);
            max_mlp_c = max_mlp_c.max(b.mlp.max_channels);
            if let Some(lf) = &b.linear_fno {
                if lf.nx != nx {
                    return Err("Linear ShearBlock nx mismatch".to_string());
                }
                max_width = max_width.max(lf.width);
                max_modes = max_modes.max(lf.n_modes);
            }
        }
        Ok(Self {
            nx,
            zero_endpoints,
            blocks,
            max_width,
            max_modes,
            max_mlp_c,
        })
    }

    pub fn make_workspace(&self) -> SnoWorkspace<T> {
        SnoWorkspace::new(self.nx, self.max_width, self.max_modes, self.max_mlp_c)
    }

    /// Single-step update `(q, p) <- SNO(q, p)` in-place inside `ws.q, ws.p`.
    #[inline]
    pub fn step_workspace(&self, ws: &mut SnoWorkspace<T>) {
        let nx = self.nx;
        let z = T::zero_val();
        for blk in &self.blocks {
            let src = if blk.updates_q {
                &ws.p[..nx]
            } else {
                &ws.q[..nx]
            };
            blk.fno.forward_into(src, &mut ws.tmp1, &mut ws.safno_ws);
            blk.mlp.forward_into(
                &ws.tmp1,
                &mut ws.tmp2,
                self.zero_endpoints,
                &mut ws.mlp_a,
                &mut ws.mlp_b,
            );
            blk.fno
                .forward_into(&ws.tmp2, &mut ws.tmp1, &mut ws.safno_ws);

            if let Some(lf) = &blk.linear_fno {
                lf.forward_into(src, &mut ws.tmp3, &mut ws.safno_ws);
                for n in 0..nx {
                    ws.tmp1[n] += ws.tmp3[n];
                }
            }

            let dt = blk.dt_scale;
            let target = if blk.updates_q {
                &mut ws.q[..nx]
            } else {
                &mut ws.p[..nx]
            };
            if self.zero_endpoints {
                target[0] = z;
                target[nx - 1] = z;
                for n in 1..(nx - 1) {
                    target[n] += ws.tmp1[n] * dt;
                }
            } else {
                for n in 0..nx {
                    target[n] += ws.tmp1[n] * dt;
                }
            }
        }
    }

    /// Forward pass for a batch `[batch, 2, nx]` flattened in C order.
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

    /// Multi-step autoregressive rollout over `batch` initial conditions (`[batch, 2, nx]`),
    /// recording at `record_steps` (indices in `0..=steps`).
    /// Returns flattened array `[batch, record_steps.len(), 2, nx]`.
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

        let run_one = |b: usize, out_b: &mut [T], ws: &mut SnoWorkspace<T>| {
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
                if !step_slots[step].is_empty() {
                    for &slot in &step_slots[step] {
                        let dst = &mut out_b[slot * stride..(slot + 1) * stride];
                        dst[..nx].copy_from_slice(&ws.q);
                        dst[nx..].copy_from_slice(&ws.p);
                    }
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
                    |ws, (b, out_b)| {
                        run_one(b, out_b, ws);
                    },
                );
        }

        Ok(out)
    }
}

/// Evaluation statistics returned by `evaluate_rollout_vs_pde`.
pub struct SnoEvalReport {
    pub eval_steps: Vec<usize>,
    pub l2_errors: Vec<f64>,
    pub energy_rel_errors: Vec<f64>,
    pub energy_abs_errors: Vec<f64>,
}

/// Evaluate `SymplecticOperator<f32>` rollout in parallel against exact Rust PDE solver (`f64`).
pub fn evaluate_rollout_vs_pde(
    sno: &SymplecticOperator<f32>,
    pde: PdeKind,
    bc: BoundaryCondition,
    integrator: Integrator,
    u0_batch: &[f32],
    dt: f64,
    eval_steps: &[usize],
) -> Result<SnoEvalReport, String> {
    let nx = sno.nx;
    let stride = 2 * nx;
    if u0_batch.len() % stride != 0 {
        return Err("u0_batch length must be multiple of 2 * nx".to_string());
    }
    if eval_steps.is_empty() {
        return Err("eval_steps cannot be empty".to_string());
    }
    let n_trials = u0_batch.len() / stride;
    let max_step = *eval_steps.iter().max().unwrap();
    let n_eval = eval_steps.len();
    let dx = bc.grid_dx(nx)?;

    let mut step_slots: Vec<Vec<usize>> = vec![Vec::new(); max_step + 1];
    for (idx, &s) in eval_steps.iter().enumerate() {
        step_slots[s].push(idx);
    }

    let mut l2_errors = vec![0.0_f64; n_trials * n_eval];
    let mut energy_rel_errors = vec![0.0_f64; n_trials * n_eval];
    let mut energy_abs_errors = vec![0.0_f64; n_trials * n_eval];

    l2_errors
        .par_chunks_mut(n_eval)
        .zip(energy_rel_errors.par_chunks_mut(n_eval))
        .zip(energy_abs_errors.par_chunks_mut(n_eval))
        .enumerate()
        .try_for_each_init(
            || {
                (
                    sno.make_workspace(),
                    PdeWorkspace::new(nx),
                    vec![0.0_f64; nx],
                    vec![0.0_f64; nx],
                    vec![0.0_f64; nx],
                    vec![0.0_f64; nx],
                )
            },
            |(sno_ws, pde_ws, q_gt, p_gt, q_m, p_m),
             (trial, ((l2_row, erel_row), eabs_row))|
             -> Result<(), String> {
                let in_b = &u0_batch[trial * stride..(trial + 1) * stride];
                sno_ws.q.copy_from_slice(&in_b[..nx]);
                sno_ws.p.copy_from_slice(&in_b[nx..]);
                for i in 0..nx {
                    q_gt[i] = in_b[i] as f64;
                    p_gt[i] = in_b[nx + i] as f64;
                }

                for step in 1..=max_step {
                    sno.step_workspace(sno_ws);
                    step_pde_in_place(pde, bc, dt, integrator, q_gt, p_gt, pde_ws)?;
                    if !step_slots[step].is_empty() {
                        for i in 0..nx {
                            q_m[i] = sno_ws.q[i] as f64;
                            p_m[i] = sno_ws.p[i] as f64;
                        }
                        let mut diff_sq = 0.0_f64;
                        for i in 0..nx {
                            let dq = q_m[i] - q_gt[i];
                            let dp = p_m[i] - p_gt[i];
                            diff_sq += dq * dq + dp * dp;
                        }
                        let l2 = diff_sq.sqrt();
                        let e_gt = calculate_energy(pde, bc, q_gt, p_gt, dx)?;
                        let e_m = calculate_energy(pde, bc, q_m, p_m, dx)?;
                        let eabs = (e_m - e_gt).abs();
                        let erel = eabs / (e_gt.abs() + 1e-12);
                        for &slot in &step_slots[step] {
                            l2_row[slot] = l2;
                            eabs_row[slot] = eabs;
                            erel_row[slot] = erel;
                        }
                    }
                }
                Ok(())
            },
        )?;

    Ok(SnoEvalReport {
        eval_steps: eval_steps.to_vec(),
        l2_errors,
        energy_rel_errors,
        energy_abs_errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safno::SpectralMode;
    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn make_block(
        nx: usize,
        updates_q: bool,
        with_linear: bool,
        mode: SpectralMode,
        seed: u64,
    ) -> ShearBlock<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let width = 4;
        let modes = 6;
        let n_layers = 3;

        let make_safno = |s: u64| {
            let mut r = ChaCha8Rng::seed_from_u64(s);
            let p_proj: Vec<f64> = (0..width).map(|_| r.gen_range(-0.5..0.5)).collect();
            let w_free = vec![(0..width * width).map(|_| r.gen_range(-0.4..0.4)).collect()];
            let r_free_re = vec![(0..width * width * modes)
                .map(|_| r.gen_range(-0.1..0.1))
                .collect()];
            let r_free_im = vec![(0..width * width * modes)
                .map(|_| r.gen_range(-0.1..0.1))
                .collect()];
            let w_mid: Vec<f64> = (0..width * width)
                .map(|_| r.gen_range(-0.4..0.4))
                .collect();
            let rm_re: Vec<f64> = (0..width * width * modes)
                .map(|_| r.gen_range(-0.1..0.1))
                .collect();
            let rm_im: Vec<f64> = (0..width * width * modes)
                .map(|_| r.gen_range(-0.1..0.1))
                .collect();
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
                Some(&w_mid),
                Some(&rm_re),
                Some(&rm_im),
            )
            .unwrap()
        };

        let fno = make_safno(seed);
        let linear_fno = if with_linear {
            Some(make_safno(seed + 10_000))
        } else {
            None
        };
        let h = 6;
        let w1: Vec<f64> = (0..h).map(|_| rng.gen_range(-0.8..0.8)).collect();
        let b1: Vec<f64> = (0..h).map(|_| rng.gen_range(-0.4..0.4)).collect();
        let w2: Vec<f64> = (0..h).map(|_| rng.gen_range(-0.8..0.8)).collect();
        let b2: Vec<f64> = vec![rng.gen_range(-0.4..0.4)];
        let mlp = PointwiseMlp::new(Activation::Gelu, vec![(1, h, w1, b1), (h, 1, w2, b2)]).unwrap();

        ShearBlock {
            updates_q,
            dt_scale: 0.05,
            fno,
            mlp,
            linear_fno,
        }
    }

    #[test]
    fn test_symplecticity_via_central_fd_jacobian() {
        let nx = 10;
        for mode in [SpectralMode::PeriodicFft, SpectralMode::DirichletDst] {
            for with_linear in [false, true] {
                let blocks = vec![
                    make_block(nx, true, with_linear, mode, 1),
                    make_block(nx, false, with_linear, mode, 2),
                    make_block(nx, true, with_linear, mode, 3),
                ];
                let zero_ep = mode == SpectralMode::DirichletDst;
                let op = SymplecticOperator::new(nx, zero_ep, blocks).unwrap();

                let active: Vec<usize> = if zero_ep {
                    (1..(nx - 1)).collect()
                } else {
                    (0..nx).collect()
                };
                let m = active.len();
                let dim = 2 * m;

                let mut rng = ChaCha8Rng::seed_from_u64(42);
                let mut base = vec![0.0_f64; 2 * nx];
                for &idx in &active {
                    base[idx] = rng.gen_range(-0.5..0.5);
                    base[nx + idx] = rng.gen_range(-0.5..0.5);
                }

                let eps = 1e-6;
                let mut jac = vec![vec![0.0_f64; dim]; dim];
                for col in 0..dim {
                    let dof_idx = if col < m {
                        active[col]
                    } else {
                        nx + active[col - m]
                    };
                    let mut u_p = base.clone();
                    let mut u_m = base.clone();
                    u_p[dof_idx] += eps;
                    u_m[dof_idx] -= eps;
                    let y_p = op.forward_batch(&u_p).unwrap();
                    let y_m = op.forward_batch(&u_m).unwrap();
                    for row in 0..dim {
                        let out_idx = if row < m {
                            active[row]
                        } else {
                            nx + active[row - m]
                        };
                        jac[row][col] = (y_p[out_idx] - y_m[out_idx]) / (2.0 * eps);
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
                    "Symplecticity failed for {mode:?} linear={with_linear}: max_err={max_err}"
                );
            }
        }
    }
}
