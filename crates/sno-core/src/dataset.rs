use std::f64::consts::PI;

use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::pde::{step_pde_in_place_len, BoundaryCondition, Integrator, PdeKind, PdeWorkspace};

/// Build the 1D spatial grid matching the boundary condition on `[0, 1]`.
///
/// - `Dirichlet`: `nx` points on `[0, 1]` including both endpoints (`dx = 1 / (nx - 1)`).
/// - `Periodic`: `nx` points on `[0, 1)` excluding the redundant endpoint `x = 1` (`dx = 1 / nx`).
pub fn x_grid(nx: usize, bc: BoundaryCondition) -> Result<Vec<f64>, String> {
    x_grid_len(nx, bc, 1.0)
}

/// Build the 1D spatial grid matching the boundary condition on `[0, domain_len]`.
pub fn x_grid_len(nx: usize, bc: BoundaryCondition, domain_len: f64) -> Result<Vec<f64>, String> {
    let dx = bc.grid_dx_with_len(nx, domain_len)?;
    Ok((0..nx).map(|i| i as f64 * dx).collect())
}

/// Evaluate random Chebyshev polynomial multiplied by `s(1-s)` (vanishes at x=0 and x=domain_len)
/// normalized so `max |f| <= scale`.
fn random_chebyshev_dirichlet(
    x: &[f64],
    domain_len: f64,
    max_degree: usize,
    scale: f64,
    rng: &mut ChaCha8Rng,
) -> Vec<f64> {
    let nx = x.len();
    let mut f = vec![0.0_f64; nx];
    let coeffs: Vec<f64> = (0..=max_degree).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let inv_len = 1.0 / domain_len;

    for (j, &xj) in x.iter().enumerate() {
        let s = xj * inv_len;
        let xm = 2.0 * s - 1.0;
        let mut t_prev = 1.0_f64;
        let mut t_curr = xm;
        let mut sum = coeffs[0] * t_prev;
        if max_degree >= 1 {
            sum += coeffs[1] * t_curr;
        }
        for deg in 2..=max_degree {
            let t_next = 2.0 * xm * t_curr - t_prev;
            sum += coeffs[deg] * t_next;
            t_prev = t_curr;
            t_curr = t_next;
        }
        f[j] = sum * s * (1.0 - s);
    }
    f[0] = 0.0;
    f[nx - 1] = 0.0;

    let max_abs = f.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if max_abs > 1e-12 {
        let inv = scale / max_abs;
        for v in &mut f {
            *v *= inv;
        }
    }
    f
}

/// Evaluate random truncated Fourier series on `[0, domain_len)` normalized so `max |f| <= scale`.
fn random_fourier_periodic(
    x: &[f64],
    domain_len: f64,
    max_modes: usize,
    scale: f64,
    rng: &mut ChaCha8Rng,
) -> Vec<f64> {
    let nx = x.len();
    let modes = max_modes.max(1);
    let mut f = vec![0.0_f64; nx];
    let dc: f64 = rng.gen_range(-0.5..0.5);
    let mut a = Vec::with_capacity(modes);
    let mut b = Vec::with_capacity(modes);
    for k in 1..=modes {
        let decay = 1.0 / (k as f64).powf(1.25);
        a.push(rng.gen_range(-1.0..1.0) * decay);
        b.push(rng.gen_range(-1.0..1.0) * decay);
    }
    let inv_len = 1.0 / domain_len;

    for (j, &xj) in x.iter().enumerate() {
        let mut val = dc;
        let s = xj * inv_len;
        for k in 1..=modes {
            let arg = 2.0 * PI * (k as f64) * s;
            val += a[k - 1] * arg.cos() + b[k - 1] * arg.sin();
        }
        f[j] = val;
    }

    let max_abs = f.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if max_abs > 1e-12 {
        let inv = scale / max_abs;
        for v in &mut f {
            *v *= inv;
        }
    }
    f
}

/// Generate a deterministic `(2, nx)` initial condition `(q0, p0)` as `f64` on `[0, 1]`.
pub fn random_initial_condition(
    nx: usize,
    max_degree: usize,
    bc: BoundaryCondition,
    scale: f64,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    random_initial_condition_len(nx, max_degree, bc, 1.0, scale, seed)
}

/// Generate a deterministic `(2, nx)` initial condition `(q0, p0)` as `f64` on `[0, domain_len]`.
pub fn random_initial_condition_len(
    nx: usize,
    max_degree: usize,
    bc: BoundaryCondition,
    domain_len: f64,
    scale: f64,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let x = x_grid_len(nx, bc, domain_len)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (q, p) = match bc {
        BoundaryCondition::Dirichlet => (
            random_chebyshev_dirichlet(&x, domain_len, max_degree, scale, &mut rng),
            random_chebyshev_dirichlet(&x, domain_len, max_degree, scale, &mut rng),
        ),
        BoundaryCondition::Periodic => (
            random_fourier_periodic(&x, domain_len, max_degree, scale, &mut rng),
            random_fourier_periodic(&x, domain_len, max_degree, scale, &mut rng),
        ),
    };
    Ok((q, p))
}

/// Generate `(inputs, targets)` of shape `[num_samples, 2, nx]` in parallel with Rayon.
///
/// Every sample uses a deterministic stream derived from `(seed, sample_index)` so the
/// dataset is reproducible regardless of thread scheduling.
#[allow(clippy::too_many_arguments)]
pub fn generate_dataset_parallel(
    pde: PdeKind,
    bc: BoundaryCondition,
    integrator: Integrator,
    num_samples: usize,
    nx: usize,
    dt: f64,
    max_degree: usize,
    scale: f64,
    seed: u64,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    generate_dataset_parallel_len(pde, bc, 1.0, integrator, num_samples, nx, dt, max_degree, scale, seed)
}

/// Generate `(inputs, targets)` of shape `[num_samples, 2, nx]` on `[0, domain_len]` in parallel.
#[allow(clippy::too_many_arguments)]
pub fn generate_dataset_parallel_len(
    pde: PdeKind,
    bc: BoundaryCondition,
    domain_len: f64,
    integrator: Integrator,
    num_samples: usize,
    nx: usize,
    dt: f64,
    max_degree: usize,
    scale: f64,
    seed: u64,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let x = x_grid_len(nx, bc, domain_len)?;
    let stride = 2 * nx;
    let mut inputs = vec![0.0_f32; num_samples * stride];
    let mut targets = vec![0.0_f32; num_samples * stride];

    inputs
        .par_chunks_mut(stride)
        .zip(targets.par_chunks_mut(stride))
        .enumerate()
        .try_for_each_init(
            || (PdeWorkspace::new(nx), Vec::with_capacity(nx), Vec::with_capacity(nx)),
            |(ws, q, p), (idx, (in_chunk, out_chunk))| -> Result<(), String> {
                let sample_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut rng = ChaCha8Rng::seed_from_u64(sample_seed);
                let (q0, p0) = match bc {
                    BoundaryCondition::Dirichlet => (
                        random_chebyshev_dirichlet(&x, domain_len, max_degree, scale, &mut rng),
                        random_chebyshev_dirichlet(&x, domain_len, max_degree, scale, &mut rng),
                    ),
                    BoundaryCondition::Periodic => (
                        random_fourier_periodic(&x, domain_len, max_degree, scale, &mut rng),
                        random_fourier_periodic(&x, domain_len, max_degree, scale, &mut rng),
                    ),
                };

                for i in 0..nx {
                    in_chunk[i] = q0[i] as f32;
                    in_chunk[nx + i] = p0[i] as f32;
                }

                q.clear();
                q.extend_from_slice(&q0);
                p.clear();
                p.extend_from_slice(&p0);

                step_pde_in_place_len(pde, bc, domain_len, dt, integrator, q, p, ws)?;

                for i in 0..nx {
                    out_chunk[i] = q[i] as f32;
                    out_chunk[nx + i] = p[i] as f32;
                }
                Ok(())
            },
        )?;

    Ok((inputs, targets))
}

/// Generate multi-step rollout training pairs:
/// `inputs` of shape `[num_samples, 2, nx]` and `targets` of shape `[num_samples, rollout_k, 2, nx]`.
#[allow(clippy::too_many_arguments)]
pub fn generate_trajectory_dataset_parallel(
    pde: PdeKind,
    bc: BoundaryCondition,
    domain_len: f64,
    integrator: Integrator,
    num_samples: usize,
    rollout_k: usize,
    nx: usize,
    dt: f64,
    max_degree: usize,
    scale: f64,
    seed: u64,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if rollout_k == 0 {
        return Err("rollout_k must be >= 1".to_string());
    }
    let x = x_grid_len(nx, bc, domain_len)?;
    let stride = 2 * nx;
    let tgt_stride = rollout_k * stride;
    let mut inputs = vec![0.0_f32; num_samples * stride];
    let mut targets = vec![0.0_f32; num_samples * tgt_stride];

    inputs
        .par_chunks_mut(stride)
        .zip(targets.par_chunks_mut(tgt_stride))
        .enumerate()
        .try_for_each_init(
            || (PdeWorkspace::new(nx), Vec::with_capacity(nx), Vec::with_capacity(nx)),
            |(ws, q, p), (idx, (in_chunk, out_chunk))| -> Result<(), String> {
                let sample_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut rng = ChaCha8Rng::seed_from_u64(sample_seed);
                let (q0, p0) = match bc {
                    BoundaryCondition::Dirichlet => (
                        random_chebyshev_dirichlet(&x, domain_len, max_degree, scale, &mut rng),
                        random_chebyshev_dirichlet(&x, domain_len, max_degree, scale, &mut rng),
                    ),
                    BoundaryCondition::Periodic => (
                        random_fourier_periodic(&x, domain_len, max_degree, scale, &mut rng),
                        random_fourier_periodic(&x, domain_len, max_degree, scale, &mut rng),
                    ),
                };

                for i in 0..nx {
                    in_chunk[i] = q0[i] as f32;
                    in_chunk[nx + i] = p0[i] as f32;
                }

                q.clear();
                q.extend_from_slice(&q0);
                p.clear();
                p.extend_from_slice(&p0);

                for k in 0..rollout_k {
                    step_pde_in_place_len(pde, bc, domain_len, dt, integrator, q, p, ws)?;
                    let dst = &mut out_chunk[k * stride..(k + 1) * stride];
                    for i in 0..nx {
                        dst[i] = q[i] as f32;
                        dst[nx + i] = p[i] as f32;
                    }
                }
                Ok(())
            },
        )?;

    Ok((inputs, targets))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dataset_deterministic_and_dirichlet_bc() {
        let pde = PdeKind::Wave { c: 0.05 };
        let (in1, tgt1) = generate_dataset_parallel(
            pde,
            BoundaryCondition::Dirichlet,
            Integrator::Yoshida4,
            16,
            50,
            0.001,
            12,
            0.5,
            12345,
        )
        .unwrap();
        let (in2, tgt2) = generate_dataset_parallel(
            pde,
            BoundaryCondition::Dirichlet,
            Integrator::Yoshida4,
            16,
            50,
            0.001,
            12,
            0.5,
            12345,
        )
        .unwrap();
        assert_eq!(in1, in2);
        assert_eq!(tgt1, tgt2);
        // Check endpoints are strictly zero
        for s in 0..16 {
            let base = s * 100;
            assert_eq!(in1[base], 0.0);
            assert_eq!(in1[base + 49], 0.0);
            assert_eq!(tgt1[base], 0.0);
            assert_eq!(tgt1[base + 49], 0.0);
        }
    }

    #[test]
    fn test_trajectory_dataset_matches_single_step_chain() {
        let pde = PdeKind::SineGordon {
            c: 0.1,
            mass_sq: 1.0,
        };
        let (ins, tgts) = generate_trajectory_dataset_parallel(
            pde,
            BoundaryCondition::Dirichlet,
            1.0,
            Integrator::Yoshida4,
            8,
            4,
            32,
            0.002,
            10,
            0.5,
            999,
        )
        .unwrap();
        assert_eq!(ins.len(), 8 * 2 * 32);
        assert_eq!(tgts.len(), 8 * 4 * 2 * 32);
        // Check sample 0 step 1 matches step_pde_len
        let mut q: Vec<f64> = ins[..32].iter().map(|&v| v as f64).collect();
        let mut p: Vec<f64> = ins[32..64].iter().map(|&v| v as f64).collect();
        let mut ws = PdeWorkspace::new(32);
        for k in 0..4 {
            step_pde_in_place_len(pde, BoundaryCondition::Dirichlet, 1.0, 0.002, Integrator::Yoshida4, &mut q, &mut p, &mut ws).unwrap();
            let base = k * 64;
            for i in 0..32 {
                assert!((tgts[base + i] as f64 - q[i]).abs() < 1e-6);
                assert!((tgts[base + 32 + i] as f64 - p[i]).abs() < 1e-6);
            }
        }
    }
}
