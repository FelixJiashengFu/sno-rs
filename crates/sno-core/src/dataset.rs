use std::f64::consts::PI;

use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::pde::{step_pde_in_place, BoundaryCondition, Integrator, PdeKind, PdeWorkspace};

/// Build the 1D spatial grid matching the boundary condition.
///
/// - `Dirichlet`: `nx` points on `[0, 1]` including both endpoints (`dx = 1 / (nx - 1)`).
/// - `Periodic`: `nx` points on `[0, 1)` excluding the redundant endpoint `x = 1` (`dx = 1 / nx`).
pub fn x_grid(nx: usize, bc: BoundaryCondition) -> Result<Vec<f64>, String> {
    let dx = bc.grid_dx(nx)?;
    Ok((0..nx).map(|i| i as f64 * dx).collect())
}

/// Evaluate random Chebyshev polynomial multiplied by `x(1-x)` (vanishes at x=0 and x=1)
/// normalized so `max |f| <= scale`.
fn random_chebyshev_dirichlet(x: &[f64], max_degree: usize, scale: f64, rng: &mut ChaCha8Rng) -> Vec<f64> {
    let nx = x.len();
    let mut f = vec![0.0_f64; nx];
    let coeffs: Vec<f64> = (0..=max_degree).map(|_| rng.gen_range(-1.0..1.0)).collect();

    for (j, &xj) in x.iter().enumerate() {
        let xm = 2.0 * xj - 1.0;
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
        f[j] = sum * xj * (1.0 - xj);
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

/// Evaluate random truncated Fourier series on `[0, 1)` normalized so `max |f| <= scale`.
fn random_fourier_periodic(x: &[f64], max_modes: usize, scale: f64, rng: &mut ChaCha8Rng) -> Vec<f64> {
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

    for (j, &xj) in x.iter().enumerate() {
        let mut val = dc;
        for k in 1..=modes {
            let arg = 2.0 * PI * (k as f64) * xj;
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

/// Generate a deterministic `(2, nx)` initial condition `(q0, p0)` as `f64`.
pub fn random_initial_condition(
    nx: usize,
    max_degree: usize,
    bc: BoundaryCondition,
    scale: f64,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let x = x_grid(nx, bc)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (q, p) = match bc {
        BoundaryCondition::Dirichlet => (
            random_chebyshev_dirichlet(&x, max_degree, scale, &mut rng),
            random_chebyshev_dirichlet(&x, max_degree, scale, &mut rng),
        ),
        BoundaryCondition::Periodic => (
            random_fourier_periodic(&x, max_degree, scale, &mut rng),
            random_fourier_periodic(&x, max_degree, scale, &mut rng),
        ),
    };
    Ok((q, p))
}

/// Generate `(inputs, targets)` of shape `[num_samples, 2, nx]` in parallel with Rayon.
///
/// Every sample uses a deterministic stream derived from `(seed, sample_index)` so the
/// dataset is reproducible regardless of thread scheduling.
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
    let x = x_grid(nx, bc)?;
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
                        random_chebyshev_dirichlet(&x, max_degree, scale, &mut rng),
                        random_chebyshev_dirichlet(&x, max_degree, scale, &mut rng),
                    ),
                    BoundaryCondition::Periodic => (
                        random_fourier_periodic(&x, max_degree, scale, &mut rng),
                        random_fourier_periodic(&x, max_degree, scale, &mut rng),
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

                step_pde_in_place(pde, bc, dt, integrator, q, p, ws)?;

                for i in 0..nx {
                    out_chunk[i] = q[i] as f32;
                    out_chunk[nx + i] = p[i] as f32;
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
}
