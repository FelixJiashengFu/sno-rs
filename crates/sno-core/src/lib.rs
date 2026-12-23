//! Pure Rust core for Symplectic Neural Operators (`sno-rs`).
//!
//! Provides:
//! - `pde`: Hamiltonian PDE discretizations (Wave, Klein-Gordon, Sine-Gordon, Cubic NLS,
//!   Canonical Maxwell), exact SBP energies, Noether invariants, analytical solutions, and
//!   RK4 / adaptive RK45 / symplectic Verlet, Yoshida4 & Yoshida6 integrators.
//! - `dataset`: Multi-threaded (`rayon`) deterministic single-step and trajectory generation.
//! - `safno`: Self-Adjoint Linear Fourier / Discrete-Sine Neural Operators (`f32` & `f64`)
//!   with Exact Spectral Folding and O(M log M) odd-extension FFT DST-I for large grids.
//! - `sno`: Symplectic Neural Operator inference engine with Sequential / Strang / Yoshida4
//!   compositions, closed-form exact inverse, folded spectrum inspection, and zero-alloc rollout.
//! - `u1_sno`: U(1)-equivariant symplectic splitting operator conserving both canonical
//!   symplectic 2-form and exact Noether mass.

pub mod dataset;
pub mod pde;
pub mod safno;
pub mod sno;
pub mod u1_sno;

pub use dataset::{
    generate_dataset_parallel, generate_dataset_parallel_len, generate_trajectory_dataset_parallel,
    random_initial_condition, random_initial_condition_len, x_grid, x_grid_len,
};
pub use pde::{
    calculate_energy, calculate_energy_with_buf, calculate_mass, calculate_momentum,
    exact_sine_gordon_breather, exact_wave_mode_energy, maxwell_eb_from_ae, rollout_pde,
    rollout_pde_len, step_pde, step_pde_in_place, step_pde_in_place_len, step_pde_len,
    BoundaryCondition, Integrator, PdeKind, PdeWorkspace, YOSHIDA6_WEIGHTS,
};
pub use safno::{SelfAdjointFnoBlock, SnoFloat, SpectralMode, FAST_DST_THRESHOLD};
pub use sno::{
    evaluate_rollout_vs_pde, evaluate_rollout_vs_pde_len, Activation, BlockSpectrumSummary,
    Composition, PointwiseMlp, ShearBlock, SnoEvalReport, SnoWorkspace, SymplecticOperator,
};
pub use u1_sno::{U1EquivariantOperator, U1ShearBlock, U1SnoWorkspace};
