//! Pure Rust core for Symplectic Neural Operators (`sno-rs`).
//!
//! Provides:
//! - `pde`: Hamiltonian PDE discretizations, exact discrete energies, and
//!   adaptive RK45 / classical RK4 / symplectic Verlet & Yoshida4 integrators.
//! - `dataset`: Multi-threaded (`rayon`) deterministic dataset generation.
//! - `safno`: Self-Adjoint Linear Fourier / Discrete-Sine Neural Operators (`f32` & `f64`).
//! - `sno`: Symplectic Neural Operator inference engine with zero-allocation rollout.

pub mod dataset;
pub mod pde;
pub mod safno;
pub mod sno;

pub use dataset::{generate_dataset_parallel, random_initial_condition, x_grid};
pub use pde::{
    calculate_energy, maxwell_eb_from_ae, rollout_pde, step_pde, BoundaryCondition, Integrator,
    PdeKind,
};
pub use safno::{SelfAdjointFnoBlock, SpectralMode};
pub use sno::{
    evaluate_rollout_vs_pde, Activation, PointwiseMlp, ShearBlock, SnoEvalReport, SnoWorkspace,
    SymplecticOperator,
};
