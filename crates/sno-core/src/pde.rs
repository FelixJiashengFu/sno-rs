use std::f64::consts::PI;

/// Spatial boundary condition for 1D PDE discretizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryCondition {
    /// Homogeneous Dirichlet boundary conditions on `[0, 1]`, with `x[0] = 0, x[nx-1] = 1`.
    Dirichlet,
    /// Periodic boundary conditions on `[0, 1)`, with `x[i] = i / nx` (no duplicate endpoint).
    Periodic,
}

impl BoundaryCondition {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dirichlet" => Ok(Self::Dirichlet),
            "periodic" => Ok(Self::Periodic),
            other => Err(format!(
                "Unknown boundary condition '{other}', expected 'dirichlet' or 'periodic'"
            )),
        }
    }

    pub fn grid_dx(self, nx: usize) -> Result<f64, String> {
        if nx < 4 {
            return Err(format!("nx must be >= 4, got {nx}"));
        }
        match self {
            Self::Dirichlet => Ok(1.0 / (nx - 1) as f64),
            Self::Periodic => Ok(1.0 / nx as f64),
        }
    }
}

/// Supported 1D Hamiltonian PDE systems.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PdeKind {
    /// Linear wave equation: q_t = p, p_t = c^2 q_xx.
    Wave { c: f64 },
    /// Klein-Gordon: q_t = p, p_t = c^2 q_xx - m^2 q - lambda q^3 (confining if focusing=false)
    /// or c^2 q_xx + m^2 q + lambda q^3 (focusing=true, matching upstream kgd/).
    KleinGordon {
        c: f64,
        mass_sq: f64,
        cubic: f64,
        focusing: bool,
    },
    /// Time-dependent Schrödinger equation split into (q, p) = (Re psi, Im psi):
    /// q_t = -alpha p_xx + cubic (q^2 + p^2) p, p_t = alpha q_xx - cubic (q^2 + p^2) q.
    Schrodinger { alpha: f64, cubic: f64 },
    /// 1D Maxwell equations in canonical vector-potential coordinates (A, E):
    /// A_t = E, E_t = c^2 A_xx (with B = c A_x satisfying E_t = c B_x, B_t = c E_x).
    MaxwellCanonical { c: f64 },
    /// Upstream non-canonical Maxwell system in (E, B): E_t = c B_x, B_t = c E_x.
    MaxwellEB { c: f64 },
}

impl PdeKind {
    pub fn from_params(
        name: &str,
        c: f64,
        mass_sq: f64,
        cubic: f64,
        focusing: bool,
        alpha: f64,
    ) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "wave" | "sim" | "simple_wave" => Ok(Self::Wave { c }),
            "klein_gordon" | "kgd" | "klein-gordon" => Ok(Self::KleinGordon {
                c,
                mass_sq,
                cubic,
                focusing,
            }),
            "schrodinger" | "sch" => Ok(Self::Schrodinger { alpha, cubic }),
            "maxwell_canonical" | "em_canonical" => Ok(Self::MaxwellCanonical { c }),
            "maxwell_eb" | "em" | "maxwell" => Ok(Self::MaxwellEB { c }),
            other => Err(format!(
                "Unknown PDE '{other}', expected one of: wave, klein_gordon, schrodinger, maxwell_canonical, maxwell_eb"
            )),
        }
    }
}

/// Numerical time integration scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrator {
    /// Classical 4th-order Runge-Kutta (4 substeps per dt by default if needed, or 1 step).
    Rk4,
    /// Adaptive Dormand-Prince RK45 matching `scipy.integrate.solve_ivp(..., method='RK45', rtol=1e-8, atol=1e-8)`.
    Rk45,
    /// 2nd-order symplectic Störmer-Verlet / Strang splitting.
    Verlet,
    /// 4th-order symplectic Yoshida composition of Verlet steps.
    Yoshida4,
}

impl Integrator {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rk4" => Ok(Self::Rk4),
            "rk45" => Ok(Self::Rk45),
            "verlet" | "stormer_verlet" => Ok(Self::Verlet),
            "yoshida4" | "yoshida" => Ok(Self::Yoshida4),
            other => Err(format!(
                "Unknown integrator '{other}', expected rk4, rk45, verlet, or yoshida4"
            )),
        }
    }
}

#[inline]
fn apply_d2(u: &[f64], dx: f64, bc: BoundaryCondition, out: &mut [f64]) {
    let n = u.len();
    let inv_dx2 = 1.0 / (dx * dx);
    match bc {
        BoundaryCondition::Dirichlet => {
            out[0] = 0.0;
            out[n - 1] = 0.0;
            for i in 1..(n - 1) {
                out[i] = (u[i + 1] - 2.0 * u[i] + u[i - 1]) * inv_dx2;
            }
        }
        BoundaryCondition::Periodic => {
            for i in 0..n {
                let prev = if i == 0 { n - 1 } else { i - 1 };
                let next = if i + 1 == n { 0 } else { i + 1 };
                out[i] = (u[next] - 2.0 * u[i] + u[prev]) * inv_dx2;
            }
        }
    }
}

#[inline]
fn apply_d1_central(u: &[f64], dx: f64, bc: BoundaryCondition, out: &mut [f64]) {
    let n = u.len();
    let inv_2dx = 0.5 / dx;
    match bc {
        BoundaryCondition::Dirichlet => {
            out[0] = 0.0;
            out[n - 1] = 0.0;
            for i in 1..(n - 1) {
                out[i] = (u[i + 1] - u[i - 1]) * inv_2dx;
            }
        }
        BoundaryCondition::Periodic => {
            for i in 0..n {
                let prev = if i == 0 { n - 1 } else { i - 1 };
                let next = if i + 1 == n { 0 } else { i + 1 };
                out[i] = (u[next] - u[prev]) * inv_2dx;
            }
        }
    }
}

/// Evaluate RHS `dy/dt` for stacked state `y = [q; p]` of length `2 * nx`.
fn eval_rhs(pde: PdeKind, bc: BoundaryCondition, dx: f64, y: &[f64], dy: &mut [f64]) {
    let n = y.len() / 2;
    let (q, p) = y.split_at(n);
    let (dq, dp) = dy.split_at_mut(n);

    match pde {
        PdeKind::Wave { c } | PdeKind::MaxwellCanonical { c } => {
            dq.copy_from_slice(p);
            apply_d2(q, dx, bc, dp);
            let c2 = c * c;
            for v in dp.iter_mut() {
                *v *= c2;
            }
            if bc == BoundaryCondition::Dirichlet {
                dq[0] = 0.0;
                dq[n - 1] = 0.0;
                dp[0] = 0.0;
                dp[n - 1] = 0.0;
            }
        }
        PdeKind::KleinGordon {
            c,
            mass_sq,
            cubic,
            focusing,
        } => {
            dq.copy_from_slice(p);
            apply_d2(q, dx, bc, dp);
            let c2 = c * c;
            let sign = if focusing { 1.0 } else { -1.0 };
            for i in 0..n {
                let qi = q[i];
                dp[i] = c2 * dp[i] + sign * (mass_sq * qi + cubic * qi * qi * qi);
            }
            if bc == BoundaryCondition::Dirichlet {
                dq[0] = 0.0;
                dq[n - 1] = 0.0;
                dp[0] = 0.0;
                dp[n - 1] = 0.0;
            }
        }
        PdeKind::Schrodinger { alpha, cubic } => {
            // dq/dt = -alpha * D2(p) + cubic * (q^2 + p^2) * p
            // dp/dt = +alpha * D2(q) - cubic * (q^2 + p^2) * q
            apply_d2(p, dx, bc, dq);
            apply_d2(q, dx, bc, dp);
            for i in 0..n {
                let mag2 = q[i] * q[i] + p[i] * p[i];
                dq[i] = -alpha * dq[i] + cubic * mag2 * p[i];
                dp[i] = alpha * dp[i] - cubic * mag2 * q[i];
            }
            if bc == BoundaryCondition::Dirichlet {
                dq[0] = 0.0;
                dq[n - 1] = 0.0;
                dp[0] = 0.0;
                dp[n - 1] = 0.0;
            }
        }
        PdeKind::MaxwellEB { c } => {
            apply_d1_central(p, dx, bc, dq);
            apply_d1_central(q, dx, bc, dp);
            for v in dq.iter_mut() {
                *v *= c;
            }
            for v in dp.iter_mut() {
                *v *= c;
            }
        }
    }
}

/// Evaluate force `dp/dt = F(q)` for second-order separable systems.
#[inline]
fn eval_force_q(pde: PdeKind, bc: BoundaryCondition, dx: f64, q: &[f64], force: &mut [f64]) {
    let n = q.len();
    match pde {
        PdeKind::Wave { c } | PdeKind::MaxwellCanonical { c } => {
            apply_d2(q, dx, bc, force);
            let c2 = c * c;
            for v in force.iter_mut() {
                *v *= c2;
            }
        }
        PdeKind::KleinGordon {
            c,
            mass_sq,
            cubic,
            focusing,
        } => {
            apply_d2(q, dx, bc, force);
            let c2 = c * c;
            let sign = if focusing { 1.0 } else { -1.0 };
            for i in 0..n {
                let qi = q[i];
                force[i] = c2 * force[i] + sign * (mass_sq * qi + cubic * qi * qi * qi);
            }
        }
        _ => unreachable!("eval_force_q called on non-second-order PDE"),
    }
    if bc == BoundaryCondition::Dirichlet {
        force[0] = 0.0;
        force[n - 1] = 0.0;
    }
}

/// Enforce Dirichlet zero boundaries on state vector `y = [q; p]` if applicable.
#[inline]
fn enforce_bc(y: &mut [f64], bc: BoundaryCondition) {
    if bc == BoundaryCondition::Dirichlet {
        let n = y.len() / 2;
        y[0] = 0.0;
        y[n - 1] = 0.0;
        y[n] = 0.0;
        y[2 * n - 1] = 0.0;
    }
}

/// Scratch workspace for zero-allocation PDE integration.
pub struct PdeWorkspace {
    n: usize,
    y: Vec<f64>,
    y_tmp: Vec<f64>,
    y_new: Vec<f64>,
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    k5: Vec<f64>,
    k6: Vec<f64>,
    k7: Vec<f64>,
    force: Vec<f64>,
}

impl PdeWorkspace {
    pub fn new(nx: usize) -> Self {
        let m = 2 * nx;
        Self {
            n: nx,
            y: vec![0.0; m],
            y_tmp: vec![0.0; m],
            y_new: vec![0.0; m],
            k1: vec![0.0; m],
            k2: vec![0.0; m],
            k3: vec![0.0; m],
            k4: vec![0.0; m],
            k5: vec![0.0; m],
            k6: vec![0.0; m],
            k7: vec![0.0; m],
            force: vec![0.0; nx],
        }
    }
}

fn verlet_substep(
    pde: PdeKind,
    bc: BoundaryCondition,
    dx: f64,
    h: f64,
    y: &mut [f64],
    force: &mut [f64],
) -> Result<(), String> {
    let n = y.len() / 2;
    let (q, p) = y.split_at_mut(n);
    match pde {
        PdeKind::Wave { .. } | PdeKind::KleinGordon { .. } | PdeKind::MaxwellCanonical { .. } => {
            eval_force_q(pde, bc, dx, q, force);
            let half_h = 0.5 * h;
            for i in 0..n {
                p[i] += half_h * force[i];
            }
            for i in 0..n {
                if bc == BoundaryCondition::Dirichlet && (i == 0 || i == n - 1) {
                    q[i] = 0.0;
                } else {
                    q[i] += h * p[i];
                }
            }
            eval_force_q(pde, bc, dx, q, force);
            for i in 0..n {
                p[i] += half_h * force[i];
            }
            if bc == BoundaryCondition::Dirichlet {
                p[0] = 0.0;
                p[n - 1] = 0.0;
            }
            Ok(())
        }
        PdeKind::Schrodinger { alpha, cubic } => {
            // Strang splitting:
            //   1) Nonlinear half-phase rotation (if cubic != 0): e^{-i cubic |psi|^2 h/2} psi
            //   2) Linear kinetic symplectic Verlet step on (q, p)
            //   3) Nonlinear half-phase rotation
            // Wait: because D2(p) in dq/dt = -alpha D2(p) couples p -> q and dp/dt = alpha D2(q) couples q -> p,
            // standard symplectic Verlet on (q, p) for linear Schrödinger IS strictly symplectic!
            let apply_nonlinear_phase = |q: &mut [f64], p: &mut [f64], dt_rot: f64| {
                if cubic == 0.0 {
                    return;
                }
                for i in 0..n {
                    if bc == BoundaryCondition::Dirichlet && (i == 0 || i == n - 1) {
                        continue;
                    }
                    let mag2 = q[i] * q[i] + p[i] * p[i];
                    let theta = -cubic * mag2 * dt_rot;
                    let (s, c) = theta.sin_cos();
                    let qi = q[i];
                    let pi = p[i];
                    q[i] = c * qi - s * pi;
                    p[i] = s * qi + c * pi;
                }
            };

            apply_nonlinear_phase(q, p, 0.5 * h);

            apply_d2(q, dx, bc, force);
            for i in 0..n {
                p[i] += 0.5 * h * alpha * force[i];
            }
            apply_d2(p, dx, bc, force);
            for i in 0..n {
                q[i] -= h * alpha * force[i];
            }
            apply_d2(q, dx, bc, force);
            for i in 0..n {
                p[i] += 0.5 * h * alpha * force[i];
            }

            apply_nonlinear_phase(q, p, 0.5 * h);

            if bc == BoundaryCondition::Dirichlet {
                q[0] = 0.0;
                q[n - 1] = 0.0;
                p[0] = 0.0;
                p[n - 1] = 0.0;
            }
            Ok(())
        }
        PdeKind::MaxwellEB { .. } => Err(
            "Verlet and Yoshida4 require a canonical Hamiltonian system; use 'rk4' or 'rk45' for MaxwellEB, or use 'maxwell_canonical' for symplectic coordinates.".to_string(),
        ),
    }
}

fn rk4_substep(pde: PdeKind, bc: BoundaryCondition, dx: f64, h: f64, ws: &mut PdeWorkspace) {
    let m = ws.y.len();
    eval_rhs(pde, bc, dx, &ws.y, &mut ws.k1);

    for i in 0..m {
        ws.y_tmp[i] = ws.y[i] + 0.5 * h * ws.k1[i];
    }
    eval_rhs(pde, bc, dx, &ws.y_tmp, &mut ws.k2);

    for i in 0..m {
        ws.y_tmp[i] = ws.y[i] + 0.5 * h * ws.k2[i];
    }
    eval_rhs(pde, bc, dx, &ws.y_tmp, &mut ws.k3);

    for i in 0..m {
        ws.y_tmp[i] = ws.y[i] + h * ws.k3[i];
    }
    eval_rhs(pde, bc, dx, &ws.y_tmp, &mut ws.k4);

    let h6 = h / 6.0;
    for i in 0..m {
        ws.y[i] += h6 * (ws.k1[i] + 2.0 * ws.k2[i] + 2.0 * ws.k3[i] + ws.k4[i]);
    }
    enforce_bc(&mut ws.y, bc);
}

/// Dormand-Prince adaptive RK45 integrating from t=0 to t=dt with rtol=1e-8, atol=1e-8.
fn rk45_integrate(
    pde: PdeKind,
    bc: BoundaryCondition,
    dx: f64,
    dt: f64,
    ws: &mut PdeWorkspace,
) -> Result<(), String> {
    const RTOL: f64 = 1e-8;
    const ATOL: f64 = 1e-8;
    const SAFETY: f64 = 0.9;
    const MIN_FACTOR: f64 = 0.2;
    const MAX_FACTOR: f64 = 10.0;

    // Dormand-Prince coefficients
    const A21: f64 = 1.0 / 5.0;
    const A31: f64 = 3.0 / 40.0;
    const A32: f64 = 9.0 / 40.0;
    const A41: f64 = 44.0 / 45.0;
    const A42: f64 = -56.0 / 15.0;
    const A43: f64 = 32.0 / 9.0;
    const A51: f64 = 19372.0 / 6561.0;
    const A52: f64 = -25360.0 / 2187.0;
    const A53: f64 = 64448.0 / 6561.0;
    const A54: f64 = -212.0 / 729.0;
    const A61: f64 = 9017.0 / 3168.0;
    const A62: f64 = -355.0 / 33.0;
    const A63: f64 = 46732.0 / 5247.0;
    const A64: f64 = 49.0 / 176.0;
    const A65: f64 = -5103.0 / 18656.0;

    const B1: f64 = 35.0 / 384.0;
    const B3: f64 = 500.0 / 1113.0;
    const B4: f64 = 125.0 / 192.0;
    const B5: f64 = -2187.0 / 6784.0;
    const B6: f64 = 11.0 / 84.0;

    // Error weights: B - B_hat (same as SciPy DOP853/RK45)
    const E1: f64 = 71.0 / 57600.0;
    const E3: f64 = -71.0 / 16695.0;
    const E4: f64 = 71.0 / 1920.0;
    const E5: f64 = -17253.0 / 339200.0;
    const E6: f64 = 22.0 / 525.0;
    const E7: f64 = -1.0 / 40.0;

    if dt == 0.0 {
        return Ok(());
    }
    let m = ws.y.len();
    let mut t = 0.0;
    eval_rhs(pde, bc, dx, &ws.y, &mut ws.k1);

    // Initial step guess inspired by Hairer/SciPy select_initial_step
    let mut scale_sq = 0.0;
    let mut d1_sq = 0.0;
    for i in 0..m {
        let sc = ATOL + RTOL * ws.y[i].abs();
        let r0 = ws.y[i] / sc;
        let r1 = ws.k1[i] / sc;
        scale_sq += r0 * r0;
        d1_sq += r1 * r1;
    }
    let d0 = (scale_sq / m as f64).sqrt();
    let d1 = (d1_sq / m as f64).sqrt();
    let mut h = if d0 < 1e-5 || d1 < 1e-5 {
        1e-6_f64.min(dt)
    } else {
        (0.01 * (d0 / d1)).min(dt)
    };
    if h <= 0.0 || !h.is_finite() {
        h = dt * 0.1;
    }

    let mut steps = 0usize;
    while t < dt {
        if steps > 1_000_000 {
            return Err("RK45 exceeded maximum internal substeps".to_string());
        }
        steps += 1;

        if t + h > dt {
            h = dt - t;
        }

        for i in 0..m {
            ws.y_tmp[i] = ws.y[i] + h * A21 * ws.k1[i];
        }
        eval_rhs(pde, bc, dx, &ws.y_tmp, &mut ws.k2);

        for i in 0..m {
            ws.y_tmp[i] = ws.y[i] + h * (A31 * ws.k1[i] + A32 * ws.k2[i]);
        }
        eval_rhs(pde, bc, dx, &ws.y_tmp, &mut ws.k3);

        for i in 0..m {
            ws.y_tmp[i] = ws.y[i] + h * (A41 * ws.k1[i] + A42 * ws.k2[i] + A43 * ws.k3[i]);
        }
        eval_rhs(pde, bc, dx, &ws.y_tmp, &mut ws.k4);

        for i in 0..m {
            ws.y_tmp[i] = ws.y[i]
                + h * (A51 * ws.k1[i] + A52 * ws.k2[i] + A53 * ws.k3[i] + A54 * ws.k4[i]);
        }
        eval_rhs(pde, bc, dx, &ws.y_tmp, &mut ws.k5);

        for i in 0..m {
            ws.y_tmp[i] = ws.y[i]
                + h * (A61 * ws.k1[i]
                    + A62 * ws.k2[i]
                    + A63 * ws.k3[i]
                    + A64 * ws.k4[i]
                    + A65 * ws.k5[i]);
        }
        eval_rhs(pde, bc, dx, &ws.y_tmp, &mut ws.k6);

        for i in 0..m {
            ws.y_new[i] = ws.y[i]
                + h * (B1 * ws.k1[i]
                    + B3 * ws.k3[i]
                    + B4 * ws.k4[i]
                    + B5 * ws.k5[i]
                    + B6 * ws.k6[i]);
        }
        eval_rhs(pde, bc, dx, &ws.y_new, &mut ws.k7);

        let mut err_sq = 0.0;
        for i in 0..m {
            let err_i = h
                * (E1 * ws.k1[i]
                    + E3 * ws.k3[i]
                    + E4 * ws.k4[i]
                    + E5 * ws.k5[i]
                    + E6 * ws.k6[i]
                    + E7 * ws.k7[i]);
            let sc = ATOL + RTOL * ws.y[i].abs().max(ws.y_new[i].abs());
            let r = err_i / sc;
            err_sq += r * r;
        }
        let err_norm = (err_sq / m as f64).sqrt();

        if err_norm <= 1.0 {
            t += h;
            ws.y.copy_from_slice(&ws.y_new);
            ws.k1.copy_from_slice(&ws.k7);
            let factor = if err_norm == 0.0 {
                MAX_FACTOR
            } else {
                (SAFETY * err_norm.powf(-0.2)).clamp(MIN_FACTOR, MAX_FACTOR)
            };
            h *= factor;
        } else {
            let factor = (SAFETY * err_norm.powf(-0.2)).max(MIN_FACTOR);
            h *= factor;
            if t + h == t {
                return Err("RK45 step size underflow".to_string());
            }
        }
    }
    enforce_bc(&mut ws.y, bc);
    Ok(())
}

/// Advance `(q, p)` by one step `dt` using an existing `PdeWorkspace`.
pub fn step_pde_in_place(
    pde: PdeKind,
    bc: BoundaryCondition,
    dt: f64,
    integrator: Integrator,
    q: &mut [f64],
    p: &mut [f64],
    ws: &mut PdeWorkspace,
) -> Result<(), String> {
    let nx = q.len();
    if p.len() != nx || ws.n != nx {
        return Err("Mismatched grid size in step_pde_in_place".to_string());
    }
    let dx = bc.grid_dx(nx)?;

    ws.y[..nx].copy_from_slice(q);
    ws.y[nx..].copy_from_slice(p);
    enforce_bc(&mut ws.y, bc);

    match integrator {
        Integrator::Rk4 => {
            // Choose safe internal substeps if CFL is tight
            let n_sub = suggest_explicit_substeps(pde, dx, dt);
            let h = dt / n_sub as f64;
            for _ in 0..n_sub {
                rk4_substep(pde, bc, dx, h, ws);
            }
        }
        Integrator::Rk45 => {
            rk45_integrate(pde, bc, dx, dt, ws)?;
        }
        Integrator::Verlet => {
            let n_sub = suggest_explicit_substeps(pde, dx, dt);
            let h = dt / n_sub as f64;
            for _ in 0..n_sub {
                verlet_substep(pde, bc, dx, h, &mut ws.y, &mut ws.force)?;
            }
        }
        Integrator::Yoshida4 => {
            let n_sub = suggest_explicit_substeps(pde, dx, dt);
            let h = dt / n_sub as f64;
            let cbrt2 = 2.0_f64.cbrt();
            let w1 = 1.0 / (2.0 - cbrt2);
            let w0 = -cbrt2 / (2.0 - cbrt2);
            for _ in 0..n_sub {
                verlet_substep(pde, bc, dx, w1 * h, &mut ws.y, &mut ws.force)?;
                verlet_substep(pde, bc, dx, w0 * h, &mut ws.y, &mut ws.force)?;
                verlet_substep(pde, bc, dx, w1 * h, &mut ws.y, &mut ws.force)?;
            }
        }
    }

    q.copy_from_slice(&ws.y[..nx]);
    p.copy_from_slice(&ws.y[nx..]);
    Ok(())
}

#[inline]
fn suggest_explicit_substeps(pde: PdeKind, dx: f64, dt: f64) -> usize {
    let lambda_max = match pde {
        PdeKind::Wave { c } | PdeKind::MaxwellCanonical { c } | PdeKind::KleinGordon { c, .. } => {
            2.0 * c / dx
        }
        PdeKind::Schrodinger { alpha, .. } => 4.0 * alpha / (dx * dx),
        PdeKind::MaxwellEB { c } => c / dx,
    };
    let cfl = dt * lambda_max;
    if cfl <= 0.12 {
        1
    } else {
        (cfl / 0.12).ceil() as usize
    }
}

/// Functional single-step wrapper.
pub fn step_pde(
    pde: PdeKind,
    bc: BoundaryCondition,
    dt: f64,
    integrator: Integrator,
    q: &[f64],
    p: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut q_out = q.to_vec();
    let mut p_out = p.to_vec();
    let mut ws = PdeWorkspace::new(q.len());
    step_pde_in_place(pde, bc, dt, integrator, &mut q_out, &mut p_out, &mut ws)?;
    Ok((q_out, p_out))
}

/// Roll out a 1D PDE trajectory for `steps` steps, returning all `(steps + 1)` frames flattened `[steps + 1, nx]`.
pub fn rollout_pde(
    pde: PdeKind,
    bc: BoundaryCondition,
    dt: f64,
    integrator: Integrator,
    q0: &[f64],
    p0: &[f64],
    steps: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let nx = q0.len();
    if p0.len() != nx {
        return Err("q0 and p0 must have identical length".to_string());
    }
    let mut q_hist = Vec::with_capacity((steps + 1) * nx);
    let mut p_hist = Vec::with_capacity((steps + 1) * nx);
    let mut q = q0.to_vec();
    let mut p = p0.to_vec();
    if bc == BoundaryCondition::Dirichlet {
        q[0] = 0.0;
        q[nx - 1] = 0.0;
        p[0] = 0.0;
        p[nx - 1] = 0.0;
    }
    q_hist.extend_from_slice(&q);
    p_hist.extend_from_slice(&p);

    let mut ws = PdeWorkspace::new(nx);
    for _ in 0..steps {
        step_pde_in_place(pde, bc, dt, integrator, &mut q, &mut p, &mut ws)?;
        q_hist.extend_from_slice(&q);
        p_hist.extend_from_slice(&p);
    }
    Ok((q_hist, p_hist))
}

/// Compute exact discrete Hamiltonian energy consistent with the finite-difference operator `D2`.
pub fn calculate_energy(
    pde: PdeKind,
    bc: BoundaryCondition,
    q: &[f64],
    p: &[f64],
    dx: f64,
) -> Result<f64, String> {
    let n = q.len();
    if p.len() != n || n < 4 {
        return Err("q and p must have matching length >= 4".to_string());
    }
    let mut d2_q = vec![0.0; n];
    let mut d2_p = vec![0.0; n];

    match pde {
        PdeKind::Wave { c } | PdeKind::MaxwellCanonical { c } => {
            apply_d2(q, dx, bc, &mut d2_q);
            let mut sum = 0.0;
            for i in 0..n {
                sum += 0.5 * (p[i] * p[i] - c * c * q[i] * d2_q[i]);
            }
            Ok(sum * dx)
        }
        PdeKind::KleinGordon {
            c,
            mass_sq,
            cubic,
            focusing,
        } => {
            apply_d2(q, dx, bc, &mut d2_q);
            let sign = if focusing { -1.0 } else { 1.0 };
            let mut sum = 0.0;
            for i in 0..n {
                let qi = q[i];
                let q2 = qi * qi;
                let pot = sign * (0.5 * mass_sq * q2 + 0.25 * cubic * q2 * q2);
                sum += 0.5 * p[i] * p[i] - 0.5 * c * c * qi * d2_q[i] + pot;
            }
            Ok(sum * dx)
        }
        PdeKind::Schrodinger { alpha, cubic } => {
            apply_d2(q, dx, bc, &mut d2_q);
            apply_d2(p, dx, bc, &mut d2_p);
            let mut sum = 0.0;
            for i in 0..n {
                let mag2 = q[i] * q[i] + p[i] * p[i];
                let kin = -0.5 * alpha * (q[i] * d2_q[i] + p[i] * d2_p[i]);
                let pot = 0.25 * cubic * mag2 * mag2;
                sum += kin + pot;
            }
            Ok(sum * dx)
        }
        PdeKind::MaxwellEB { c } => {
            let mut sum = 0.0;
            for i in 0..n {
                sum += 0.5 * c * (q[i] * q[i] + p[i] * p[i]);
            }
            Ok(sum * dx)
        }
    }
}

/// Recover `(E, B)` physical electromagnetic fields from canonical vector potential `(A, E)`.
///
/// Here `A` satisfies `A_t = E`, `E_t = c^2 A_xx`, and `B = c * dA/dx` so `E_t = c B_x, B_t = c E_x`.
pub fn maxwell_eb_from_ae(
    a: &[f64],
    e: &[f64],
    dx: f64,
    c: f64,
    bc: BoundaryCondition,
) -> (Vec<f64>, Vec<f64>) {
    let n = a.len();
    let mut b = vec![0.0; n];
    apply_d1_central(a, dx, bc, &mut b);
    if bc == BoundaryCondition::Dirichlet && n >= 2 {
        // One-sided 2nd-order derivatives at boundaries for exact field recovery
        b[0] = (-3.0 * a[0] + 4.0 * a[1] - a[2]) / (2.0 * dx);
        b[n - 1] = (3.0 * a[n - 1] - 4.0 * a[n - 2] + a[n - 3]) / (2.0 * dx);
    }
    for v in &mut b {
        *v *= c;
    }
    (e.to_vec(), b)
}

/// Compute initial reference frequency helper for sanity tests.
#[allow(dead_code)]
pub fn exact_wave_mode_energy(k: usize, c: f64) -> f64 {
    let _ = (k, c, PI);
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_wave_ic(nx: usize, bc: BoundaryCondition) -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0; nx];
        let mut p = vec![0.0; nx];
        let dx = bc.grid_dx(nx).unwrap();
        for i in 0..nx {
            let x = i as f64 * dx;
            q[i] = (PI * x).sin() + 0.35 * (3.0 * PI * x).sin();
            p[i] = 0.25 * (2.0 * PI * x).sin();
            if bc == BoundaryCondition::Periodic {
                q[i] = (2.0 * PI * x).sin() + 0.3 * (4.0 * PI * x).cos();
                p[i] = 0.2 * (2.0 * PI * x).cos();
            }
        }
        if bc == BoundaryCondition::Dirichlet {
            q[0] = 0.0;
            q[nx - 1] = 0.0;
            p[0] = 0.0;
            p[nx - 1] = 0.0;
        }
        (q, p)
    }

    #[test]
    fn test_yoshida4_energy_conservation_all_canonical_pdes() {
        let nx = 64;
        let dt = 0.001;
        let steps = 1000;
        let cases = [
            (PdeKind::Wave { c: 0.2 }, BoundaryCondition::Dirichlet),
            (
                PdeKind::KleinGordon {
                    c: 0.2,
                    mass_sq: 1.0,
                    cubic: 1.0,
                    focusing: false,
                },
                BoundaryCondition::Dirichlet,
            ),
            (
                PdeKind::Schrodinger {
                    alpha: 0.1,
                    cubic: 0.5,
                },
                BoundaryCondition::Periodic,
            ),
            (
                PdeKind::MaxwellCanonical { c: 1.0 },
                BoundaryCondition::Dirichlet,
            ),
        ];

        for (pde, bc) in cases {
            let dx = bc.grid_dx(nx).unwrap();
            let (q0, p0) = test_wave_ic(nx, bc);
            let e0 = calculate_energy(pde, bc, &q0, &p0, dx).unwrap();
            let (qh, ph) = rollout_pde(pde, bc, dt, Integrator::Yoshida4, &q0, &p0, steps).unwrap();
            let q_end = &qh[steps * nx..(steps + 1) * nx];
            let p_end = &ph[steps * nx..(steps + 1) * nx];
            let e_end = calculate_energy(pde, bc, q_end, p_end, dx).unwrap();
            let rel = (e_end - e0).abs() / (e0.abs() + 1e-12);
            assert!(
                rel < 1e-8,
                "Energy drift too large for {pde:?} ({bc:?}): rel={rel}"
            );
        }
    }
}
