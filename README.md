<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="sno-rs">

<h1>sno-rs</h1>

<p><b>Symplectic Neural Operators for Infinite-Dimensional Hamiltonian PDEs</b><br>
Orthonormal Dirichlet DST-I · Indefinite Odd-Layer SAFNO · Exact Spectral Folding · Rust (PyO3 + Rayon) Engine</p>

<p>
  <a href="https://arxiv.org/abs/2605.15881"><img alt="arXiv 2605.15881" src="https://img.shields.io/badge/arXiv-2605.15881-b31b1b?style=flat-square"></a>
  <img alt="Rust 1.80+ PyO3" src="https://img.shields.io/badge/Rust-1.80%2B%20%C2%B7%20PyO3-1b5e91?style=flat-square">
  <img alt="Python 3.10+ PyTorch" src="https://img.shields.io/badge/Python-3.10%2B%20%C2%B7%20PyTorch-2a47a8?style=flat-square">
  <a href="https://github.com/FelixJiashengFu/sno-rs/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/FelixJiashengFu/sno-rs/actions/workflows/ci.yml/badge.svg"></a>
  <a href="scripts/verify_math.py"><img alt="Math verified 40 of 40 checks" src="https://img.shields.io/badge/math%20verified-40%20%2F%2040-0f7466?style=flat-square"></a>
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/license-MIT-3c7a1e?style=flat-square"></a>
</p>

<p><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

<p>
  <a href="#at-a-glance">Overview</a> ·
  <a href="#1-canonical-symplectic-geometry">Symplectic Core</a> ·
  <a href="#2-physical-hamiltonian-pde-systems">Physical PDEs</a> ·
  <a href="#3-symplectic-shears--generating-functionals">Architecture</a> ·
  <a href="#4-indefinite-safno--orthonormal-dirichlet-dst-i">DST-I &amp; Spectrum</a> ·
  <a href="#5-exact-spectral-folding-theorem">Spectral Folding</a> ·
  <a href="#7-controlled-ablations--rust-benchmarks">Benchmarks</a> ·
  <a href="#8-installation--quickstart">Quickstart</a>
</p>

<a href="docs/MATH_AND_PHYSICS.md"><img src="docs/assets/hero-showcase.svg" width="880" alt="sno-rs Hero Showcase: 1,000-step Klein-Gordon Hamiltonian energy drift, Dirichlet DST-I wave profile, Rust Exact Spectral Folding speedup, and verified machine-precision invariants"></a>

<p><sub>Every curve, speedup bar, and invariant in the showcase is computed directly from <a href="benchmarks/results.json"><code>benchmarks/results.json</code></a> and live <code>sno_rs</code> double-precision diagnostics (<a href="scripts/verify_math.py"><code>scripts/verify_math.py</code></a>).</sub></p>

</div>

---

## At a Glance

`sno-rs` is a mathematically hardened and Rust-accelerated upgrade of the **Symplectic Neural Operator (SNO)** introduced by Yeang, Tanaka, Matsubara, and Yaguchi (*Symplectic Neural Operators for Learning Infinite Dimensional Hamiltonian Systems*, [arXiv:2605.15881](https://arxiv.org/abs/2605.15881), 2026; upstream prototype [`Yeangmakara/SNO`](https://github.com/Yeangmakara/SNO)). It resolves the mathematical, physical, and ablation flaws of the prototype and compiles trained PyTorch models into a zero-allocation, Rayon-parallel Rust rollout engine (`sno_rs._core`).

<table>
  <tr>
    <td align="center" width="25%"><h3>&lt; 6.7 × 10⁻¹⁶</h3><sub>Jacobian Symplecticity Error<br><code>||DΦᵀ J DΦ − J||∞</code> &amp; <code>det = 1</code></sub></td>
    <td align="center" width="25%"><h3>&lt; 8.9 × 10⁻¹⁶</h3><sub>Exact Spectral Folding<br>Zero-approximation collapse (<code>f64</code>)</sub></td>
    <td align="center" width="25%"><h3>72× – 148×</h3><sub>Parallel PDE DataGen<br>Rust RK45 / Yoshida4 vs SciPy</sub></td>
    <td align="center" width="25%"><h3>15× – 47×</h3><sub>3,000-Step Rollout (2.3M)<br>vs PyTorch CPU &amp; Apple MPS</sub></td>
  </tr>
</table>

> **Deep-Dive Technical Monographs**
> - **Full First-Principles Derivations (9 Chapters)**: [`docs/MATH_AND_PHYSICS.md`](docs/MATH_AND_PHYSICS.md) — complete proofs from Lagrangian/Legendre mechanics and Noether invariants through generating functionals, odd-layer indefiniteness, DST-I diagonalization, Exact Spectral Folding, BCH backward error analysis, and Yoshida-4 weights.
> - **Architecture, Memory Layout & Upstream Audit**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — end-to-end tensor/workspace flow and a 9-point source-level audit of `Yeangmakara/SNO` vs `sno-rs`.

### Upgrades Over `Yeangmakara/SNO`

| Area | Original Prototype (`Yeangmakara/SNO`) | `sno-rs` Upgrade | Verified Result |
| :--- | :--- | :--- | :--- |
| **Dirichlet BCs** | Periodic `rfft`/`irfft` on `[0, 1]` grids with duplicate endpoints | **Orthonormal Type-I DST** on interior `1:-1`, zero endpoint leakage, pure real (Apple MPS / CUDA / CPU native) | Boundary leak `6.50e-3` → **`0.0`** |
| **SAFNO Spectrum** | Even `N_LAYERS=4` forces $`G \succeq 0`$ (PSD trap) | **Odd `sa_layers=3` (symmetrized middle layer) + linear branch $`\mathcal{A}_k`$**, enabling indefinite operators | Spectrum $`\lambda \in \mathbb{R}`$ both signs |
| **Regularity & Init** | `ReLU` in `kgd/` & `sch/` breaks $`C^2/C^{m+2}`$ BCH; `P` scaled by `1` | **Smooth $`C^\infty`$ `GELU`/`SiLU`/`Tanh`** + variance-preserving $`1/\sqrt{W}`$ lifting init | $`\mathbb{E}[\lVert P\rVert_2^2] = 1.007`$ |
| **Maxwell & KG Physics** | 1D Maxwell $`(E,B)`$ is non-canonical Poisson; `kgd/` energy sign mismatch | **Canonical Maxwell $`(A, E)`$** + recovery $`(E, B=cA_x)`$; sign-consistent confining KG default | $`\omega_0`$ drift `0.00e+00`; KG `< 1e-11` |
| **Time Step & Params** | `1/999` vs `0.001` step mismatch; `numel()` counted `cfloat` as 1 param | **Explicit `dt`** everywhere + `count_real_parameters()` counting complex params as `2 * numel` | Exact parity & fair capacity |
| **Controlled Ablations** | Direct baselines without $`\Delta t`$ skip connection (`FNO-Direct`) | Self-contained **`Residual-FNO` (`u + dt * FNO(u)`)** and **`NonSymplecticShearFNO1d`** | Exposes `1530%` KG blow-up |
| **Rust Engine** | Pure Python SciPy `solve_ivp` + unfolded PyTorch rollout | **Multi-threaded Rust PDE engine (`RK45`, `Verlet`, `Yoshida4`)** + **Exact Spectral Folding** | `72×–148×` data, `15×–47×` rollout |

---

## 1. Canonical Symplectic Geometry

Let $`\Omega \subset \mathbb{R}`$ be either the Dirichlet interval $`[0, 1]`$ or the periodic torus $`\mathbb{R}/\mathbb{Z}`$. On the infinite-dimensional phase space $`\mathcal{P} = \mathcal{Q} \times \mathcal{Q}^* \subseteq L^2(\Omega) \times L^2(\Omega)`$ with canonical coordinates $`u = (q, p)^\top`$, define the **canonical symplectic 2-form** $`\omega_0`$ and skew-adjoint Poisson operator $`\mathcal{J}`$:

```math
\omega_0(u_1, u_2)
= \int_{\Omega} \big(q_1 p_2 - p_1 q_2\big)\,dx
= \langle u_1, \mathcal{J} u_2 \rangle_{L^2},
\qquad
\mathcal{J} = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}.
```

A smooth Hamiltonian functional $`\mathcal{H}[q, p]`$ generates the evolution $`\partial_t u = \mathcal{J}\,\frac{\delta\mathcal{H}}{\delta u}`$, i.e., $`q_t = \frac{\delta\mathcal{H}}{\delta p}`$ and $`p_t = -\frac{\delta\mathcal{H}}{\delta q}`$. Along any smooth trajectory:
1. **Exact energy conservation**: $`\frac{d}{dt}\mathcal{H}[u(t)] = \langle \frac{\delta\mathcal{H}}{\delta u}, \mathcal{J}\frac{\delta\mathcal{H}}{\delta u} \rangle = 0`$ by skew-symmetry of $`\mathcal{J}`$.
2. **Symplectic flow (Poincaré) & Liouville volume preservation**: Because $`\mathbf{S}(t) = \operatorname{Hess}\mathcal{H}(u(t))`$ is self-adjoint, the tangent flow $`\eta_i(t) = D\Phi_t(u)\xi_i`$ preserves $`\omega_0`$:

```math
\begin{aligned}
\frac{d}{dt}\omega_0(\eta_1, \eta_2)
&= \langle \mathcal{J}\mathbf{S}\eta_1, \mathcal{J}\eta_2 \rangle
  + \langle \eta_1, \mathcal{J}^2\mathbf{S}\eta_2 \rangle
= \langle \mathbf{S}\eta_1, \eta_2 \rangle - \langle \eta_1, \mathbf{S}\eta_2 \rangle = 0 \\
&\implies\;
(D\Phi_t)^\top J\,(D\Phi_t) = J,
\qquad
\det D\Phi_t \equiv +1.
\end{aligned}
```

---

## 2. Physical Hamiltonian PDE Systems

All four PDE families in [`crates/sno-core/src/pde.rs`](crates/sno-core/src/pde.rs) derive from physical Lagrangians $`\mathcal{L}[q, q_t]`$ via Legendre transformation $`\mathcal{H} = \int p\,q_t\,dx - \mathcal{L}`$, and share exact discrete **Summation-by-Parts (SBP)** energy consistency with the 3-point Laplacian $`D_2`$ ($`-\Delta x \langle q, D_2 q \rangle = \Delta x \sum \lvert\nabla_+ q\rvert^2`$):

| PDE System | Physical Equations | Canonical Hamiltonian $`\mathcal{H}[q, p]`$ | Key Invariants & Coordinates |
| :--- | :--- | :--- | :--- |
| **Linear Wave** (`wave`) | $`q_t = p,\;\; p_t = c^2 q_{xx}`$ | $`\frac{1}{2}\int \big(p^2 + c^2 q_x^2\big)\,dx`$ | Non-dispersive $`\omega = \pm c\lvert k\rvert`$, symplectic $`\omega_0`$ |
| **Klein–Gordon** (`klein_gordon`) | $`q_t = p,\;\; p_t = c^2 q_{xx} - \sigma(m^2 q + \lambda q^3)`$ | $`\int \big[\frac{1}{2}p^2 + \frac{c^2}{2}q_x^2 + \sigma(\frac{m^2}{2}q^2 + \frac{\lambda}{4}q^4)\big]\,dx`$ | Confining $`\sigma=+1`$ bounded well; focusing $`\sigma=-1`$ |
| **Cubic NLS** (`schrodinger`) | $`i\psi_t = -\alpha \psi_{xx} + \lambda \lvert\psi\rvert^2\psi,\; \psi=q+ip`$ | $`\int \big[\frac{\alpha}{2}(q_x^2+p_x^2) + \frac{\lambda}{4}(q^2+p^2)^2\big]\,dx`$ | Energy $`\mathcal{H}`$ + $`U(1)`$ Noether mass $`\int(q^2+p^2)\,dx`$ |
| **Canonical Maxwell** (`maxwell_canonical`) | $`A_t = E,\;\; E_t = c^2 A_{xx},\;\; B = c A_x`$ | $`\frac{1}{2}\int \big(E^2 + c^2 A_x^2\big)\,dx`$ | Restores canonical $`\omega_0`$ via Weyl gauge $`(A, E)`$ |

### Proof: Why Maxwell $`(E, B)`$ Is Non-Canonical Poisson vs Canonical $`(A, E)`$

The physical curl system $`\partial_t E = c\,\partial_x B,\; \partial_t B = c\,\partial_x E`$ derives from $`\mathcal{H}_{\mathrm{EM}} = \frac{c}{2}\int (E^2 + B^2)\,dx`$, whose Hamiltonian operator contains a spatial derivative: $`\mathcal{J}_{\mathrm{EM}} = \begin{pmatrix} 0 & \partial_x \\ \partial_x & 0 \end{pmatrix} \neq \mathcal{J}`$. Differentiating the canonical 2-form $`\omega_0`$ directly along two $`(E,B)`$ solutions proves $`\omega_0`$ is **not preserved**:

```math
\frac{d}{dt}\,\omega_0\big((E_1, B_1), (E_2, B_2)\big)
= 2c \int_{\Omega}\big(E_1 E_{2,x} + B_{1,x} B_2\big)\,dx \;\not\equiv\; 0.
```

In [`scripts/verify_math.py`](scripts/verify_math.py) (Check 25), this exact analytic rate (`-0.01358`) matches the numerical finite-difference derivative of `MaxwellEB` to `8.34e-7`. Passing to the **temporal (Weyl) gauge** $`\phi = 0,\; B = c A_x,\; E = A_t`$ converts Maxwell into the canonical system $`(A, E)`$, preserving $`\omega_0`$ to **`0.00e+00`** while recovering physical $`(E, B)`$ at 2nd order (including one-sided boundary stencils at $`x=0, 1`$).

<p align="center">
  <img src="docs/figures/fig1_pde_physics_gallery.png" width="96%" alt="Figure 1: 1,000-step Rust Yoshida4 simulations and conservation laws across all four Hamiltonian PDEs">
</p>

> **Figure 1**: 1,000-step Rust `Yoshida4` trajectories ($`N_x = 100, \Delta t = 0.001`$) and machine-precision invariants: **(a)** Linear Wave ($`\lvert\Delta H/H_0\rvert < 10^{-10}`$), **(b)** Confining Klein–Gordon ($`< 10^{-11}`$), **(c)** Cubic NLS with simultaneous energy & $`U(1)`$ Noether mass conservation ($`< 10^{-10}`$), and **(d)** Canonical Maxwell $`(A, E)`$ conserving both $`H`$ and $`\omega_0`$ (`0.00e+00`) while non-canonical `MaxwellEB` violates $`\omega_0`$.

---

## 3. Symplectic Shears & Generating Functionals

<p align="center">
  <img src="docs/assets/architecture-folding.svg" width="96%" alt="Architecture of alternating symplectic shear blocks and compile-time Exact Spectral Folding">
</p>

`SymplecticFNO1d` composes $`B`$ alternating canonical shear blocks $`\Phi_{\mathrm{SNO}} = \Phi_{B-1} \circ \cdots \circ \Phi_0`$, each updating either $`q`$ or $`p`$:

```math
\Phi_k^{(q)}(q, p) = \big(q + \Delta t\,\Delta_k(p),\; p\big),
\qquad
\Phi_k^{(p)}(q, p) = \big(q,\; p + \Delta t\,\Delta_k(q)\big),
```

```math
\Delta_k(v) := \mathcal{G}_k\big(\sigma_k(\mathcal{G}_k v)\big) + \mathcal{A}_k v,
```

where $`\mathcal{G}_k = \mathcal{G}_k^*`$ and $`\mathcal{A}_k = \mathcal{A}_k^*`$ are `SelfAdjointLinearFNO1d` operators and $`\sigma_k: \mathbb{R} \to \mathbb{R}`$ is a pointwise scalar MLP. Defining the **antiderivative** $`\Sigma_k(s) := \int_0^s \sigma_k(\tau)\,d\tau`$, the explicit **generating functional** of block $`k`$ is:

```math
F_k[v] = \int_{\Omega} \Sigma_k\big((\mathcal{G}_k v)(x)\big)\,dx + \frac{1}{2}\langle v, \mathcal{A}_k v \rangle_{L^2}
\;\implies\;
\nabla_v F_k[v] = \mathcal{G}_k^*\sigma_k(\mathcal{G}_k v) + \mathcal{A}_k v = \Delta_k(v).
```

Its Hessian $`H_k(v) = D\Delta_k(v) = \mathcal{G}_k\,\operatorname{diag}(\sigma_k'(\mathcal{G}_k v))\,\mathcal{G}_k + \mathcal{A}_k`$ is manifestly symmetric ($`H_k^\top = H_k`$). Consequently, every block Jacobian satisfies:

```math
(D\Phi_k^{(q)})^\top J\,(D\Phi_k^{(q)})
= \begin{pmatrix} 0 & I \\ -I & \Delta t\,(H_k^\top - H_k) \end{pmatrix}
= J
\;\Longleftrightarrow\;
H_k^\top = H_k.
```

Because the symplectic group $`\mathrm{Sp}(2M)`$ is closed under composition, the entire deep network satisfies $`(D\Phi_{\mathrm{SNO}})^\top J\,(D\Phi_{\mathrm{SNO}}) = J`$ and $`\det D\Phi_{\mathrm{SNO}} = +1`$. Replacing `ReLU` with $`C^\infty`$ **`GELU` / `SiLU` / `Tanh`** satisfies the $`C^{m+2}`$ regularity hypothesis of Baker–Campbell–Hausdorff (BCH) theory, guaranteeing existence of a modified Hamiltonian $`\widetilde{\mathcal{H}}_{\Delta t} = \sum_k H_k + \frac{\Delta t}{2}\sum_{j>i}\{H_j, H_i\} + \cdots`$ that bounds energy drift over exponentially long rollouts.

---

## 4. Indefinite SAFNO & Orthonormal Dirichlet DST-I

### Even-Layer PSD Trap vs Odd-Layer Indefinite Spectrum

In an $`L`$-layer `SelfAdjointLinearFNO1d` with palindromic pairing $`W_{L-1-k} = W_k^\top`$ and $`R_{L-1-k}(m) = R_k(m)^H`$, let $`A_k(m) = W_k + R_k(m)`$:
- **Even $`L = 2r`$** (upstream default `N_LAYERS=4`): setting $`B(m) := A_{r-1}(m)\cdots A_0(m)`$, every mode multiplier factors as $`M_{\mathrm{even}}(m) = B(m)^H B(m) \succeq 0`$, forcing **all eigenvalues non-negative**: $`\lambda_m = \lVert B(m)P\rVert_2^2 \ge 0`$.
- **Odd $`L = 2r+1`$** (`sno-rs` default `sa_layers=3`): symmetrizing the middle layer $`A_r(m) = \frac{1}{2}(\widetilde{A}_r + \widetilde{A}_r^H)`$ yields $`\lambda_m = (B(m)P)^H A_r(m)(B(m)P) \in \mathbb{R}`$, unlocking arbitrary positive and negative eigenvalues.

### Orthonormal Type-I DST & Exact Discrete Laplacian Diagonalization

On a Dirichlet grid of $`N_x`$ points ($`M = N_x - 2`$ interior points, $`h = \frac{1}{M+1}`$), the Type-I Discrete Sine Transform matrix $`S \in \mathbb{R}^{M \times M}`$ with entries $`S_{m,j} = \sqrt{\frac{2}{M+1}}\sin\!\left(\frac{\pi m j}{M+1}\right)`$ is a **symmetric involution** ($`S^\top = S,\; S^2 = I_M`$) and **exactly diagonalizes** the 3-point Dirichlet Laplacian $`D_2`$:

```math
S D_2 S = \operatorname{diag}(\mu_1, \dots, \mu_M),
\qquad
\mu_m = -\frac{4}{h^2}\sin^2\!\left(\frac{\pi m}{2(M+1)}\right) < 0.
```

Unlike periodic `rfft`, DST-I acts strictly on `1:-1`, enforces **zero boundary leakage**, and executes purely in real arithmetic (native on Apple MPS, CUDA, and CPU).

<p align="center">
  <img src="docs/figures/fig2_dst_vs_fft_and_spectrum.png" width="96%" alt="Figure 2: Dirichlet boundary exactness vs FFT leakage, even-layer PSD trap vs odd-layer indefinite spectrum, and DST-I diagonalization of D2">
</p>

> **Figure 2**: **(a)** `SAFNO-DST` keeps boundary points strictly at `0.0` while periodic `SAFNO-FFT` leaks `6.50e-3` across endpoints. **(b)** Even `L=4` is confined to $`\lambda \ge 0`$, whereas odd `L=3` spans both signs across zero. **(c)** Numerical $`S D_2 S^\top`$ matches the closed-form discrete eigenvalue formula to `< 1.7e-11`.

---

## 5. Exact Spectral Folding Theorem

Because `SelfAdjointLinearFNO1d` has `in_channels = 1` and channel matrices $`W_k \in \mathbb{R}^{W \times W}`$ act pointwise in space, $`W_k`$ **commutes** with the spatial spectral transform $`\mathcal{F} \in \{\text{DST-I}, \text{rFFT}\}`$. Pulling $`\mathcal{F}`$ across all $`L`$ layers collapses the entire width-$`W`$, $`L`$-layer block algebraically identically into $`K+1`$ scalar real eigenvalues computed once in `float64` inside [`SelfAdjointFnoBlock::from_free_params`](crates/sno-core/src/safno.rs#L348-L429):

```math
\lambda_{\mathrm{hi}} = P^\top \big(W_{L-1}\cdots W_0\big) P,
\qquad
\lambda_m = \operatorname{Re}\!\Big(P^\top \big(W_{L-1}+R_{L-1}(m)\big)\cdots\big(W_0+R_0(m)\big) P\Big),
```

with exact real-mode projection $`R_k(m) \mapsto \operatorname{Re}(R_k(m))`$ on DC ($`m=0`$) and even-length Nyquist ($`m=N_x/2`$) to match `torch.fft.irfft` bit-for-bit. Writing $`\delta\lambda_m = \lambda_m - \lambda_{\mathrm{hi}}`$, runtime evaluation eliminates **>99%** of channel FLOPs with **zero approximation** (`< 8.9e-16` in `float64`):

```math
\mathcal{G}(a) = \lambda_{\mathrm{hi}}\,a + \mathcal{F}^{-1}\!\big(\operatorname{diag}(\delta\lambda)\,\mathcal{F}(a)\big).
```

---

## 6. Symplectic Ground-Truth Integrator: Yoshida-4

To avoid generating training data with dissipative RK4/RK45 drift, `sno-rs` implements the **4th-order symplectic Yoshida composition** ([`crates/sno-core/src/pde.rs`](crates/sno-core/src/pde.rs#L626-L637)) of three time-symmetric Störmer–Verlet steps $`\Psi_4(h) = \Psi_2(w_1 h)\circ\Psi_2(w_0 h)\circ\Psi_2(w_1 h)`$ (using Strang $`U(1)`$-phase + kinetic Verlet splitting for cubic NLS). Enforcing consistency $`2w_1 + w_0 = 1`$ and third-order BCH cancellation $`2w_1^3 + w_0^3 = 0`$ gives:

```math
w_1 = \frac{1}{2 - 2^{1/3}} \approx 1.3512071919596578,
\qquad
w_0 = -\frac{2^{1/3}}{2 - 2^{1/3}} \approx -1.7024143839193153.
```

Step-halving verification ([`scripts/verify_math.py`](scripts/verify_math.py) Check 26) confirms empirical convergence order **`2.000`** (`Verlet`) and **`3.999`** (`Yoshida4`), with 1,000-step Hamiltonian energy drift `< 1.4e-9` across all four canonical PDEs.

---

## 7. Controlled Ablations & Rust Benchmarks

All measurements below are recorded by [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) on Apple Silicon arm64 (8 cores, Python 3.13.9, PyTorch 2.12.1, Rust 1.100.0) and stored in [`benchmarks/results.json`](benchmarks/results.json).

### 7.1 Controlled Real-Parameter Ablation (`N = 2,000`, 15 epochs, 10 MC rollout trials)

<p align="center">
  <img src="docs/figures/fig3_ablation_rollout_energy.png" width="96%" alt="Figure 3: Controlled real-parameter ablation on Wave and Confining Klein-Gordon">
</p>

| PDE | Model | Real Params | Test MSE | Step-100 $`L^2`$ | Step-1000 $`L^2`$ | Step-1000 Rel. Energy Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Wave** (`c=0.05`) | `SNO-DST (ours)` | 42,087 | `1.242e-07` | `1.849e-01` | `7.355e-01` | `4.073e-02` |
| | `SNO-FFT (upstream)` | 40,869 | `7.448e-08` | `1.421e-01` | `7.783e-01` | `2.256e-02` |
| | `Residual-FNO` | 42,666 | `5.759e-07` | `3.832e-01` | `2.490e+00` | `2.848e-02` |
| | `NonSymp-ShearFNO` | 39,177 | `6.639e-08` | `1.352e-01` | `5.687e-01` | `1.785e-02` |
| | `FNO-Direct (upstream)` | 42,666 | `2.533e-04` | `1.596e+01` | `4.935e+01` | `2.242e+02` |
| **Klein–Gordon** (`c=0.1`, confining) | `SNO-DST (ours)` | 42,087 | `1.885e-06` | `6.572e-01` | `1.199e+00` | `3.857e-02` |
| | `SNO-FFT (upstream)` | 40,869 | `5.742e-07` | `2.964e-01` | `1.262e+00` | **`2.633e-02`** |
| | `Residual-FNO` | 42,666 | `1.379e-06` | `6.262e-01` | `1.793e+01` | **`1.530e+01`** (1,530%) |
| | `NonSymp-ShearFNO` | 39,177 | `5.015e-07` | `3.023e-01` | `1.110e+00` | `4.268e-02` |
| | `FNO-Direct (upstream)` | 42,666 | `2.430e-04` | `8.227e+00` | `8.827e+00` | `1.288e+01` |

> **Key physical insight**: Adding the missing $`\Delta t`$ residual skip connection (`Residual-FNO`) immediately stabilizes linear Wave, **yet still blows up catastrophically to 1,530% energy drift at step 1,000 on nonlinear Klein–Gordon** due to non-symplectic Jacobian eigenvalues leaving the unit circle. Symplectic neural operators retain **2.6%–3.9% bounded energy** across 1,000 steps.

### 7.2 Rust Parallel Acceleration & Verification Ladder

<p align="center">
  <img src="docs/figures/fig4_rust_benchmarks_and_parity.png" width="96%" alt="Figure 4: Dataset generation speedups, 3000-step 2.3M-param rollout wall-clock times, and mathematical verification ladder">
</p>

#### Parallel PDE Dataset Generation (`N = 5,000`, `nx = 100`, `dt = 0.001`)

| PDE | SciPy `solve_ivp(RK45)` | Rust `RK45` (`rayon`) | Speedup | Rust `Yoshida4` (`rayon`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wave** (`c=0.05`) | 0.769 s | 0.0074 s | **104.6×** | 0.0052 s | **147.8×** |
| **Klein–Gordon** (`c=0.1`) | 0.606 s | 0.0084 s | **72.4×** | 0.0054 s | **112.9×** |

#### 3,000-Step Autoregressive Rollout (`~2.3M` Real Params, `nx = 100`, `n_blocks = 3`)

| Configuration | Real Params | Rust (`B=10` / `B=1`) | Torch CPU (`B=10` / `B=1`) | Torch MPS (`B=10`) | Speedup vs CPU (`B=10` / `B=1`) | Speedup vs MPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dirichlet DST** (`L=3, w=108`) | 2,313,255 | **2.265 s** / **0.866 s** | 52.880 s / 30.438 s | 34.192 s | **23.35×** / **35.17×** | **15.10×** |
| **Periodic FFT** (`L=4, w=76`) | 2,256,327 | **2.481 s** / **0.913 s** | 83.635 s / 42.723 s | 43.045 s | **33.71×** / **46.78×** | **17.35×** |

### 7.3 v0.2 Deepening: Folded Training, Symmetric Compositions, $`U(1)`$-SNO, Sine–Gordon & Zero-Shot Transfer

All v0.2 measurements below are recorded by [`benchmarks/run_v2_experiments.py`](benchmarks/run_v2_experiments.py) into [`benchmarks/results_v2.json`](benchmarks/results_v2.json) on Windows x86_64 CPU (Python 3.12.16, PyTorch 2.16.0+cpu, Rust 1.100.1). Historical Apple Silicon numbers in Section 7.1–7.2 remain preserved unmodified in [`benchmarks/results.json`](benchmarks/results.json).

<p align="center">
  <img src="docs/figures/fig5_folding_and_compositions.png" width="96%" alt="Figure 5: Differentiable Exact Spectral Folding training speedup, symmetric composition order, and zero-shot resolution transfer">
</p>

- **Differentiable Exact Spectral Folding (Zero Approx., `fwd=6.7e-16, grad=2.7e-15`)**: full `fwd + bwd + AdamW` training step speedup at `nx=100, B=128, modes=24, L=3` is **3.22×** (`W=16`), **3.82×** (`W=32`), and **5.32×** (`W=48`).
- **Time-Reversible Compositions (0 Extra Params)**: empirical operator-splitting orders are **`[1.01, 1.00, 1.00]`** (`sequential`, `rev=4.15e-5`), **`[2.00, 2.00, 2.00]`** (`strang`, `rev=1.39e-17`, `inv=1.39e-17`), and **`[4.00, 4.00, 4.00]`** (`yoshida4`, `rev=2.78e-17`).
- **Zero-Shot Super-Resolution Transfer**: a `SNO-DST (strang)` trained strictly at `nx=64` on Sine–Gordon generalizes to `nx=64, 100, 128, 200` with grid-normalized `L²/√nx@500` moving from `0.0731` → `0.0737` (**< 0.9% variation** across 3.1× refinement).
- **Double-Precision `RustSNOEngineF64` & Fast FFT DST-I**: on 1,000-step rollout (`B=10, 814,659 params`), `Rust f32` (**0.183 s**) is **45.5×** faster than unfolded PyTorch (`8.313 s`) and **19.0×** faster than folded PyTorch (`3.462 s`), while `Rust f64` (**0.197 s**) adds only **7.7%** overhead. Warm steady-state 5,000-sample DataGen (`wave` / `klein_gordon` / `sine_gordon`) achieves **184×–306×** speedup over SciPy `solve_ivp` across `RK45`, `Yoshida4`, and `Yoshida6`.

<p align="center">
  <img src="docs/figures/fig6_u1_nls_and_sine_gordon.png" width="96%" alt="Figure 6: Cubic NLS U(1) mass conservation, Sine-Gordon multi-step ablation, analytical breather soliton, and Yoshida-6 order ladder">
</p>

#### Cubic NLS (`~14.5k` Real Params, 1,000-Step Rollout, Energy + $`U(1)`$ Mass)

| Model | Real Params | Test MSE | Step-1000 $`L^2`$ | Step-1000 $`\lvert\Delta H/H_0\rvert`$ | Step-1000 $`\lvert\Delta M/M_0\rvert`$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`U1-SNO (ours)`** | 14,566 | **`3.899e-10`** | **`1.438e-01`** | **`1.078e-03`** | **`2.340e-04`** |
| `SNO-FFT (strang)` | 14,566 | `3.369e-09` | `3.300e-01` | `2.466e-03` | `1.639e-02` |
| `NonSymp-Shear` | 15,650 | `5.884e-07` | `6.452e-01` | `1.344e-02` | `3.762e-02` |
| `Residual-FNO` | 13,839 | `7.370e-08` | `9.636e-01` | `3.873e-01` | `5.031e-02` |

#### Sine–Gordon (`~22k` Real Params, 7 Models, Multi-Step `k=4` & Energy Penalty)

| Model | Real Params | Step-1000 $`L^2`$ | Step-1000 $`\lvert\Delta H/H_0\rvert`$ |
| :--- | :---: | :---: | :---: |
| **`SNO-DST (strang, k=1)`** | 22,053 | **`5.776e-01`** | `8.830e-03` |
| **`SNO-DST (strang, k=4+H)`** | 22,053 | `6.958e-01` | **`3.346e-03`** |
| `SNO-DST (strang, k=4)` | 22,053 | `7.106e-01` | `9.291e-03` |
| `SNO-DST (seq, k=1)` | 22,053 | `7.028e-01` | `6.420e-03` |
| `Residual-FNO` | 21,666 | `2.267e+00` | `3.892e-01` |
| `CNO-Residual` | 20,927 | `6.246e+00` | `1.290e+00` |
| `DeepONet-Residual` | 22,271 | `4.451e+00` | `1.005e-02` |

---

## 8. Installation & Quickstart

Requires Rust toolchain (`rustc >= 1.80`, `cargo`), Python `>= 3.10`, `numpy`, `torch`, and `maturin >= 1.7`:

```bash
git clone https://github.com/FelixJiashengFu/sno-rs.git
cd sno-rs
pip install "maturin>=1.7,<2" numpy torch scipy matplotlib pytest
maturin develop --release
```

### Python Quickstart

```python
import sno_rs
from sno_rs import PdeConfig, SymplecticFNO1d, check_self_adjoint, check_symplecticity

# 1. Generate 5,000 exact symplectic Yoshida4 samples in parallel (Rust + Rayon)
pde = PdeConfig.klein_gordon(
    c=0.1, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4"
)
inputs, targets = sno_rs.generate_dataset(pde, num_samples=5000, nx=100, dt=0.001, seed=42)

# 2. Build an upgraded SNO (DST-I Dirichlet, odd-layer indefinite SAFNO, smooth GELU, linear branch)
model = SymplecticFNO1d(
    n_blocks=4,
    modes=24,
    width=32,
    sa_layers=3,
    mlp_hidden=(32, 32),
    activation="gelu",
    dt=0.001,
    boundary="dirichlet",
    use_linear_term=True,
)

# 3. Verify self-adjointness and Jacobian symplecticity to machine precision
print(check_self_adjoint(model.fnos[0], nx=24, boundary="dirichlet"))
print(check_symplecticity(model, nx=16, boundary="dirichlet"))

# 4. Train with PyTorch (CPU / CUDA / Apple MPS), then compile to zero-alloc Rust engine
engine = model.to_rust_engine(nx=100)
traj = engine.rollout(inputs[:10], steps=3000, record_steps=[0, 1000, 2000, 3000])
```

### CLI & Full Verification Suite

```bash
sno-rs verify --boundary dirichlet --sa-layers 3 --composition strang --folded
sno-rs benchmark --samples 2000 --steps 1000 --composition strang

cargo test -p sno-core --release      # 11/11 Rust tests (folding, fast FFT DST-I, compositions, U(1), Sine-Gordon, Yoshida6)
pytest -q                             # 90/90 Python tests (SciPy parity, folded autograd, Rust f32/f64 parity, U(1), SG)
python scripts/verify_math.py         # 40/40 independent numerical checks of every theorem & conservation law
```

---

## 9. Repository Layout, Citation & License

```
sno-rs/
├── crates/sno-core/src/        # Pure Rust PDE solvers (Yoshida4/RK45), DST-I/FFT Exact Spectral Folding & Rayon engine
├── python/
│   ├── src/lib.rs              # PyO3 ABI3 bindings & RustSNOEngine
│   └── sno_rs/                 # PyTorch SymplecticFNO1d, DST-I SAFNO, fair baselines, training & verification
├── benchmarks/                 # Reproducible benchmarks & results.json
├── docs/
│   ├── MATH_AND_PHYSICS.md     # 9-chapter first-principles mathematical & physical derivation monograph
│   ├── ARCHITECTURE.md         # Tensor/memory layout & 9-point upstream Yeangmakara/SNO audit
│   ├── assets/                 # Vector logo, data-driven hero showcases, & architecture diagram
│   └── figures/                # 300-DPI publication figures
├── scripts/
│   ├── verify_math.py          # 27 executable mathematical & physical theorem checks
│   ├── generate_figures.py     # Rebuilds all SVGs and 300-DPI PNG figures from results.json & live physics
│   └── check_math.mjs          # MathJax TeX parser, formula width (<= 95ex), & link integrity checker
└── tests/                      # 46 pytest tests (math invariants, PDE solvers, PyTorch-vs-Rust parity)
```

### Citation

If you use `sno-rs` or build on the Symplectic Neural Operator framework, please cite both the original SNO paper and this repository:

```bibtex
@article{yeang2026symplectic,
  title   = {Symplectic Neural Operators for Learning Infinite Dimensional Hamiltonian Systems},
  author  = {Yeang, Makara and Tanaka, Yusuke and Matsubara, Takashi and Yaguchi, Takaharu},
  journal = {arXiv preprint arXiv:2605.15881},
  year    = {2026}
}

@software{fu2026snors,
  title  = {sno-rs: Mathematically Hardened and Rust-Accelerated Symplectic Neural Operators},
  author = {Fu, Jiasheng},
  url    = {https://github.com/FelixJiashengFu/sno-rs},
  year   = {2026}
}
```

### License

MIT License ([`LICENSE`](LICENSE)) with attribution to [`Yeangmakara/SNO`](https://github.com/Yeangmakara/SNO) ([arXiv:2605.15881](https://arxiv.org/abs/2605.15881)).
