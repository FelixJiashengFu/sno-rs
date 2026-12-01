# sno-rs

**Upgraded Symplectic Neural Operators (SNO) for infinite-dimensional Hamiltonian PDEs — mathematically hardened and Rust-accelerated (`PyO3` + `rayon` + `rustfft`).**<br>
**升级版辛神经算子（Symplectic Neural Operator）—— 修复原版数学与消融缺陷，并提供 Rust（`PyO3` + `rayon` + `rustfft`）双引擎加速。**

[English](#english) · [中文](#中文)

Built with inspiration from [Yeangmakara/SNO](https://github.com/Yeangmakara/SNO) and the paper *Symplectic Neural Operators for Learning Infinite Dimensional Hamiltonian Systems* (Yeang Makara, Yusuke Tanaka, Takashi Matsubara, Takaharu Yaguchi, [arXiv:2605.15881](https://arxiv.org/abs/2605.15881), 2026).

---

## English

`sno-rs` upgrades the Symplectic Neural Operator prototype from both a **mathematical/experimental rigor** standpoint and a **high-performance Rust systems** standpoint, exposing a clean PyTorch + NumPy + Rust API (`sno_rs`).

### Key Upgrades Over `Yeangmakara/SNO`

| Area | Original Prototype (`Yeangmakara/SNO`) | `sno-rs` Upgrade |
| :--- | :--- | :--- |
| **Dirichlet BCs** | Periodic `rfft`/`irfft` applied to Dirichlet `[0, 1]` grids with duplicate endpoints | **Orthonormal Type-I DST (`boundary="dirichlet"`)** acting strictly on interior `1:-1`, zero endpoint leakage, pure real (Apple MPS / CUDA / CPU native) |
| **SAFNO Spectrum** | Even `sa_layers=4` forces $G \succeq 0$ (positive semidefinite) | **Odd `sa_layers=3` + optional direct linear self-adjoint branch $\mathcal{A}_k$**, enabling genuinely indefinite self-adjoint operators |
| **Smoothness & Init** | `ReLU` in `kgd/` & `sch/` breaks $C^2$/$C^{m+2}$ BCH assumptions; `P` scaled by `1/sqrt(1)` | **`GELU`/`SiLU`/`Tanh` smooth activations** + variance-preserving `1/sqrt(width)` initialization |
| **Maxwell & Klein–Gordon** | 1D Maxwell $(E,B)$ is non-canonical Poisson (cannot preserve $\omega_0$); `kgd/` had inverted energy sign | **Canonical Maxwell $(A, E)$** with $(E, B)$ recovery alongside reference `MaxwellEB`; **confining Klein–Gordon** default with fixed energy sign |
| **Time Step & Params** | `dt = 1/999` vs `0.001` mismatch; `numel()` counted `cfloat` as 1 parameter | **Exact explicit `dt`** everywhere + `count_real_parameters()` counting complex parameters as `2 * numel` |
| **Controlled Ablations** | Direct baselines without residual $\Delta t$ skip connection | Self-contained **`Residual-FNO` (`u + dt * FNO(u)`)** and **`NonSymplecticShearFNO`** matching real parameter count |
| **Rust Acceleration** | Pure Python SciPy `solve_ivp` loop + naive PyTorch rollout | **Multi-threaded Rust PDE/Dataset engine** (`RK45`, `RK4`, `Verlet`, `Yoshida4`) + **Exact Spectral Folding** zero-allocation rollout engine |

### Why Exact Spectral Folding Is Exact (Zero Approximation)

Because `SelfAdjointLinearFNO1d` has `in_channels = 1` and every linear mixing matrix $W_k$ commutes with the spatial spectral transform $\mathcal{F}$ (FFT or DST-I), the entire $L$-layer, width-$W$ linear operator collapses algebraically identically into $K+1$ real scalar eigenvalues computed once at engine compilation:
$$\lambda_{\mathrm{hi}} = P^\top (W_{L-1}\cdots W_0) P, \qquad \lambda_m = \operatorname{Re}\!\left(P^\top \prod_{k=0}^{L-1} (W_k + R_k(m)) P\right).$$
In Rust unit tests (`cargo test --release`), the folded operator matches the full multi-layer unfolded evaluation to $< 10^{-12}$ in `float64`, and matches PyTorch `SymplecticFNO1d` to $< 10^{-5}$ (`1-step`) and $< 2 \times 10^{-4}$ (`200-step rollout`) in `float32`, eliminating $>99\%$ of rollout FLOPs.

### Installation

Requires Rust toolchain (`rustc >= 1.80`, `cargo`), Python `>= 3.10`, `numpy`, `torch`, and `maturin >= 1.7`:

```bash
git clone https://github.com/FelixJiashengFu/sno-rs.git
cd sno-rs
pip install "maturin>=1.7,<2"
maturin develop --release
```

### Quickstart

```python
import sno_rs
from sno_rs import PdeConfig, SymplecticFNO1d, check_self_adjoint, check_symplecticity

# 1. Generate 5,000 exact symplectic Yoshida4 samples in parallel (Rust + Rayon)
pde = PdeConfig.klein_gordon(c=0.1, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4")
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

# 4. Train with PyTorch (CPU / CUDA / Apple MPS), then compile to Rust for fast rollouts
engine = model.to_rust_engine(nx=100)
traj = engine.rollout(inputs[:10], steps=3000, record_steps=[0, 1000, 2000, 3000])
```

CLI shortcuts:

```bash
sno-rs verify --boundary dirichlet --sa-layers 3
sno-rs benchmark --samples 2000 --steps 1000
```

### Measured Benchmarks (Apple Silicon arm64, 8 cores, Python 3.13.9, PyTorch 2.12.1, Rust 1.100.0)

All numbers below are directly measured by [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) and stored in [`benchmarks/results.json`](benchmarks/results.json).

#### 1. Dataset Generation (`N = 5,000`, `nx = 100`, `dt = 0.001`)

| PDE | SciPy `solve_ivp(RK45)` | Rust `RK45` (`rayon`) | Speedup | Rust `Yoshida4` (`rayon`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Wave (`c=0.05`) | 0.769 s | 0.0074 s | **104.6×** | 0.0052 s | **147.8×** |
| Klein–Gordon (`c=0.1`) | 0.606 s | 0.0084 s | **72.4×** | 0.0054 s | **112.9×** |

#### 2. 3,000-Step Autoregressive Rollout (`~2.3M` real params, `nx = 100`, `n_blocks = 3`)

| Configuration | Real Params | Rust (`B=10`) | Torch CPU (`B=10`) | Torch MPS (`B=10`) | Speedup vs CPU (`B=10` / `B=1`) | Speedup vs MPS (`B=10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dirichlet DST (`L=3, w=108`) | 2,313,255 | **2.265 s** (`B=1`: 0.866 s) | 52.880 s (`B=1`: 30.438 s) | 34.192 s | **23.35×** / **35.17×** | **15.10×** |
| Periodic FFT (`L=4, w=76`) | 2,256,327 | **2.481 s** (`B=1`: 0.913 s) | 83.635 s (`B=1`: 42.723 s) | 43.045 s | **33.71×** / **46.78×** | **17.35×** |

#### 3. Controlled Real-Parameter Ablation (`N = 2,000`, 15 epochs, `bs = 256`, CPU 1-thread, 10 MC rollout trials)

| PDE | Model | Real Params | Test MSE | Step-100 $L^2$ | Step-1000 $L^2$ | Step-1000 Rel. Energy Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Wave** (`c=0.05`) | `SNO-DST (ours)` | 42,087 | 1.242e-07 | 1.849e-01 | 7.355e-01 | 4.073e-02 |
| | `SNO-FFT (upstream)` | 40,869 | 7.448e-08 | 1.421e-01 | 7.783e-01 | 2.256e-02 |
| | `Residual-FNO` | 42,666 | 5.759e-07 | 3.832e-01 | 2.490e+00 | 2.848e-02 |
| | `NonSymp-ShearFNO` | 39,177 | 6.639e-08 | 1.352e-01 | 5.687e-01 | 1.785e-02 |
| | `FNO-Direct (upstream)` | 42,666 | 2.533e-04 | 1.596e+01 | 4.935e+01 | 2.242e+02 |
| **Klein–Gordon** (`c=0.1`, confining) | `SNO-DST (ours)` | 42,087 | 1.885e-06 | 6.572e-01 | 1.199e+00 | 3.857e-02 |
| | `SNO-FFT (upstream)` | 40,869 | 5.742e-07 | 2.964e-01 | 1.262e+00 | **2.633e-02** |
| | `Residual-FNO` | 42,666 | 1.379e-06 | 6.262e-01 | 1.793e+01 | 1.530e+01 |
| | `NonSymp-ShearFNO` | 39,177 | 5.015e-07 | 3.023e-01 | 1.110e+00 | 4.268e-02 |
| | `FNO-Direct (upstream)` | 42,666 | 2.430e-04 | 8.227e+00 | 8.827e+00 | 1.288e+01 |

**Key takeaway from the controlled ablation:** Removing the unscaled direct baseline bias (`FNO-Direct` diverges massively due to learning $u_{t+\Delta t}$ without a residual connection) shows that `Residual-FNO` is dramatically better than `FNO-Direct` on linear Wave, **yet still blows up on nonlinear Klein–Gordon** (`1530%` relative energy drift at step 1000), whereas symplectic/shear operators maintain bounded energy (`2.6%–4.3%`) across 1,000 steps.

---

## 中文

`sno-rs` 是基于 [Yeangmakara/SNO](https://github.com/Yeangmakara/SNO)（[arXiv:2605.15881](https://arxiv.org/abs/2605.15881)）的**全维度升级与 Rust 加速版**辛神经算子库，同时修复了原代码库在数学严谨性、消融公平性与工程实现上的多处关键缺陷。

### 相比原版仓库的核心升级

- **Dirichlet 边界严格化（DST-I 正交基）**：修复原版用周期 `rfft` 拟合 `[0, 1]` 零边界导致的首尾重叠与边界渗漏；新增基于 Type-I 离散正弦变换（DST-I）的自伴算子，全实数矩阵运算原生兼容 Apple MPS / CUDA / CPU。
- **打破偶数层半正定（PSD）限制**：支持奇数层 SAFNO（`sa_layers=3` 中间层显式对称化）及可选的直接自伴线性分支 $\mathcal{A}_k$，使算子可表达真正的不定号谱。
- **光滑激活函数与保方差初始化**：默认采用 `GELU` / `SiLU` / `Tanh`（满足论文 $C^2/C^{m+2}$ BCH 理论前提），并将提升矩阵 $P$ 改为 $1/\sqrt{\mathrm{width}}$ 保方差初始化，消除大宽度下的初始尺度爆炸。
- **物理与正则坐标修正**：新增麦克斯韦方程的正则矢势坐标 $(A, E)$（严格保正则辛结构且可恢复 $(E, B)$），保留非正则 $(E, B)$ 泊松基准；修正非线性 Klein–Gordon 势能符号并默认提供有下界约束势；统一显式步长 `dt`（消除 `1/999` 与 `0.001` 错位）。
- **公平实数参数计数与完整受控消融**：`count_real_parameters()` 将复数参数按 2 个实数自由度计算，并内置无 `neuralop` 依赖的 `Residual-FNO`、`NonSymplecticShearFNO`、`CNO1d`、`GNO1d`、`DeepONet1d` 基线。
- **双核心 Rust（`PyO3` + `rayon` + `rustfft`）加速**：
  1. 多线程并行 PDE 积分与数据集生成器（支持 `RK45`、`RK4`、辛 `Verlet`、4 阶辛 `Yoshida4`），相比 SciPy `solve_ivp` 实测 **72.4×–147.8×** 加速；
  2. **精确谱折叠（Exact Spectral Folding）**零分配推理引擎：利用 1 通道线性 SAFNO 与傅里叶/DST 基的可对角化性，将多层网络在编译期无损折叠为单步标量谱乘子（与展开形式 `float64` 误差 $<10^{-12}$），在 2.3M 参数规模、3000 步长时推演中相比 PyTorch CPU 实测 **23.35×–46.78×** 加速，相比 Apple MPS 实测 **15.10×–17.35×** 加速。

### 实测验证摘要

- **Rust 单元测试**：`cargo test -p sno-core --release` **5/5 通过**（含精确折叠等价性、对称性、不定谱、有限差分 Jacobian 保辛性、Yoshida4 能量守恒）。
- **Python 验证集**：`pytest -v` **46/46 通过**（含双精度自伴性 $<10^{-13}$、autograd 雅可比保辛性 $<10^{-12}$、RK45 与 SciPy 一致性 $<10^{-6}$、32 组 PyTorch-vs-Rust 单步 `<10^{-5}` 及 200 步推演对齐 `<2\times 10^{-4}`）。
- **受控消融结论**：补齐 `Residual-FNO` 后可见，线性波方程上残差连接本身就能大幅消除 `FNO-Direct` 的直接发散；但在**非线性 Klein–Gordon** 长时推演中，`Residual-FNO` 1000 步相对能量漂移仍发散至 `1530%`，而 SNO 仍保持 `2.6%–3.9%` 的有界低漂移。

### License

MIT License with attribution to `Yeangmakara/SNO` (arXiv:2605.15881).
