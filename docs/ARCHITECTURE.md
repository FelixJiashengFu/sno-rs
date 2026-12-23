# 系统架构、内存布局与上游代码审计 · Architecture, Tensor Flow & Upstream Audit (`sno-rs`)

> **语言 · Language**: 本文档采用中英双语要点对照，逐模块追踪 `sno-rs` 的 Rust（`sno-core`）+ PyO3 + PyTorch 双引擎架构、零分配内存复用设计，并列出对上游仓库 [`Yeangmakara/SNO`](https://github.com/Yeangmakara/SNO)（[arXiv:2605.15881](https://arxiv.org/abs/2605.15881)）全部数学、物理与实验公平性问题的源码级审计对照。
>
> This document traces the dual Rust (`sno-core`) + PyO3 + PyTorch architecture of `sno-rs`, its zero-allocation rollout workspaces, and provides a source-level audit comparing every mathematical, physical, and ablation fix against [`Yeangmakara/SNO`](https://github.com/Yeangmakara/SNO) ([arXiv:2605.15881](https://arxiv.org/abs/2605.15881)).

**Navigation · 导航**: [README (EN)](../README.md) · [简体中文 README](../README.zh-CN.md) · [Mathematical & Physical Derivations](MATH_AND_PHYSICS.md)

---

## 目录 · Contents

1. [仓库模块拓扑与依赖图 · Repository Topology](#1-仓库模块拓扑与依赖图--repository-topology)
2. [端到端数据流与张量/内存追踪 · End-to-End Tensor & Memory Flow](#2-端到端数据流与张量内存追踪--end-to-end-tensor--memory-flow)
3. [Rust 核心引擎逐模块解析 · `crates/sno-core` Deep Dive](#3-rust-核心引擎逐模块解析--crates-sno-core-deep-dive)
4. [Python / PyTorch 与 PyO3 桥接层 · Python & PyO3 Layer](#4-python--pytorch-与-pyo3-桥接层--python--pyo3-layer)
5. [上游 `Yeangmakara/SNO` 源码级审计与修复清单 · Upstream Audit & Fixes](#5-上游-yeangmakarasno-源码级审计与修复清单--upstream-audit--fixes)
6. [复现命令与接口速查 · Reproduction & CLI Reference](#6-复现命令与接口速查--reproduction--cli-reference)

---

## 1. 仓库模块拓扑与依赖图 · Repository Topology

`sno-rs` 采用 **PyTorch 训练 + Rust（`PyO3` / `rayon` / `rustfft`）零分配推理与并行数据生成** 的混合架构：

```mermaid
flowchart LR
    subgraph PY["Python / PyTorch Package (python/sno_rs/)"]
        PDE_PY["pde.py<br/>PdeConfig, Sine-Gordon, SciPy refs"]
        MOD_SNO["models/sno.py<br/>SymplecticFNO1d (seq/strang/yoshida4)"]
        MOD_U1["models/u1_sno.py<br/>U1EquivariantSNO1d"]
        MOD_SAF["models/safno.py<br/>SAFNO (folded autograd DST-I / FFT)"]
        MOD_BAS["models/baselines.py<br/>ResidualFNO, NonSympShear, CNO, GNO, DeepONet"]
        TRAIN["train.py (rollout_k, H/M penalties) · evaluate.py · verify.py"]
    end

    subgraph PYO3["PyO3 ABI3 Bridge (python/src/lib.rs)"]
        BIND["sno_rs._core<br/>RustSNOEngine(F64) · RustU1SNOEngine(F64)"]
    end

    subgraph RUST["Pure Rust Engine (crates/sno-core/src/)"]
        R_PDE["pde.rs<br/>RK4 / RK45 / Verlet / Yoshida4 / Yoshida6"]
        R_DAT["dataset.rs<br/>ChaCha8 1-step & trajectory generator"]
        R_SAF["safno.rs<br/>f64 Folding + Fast O(M log M) FFT DST-I"]
        R_SNO["sno.rs<br/>Zero-alloc SnoWorkspace + Exact Inverse"]
        R_U1["u1_sno.rs<br/>U(1)-Equivariant Unitary + Phase Split"]
    end

    PDE_PY --> BIND
    MOD_SNO -->|"export_rust_config(_f64)()"| BIND
    MOD_U1 -->|"to_rust_engine(_f64)()"| BIND
    MOD_SNO --> MOD_SAF
    MOD_U1 --> MOD_SAF
    TRAIN --> MOD_SNO
    TRAIN --> MOD_U1
    TRAIN --> MOD_BAS
    BIND --> R_PDE
    BIND --> R_DAT
    BIND --> R_SNO
    BIND --> R_U1
    R_SNO --> R_SAF
    R_U1 --> R_SAF
    R_SNO --> R_PDE
```

---

## 2. 端到端数据流与张量/内存追踪 · End-to-End Tensor & Memory Flow

以下追踪从并行物理数据集生成、PyTorch 训练，到编译为 `RustSNOEngine` 执行长时推演的全过程张量形状与精度变化：

| 阶段 · Stage | 代码入口 · Entrypoint | 核心操作 · Operation | 形状与精度 · Shape & Dtype |
| :--- | :--- | :--- | :--- |
| **1. 并行物理数据集生成** | `sno_rs.generate_dataset()` → `dataset.rs::generate_dataset_parallel` | 每样本由 `seed + idx * 0x9E3779B97F4A7C15` 派生独立 `ChaCha8Rng`，内部全程 `f64` 积分为止后转为 `f32` 写出 | 输入/目标各 `(N, 2, nx)`, `float32` |
| **2. 辛剪切前向传播** | `SymplecticFNO1d.forward()` | 交替更新 `q` 或 `p`：`tmp = fno(src)` → `mlp(tmp)` → 端点置零 → `fno(tmp) + linear_fno(src)` | `[B, 2, nx]`, `float32`（或 `float64` 验证） |
| **3. 权重导出** | `SymplecticFNO1d.export_rust_config(nx)` | 提取连续 `float32` 自由参数 `P`, `W_free`, `R_free`, `W_mid_raw`, `R_mid_raw` 与 1×1 Conv1d 权重 | 连续 C-order NumPy arrays |
| **4. 编译期 `f64` 精确谱折叠** | `SelfAdjointFnoBlock::from_free_params()` | 展开回文配对与对称中层（升至 `f64`），计算唯一 `lambda_hi` 及 `lambda_diff[0..K]`；生成 `FftPlanner` 或 `S_K` 基 | `lambda_hi: f32`, `lambda_diff: [K]` |
| **5. 零分配并行长时推演** | `SymplecticOperator::rollout_batch()` | 每个 Rayon 线程按 `.for_each_init()` 分配一次 `SnoWorkspace`，全程零堆分配推演 `steps` 步并记录指定步帧 | `[B, len(record_steps), 2, nx]`, `float32` |
| **6. 并行在线误差评估** | `evaluate_rollout_vs_pde()` | 同一工作线程同步推进 `SymplecticOperator<f32>` 与 `Yoshida4<f64>` 真解，直接产出 `L²` 与相对哈密顿漂移 | `[n_trials, len(eval_steps)]`, `float64` |

---

## 3. Rust 核心引擎逐模块解析 · `crates/sno-core` Deep Dive

### 3.1 `crates/sno-core/src/pde.rs`（878 行）

- **边界与网格 (`BoundaryCondition`)**：区分闭区间 `Dirichlet`（$`N_x`$ 点含两端 `0` 与 `1`，$`\Delta x = 1/(N_x - 1)`$）与半开环 `Periodic`（$`N_x`$ 点不含重复端点，$`\Delta x = 1/N_x`$）。
- **五大物理右端项 (`eval_rhs`, `eval_force_q`)**：支持 `Wave`、`KleinGordon { focusing }`、`Schrodinger`、`MaxwellCanonical` 与参考对比用的 `MaxwellEB`。其中 `MaxwellEB` 在尝试调用 `Verlet`/`Yoshida4` 时会明确返回 `Err(...)` 拒绝非法正则积分。
- **四类时间积分器**：
  - `Rk45`：完全对齐 `scipy.integrate.solve_ivp(..., method="RK45", rtol=1e-8, atol=1e-8)` 的 Dormand–Prince 7 级自适应嵌入式公式（含 Hairer 初始步长估计）。
  - `Verlet` 与 `Yoshida4`：对波动、Klein–Gordon 和正则 Maxwell 采用 kick–drift–kick；对立方 NLS 采用 **Strang 分裂（非线性 $`U(1)`$ 精确相位旋转 + 线性动能对称 Verlet）**。
  - **自动 CFL 子步控制 (`suggest_explicit_substeps`)**：取最大特征值 $`\lambda_{\max} \in \{2c/\Delta x,\; 4\alpha/\Delta x^2,\; c/\Delta x\}`$，当 $`\Delta t\,\lambda_{\max} > 0.12`$ 时自动拆分子步。
- **SBP 离散能量 (`calculate_energy`)**：统一用中心 `apply_d2` 计算 $`-\Delta x \langle q, D_2 q \rangle`$，使离散变分与 ODE 动力学完全自洽。

### 3.2 `crates/sno-core/src/safno.rs`（974 行）

- **泛型浮点架构 (`SnoFloat`)**：同时支持 `f32`（训练导出与快速推演）和 `f64`（纯 Rust 单元测试数学校验）。
- **编译期精确谱折叠 (`from_free_params`)**：
  - 在 `f64` 精度下构造全部 $`L`$ 层矩阵并执行回文转置 $`W_{L-1-k} = W_k^\top`$、$`R_{L-1-k} = R_k^H`$ 及奇数中层对称化；
  - 对 `PeriodicFft` 模态 $`m=0`$（DC）与 $`m=N_x/2`$（Nyquist）按实投影规则独立累乘实部，其余模态复矩阵连乘取实部，消除由于浮点舍入引起的微小虚部残留；
  - 运行时 `forward_dirichlet_folded()` 仅做一次正交矩阵向量积 $`S_K a_{\mathrm{int}}`$、逐点乘 $`\delta\lambda`$ 与反投影加 $`\lambda_{\mathrm{hi}} a_{\mathrm{int}}`$，无任何通道升维循环；
  - `#[cfg(test)]` 保留展开版 `forward_unfolded_into()`，在每次 `cargo test --release` 时验证折叠与展开误差 $`< 10^{-12}`$。

### 3.3 `crates/sno-core/src/sno.rs`（627 行） & `dataset.rs`（216 行）

- **`SnoWorkspace<T>`**：每个线程预分配固定大小缓冲（`q, p, tmp1, tmp2, tmp3, mlp_a, mlp_b, safno_ws`），在 `3,000` 步长时推演中实现 **零堆内存分配（zero heap allocation）**。
- **`PointwiseMlp<T>`**：精确对应 PyTorch 逐点 `1x1 Conv1d` 栈，支持 `GELU`（调 `libm::erf` 与 PyTorch 精确一致）、`SiLU`、`Tanh`、`ReLU`。
- **`dataset.rs`**：使用与调度无关的样本索引哈希种子（黄金比例常数 `0x9E37_79B9_7F4A_7C15`），保证跨核数、跨平台 **逐位确定性可复现（bitwise reproducible）**。

---

## 4. Python / PyTorch 与 PyO3 桥接层 · Python & PyO3 Layer

- **`python/src/lib.rs`**：释放 Python GIL（`py.detach(...)`）执行多线程 Rust 计算，接受 C-contiguous `float32` / `float64` NumPy 数组，暴露 `RustSNOEngine` 类与 6 个顶层底层函数。
- **`python/sno_rs/models/safno.py` & `sno.py`**：
  - `_get_dst_basis()` 按 `(interior, k_modes, device, dtype)` 缓存正交 DST-I 矩阵，Apple MPS 与 CUDA 均走纯实数矩阵乘。
  - `SymplecticFNO1d.real_parameter_count()` 将复数参数计为 `2 * param.numel()`。
- **`python/sno_rs/models/baselines.py`**：无 `neuralop` 等外部重型包依赖的自包含基准集合，提供 `FNO1d(residual=True/False)`、`NonSymplecticShearFNO1d`、`CNO1d`、`GNO1d`、`DeepONet1d` 及二分宽度匹配器 `match_width_for_real_params()`。
- **`python/sno_rs/verify.py`**：提供双精度自伴性校验 `check_self_adjoint()` 与基于 `torch.func.jacrev` 的精确活跃自由度雅可比保辛校验 `check_symplecticity()`。

---

## 5. 上游 `Yeangmakara/SNO` 源码级审计与修复清单 · Upstream Audit & Fixes

基于对上游仓库 [`Yeangmakara/SNO`](https://github.com/Yeangmakara/SNO)（`sim/`, `kgd/`, `sch/`, `em/`）的逐文件核查，下表汇总了 `sno-rs` 发现并修复的全部 9 项问题：

| # | 上游源码位置 · Upstream Location | 缺陷 / 数学问题 · Issue Identified | 几何 / 实验影响 · Impact | `sno-rs` 修复实现 · Fix in `sno-rs` |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `kgd/SNO.py`, `sim/SNO.py`, `sch/SNO.py` | 对 `[0, 1]` 零边界网格直接用 `torch.fft.rfft`/`irfft` | 周期卷绕导致端点出现非零泄漏（实测 `6.50e-3`），破坏 Dirichlet 空间正交性 | 新增 `boundary="dirichlet"` 正交 DST-I，仅作用内点 `1:-1`，端点渗漏严格 `0.0` |
| **2** | `kgd/SNO.py` (`N_LAYERS=4`) | 全仓库默认偶数层 `N_LAYERS=4` | 每模态满足 $`M(m)=B^H B \succeq 0`$，只能生成半正定算子 | 默认奇数层 `sa_layers=3`（对称化中间层）+ 可选线性分支 $`\mathcal{A}_k`$，允许不定谱 |
| **3** | `kgd/SNO.py`, `sch/SNO.py` | 逐点 MLP 使用 `nn.ReLU` | 破坏论文 BCH 定理所需的 $`C^2 / C^{m+2}`$ 正则性 | 默认光滑 $`C^\infty`$ `GELU`（可选 `SiLU`/`Tanh`） |
| **4** | `kgd/SNO.py` line 66 | 提升矩阵 `P` 乘 `1/math.sqrt(IN_CHANNELS)`（即 `1`） | $`\mathbb{E}[\lVert P \rVert_2^2] = W`$，宽网络初始尺度放大 | 改为 `1 / math.sqrt(self.WIDTH)`，实测期望模方恒为 `1.007` |
| **5** | `em/data/em-wave.py` | 直接使用非正则电磁场 $`(E, B)`$ 训练正则辛算子 | $`(E, B)`$ 为非正则泊松系统，不守恒 $`\omega_0`$（解析漂移率非零） | 新增正则矢势坐标 `maxwell_canonical` $`(A, E)`$（保辛 `0.00e+00`）+ `maxwell_eb_from_ae` 恢复 $`(E, B)`$ |
| **6** | `kgd/data/data.py` lines 134, 145 | 方程右端用聚焦项 `+q + q^3`，能量却写了 `+0.5 q^2 + 0.25 q^4` | 符号矛盾导致真解能量假漂移（`5.30e-2`），且聚焦势无下界 | 统一 $`\sigma`$ 符号，默认约束型 `focusing=False`；SBP 离散能量漂移 `< 1.5e-11` |
| **7** | `kgd/data/data.py` & `em/data/em-wave.py` | `np.linspace(0, 1, 1000)` 步长 `1/999` 与模型 `dt=0.001` 混用 | 数据集与推演步长存在 0.1% 系统时间偏差 | 全仓统一显式 `dt` 传参，消除步长错位 |
| **8** | `sim/FNO.py` & `test_all_trained_model.py` | 参数统计未将 `cfloat` 按 2 个实自由度计算；基线缺少 `dt` 残差跳跃 | 不公平对比：上游 `FNO` 直接拟合 $`u_{t+\Delta t}`$（`FNO-Direct`），且复张量实参少算一倍 | 新增 `count_real_parameters()` + `Residual-FNO` 与 `NonSymplecticShearFNO1d` 受控消融 |
| **9** | Pure Python `solve_ivp` + PyTorch 循环 | 串行 SciPy 数据生成与逐层展开的 `O(LW^2 N)` PyTorch 推演 | 基准复现耗时高 | Rust `PyO3` + `rayon` + **精确谱折叠**：数据生成提速 **72×–148×**，长时推演提速 **15×–47×** |

---

### v0.2 新增深度特性 · v0.2 Additions

- **可微分精确谱折叠（`SelfAdjointLinearFNO1d(folded=True)`）**：前向与反向 autograd 梯度与展开形式误差 `< 3.2e-15`，直接加速 PyTorch 训练步；
- **时间可逆对称复合与闭式逆（`composition="strang" | "yoshida4"`）**：零额外参数实现严格时间反演对称、2 阶/4 阶分裂精度与闭式 `inverse()`；
- **`U1EquivariantSNO1d` / `RustU1SNOEngine(F64)`**：同步严格保持正则辛 2-形式与 $`U(1)`$ Noether 质量不变量（漂移 `< 1.9e-14`）；
- **Sine–Gordon 孤子 PDE、解析呼吸子与 `Yoshida6` 七级辛积分器**：支持任意 `domain_len`、6 阶收敛（实测 `6.002`）与 `1000` 步能量漂移 `2.73e-15`；
- **大网格 $`O(M \log M)`$ 奇延拓 FFT DST-I**：当 `k_modes * interior > 8192` 时自动切换，误差 `2.78e-17`；
- **多步轨迹训练（`TrainConfig.rollout_k`）与物理罚项（`energy_weight`, `mass_weight`）**：由 `generate_trajectory_dataset()` 在 Rust 中并行生成无漂移轨迹目标；
- **双精度引擎 `RustSNOEngineF64` 与折叠谱内省 `folded_spectrum()`**：消除 `f32` 量化误差，支持直接检查每个块的 $`\lambda_{\mathrm{hi}}, \lambda_m`$ 与 `uses_fast_dst`。

---

## 6. 复现命令与接口速查 · Reproduction & CLI Reference

```bash
# 1. 运行 Rust 单元测试（11/11 项：精确谱折叠、快 FFT DST-I、对称复合、U(1)、Sine-Gordon、Yoshida6）
cargo test -p sno-core --release

# 2. 运行全部 90 项 Python 测试
pytest -q

# 3. 运行 40 项独立数学与物理第一性原理核验（需输出 ALL PASS (40/40)）
python scripts/verify_math.py

# 4. 运行 v0.2 受控实验与基准并重新生成图 5–6
python benchmarks/run_v2_experiments.py
python scripts/generate_v2_figures.py

# 5. 内置 CLI 快捷工具
sno-rs verify --boundary dirichlet --sa-layers 3 --composition strang --folded
sno-rs benchmark --samples 2000 --steps 1000 --composition strang
```
