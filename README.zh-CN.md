<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="sno-rs">

<h1>sno-rs · 辛神经算子加速与理论强化引擎</h1>

<p><b>面向无穷维哈密顿偏微分方程（PDE）的保结构神经算子库</b><br>
正交 Dirichlet DST-I · 奇数层不定谱 SAFNO · 精确谱折叠（Exact Spectral Folding）· Rust（PyO3 + Rayon）双引擎</p>

<p>
  <a href="https://arxiv.org/abs/2605.15881"><img alt="arXiv 2605.15881" src="https://img.shields.io/badge/arXiv-2605.15881-b31b1b?style=flat-square"></a>
  <img alt="Rust 1.80+ PyO3" src="https://img.shields.io/badge/Rust-1.80%2B%20%C2%B7%20PyO3-1b5e91?style=flat-square">
  <img alt="Python 3.10+ PyTorch" src="https://img.shields.io/badge/Python-3.10%2B%20%C2%B7%20PyTorch-2a47a8?style=flat-square">
  <a href="https://github.com/FelixJiashengFu/sno-rs/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/FelixJiashengFu/sno-rs/actions/workflows/ci.yml/badge.svg"></a>
  <a href="scripts/verify_math.py"><img alt="数学核验 40 项通过" src="https://img.shields.io/badge/%E6%95%B0%E5%AD%A6%E6%A0%B8%E9%AA%8C-40%20%2F%2040-0f7466?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/license-MIT-3c7a1e?style=flat-square"></a>
</p>

<p><a href="README.md">English</a> · <b>简体中文</b></p>

<p>
  <a href="#一分钟概览">项目概览</a> ·
  <a href="#1-无穷维正则辛几何">辛几何原理</a> ·
  <a href="#2-四大物理哈密顿-pde-系统">物理 PDE</a> ·
  <a href="#3-交替辛剪切流与显式生成泛函">生成泛函</a> ·
  <a href="#4-奇数层不定谱与正交-dirichlet-dst-i">DST-I 与不定谱</a> ·
  <a href="#5-精确谱折叠定理零近似降维">精确谱折叠</a> ·
  <a href="#7-受控消融与-rust-实测基准">实验与加速</a> ·
  <a href="#8-安装与快速开始">快速开始</a>
</p>

<a href="docs/MATH_AND_PHYSICS.md"><img src="docs/assets/hero-showcase.zh.svg" width="880" alt="sno-rs 全景概览：Klein-Gordon 1000 步哈密顿能量漂移、Dirichlet DST-I 严格零端点波形、Rust 精确谱折叠加速比与机器精度核验指标"></a>

<p><sub>上图全部曲线、加速比柱条及精度指标均直接由 <a href="benchmarks/results.json"><code>benchmarks/results.json</code></a> 与实时双精度校验脚本（<a href="scripts/verify_math.py"><code>scripts/verify_math.py</code></a>）计算绘制。</sub></p>

</div>

---

## 一分钟概览

`sno-rs` 是基于 Yeang、Tanaka、Matsubara 与 Yaguchi 论文 *Symplectic Neural Operators for Learning Infinite Dimensional Hamiltonian Systems*（[arXiv:2605.15881](https://arxiv.org/abs/2605.15881), 2026；原始原型仓库 [`Yeangmakara/SNO`](https://github.com/Yeangmakara/SNO)）深度重构的**数学严谨化与 Rust 高性能加速版**辛神经算子库。在全面修复原代码库边界渗漏、偶数层谱受限、能量符号矛盾、麦克斯韦非正则错配及消融基线缺失的同时，借助编译期**精确谱折叠**将 PyTorch 模型无损编译为零内存分配的多线程 Rust 推理引擎（`sno_rs._core`）。

<table>
  <tr>
    <td align="center" width="25%"><h3>&lt; 6.7 × 10⁻¹⁶</h3><sub>雅可比保辛误差<br><code>||DΦᵀ J DΦ − J||∞</code> 与 <code>det = 1</code></sub></td>
    <td align="center" width="25%"><h3>&lt; 8.9 × 10⁻¹⁶</h3><sub>精确谱折叠误差<br>零近似等价塌缩（<code>f64</code>）</sub></td>
    <td align="center" width="25%"><h3>72× – 148×</h3><sub>并行 PDE 数据集生成<br>Rust RK45 / Yoshida4 vs SciPy</sub></td>
    <td align="center" width="25%"><h3>15× – 47×</h3><sub>3,000 步推演加速（2.3M）<br>vs PyTorch CPU 与 Apple MPS</sub></td>
  </tr>
</table>

> **配套技术专著**
> - **第一性原理数学与物理推导（全 9 章）**：[`docs/MATH_AND_PHYSICS.md`](docs/MATH_AND_PHYSICS.md) —— 从拉格朗日/勒让德变分、Noether 荷、Maxwell 非正则证明与 Weyl 规范恢复，到生成泛函原函数、奇数层不定谱定理、DST-I 对角化、精确谱折叠、BCH 后向误差分析与 Yoshida-4 权重推导。
> - **系统架构与上游代码逐行审计**：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) —— 端到端张量流、零分配内存布局及对 `Yeangmakara/SNO` 9 项缺陷的源码级对比。

### 相比原版 `Yeangmakara/SNO` 的核心升级

| 维度 | 原版原型 (`Yeangmakara/SNO`) | `sno-rs` 升级方案 | 实测验证结果 |
| :--- | :--- | :--- | :--- |
| **Dirichlet 边界** | 对 `[0, 1]` 零边界网格套用周期 `rfft`/`irfft`（且端点重复） | **正交 Type-I 离散正弦变换（DST-I）**仅作用内点 `1:-1`，纯实数矩阵运算原生兼容 Apple MPS / CUDA / CPU | 边界渗漏 `6.50e-3` → **`0.0`** |
| **SAFNO 谱覆盖** | 全仓默认偶数 `N_LAYERS=4`，导致 $`G \succeq 0`$（半正定陷阱） | **默认奇数层 `sa_layers=3`（对称化中间层）+ 可选线性分支 $`\mathcal{A}_k`$**，支持任意正负号不定谱 | 特征值自由跨越正负实轴 |
| **光滑性与初始化** | `kgd/` 与 `sch/` 用 `ReLU`，破坏 BCH $`C^2/C^{m+2}`$ 假设；`P` 未按宽度缩放 | 默认光滑 $`C^\infty`$ **`GELU`/`SiLU`/`Tanh`** + 保方差 $`1/\sqrt{W}`$ 提升矩阵初始化 | $`\mathbb{E}[\lVert P\rVert_2^2] = 1.007`$ |
| **物理与正则坐标** | 1D Maxwell $`(E,B)`$ 属非正则泊松系统；`kgd/` 右端项与能量函数符号矛盾 | 新增**正则 Maxwell $`(A, E)`$**（可二阶恢复 $`(E, B=cA_x)`$）；符号一致的**约束型 KG** 默认值 | $`\omega_0`$ 漂移 `0.00e+00`；KG `< 1e-11` |
| **步长与参数公平性** | `1/999` 与 `0.001` 步长混用；`numel()` 将复参数少算一半 | 全局统一**显式 `dt`** + `count_real_parameters()` 将 `cfloat` 记为 `2 * numel` | 消融自由度严格对齐 |
| **受控消融基线** | 上游 `FNO` 无残差跳跃，对比失真 | 自包含 **`Residual-FNO`（`u + dt * FNO(u)`）** 与 **`NonSymplecticShearFNO1d`** | 揭示非线性 KG 上 `1530%` 爆炸 |
| **Rust 双引擎加速** | 纯 Python SciPy 循环 + 逐层展开 PyTorch 推演 | **多线程 Rust 辛积分数据集引擎** + **精确谱折叠（零分配）**并行推理引擎 | 数据 `72×–148×`、推演 `15×–47×` |

---

## 1. 无穷维正则辛几何

取一维空间域 $`\Omega \subset \mathbb{R}`$（Dirichlet 为闭区间 $`[0, 1]`$，周期边界为圆环 $`\mathbb{R}/\mathbb{Z}`$）。在实 Hilbert 相空间 $`\mathcal{P} = \mathcal{Q}\times\mathcal{Q}^* \subseteq L^2(\Omega)\times L^2(\Omega)`$ 中，状态写作正则共轭对 $`u = (q, p)^\top`$。定义**强正则辛 2-形式** $`\omega_0`$ 与斜对称泊松算子 $`\mathcal{J}`$：

```math
\omega_0(u_1, u_2)
= \int_{\Omega} \big(q_1 p_2 - p_1 q_2\big)\,dx
= \langle u_1, \mathcal{J} u_2 \rangle_{L^2},
\qquad
\mathcal{J} = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}.
```

任意光滑哈密顿泛函 $`\mathcal{H}[q, p]`$ 通过 Fréchet 变分导数给出方程 $`\partial_t u = \mathcal{J}\,\frac{\delta\mathcal{H}}{\delta u}`$，即 $`q_t = \frac{\delta\mathcal{H}}{\delta p}`$、$`p_t = -\frac{\delta\mathcal{H}}{\delta q}`$。沿解轨成立两条核心几何守恒律：
1. **能量严格守恒**：$`\frac{d}{dt}\mathcal{H}[u(t)] = \langle \frac{\delta\mathcal{H}}{\delta u}, \mathcal{J}\frac{\delta\mathcal{H}}{\delta u}\rangle = 0`$；
2. **Poincaré 保辛性与 Liouville 保体积定理**：因为 Hessian 算子 $`\mathbf{S}(t) = \operatorname{Hess}\mathcal{H}(u(t))`$ 自伴，切映射 $`\eta_i(t) = D\Phi_t(u)\xi_i`$ 满足：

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

## 2. 四大物理哈密顿 PDE 系统

[`crates/sno-core/src/pde.rs`](crates/sno-core/src/pde.rs) 所支持的四类物理 PDE 全部由拉格朗日作用量 $`\mathcal{L}[q, q_t]`$ 经 Legendre 变换 $`\mathcal{H} = \int p\,q_t\,dx - \mathcal{L}`$ 导出，其离散能量全部采用与三点中心差分 $`D_2`$ 严格满足**离散分部积分（SBP）**的形式 $`-\Delta x \langle q, D_2 q\rangle = \Delta x\sum \lvert \nabla_+ q\rvert^2`$：

| 物理系统 | 控制方程 | 正则哈密顿泛函 $`\mathcal{H}[q, p]`$ | 守恒量与正则坐标 |
| :--- | :--- | :--- | :--- |
| **线性波动方程** (`wave`) | $`q_t = p,\;\; p_t = c^2 q_{xx}`$ | $`\frac{1}{2}\int \big(p^2 + c^2 q_x^2\big)\,dx`$ | 无色散关系 $`\omega = \pm c\lvert k\rvert`$，守恒 $`\mathcal{H}, \omega_0`$ |
| **Klein–Gordon** (`klein_gordon`) | $`q_t = p,\;\; p_t = c^2 q_{xx} - \sigma(m^2 q + \lambda q^3)`$ | $`\int \big[\frac{1}{2}p^2 + \frac{c^2}{2}q_x^2 + \sigma(\frac{m^2}{2}q^2 + \frac{\lambda}{4}q^4)\big]\,dx`$ | 约束型 $`\sigma=+1`$ 有界能量阱；聚焦型 $`\sigma=-1`$ |
| **立方薛定谔** (`schrodinger`) | $`i\psi_t = -\alpha \psi_{xx} + \lambda \lvert\psi\rvert^2\psi,\; \psi=q+ip`$ | $`\int \big[\frac{\alpha}{2}(q_x^2+p_x^2) + \frac{\lambda}{4}(q^2+p^2)^2\big]\,dx`$ | 能量 $`\mathcal{H}`$ 与 $`U(1)`$ Noether 质量 $`\int(q^2+p^2)\,dx`$ |
| **正则麦克斯韦** (`maxwell_canonical`) | $`A_t = E,\;\; E_t = c^2 A_{xx},\;\; B = c A_x`$ | $`\frac{1}{2}\int \big(E^2 + c^2 A_x^2\big)\,dx`$ | Weyl 规范 $`(A, E)`$ 严格恢复正则辛结构 $`\omega_0`$ |

### 证明：为何麦克斯韦 $`(E, B)`$ 非正则而 $`(A, E)`$ 正则？

物理电磁场方程 $`\partial_t E = c\,\partial_x B,\; \partial_t B = c\,\partial_x E`$ 对应的能量泛函 $`\mathcal{H}_{\mathrm{EM}} = \frac{c}{2}\int(E^2 + B^2)\,dx`$ 需要含微分算子的泊松张量 $`\mathcal{J}_{\mathrm{EM}} = \begin{pmatrix} 0 & \partial_x \\ \partial_x & 0 \end{pmatrix} \neq \mathcal{J}`$。直接求正则辛形式 $`\omega_0`$ 沿 $`(E, B)`$ 流的时间导数可知其**不守恒**：

```math
\frac{d}{dt}\,\omega_0\big((E_1, B_1), (E_2, B_2)\big)
= 2c \int_{\Omega}\big(E_1 E_{2,x} + B_{1,x} B_2\big)\,dx \;\not\equiv\; 0.
```

[`scripts/verify_math.py`](scripts/verify_math.py) 第 25 项实测上述解析导数（`-0.01358`）与有限差分吻合至 `8.34e-7`。引入 **Weyl（时间）规范** $`\phi=0,\; B=cA_x,\; E=A_t`$ 即可在 $`(A, E)`$ 坐标下精确保辛（漂移 `0.00e+00`），并通过 `maxwell_eb_from_ae()` 在内部与端点同时保持二阶精度恢复 $`(E, B)`$。

<p align="center">
  <img src="docs/figures/fig1_pde_physics_gallery.png" width="96%" alt="图 1：四大物理哈密顿偏微分方程 1000 步 Rust Yoshida4 数值模拟与不变量守恒验证">
</p>

> **图 1**：Rust `Yoshida4` 1,000 步模拟（$`N_x=100, \Delta t=0.001`$）与机器精度守恒验证：**（a）** 线性波（$`\lvert\Delta H/H_0\rvert < 10^{-10}`$）、**（b）** 约束型非线性 Klein–Gordon（$`< 10^{-11}`$）、**（c）** 立方 NLS 同时守恒能量与 $`U(1)`$ 质量（$`< 10^{-10}`$）、**（d）** 正则麦克斯韦 $`(A, E)`$ 严格保辛 `0.00e+00` 而非正则 `MaxwellEB` 破坏 $`\omega_0`$。

---

## 3. 交替辛剪切流与显式生成泛函

<p align="center">
  <img src="docs/assets/architecture-folding.svg" width="96%" alt="交替辛剪切流与编译期精确谱折叠原理图">
</p>

`SymplecticFNO1d` 由 $`B`$ 个交替更新 $`q`$ 或 $`p`$ 的辛剪切块复合而成 $`\Phi_{\mathrm{SNO}} = \Phi_{B-1} \circ \cdots \circ \Phi_0`$：

```math
\Phi_k^{(q)}(q, p) = \big(q + \Delta t\,\Delta_k(p),\; p\big),
\qquad
\Phi_k^{(p)}(q, p) = \big(q,\; p + \Delta t\,\Delta_k(q)\big),
```

```math
\Delta_k(v) := \mathcal{G}_k\big(\sigma_k(\mathcal{G}_k v)\big) + \mathcal{A}_k v,
```

其中 $`\mathcal{G}_k, \mathcal{A}_k`$ 为自伴 `SelfAdjointLinearFNO1d` 算子，$`\sigma_k`$ 为逐点标量 MLP。取原函数 $`\Sigma_k(s) := \int_0^s \sigma_k(\tau)\,d\tau`$，立即得到单块的**显式生成泛函（Generating Functional）**：

```math
F_k[v] = \int_{\Omega} \Sigma_k\big((\mathcal{G}_k v)(x)\big)\,dx + \frac{1}{2}\langle v, \mathcal{A}_k v \rangle_{L^2}
\;\implies\;
\nabla_v F_k[v] = \mathcal{G}_k^*\sigma_k(\mathcal{G}_k v) + \mathcal{A}_k v = \Delta_k(v).
```

其二阶变分 Hessian $`H_k(v) = D\Delta_k(v) = \mathcal{G}_k\,\operatorname{diag}(\sigma_k'(\mathcal{G}_k v))\,\mathcal{G}_k + \mathcal{A}_k`$ 天然对称，于是单块 Jacobian 恒满足规范辛条件：

```math
(D\Phi_k^{(q)})^\top J\,(D\Phi_k^{(q)})
= \begin{pmatrix} 0 & I \\ -I & \Delta t\,(H_k^\top - H_k) \end{pmatrix}
= J
\;\Longleftrightarrow\;
H_k^\top = H_k.
```

由辛群封闭性，整条网络必保辛且满足 Liouville 保体积定理 $`\det D\Phi_{\mathrm{SNO}} \equiv +1`$。采用 $`C^\infty`$ 光滑激活 **`GELU` / `SiLU` / `Tanh`** 替代原版 `ReLU`，全面满足 BCH 后向误差理论对 $`C^{m+2}`$ 正则性的要求，确保长时轨迹紧贴修正哈密顿能量面 $`\widetilde{\mathcal{H}}_{\Delta t}`$。

---

## 4. 奇数层不定谱与正交 Dirichlet DST-I

### 偶数层半正定（PSD）陷阱 vs 奇数层不定谱

在回文对称配对 $`W_{L-1-k} = W_k^\top`$、$`R_{L-1-k}(m) = R_k(m)^H`$ 的 $`L`$ 层 SAFNO 中，记 $`A_k(m) = W_k + R_k(m)`$：
- **偶数层 $`L = 2r`$**（原版 `N_LAYERS=4`）：令 $`B(m) = A_{r-1}(m)\cdots A_0(m)`$，传递矩阵强制分解为 $`M_{\mathrm{even}}(m) = B(m)^H B(m) \succeq 0`$，导致特征值只能非负 $`\lambda_m = \lVert B(m)P\rVert_2^2 \ge 0`$；
- **奇数层 $`L = 2r+1`$**（`sno-rs` 默认 `sa_layers=3`）：显式对称化中间层 $`A_r(m) = \frac{1}{2}(\widetilde{A}_r + \widetilde{A}_r^H)`$，从而 $`\lambda_m = (B(m)P)^H A_r(m)(B(m)P) \in \mathbb{R}`$ 可自由取正负实特征值。

### 正交 Type-I DST 与离散拉普拉斯精确对角化

在含 $`M = N_x - 2`$ 个内点的 Dirichlet 网格（$`h = \frac{1}{M+1}`$）上，Type-I 离散正弦变换矩阵 $`S_{m,j} = \sqrt{\frac{2}{M+1}}\sin\!\left(\frac{\pi m j}{M+1}\right)`$ 满足**对称正交对合性**（$`S^\top = S,\; S^2 = I_M`$），且**精确对角化**三点 Dirichlet 拉普拉斯矩阵 $`D_2`$：

```math
S D_2 S = \operatorname{diag}(\mu_1, \dots, \mu_M),
\qquad
\mu_m = -\frac{4}{h^2}\sin^2\!\left(\frac{\pi m}{2(M+1)}\right) < 0.
```

该路径仅作用于内部点 `1:-1`，彻底消除端点渗漏，且全程纯实数矩阵运算，原生支持 Apple MPS、CUDA 与 CPU。

<p align="center">
  <img src="docs/figures/fig2_dst_vs_fft_and_spectrum.png" width="96%" alt="图 2：Dirichlet 零渗漏 vs FFT 边界泄漏、偶数层 PSD 陷阱 vs 奇数层不定谱、DST-I 精确对角化 D2">
</p>

> **图 2**：**（a）** `SAFNO-DST` 端点严格为零而周期 `SAFNO-FFT` 泄漏 `6.50e-3`；**（b）** 偶数 `L=4` 特征值全部锁在非负半轴，奇数 `L=3` 跨越正负实轴；**（c）** 数值对角化 $`S D_2 S^\top`$ 与解析特征值公式吻合至 `< 1.7e-11`。

---

## 5. 精确谱折叠定理（零近似降维）

因为 `SelfAdjointLinearFNO1d` 设定 `in_channels = 1`，通道混合矩阵 $`W_k \in \mathbb{R}^{W \times W}`$ 与空间谱变换 $`\mathcal{F} \in \{\text{DST-I}, \text{rFFT}\}`$ 严格**可交换**。把 $`\mathcal{F}`$ 交换穿过全部 $`L`$ 层，即可在 `to_rust_engine()` 编译期用 `float64` 将多层多通道网络无损折叠为仅 $`K+1`$ 个实数标量乘子（[`crates/sno-core/src/safno.rs`](crates/sno-core/src/safno.rs#L348-L429)）：

```math
\lambda_{\mathrm{hi}} = P^\top \big(W_{L-1}\cdots W_0\big) P,
\qquad
\lambda_m = \operatorname{Re}\!\Big(P^\top \big(W_{L-1}+R_{L-1}(m)\big)\cdots\big(W_0+R_0(m)\big) P\Big),
```

其中周期模式下零频（$`m=0`$）与 Nyquist（$`m=N_x/2`$）逐层取实部以精确匹配 `torch.fft.irfft`。令 $`\delta\lambda_m = \lambda_m - \lambda_{\mathrm{hi}}`$，运行时只需单次谱变换即可完成推理，消除 **>99%** 的乘法运算且保持 **零近似**（`float64` 实测误差 `< 8.9e-16`）：

```math
\mathcal{G}(a) = \lambda_{\mathrm{hi}}\,a + \mathcal{F}^{-1}\!\big(\operatorname{diag}(\delta\lambda)\,\mathcal{F}(a)\big).
```

---

## 6. 四阶辛真值积分器：Yoshida-4

为了避免传统 RK4/RK45 的数值耗散污染真值轨迹，Rust 物理引擎实现了对称 2 阶 Verlet 的**4 阶 Yoshida 辛组合** $`\Psi_4(h) = \Psi_2(w_1 h)\circ\Psi_2(w_0 h)\circ\Psi_2(w_1 h)`$（立方 NLS 采用保 $`U(1)`$ 质量的 Strang 分裂）。由一阶相容与三阶 BCH 误差抵消方程 $`2w_1 + w_0 = 1,\; 2w_1^3 + w_0^3 = 0`$ 解得唯一闭合权重：

```math
w_1 = \frac{1}{2 - 2^{1/3}} \approx 1.3512071919596578,
\qquad
w_0 = -\frac{2^{1/3}}{2 - 2^{1/3}} \approx -1.7024143839193153.
```

步长减半加密实验（[`scripts/verify_math.py`](scripts/verify_math.py) 第 26 项）实测收敛阶为 **`2.000`**（`Verlet`）与 **`3.999`**（`Yoshida4`），1,000 步哈密顿相对漂移在所有正则 PDE 上均低于 `< 1.4e-9`。

---

## 7. 受控消融与 Rust 实测基准

以下全部数据均由 [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) 在 Apple Silicon arm64（8 核，Python 3.13.9，PyTorch 2.12.1，Rust 1.100.0）实测并记录于 [`benchmarks/results.json`](benchmarks/results.json)。

### 7.1 实数参数对齐的受控消融（`N = 2,000`，15 epochs，10 组随机初值）

<p align="center">
  <img src="docs/figures/fig3_ablation_rollout_energy.png" width="96%" alt="图 3：波动方程与约束型 Klein-Gordon 上的受控消融 L2 轨迹误差与哈密顿能量漂移对比">
</p>

| PDE | 模型 | 实数参数 | Test MSE | 第 100 步 $`L^2`$ | 第 1000 步 $`L^2`$ | 第 1000 步相对能量误差 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **波动方程** (`c=0.05`) | `SNO-DST (ours)` | 42,087 | `1.242e-07` | `1.849e-01` | `7.355e-01` | `4.073e-02` |
| | `SNO-FFT (upstream)` | 40,869 | `7.448e-08` | `1.421e-01` | `7.783e-01` | `2.256e-02` |
| | `Residual-FNO` | 42,666 | `5.759e-07` | `3.832e-01` | `2.490e+00` | `2.848e-02` |
| | `NonSymp-ShearFNO` | 39,177 | `6.639e-08` | `1.352e-01` | `5.687e-01` | `1.785e-02` |
| | `FNO-Direct (upstream)` | 42,666 | `2.533e-04` | `1.596e+01` | `4.935e+01` | `2.242e+02` |
| **Klein–Gordon** (`c=0.1`, confining) | `SNO-DST (ours)` | 42,087 | `1.885e-06` | `6.572e-01` | `1.199e+00` | `3.857e-02` |
| | `SNO-FFT (upstream)` | 40,869 | `5.742e-07` | `2.964e-01` | `1.262e+00` | **`2.633e-02`** |
| | `Residual-FNO` | 42,666 | `1.379e-06` | `6.262e-01` | `1.793e+01` | **`1.530e+01`** (1,530%) |
| | `NonSymp-ShearFNO` | 39,177 | `5.015e-07` | `3.023e-01` | `1.110e+00` | `4.268e-02` |
| | `FNO-Direct (upstream)` | 42,666 | `2.430e-04` | `8.227e+00` | `8.827e+00` | `1.288e+01` |

> **核心发现**：一旦为基线补全残差连接（`Residual-FNO`），线性波动方程上的直接发散立即可消除；但在**非线性 Klein–Gordon** 1,000 步长时推演中，`Residual-FNO` 因雅可比谱逃逸单位圆而发生 **1,530%** 的灾难性发散，而保辛算子仍将能量稳稳锁在 **2.6%–3.9%** 的有界振荡区间内。

### 7.2 Rust 并行加速与机器精度核验梯

<p align="center">
  <img src="docs/figures/fig4_rust_benchmarks_and_parity.png" width="96%" alt="图 4：Rust 并行数据集生成、3000 步 2.3M 参数推演加速与机器精度不变量核验阶梯">
</p>

#### 并行 PDE 数据集生成（`N = 5,000`, `nx = 100`, `dt = 0.001`）

| PDE | SciPy `solve_ivp(RK45)` | Rust `RK45` (`rayon`) | 加速比 | Rust `Yoshida4` (`rayon`) | 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **波动方程** (`c=0.05`) | 0.769 s | 0.0074 s | **104.6×** | 0.0052 s | **147.8×** |
| **Klein–Gordon** (`c=0.1`) | 0.606 s | 0.0084 s | **72.4×** | 0.0054 s | **112.9×** |

#### 3,000 步自回归推演（`~2.3M` 实数参数, `nx = 100`, `n_blocks = 3`）

| 模型配置 | 实数参数 | Rust (`B=10` / `B=1`) | Torch CPU (`B=10` / `B=1`) | Torch MPS (`B=10`) | 相对 CPU 加速 (`B=10` / `B=1`) | 相对 MPS 加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dirichlet DST** (`L=3, w=108`) | 2,313,255 | **2.265 s** / **0.866 s** | 52.880 s / 30.438 s | 34.192 s | **23.35×** / **35.17×** | **15.10×** |
| **Periodic FFT** (`L=4, w=76`) | 2,256,327 | **2.481 s** / **0.913 s** | 83.635 s / 42.723 s | 43.045 s | **33.71×** / **46.78×** | **17.35×** |

### 7.3 v0.2 深度强化：可微谱折叠训练、对称复合、$`U(1)`$-SNO、Sine–Gordon 与零样本超分辨

以下 v0.2 实测数据均由 [`benchmarks/run_v2_experiments.py`](benchmarks/run_v2_experiments.py) 记录于 [`benchmarks/results_v2.json`](benchmarks/results_v2.json)（Windows x86_64 CPU，Python 3.12.16，PyTorch 2.16.0+cpu，Rust 1.100.1）。第 7.1–7.2 节历史 Apple Silicon 数据原样保留于 [`benchmarks/results.json`](benchmarks/results.json)。

<p align="center">
  <img src="docs/figures/fig5_folding_and_compositions.png" width="96%" alt="图 5：可微精确谱折叠训练加速、对称复合收敛阶与零样本超分辨迁移">
</p>

- **可微分精确谱折叠（零近似，`fwd=6.7e-16, grad=2.7e-15`）**：在 `nx=100, B=128, modes=24, L=3` 下，完整 `fwd + bwd + AdamW` 训练步加速比为 **3.22×**（`W=16`）、**3.82×**（`W=32`）、**5.32×**（`W=48`）。
- **时间可逆对称复合（零额外参数）**：实测算子分裂阶精确吻合 **`[1.01, 1.00, 1.00]`**（`sequential`，`rev=4.15e-5`）、**`[2.00, 2.00, 2.00]`**（`strang`，`rev=1.39e-17`）与 **`[4.00, 4.00, 4.00]`**（`yoshida4`，`rev=2.78e-17`）。
- **零样本超分辨迁移**：仅在 `nx=64` 上训练的 Sine–Gordon `SNO-DST (strang)` 直接迁移至 `nx=64, 100, 128, 200`，归一化误差 `L²/√nx@500` 仅从 `0.0731` 变至 `0.0737`（跨 3.1 倍网格加密变动 **< 0.9%**）。
- **双精度 `RustSNOEngineF64` 与快速 FFT DST-I**：1,000 步推演（`B=10, 814,659 参数`）下，`Rust f32`（**0.183 s**）较展开 PyTorch（`8.313 s`）快 **45.5×**、较折叠 PyTorch（`3.462 s`）快 **19.0×**，而双精度 `Rust f64`（**0.197 s**）仅慢 **7.7%**；预热稳态 5,000 样本数据生成（`wave` / `klein_gordon` / `sine_gordon`）相对 SciPy 提速 **184×–306×**。

<p align="center">
  <img src="docs/figures/fig6_u1_nls_and_sine_gordon.png" width="96%" alt="图 6：立方 NLS U(1) 质量守恒、Sine-Gordon 多步消融、解析呼吸子孤子与 Yoshida-6 阶梯">
</p>

#### 立方 NLS（`~14.5k` 实数参数，1,000 步推演，同时评测能量与 $`U(1)`$ 质量）

| 模型 | 实数参数 | Test MSE | 第 1000 步 $`L^2`$ | 第 1000 步 $`\lvert\Delta H/H_0\rvert`$ | 第 1000 步 $`\lvert\Delta M/M_0\rvert`$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`U1-SNO (ours)`** | 14,566 | **`3.899e-10`** | **`1.438e-01`** | **`1.078e-03`** | **`2.340e-04`** |
| `SNO-FFT (strang)` | 14,566 | `3.369e-09` | `3.300e-01` | `2.466e-03` | `1.639e-02` |
| `NonSymp-Shear` | 15,650 | `5.884e-07` | `6.452e-01` | `1.344e-02` | `3.762e-02` |
| `Residual-FNO` | 13,839 | `7.370e-08` | `9.636e-01` | `3.873e-01` | `5.031e-02` |

#### Sine–Gordon（`~22k` 实数参数，7 模型对比，多步 `k=4` 与哈密顿罚项）

| 模型 | 实数参数 | 第 1000 步 $`L^2`$ | 第 1000 步 $`\lvert\Delta H/H_0\rvert`$ |
| :--- | :---: | :---: | :---: |
| **`SNO-DST (strang, k=1)`** | 22,053 | **`5.776e-01`** | `8.830e-03` |
| **`SNO-DST (strang, k=4+H)`** | 22,053 | `6.958e-01` | **`3.346e-03`** |
| `SNO-DST (strang, k=4)` | 22,053 | `7.106e-01` | `9.291e-03` |
| `SNO-DST (seq, k=1)` | 22,053 | `7.028e-01` | `6.420e-03` |
| `Residual-FNO` | 21,666 | `2.267e+00` | `3.892e-01` |
| `CNO-Residual` | 20,927 | `6.246e+00` | `1.290e+00` |
| `DeepONet-Residual` | 22,271 | `4.451e+00` | `1.005e-02` |

---

## 8. 安装与快速开始

需要 Rust 工具链（`rustc >= 1.80`, `cargo`）、Python `>= 3.10`、`numpy`、`torch` 与 `maturin >= 1.7`：

```bash
git clone https://github.com/FelixJiashengFu/sno-rs.git
cd sno-rs
pip install "maturin>=1.7,<2" numpy torch scipy matplotlib pytest
maturin develop --release
```

### Python 极简示例

```python
import sno_rs
from sno_rs import PdeConfig, SymplecticFNO1d, check_self_adjoint, check_symplecticity

# 1. Rust + Rayon 并行生成 5,000 组 4 阶辛 Yoshida4 训练样本
pde = PdeConfig.klein_gordon(
    c=0.1, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4"
)
inputs, targets = sno_rs.generate_dataset(pde, num_samples=5000, nx=100, dt=0.001, seed=42)

# 2. 构建升级版 SNO（DST-I 零边界、奇数层不定谱 SAFNO、光滑 GELU、直接线性分支）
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

# 3. 机器精度校验自伴性与雅可比保辛性
print(check_self_adjoint(model.fnos[0], nx=24, boundary="dirichlet"))
print(check_symplecticity(model, nx=16, boundary="dirichlet"))

# 4. PyTorch 训练后，编译为零分配 Rust 推理引擎执行 3,000 步长时推演
engine = model.to_rust_engine(nx=100)
traj = engine.rollout(inputs[:10], steps=3000, record_steps=[0, 1000, 2000, 3000])
```

### CLI 与全套验证命令

```bash
sno-rs verify --boundary dirichlet --sa-layers 3 --composition strang --folded
sno-rs benchmark --samples 2000 --steps 1000 --composition strang

cargo test -p sno-core --release      # 11/11 Rust 核心单元测试（精确谱折叠、快 FFT DST-I、对称复合、U(1)、SG、Yoshida6）
pytest -q                             # 90/90 Python 集成测试（SciPy 对齐、可微折叠、f32/f64 对齐、U(1)、SG）
python scripts/verify_math.py         # 40/40 数学与物理定理第一性原理独立核验
```

---

## 9. 仓库结构、引用与许可

```
sno-rs/
├── crates/sno-core/src/        # 纯 Rust PDE 积分器 (Yoshida4/RK45)、DST-I/FFT 精确谱折叠与零分配并行引擎
├── python/
│   ├── src/lib.rs              # PyO3 ABI3 绑定与 RustSNOEngine
│   └── sno_rs/                 # PyTorch SymplecticFNO1d、DST-I SAFNO、受控消融基线、训练与诊断工具
├── benchmarks/                 # 基准脚本与实测 results.json
├── docs/
│   ├── MATH_AND_PHYSICS.md     # 9 章完整第一性原理数学与物理推导专著
│   ├── ARCHITECTURE.md         # 系统架构、内存布局与 Yeangmakara/SNO 上游逐行审计
│   ├── assets/                 # 矢量 Logo、数据驱动 Hero Showcase 与架构流图
│   └── figures/                # 300 DPI 高清科研出版图
├── scripts/
│   ├── verify_math.py          # 27 项可执行数学与物理定理数值核验
│   ├── generate_figures.py     # 由 results.json 与实时模拟重绘全部 SVG 与 PNG 配图
│   └── check_math.mjs          # MathJax 公式解析、宽度限制 (<= 95ex) 与相对链接检查器
└── tests/                      # 46 项 pytest 测试（数学性质、PDE 求解器、Rust 对齐）
```

### 引用格式

如果本仓库对你的研究或工程有所帮助，请同时引用 SNO 原始论文与 `sno-rs`：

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

### 许可协议

采用 MIT 许可证（[`LICENSE`](LICENSE)），保留对上游 [`Yeangmakara/SNO`](https://github.com/Yeangmakara/SNO)（[arXiv:2605.15881](https://arxiv.org/abs/2605.15881)）的署名致谢。
