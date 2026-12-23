# 数学与物理推导专著 · Mathematical & Physical Derivations (`sno-rs`)

> **中文摘要**：本专著给出 `sno-rs` 所实现的无穷维哈密顿偏微分方程（PDE）、正则辛几何、自伴谱算子、Dirichlet 正交离散正弦变换（DST-I）、**精确谱折叠（Exact Spectral Folding）**、后向误差分析（BCH）与 4 阶辛积分器（Yoshida-4）的完整第一性原理推导。文中每条定理、守恒律与误差估计均由 [`scripts/verify_math.py`](../scripts/verify_math.py) 在双精度（`float64`）与 Rust 单元测试中逐项数值核验。
>
> **English Summary**: This monograph presents the complete first-principles mathematical and physical derivations behind `sno-rs`, covering infinite-dimensional Hamiltonian mechanics, canonical symplectic geometry, self-adjoint spectral operators, orthonormal Type-I Discrete Sine Transform (DST-I), **Exact Spectral Folding**, Baker–Campbell–Hausdorff (BCH) backward error analysis, and 4th-order symplectic integration (`Yoshida4`). Every theorem and conservation law is independently verified by [`scripts/verify_math.py`](../scripts/verify_math.py) and the Rust test suite.

**Language Navigation · 阅读导航**: [README (EN)](../README.md) · [简体中文 README](../README.zh-CN.md) · [Architecture & Upstream Audit](ARCHITECTURE.md)

---

## 目录 · Contents

1. [无穷维哈密顿力学与正则辛几何 · Infinite-Dimensional Hamiltonian Mechanics & Symplectic Geometry](#1-无穷维哈密顿力学与正则辛几何--infinite-dimensional-hamiltonian-mechanics--symplectic-geometry)
2. [四大物理 PDE 系统的完整推导与离散哈密顿守恒 · Physical Derivations of the Four 1D Hamiltonian PDEs](#2-四大物理-pde-系统的完整推导与离散哈密顿守恒--physical-derivations-of-the-four-1d-hamiltonian-pdes)
   - [2.1 一维线性波动方程 · 1D Linear Wave](#21-一维线性波动方程--1d-linear-wave)
   - [2.2 相对论非线性 Klein–Gordon 方程 · Nonlinear Klein–Gordon (Confining vs Focusing)](#22-相对论非线性-kleingordon-方程--nonlinear-kleingordon-confining-vs-focusing)
   - [2.3 立方非线性薛定谔方程与 U(1) Noether 荷 · Cubic NLS & U(1) Mass Conservation](#23-立方非线性薛定谔方程与-u1-noether-荷--cubic-nls--u1-mass-conservation)
   - [2.4 麦克斯韦方程组：(E, B) 非正则证明与 (A, E) Weyl 规范正则恢复 · Maxwell (E,B) vs Canonical (A,E)](#24-麦克斯韦方程组e-b-非正则证明与-a-e-weyl-规范正则恢复--maxwell-eb-vs-canonical-ae)
   - [2.5 正弦–戈登孤子 PDE 与呼吸子解析解 · Sine–Gordon Soliton PDE & Breather Solution](#25-正弦戈登孤子-pde-与呼吸子解析解--sinegordon-soliton-pde--breather-solution)
3. [辛神经算子架构与显式生成泛函证明 · Symplectic Neural Operators & Generating Functionals](#3-辛神经算子架构与显式生成泛函证明--symplectic-neural-operators--generating-functionals)
   - [3.4 时间可逆对称复合（Strang / Yoshida-4）与闭式精确逆 · Time-Reversible Compositions & Exact Inverse](#34-时间可逆对称复合strang--yoshida-4与闭式精确逆--time-reversible-compositions--exact-inverse)
   - [3.5 辛特征值成对定理 · Symplectic Eigenvalue Pairing Theorem](#35-辛特征值成对定理--symplectic-eigenvalue-pairing-theorem)
4. [自伴线性神经算子（SAFNO）与谱不确定性定理 · SAFNO & Indefinite Spectrum Theorem](#4-自伴线性神经算子safno与谱不确定性定理--safno--indefinite-spectrum-theorem)
5. [Dirichlet 边界条件与正交 DST-I 理论 · Dirichlet BCs & Orthonormal Type-I DST](#5-dirichlet-边界条件与正交-dst-i-理论--dirichlet-bcs--orthonormal-type-i-dst)
6. [精确谱折叠定理（零近似等价降维）· Exact Spectral Folding Theorem](#6-精确谱折叠定理零近似等价降维--exact-spectral-folding-theorem)
   - [6.4 可微分精确谱折叠（Autograd 伴随恒等式）· Differentiable Spectral Folding](#64-可微分精确谱折叠autograd-伴随恒等式--differentiable-spectral-folding)
   - [6.5 大网格 O(M log M) 奇延拓 FFT DST-I 与 U(1)-等变辛分裂算子 · Fast DST-I & U(1)-Equivariant SNO](#65-大网格-om-log-m-奇延拓-fft-dst-i-与-u1-等变辛分裂算子--fast-dst-i--u1-equivariant-sno)
7. [后向误差分析（BCH）、正则性前提与长时稳定性 · Backward Error Analysis (BCH) & Long-Time Stability](#7-后向误差分析bch正则性前提与长时稳定性--backward-error-analysis-bch--long-time-stability)
8. [高精度辛与自适应积分器推导 · Symplectic & Adaptive Ground-Truth Integrators](#8-高精度辛与自适应积分器推导--symplectic--adaptive-ground-truth-integrators)
   - [8.4 六阶 Yoshida-6 七级对称组合与李代数阶条件 · Yoshida-6 Composition](#84-六阶-yoshida-6-七级对称组合与李代数阶条件--yoshida-6-composition)
9. [定理 ↔ 代码 ↔ 数值验证对照表 · Theorem-to-Code Traceability](#9-定理--代码--数值验证对照表--theorem-to-code-traceability)

---

## 1. 无穷维哈密顿力学与正则辛几何 · Infinite-Dimensional Hamiltonian Mechanics & Symplectic Geometry

### 1.1 相空间、正则 2-形式与哈密顿 PDE · Phase Space, Canonical 2-Form & Hamilton's PDEs

考虑一维空间域 $`\Omega \subset \mathbb{R}`$（其中 Dirichlet 边界取闭区间 $`\Omega=[0,1]`$，周期边界取圆环 $`\Omega=\mathbb{R}/\mathbb{Z}`$）。在适当正则的实 Hilbert 相空间 $`\mathcal{P} = \mathcal{Q} \times \mathcal{Q}^* \subseteq L^2(\Omega)\times L^2(\Omega)`$ 上，状态向量写为正则共轭对 $`u = (q, p)^\top`$。定义**强正则辛 2-形式（canonical symplectic 2-form）** $`\omega_0`$ 与斜对称泊松算子 $`\mathcal{J}`$：

```math
\omega_0(u_1, u_2)
= \int_{\Omega} \big(q_1 p_2 - p_1 q_2\big)\,dx
= \langle u_1, \mathcal{J} u_2 \rangle_{L^2},
\qquad
\mathcal{J} = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}.
```

`\mathcal{J}` 满足斜对称性与复结构公理：$`\mathcal{J}^\top = -\mathcal{J}`$，$`\mathcal{J}^2 = -I`$，且 $`\mathcal{J}^{-1} = -\mathcal{J}`$。对任意光滑泛函 $`\mathcal{H}[q, p]`$，其 Fréchet 变分导数 $`\frac{\delta \mathcal{H}}{\delta u} = (\frac{\delta \mathcal{H}}{\delta q}, \frac{\delta \mathcal{H}}{\delta p})^\top`$ 由一阶变分唯一确定：

```math
\left.\frac{d}{d\varepsilon}\right|_{\varepsilon=0} \mathcal{H}[u + \varepsilon \delta u]
= \int_{\Omega} \left(
  \frac{\delta \mathcal{H}}{\delta q}\,\delta q
  + \frac{\delta \mathcal{H}}{\delta p}\,\delta p
\right) dx.
```

无穷维正则哈密顿方程组（Hamilton's PDEs）定义为 $`\partial_t u = \mathcal{J}\frac{\delta\mathcal{H}}{\delta u}`$，即：

```math
\frac{\partial q}{\partial t} = \frac{\delta \mathcal{H}}{\delta p},
\qquad
\frac{\partial p}{\partial t} = -\frac{\delta \mathcal{H}}{\delta q}.
```

**命题 1.1（精确能量守恒）**：若 $`\mathcal{H}`$ 不显含时间 $`t`$，沿任意光滑解 $`u(t)`$，由斜对称性立即得到：

```math
\frac{d}{dt}\mathcal{H}[u(t)]
= \left\langle \frac{\delta\mathcal{H}}{\delta u},\, \partial_t u \right\rangle
= \left\langle \frac{\delta\mathcal{H}}{\delta u},\, \mathcal{J}\frac{\delta\mathcal{H}}{\delta u} \right\rangle
= 0.
```

### 1.2 流映射保辛性（Poincaré 定理）与 Liouville 体积守恒 · Flow Symplecticity & Liouville Theorem

设 $`\Phi_t: u(0) \mapsto u(t)`$ 为哈密顿方程的解流算子，其 Fréchet 导数 $`D\Phi_t(u)`$ 满足线性化变分方程 $`\partial_t (D\Phi_t(u) \xi) = \mathcal{J}\,\operatorname{Hess}\mathcal{H}(u(t))\,(D\Phi_t(u)\xi)`$。由于二次泛函的二阶变分 Hessian 算子 $`\mathbf{S}(t) = \operatorname{Hess}\mathcal{H}(u(t))`$ 必为自伴算子（$`\mathbf{S}^\top = \mathbf{S}`$），对于任意切向量 $`\xi_1, \xi_2 \in \mathcal{P}`$，令 $`\eta_i(t) = D\Phi_t(u)\xi_i`$，计算辛形式的时间导数：

```math
\begin{aligned}
\frac{d}{dt}\,\omega_0(\eta_1(t), \eta_2(t))
&= \langle \dot{\eta}_1, \mathcal{J}\eta_2 \rangle + \langle \eta_1, \mathcal{J}\dot{\eta}_2 \rangle \\
&= \langle \mathcal{J}\mathbf{S}\eta_1, \mathcal{J}\eta_2 \rangle + \langle \eta_1, \mathcal{J}(\mathcal{J}\mathbf{S}\eta_2) \rangle \\
&= \langle \mathbf{S}\eta_1, \eta_2 \rangle - \langle \eta_1, \mathbf{S}\eta_2 \rangle
= 0,
\end{aligned}
```

其中用到了 $`\mathcal{J}^\top\mathcal{J} = I`$、$`\mathcal{J}^2 = -I`$ 与 $`\mathbf{S}^\top = \mathbf{S}`$。因此拉回辛形式严格守恒（**保辛性**）：

```math
(\Phi_t^* \omega_0)(\xi_1, \xi_2) \equiv \omega_0(D\Phi_t\,\xi_1, D\Phi_t\,\xi_2) = \omega_0(\xi_1, \xi_2),
\quad\Longleftrightarrow\quad
(D\Phi_t)^\top J\,(D\Phi_t) = J.
```

在离散 $`2M`$ 维活跃相空间中，对两边取行列式：$`(\det D\Phi_t)^2 \det J = \det J \implies \lvert \det D\Phi_t \rvert = 1`$；且由于时间流 $`\Phi_t`$ 与恒等映射 $`\Phi_0=I`$ 同伦连通，符号必须恒正，即满足 **Liouville 保体积定理** $`\det D\Phi_t(u) \equiv +1`$。

---

## 2. 四大物理 PDE 系统的完整推导与离散哈密顿守恒 · Physical Derivations of the Four 1D Hamiltonian PDEs

在有限网格上，$`\Delta x = 1/(N_x - 1)`$（Dirichlet，$`x_j = j\Delta x,\; j=0,\dots,N_x-1`$）或 $`\Delta x = 1/N_x`$（Periodic，$`x_j = j\Delta x,\; j=0,\dots,N_x-1`$）。记标准二阶中心差分拉普拉斯算子 $`D_2`$ 与其离散分部积分（Summation by Parts, SBP）恒等式：

```math
(D_2 q)_j = \frac{q_{j+1} - 2q_j + q_{j-1}}{\Delta x^2},
\qquad
-\Delta x \sum_j q_j (D_2 q)_j
= \Delta x \sum_{\text{edges}} \left(\frac{q_{j+1}-q_j}{\Delta x}\right)^2
\ge 0.
```

`crates/sno-core/src/pde.rs` 中 `calculate_energy()` 直接使用精确 SBP 形式 $`-\frac{1}{2}\Delta x \sum q_j (D_2 q)_j`$，确保离散哈密顿能量 $`H_h`$ 的变分梯度与半离散 ODE 右端项完全一致（非一阶 `np.gradient` 近似，避免网格边界处的能量虚假漂移）。

### 2.1 一维线性波动方程 · 1D Linear Wave

**物理模型**：张紧弦小振幅横振动（波速 $`c > 0`$），由拉格朗日作用量密度推导：

```math
\mathcal{L}[q, q_t]
= \int_{\Omega} \frac{1}{2}\Big( q_t^2 - c^2 q_x^2 \Big)\,dx
\quad\Longrightarrow\quad
p := \frac{\delta \mathcal{L}}{\delta q_t} = q_t.
```

做 Legendre 变换 $`\mathcal{H} = \int p\,q_t\,dx - \mathcal{L}`$，得到正则哈密顿泛函与运动方程：

```math
\mathcal{H}_{\mathrm{wave}}[q, p]
= \frac{1}{2}\int_{\Omega}\big(p^2 + c^2 q_x^2\big)\,dx,
\qquad
\begin{cases}
q_t = \dfrac{\delta\mathcal{H}}{\delta p} = p,\\[6pt]
p_t = -\dfrac{\delta\mathcal{H}}{\delta q} = c^2 q_{xx}.
\end{cases}
```

**色散关系与离散哈密顿**：平面波 $`e^{i(kx - \omega t)}`$ 满足无色散线性关系 $`\omega(k) = \pm c\lvert k\rvert`$，能量密度分为动能 $`\frac{1}{2}p^2`$ 与弹性势能 $`\frac{1}{2}c^2 q_x^2`$。离散形式为：

```math
H_h^{\mathrm{wave}}(q, p) = \frac{\Delta x}{2}\sum_{j} \Big(p_j^2 - c^2 q_j (D_2 q)_j\Big).
```

### 2.2 相对论非线性 Klein–Gordon 方程 · Nonlinear Klein–Gordon (Confining vs Focusing)

**物理模型**：带质量项 $`m^2`$ 与四次自相互作用耦合 $`\lambda`$ 的相对论标量场 $`\phi=q`$。引入符号开关 $`\sigma \in \{+1, -1\}`$（`focusing=False` 对应约束型 $`\sigma=+1`$；`focusing=True` 对应聚焦型 $`\sigma=-1`$）：

```math
\mathcal{L}_{\sigma}[q, q_t]
= \int_{\Omega} \left[
  \frac{1}{2}q_t^2 - \frac{c^2}{2}q_x^2
  - \sigma\left(\frac{m^2}{2}q^2 + \frac{\lambda}{4}q^4\right)
\right]dx,
\qquad
p = q_t.
```

Legendre 变换给出哈密顿量与 Euler–Lagrange / Hamilton 方程：

```math
\mathcal{H}_{\mathrm{KG},\sigma}[q, p]
= \int_{\Omega}\left[
  \frac{1}{2}p^2 + \frac{c^2}{2}q_x^2
  + \sigma\left(\frac{m^2}{2}q^2 + \frac{\lambda}{4}q^4\right)
\right]dx,
```

```math
q_t = p,
\qquad
p_t = -\frac{\delta\mathcal{H}_{\mathrm{KG},\sigma}}{\delta q}
= c^2 q_{xx} - \sigma\big(m^2 q + \lambda q^3\big).
```

> **上游勘误（符号矛盾，见 [`scripts/verify_math.py`](../scripts/verify_math.py) 第 23 项）**：
> 原版 `Yeangmakara/SNO`（`kgd/data/data.py`）在动力学方程里写了 `dp = c^2 D2 q + q + q^3`（即聚焦型 $`\sigma=-1`$，势能应为负且无下界、大振幅易有限时间爆破），却在能量函数 `calculate_energy` 里写了 `+ 0.5 q^2 + 0.25 q^4`（$`\sigma=+1`$），导致在真实保辛演化下测得的能量反而剧烈漂移（实测 `5.30e-2`），且缺乏有界能量阱。`sno-rs` 修正了能量公式与物理参数化，默认使用热力学有下界的**约束型（confining, $\sigma=+1$）**，同时保留符号一致的 `focusing=True` 供对比。

### 2.3 立方非线性薛定谔方程与 U(1) Noether 荷 · Cubic NLS & U(1) Mass Conservation

**物理模型**：复值波函数 $`\psi(x,t) \in \mathbb{C}`$ 的 Gross–Pitaevskii / 立方非线性薛定谔方程（NLS），描述玻色–爱因斯坦凝聚与非线性光纤包络演化：

```math
i\,\partial_t \psi = -\alpha\,\psi_{xx} + \lambda \lvert\psi\rvert^2 \psi,
\qquad \alpha > 0,\;\; \lambda \in \mathbb{R}.
```

将其按实部与虚部拆为正则实坐标 $`\psi = \frac{1}{\sqrt{2}}(q + i p)`$（或实坐标等价尺度 $`\psi = q + i p`$，此时 `crates/sno-core/src/pde.rs` 采用的实数相空间变量与实能量为）：

```math
\psi = q + i p \quad\Longrightarrow\quad
\begin{cases}
q_t = -\alpha p_{xx} + \lambda(q^2 + p^2)p,\\[4pt]
p_t = +\alpha q_{xx} - \lambda(q^2 + p^2)q.
\end{cases}
```

直接验证该实方程组等价于哈密顿泛函 $`\mathcal{H}_{\mathrm{NLS}}[q,p]`$ 在正则辛形式 $`\omega_0`$ 下的正则流：

```math
\mathcal{H}_{\mathrm{NLS}}[q, p]
= \int_{\Omega}\left[
  \frac{\alpha}{2}\big(q_x^2 + p_x^2\big)
  + \frac{\lambda}{4}\big(q^2 + p^2\big)^2
\right]dx,
\qquad
\begin{aligned}
\frac{\delta\mathcal{H}_{\mathrm{NLS}}}{\delta p} &= -\alpha p_{xx} + \lambda(q^2+p^2)p = q_t,\\
-\frac{\delta\mathcal{H}_{\mathrm{NLS}}}{\delta q} &= \alpha q_{xx} - \lambda(q^2+p^2)q = p_t.
\end{aligned}
```

**U(1) 规范对称性与 Noether 守恒律**：系统在全局相旋转 $`(q + ip) \mapsto e^{i\theta}(q + ip)`$ 下保持哈密顿量严格不变。由 Noether 定理，其生成元即总粒子数 / **L² 质量不变量（U(1) Mass）** 精确守恒：

```math
\mathcal{M}[q, p] = \int_{\Omega} \big(q^2 + p^2\big)\,dx,
\qquad
\frac{d\mathcal{M}}{dt} = 2\int_{\Omega}(q q_t + p p_t)\,dx = 2\alpha\int_{\Omega}\big(p q_{xx} - q p_{xx}\big)\,dx = 0.
```

### 2.4 麦克斯韦方程组：(E, B) 非正则证明与 (A, E) Weyl 规范正则恢复 · Maxwell (E,B) vs Canonical (A,E)

考虑横电磁波在一维传播（无自由电荷与电流），物理电场与磁场 $`(E(x,t), B(x,t))`$ 满足无源一维麦克斯韦旋度方程与能量泛函：

```math
\partial_t E = c\,\partial_x B,
\qquad
\partial_t B = c\,\partial_x E,
\qquad
\mathcal{H}_{\mathrm{EM}}[E, B] = \frac{c}{2}\int_{\Omega}\big(E^2 + B^2\big)\,dx.
```

#### 定理 2.1（`(E, B)` 坐标非正则辛，而是非正则泊松流形）

若直接将 $`(E, B)`$ 当作学习目标 $`u = (q, p)`$ 并要求网络保持标准正则 2-形式 $`\omega_0(u_1, u_2) = \int(E_1 B_2 - B_1 E_2)\,dx`$，这在数学上是不成立的。事实上：

1. 将 $`(E, B)`$ 写作哈密顿结构 $`\partial_t u = \mathcal{J}_{\mathrm{EM}} \frac{\delta\mathcal{H}_{\mathrm{EM}}}{\delta u}`$，由于 $`\frac{\delta\mathcal{H}_{\mathrm{EM}}}{\delta E} = cE`$、$`\frac{\delta\mathcal{H}_{\mathrm{EM}}}{\delta B} = cB`$，其泊松算子必须包含空间微分：

```math
\mathcal{J}_{\mathrm{EM}}
= \begin{pmatrix} 0 & \partial_x \\ \partial_x & 0 \end{pmatrix}
\neq \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix} = \mathcal{J}.
```

2. 直接求正则 2-形式 $`\omega_0`$ 沿 $`(E, B)`$ 流的 Lie 导数（利用边界零条件分部积分得 $`\langle u_1, \partial_x u_2 \rangle = -\langle \partial_x u_1, u_2 \rangle`$）：

```math
\begin{aligned}
\frac{d}{dt}\,\omega_0\big((E_1, B_1), (E_2, B_2)\big)
&= \int_{\Omega}\big(\dot{E}_1 B_2 + E_1 \dot{B}_2 - \dot{B}_1 E_2 - B_1 \dot{E}_2\big)\,dx \\
&= c\int_{\Omega}\big(B_{1,x} B_2 + E_1 E_{2,x} - E_{1,x} E_2 - B_1 B_{2,x}\big)\,dx \\
&= 2c\int_{\Omega}\big(E_1 E_{2,x} + B_{1,x} B_2\big)\,dx \;\not\equiv\; 0.
\end{aligned}
```

因此在 $`(E, B)`$ 坐标下硬套标准正则 SNO 属于模型错配（[`scripts/verify_math.py`](../scripts/verify_math.py) 第 25 项实测解析导数 `-0.01358` 与有限差分导数完全吻合）。

#### 定理 2.2（Weyl / Temporal 规范下的正则恢复 `(A, E)`）

引入标量势 $`\phi \equiv 0`$ 的 **Weyl（时间）规范**，取一维矢势 $`A(x, t)`$ 满足 $`B = c\,\partial_x A`$、$`E = \partial_t A`$。代入麦克斯韦旋度方程立刻消去一阶微分泊松括号，化为**严格正则哈密顿波动系统**：

```math
\mathcal{H}_{\mathrm{Max}}[A, E] = \frac{1}{2}\int_{\Omega}\big(E^2 + c^2 A_x^2\big)\,dx,
\qquad
\begin{cases}
A_t = \dfrac{\delta \mathcal{H}_{\mathrm{Max}}}{\delta E} = E,\\[6pt]
E_t = -\dfrac{\delta \mathcal{H}_{\mathrm{Max}}}{\delta A} = c^2 A_{xx}.
\end{cases}
```

物理磁场 $`B = c A_x`$ 自动满足 $`B_t = c A_{xt} = c E_x`$ 且 $`E_t = c^2 A_{xx} = c B_x`$。在网格端点 $`j=0, N_x-1`$ 处，即使 $`A(0)=A(1)=0`$，边界磁场 $`B = cA_x`$ 一般**非零**，因此 `maxwell_eb_from_ae()` 在内部采用二阶中心差分、在两端分别使用二阶单边有限差分公式保持全区二阶精度：

```math
B_0 = c\,\frac{-3A_0 + 4A_1 - A_2}{2\Delta x},
\qquad
B_{N_x-1} = c\,\frac{3A_{N_x-1} - 4A_{N_x-2} + A_{N_x-3}}{2\Delta x}.
```

### 2.5 正弦–戈登孤子 PDE 与呼吸子解析解 · Sine–Gordon Soliton PDE & Breather Solution

非多项式相对论标量场方程 **Sine–Gordon（SG）** 具有非平凡拓扑结构与精确多孤子解析解：

```math
\mathcal{H}_{\mathrm{SG}}[q, p]
= \int_{\Omega}\left[\frac{1}{2}p^2 + \frac{c^2}{2}q_x^2 + m^2(1 - \cos q)\right]dx,
\qquad
\begin{cases}
q_t = p,\\[4pt]
p_t = c^2 q_{xx} - m^2 \sin q.
\end{cases}
```

其离散 SBP 能量为 $`H_h^{\mathrm{SG}} = \Delta x \sum_j \big[\frac{1}{2}p_j^2 - \frac{c^2}{2}q_j(D_2 q)_j + m^2(1 - \cos q_j)\big]`$。与多项式 Klein–Gordon 不同，SG 势能 $`m^2(1 - \cos q) \in [0, 2m^2]`$ 处处有界且周期。引入频率参数 $`0 < \omega < 1`$、$`\gamma = \sqrt{1 - \omega^2}`$、$`\xi = \frac{m}{c}(x - x_0)`$ 与 $`\tau = m t`$，SG 存在著名的**精确驻立呼吸子（standing breather）孤子解析解**：

```math
q(x, t) = 4\arctan\!\left(\frac{\gamma}{\omega}\frac{\sin(\omega\tau)}{\cosh(\gamma\xi)}\right),
\qquad
p(x, t) = \frac{4 m \gamma \cos(\omega\tau)}{\cosh(\gamma\xi)\,\big(1 + u(x,t)^2\big)},
```

其中 $`u = \frac{\gamma}{\omega}\frac{\sin(\omega\tau)}{\cosh(\gamma\xi)}`$。该解在足够大的区间（例如 $`L = 32, x_0 = 16`$）两端呈指数衰减（$`\operatorname{sech}(\gamma m L / 2c) \sim 10^{-6}`$），可直接作为非多项式非线性孤子基准核验 `Yoshida6` 积分器（[`scripts/verify_math.py`](../scripts/verify_math.py) 第 36–37 项）。

---

## 3. 辛神经算子架构与显式生成泛函证明 · Symplectic Neural Operators & Generating Functionals

### 3.1 交替辛剪切映射（Symplectic Shear Layers）

受二阶分裂与 Hénon/SympNet 结构启发，`SymplecticFNO1d` 由 $`B`$ 个交替更新 $`q`$ 或 $`p`$ 的剪切块（shear blocks）复合而成：

```math
\Phi_{\mathrm{SNO}} = \Phi_{B-1} \circ \cdots \circ \Phi_1 \circ \Phi_0,
```

其中当 `updates_q[k] = True` 时定义为 $`q`$ 剪切映射 $`\Phi_k^{(q)}`$，否则为 $`p`$ 剪切映射 $`\Phi_k^{(p)}`$：

```math
\Phi_k^{(q)}(q, p) = \big(q + \Delta t\,\Delta_k(p),\; p\big),
\qquad
\Phi_k^{(p)}(q, p) = \big(q,\; p + \Delta t\,\Delta_k(q)\big),
```

其中每个非线性更新算子 $`\Delta_k`$ 构造为**三明治自伴夹心结构 + 可选直接自伴线性分支**：

```math
\Delta_k(v) = \mathcal{G}_k\big(\sigma_k(\mathcal{G}_k v)\big) + \mathcal{A}_k v.
```

这里 $`\mathcal{G}_k, \mathcal{A}_k`$ 为 `SelfAdjointLinearFNO1d` 自伴线性算子（满足 $`\mathcal{G}_k^* = \mathcal{G}_k`$、$`\mathcal{A}_k^* = \mathcal{A}_k`$），而 $`\sigma_k: \mathbb{R}\to\mathbb{R}`$ 是逐点（`1×1 Conv1d`）标量 MLP。

### 3.2 定理（精确生成泛函与梯度结构）

**定理 3.1（Exact Generating Functional Antiderivative）**：设 $`\sigma_k \in C^1(\mathbb{R}, \mathbb{R})`$ 为任意标量逐点网络，定义其**原函数（antiderivative）** $`\Sigma_k(s) := \int_0^s \sigma_k(\tau)\,d\tau`$。定义能量型生成泛函 $`F_k: \mathcal{Q} \to \mathbb{R}`$：

```math
F_k[v] := \int_{\Omega} \Sigma_k\big((\mathcal{G}_k v)(x)\big)\,dx + \frac{1}{2}\langle v, \mathcal{A}_k v \rangle_{L^2}.
```

则 $`F_k`$ 的变分梯度精确等于 $`\Delta_k(v)`$，且其二阶变分 Hessian 严格自伴：

**证明**：对任意试验函数 $`\delta v \in \mathcal{Q}`$（Dirichlet 边界满足端点为零）计算一阶变分：

```math
\begin{aligned}
D F_k[v](\delta v)
&= \int_{\Omega} \Sigma_k'\big((\mathcal{G}_k v)(x)\big)\,(\mathcal{G}_k \delta v)(x)\,dx
  + \frac{1}{2}\langle \delta v, \mathcal{A}_k v \rangle \\
&\quad + \frac{1}{2}\langle v, \mathcal{A}_k \delta v \rangle \\
&= \big\langle \sigma_k(\mathcal{G}_k v),\, \mathcal{G}_k \delta v \big\rangle
  + \langle \mathcal{A}_k v,\, \delta v \rangle \\
&= \big\langle \mathcal{G}_k^* \sigma_k(\mathcal{G}_k v) + \mathcal{A}_k v,\, \delta v \big\rangle \\
&= \big\langle \mathcal{G}_k(\sigma_k(\mathcal{G}_k v)) + \mathcal{A}_k v,\, \delta v \big\rangle
= \langle \Delta_k(v),\, \delta v \rangle.
\end{aligned}
```

对 $`v`$ 再求导得算子 Jacobian（即 Hessian）：

```math
H_k(v) := D\Delta_k(v) = \operatorname{Hess} F_k[v]
= \mathcal{G}_k\,\operatorname{diag}\!\big(\sigma_k'(\mathcal{G}_k v)\big)\,\mathcal{G}_k + \mathcal{A}_k.
```

因为 $`\mathcal{G}_k = \mathcal{G}_k^*`$、$`\mathcal{A}_k = \mathcal{A}_k^*`$ 且逐点乘子 $`\operatorname{diag}(\sigma_k'(\cdot))`$ 对角自伴，显然 $`H_k(v)^* = H_k(v)`$。

### 3.3 定理（块剪切矩阵保辛充分必要条件与群封闭性）

**定理 3.2**：单块剪切映射 $`\Phi_k^{(q)}`$ 的 Fréchet Jacobian 为分块上三角矩阵：

```math
D\Phi_k^{(q)}(q, p) = \begin{pmatrix} I & \Delta t\,H_k(p) \\ 0 & I \end{pmatrix}.
```

代入规范辛条件检验：

```math
(D\Phi_k^{(q)})^\top J\,(D\Phi_k^{(q)})
= \begin{pmatrix} I & 0 \\ \Delta t\,H_k^\top & I \end{pmatrix}
  \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}
  \begin{pmatrix} I & \Delta t\,H_k \\ 0 & I \end{pmatrix}
= \begin{pmatrix} 0 & I \\ -I & \Delta t\,(H_k^\top - H_k) \end{pmatrix}.
```

因此 $`D\Phi_k^{(q)} \in \mathrm{Sp}(2M)`$ **当且仅当** $`H_k^\top = H_k`$！同理对于 $`\Phi_k^{(p)}`$，

```math
D\Phi_k^{(p)} = \begin{pmatrix} I & 0 \\ \Delta t\,H_k(q) & I \end{pmatrix},
\qquad
(D\Phi_k^{(p)})^\top J\,(D\Phi_k^{(p)})
= \begin{pmatrix} \Delta t\,(H_k - H_k^\top) & I \\ -I & 0 \end{pmatrix} = J \iff H_k^\top = H_k.
```

由于辛群 $`\mathrm{Sp}(2M)`$ 在复合运算下封闭（若 $`M_1^\top J M_1 = J`$ 且 $`M_2^\top J M_2 = J`$，则 $`(M_2 M_1)^\top J (M_2 M_1) = M_1^\top (M_2^\top J M_2) M_1 = J`$），整条深层网络 $`\Phi_{\mathrm{SNO}}`$ 的复合雅可比在**任意宽度、任意层数、任意参数下**恒保辛，且 $`\det D\Phi_{\mathrm{SNO}} \equiv +1`$。

> **为何对比消融 `NonSymplecticShearFNO1d` 必然破坏保辛性？**
> 它虽保留完全相同的交替剪切拓扑与步长 $`\Delta t`$，却用独立输入/输出线性映射 $`\mathcal{K}_{\mathrm{out}} \sigma_k(\mathcal{K}_{\mathrm{in}} v)`$ 替代自伴三明治 $`\mathcal{G}_k\sigma_k(\mathcal{G}_k v)`$，于是 $`H_k = \mathcal{K}_{\mathrm{out}} D_{\sigma'} \mathcal{K}_{\mathrm{in}} \neq H_k^\top`$，非零误差 $`\Delta t(H_k^\top - H_k) \neq 0`$ 直接违背辛不变性（[`scripts/verify_math.py`](../scripts/verify_math.py) 第 5 项实测其偏离为 `2.22e-3`，而 SNO 为 `5.55e-16`）。

### 3.4 时间可逆对称复合（Strang / Yoshida-4）与闭式精确逆 · Time-Reversible Compositions & Exact Inverse

顺序复合 $`\Phi_{\mathrm{seq}}(h) = \Phi_{B-1}^h \circ \cdots \circ \Phi_0^h`$ 虽然保辛，但一般**不满足时间反演对称性** $`\Phi(-h) \circ \Phi(h) = I`$，其 BCH 修正哈密顿量残留一阶 $`O(h)`$ 交换子误差。在**零额外参数**前提下，`sno-rs` 新增两类对称保辛复合：

```math
\begin{aligned}
\Phi_{\mathrm{Strang}}(h)
&:= \Phi_0^{h/2} \circ \cdots \circ \Phi_{B-2}^{h/2} \circ \Phi_{B-1}^{h}
    \circ \Phi_{B-2}^{h/2} \circ \cdots \circ \Phi_0^{h/2}, \\
\Phi_{\mathrm{Yoshida4}}(h)
&:= \Phi_{\mathrm{Strang}}(w_1 h) \circ \Phi_{\mathrm{Strang}}(w_0 h) \circ \Phi_{\mathrm{Strang}}(w_1 h).
\end{aligned}
```

由对称性 $`\Phi_{\mathrm{sym}}(-h) = \Phi_{\mathrm{sym}}(h)^{-1}`$，所有**偶数阶**局部截断（奇数阶 BCH 项）严格抵消，使算子分裂误差分别达到 **2 阶**与 **4 阶**。同时，任意单块剪切满足精确闭式逆 $`(\Phi_k^h)^{-1} = \Phi_k^{-h}`$，故无论哪种复合均无需牛顿迭代即可写出闭式逆映射 `inverse(u)`（[`scripts/verify_math.py`](../scripts/verify_math.py) 第 30–31 项实测 `rev ≈ 2.8e-17`、`inv ≈ 5.6e-17`）。

### 3.5 辛特征值成对定理 · Symplectic Eigenvalue Pairing Theorem

**定理 3.3**：设实矩阵 $`M = D\Phi_{\mathrm{SNO}}(u) \in \mathrm{Sp}(2m)`$ 满足 $`M^\top J M = J`$。由 $`M^{-1} = -J M^\top J`$ 可知 $`M^{-1}`$ 与 $`M^\top`$ 相似，从而与 $`M`$ 具有完全相同的特征多项式：

```math
\det(M - \mu I) = \det(M^\top - \mu I) = \det(M^{-1} - \mu I)
\;\implies\;
\mu \in \sigma(M) \iff \mu^{-1},\,\bar{\mu},\,\bar{\mu}^{-1} \in \sigma(M).
```

这意味着辛算子的 Lyapunov 指数严格正负成对出现，且不存在纯收缩/纯膨胀模态；反之，非辛 `Residual-FNO` 的特征值脱离成对约束（[`scripts/verify_math.py`](../scripts/verify_math.py) 第 32 项实测 SNO 成对误差 `5.11e-15`，而 `Residual-FNO` 为 `1.69e-3`）。

---

## 4. 自伴线性神经算子（SAFNO）与谱不确定性定理 · SAFNO & Indefinite Spectrum Theorem

### 4.1 离散回文共轭构造 · Palindromic Pairing Construction

设 `SelfAdjointLinearFNO1d` 输入单通道标量场 $`a \in \mathbb{R}^{N}`$（`in_channels = 1`），提升矩阵 $`P \in \mathbb{R}^{W \times 1}`$，共 $`L`$ 层线性谱积分层：

```math
v_0 = P a,
\qquad
v_{k+1} = W_k v_k + \mathcal{F}^{-1}\!\big(R_k \cdot \mathcal{F} v_k\big),
\quad k = 0,\dots,L-1,
\qquad
\mathcal{G}(a) = P^\top v_L.
```

在每个有效谱模态 $`m`$ 上，定义层传递矩阵 $`A_k(m) := W_k + R_k(m) \in \mathbb{C}^{W \times W}`$（对于截断以外的高频模态 $`m \ge K`$，定义 $`R_k(m) = 0`$，即 $`A_k(m) = W_k`$）。为了使整条算子 $`\mathcal{G} = P^\top \mathcal{L}_{L-1}\cdots\mathcal{L}_0 P`$ 严格自伴，要求每层满足回文共轭配对：

```math
W_{L-1-k} = W_k^\top,
\qquad
R_{L-1-k}(m) = R_k(m)^H
\quad\Longrightarrow\quad
A_{L-1-k}(m) = A_k(m)^H.
```

由正交（或酉）谱变换 $`\mathcal{F}^* = \mathcal{F}^{-1}`$，单层 $`\mathcal{L}_k^* = \mathcal{L}_{L-1-k}`$，故：

```math
\mathcal{G}^*
= \big(P^\top \mathcal{L}_{L-1}\cdots\mathcal{L}_0 P\big)^*
= P^\top \mathcal{L}_0^* \cdots \mathcal{L}_{L-1}^* P
= P^\top \mathcal{L}_{L-1} \cdots \mathcal{L}_0 P
= \mathcal{G}.
```

### 4.2 定理：偶数层半正定（PSD）陷阱 vs 奇数层真正不定谱 · Even-Layer PSD Trap vs Odd-Layer Indefinite Spectrum

这是线性泛函架构设计中最易被忽视但对物理精确性至关重要的定理。

**定理 4.1（Even-Layer PSD Trap）**：当 $`L = 2r`$ 为**偶数**（原版 `Yeangmakara/SNO` 全部默认 `N_LAYERS=4`）时，算子 $`\mathcal{G}`$ 在每个模态 $`m`$ 上的标量谱乘子为：

```math
\begin{gathered}
B(m) := A_{r-1}(m)\cdots A_0(m) \in \mathbb{C}^{W\times W}, \\
M_{\mathrm{even}}(m)
= \big(A_0^H \cdots A_{r-1}^H\big)\big(A_{r-1}\cdots A_0\big)
= B(m)^H B(m) \succeq 0.
\end{gathered}
```

因此所有模态特征值恒为非负实数：

```math
\lambda_m
= P^\top M_{\mathrm{even}}(m) P
= \big\lVert B(m) P \big\rVert_2^2 \ge 0,
\qquad \forall m!
```

**物理后果**：对于非线性 Klein–Gordon 双势阱、反常色散、符号反转势能或包含 $`-\alpha\partial_{xx}`$ 负特征值通道的哈密顿系统，物理线性算子往往需要同时表达正负特征值或精确的负刚度模态。即使前面乘上 MLP 夹心，由于 $`\mathcal{G}`$ 本身永远半正定（$`\mathcal{G} \succeq 0`$），其像空间与符号结构被锁定；尤其当生成泛函的直接线性项 $`\frac{1}{2}\langle v, \mathcal{A}_k v \rangle`$ 采用偶数层时，二次势能只能正定（$`\ge 0`$），无法在没有非线性饱和的条件下表达一般双线性不定哈密顿量 $`-\frac{c^2}{2}\langle q, D_2 q\rangle`$ 与聚焦项的竞争抵消！

**定理 4.2（Odd-Layer Indefiniteness via Symmetrized Middle Layer）**：当 $`L = 2r + 1`$ 为**奇数**（`sno-rs` 默认 `sa_layers=3`）时，中间层 $`k = r`$ 显式对称化（Hermitian 化）：

```math
W_r = \frac{1}{2}\big(\widetilde{W}_r + \widetilde{W}_r^\top\big),
\qquad
R_r(m) = \frac{1}{2}\big(\widetilde{R}_r(m) + \widetilde{R}_r(m)^H\big),
\qquad
A_r(m) = A_r(m)^H.
```

此时模态 $`m`$ 的传递矩阵及有效特征值为：

```math
M_{\mathrm{odd}}(m) = B(m)^H A_r(m) B(m),
\qquad
\lambda_m = \big(B(m) P\big)^H A_r(m) \big(B(m) P\big) \in \mathbb{R}.
```

由于对称/Hermitian 矩阵 $`A_r(m)`$ 可取任意正负实特征值，$`\lambda_m`$ 可以在实轴 $`(-\infty, +\infty)`$ 上自由取正号、负号或零，从而无限制逼近任意实自伴谱算子！

### 4.3 保方差提升初始化 · Variance-Preserving Lifting Initialization

若按原版 `P ~ N(0, 1)`（即方差 `1 / IN_CHANNELS = 1`）初始化，则在 $`W`$ 维隐空间中：

```math
\mathbb{E}\big[\lVert P \rVert_2^2\big]
= \sum_{c=1}^{W} \mathbb{E}[P_c^2]
= W,
\qquad
\mathbb{E}[\lambda_{\mathrm{hi}}^2] \sim O(W^2),
```

宽度越深越容易导致初期残差爆炸。`sno-rs` 将初始化修正为 $`P \sim \mathcal{N}(0, 1/W)`$（即 `1 / math.sqrt(self.WIDTH)`），使得 $`\mathbb{E}[\lVert P \rVert_2^2] \equiv 1`$ 与宽度 $`W`$ 无关（[`scripts/verify_math.py`](../scripts/verify_math.py) 第 12 项在 $`W=64`$、200 组随机种子下实测均值 `1.0072`）。

---

## 5. Dirichlet 边界条件与正交 DST-I 理论 · Dirichlet BCs & Orthonormal Type-I DST

### 5.1 为什么周期 `rfft` 破坏 Dirichlet 物理边界？

在闭区间 $`[0, 1]`$ 上给定齐次 Dirichlet 边界条件 $`u(0) = u(1) = 0`$，真实函数空间为 $`H_0^1([0,1])`$，其自然拉普拉斯本征基为正弦级数 $`\sin(m\pi x)`$。若在网格 $`x_0=0, \dots, x_{N-1}=1`$ 上直接套用周期 `rfft`（原版 `Yeangmakara/SNO` 的做法）：
1. 把首尾两个重合的零值点 $`x=0`$ 与 $`x=1`$ 当成两个相邻周期点；
2. 隐含假定了周期延拓 $`u(x+1)=u(x)`$ 与全局非局域卷积核，从而不可避免地在 $`j=0`$ 与 $`j=N-1`$ 处产生非零**边界渗漏（boundary leakage）**，使端点在每步演化后不再为零；
3. 必须依赖外部手工强行清零端点才能维持边界，从而破坏了前向线性算子与伴随算子的正交谱对应关系。

### 5.2 正交 Type-I 离散正弦变换（DST-I）的矩阵性质

在 $`N`$ 个网格点上剥离固定为零的两个端点 $`j=0, N-1`$，仅对 $`M = N - 2`$ 个内部自由度 $`a_{\mathrm{int}} = (a_1, \dots, a_M)^\top \in \mathbb{R}^M`$ 作用。定义 $`M \times M`$ **正交 Type-I 离散正弦变换矩阵** $`S`$：

```math
S_{m, j} = \sqrt{\frac{2}{M+1}}\sin\!\left(\frac{\pi m j}{M+1}\right),
\qquad m, j \in \{1, 2, \dots, M\}.
```

**定理 5.1（对称对合性与正交性）**：利用虚指数展开与等比级数求和：

```math
\sum_{j=1}^{M} \sin\!\left(\frac{\pi m j}{M+1}\right)\sin\!\left(\frac{\pi k j}{M+1}\right)
= \frac{1}{2}\sum_{j=1}^{M}\left[
  \cos\!\left(\frac{\pi (m-k)j}{M+1}\right)
  - \cos\!\left(\frac{\pi (m+k)j}{M+1}\right)
\right]
= \frac{M+1}{2}\,\delta_{mk}.
```

由此即得 **正交对称对合性（Symmetric Involution）**：

```math
S^\top = S,
\qquad
S^2 = S^\top S = I_M,
\qquad
S^{-1} = S.
```

### 5.3 离散 Dirichlet 拉普拉斯算子 $`D_2`$ 的精确对角化

**定理 5.2**：三点二阶有限差分 Dirichlet 矩阵 $`D_2 \in \mathbb{R}^{M \times M}`$ 满足：

```math
(D_2 v)_j = \frac{v_{j-1} - 2 v_j + v_{j+1}}{h^2}\quad (v_0 = v_{M+1} = 0,\;\; h=\tfrac{1}{M+1}),
```

其精确特征向量恰为 $`S`$ 的各列！直接代入和差化积公式：

```math
\begin{aligned}
\big(D_2 S_{m,\cdot}\big)_j
&= \frac{1}{h^2}\sqrt{\frac{2}{M+1}}\left[
  \sin\!\left(\frac{\pi m (j-1)}{M+1}\right)
  - 2\sin\!\left(\frac{\pi m j}{M+1}\right)
  + \sin\!\left(\frac{\pi m (j+1)}{M+1}\right)
\right] \\
&= \frac{1}{h^2}\sqrt{\frac{2}{M+1}}\,\sin\!\left(\frac{\pi m j}{M+1}\right)
  \left[2\cos\!\left(\frac{\pi m}{M+1}\right) - 2\right] \\
&= -\frac{4}{h^2}\sin^2\!\left(\frac{\pi m}{2(M+1)}\right) S_{m, j}.
\end{aligned}
```

因此：

```math
S D_2 S = \operatorname{diag}(\mu_1, \dots, \mu_M),
\qquad
\mu_m = -\frac{4}{h^2}\sin^2\!\left(\frac{\pi m}{2(M+1)}\right) < 0.
```

且当 $`h \to 0`$（固定模态 $`m`$）时，$`\mu_m = -m^2\pi^2 + O(h^2)`$，无缝收敛至连续拉普拉斯算子特征值 $`-(m\pi)^2`$。此外，DST-I 变换矩阵 $`S_K \in \mathbb{R}^{K \times M}`$ 全为**纯实数矩阵乘法**，天然兼容 Apple MPS GPU、CUDA Tensor Cores 与 CPU，避免了部分加速后端对 `torch.fft.rfft` 复数张量的回退限制。

---

## 6. 精确谱折叠定理（零近似等价降维）· Exact Spectral Folding Theorem

### 6.1 核心定理与代数证明 · Theorem & Algebraic Proof

在 PyTorch 展开形式中，一个 $`L`$ 层、通道宽 $`W`$ 的 `SelfAdjointLinearFNO1d` 需要对张量 $`v \in \mathbb{R}^{W \times N}`$ 执行 $`L`$ 次通道线性混合矩阵乘法 $`W_k v`$ 与 $`L`$ 次全通道并行傅里叶/正弦变换，单次调用浮点计算量为 $`O(L W^2 N + L W N \log N)`$。

**定理 6.1（Exact Spectral Folding）**：设输入通道数 `in_channels = 1`，空间谱变换算子 $`\mathcal{F}`$（即 `rfft` 或正交 `DST-I`）仅作用于空间维 $`x`$，而通道权重矩阵 $`W_k \in \mathbb{R}^{W \times W}`$ 仅作用于通道维 $`W`$。由于张量积可交换性：

```math
\mathcal{F}(W_k v) = W_k (\mathcal{F} v),
\qquad
\mathcal{F}(P a) = P\,(\mathcal{F} a).
```

因此把 $`\mathcal{F}`$ 一路交换穿过全部 $`L`$ 层！令 $`\hat{a} = \mathcal{F} a`$（对每个模态 $`m`$ 为标量）：
- 对于高频截断外模态 $`m \ge K`$，谱卷积权重 $`R_k(m) = 0`$，该模态在每层仅乘矩阵 $`W_k`$：

```math
(\mathcal{F} v_L)(m) = \big(W_{L-1}\cdots W_0\big) P\,\hat{a}(m)
\quad\Longrightarrow\quad
\widehat{\mathcal{G}(a)}(m) = \underbrace{\big[P^\top (W_{L-1}\cdots W_0) P\big]}_{=: \;\lambda_{\mathrm{hi}} \;\in\; \mathbb{R}} \hat{a}(m).
```

- 对于低频保留模态 $`m < K`$，每层在模态 $`m`$ 上执行 $`(W_k + R_k(m))`$，于是：

```math
\widehat{\mathcal{G}(a)}(m)
= \underbrace{\Big(P^\top \big(W_{L-1}+R_{L-1}(m)\big)\cdots\big(W_0+R_0(m)\big) P\Big)}_{=: \;\tilde{\lambda}_m} \hat{a}(m).
```

### 6.2 复共轭消除与 `irfft` 实模式精确投影 · Real-Mode Projection in Periodic `irfft`

为了与 PyTorch 的 `torch.fft.rfft` / `torch.fft.irfft` 逐位代数等价，需处理一个微妙的实部细节：
1. 对于 **Dirichlet DST-I**，所有矩阵 $`W_k, R_k(m)`$ 皆为纯实数且具有回文转置配对 $`A_{L-1-k}(m) = A_k(m)^\top`$，故 $`\tilde{\lambda}_m \in \mathbb{R}`$ 天然为纯实标量。
2. 对于 **Periodic `rfft`**：
   - 任意实信号满足 Hermitian 对称 $`\hat{a}(N-m) = \overline{\hat{a}(m)}`$，且自伴乘积矩阵 $`M(m) = \prod_{k=L-1}^0 (W_k + R_k(m))`$ 满足 Hermitian 对称 $`M(m)^H = M(m)`$，故对于一般内模态 $`0 < m < N/2`$，标量 $`P^\top M(m) P`$ 的虚部严格抵消为零（$`\tilde{\lambda}_m \in \mathbb{R}`$）。
   - 然而对于**零频 DC ($`m=0`$)** 及**偶长度 Nyquist 模态 ($`m = N/2`$)**，实信号的傅里叶系数在该频点恒为纯实数，`torch.fft.irfft` 在反变换前自动丢弃 `out_hat[..., m]` 的虚部，相当于逐层将复权重 $`R_k(m)`$ 投影至其实部 $`\operatorname{Re}(R_k(m))`$：
     当 `a` 为实数时，$`\hat{a}(0) \in \mathbb{R}`$、$`\hat{a}(N/2) \in \mathbb{R}`$。在 `SelfAdjointLinearFNO1d::forward` 中，每一层执行 `v_hat = rfft(v)` -> `out_hat = R_k @ v_hat` -> `v = W_k v + irfft(out_hat)`。由于 `irfft` 取复共轭对称扩展后再取**实部**：

```math
\operatorname{irfft}\!\big(z \cdot \hat{a}(m)\big) = \operatorname{Re}(z)\,\hat{a}(m)
\quad \text{for } m \in \{0, N/2\},
```

因此在折叠阶段，Rust (`crates/sno-core/src/safno.rs` 第 375–396 行) 与验证脚本对 $`m=0`$ 和 $`m=N/2`$ 精确地先取每层 $`\operatorname{Re}(R_k(m))`$ 再连乘，而对其余模态取 $`\operatorname{Re}\big(P^\top \prod (W_k + R_k(m)) P\big)`$！

### 6.3 零近似运行时公式 · Zero-Approximation Runtime Form

记残差谱乘子 $`\delta\lambda_m := \lambda_m - \lambda_{\mathrm{hi}}`$，利用线性叠加原理，整个 $`L`$ 层宽度 $`W`$ 网络代数恒等塌缩为：

```math
\mathcal{G}(a)
= \lambda_{\mathrm{hi}}\,a + \mathcal{F}^{-1}\!\Big(\operatorname{diag}\big(\delta\lambda_0, \dots, \delta\lambda_{K-1}, 0, \dots, 0\big)\,\mathcal{F}(a)\Big).
```

在 `Dirichlet` 情形下尤为优雅，仅需一次矩阵–向量积与一次反投影：

```math
\mathcal{G}(a)_{\mathrm{int}}
= \lambda_{\mathrm{hi}}\,a_{\mathrm{int}} + S_K^\top \big(\delta\lambda \odot (S_K\,a_{\mathrm{int}})\big),
\qquad
\mathcal{G}(a)_0 = \mathcal{G}(a)_{N-1} = 0.
```

计算复杂度直接从 $`O(L W^2 N)`$ 降为 $`O(K N)`$（当 $`W=108, L=3, K=32`$ 时，消除超过 **99%** 的矩阵乘加运算），同时保持 **零近似误差**（`float64` 下实测折叠 vs 展开最大误差 `< 8.9e-16`）。

### 6.4 可微分精确谱折叠（Autograd 伴随恒等式）· Differentiable Spectral Folding

将精确谱折叠直接置于 PyTorch 计算图中（`SelfAdjointLinearFNO1d(..., folded=True)`）：设损失函数为 $`\mathcal{L}(\mathcal{G}_\theta(a))`$，因 $`\mathcal{G}_\theta^{\mathrm{fold}}(a) \equiv \mathcal{G}_\theta^{\mathrm{unfold}}(a)`$ 对**所有**参数 $`\theta = (P, W_k, R_k)`$ 与所有输入 $`a`$ 恒等，链式法则直接给出反向传播梯度的逐位恒等性：

```math
\nabla_{\theta} \mathcal{L}\big(\mathcal{G}_\theta^{\mathrm{fold}}(a)\big)
\equiv
\nabla_{\theta} \mathcal{L}\big(\mathcal{G}_\theta^{\mathrm{unfold}}(a)\big),
\qquad
\mathcal{O}(B L W^2 N) \;\longrightarrow\; \mathcal{O}(L W^2 K + B K N).
```

[`scripts/verify_math.py`](../scripts/verify_math.py) 第 28–29 项在 `float64` 下验证 Dirichlet 与 Periodic 的前向与**反向梯度误差**均在 $`10^{-15}`$ 量级（`fwd = 6.66e-16, grad = 2.67e-15`）。

### 6.5 大网格 $`O(M \log M)`$ 奇延拓 FFT DST-I 与 $`U(1)`$-等变辛分裂算子 · Fast DST-I & U(1)-Equivariant SNO

1. **奇延拓 FFT 快速 DST-I**：对于内点数 $`M = N_x - 2`$、保留模态数 $`K`$，当 $`K \cdot M > 8192`$ 时，`sno-core` 自动将稠密 $`S_K`$ 矩阵乘切换为长度为 $`2(M+1)`$ 的奇延拓复 FFT：构造 $`y_j = a_j, \; y_{2(M+1)-j} = -a_j, \; y_0 = y_{M+1} = 0`$，则
```math
\hat{y}_m = \sum_{j=1}^{M} a_j\big(e^{-i\pi m j/(M+1)} - e^{i\pi m j/(M+1)}\big)
= -2i \sum_{j=1}^{M} a_j \sin\!\left(\frac{\pi m j}{M+1}\right),
```
   故正交 DST-I 系数为 $`-\frac{1}{\sqrt{2(M+1)}}\operatorname{Im}(\hat{y}_m)`$，复杂度降至 $`O(M \log M)`$，第 40 项核验在 $`N_x = 256`$ 下与稠密公式误差仅 `2.78e-17`。

2. **$U(1)$-等变辛分裂算子（`U1EquivariantSNO1d`）**：针对立方 NLS / Gross–Pitaevskii 型方程（同时要求正则保辛与 $`U(1)`$ Noether 质量守恒），构造两类精确流交替分裂：
```math
\begin{aligned}
\mathcal{N}_{\theta}^{h/2}(\psi)_j &= \exp\!\big(-i \tfrac{h}{2}\,V_\theta(\lvert\psi_j\rvert^2)\big)\,\psi_j, \\
\widehat{\mathcal{K}_{\theta}^{h}(\psi)}_m &= \exp\!\big(-i h\,\lambda_m(\theta)\big)\,\hat{\psi}_m,
\end{aligned}
```
   其中 $`V_\theta`$ 为光滑标量 MLP，$`\lambda_m(\theta) \in \mathbb{R}`$ 为 `SelfAdjointLinearFNO1d` 的**精确折叠实特征值**。由于 $`\mathcal{K}_\theta^h`$ 在相空间中为酉算子（$`U(M) = O(2M)\cap \mathrm{Sp}(2M)`$）且 $`\mathcal{N}_\theta^{h/2}`$ 是局部势能 $`\frac{1}{2}\int \mathcal{V}_\theta(\lvert\psi\rvert^2)\,dx`$ 的精确哈密顿流，复合算子在**任意参数下**同时严格满足保辛性、$`U(1)`$ 质量守恒与时间可逆性（第 34–35 项实测质量漂移 `< 1.9e-14`，保辛误差 `< 1.2e-15`）。

---

## 7. 后向误差分析（BCH）、正则性前提与长时稳定性 · Backward Error Analysis (BCH) & Long-Time Stability

### 7.1 Baker–Campbell–Hausdorff (BCH) 修正哈密顿量 · Modified Hamiltonian

假设一个步长为 $`\Delta t`$ 的 `SymplecticFNO1d` 由 $`B`$ 个生成泛函交替剪切构成，记对应的向量场为 $`X_k`$（当更新 $`q`$ 时，$`X_k(q,p) = (\nabla_p F_k(p), 0)`$；当更新 $`p`$ 时，$`X_k(q,p) = (0, \nabla_q F_k(q))`$；为表述统一不妨吸收符号为哈密顿向量场 $`X_{H_k}`$）。单个剪切恰是哈密顿流 $`\exp(\Delta t X_{H_k})`$ 在 1 步内的**精确解**！

将 $`B`$ 个精确流复合：$`\Phi_{\mathrm{SNO}} = \exp(\Delta t X_{H_{B-1}}) \circ \cdots \circ \exp(\Delta t X_{H_0})`$。利用连续应用 Baker–Campbell–Hausdorff（BCH）公式与 Jacobi 恒等式（Poisson 括号与向量场 Lie 括号满足 $`[X_F, X_G] = -X_{\{F, G\}}`$）：

```math
\exp(\Delta t X_A)\exp(\Delta t X_B)
= \exp\!\left(\Delta t X_{A+B} + \frac{\Delta t^2}{2} X_{\{B, A\}} + O(\Delta t^3)\right).
```

对于光滑实解析算子（$`C^\infty`$），存在渐近收敛的**修正哈密顿量（Modified / Shadow Hamiltonian）** $`\widetilde{\mathcal{H}}_{\Delta t}`$：

```math
\widetilde{\mathcal{H}}_{\Delta t}[q, p]
= \sum_{k=0}^{B-1} H_k
  + \frac{\Delta t}{2}\sum_{0 \le i < j < B} \{H_j, H_i\}
  + \Delta t^2 \sum c_{ijk} \{H_k, \{H_j, H_i\}\}
  + \cdots
```

在截断到指数最佳阶 $`N_\star \propto 1/\Delta t`$（Benettin–Giorgilli / Hairer–Lubich–Wanner 理论）后，SNO 的离散轨迹在指数级漫长时间 $`T \sim O(\exp(c/\Delta t))`$ 内都紧贴修正能量面 $`\widetilde{\mathcal{H}}_{\Delta t} = \text{const}`$，从而保持真实物理能量 $`\mathcal{H}`$ 的误差在 $`O(\Delta t)`$ 或 $`O(\Delta t^2)`$ 内**长时有界振荡而不发生系统性漂移**。

### 7.2 为什么 `GELU`/`SiLU`/`Tanh` 修复了 `ReLU` 的正则性断裂？

BCH 展开与雅可比保辛理论的成立依赖关键正则性假设：**生成泛函 $`F_k \in C^{m+2}`$**（或至少 $`C^2`$ 以定义连续 Hessian 矩阵 $`D\Delta_k`$ 与二阶 Poisson 嵌套括号）。
- 原版 `Yeangmakara/SNO` 在 `kgd/` 和 `sch/` 中使用 `nn.ReLU()`，其二阶导数 $`\sigma''(s) = \delta(s)`$ 在原点处处为 Dirac 冲激函数，一阶导数不连续导致嵌套 Lie 括号不存在，且分段线性跳跃会在相轨穿越开关超平面时引发虚假能量注入。
- `sno-rs` 默认改用 $`C^\infty`$ 光滑激活函数 `GELU` / `SiLU` / `Tanh`，全面满足 $`C^2`$ 与 $`C^{m+2}`$ 修正哈密顿理论前提。

### 7.3 为何非辛 `Residual-FNO` 在非线性方程上必然能量发散？

在受控消融中（实数参数同为 ~42k），无残差连接的 `FNO-Direct` 表现极差是因为把有限差分网络强行用于逼近跨步映射 $`u + \Delta t \dot{u}`$ 引起巨大的尺度偏置；补上残差连接后的 `Residual-FNO`（$`u + \Delta t F_{\theta}(u)`$）在 1 步测试 MSE 上甚至接近 SNO，然而在非线性 Klein–Gordon 长时推演（1,000 步）中，其能量仍爆炸至 **1530%**。原因在于一般残差网络的雅可比 $`I + \Delta t D F_\theta(u)`$ 的特征值几乎必定偏离单位圆（存在模长 $`\lvert \mu_i \rvert = 1 + c\Delta t > 1`$ 的非零实部耗散/反耗散特征模态），经过 $`T = 1000`$ 步指数累积放大 $`(1 + c\Delta t)^{1000}`$ 倍；而 SNO 的保辛雅可比 $`D\Phi \in \mathrm{Sp}(2M)`$ 强制所有共轭特征值成对出现且保持保辛与保体积，从几何拓扑根源上封死了长期指数能量漂移通道。

---

## 8. 高精度辛与自适应积分器推导 · Symplectic & Adaptive Ground-Truth Integrators

### 8.1 二阶 Störmer–Verlet（蛙跳法）与 Strang 分裂 · Verlet & Strang Splitting

对于可分离哈密顿量 $`H(q, p) = T(p) + V(q)`$，记动能漂移流 $`\varphi_T^h(q,p) = (q + h p,\; p)`$ 与势能踢动流 $`\varphi_V^h(q,p) = (q,\; p + h F(q))`$（其中 $`F(q) = -\nabla_q V(q)`$）。对称二阶 Störmer–Verlet（kick–drift–kick）定义为：

```math
\Psi_2(h) := \varphi_V^{h/2} \circ \varphi_T^{h} \circ \varphi_V^{h/2}.
```

由于 $`\varphi_V, \varphi_T`$ 均为精确哈密顿剪切，$`\Psi_2(h)`$ 严格保辛，且由时间反演对称性 $`\Psi_2(-h) = \Psi_2(h)^{-1}`$ 消去所有偶数阶 BCH 误差项，局部截断误差为 $`O(h^3)`$、全局误差为 $`O(h^2)`$。

### 8.2 四阶 Yoshida 辛组合法（1990）闭合权重推导 · Yoshida-4 Weights Derivation

将三个时间对称的二阶 Verlet 步按对称系数 $`(w_1, w_0, w_1)`$ 复合：

```math
\Psi_4(h) := \Psi_2(w_1 h) \circ \Psi_2(w_0 h) \circ \Psi_2(w_1 h).
```

因对称性 $`\Psi_2(\alpha h) = \exp\!\big(\alpha h X_H + \alpha^3 h^3 E_3 + O(h^5)\big)`$（其中 $`E_3`$ 为三阶 BCH 嵌套交换子误差项），由一阶一致条件与三阶误差精确抵消条件，联立方程组：

```math
2 w_1 + w_0 = 1,
\qquad
2 w_1^3 + w_0^3 = 0.
```

将 $`w_0 = 1 - 2w_1`$ 代入立方方程：$`2 w_1^3 = (2w_1 - 1)^3 \implies 2^{1/3} w_1 = 2 w_1 - 1`$，解得精确封闭解（`crates/sno-core/src/pde.rs` 第 629–631 行）：

```math
w_1 = \frac{1}{2 - 2^{1/3}} \approx 1.3512071919596578,
\qquad
w_0 = -\frac{2^{1/3}}{2 - 2^{1/3}} \approx -1.7024143839193153.
```

因其每一步均为三个保辛映射的复合，$`\Psi_4(h)`$ **严格保辛**且四阶全局收敛（[`scripts/verify_math.py`](../scripts/verify_math.py) 第 26 项实测 Klein–Gordon 收敛阶：**Verlet `2.000`**，**Yoshida4 `3.999`**）。

### 8.3 立方 NLS 的 Strang 保辛分裂与 CFL 步长细分准则 · Strang NLS & CFL Substepping

对非线性 Schrödinger 方程 $`i\psi_t = -\alpha \psi_{xx} + \lambda \lvert\psi\rvert^2 \psi`$，将其拆为非线性局域相旋转流 $`\mathcal{N}^h`$（严格保持每一点模长 $`\lvert\psi_j\rvert^2 = q_j^2 + p_j^2`$ 不变，且 Jacobi 矩阵是 $`2\times 2`$ 旋转矩阵的辛耦合，保 $`U(1)`$ 质量与正则辛形式）与线性动能对称 Verlet 流 $`\mathcal{K}^h`$（`crates/sno-core/src/pde.rs` 第 343–392 行）：

```math
\mathcal{N}^{h/2}\!:\; \psi_j \leftarrow e^{-i \lambda \lvert\psi_j\rvert^2 (h/2)}\psi_j,
\qquad
\Psi_{\mathrm{NLS}}(h) = \mathcal{N}^{h/2} \circ \mathcal{K}_{\mathrm{Verlet}}^h \circ \mathcal{N}^{h/2}.
```

同样嵌套三层 Yoshida 组合即可得 4 阶严保辛、严守恒总质量 $`\mathcal{M}`$ 的 NLS 求解器。为确保显式蛙跳稳定，由离散拉普拉斯最大特征值 $`\lvert \mu_{\max} \rvert = 4/\Delta x^2`$ 给出波动谱半径 $`\lambda_{\max}^{\mathrm{wave}} = 2c/\Delta x`$ 与 Schrödinger 谱半径 $`\lambda_{\max}^{\mathrm{NLS}} = 4\alpha/\Delta x^2`$，Rust 内核自动划分最小子步数 $`n_{\mathrm{sub}} = \lceil \Delta t\,\lambda_{\max} / 0.12 \rceil`$。

---

### 8.4 六阶 Yoshida-6 七级对称组合与李代数阶条件 · Yoshida-6 Composition

在对称 2 阶 Verlet 步 $`\Psi_2(\alpha h) = \exp(\alpha h A + \alpha^3 h^3 C + \alpha^5 h^5 E_5 + O(h^7))`$ 上构造 7 级回文组合 $`\Psi_6(h) = \Psi_2(w_3 h)\Psi_2(w_2 h)\Psi_2(w_1 h)\Psi_2(w_0 h)\Psi_2(w_1 h)\Psi_2(w_2 h)\Psi_2(w_3 h)`$，其中 $`w_0 = 1 - 2(w_1 + w_2 + w_3)`$。令自由李代数中 3 阶项 $`[C]`$ 与全部 5 阶项 $`[E_5]`$、$`[A,[A,C]]`$ 的 BCH 系数为零，得 3 个独立方程（Yoshida 1990 Solution A）：

```math
S_1 = w_0 + 2\sum_{i=1}^{3} w_i = 1,
\qquad
S_3 = w_0^3 + 2\sum_{i=1}^{3} w_i^3 = 0,
\qquad
S_5 = w_0^5 + 2\sum_{i=1}^{3} w_i^5 = 0,
```

连同 $`[A,[A,C]] = 0`$ 数值求得（50 位十进制精度，残差 `< 4e-45`）：
- $`w_0 = +1.31518632068391121888\ldots`$
- $`w_1 = -1.17767998417887100695\ldots`$
- $`w_2 = +0.23557321335935813368\ldots`$
- $`w_3 = +0.78451361047755726382\ldots`$

在非线性 Sine–Gordon 上实测收敛阶为 **`6.002`**，1,000 步相对能量漂移降至 **`2.734e-15`**（接近 `f64` 机器精度底噪，见第 36 与 38 项）。

---

## 9. 定理 ↔ 代码 ↔ 数值验证对照表 · Theorem-to-Code Traceability

| 定理 / 物理对象 · Theorem / Physics | 核心数学结论 · Mathematical Statement | 源码实现 · Implementation | 验证测试 · Verification |
| :--- | :--- | :--- | :--- |
| **正则辛 2-形式与李群不变性** | $`\Phi_{\mathrm{SNO}}^*\omega_0 = \omega_0,\; \det D\Phi = 1`$ | [`python/sno_rs/models/sno.py`](../python/sno_rs/models/sno.py), [`crates/sno-core/src/sno.rs`](../crates/sno-core/src/sno.rs) | `verify_math.py` (`01–05`, `5.55e-16`), `test_math_properties.py`, `cargo test` |
| **精确生成泛函原函数** | $`\nabla_v F_k[v] = \mathcal{G}_k(\sigma_k(\mathcal{G}_k v)) + \mathcal{A}_k v`$ | [`SymplecticFNO1d.forward`](../python/sno_rs/models/sno.py) | `verify_math.py` (`06–07`, `1.26e-11`) |
| **SAFNO 自伴性与奇数不定谱** | 偶数 $`L=2r \implies \lambda_m = \lVert B P\rVert^2 \ge 0`$；奇数对称中层允许任意实符号谱 | [`SelfAdjointLinearFNO1d`](../python/sno_rs/models/safno.py) | `verify_math.py` (`11`, `4.44e-16`), `test_odd_layer_safno_breaks_psd_restriction` |
| **保方差提升初始化** | $`P \sim \mathcal{N}(0, 1/W) \implies \mathbb{E}[\lVert P \rVert_2^2] = 1`$ | [`SelfAdjointLinearFNO1d.__init__`](../python/sno_rs/models/safno.py) | `verify_math.py` (`12`, `1.0072`) |
| **Dirichlet 正交 DST-I & 零渗漏** | $`S^2 = I_M,\; S D_2 S = \operatorname{diag}(\mu_m)`$，端点严格为零 | [`_get_dst_basis`](../python/sno_rs/models/safno.py), [`safno.rs`](../crates/sno-core/src/safno.rs) | `verify_math.py` (`08–10`, `4.33e-15`), `test_math_properties.py` |
| **精确谱折叠与 Autograd 梯度恒等式** | 前向、反向梯度与 $`L`$ 层展开在 `f64` 下误差 `< 3.2e-15` | [`fold_multipliers`](../python/sno_rs/models/safno.py), [`safno.rs`](../crates/sno-core/src/safno.rs) | `verify_math.py` (`13–17, 28–29, 33, 40`) |
| **对称复合、闭式逆与辛特征值成对** | `Strang`/`Yoshida4` 严格时间可逆；特征值 $`\mu \leftrightarrow \mu^{-1}`$ | [`SymplecticFNO1d`](../python/sno_rs/models/sno.py), [`sno.rs`](../crates/sno-core/src/sno.rs) | `verify_math.py` (`30–32`), `test_advanced_features.py` |
| **$U(1)$-等变辛分裂算子** | 同步严格保辛 `< 1.2e-15` 与 Noether 质量守恒 `< 1.9e-14` | [`U1EquivariantSNO1d`](../python/sno_rs/models/u1_sno.py), [`u1_sno.rs`](../crates/sno-core/src/u1_sno.rs) | `verify_math.py` (`34–35`), `test_u1_mass_conservation_symplecticity_and_fast_dst` |
| **SBP 离散能量与五大正则 PDE** | 含 Sine–Gordon 呼吸子孤子；1,000 步漂移 $`< 10^{-8}`$（`Yoshida6`: `2.73e-15`） | [`calculate_energy`](../crates/sno-core/src/pde.rs), [`exact_sine_gordon_breather`](../crates/sno-core/src/pde.rs) | `verify_math.py` (`18–24, 36–37, 39`) |
| **Maxwell `(E, B)` 非正则 vs `(A, E)` 正则** | $`(E, B)`$ 违反 $`\omega_0`$ 速率严格等于解析公式；$`(A, E)`$ 严格保辛并恢复 $`B=cA_x`$ | [`maxwell_eb_from_ae`](../crates/sno-core/src/pde.rs) | `verify_math.py` (`25`, `0.00e+00`) |
| **Yoshida-4 / Yoshida-6 阶条件与收敛阶** | 实测收敛阶 Verlet `2.000` / Yoshida4 `3.999` / Yoshida6 `6.002` | [`step_pde_in_place_len`](../crates/sno-core/src/pde.rs) | `verify_math.py` (`26, 38`) |
| **真实自由度复数参数计数** | 每个 `cfloat` 张量按 `2 * numel` 计数 | [`count_real_parameters`](../python/sno_rs/models/baselines.py) | `verify_math.py` (`27`) |
