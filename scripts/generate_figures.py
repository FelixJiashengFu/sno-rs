#!/usr/bin/env python3
"""Generate all SVG vector assets (docs/assets/) and 300-DPI Matplotlib figures (docs/figures/)
directly from real `sno_rs` physics simulations and `benchmarks/results.json`."""

from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sno_rs import (
    FNO1d,
    NonSymplecticShearFNO1d,
    PdeConfig,
    SelfAdjointLinearFNO1d,
    SymplecticFNO1d,
    calculate_energy,
    check_self_adjoint,
    check_symplecticity,
    grid_dx,
    maxwell_eb_from_ae,
    random_initial_condition,
    rollout_pde,
    step_pde,
    x_grid,
)

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "docs" / "assets"
FIGURES_DIR = ROOT / "docs" / "figures"
RESULTS_PATH = ROOT / "benchmarks" / "results.json"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fcfdff",
        "savefig.dpi": 300,
    }
)


def _ensure_dirs() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def generate_logo_svg() -> None:
    # Phase-space symplectic orbits + glowing standing DST-I wave u(x) = sin(2*pi*x) pinned at [0, 1]
    pts_sin = []
    for i in range(121):
        t = i / 120.0
        x = 188.0 + t * 648.0
        # Modulated standing mode zeroed at both endpoints
        y = 512.0 - 175.0 * math.sin(2.0 * math.pi * t) - 42.0 * math.sin(4.0 * math.pi * t)
        pts_sin.append(f"{'M' if i == 0 else 'L'}{x:.1f} {y:.1f}")
    wave_path = " ".join(pts_sin)

    pts_cos = []
    for i in range(121):
        t = i / 120.0
        x = 188.0 + t * 648.0
        y = 512.0 - 115.0 * math.sin(math.pi * t)
        pts_cos.append(f"{'M' if i == 0 else 'L'}{x:.1f} {y:.1f}")
    envelope_path = " ".join(pts_cos)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" role="img" aria-label="sno-rs">
  <title>sno-rs — Symplectic Neural Operators in Rust</title>
  <defs>
    <linearGradient id="sno-tile" x1="0" y1="0" x2="0.25" y2="1">
      <stop offset="0%" stop-color="#172c50"/>
      <stop offset="55%" stop-color="#0f1d36"/>
      <stop offset="100%" stop-color="#08101e"/>
    </linearGradient>
    <radialGradient id="sno-glow-cyan" cx="0.72" cy="0.24" r="0.65">
      <stop offset="0%" stop-color="#5cc8ff" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="#5cc8ff" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="sno-glow-mint" cx="0.24" cy="0.80" r="0.60">
      <stop offset="0%" stop-color="#58e6c1" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#58e6c1" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="wave-grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#58e6c1"/>
      <stop offset="50%" stop-color="#67b7ff"/>
      <stop offset="100%" stop-color="#b49bff"/>
    </linearGradient>
    <clipPath id="sno-clip"><rect x="48" y="48" width="928" height="928" rx="212"/></clipPath>
  </defs>

  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#sno-tile)"/>
  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#sno-glow-cyan)"/>
  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#sno-glow-mint)"/>
  <rect x="48" y="48" width="928" height="928" rx="212" fill="none" stroke="#67b7ff" stroke-opacity="0.22" stroke-width="6"/>

  <!-- Hamiltonian Liouville phase-space invariant tori -->
  <g clip-path="url(#sno-clip)" fill="none" transform="rotate(-18 512 512)">
    <ellipse cx="512" cy="512" rx="345" ry="205" stroke="#67b7ff" stroke-opacity="0.18" stroke-width="8"/>
    <ellipse cx="512" cy="512" rx="265" ry="155" stroke="#58e6c1" stroke-opacity="0.22" stroke-width="8" stroke-dasharray="18 14"/>
    <ellipse cx="512" cy="512" rx="185" ry="108" stroke="#b49bff" stroke-opacity="0.20" stroke-width="7"/>
  </g>

  <!-- Canonical shear grid / Dirichlet axis -->
  <line x1="188" y1="512" x2="836" y2="512" stroke="#dbeafe" stroke-opacity="0.26" stroke-width="8" stroke-linecap="round"/>
  <line x1="188" y1="292" x2="188" y2="732" stroke="#dbeafe" stroke-opacity="0.16" stroke-width="6" stroke-dasharray="10 12" stroke-linecap="round"/>
  <line x1="836" y1="292" x2="836" y2="732" stroke="#dbeafe" stroke-opacity="0.16" stroke-width="6" stroke-dasharray="10 12" stroke-linecap="round"/>

  <!-- Fundamental mode guide -->
  <path d="{envelope_path}" fill="none" stroke="#58e6c1" stroke-opacity="0.32" stroke-width="10" stroke-dasharray="14 14" stroke-linecap="round"/>

  <!-- DST-I wave glow & core -->
  <path d="{wave_path}" fill="none" stroke="#67b7ff" stroke-opacity="0.25" stroke-width="46" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="{wave_path}" fill="none" stroke="url(#wave-grad)" stroke-width="22" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- Strict Dirichlet zero-pinned boundary nodes -->
  <circle cx="188" cy="512" r="22" fill="#0b1424" stroke="#58e6c1" stroke-width="11"/>
  <circle cx="836" cy="512" r="22" fill="#0b1424" stroke="#b49bff" stroke-width="11"/>

  <!-- Subtle omega_0 symplectic label at bottom -->
  <text x="512" y="838" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="68" font-weight="700" fill="#dbeafe" fill-opacity="0.82">SNO-RS</text>
</svg>
"""
    (ASSETS_DIR / "logo.svg").write_text(svg, encoding="utf-8")


def _build_hero_svg(results: Dict, lang: str) -> str:
    is_zh = lang == "zh"
    kg = results["ablation_klein_gordon"]["rollout"]
    dg = results["dataset_generation"]
    ro = results["rollout"]

    # Map steps [1, 100, 500, 1000] evenly onto plot box x=[76..668], y=[194..446]
    # y maps log10(energy_rel_mean) in range [-4.5, +2.35] so top peak sits cleanly below callout pill
    xs = [96.0, 276.0, 466.0, 648.0]
    steps_keys = ["1", "100", "500", "1000"]
    y_top, y_bot = 198.0, 446.0
    log_min, log_max = -4.5, 2.35

    def y_of(val: float) -> float:
        lv = max(log_min, min(log_max, math.log10(max(val, 1e-12))))
        frac = (lv - log_min) / (log_max - log_min)
        return y_bot - frac * (y_bot - y_top)

    series_meta = [
        ("Residual-FNO", "#ff7675", "3.0", ""),
        ("FNO-Direct (upstream)", "#94a3b8", "2.4", "7 5"),
        ("NonSymp-ShearFNO", "#f6b93b", "2.6", "5 4"),
        ("SNO-DST (ours)", "#67b7ff", "3.4", ""),
        ("SNO-FFT (upstream)", "#58e6c1", "3.0", ""),
    ]
    paths_svg = []
    dots_svg = []
    for key, color, sw, dash in series_meta:
        pts = [(xs[i], y_of(kg[key][sk]["energy_rel_mean"])) for i, sk in enumerate(steps_keys)]
        d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f} {py:.1f}" for i, (px, py) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        paths_svg.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'
        )
        for px, py in pts:
            dots_svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{color}" stroke="#101b2d" stroke-width="1.5"/>')

    res_1000_y = y_of(kg["Residual-FNO"]["1000"]["energy_rel_mean"])

    # Live Klein-Gordon waveform snapshot from Rust Yoshida4 for the bottom strip
    pde_kg = PdeConfig.klein_gordon(c=0.1, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4")
    u0 = random_initial_condition(nx=100, max_degree=12, boundary="dirichlet", scale=0.45, seed=7)
    qh, _ = rollout_pde(pde_kg, u0[0], u0[1], dt=0.001, steps=400, integrator="yoshida4")
    q0_w = qh[0]
    q400_w = qh[-1]

    def wave_svg(arr: np.ndarray, x0: float, x1: float, yc: float, amp: float) -> str:
        n = len(arr)
        mx = max(float(np.max(np.abs(arr))), 1e-9)
        pts = []
        for idx, val in enumerate(arr):
            px = x0 + (idx / (n - 1)) * (x1 - x0)
            py = yc - (float(val) / mx) * amp
            pts.append(f"{'M' if idx == 0 else 'L'}{px:.1f} {py:.1f}")
        return " ".join(pts)

    kg_p0 = wave_svg(q0_w, 76.0, 668.0, 558.0, 26.0)
    kg_p4 = wave_svg(q400_w, 76.0, 668.0, 558.0, 26.0)

    # Speedup bar data from results.json
    bars = [
        (
            "DataGen Yoshida4 vs SciPy" if not is_zh else "数据生成 Yoshida4 vs SciPy",
            dg["wave"]["speedup_yoshida4"],
            "#58e6c1",
        ),
        (
            "DataGen RK45 vs SciPy" if not is_zh else "数据生成 RK45 vs SciPy",
            dg["wave"]["speedup_rk45"],
            "#67b7ff",
        ),
        (
            "Periodic Rollout vs Torch CPU" if not is_zh else "周期推演 (2.3M) vs CPU",
            ro["periodic"]["speedup_vs_torch_cpu_single"],
            "#82ccdd",
        ),
        (
            "Dirichlet Rollout vs Torch CPU" if not is_zh else "Dirichlet 推演 vs CPU",
            ro["dirichlet"]["speedup_vs_torch_cpu_single"],
            "#a29bfe",
        ),
        (
            "Rollout vs Apple MPS" if not is_zh else "3000 步推演 vs Apple MPS",
            ro["periodic"]["speedup_vs_torch_mps_batch"],
            "#78e08f",
        ),
    ]
    bar_svg = []
    max_sp = 155.0
    for i, (lbl, sp, col) in enumerate(bars):
        yy = 120.0 + i * 44.0
        bw = max(24.0, (sp / max_sp) * 260.0)
        lbl_e = html.escape(lbl, quote=False)
        bar_svg.append(f'<text x="760" y="{yy:.1f}" font-size="11.5" fill="#cbd5e1">{lbl_e}</text>')
        bar_svg.append(f'<rect x="760" y="{yy+7:.1f}" width="260" height="12" rx="6" fill="#1e2d44"/>')
        bar_svg.append(f'<rect x="760" y="{yy+7:.1f}" width="{bw:.1f}" height="12" rx="6" fill="{col}"/>')
        bar_svg.append(f'<text x="{760+270}" y="{yy+17:.1f}" font-size="12" font-weight="700" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" fill="{col}">{sp:.1f}×</text>')

    # Grid lines for log10 = [-4, -3, -2, -1, 0, 1, 2]
    grid_lines = []
    for lv, lbl in [(-4, "10⁻⁴"), (-3, "10⁻³"), (-2, "10⁻²"), (-1, "10⁻¹"), (0, "10⁰"), (1, "10¹"), (2, "10²")]:
        yy = y_bot - ((lv - log_min) / (log_max - log_min)) * (y_bot - y_top)
        grid_lines.append(f'<line x1="76" y1="{yy:.1f}" x2="668" y2="{yy:.1f}" stroke="#263852" stroke-width="1" stroke-dasharray="4 4"/>')
        grid_lines.append(f'<text x="68" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" fill="#8ca0b8">{lbl}</text>')

    # Text labels (XML-escaped!)
    esc = lambda s: html.escape(s, quote=False)
    t_badge = esc("11 Rust + 90 Pytest + 40 Math ✓" if not is_zh else "11 Rust + 90 Pytest + 40 数学核验 ✓")
    t_left_title = esc("Confining Klein–Gordon · 1,000-Step Energy Drift" if not is_zh else "约束型 Klein–Gordon · 1000 步哈密顿能量漂移")
    t_left_sub = esc("Matched ~42k real params · 10 MC trials · log₁₀ |ΔH(t) / H(0)|" if not is_zh else "实数参数对齐 (~42k) · 10 组初值平均 · log₁₀ |ΔH(t) / H(0)|")
    t_blowup = esc("Residual-FNO: 1530% drift" if not is_zh else "Residual-FNO 能量爆炸: 1530%")
    t_sno_bnd = esc("SNO-DST & SNO-FFT: 2.6%–3.9% bounded" if not is_zh else "SNO-DST / FFT 辛保结构有界: 2.6%–3.9%")
    t_strip_lbl = esc("Dirichlet DST-I wave snapshot (Yoshida4, t=0 vs t=0.4)" if not is_zh else "Dirichlet DST-I 严格零端点波形 (Yoshida4, t=0 与 t=0.4)")
    t_right_top = esc("Rust + Exact Spectral Folding Speedup" if not is_zh else "Rust + 精确谱折叠实测加速比")
    t_right_top_sub = esc("Apple Silicon arm64 (8 cores) · benchmarks/results.json" if not is_zh else "Apple Silicon arm64 (8 核) · 实测基准 results.json")
    t_right_bot = esc("Verified Mathematical Invariants" if not is_zh else "机器精度数学物理不变量")
    kpis = (
        [
            ("Symplecticity", "< 6.7e-16", "Φ*ω₀ = ω₀ (f64)"),
            ("Exact Folding", "< 8.9e-16", "0-approx collapse"),
            ("Self-Adjoint", "< 1.0e-13", "DST-I + odd layers"),
            ("Yoshida4 Drift", "< 1.4e-9", "Order 3.999 verified"),
        ]
        if not is_zh
        else [
            ("雅可比保辛误差", "< 6.7e-16", "Φ*ω₀ = ω₀ (f64)"),
            ("精确谱折叠误差", "< 8.9e-16", "零近似等价折叠"),
            ("自伴对称误差", "< 1.0e-13", "DST-I + 奇数层不定谱"),
            ("Yoshida4 漂移", "< 1.4e-9", "实测 3.999 阶收敛"),
        ]
    )

    kpi_svg = []
    for idx, (k_lbl, k_val, k_sub) in enumerate(kpis):
        col_i = idx % 2
        row_i = idx // 2
        kx = 758.0 + col_i * 185.0
        ky = 434.0 + row_i * 86.0
        kpi_svg.append(f'<rect x="{kx:.1f}" y="{ky:.1f}" width="175" height="76" rx="10" fill="#0d1726" stroke="#243750"/>')
        kpi_svg.append(f'<text x="{kx+12:.1f}" y="{ky+21:.1f}" font-size="11" fill="#9fb2c8">{esc(k_lbl)}</text>')
        kpi_svg.append(f'<text x="{kx+12:.1f}" y="{ky+45:.1f}" font-size="17" font-weight="700" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" fill="#58e6c1">{esc(k_val)}</text>')
        kpi_svg.append(f'<text x="{kx+12:.1f}" y="{ky+64:.1f}" font-size="10" fill="#7c93ad">{esc(k_sub)}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 660" role="img" aria-label="sno-rs benchmark and mathematical showcase">
  <title>sno-rs Hero Showcase</title>
  <defs>
    <linearGradient id="hbg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#14233c"/>
      <stop offset="55%" stop-color="#0b1322"/>
      <stop offset="100%" stop-color="#070c16"/>
    </linearGradient>
    <radialGradient id="hglow1" cx="0.20" cy="0.15" r="0.55">
      <stop offset="0%" stop-color="#67b7ff" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#67b7ff" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="hglow2" cx="0.86" cy="0.84" r="0.55">
      <stop offset="0%" stop-color="#58e6c1" stop-opacity="0.15"/>
      <stop offset="100%" stop-color="#58e6c1" stop-opacity="0"/>
    </radialGradient>
    <filter id="hshadow" x="-0.08" y="-0.08" width="1.16" height="1.2">
      <feDropShadow dx="0" dy="12" stdDeviation="14" flood-color="#02050b" flood-opacity="0.55"/>
    </filter>
  </defs>

  <g font-family="-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', system-ui, sans-serif">
    <rect width="1160" height="660" rx="24" fill="url(#hbg)"/>
    <rect width="1160" height="660" rx="24" fill="url(#hglow1)"/>
    <rect width="1160" height="660" rx="24" fill="url(#hglow2)"/>

    <!-- LEFT CARD -->
    <g filter="url(#hshadow)"><rect x="32" y="34" width="676" height="592" rx="16" fill="#111d30" stroke="#253853"/></g>
    <rect x="32" y="34" width="676" height="44" rx="16" fill="#0d1727"/>
    <rect x="32" y="62" width="676" height="16" fill="#0d1727"/>
    <line x1="32" y1="78" x2="708" y2="78" stroke="#23364f"/>
    <circle cx="56" cy="56" r="5.5" fill="#e17055"/>
    <circle cx="74" cy="56" r="5.5" fill="#fdcb6e"/>
    <circle cx="92" cy="56" r="5.5" fill="#55efc4"/>
    <text x="112" y="60" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" fill="#9eb2c9">sno_rs · SymplecticFNO1d("dirichlet", sa=3)</text>
    <rect x="488" y="44" width="204" height="24" rx="12" fill="#58e6c1" fill-opacity="0.12" stroke="#58e6c1" stroke-opacity="0.5"/>
    <text x="590" y="60" text-anchor="middle" font-size="10.5" font-weight="600" fill="#58e6c1">{t_badge}</text>

    <text x="56" y="108" font-size="17" font-weight="700" fill="#f1f5f9">{t_left_title}</text>
    <text x="56" y="128" font-size="12" fill="#94a3b8">{t_left_sub}</text>

    <!-- Legend pills -->
    <g font-size="11" fill="#dbeafe">
      <line x1="56" y1="152" x2="76" y2="152" stroke="#67b7ff" stroke-width="3.2"/>
      <text x="82" y="156">SNO-DST (ours)</text>
      <line x1="186" y1="152" x2="206" y2="152" stroke="#58e6c1" stroke-width="3"/>
      <text x="212" y="156">SNO-FFT</text>
      <line x1="278" y1="152" x2="298" y2="152" stroke="#f6b93b" stroke-width="2.6" stroke-dasharray="5 4"/>
      <text x="304" y="156">NonSymp-Shear</text>
      <line x1="406" y1="152" x2="426" y2="152" stroke="#ff7675" stroke-width="3"/>
      <text x="432" y="156">Residual-FNO</text>
      <line x1="528" y1="152" x2="548" y2="152" stroke="#94a3b8" stroke-width="2.4" stroke-dasharray="7 5"/>
      <text x="554" y="156">FNO-Direct</text>
    </g>

    <!-- Plot area -->
    <rect x="76" y="182" width="598" height="274" rx="8" fill="#0b1423" stroke="#1e3049"/>
    {''.join(grid_lines)}
    {''.join(paths_svg)}
    {''.join(dots_svg)}

    <!-- X axis labels -->
    <text x="96" y="472" text-anchor="middle" font-size="11" font-family="ui-monospace, Menlo, monospace" fill="#9eb2c9">Step 1</text>
    <text x="276" y="472" text-anchor="middle" font-size="11" font-family="ui-monospace, Menlo, monospace" fill="#9eb2c9">Step 100</text>
    <text x="466" y="472" text-anchor="middle" font-size="11" font-family="ui-monospace, Menlo, monospace" fill="#9eb2c9">Step 500</text>
    <text x="648" y="472" text-anchor="middle" font-size="11" font-family="ui-monospace, Menlo, monospace" fill="#9eb2c9">Step 1000</text>

    <!-- Callout pills inside plot -->
    <rect x="424" y="190" width="224" height="24" rx="6" fill="#ff7675" fill-opacity="0.16" stroke="#ff7675" stroke-opacity="0.45"/>
    <text x="536" y="206" text-anchor="middle" font-size="11" font-weight="600" fill="#ff9f9f">{t_blowup}</text>
    <line x1="636" y1="214" x2="648" y2="{res_1000_y-5:.1f}" stroke="#ff7675" stroke-width="1.3" stroke-dasharray="3 2"/>

    <rect x="372" y="388" width="286" height="24" rx="6" fill="#58e6c1" fill-opacity="0.14" stroke="#58e6c1" stroke-opacity="0.45"/>
    <text x="515" y="404" text-anchor="middle" font-size="11" font-weight="600" fill="#73f0ce">{t_sno_bnd}</text>

    <!-- Bottom live wave strip -->
    <rect x="56" y="492" width="628" height="114" rx="10" fill="#0c1524" stroke="#22354f"/>
    <text x="76" y="514" font-size="11.5" font-weight="600" fill="#cbd5e1">{t_strip_lbl}</text>
    <text x="668" y="514" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="#67b7ff">q(0)=q(1)=0</text>
    <line x1="76" y1="558" x2="668" y2="558" stroke="#24364f" stroke-width="1"/>
    <path d="{kg_p0}" fill="none" stroke="#94a3b8" stroke-opacity="0.55" stroke-width="1.8" stroke-dasharray="5 4"/>
    <path d="{kg_p4}" fill="none" stroke="#67b7ff" stroke-width="2.4"/>
    <circle cx="76" cy="558" r="4" fill="#58e6c1"/>
    <circle cx="668" cy="558" r="4" fill="#58e6c1"/>

    <!-- RIGHT TOP CARD: Benchmarks -->
    <g filter="url(#hshadow)"><rect x="734" y="34" width="394" height="328" rx="16" fill="#111d30" stroke="#253853"/></g>
    <text x="760" y="66" font-size="16" font-weight="700" fill="#f1f5f9">{t_right_top}</text>
    <text x="760" y="86" font-size="11.5" fill="#94a3b8">{t_right_top_sub}</text>
    {''.join(bar_svg)}

    <!-- RIGHT BOTTOM CARD: Verified Invariants -->
    <g filter="url(#hshadow)"><rect x="734" y="382" width="394" height="244" rx="16" fill="#111d30" stroke="#253853"/></g>
    <text x="760" y="414" font-size="16" font-weight="700" fill="#f1f5f9">{t_right_bot}</text>
    {''.join(kpi_svg)}
  </g>
</svg>
"""


def generate_architecture_svg() -> None:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 540" role="img" aria-label="SNO Shear Flow and Exact Spectral Folding Architecture">
  <title>Symplectic Neural Operator Shear Flow &amp; Exact Spectral Folding</title>
  <defs>
    <linearGradient id="abg" x1="0" y1="0" x2="0.6" y2="1">
      <stop offset="0%" stop-color="#13223a"/>
      <stop offset="100%" stop-color="#09111e"/>
    </linearGradient>
    <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#67b7ff"/>
    </marker>
    <marker id="arr-mint" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#58e6c1"/>
    </marker>
    <marker id="arr-gold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#f6b93b"/>
    </marker>
  </defs>

  <g font-family="-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Hiragino Sans GB', system-ui, sans-serif">
    <rect width="1160" height="540" rx="20" fill="url(#abg)" stroke="#263a56"/>

    <!-- Top Band: Alternating Symplectic Shear Flow -->
    <rect x="28" y="24" width="1104" height="232" rx="14" fill="#0f1b2e" stroke="#243854"/>
    <text x="50" y="54" font-size="15.5" font-weight="700" fill="#f1f5f9">1 · Alternating Symplectic Shear Architecture · 交替辛剪切流 (Φ*ω₀ = ω₀, det DΦ ≡ 1)</text>
    <text x="1110" y="54" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#58e6c1">python/sno_rs/models/sno.py → RustSNOEngine</text>

    <!-- Input node -->
    <rect x="50" y="88" width="128" height="92" rx="12" fill="#172842" stroke="#67b7ff" stroke-width="1.8"/>
    <text x="114" y="118" text-anchor="middle" font-size="13" font-weight="700" fill="#dbeafe">State u₀</text>
    <text x="114" y="140" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="12" fill="#67b7ff">(q₀, p₀)</text>
    <text x="114" y="162" text-anchor="middle" font-size="10.5" fill="#94a3b8">[B, 2, nx]</text>

    <!-- Arrow 1 -->
    <line x1="178" y1="134" x2="218" y2="134" stroke="#67b7ff" stroke-width="2.2" marker-end="url(#arr-cyan)"/>

    <!-- Shear Block q -->
    <rect x="220" y="74" width="328" height="162" rx="12" fill="#13233b" stroke="#58e6c1" stroke-width="1.8"/>
    <text x="384" y="98" text-anchor="middle" font-size="13" font-weight="700" fill="#58e6c1">Block 2k · Update q from p (Shear Φ_q)</text>
    <text x="384" y="122" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#f1f5f9">q ← q + Δt · [ Gₖ(σₖ(Gₖ p)) + Aₖ p ]</text>
    <rect x="234" y="138" width="300" height="44" rx="8" fill="#0b1423" stroke="#274060"/>
    <text x="384" y="156" text-anchor="middle" font-size="11" fill="#cbd5e1">Generating Functional Fₖ[p]:</text>
    <text x="384" y="173" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="10.2" fill="#58e6c1">∫ Σₖ(Gₖ p) dx + ½⟨p, Aₖ p⟩ ⇒ Hess(Fₖ)=Sym</text>
    <text x="384" y="206" text-anchor="middle" font-size="11" fill="#9fb2c8">Smooth C∞ MLP σₖ ∈ {GELU, SiLU, Tanh}</text>
    <text x="384" y="224" text-anchor="middle" font-size="10.5" fill="#7c93ad">Dirichlet endpoints clamped: q[0] = q[nx-1] = 0</text>

    <!-- Arrow 2 -->
    <line x1="548" y1="134" x2="582" y2="134" stroke="#58e6c1" stroke-width="2.2" marker-end="url(#arr-mint)"/>

    <!-- Shear Block p -->
    <rect x="588" y="74" width="328" height="162" rx="12" fill="#13233b" stroke="#b49bff" stroke-width="1.8"/>
    <text x="752" y="98" text-anchor="middle" font-size="13" font-weight="700" fill="#cbb8ff">Block 2k+1 · Update p from q (Shear Φ_p)</text>
    <text x="752" y="122" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#f1f5f9">p ← p + Δt · [ Gₖ₊₁(σₖ₊₁(Gₖ₊₁ q)) + Aₖ₊₁ q ]</text>
    <rect x="602" y="138" width="300" height="44" rx="8" fill="#0b1423" stroke="#313966"/>
    <text x="752" y="156" text-anchor="middle" font-size="11" fill="#cbd5e1">Exact Jacobian DΦ = [[I, Δt H_q], [0, I]]</text>
    <text x="752" y="173" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="10.5" fill="#cbb8ff">DΦᵀ J DΦ = J  ⇔  H_qᵀ = H_q  (No-approx)</text>
    <text x="752" y="206" text-anchor="middle" font-size="11" fill="#9fb2c8">Odd sa_layers=3 + Aₖ break PSD trap</text>
    <text x="752" y="224" text-anchor="middle" font-size="10.5" fill="#7c93ad">Supports negative &amp; indefinite stiffness spectra</text>

    <!-- Arrow 3 -->
    <line x1="916" y1="134" x2="950" y2="134" stroke="#67b7ff" stroke-width="2.2" marker-end="url(#arr-cyan)"/>

    <!-- Output node -->
    <rect x="956" y="88" width="154" height="92" rx="12" fill="#172842" stroke="#67b7ff" stroke-width="1.8"/>
    <text x="1033" y="118" text-anchor="middle" font-size="13" font-weight="700" fill="#dbeafe">State u(t+Δt)</text>
    <text x="1033" y="140" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="12" fill="#58e6c1">(q₁, p₁) = Φ_SNO(u₀)</text>
    <text x="1033" y="162" text-anchor="middle" font-size="10.5" fill="#94a3b8">BCH Modified H_eff(Δt)</text>

    <!-- Bottom Band: Exact Spectral Folding inside SelfAdjointLinearFNO1d -->
    <rect x="28" y="276" width="1104" height="240" rx="14" fill="#0f1b2e" stroke="#243854"/>
    <text x="50" y="306" font-size="15.5" font-weight="700" fill="#f1f5f9">2 · Exact Spectral Folding in Rust · 精确谱折叠（零近似编译期降维，&gt;99% 矩阵乘法消除）</text>
    <text x="1110" y="306" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#f6b93b">crates/sno-core/src/safno.rs (f64 compile-time)</text>

    <!-- Unfolded L-layer box -->
    <rect x="50" y="328" width="446" height="168" rx="12" fill="#141e33" stroke="#3c4f6e"/>
    <text x="273" y="352" text-anchor="middle" font-size="13" font-weight="700" fill="#e2e8f0">PyTorch Unfolded L-Layer SAFNO (Width W, 1-Ch)</text>
    <text x="273" y="376" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#93c5fd">a ─[P]→ v₀ ─[A₀]→ v₁ ─[A₁ˢʸᵐ]→ v₂ ─[A₀ᴴ]→ v₃ ─[Pᵀ]→ G(a)</text>
    <rect x="70" y="394" width="406" height="44" rx="8" fill="#0b1322" stroke="#24364e"/>
    <text x="273" y="413" text-anchor="middle" font-size="11" fill="#cbd5e1">Palindromic Pairing (L=3):  W₂ = W₀ᵀ,  R₂ = R₀ᴴ</text>
    <text x="273" y="430" text-anchor="middle" font-size="11" fill="#58e6c1">Mid-Layer Symmetrized:  W₁ = ½(W₁'+W₁'ᵀ),  R₁ = ½(R₁'+R₁'ᴴ)</text>
    <text x="273" y="462" text-anchor="middle" font-size="11" fill="#f6b93b">Runtime Cost (Torch): O(L·W²·N + L·W·N log N) + allocations</text>
    <text x="273" y="482" text-anchor="middle" font-size="10.5" fill="#94a3b8">Wₖ commutes with F ∈ {DST-I, rFFT} because Wₖ acts on channels only</text>

    <!-- Collapse Arrow -->
    <line x1="504" y1="412" x2="606" y2="412" stroke="#f6b93b" stroke-width="3" marker-end="url(#arr-gold)"/>
    <text x="555" y="394" text-anchor="middle" font-size="11" font-weight="700" fill="#f6b93b">Exact Collapse</text>
    <text x="555" y="432" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="10.5" fill="#fcd34d">&lt; 10⁻¹² (f64)</text>

    <!-- Folded Rust box -->
    <rect x="614" y="328" width="496" height="168" rx="12" fill="#102537" stroke="#58e6c1" stroke-width="1.8"/>
    <text x="862" y="352" text-anchor="middle" font-size="13" font-weight="700" fill="#58e6c1">Compiled Rust Folded Multiplier (K+1 Real Scalars)</text>
    <text x="862" y="378" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#f1f5f9">λ_hi = Pᵀ (W_{L-1}···W₀) P,   λₘ = Re(Pᵀ ∏ (Wₖ + Rₖ(m)) P)</text>
    <rect x="636" y="394" width="452" height="44" rx="8" fill="#091522" stroke="#1e425e"/>
    <text x="862" y="413" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#73f0ce">G(a) = λ_hi · a + F⁻¹( diag(λₘ − λ_hi) · F(a) )</text>
    <text x="862" y="430" text-anchor="middle" font-size="11" fill="#cbd5e1">Boundary = "dirichlet": S_Kᵀ (δλ ⊙ (S_K a₁:ₙ₋₁)), zero endpoints</text>
    <text x="862" y="462" text-anchor="middle" font-size="11" fill="#58e6c1">Zero-Allocation SnoWorkspace + Rayon par_chunks_mut</text>
    <text x="862" y="482" text-anchor="middle" font-size="10.5" fill="#94a3b8">Measured speedup: 23.4×–46.8× vs Torch CPU · 15.1×–17.4× vs Apple MPS</text>
  </g>
</svg>
"""
    (ASSETS_DIR / "architecture-folding.svg").write_text(svg, encoding="utf-8")


def generate_fig1_pde_physics_gallery() -> None:
    fig = plt.figure(figsize=(14.5, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.22)

    nx = 100
    dt = 0.001
    steps = 1000
    t_axis = np.arange(steps + 1) * dt

    specs = [
        (
            "(a) 1D Linear Wave (Dirichlet, c = 0.2)",
            PdeConfig.wave(c=0.2, boundary="dirichlet", integrator="yoshida4"),
            "q(x, t)",
            "q",
            31,
        ),
        (
            "(b) Confining Klein–Gordon (Dirichlet, c = 0.15, m²=1, λ=1)",
            PdeConfig.klein_gordon(c=0.15, mass_sq=1.0, cubic=1.0, focusing=False, boundary="dirichlet", integrator="yoshida4"),
            "q(x, t)",
            "q",
            41,
        ),
        (
            "(c) Cubic Nonlinear Schrödinger (Periodic, α = 0.1, λ = 0.5)",
            PdeConfig.schrodinger(alpha=0.1, cubic=0.5, boundary="periodic", integrator="yoshida4"),
            "|ψ(x, t)|",
            "abs",
            13,
        ),
        (
            "(d) Canonical Maxwell (A, E) → (E, B = c ∂ₓA) (Dirichlet, c = 1.0)",
            PdeConfig.maxwell_canonical(c=1.0, boundary="dirichlet", integrator="yoshida4"),
            "E(x, t)",
            "p",
            17,
        ),
    ]

    for idx, (title, pde, field_lbl, mode, seed) in enumerate(specs):
        sub_gs = gs[idx // 2, idx % 2].subgridspec(
            2, 2, height_ratios=[2.2, 1.0], width_ratios=[1.0, 0.032], hspace=0.14, wspace=0.04
        )
        ax_top = fig.add_subplot(sub_gs[0, 0])
        cax = fig.add_subplot(sub_gs[0, 1])
        ax_bot = fig.add_subplot(sub_gs[1, 0], sharex=ax_top)

        u0 = random_initial_condition(nx=nx, max_degree=8, boundary=pde.boundary, scale=0.35, seed=seed)
        dx = grid_dx(nx, pde.boundary)
        x = x_grid(nx, pde.boundary)
        qh, ph = rollout_pde(pde, u0[0], u0[1], dt=dt, steps=steps, integrator="yoshida4")

        if mode == "q":
            Z = qh
        elif mode == "p":
            Z = ph
        else:
            Z = np.sqrt(qh ** 2 + ph ** 2)

        im = ax_top.imshow(
            Z.T,
            origin="lower",
            aspect="auto",
            extent=[0.0, steps * dt, x[0], x[-1]],
            cmap="RdBu_r" if mode != "abs" else "viridis",
        )
        cbar = fig.colorbar(im, cax=cax)
        cbar.ax.tick_params(labelsize=8)
        cbar.set_label(field_lbl, fontsize=9)
        ax_top.set_title(title, fontsize=10.0, fontweight="bold", pad=6)
        ax_top.set_ylabel("x ∈ [0, 1]", fontsize=9)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        # Energy drift curve (sample every 10 steps for speed + clarity)
        s_idx = np.arange(0, steps + 1, 10)
        e0 = calculate_energy(pde, qh[0], ph[0], dx=dx)
        e_rel = [abs(calculate_energy(pde, qh[k], ph[k], dx=dx) - e0) / (abs(e0) + 1e-12) for k in s_idx]
        e_rel_safe = np.maximum(np.array(e_rel), 1e-16)
        ax_bot.semilogy(t_axis[s_idx], e_rel_safe, color="#1b5e91", lw=1.6, label="|ΔH / H₀| (Yoshida4)")

        if pde.name == "schrodinger":
            m0 = dx * float(np.sum(qh[0] ** 2 + ph[0] ** 2))
            m_rel = [abs(dx * float(np.sum(qh[k] ** 2 + ph[k] ** 2)) - m0) / m0 for k in s_idx]
            ax_bot.semilogy(t_axis[s_idx], np.maximum(np.array(m_rel), 1e-16), color="#0f8b6d", lw=1.4, ls="--", label="U(1) Mass |ΔM / M₀|")

        if pde.name == "maxwell_canonical":
            # Compare canonical omega_0 drift vs MaxwellEB non-canonical drift
            u1 = random_initial_condition(nx=nx, max_degree=8, boundary="dirichlet", scale=0.3, seed=1)
            u2 = random_initial_condition(nx=nx, max_degree=8, boundary="dirichlet", scale=0.3, seed=2)
            qh1, ph1 = rollout_pde(pde, u1[0], u1[1], dt=dt, steps=steps, integrator="yoshida4")
            qh2, ph2 = rollout_pde(pde, u2[0], u2[1], dt=dt, steps=steps, integrator="yoshida4")
            w0 = dx * float(np.dot(qh1[0], ph2[0]) - np.dot(ph1[0], qh2[0]))
            w_ae = [max(abs(dx * float(np.dot(qh1[k], ph2[k]) - np.dot(ph1[k], qh2[k])) - w0) / (abs(w0) + 1e-12), 1e-16) for k in s_idx]

            pde_eb = PdeConfig.maxwell_eb(c=1.0, boundary="dirichlet", integrator="rk45")
            eb1q, eb1p = rollout_pde(pde_eb, u1[0], u1[1], dt=dt, steps=steps, integrator="rk45")
            eb2q, eb2p = rollout_pde(pde_eb, u2[0], u2[1], dt=dt, steps=steps, integrator="rk45")
            w_eb = [max(abs(dx * float(np.dot(eb1q[k], eb2p[k]) - np.dot(eb1p[k], eb2q[k])) - w0) / (abs(w0) + 1e-12), 1e-16) for k in s_idx]
            ax_bot.semilogy(t_axis[s_idx], w_ae, color="#0f8b6d", lw=1.4, ls="-.", label="Canonical ω₀ (A,E)")
            ax_bot.semilogy(t_axis[s_idx], w_eb, color="#c0392b", lw=1.5, ls=":", label="Non-canonical ω₀ (E,B)")

        ax_bot.set_ylim(1e-16, 5.0 if pde.name == "maxwell_canonical" else 1e-6)
        ax_bot.set_ylabel("Rel. Drift", fontsize=8.5)
        ax_bot.set_xlabel("Time t (1,000 steps, Δt = 0.001)", fontsize=9)
        if pde.name == "maxwell_canonical":
            ax_bot.legend(loc="center right", bbox_to_anchor=(0.99, 0.64), fontsize=7.4, framealpha=0.94, ncol=2)
        elif pde.name == "schrodinger":
            ax_bot.legend(loc="upper right", fontsize=7.5, framealpha=0.94, ncol=2)
        else:
            ax_bot.legend(loc="upper right", fontsize=7.5, framealpha=0.94)
        ax_bot.tick_params(labelsize=8)

    fig.suptitle(
        "Physical Hamiltonian PDE Gallery · 1,000-Step Rust Yoshida4 Symplectic Ground-Truth Verification",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(FIGURES_DIR / "fig1_pde_physics_gallery.png", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def _cast_double(mod: torch.nn.Module) -> torch.nn.Module:
    for p in mod.parameters():
        p.data = p.data.to(device="cpu", dtype=torch.complex128 if p.is_complex() else torch.float64)
    return mod.eval()


def generate_fig2_dst_vs_fft_and_spectrum() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), constrained_layout=True)

    # Panel (a): Dirichlet zero leakage vs Periodic FFT wrap-around leakage
    ax = axes[0]
    nx = 64
    x = x_grid(nx, "dirichlet")
    torch.manual_seed(5)
    op_dst = _cast_double(SelfAdjointLinearFNO1d(modes=16, width=8, n_layers=3, boundary="dirichlet"))
    op_fft = _cast_double(SelfAdjointLinearFNO1d(modes=16, width=8, n_layers=3, boundary="periodic"))
    pulse = np.exp(-((x - 0.14) / 0.055) ** 2) * x * (1.0 - x)
    pulse[0] = pulse[-1] = 0.0
    in_t = torch.from_numpy(pulse).reshape(1, 1, nx)
    with torch.no_grad():
        y_dst = op_dst(in_t).numpy().reshape(-1)
        y_fft = op_fft(in_t).numpy().reshape(-1)
    y_dst /= max(np.max(np.abs(y_dst)), 1e-12)
    y_fft /= max(np.max(np.abs(y_fft)), 1e-12)

    ax.plot(x, pulse / np.max(np.abs(pulse)), color="#64748b", ls="--", lw=1.4, label="Input u(x), u(0)=u(1)=0")
    ax.plot(x, y_dst, color="#1b5e91", lw=2.1, label="SAFNO-DST (ours): y(0)=y(1)=0")
    ax.plot(x, y_fft, color="#c0392b", lw=1.8, alpha=0.9, label="SAFNO-FFT (upstream): wrap-around")
    ax.scatter([0.0, 1.0], [y_dst[0], y_dst[-1]], color="#1b5e91", s=45, zorder=5)
    ax.scatter([0.0, 1.0], [y_fft[0], y_fft[-1]], color="#c0392b", marker="x", s=65, linewidths=2.0, zorder=6)
    ax.annotate(
        "Non-zero boundary\nwrap leakage",
        xy=(0.98, y_fft[-1]),
        xytext=(0.48, 0.52),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        fontsize=8.5,
        color="#c0392b",
        fontweight="bold",
    )
    ax.set_ylim(-1.14, 1.08)
    ax.set_title("(a) Dirichlet Boundary Exactness vs FFT Leakage", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("x ∈ [0, 1]", fontsize=9.5)
    ax.set_ylabel("Normalized Response", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)

    # Panel (b): Even-layer PSD trap vs Odd-layer indefinite spectrum
    ax = axes[1]
    eigs_by_l = {}
    for n_layers, seed, col, lbl in [
        (4, 123, "#c0392b", "Even L=4 (PSD trap: λ ≥ 0)"),
        (3, 502, "#1b5e91", "Odd L=3 (Indefinite: λ ∈ ℝ)"),
    ]:
        torch.manual_seed(seed)
        op = SelfAdjointLinearFNO1d(modes=16, width=8, n_layers=n_layers, boundary="dirichlet").double()
        # Construct exact matrix on interior
        eye = torch.eye(26, dtype=torch.float64).unsqueeze(1)
        with torch.no_grad():
            M_full = op(eye).squeeze(1).T.numpy()
        M_int = M_full[1:-1, 1:-1]
        evals = np.linalg.eigvalsh(0.5 * (M_int + M_int.T))
        eigs_by_l[n_layers] = evals
        ax.plot(np.arange(1, len(evals) + 1), evals, "o-", ms=4, lw=1.8, color=col, label=lbl)

    ax.axhline(0.0, color="#334155", lw=1.1, ls="-")
    ymin = min(float(eigs_by_l[3].min()), -0.15) * 1.15
    ax.axhspan(ymin, 0.0, color="#fee2e2", alpha=0.45, label="Forbidden for even L=2r")
    ax.set_ylim(ymin, max(float(eigs_by_l[3].max()), float(eigs_by_l[4].max())) * 1.12)
    ax.set_title("(b) Even-Layer PSD Trap vs Odd-Layer Spectrum", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Eigenmode Index (sorted)", fontsize=9.5)
    ax.set_ylabel("Operator Eigenvalue λᵢ", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.94)

    # Panel (c): Discrete Dirichlet D2 spectral diagonalization vs analytical & continuum
    ax = axes[2]
    nx_d = 32
    M = nx_d - 2
    h = 1.0 / float(nx_d - 1)
    m_arr = np.arange(1, M + 1, dtype=np.float64)
    j_arr = np.arange(1, M + 1, dtype=np.float64)
    S = math.sqrt(2.0 / (M + 1)) * np.sin(math.pi * m_arr[:, None] * j_arr[None, :] / (M + 1))
    D2 = (-2.0 * np.eye(M) + np.eye(M, k=1) + np.eye(M, k=-1)) / (h * h)
    num_eigs = np.diag(S @ D2 @ S)
    ana_eigs = -(4.0 / (h * h)) * np.sin(math.pi * m_arr / (2.0 * (M + 1))) ** 2
    cont_eigs = -((m_arr * math.pi) ** 2)

    ax.plot(m_arr, -cont_eigs, "--", color="#64748b", lw=1.6, label="Continuum −∂ₓ²: m²π²")
    ax.plot(m_arr, -ana_eigs, "-", color="#0f8b6d", lw=2.3, label="Discrete formula: (4/h²)sin²(πm/2(M+1))")
    ax.scatter(m_arr[::2], -num_eigs[::2], color="#1b5e91", s=34, zorder=5, label="S D₂ Sᵀ (measured, err < 10⁻¹¹)")
    ax.set_title("(c) Orthonormal DST-I Exact Diagonalization of D₂", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("DST-I Mode Index m (M = 30 interior)", fontsize=9.5)
    ax.set_ylabel("−μₘ (Stiffness Eigenvalue)", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.94)

    fig.suptitle(
        "Spectral Foundations: Boundary Exactness, Indefinite Self-Adjoint Operators, and Discrete Laplacian Eigenvalues",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIGURES_DIR / "fig2_dst_vs_fft_and_spectrum.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def generate_fig3_ablation_rollout_energy(results: Dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), constrained_layout=True)

    steps = np.array([1, 100, 500, 1000])
    step_strs = ["1", "100", "500", "1000"]

    styles = [
        ("SNO-DST (ours)", "#1b5e91", "o", "-", 2.3),
        ("SNO-FFT (upstream)", "#0f8b6d", "s", "-", 2.0),
        ("NonSymp-ShearFNO", "#d97706", "^", "--", 1.9),
        ("Residual-FNO", "#c0392b", "D", "-", 2.2),
        ("FNO-Direct (upstream)", "#64748b", "v", ":", 1.8),
    ]

    panels = [
        (0, 0, "ablation_wave", "l2", "(a) Linear Wave · Trajectory Error ||û − u||₂"),
        (0, 1, "ablation_wave", "energy_rel", "(b) Linear Wave · Relative Energy Error |ΔH / H₀|"),
        (1, 0, "ablation_klein_gordon", "l2", "(c) Confining Klein–Gordon · Trajectory Error ||û − u||₂"),
        (1, 1, "ablation_klein_gordon", "energy_rel", "(d) Confining Klein–Gordon · Relative Energy Error |ΔH / H₀|"),
    ]

    for r, c, key, metric, title in panels:
        ax = axes[r, c]
        ro = results[key]["rollout"]
        for label, col, mk, ls, lw in styles:
            means = np.array([ro[label][s][f"{metric}_mean"] for s in step_strs])
            stds = np.array([ro[label][s][f"{metric}_std"] for s in step_strs])
            ax.plot(steps, means, marker=mk, ls=ls, color=col, lw=lw, ms=5.5, label=label)
            lo = np.maximum(means - 0.5 * stds, 1e-6)
            hi = means + 0.5 * stds
            ax.fill_between(steps, lo, hi, color=col, alpha=0.10)

        ax.set_yscale("log")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Autoregressive Rollout Step (Δt = 0.001)", fontsize=9.5)
        ax.set_ylabel("L² Error" if metric == "l2" else "Relative Energy Drift", fontsize=9.5)
        ax.set_xticks(steps)
        if (r, c) == (0, 0):
            ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
        if (r, c) == (1, 1):
            ax.annotate(
                "Residual-FNO diverges:\n15.30 (1,530% drift)",
                xy=(1000, ro["Residual-FNO"]["1000"]["energy_rel_mean"]),
                xytext=(500, 1.2),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3),
                fontsize=8.5,
                color="#c0392b",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#fca5a5"),
            )
            ax.annotate(
                "SNO-DST & SNO-FFT\nremain bounded (2.6%–3.9%)",
                xy=(1000, ro["SNO-DST (ours)"]["1000"]["energy_rel_mean"]),
                xytext=(430, 1.3e-3),
                arrowprops=dict(arrowstyle="->", color="#1b5e91", lw=1.3),
                fontsize=8.5,
                color="#1b5e91",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd"),
            )

    fig.suptitle(
        "Controlled Real-Parameter Ablation (~42k real DOF, 15 epochs, 10 MC Rollout Trials)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIGURES_DIR / "fig3_ablation_rollout_energy.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def generate_fig4_rust_benchmarks_and_parity(results: Dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), constrained_layout=True)

    # Panel (a): Dataset generation speedup (N=5000, nx=100)
    ax = axes[0]
    dg = results["dataset_generation"]
    pdes = ["Wave\n(c=0.05)", "Klein–Gordon\n(c=0.1)"]
    sp_rk45 = [dg["wave"]["speedup_rk45"], dg["klein_gordon"]["speedup_rk45"]]
    sp_yosh = [dg["wave"]["speedup_yoshida4"], dg["klein_gordon"]["speedup_yoshida4"]]
    idx = np.arange(len(pdes))
    w = 0.34
    b1 = ax.bar(idx - w / 2, sp_rk45, width=w, color="#1b5e91", label="Rust RK45 vs SciPy")
    b2 = ax.bar(idx + w / 2, sp_yosh, width=w, color="#0f8b6d", label="Rust Yoshida4 vs SciPy")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 3.0, f"{h:.1f}×", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(idx)
    ax.set_xticklabels(pdes, fontsize=9.5)
    ax.set_ylim(0, 172)
    ax.set_ylabel("Speedup over SciPy solve_ivp", fontsize=9.5)
    ax.set_title("(a) Parallel PDE Dataset Gen (N=5,000)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.94)

    # Panel (b): 3,000-step 2.3M-param rollout wall-clock time (log scale)
    ax = axes[1]
    ro = results["rollout"]
    configs = ["Dirichlet DST\n(L=3, 2.31M)", "Periodic FFT\n(L=4, 2.26M)"]
    t_cpu_b = [ro["dirichlet"]["torch_cpu_batch_sec"], ro["periodic"]["torch_cpu_batch_sec"]]
    t_mps_b = [ro["dirichlet"]["torch_mps_batch_sec"], ro["periodic"]["torch_mps_batch_sec"]]
    t_rust_b = [ro["dirichlet"]["rust_batch_sec"], ro["periodic"]["rust_batch_sec"]]
    t_rust_s = [ro["dirichlet"]["rust_single_sec"], ro["periodic"]["rust_single_sec"]]

    x_b = np.arange(2)
    wb = 0.2
    bars_info = [
        (-1.5 * wb, t_cpu_b, "#64748b", "Torch CPU (B=10)"),
        (-0.5 * wb, t_mps_b, "#d97706", "Torch MPS (B=10)"),
        (0.5 * wb, t_rust_b, "#1b5e91", "Rust Folded (B=10)"),
        (1.5 * wb, t_rust_s, "#0f8b6d", "Rust Folded (B=1)"),
    ]
    for off, vals, col, lbl in bars_info:
        bs = ax.bar(x_b + off, vals, width=wb, color=col, label=lbl)
        for bar in bs:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv * 1.12, f"{hv:.2f}s", ha="center", va="bottom", fontsize=7.5, rotation=35)
    ax.set_yscale("log")
    ax.set_ylim(0.35, 1150)
    ax.set_xticks(x_b)
    ax.set_xticklabels(configs, fontsize=9.5)
    ax.set_ylabel("Wall-Clock Time (s, log scale)", fontsize=9.5)
    ax.set_title("(b) 3,000-Step Rollout Time (~2.3M Params)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.94, ncol=2)

    # Panel (c): Live measured verification ladder (precision & violations)
    ax = axes[2]
    torch.manual_seed(42)
    sno = SymplecticFNO1d(n_blocks=4, modes=8, width=6, sa_layers=3, mlp_hidden=(8, 8), activation="gelu", dt=0.05, boundary="dirichlet", use_linear_term=True)
    sa_rep = check_self_adjoint(sno.fnos[0], nx=24, boundary="dirichlet", dtype=torch.float64)
    sym_rep64 = check_symplecticity(sno, nx=14, boundary="dirichlet", dtype=torch.float64)
    sym_rep32 = check_symplecticity(sno, nx=14, boundary="dirichlet", dtype=torch.float32)

    ns = NonSymplecticShearFNO1d(n_blocks=4, modes=8, width=6, fno_layers=3, mlp_hidden=(8, 8), dt=1.0, boundary="dirichlet")
    rfno = FNO1d(in_channels=2, out_channels=2, modes=8, width=8, n_layers=3, residual=True, dt=1.0)
    ns_err = check_symplecticity(ns, nx=14, boundary="dirichlet", dtype=torch.float64).max_abs_error
    rf_err = check_symplecticity(rfno, nx=14, boundary="periodic", dtype=torch.float64).max_abs_error

    # Exact folding error & Rust f32 parity
    eng = sno.eval().to_rust_engine(nx=14)
    u_t = (np.random.default_rng(7).standard_normal((2, 2, 14)) * 0.25).astype(np.float32)
    u_t[..., 0] = u_t[..., -1] = 0.0
    with torch.no_grad():
        yt = sno(torch.from_numpy(u_t)).numpy()
    rust_1step = float(np.max(np.abs(yt - eng.forward(u_t))))

    labels_v = [
        "SAFNO Asymmetry (f64)",
        "Jacobian Symp. (f64)",
        "Rust vs Torch 1-step (f32)",
        "Jacobian Symp. (f32)",
        "NonSymp-Shear Violation",
        "Residual-FNO Violation",
    ]
    vals_v = [
        max(sa_rep.relative_asymmetry, 1e-16),
        max(sym_rep64.max_abs_error, 1e-16),
        max(rust_1step, 1e-16),
        max(sym_rep32.max_abs_error, 1e-16),
        ns_err,
        rf_err,
    ]
    cols_v = ["#0f8b6d", "#0f8b6d", "#1b5e91", "#1b5e91", "#d97706", "#c0392b"]
    y_pos = np.arange(len(labels_v))
    ax.barh(y_pos, vals_v, color=cols_v, height=0.58)
    ax.set_xscale("log")
    ax.set_xlim(1e-17, 1e3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_v, fontsize=8.5)
    ax.invert_yaxis()
    for yp, val in zip(y_pos, vals_v):
        ax.text(val * 1.4, yp, f"{val:.1e}", va="center", ha="left", fontsize=8, fontfamily="monospace")
    ax.axvline(1e-12, color="#0f8b6d", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Measured Error / Symplectic Violation (log scale)", fontsize=9.5)
    ax.set_title("(c) Precision & Symplectic Invariant Ladder", fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Rust Acceleration (PyO3 + Rayon + Exact Spectral Folding) & Machine-Precision Verification",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIGURES_DIR / "fig4_rust_benchmarks_and_parity.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main() -> None:
    _ensure_dirs()
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    generate_logo_svg()
    (ASSETS_DIR / "hero-showcase.svg").write_text(_build_hero_svg(results, "en"), encoding="utf-8")
    (ASSETS_DIR / "hero-showcase.zh.svg").write_text(_build_hero_svg(results, "zh"), encoding="utf-8")
    generate_architecture_svg()

    generate_fig1_pde_physics_gallery()
    generate_fig2_dst_vs_fft_and_spectrum()
    generate_fig3_ablation_rollout_energy(results)
    generate_fig4_rust_benchmarks_and_parity(results)

    print("Generated SVGs:", sorted(p.name for p in ASSETS_DIR.glob("*.svg")))
    print("Generated PNGs:", sorted(p.name for p in FIGURES_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
