#!/usr/bin/env python3
"""
Generate self-contained offline 11-tab interactive Plotly dashboard:
  research/reports/density_matrix_comparison_interactive.html
Bundles local plotly.js-dist-min (4.3.1) inline with zero external network dependencies.
"""

from __future__ import annotations

import csv
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(HERE, "data")
CSV_DIR = os.path.join(DATA_DIR, "csv")
REPORT_DIR = os.path.join(HERE, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

PLOTLY_JS_PATH = os.path.join(ROOT, ".cache", "js", "node_modules", "plotly.js-dist-min", "plotly.min.js")


def load_csv(name: str) -> list[dict]:
    with open(os.path.join(CSV_DIR, name), newline="") as f:
        return list(csv.DictReader(f))


def build_compact_payload() -> dict:
    with open(os.path.join(DATA_DIR, "density_matrix_comparison_results.json")) as f:
        master = json.load(f)

    # Compact n_scans (main_U75_V0.5 across r10/r11/r20/r21/r30 + multi_curves)
    n_rows_all = load_csv("density_matrix_comparison_n_scan.csv")
    main_by_r: dict[str, list[dict]] = {}
    multi_by_sweep: dict[str, list[dict]] = {}
    keep_n_cols = [
        "n", "sc", "Delta0", "DeltaS", "mu", "eGS", "eN", "n_plus", "n_minus",
        "spin_W_AB", "spin_P_11", "spin_q_dil",
        "spin_A_C", "spin_A_F_opt", "spin_A_F_sing", "spin_A_chi_DC", "spin_A_S_CHSH", "spin_A_D_discord", "spin_A_I_AB",
        "spin_B_C", "spin_B_F_opt", "spin_B_F_sing", "spin_B_chi_DC", "spin_B_S_CHSH", "spin_B_D_discord", "spin_B_I_AB", "spin_B_E_F",
        "spin_B_Y_C", "spin_B_Y_E", "spin_B_F_overall",
        "spin_A_dSC_C", "spin_B_dSC_C", "spin_B_dSC_F_opt", "spin_B_dSC_chi_DC", "spin_B_dSC_D_discord", "spin_dSC_P_11",
        "band_W_AB", "band_P_11", "band_q_dil",
        "band_A_C", "band_A_F_opt", "band_A_chi_DC", "band_A_S_CHSH", "band_A_D_discord",
        "band_B_C", "band_B_F_opt", "band_B_chi_DC", "band_B_S_CHSH", "band_B_D_discord", "band_B_Y_C",
        "band_B_dSC_C", "band_B_dSC_F_opt", "band_B_dSC_chi_DC",
    ]
    # Note: csv column for dSC_P11 is spin_dSC_P11 (let's handle safe conversion)
    for r in n_rows_all:
        sw = r["sweep"]
        item = {}
        for k in r:
            if k in ("sweep", "r_label", "rx", "ry", "lam_cont", "E_min"):
                continue
            v = r[k]
            if k == "sc":
                item[k] = (v == "True")
            else:
                try:
                    item[k] = round(float(v), 6)
                except ValueError:
                    item[k] = v
        if sw == "main_U75_V0.5":
            rl = r["r_label"]
            main_by_r.setdefault(rl, []).append(item)
        else:
            multi_by_sweep.setdefault(sw, []).append(item)

    # Open systems compact index: group by benchmark|r_label|basis|channel|bath
    os_rows = load_csv("density_matrix_comparison_open_systems.csv")
    os_series: dict[str, dict] = {}
    for r in os_rows:
        key = f"{r['benchmark']}|{r['r_label']}|{r['basis']}|{r['channel']}|{r['bath']}"
        if key not in os_series:
            os_series[key] = {
                "t": [], "A_C": [], "B_C": [], "A_F": [], "B_F": [],
                "A_chi": [], "B_chi": [], "A_S": [], "B_S": [], "A_Uhl": [], "B_Uhl": [],
                "MB_P11": [], "MB_C11": [], "MB_YC": [], "MB_Fov": [],
            }
        s = os_series[key]
        s["t"].append(round(float(r["t"]), 3))
        s["A_C"].append(round(float(r["A_C"]), 5))
        s["B_C"].append(round(float(r["B_C"]), 5))
        s["A_F"].append(round(float(r["A_F_opt"]), 5))
        s["B_F"].append(round(float(r["B_F_opt"]), 5))
        s["A_chi"].append(round(float(r["A_chi_DC"]), 5))
        s["B_chi"].append(round(float(r["B_chi_DC"]), 5))
        s["A_S"].append(round(float(r["A_S_CHSH"]), 5))
        s["B_S"].append(round(float(r["B_S_CHSH"]), 5))
        s["A_Uhl"].append(round(float(r["A_uhlmann_init"]), 5))
        s["B_Uhl"].append(round(float(r["B_uhlmann_init"]), 5))
        s["MB_P11"].append(round(float(r["MB_P11_t"]), 6))
        s["MB_C11"].append(round(float(r["MB_C11_t"]), 5))
        s["MB_YC"].append(round(float(r["MB_Y_C_t"]), 6))
        s["MB_Fov"].append(round(float(r["MB_F_overall_t"]), 5))

    return {
        "meta": master["meta"],
        "benchmarks": master["benchmarks"],
        "n_main_by_r": main_by_r,
        "n_multi": multi_by_sweep,
        "n_summary": master["n_scans"]["summary"],
        "vso": master["vso_u_scans"]["vso"],
        "u": master["vso_u_scans"]["u"],
        "r_profiles": master["r_profiles"],
        "open_systems_meta": {
            "max_cptp_err": master["open_systems"]["max_cptp_err"],
            "min_eig_all": master["open_systems"]["min_eig_all"],
        },
        "open_series": os_series,
        "qa": master["qa_and_convergence"],
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Approach A vs. Approach B Density Matrix Comparison — Interactive Dashboard</title>
<style>
  :root {
    --bg: #f4f6fa;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #cbd5e1;
    --accent: #1d4ed8;
    --accent-soft: #dbeafe;
    --teal: #0f766e;
    --orange: #ea580c;
    --red: #b91c1c;
    --green: #15803d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.45;
  }
  header {
    background: linear-gradient(120deg, #0f172a, #1e3a8a 60%, #0f766e);
    color: #fff; padding: 18px 26px; box-shadow: 0 2px 10px rgba(15,23,42,0.18);
  }
  header h1 { margin: 0 0 6px; font-size: 1.32rem; letter-spacing: -0.01em; }
  header p { margin: 0; font-size: 0.88rem; color: #cbd5e1; }
  .badge-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .badge {
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.25);
    padding: 3px 9px; border-radius: 999px; font-size: 0.76rem; color: #f1f5f9;
  }
  nav.tabs {
    display: flex; flex-wrap: wrap; gap: 6px; padding: 10px 20px;
    background: #ffffff; border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 50;
  }
  nav.tabs button {
    border: 1px solid var(--border); background: #f8fafc; color: var(--ink);
    padding: 7px 11px; border-radius: 6px; cursor: pointer; font-size: 0.81rem; font-weight: 600;
    transition: all 0.15s ease;
  }
  nav.tabs button:hover { background: var(--accent-soft); border-color: var(--accent); }
  nav.tabs button.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  main { padding: 18px 22px 42px; max-width: 1520px; margin: 0 auto; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-bottom: 16px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }
  @media (max-width: 1020px) { .grid-2, .grid-3, .grid-4 { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 15px 17px; box-shadow: 0 1px 4px rgba(15,23,42,0.04); margin-bottom: 16px;
  }
  .card h2, .card h3 { margin: 0 0 8px; font-size: 1.02rem; color: #0f172a; }
  .kpi {
    background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 11px 13px;
  }
  .kpi .lbl { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 1.24rem; font-weight: 700; color: #0f172a; margin-top: 2px; }
  .kpi .sub { font-size: 0.76rem; color: var(--muted); margin-top: 2px; }
  .controls {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
    background: #f8fafc; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 14px; margin-bottom: 14px;
  }
  .controls label { font-size: 0.82rem; font-weight: 600; color: var(--muted); display: flex; align-items: center; gap: 6px; }
  .controls select, .controls input[type="text"] {
    padding: 5px 8px; border: 1px solid #94a3b8; border-radius: 5px; background: #fff; font-size: 0.83rem; color: var(--ink);
  }
  .plot-box { width: 100%; height: 430px; }
  .plot-box-tall { width: 100%; height: 490px; }
  .callout {
    border-left: 4px solid var(--accent); background: #eff6ff; padding: 10px 14px;
    border-radius: 0 8px 8px 0; font-size: 0.87rem; margin-bottom: 14px;
  }
  .callout.warn { border-left-color: var(--orange); background: #fff7ed; }
  .callout.good { border-left-color: var(--green); background: #f0fdf4; }
  table.data-table { width: 100%; border-collapse: collapse; font-size: 0.80rem; }
  table.data-table th, table.data-table td {
    border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: right; white-space: nowrap;
  }
  table.data-table th {
    background: #f1f5f9; color: #0f172a; font-weight: 700; position: sticky; top: 0; text-align: right; cursor: pointer;
  }
  table.data-table th:first-child, table.data-table td:first-child { text-align: left; }
  table.data-table tr:hover td { background: #eff6ff; }
  .table-wrap { max-height: 490px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
  code { background: #e2e8f0; padding: 1px 5px; border-radius: 4px; font-size: 0.84em; }
</style>
</head>
<body>

<header>
  <h1>Approach A (&rho;<sup>corr</sup>) vs. Approach B (&rho;<sup>(1,1)</sup>): Hirsch&ndash;Hubbard&ndash;Rashba Quantum Information &amp; Open-System Comparison</h1>
  <p>Exact 16&times;16 Fock decomposition, 4&times;4 Pfaffian Wick projection, Spin vs. Helicity-Band bases, Werner/LU-Werner geometry, QPT/Lifshitz derivatives, &amp; CPTP dynamics</p>
  <div class="badge-bar">
    <span class="badge">Offline Self-Contained Plotly.js 4.3.1</span>
    <span class="badge">9 Benchmarks &times; 3 Separations</span>
    <span class="badge">16&times;16 Fock Error &le; 1.44&times;10<sup>-16</sup></span>
    <span class="badge">G0&ndash;G11 Gauge Error &le; 4.03&times;10<sup>-16</sup></span>
    <span class="badge">CPTP Trace Error &le; 2.22&times;10<sup>-16</sup></span>
  </div>
</header>

<nav class="tabs" id="tab-nav">
  <button class="active" data-tab="tab1">1. Overview &amp; Theorem</button>
  <button data-tab="tab2">2. Tomography &amp; Werner/LU</button>
  <button data-tab="tab3">3. Filling Phase Diagram</button>
  <button data-tab="tab4">4. V<sub>SO</sub> &amp; U Scans</button>
  <button data-tab="tab5">5. QPT &amp; Lifshitz Derivatives</button>
  <button data-tab="tab6">6. SC Contrast &amp; Yield</button>
  <button data-tab="tab7">7. 2D Lattice &amp; r=0.25a Fix</button>
  <button data-tab="tab8">8. Teleportation, DC &amp; Discord</button>
  <button data-tab="tab9">9. Open Systems (5 Channels)</button>
  <button data-tab="tab10">10. Convergence &amp; Gauges</button>
  <button data-tab="tab11">11. Searchable Matrix &amp; Q1&ndash;Q15</button>
</nav>

<main>
  <!-- TAB 1 -->
  <section id="tab1" class="tab-panel active">
    <div class="callout good">
      <strong>Exact Algebraic Equivalence Theorem (verified to &le; 1.44&times;10<sup>-16</sup> across all benchmarks):</strong>
      On orthogonal Wannier/spin modes, the full 16&times;16 two-site fermionic state decomposes cleanly into particle-number sectors
      <em>(n<sub>A</sub>, n<sub>B</sub>)</em>. Approach A (two-particle Green&rsquo;s function RDM <code>&rho;<sup>corr</sup></code>) is ALWAYS PSD with
      <code>W<sub>AB</sub> &rho;<sup>corr</sup> = P<sub>11</sub> &rho;<sup>(1,1)</sup> + (&rho;<sub>A</sub><sup>(1,2)</sup> &otimes; I<sub>2</sub>) + (I<sub>2</sub> &otimes; &rho;<sub>B</sub><sup>(2,1)</sup>) + P<sub>22</sub> I<sub>4</sub></code>,
      where <code>W<sub>AB</sub> = &lang;n<sub>A</sub>n<sub>B</sub>&rang; = P<sub>11</sub> + 2(P<sub>12</sub>+P<sub>21</sub>) + 4 P<sub>22</sub></code>.
      Consequently, <code>T<sup>corr</sup> = (P<sub>11</sub>/W<sub>AB</sub>) T<sup>(1,1)</sup></code> and <code>C(&rho;<sup>corr</sup>) &le; (P<sub>11</sub>/W<sub>AB</sub>) C(&rho;<sup>(1,1)</sup>) &le; C(&rho;<sup>(1,1)</sup>)</code>!
    </div>
    <div class="controls">
      <label>Benchmark: <select id="t1-bench"></select></label>
      <label>Separation: <select id="t1-sep"><option value="r10">r=(1,0)</option><option value="r11">r=(1,1)</option><option value="r20">r=(2,0)</option></select></label>
      <label>Basis: <select id="t1-basis"><option value="spin">Spin</option><option value="band">Helicity Band</option></select></label>
    </div>
    <div class="grid-4" id="t1-kpis"></div>
    <div class="grid-2">
      <div class="card"><h3>Exact 16&times;16 Fock Sector Weights P(n<sub>A</sub>, n<sub>B</sub>)</h3><div id="p1-fock" class="plot-box"></div></div>
      <div class="card"><h3>Approach A vs. Approach B Across All 9 Benchmarks (r=(1,0))</h3><div id="p1-bench" class="plot-box"></div></div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="tab2" class="tab-panel">
    <div class="callout">
      <strong>Rashba Spin-Precession &amp; Werner Geometry Discovery:</strong> At V<sub>SO</sub>=0, &rho;<sup>(1,1)</sup><sub>spin</sub> is an exact singlet Werner state (<code>D<sub>sing</sub>=0</code>).
      At V<sub>SO</sub>&gt;0, Rashba SOC precesses the spin axis across <code>r=(1,0)</code>, raising isotropic <code>D<sub>sing</sub></code> to 0.27&ndash;0.35 while <strong>LU-Werner distance <code>D<sub>LU</sub> &lt; 10<sup>-3</sup></code></strong>!
      Meanwhile, in the helicity-band basis, <code>n<sub>+</sub> &ne; n<sub>-</sub></code> creates strong local polarization (|a| up to 0.944) and genuinely non-Werner states (<code>D<sub>LU</sub> = 0.29&ndash;0.63</code>).
    </div>
    <div class="controls">
      <label>Benchmark: <select id="t2-bench"></select></label>
      <label>Basis: <select id="t2-basis"><option value="spin">Spin</option><option value="band">Helicity Band</option></select></label>
    </div>
    <div class="grid-3">
      <div class="card"><h3>Re(&rho;<sup>corr</sup>) &mdash; Approach A</h3><div id="p2-rhoA" class="plot-box"></div></div>
      <div class="card"><h3>Re(&rho;<sup>(1,1)</sup>) &mdash; Approach B</h3><div id="p2-rhoB" class="plot-box"></div></div>
      <div class="card"><h3>Werner D<sub>sing</sub> vs. LU-Werner D<sub>LU</sub></h3><div id="p2-werner" class="plot-box"></div></div>
    </div>
    <div class="card" id="t2-details"></div>
  </section>

  <!-- TAB 3 -->
  <section id="tab3" class="tab-panel">
    <div class="controls">
      <label>Metric:
        <select id="t3-metric">
          <option value="C">Concurrence C</option>
          <option value="F_opt">Optimal Teleportation Fidelity F_opt</option>
          <option value="F_sing">Singlet Fidelity F_sing</option>
          <option value="chi_DC">Dense Coding Capacity chi_DC</option>
          <option value="S_CHSH">Bell-CHSH S_CHSH</option>
          <option value="D_discord">Quantum Discord D</option>
          <option value="I_AB">Mutual Information I(A:B)</option>
          <option value="E_F">Entanglement of Formation E_F</option>
          <option value="P_11">Sector Probability P_11</option>
          <option value="Y_C">Concurrence Yield Y_C = P_11 * C</option>
          <option value="F_overall">Overall Teleportation Fidelity F_overall</option>
          <option value="Delta0">SC Gap Delta0</option>
        </select>
      </label>
      <label>Separation (main U=75, V=0.5):
        <select id="t3-sep">
          <option value="r10">r=(1,0)</option>
          <option value="r11">r=(1,1)</option>
          <option value="r20">r=(2,0)</option>
          <option value="r21">r=(2,1)</option>
          <option value="r30">r=(3,0)</option>
        </select>
      </label>
      <label>Multi-(U, V<sub>SO</sub>) Overlay:
        <select id="t3-overlay">
          <option value="none">None (Spin &amp; Band A vs B)</option>
          <option value="U">Compare U = 30, 50, 75, 90, 120, 160 (V=0.5)</option>
          <option value="V">Compare V_SO = 0, 0.25, 0.5, 0.8, 1.2, 1.5 (U=75)</option>
        </select>
      </label>
    </div>
    <div class="card"><div id="p3-main" class="plot-box-tall"></div></div>
    <div class="card"><div id="p3-sub" class="plot-box"></div></div>
  </section>

  <!-- TAB 4 -->
  <section id="tab4" class="tab-panel">
    <div class="controls">
      <label>V<sub>SO</sub> Sweep:
        <select id="t4-vso-sweep">
          <option value="U90_n0.30">U=90, n=0.30 (Vc=1.041 vs VL=1.254 vs 1.28)</option>
          <option value="U90_n0.778">U=90, n=7/9</option>
          <option value="U75_n1.875">U=75, n=1.875</option>
          <option value="U75_n0.50">U=75, n=0.50 (normal)</option>
          <option value="U75_n0.004">U=75, n=0.004</option>
        </select>
      </label>
      <label>U Sweep:
        <select id="t4-u-sweep">
          <option value="V0.5_n1.875">V_SO=0.5, n=1.875</option>
          <option value="V0.5_n0.30">V_SO=0.5, n=0.30</option>
          <option value="V1.2_n0.778">V_SO=1.2, n=7/9</option>
        </select>
      </label>
      <label>Metric:
        <select id="t4-metric">
          <option value="C">Concurrence C</option>
          <option value="F_opt">F_opt</option>
          <option value="chi_DC">chi_DC</option>
          <option value="D_discord">Discord D</option>
        </select>
      </label>
    </div>
    <div class="grid-2">
      <div class="card"><h3>V<sub>SO</sub> &isin; [0, 2.0] Sweep</h3><div id="p4-vso" class="plot-box-tall"></div></div>
      <div class="card"><h3>U &isin; [10, 160] Sweep</h3><div id="p4-u" class="plot-box-tall"></div></div>
    </div>
  </section>

  <!-- TAB 5 -->
  <section id="tab5" class="tab-panel">
    <div class="callout warn">
      <strong>Diagnostic Resolution of V<sub>SO</sub>=1.041 vs. 1.254 vs. 1.28 at (U=90, n=0.30):</strong>
      Continuum pairing instability occurs at <code>V<sub>c,cont</sub> = 1.041</code> (N<sub>k</sub>=801), remaining weak-coupling (&Delta;<sub>0</sub> &lt; 3&times;10<sup>-3</sup>) until the upper-band Lifshitz depletion at <code>V<sub>L</sub> = 1.254</code>, where DOS enhancement triggers sharp SC gap growth (&Delta;<sub>0</sub>=0.177 at V=1.28) and peaks in second derivatives &part;<sup>2</sup>/&part;V<sup>2</sup> at <code>V=1.26&ndash;1.28</code>.
    </div>
    <div class="controls">
      <label>Axis:
        <select id="t5-axis">
          <option value="n">Filling n (U=75, V_SO=0.5)</option>
          <option value="V_SO">Rashba V_SO (U=90, n=0.30)</option>
        </select>
      </label>
      <label>Order:
        <select id="t5-order">
          <option value="d2">2nd Derivative d2M/dx2</option>
          <option value="d1">1st Derivative dM/dx</option>
        </select>
      </label>
    </div>
    <div class="grid-2">
      <div class="card"><h3>Ground-State Energy &amp; Gap Derivatives</h3><div id="p5-phys" class="plot-box-tall"></div></div>
      <div class="card"><h3>QI Metric Derivatives (Approach A vs. Approach B)</h3><div id="p5-qi" class="plot-box-tall"></div></div>
    </div>
  </section>

  <!-- TAB 6 -->
  <section id="tab6" class="tab-panel">
    <div class="controls">
      <label>Contrast Metric:
        <select id="t6-metric">
          <option value="C">Concurrence Contrast (SC - Normal)</option>
          <option value="F_opt">F_opt Contrast (SC - Normal)</option>
          <option value="chi_DC">Dense Coding Contrast (SC - Normal)</option>
          <option value="D_discord">Discord Contrast (SC - Normal)</option>
        </select>
      </label>
    </div>
    <div class="grid-2">
      <div class="card"><h3>Superconducting vs. Normal Contrast &Delta;<sub>SC</sub> = M<sub>SC</sub> &minus; M<sub>norm</sub></h3><div id="p6-contrast" class="plot-box-tall"></div></div>
      <div class="card"><h3>Postselection Trade-Off: P<sub>11</sub> vs. Concurrence C<sup>(1,1)</sup> (Color = Yield Y<sub>C</sub>)</h3><div id="p6-pareto" class="plot-box-tall"></div></div>
    </div>
  </section>

  <!-- TAB 7 -->
  <section id="tab7" class="tab-panel">
    <div class="controls">
      <label>Benchmark:
        <select id="t7-bench">
          <option value="B1_U75_n1.875_V0.5">B1 (75, 1.875, 0.5)</option>
          <option value="B2_U75_n0.004_V0.5">B2 (75, 0.004, 0.5)</option>
          <option value="B5_U90_n0.778_V1.2">B5 (90, 7/9, 1.2)</option>
          <option value="B7_U75_n1.875_V0.0">B7 (75, 1.875, 0.0)</option>
        </select>
      </label>
      <label>Basis: <select id="t7-basis"><option value="spin">Spin</option><option value="band">Helicity Band</option></select></label>
      <label>Fractional Mode:
        <select id="t7-frac-mode">
          <option value="both">Compare Raw vs. Lowdin</option>
          <option value="lowdin">Lowdin Orthogonalized Only</option>
        </select>
      </label>
    </div>
    <div class="grid-2">
      <div class="card"><h3>2D Real-Space Lattice Map C<sup>(1,1)</sup>(R<sub>x</sub>, R<sub>y</sub>)</h3><div id="p7-2d" class="plot-box-tall"></div></div>
      <div class="card"><h3>Noncanonical r=(x,0) Breakdown vs. L&ouml;wdin Restoration (B1)</h3><div id="p7-frac" class="plot-box-tall"></div></div>
    </div>
  </section>

  <!-- TAB 8 -->
  <section id="tab8" class="tab-panel">
    <div class="grid-2">
      <div class="card"><h3>Teleportation (F<sub>opt</sub> vs. F<sub>sing</sub> vs. 2/3) &amp; Bell-CHSH</h3><div id="p8-tel" class="plot-box-tall"></div></div>
      <div class="card"><h3>Dense Coding &chi;<sub>DC</sub> &amp; Quantum Discord D vs. E<sub>F</sub></h3><div id="p8-dc" class="plot-box-tall"></div></div>
    </div>
  </section>

  <!-- TAB 9 -->
  <section id="tab9" class="tab-panel">
    <div class="controls">
      <label>Benchmark:
        <select id="t9-bench">
          <option value="B1_U75_n1.875_V0.5">B1 (75, 1.875, 0.5)</option>
          <option value="B2_U75_n0.004_V0.5">B2 (75, 0.004, 0.5)</option>
          <option value="B5_U90_n0.778_V1.2">B5 (90, 7/9, 1.2)</option>
          <option value="B7_U75_n1.875_V0.0">B7 (75, 1.875, 0.0)</option>
        </select>
      </label>
      <label>Separation: <select id="t9-sep"><option value="r10">r=(1,0)</option><option value="r11">r=(1,1)</option></select></label>
      <label>Basis: <select id="t9-basis"><option value="spin">Spin</option><option value="band">Helicity Band</option></select></label>
      <label>Metric:
        <select id="t9-metric">
          <option value="C">Concurrence C(t)</option>
          <option value="F">Teleportation F_opt(t)</option>
          <option value="chi">Dense Coding chi_DC(t)</option>
          <option value="S">Bell-CHSH S_CHSH(t)</option>
          <option value="Uhl">Uhlmann Fidelity to t=0</option>
        </select>
      </label>
    </div>
    <div class="grid-2">
      <div class="card"><h3>5 Noise Channels + Common-OU J<sub>z</sub>=0 DFS (Approach B vs. A)</h3><div id="p9-channels" class="plot-box-tall"></div></div>
      <div class="card"><h3>16&times;16 Many-Body Particle Loss Before vs. After (1,1) Postselection</h3><div id="p9-mb" class="plot-box-tall"></div></div>
    </div>
  </section>

  <!-- TAB 10 -->
  <section id="tab10" class="tab-panel">
    <div class="grid-2">
      <div class="card"><h3>N<sub>k</sub> Convergence (101&ndash;801)</h3><div id="p10-nk" class="plot-box"></div></div>
      <div class="card"><h3>V<sub>SO</sub> &rarr; 0<sup>+</sup> Continuity (Spin &amp; Band)</h3><div id="p10-v0" class="plot-box"></div></div>
      <div class="card"><h3>G0&ndash;G11 Gauge Tests (Test A Fixed FT vs. Test B Covariant &amp; Spin)</h3><div id="p10-gauge" class="plot-box"></div></div>
      <div class="card"><h3>TRIM Odd vs. Even/Shifted Grid Agreement</h3><div id="p10-trim" class="plot-box"></div></div>
    </div>
  </section>

  <!-- TAB 11 -->
  <section id="tab11" class="tab-panel">
    <div class="controls">
      <label>Filter Benchmarks / Rows: <input type="text" id="t11-search" placeholder="e.g. B1, B2, spin, band, 0.004"></label>
      <label>Basis: <select id="t11-basis"><option value="all">Both Spin &amp; Band</option><option value="spin">Spin Only</option><option value="band">Band Only</option></select></label>
    </div>
    <div class="card">
      <h3>Complete Benchmark Matrix (r=(1,0), (1,1), (2,0) &mdash; Approach A vs. Approach B)</h3>
      <div class="table-wrap"><table class="data-table" id="t11-table"></table></div>
    </div>
    <div class="card">
      <h3>Concise Literature Context &amp; Research Synthesis (Q1&ndash;Q15)</h3>
      <ul style="margin:6px 0 0 18px; font-size:0.87rem;">
        <li><strong>Oh &amp; Kim (PRB 71, 144523, 2005)</strong> &amp; <strong>Aranzadi &amp; Tamborenea (PRB 108, 115408, 2023)</strong> compute Approach A (<code>&rho;<sup>corr</sup></code>), diluting entanglement by <code>P<sub>11</sub>/W<sub>AB</sub></code> and breaking down at high filling (n&ge;0.42 at U=75, V=0.5).</li>
        <li><strong>Wiseman &amp; Vaccaro (PRL 91, 097902, 2003)</strong>, <strong>Dowling, Doherty &amp; Wiseman (PRA 73, 052323, 2006)</strong>, <strong>Ram&scaron;ak et al. (EPL 86, 40003, 2009)</strong>, &amp; <strong>Mazza et al. (NJP 17, 013015, 2015)</strong> formulate operational particle-projected <code>&rho;<sup>(1,1)</sup></code> (Approach B), recovering full singlet/triplet qubit entanglement across all fillings up to n=2.</li>
        <li><strong>New Results Here:</strong> Exact 16&times;16 Fock theorem to <code>10<sup>-16</sup></code>; Rashba spin-precession twist explaining huge <code>D<sub>sing</sub> &asymp; 0.30</code> yet tiny <code>D<sub>LU</sub> &lt; 10<sup>-3</sup></code> in spin basis vs. genuine non-Werner <code>D<sub>LU</sub> &le; 0.63</code> in helicity bands; <code>(U=90, n=0.30)</code> resolution (<code>V<sub>c</sub>=1.041</code> vs. <code>V<sub>L</sub>=1.254</code> vs. <code>V<sub>peak</sub>=1.28</code>); L&ouml;wdin cure for <code>r=0.25a</code>; and 16&times;16 many-body loss vs. postselected open-system channels.</li>
      </ul>
    </div>
  </section>
</main>

<script id="dashboard-data" type="application/json">__JSON_DATA__</script>
<script>__PLOTLY_JS__</script>
<script>
(function() {
  const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);
  const BIDS = Object.keys(DATA.benchmarks);
  const BASE_LAYOUT = {
    margin: { t: 28, r: 22, b: 46, l: 56 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#fbfcfe",
    font: { family: "Segoe UI, sans-serif", size: 11.5, color: "#0f172a" },
    legend: { orientation: "h", y: -0.18, x: 0 },
    hovermode: "closest"
  };

  function grad(xs, ys) {
    const n = xs.length, d = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      if (i === 0) d[i] = (ys[1] - ys[0]) / Math.max(xs[1] - xs[0], 1e-12);
      else if (i === n - 1) d[i] = (ys[n-1] - ys[n-2]) / Math.max(xs[n-1] - xs[n-2], 1e-12);
      else d[i] = (ys[i+1] - ys[i-1]) / Math.max(xs[i+1] - xs[i-1], 1e-12);
    }
    return d;
  }

  function fillSelect(id, opts) {
    const sel = document.getElementById(id);
    opts.forEach(([val, lbl]) => {
      const o = document.createElement("option");
      o.value = val; o.textContent = lbl;
      sel.appendChild(o);
    });
  }
  const benchOpts = BIDS.map(id => [id, `${id} (sc=${DATA.benchmarks[id].sc}, D0=${DATA.benchmarks[id].Delta0.toFixed(4)})`]);
  fillSelect("t1-bench", benchOpts);
  fillSelect("t2-bench", benchOpts);

  // Tab navigation with Plotly resize
  const buttons = document.querySelectorAll("#tab-nav button");
  const panels = document.querySelectorAll(".tab-panel");
  const rendered = {};
  function activateTab(tabId) {
    buttons.forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
    panels.forEach(p => p.classList.toggle("active", p.id === tabId));
    if (!rendered[tabId]) {
      renderTab(tabId);
      rendered[tabId] = true;
    }
    setTimeout(() => {
      document.querySelectorAll(`#${tabId} .plot-box, #${tabId} .plot-box-tall`).forEach(el => {
        if (el.data && window.Plotly && Plotly.Plots) Plotly.Plots.resize(el);
      });
    }, 30);
  }
  buttons.forEach(btn => btn.addEventListener("click", () => activateTab(btn.dataset.tab)));

  // TAB 1
  function renderTab1() {
    const bid = document.getElementById("t1-bench").value;
    const sep = document.getElementById("t1-sep").value;
    const basis = document.getElementById("t1-basis").value;
    const b = DATA.benchmarks[bid];
    const rec = b.separations[sep][basis];
    const kpis = [
      ["Approach B C^(1,1)", rec.exact11.C.toFixed(5), `F_opt=${rec.exact11.F_opt.toFixed(4)}, chi=${rec.exact11.chi_DC.toFixed(4)}`],
      ["Approach A C^corr", rec.corr.C.toFixed(5), `F_opt=${rec.corr.F_opt.toFixed(4)}, chi=${rec.corr.chi_DC.toFixed(4)}`],
      ["Sector P_11 & q_dil", `${rec.P_11.toFixed(5)} (${(100*rec.yields.q_dil).toFixed(2)}%)`, `W_AB=${rec.W_AB.toFixed(5)}, Yield Y_C=${rec.yields.Y_C.toFixed(5)}`],
      ["Werner D_sing vs D_LU", rec.exact11.werner ? `${rec.exact11.werner.D_sing_opt.toFixed(4)} / ${rec.exact11.werner.D_LU_opt.toFixed(5)}` : "r=(1,0) only", rec.fock ? `Fock err=${rec.fock.err_11_vs_wick.toExponential(2)}` : `Yield Y_E=${rec.yields.Y_E.toFixed(5)}`]
    ];
    document.getElementById("t1-kpis").innerHTML = kpis.map(([l,v,s]) =>
      `<div class="kpi"><div class="lbl">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`
    ).join("");

    const fockRec = b.separations["r10"][basis].fock;
    const secs = ["(0,0)","(1,0)","(0,1)","(1,1)","(2,0)","(0,2)","(2,1)","(1,2)","(2,2)"];
    Plotly.newPlot("p1-fock", [{
      x: secs, y: secs.map(s => fockRec.probs[s]), type: "bar",
      marker: { color: secs.map(s => s === "(1,1)" ? "#15803d" : (s === "(2,2)" ? "#b91c1c" : "#3b82f6")) }
    }], { ...BASE_LAYOUT, yaxis: { title: "Fock Sector Weight" }, xaxis: { title: "Sector (n_A, n_B) at r=(1,0)" } });

    const short = BIDS.map(k => k.split("_")[0] + " (" + DATA.benchmarks[k].n + ")");
    Plotly.newPlot("p1-bench", [
      { x: short, y: BIDS.map(k => DATA.benchmarks[k].separations.r10.spin.exact11.C), name: "Spin B C^(1,1)", type: "bar" },
      { x: short, y: BIDS.map(k => DATA.benchmarks[k].separations.r10.spin.corr.C), name: "Spin A C^corr", type: "bar" },
      { x: short, y: BIDS.map(k => DATA.benchmarks[k].separations.r10.band.exact11.C), name: "Band B C^(1,1)", type: "bar" },
      { x: short, y: BIDS.map(k => DATA.benchmarks[k].separations.r10.band.corr.C), name: "Band A C^corr", type: "bar" },
    ], { ...BASE_LAYOUT, barmode: "group", yaxis: { title: "Concurrence C", range: [0, 1.05] } });
  }
  ["t1-bench","t1-sep","t1-basis"].forEach(id => document.getElementById(id).addEventListener("change", renderTab1));

  // TAB 2
  function renderTab2() {
    const bid = document.getElementById("t2-bench").value;
    const basis = document.getElementById("t2-basis").value;
    const rec = DATA.benchmarks[bid].separations.r10[basis];
    const lbls = ["|00>", "|01>", "|10>", "|11>"];
    Plotly.newPlot("p2-rhoA", [{ z: rec.corr.rho_real, x: lbls, y: lbls, type: "heatmap", colorscale: "RdBu", zmid: 0 }],
      { ...BASE_LAYOUT, margin: { t: 20, r: 10, b: 36, l: 42 }, yaxis: { autorange: "reversed" } });
    Plotly.newPlot("p2-rhoB", [{ z: rec.exact11.rho_real, x: lbls, y: lbls, type: "heatmap", colorscale: "RdBu", zmid: 0 }],
      { ...BASE_LAYOUT, margin: { t: 20, r: 10, b: 36, l: 42 }, yaxis: { autorange: "reversed" } });
    const short = BIDS.map(k => k.split("_")[0]);
    Plotly.newPlot("p2-werner", [
      { x: short, y: BIDS.map(k => DATA.benchmarks[k].separations.r10[basis].exact11.werner.D_sing_opt), name: "B11 D_sing", type: "bar" },
      { x: short, y: BIDS.map(k => DATA.benchmarks[k].separations.r10[basis].exact11.werner.D_LU_opt), name: "B11 D_LU", type: "bar" },
      { x: short, y: BIDS.map(k => DATA.benchmarks[k].separations.r10[basis].corr.werner.D_sing_opt), name: "A_corr D_sing", type: "bar" }
    ], { ...BASE_LAYOUT, barmode: "group", yaxis: { title: "Trace Distance D" } });
    document.getElementById("t2-details").innerHTML = `
      <strong>${bid} (${basis}, r=(1,0)):</strong>
      T-singular values (B) = <code>[${rec.exact11.T_sv.map(x=>x.toFixed(5)).join(", ")}]</code>,
      det(T) = <code>${rec.exact11.detT.toFixed(5)}</code>,
      |a| = <code>${rec.exact11.norm_a.toFixed(5)}</code>,
      Werner p_sing = <code>${rec.exact11.werner.p_sing_opt.toFixed(5)}</code>,
      best Bell = <code>${rec.exact11.werner.best_bell}</code> (D_bell=${rec.exact11.werner.D_bell_opt.toFixed(5)}).
    `;
  }
  ["t2-bench","t2-basis"].forEach(id => document.getElementById(id).addEventListener("change", renderTab2));

  // TAB 3
  function renderTab3() {
    const met = document.getElementById("t3-metric").value;
    const sep = document.getElementById("t3-sep").value;
    const ov = document.getElementById("t3-overlay").value;
    const rows = DATA.n_main_by_r[sep];
    const n = rows.map(r => r.n);
    const traces = [];
    if (ov === "none") {
      if (met === "Delta0") {
        traces.push({ x: n, y: rows.map(r => r.Delta0), name: "Delta0", mode: "lines+markers", marker: { size: 4 } });
        traces.push({ x: n, y: rows.map(r => r.DeltaS), name: "DeltaS", mode: "lines" });
      } else if (met === "P_11") {
        traces.push({ x: n, y: rows.map(r => r.spin_P_11), name: "Spin P_11", mode: "lines" });
        traces.push({ x: n, y: rows.map(r => r.band_P_11), name: "Band P_11", mode: "lines" });
        traces.push({ x: n, y: rows.map(r => r.spin_W_AB), name: "Spin W_AB", mode: "lines", line: { dash: "dot" } });
      } else {
        const sA = "spin_A_" + met, sB = "spin_B_" + met, bA = "band_A_" + met, bB = "band_B_" + met;
        if (sB in rows[0]) traces.push({ x: n, y: rows.map(r => r[sB]), name: `Spin B ${met}`, mode: "lines", line: { width: 2.6, color: "#1d4ed8" } });
        if (sA in rows[0]) traces.push({ x: n, y: rows.map(r => r[sA]), name: `Spin A ${met}`, mode: "lines", line: { dash: "dash", color: "#0ea5e9" } });
        if (bB in rows[0]) traces.push({ x: n, y: rows.map(r => r[bB]), name: `Band B ${met}`, mode: "lines", line: { color: "#ea580c" } });
        if (bA in rows[0]) traces.push({ x: n, y: rows.map(r => r[bA]), name: `Band A ${met}`, mode: "lines", line: { dash: "dot", color: "#d97706" } });
      }
    } else {
      const keys = ov === "U" ? ["U30_V0.5","U50_V0.5","U90_V0.5","U120_V0.5","U160_V0.5"] : ["U75_V0.0","U75_V0.25","U75_V0.8","U75_V1.2","U75_V1.5"];
      const col = met === "Delta0" ? "Delta0" : (met === "P_11" ? "spin_P_11" : "spin_B_" + met);
      traces.push({ x: n, y: rows.map(r => r[col]), name: "U75_V0.5 (baseline)", mode: "lines", line: { width: 2.8, color: "#0f172a" } });
      keys.forEach(k => {
        const sub = DATA.n_multi[k] || [];
        if (sub.length && col in sub[0]) traces.push({ x: sub.map(r => r.n), y: sub.map(r => r[col]), name: k, mode: "lines+markers", marker: { size: 4 } });
      });
    }
    Plotly.newPlot("p3-main", traces, {
      ...BASE_LAYOUT,
      xaxis: { title: "Filling n", range: [0, 2.0] },
      yaxis: { title: met },
      shapes: [
        { type: "rect", xref: "x", yref: "paper", x0: 0, x1: 0.2192, y0: 0, y1: 1, fillcolor: "#dbeafe", opacity: 0.3, line: { width: 0 } },
        { type: "rect", xref: "x", yref: "paper", x0: 1.0194, x1: 2.0, y0: 0, y1: 1, fillcolor: "#dbeafe", opacity: 0.3, line: { width: 0 } }
      ]
    });
    Plotly.newPlot("p3-sub", [
      { x: n, y: rows.map(r => r.Delta0), name: "Delta0 (U=75, V=0.5)", mode: "lines" },
      { x: n, y: rows.map(r => r.n_plus), name: "n_+ (lower helicity)", mode: "lines" },
      { x: n, y: rows.map(r => r.n_minus), name: "n_- (upper helicity)", mode: "lines" }
    ], { ...BASE_LAYOUT, xaxis: { title: "Filling n" }, yaxis: { title: "Gap / Band Occupancies" } });
  }
  ["t3-metric","t3-sep","t3-overlay"].forEach(id => document.getElementById(id).addEventListener("change", renderTab3));

  // TAB 4
  function renderTab4() {
    const vk = document.getElementById("t4-vso-sweep").value;
    const uk = document.getElementById("t4-u-sweep").value;
    const met = document.getElementById("t4-metric").value;
    const vr = DATA.vso[vk].r10_rows;
    const vx = vr.map(r => r.V_SO);
    Plotly.newPlot("p4-vso", [
      { x: vx, y: vr.map(r => r["spin_B_" + met]), name: `Spin B ${met}`, mode: "lines+markers", marker: { size: 4 } },
      { x: vx, y: vr.map(r => r["spin_A_" + met]), name: `Spin A ${met}`, mode: "lines", line: { dash: "dash" } },
      { x: vx, y: vr.map(r => r["band_B_" + met]), name: `Band B ${met}`, mode: "lines" },
      { x: vx, y: vr.map(r => r.Delta0), name: "Delta0", mode: "lines", yaxis: "y2", line: { dash: "dot", color: "#15803d" } }
    ], { ...BASE_LAYOUT, xaxis: { title: "Rashba V_SO" }, yaxis: { title: met }, yaxis2: { title: "Delta0", overlaying: "y", side: "right" } });

    const ur = DATA.u[uk].rows;
    const ux = ur.map(r => r.U);
    Plotly.newPlot("p4-u", [
      { x: ux, y: ur.map(r => r["spin_B_" + met]), name: `Spin B ${met}`, mode: "lines+markers", marker: { size: 4 } },
      { x: ux, y: ur.map(r => r["spin_A_" + met]), name: `Spin A ${met}`, mode: "lines", line: { dash: "dash" } },
      { x: ux, y: ur.map(r => r["band_B_" + met]), name: `Band B ${met}`, mode: "lines" },
      { x: ux, y: ur.map(r => r.Delta0), name: "Delta0", mode: "lines", yaxis: "y2", line: { dash: "dot", color: "#15803d" } }
    ], { ...BASE_LAYOUT, xaxis: { title: "Correlated Hopping U" }, yaxis: { title: met }, yaxis2: { title: "Delta0", overlaying: "y", side: "right" } });
  }
  ["t4-vso-sweep","t4-u-sweep","t4-metric"].forEach(id => document.getElementById(id).addEventListener("change", renderTab4));

  // TAB 5
  function renderTab5() {
    const ax = document.getElementById("t5-axis").value;
    const ord = document.getElementById("t5-order").value;
    let rows = ax === "n" ? DATA.n_main_by_r["r10"].filter(r => r.n >= 0.03 && r.n <= 1.97) : DATA.vso["U90_n0.30"].r10_rows;
    const xs = rows.map(r => ax === "n" ? r.n : r.V_SO);
    const deriv = col => {
      const y = rows.map(r => r[col]);
      const d1 = grad(xs, y);
      return ord === "d1" ? d1 : grad(xs, d1);
    };
    const lines = ax === "V_SO" ? [
      { type: "line", x0: 1.0413, x1: 1.0413, y0: 0, y1: 1, yref: "paper", line: { color: "#0f766e", dash: "dash" } },
      { type: "line", x0: 1.2538, x1: 1.2538, y0: 0, y1: 1, yref: "paper", line: { color: "#b91c1c", dash: "dot" } },
      { type: "line", x0: 1.28, x1: 1.28, y0: 0, y1: 1, yref: "paper", line: { color: "#7c3aed", dash: "dashdot" } }
    ] : [];
    Plotly.newPlot("p5-phys", [
      { x: xs, y: deriv("eGS"), name: `${ord}(e_GS)` },
      { x: xs, y: deriv("Delta0"), name: `${ord}(Delta0)` },
      { x: xs, y: deriv("spin_P_11"), name: `${ord}(P_11)` }
    ], { ...BASE_LAYOUT, xaxis: { title: ax }, yaxis: { title: "Derivative" }, shapes: lines });
    Plotly.newPlot("p5-qi", [
      { x: xs, y: deriv("spin_B_C"), name: `${ord}(Spin B C)` },
      { x: xs, y: deriv("spin_A_C"), name: `${ord}(Spin A C)` },
      { x: xs, y: deriv("band_B_C"), name: `${ord}(Band B C)` },
      { x: xs, y: deriv("spin_B_chi_DC"), name: `${ord}(Spin B chi_DC)` },
      { x: xs, y: deriv("spin_B_D_discord"), name: `${ord}(Spin B Discord)` }
    ], { ...BASE_LAYOUT, xaxis: { title: ax }, yaxis: { title: "QI Derivative" }, shapes: lines });
  }
  ["t5-axis","t5-order"].forEach(id => document.getElementById(id).addEventListener("change", renderTab5));

  // TAB 6
  function renderTab6() {
    const met = document.getElementById("t6-metric").value;
    const rows = DATA.n_main_by_r["r10"];
    const n = rows.map(r => r.n);
    Plotly.newPlot("p6-contrast", [
      { x: n, y: rows.map(r => r["spin_B_dSC_" + met]), name: `Spin B dSC_${met}`, mode: "lines", line: { width: 2.4 } },
      { x: n, y: rows.map(r => r["band_B_dSC_" + met] ?? 0), name: `Band B dSC_${met}`, mode: "lines" },
      ...(met === "C" ? [{ x: n, y: rows.map(r => r.spin_A_dSC_C), name: "Spin A dSC_C", mode: "lines", line: { dash: "dash" } }] : [])
    ], { ...BASE_LAYOUT, xaxis: { title: "Filling n" }, yaxis: { title: `SC - Normal (${met})` } });
    Plotly.newPlot("p6-pareto", [{
      x: rows.map(r => r.spin_P_11), y: rows.map(r => r.spin_B_C),
      text: rows.map(r => `n=${r.n}, Y_C=${r.spin_B_Y_C.toFixed(5)}`),
      mode: "markers+lines",
      marker: { size: 7, color: rows.map(r => r.spin_B_Y_C), colorscale: "Viridis", showscale: true, colorbar: { title: "Y_C" } }
    }], { ...BASE_LAYOUT, xaxis: { title: "Success Probability P_11" }, yaxis: { title: "Spin Approach B C^(1,1)" } });
  }
  document.getElementById("t6-metric").addEventListener("change", renderTab6);

  // TAB 7
  function renderTab7() {
    const bid = document.getElementById("t7-bench").value;
    const basis = document.getElementById("t7-basis").value;
    const fmode = document.getElementById("t7-frac-mode").value;
    const lat = DATA.r_profiles[bid].lattice_rows;
    const Z = Array.from({ length: 6 }, () => Array(6).fill(null));
    lat.forEach(r => {
      const ix = Math.round(r.rx), iy = Math.round(r.ry);
      const val = r[basis + "_B_C"];
      Z[iy][ix] = val; Z[ix][iy] = val;
    });
    Plotly.newPlot("p7-2d", [{ z: Z, x: [0,1,2,3,4,5], y: [0,1,2,3,4,5], type: "heatmap", colorscale: "YlGnBu", zmin: 0, zmax: 1 }],
      { ...BASE_LAYOUT, xaxis: { title: "R_x / a" }, yaxis: { title: "R_y / a" } });

    const fr = DATA.r_profiles["B1_U75_n1.875_V0.5"].frac_rows;
    const raw = fr.filter(r => r.kind !== "fractional_lowdin").sort((a,b) => a.rx - b.rx);
    const low = fr.filter(r => r.kind === "fractional_lowdin").sort((a,b) => a.rx - b.rx);
    const tr = [
      { x: low.map(r => r.rx), y: low.map(r => r[basis + "_B_min_eig"]), name: "Lowdin min_eig (>=0 PSD)", mode: "lines+markers", line: { color: "#15803d" } },
      { x: low.map(r => r.rx), y: low.map(r => r[basis + "_P_11"]), name: "Lowdin P_11", mode: "lines+markers", line: { dash: "dot", color: "#0f766e" } }
    ];
    if (fmode === "both") {
      tr.push({ x: raw.map(r => r.rx), y: raw.map(r => r[basis + "_P_11"]), name: "Raw P_11 (>1 or <0!)", mode: "lines+markers", line: { dash: "dash", color: "#b91c1c" } });
      const rawValid = raw.filter(r => r[basis + "_P_11"] > 0.05);
      tr.push({ x: rawValid.map(r => r.rx), y: rawValid.map(r => r[basis + "_B_min_eig"]), name: "Raw min_eig (<0 for x<1)", mode: "lines+markers", line: { color: "#ea580c" } });
    }
    Plotly.newPlot("p7-frac", tr, { ...BASE_LAYOUT, xaxis: { title: "r = (x, 0)" }, yaxis: { title: "P_11 / min_eig" } });
  }
  ["t7-bench","t7-basis","t7-frac-mode"].forEach(id => document.getElementById(id).addEventListener("change", renderTab7));

  // TAB 8
  function renderTab8() {
    const rows = DATA.n_main_by_r["r10"];
    const n = rows.map(r => r.n);
    Plotly.newPlot("p8-tel", [
      { x: n, y: rows.map(r => r.spin_B_F_opt), name: "Spin B F_opt", mode: "lines" },
      { x: n, y: rows.map(r => r.spin_B_F_sing), name: "Spin B F_sing (naive)", mode: "lines", line: { dash: "dot" } },
      { x: n, y: rows.map(r => r.spin_A_F_opt), name: "Spin A F_opt", mode: "lines", line: { dash: "dash" } },
      { x: n, y: rows.map(r => 2/3), name: "Classical 2/3", mode: "lines", line: { color: "#b91c1c", dash: "dot" } },
      { x: n, y: rows.map(r => r.spin_B_S_CHSH), name: "Spin B S_CHSH", mode: "lines", yaxis: "y2" }
    ], { ...BASE_LAYOUT, xaxis: { title: "Filling n" }, yaxis: { title: "Fidelity F" }, yaxis2: { title: "S_CHSH", overlaying: "y", side: "right" } });
    Plotly.newPlot("p8-dc", [
      { x: n, y: rows.map(r => r.spin_B_chi_DC), name: "Spin B chi_DC", mode: "lines" },
      { x: n, y: rows.map(r => r.spin_A_chi_DC), name: "Spin A chi_DC", mode: "lines", line: { dash: "dash" } },
      { x: n, y: rows.map(r => r.spin_B_D_discord), name: "Spin B Discord D", mode: "lines" },
      { x: n, y: rows.map(r => r.spin_B_E_F), name: "Spin B E_F", mode: "lines", line: { dash: "dot" } },
      { x: n, y: rows.map(r => 1.0), name: "Classical DC (1 bit)", mode: "lines", line: { color: "#475569", dash: "dot" } }
    ], { ...BASE_LAYOUT, xaxis: { title: "Filling n" }, yaxis: { title: "Bits / Ebits" } });
  }

  // TAB 9
  function renderTab9() {
    const bid = document.getElementById("t9-bench").value;
    const sepSel = document.getElementById("t9-sep");
    let sep = sepSel.value;
    const basis = document.getElementById("t9-basis").value;
    const met = document.getElementById("t9-metric").value;
    if (!DATA.open_series[`${bid}|${sep}|${basis}|PD_OU|common`]) {
      sep = "r10";
      sepSel.value = "r10";
    }
    const chSpecs = [
      ["PD_OU", "common", "Common OU (DFS)"],
      ["PD_OU", "independent", "Indep OU"],
      ["PD_markov", "independent", "Markov PD"],
      ["AD_markov", "independent", "Markov AD"],
      ["AD_lorentz", "independent", "Lorentzian AD"],
      ["Depol", "independent", "Depolarizing"]
    ];
    const tr = [];
    chSpecs.forEach(([ch, bth, lbl]) => {
      const s = DATA.open_series[`${bid}|${sep}|${basis}|${ch}|${bth}`];
      if (!s) return;
      tr.push({ x: s.t, y: s["B_" + met], name: `B: ${lbl}`, mode: "lines" });
      if ((ch === "PD_OU" && bth === "common") || ch === "AD_lorentz") {
        tr.push({ x: s.t, y: s["A_" + met], name: `A: ${lbl}`, mode: "lines", line: { dash: "dash" } });
      }
    });
    Plotly.newPlot("p9-channels", tr, { ...BASE_LAYOUT, xaxis: { title: "Time t", range: [0, 40] }, yaxis: { title: met } });

    const sL = DATA.open_series[`${bid}|${sep}|${basis}|AD_lorentz|independent`];
    const sM = DATA.open_series[`${bid}|${sep}|${basis}|AD_markov|independent`];
    const mbTr = [];
    if (sL) {
      mbTr.push({ x: sL.t, y: sL.MB_C11.map((c,i) => sL.MB_P11[i] > 1e-10 ? c : null), name: "Lorentzian AD 16x16 MB C^(1,1)", mode: "lines+markers", marker: { size: 4 } });
      mbTr.push({ x: sL.t, y: sL.B_C, name: "Lorentzian AD 4x4 Postselected C^(1,1)", mode: "lines", line: { dash: "dash" } });
      mbTr.push({ x: sL.t, y: sL.MB_P11, name: "Lorentzian MB P_11(t)", mode: "lines", yaxis: "y2", line: { dash: "dot" } });
    }
    if (sM) {
      mbTr.push({ x: sM.t, y: sM.MB_C11.map((c,i) => sM.MB_P11[i] > 1e-10 ? c : null), name: "Markov AD 16x16 MB C^(1,1)", mode: "lines" });
    }
    Plotly.newPlot("p9-mb", mbTr, { ...BASE_LAYOUT, xaxis: { title: "Time t", range: [0, 35] }, yaxis: { title: "Concurrence C" }, yaxis2: { title: "Success P_11(t)", overlaying: "y", side: "right" } });
  }
  ["t9-bench","t9-sep","t9-basis","t9-metric"].forEach(id => document.getElementById(id).addEventListener("change", renderTab9));

  // TAB 10
  function renderTab10() {
    const nkc = DATA.qa.nk_convergence;
    Plotly.newPlot("p10-nk", Object.keys(nkc).map(bid => {
      const rows = nkc[bid], ref = rows[rows.length - 1].spin_B_C;
      return { x: rows.slice(0, -1).map(r => r.Nk), y: rows.slice(0, -1).map(r => Math.max(Math.abs(r.spin_B_C - ref), 1e-12)), name: bid.split("_")[0], mode: "lines+markers" };
    }), { ...BASE_LAYOUT, xaxis: { title: "Nk" }, yaxis: { title: "|C(Nk) - C(801)|", type: "log" } });

    const vl = DATA.qa.vso_zero_limit;
    const vx = [0.1, 0.01, 0.001, 1e-4, 1e-6, 1e-8];
    Plotly.newPlot("p10-v0", [
      { x: vx, y: vl["B2_limit_n0.004"].map(r => r.spin_B_C), name: "B2 Spin B" },
      { x: vx, y: vl["B2_limit_n0.004"].map(r => r.band_B_C), name: "B2 Band B" },
      { x: vx, y: vl["B1_limit_n1.875"].map(r => r.spin_B_C), name: "B1 Spin B" },
      { x: vx, y: vl["B1_limit_n1.875"].map(r => r.band_B_C), name: "B1 Band B" }
    ], { ...BASE_LAYOUT, xaxis: { title: "V_SO (1e-8 = V=0)", type: "log", autorange: "reversed" }, yaxis: { title: "C^(1,1)" } });

    const gs = DATA.qa.gauges;
    const gl = gs.map(g => g.gauge.split("_")[0]);
    Plotly.newPlot("p10-gauge", [
      { x: gl, y: gs.map(g => g.TestA_band_B_C), name: "Test A Band B (naive FT)", mode: "lines+markers" },
      { x: gl, y: gs.map(g => g.TestB_band_B_C), name: "Test B Band B (covariant)", mode: "lines+markers" },
      { x: gl, y: gs.map(g => g.TestA_spin_B_C), name: "Spin B (physical)", mode: "lines+markers" }
    ], { ...BASE_LAYOUT, xaxis: { title: "Gauge G0..G11" }, yaxis: { title: "Concurrence C^(1,1)" } });

    const tr1 = DATA.qa.trim["B1_U75_n1.875_V0.5"];
    const tr2 = DATA.qa.trim["B2_U75_n0.004_V0.5"];
    Plotly.newPlot("p10-trim", [
      { x: tr1.map(r => r.test), y: tr1.map(r => r.spin_B_C), name: "B1 Spin B", type: "bar" },
      { x: tr2.map(r => r.test), y: tr2.map(r => r.spin_B_C), name: "B2 Spin B", type: "bar" }
    ], { ...BASE_LAYOUT, barmode: "group", yaxis: { title: "Concurrence C^(1,1)" } });
  }

  // TAB 11
  function renderTab11() {
    const q = (document.getElementById("t11-search").value || "").toLowerCase();
    const bflt = document.getElementById("t11-basis").value;
    const rows = [];
    BIDS.forEach(bid => {
      const b = DATA.benchmarks[bid];
      ["r10","r11","r20"].forEach(sep => {
        ["spin","band"].forEach(basis => {
          if (bflt !== "all" && basis !== bflt) return;
          const rec = b.separations[sep][basis];
          const text = `${bid} ${sep} ${basis} ${b.n} ${b.U} ${b.V_SO}`.toLowerCase();
          if (q && !text.includes(q)) return;
          rows.push({
            id: bid.split("_")[0], U: b.U, n: b.n, V_SO: b.V_SO, sep, basis,
            sc: b.sc, D0: b.Delta0.toFixed(5), P11: rec.P_11.toFixed(5), q_dil: rec.yields.q_dil.toFixed(4),
            A_C: rec.corr.C.toFixed(5), B_C: rec.exact11.C.toFixed(5),
            A_F: rec.corr.F_opt.toFixed(4), B_F: rec.exact11.F_opt.toFixed(4),
            B_chi: rec.exact11.chi_DC.toFixed(4), B_S: rec.exact11.S_CHSH.toFixed(4),
            B_D: rec.exact11.D_discord.toFixed(4), Y_C: rec.yields.Y_C.toFixed(5),
            D_sing: rec.exact11.werner ? rec.exact11.werner.D_sing_opt.toFixed(4) : "-",
            D_LU: rec.exact11.werner ? rec.exact11.werner.D_LU_opt.toFixed(5) : "-"
          });
        });
      });
    });
    const cols = ["id","U","n","V_SO","sep","basis","sc","D0","P11","q_dil","A_C","B_C","A_F","B_F","B_chi","B_S","B_D","Y_C","D_sing","D_LU"];
    const tbl = document.getElementById("t11-table");
    tbl.innerHTML = "<thead><tr>" + cols.map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>" +
      rows.map(r => "<tr>" + cols.map(c => `<td>${r[c]}</td>`).join("") + "</tr>").join("") + "</tbody>";
  }
  document.getElementById("t11-search").addEventListener("input", renderTab11);
  document.getElementById("t11-basis").addEventListener("change", renderTab11);

  function renderTab(tabId) {
    if (tabId === "tab1") renderTab1();
    else if (tabId === "tab2") renderTab2();
    else if (tabId === "tab3") renderTab3();
    else if (tabId === "tab4") renderTab4();
    else if (tabId === "tab5") renderTab5();
    else if (tabId === "tab6") renderTab6();
    else if (tabId === "tab7") renderTab7();
    else if (tabId === "tab8") renderTab8();
    else if (tabId === "tab9") renderTab9();
    else if (tabId === "tab10") renderTab10();
    else if (tabId === "tab11") renderTab11();
  }

  activateTab("tab1");
})();
</script>
</body>
</html>
"""


def sanitize_json(obj):
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


def main() -> None:
    payload = sanitize_json(build_compact_payload())
    with open(PLOTLY_JS_PATH, "r", encoding="utf-8") as f:
        plotly_js = f.read().replace("</script>", "<\\/script>")
    json_str = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__JSON_DATA__", json_str).replace("__PLOTLY_JS__", plotly_js)
    out_path = os.path.join(REPORT_DIR, "density_matrix_comparison_interactive.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {out_path} ({len(html)/1e6:.2f} MB), benchmarks={len(payload['benchmarks'])}, open_series={len(payload['open_series'])}")


if __name__ == "__main__":
    main()
