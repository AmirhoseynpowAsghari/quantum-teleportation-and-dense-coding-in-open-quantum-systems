"""Generate converged publication-quality figures for Parts 1, 2, and 3."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
DATA_DIR = os.path.join(HERE, "data")
os.makedirs(FIG_DIR, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 220,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig_part1() -> None:
    with open(os.path.join(DATA_DIR, "part1_helicity_gauge_audit.json")) as f:
        d1 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)

    # Panel (a): Gauge dependence across G0..G8
    ax = axes[0, 0]
    gkeys = [
        "G0_default_H18", "G1_constant_band_shift", "G2_odd_sinkx",
        "G3_even_coskx_0.8", "G4_even_C4v_0.8", "G5_rel_even_band",
        "G6_dn_real_spinor", "G7_symm_half_theta", "G8_even_pi_cos",
    ]
    gnames = [f"G{i}" for i in range(9)]
    x = np.arange(9)
    cases = [
        ("U75_V0.5_n0.004_r1.0", "SC: U=75, n=0.004, r=(1,0)a", "#1f77b4", "o"),
        ("U30_V0.5_n0.1_r0.25", "SC: U=30, n=0.1, r=(0.25,0)a", "#d62728", "s"),
        ("U30_V0.5_n0.1_r1.0", "SC: U=30, n=0.1, r=(1,0)a", "#2ca02c", "^"),
        ("U90_V0.5_n0.8_r0.25", "Normal (F=0): U=90, n=0.8", "#7f7f7f", "d"),
    ]
    for cname, lbl, col, mk in cases:
        cd = d1["gauge_dependence"][cname]["gauges"]
        c_spin = [cd[g]["C_spin"] for g in gkeys]
        c_band = [cd[g]["C_band"] for g in gkeys]
        ax.plot(x, c_spin, "-", color=col, lw=1.9, alpha=0.85, label=f"{lbl} ($C_{{spin}}$)")
        ax.plot(x, c_band, f"--{mk}", color=col, lw=1.3, ms=5.0, label=f"{lbl} ($C_{{band}}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(gnames)
    ax.set_ylabel("Wootters Concurrence $C$")
    ax.set_xlabel("Helicity Gauge Choice $U(1)_+ \\times U(1)_-$")
    ax.set_title("(a) Gauge Invariance ($C_{spin}$) vs Arbitrariness ($C_{band}$)")
    ax.set_ylim(-0.04, 1.05)
    ax.legend(ncol=1, fontsize=7.2, loc="best", framealpha=0.88)

    # Panel (b): Nodal QPT 2nd derivative sensitivity
    ax = axes[0, 1]
    qpt = d1["qpt_derivatives"]["regimes"]["U90_nstar"] if "regimes" in d1["qpt_derivatives"] else d1["qpt_derivatives"]["U90_nstar"]
    V = np.array([r["V_SO"] for r in qpt["rows"]])
    ax.plot(V, qpt["derivs"]["C_spin_025"]["d2"], "k-o", ms=3.8, lw=2.0, label=r"$d^2 C_{spin}(0.25a)/dV^2$")
    ax.plot(V, qpt["derivs"]["C_band_G0_025"]["d2"], "--s", color="#d62728", ms=3.5, lw=1.5, label=r"$d^2 C_{band}^{G0}(0.25a)/dV^2$")
    ax.plot(V, qpt["derivs"]["C_band_G3_025"]["d2"], ":^", color="#1f77b4", ms=3.5, lw=1.5, label=r"$d^2 C_{band}^{G3}/dV^2$")
    ax.plot(V, qpt["derivs"]["C_band_G4_025"]["d2"], "-.v", color="#9467bd", ms=3.5, lw=1.5, label=r"$d^2 C_{band}^{G4}/dV^2$")
    ax.axvline(1.148741, color="gray", ls="--", lw=1.2, label=r"$V_c = 1.1487t$ (exact)")
    ax.set_xlabel(r"$V_{\mathrm{SO}} / t$")
    ax.set_ylabel(r"Second Derivative $d^2 C / dV_{\mathrm{SO}}^2$")
    ax.set_title(r"(b) Nodal QPT ($U=90, n=7/9$): Gauge-Dependent Peak Distortion")
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.88)

    # Panel (c): False ESD shift at U=90, n=0.3
    ax = axes[1, 0]
    q3 = d1["qpt_derivatives"]["U90_n0.3"]
    V3 = np.array([r["V_SO"] for r in q3["rows"]])
    ax.plot(V3, [r["C_spin_025"] for r in q3["rows"]], "k-o", ms=3.5, lw=2.0, label=r"$C_{spin}(0.25a)$ (gauge-invariant)")
    ax.plot(V3, [r["C_band_G0_025"] for r in q3["rows"]], "--s", color="#d62728", ms=3.5, lw=1.6, label=r"$C_{band}^{G0}$ (ESD at $V \approx 1.38t$)")
    ax.plot(V3, [r["C_band_G3_025"] for r in q3["rows"]], ":^", color="#1f77b4", ms=3.5, lw=1.6, label=r"$C_{band}^{G3}$ (ESD at $V \approx 1.34t$)")
    ax.plot(V3, [r["C_band_G4_025"] for r in q3["rows"]], "-.v", color="#9467bd", ms=3.5, lw=1.6, label=r"$C_{band}^{G4}$ (ESD at $V \approx 1.34t$)")
    ax.set_xlabel(r"$V_{\mathrm{SO}} / t$ ($U=90, n=0.3$)")
    ax.set_ylabel("Concurrence $C$")
    ax.set_title(r"(c) Gauge-Dependent Spurious ESD in $C_{band}$ ($U=90, n=0.3$)")
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.88)

    # Panel (d): Continuous alpha cos(kx) gauge scan & Wannier spread vs 4x4 check
    ax = axes[1, 1]
    ac = d1["gauge_dependence"]["U30_V0.5_n0.1_r0.25"]["alpha_coskx_scan"]
    als = [r["alpha"] for r in ac]
    ax.plot(als, [r["C_spin"] for r in ac], "k-", lw=2.2, label=r"$C_{spin}$ (invariant)")
    ax.plot(als, [r["C_band"] for r in ac], "o-", color="#d62728", ms=4.0, lw=1.8, label=r"$C_{band}$ ($\phi_+=-\phi_-=\alpha\cos k_x$)")
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel(r"Gauge Parameter $\alpha$ in $\phi_{\pm}(\mathbf{k}) = \pm\alpha \cos k_x$")
    ax.set_ylabel(r"Concurrence $C$ ($U=30, n=0.1, r=0.25a$)")
    ax2 = ax.twinx()
    gd_1875 = d1["gauge_dependence"]["U75_V0.5_n1.875_r0.25"]["gauges"]
    # Annotate exact 4x4 spin-Nambu numbers & Wannier spreads in clean box
    r4_on = d1["full_4x4_spin_nambu"]["full_4x4_with_corr_rashba"]
    r4_off = d1["full_4x4_spin_nambu"]["full_4x4_pure_singlet_Dt"]
    txt = (
        f"Full 4x4 Spin-Nambu (U=75, n=1.875):\n"
        f"• corr=True: ΔS={r4_on['ds']:.4f} (vs H18 diff <1e-15)\n"
        f"  spin triplet/singlet = {r4_on['triplet_to_singlet_spin_ratio']:.3f}\n"
        f"• corr=False: ΔS={r4_off['ds']:.4f} (-24.2%, trip=0)\n"
        f"Wannier <r²>_+: G0={gd_1875['G0_default_H18']['r2_wannier_plus']:.2f}a², "
        f"G8={gd_1875['G8_even_pi_cos']['r2_wannier_plus']:.2f}a², G7={gd_1875['G7_symm_half_theta']['r2_wannier_plus']:.1f}a²"
    )
    ax2.set_yticks([])
    ax2.spines["right"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.text(0.36, 0.05, txt, transform=ax.transAxes, fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd"))
    ax.set_title(r"(d) Continuous Gauge Artifact, Wannier Spread & $4\times4$ BdG Proof")
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.88)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"part1_helicity_gauge_and_qpt.{ext}"), bbox_inches="tight")
    plt.close(fig)


def make_fig_part2() -> None:
    with open(os.path.join(DATA_DIR, "part2_low_density_sc_audit.json")) as f:
        d2 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)

    # Panel (a): Ultra-low density profile & decomposition
    ax = axes[0, 0]
    prof = d2["low_density_and_bcs_bec"]["profile_rows"]
    ns = np.array([r["n"] for r in prof])
    c_n = np.array([r["C_N"] for r in prof])
    c_no = np.array([r["C_normonly"] for r in prof])
    c_sc = np.array([r["C_SC"] for r in prof])
    ax.plot(ns, c_sc, "o-", color="#1f77b4", lw=2.0, ms=4.5, label=r"$C_{\mathrm{SC}}$ (full $N+F$)")
    ax.plot(ns, c_n, "s--", color="#333333", lw=1.6, ms=4.0, label=r"$C_{N}$ ($\Delta=0$ Normal)")
    ax.plot(ns, c_no, "^:", color="#d62728", lw=1.6, ms=4.0, label=r"$C_{\mathrm{norm\text{-}only}}$ ($N_{\mathrm{SC}}, F=0$)")
    ax.axhline(16.0 / 19.0, color="#333333", ls="-.", lw=1.0, alpha=0.65, label=r"Exact $n\to0^+$ Normal: $16/19 = 0.8421$")
    ax.axvline(0.004, color="#ff7f0e", ls=":", lw=1.4, label=r"Headline $n=0.004$ ($C_{SC}=0.9636$)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Electron Filling $n$ ($\log$ scale)")
    ax.set_ylabel(r"Spin Concurrence at $\mathbf{r}=(1,0)a$")
    ax.set_title(r"(a) Low-Density Decomposition: Smearing Penalty vs Pair Boost ($U=75, V_{SO}=0.5$)")
    ax.set_ylim(0.1, 1.04)
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.88)

    # Panel (b): BCS-BEC crossover metrics + inset finite-T collapse
    ax = axes[0, 1]
    mu_ef = np.array([r["mu_over_EF"] for r in prof])
    d_ef = np.array([r["gap_over_EF"] for r in prof])
    xi_d = np.array([r["xi_over_d_ee"] for r in prof])
    sub = ns <= 0.12
    ax.plot(ns[sub], mu_ef[sub], "o-", color="#1f77b4", lw=1.8, label=r"$(\mu - E_{\min})/E_F$")
    ax.plot(ns[sub], d_ef[sub], "s--", color="#d62728", lw=1.8, label=r"$\Delta_{\mathrm{FS}} / E_F$")
    ax.plot(ns[sub], np.log10(np.clip(xi_d[sub], 1e-2, 200)), "^:", color="#2ca02c", lw=1.8, label=r"$\log_{10}(\xi_{\mathrm{pair}}/d_{ee})$")
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.axvline(0.004, color="#ff7f0e", ls=":", lw=1.3)
    ax.set_xscale("log")
    ax.set_xlabel(r"Electron Filling $n$")
    ax.set_ylabel("BCS–BEC Crossover Ratios")
    ax.set_title(r"(b) BEC Bound-State Regime ($\mu < E_{\min}$ for $n < 0.0067$) & $T_c$ Inset")
    ax.set_ylim(-19, 10.5)
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.88)

    ins = ax.inset_axes([0.57, 0.25, 0.39, 0.34])
    ft = d2["headline_and_convergence"]["finite_T"]
    Ts = [r["kBT"] for r in ft]
    ins.plot(Ts, [r["C_SC"] for r in ft], "o-", color="#1f77b4", ms=3, lw=1.4, label=r"$C_{SC}$")
    ins.plot(Ts, [r["C_N"] for r in ft], "s--", color="#333333", ms=3, lw=1.2, label=r"$C_N$")
    ins.axvline(d2["headline_and_convergence"]["Tc_linear_Nk601"], color="red", ls="--", lw=1.0)
    ins.set_title(r"$k_B T_c = 0.0082t$", fontsize=7.5)
    ins.set_xlabel(r"$k_B T / t$", fontsize=7.0)
    ins.tick_params(labelsize=6.5)

    # Panel (c): Delta C across (n, U) grid
    ax = axes[1, 0]
    ugrid = d2["phase_diagrams_and_dome"]["U_n_grid"]
    colors = {30.0: "#d62728", 50.0: "#ff7f0e", 75.0: "#1f77b4", 90.0: "#9467bd", 115.0: "#7f7f7f"}
    for U in (30.0, 50.0, 75.0, 90.0, 115.0):
        rows = [r for r in ugrid if r["U"] == U]
        ax.plot([r["n"] for r in rows], [r["Delta_C_100"] for r in rows], "o-", color=colors[U],
                lw=1.7, ms=4.0, label=f"$U/t = {int(U)}$")
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"Electron Filling $n$")
    ax.set_ylabel(r"$\Delta C = C_{\mathrm{SC}} - C_N$ at $\mathbf{r}=(1,0)a$")
    ax.set_title(r"(c) Extreme Parameter Fragility: $\Delta C > 0$ Only at $n \lesssim 0.04$, Else $\Delta C \leq 0$")
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.88)

    # Panel (d): Full-filling dome test
    ax = axes[1, 1]
    dome = d2["phase_diagrams_and_dome"]["full_filling_dome"]
    nd = np.array([r["n"] for r in dome])
    gaps = np.array([r["gap_rms"] for r in dome])
    dc100 = np.array([r["Delta_C_100"] for r in dome])
    dc025 = np.array([r["Delta_C_025"] for r in dome])
    ax.plot(nd, gaps, "k-", lw=2.2, label=r"Gap RMS $\Delta_{\mathrm{rms}}/t$ (SC domes)")
    ax.set_xlabel(r"Full Filling Range $n \in [0.004, 1.95]$ ($U=75, V_{SO}=0.5$)")
    ax.set_ylabel(r"SC Gap $\Delta_{\mathrm{rms}}/t$", color="k")
    ax2 = ax.twinx()
    ax2.plot(nd, dc100, "o-", color="#1f77b4", ms=3.5, lw=1.6, label=r"$\Delta C(\mathbf{r}=(1,0)a)$")
    ax2.plot(nd, dc025, "s--", color="#d62728", ms=3.5, lw=1.6, label=r"$\Delta C(\mathbf{r}=(0.25,0)a)$")
    ax2.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax2.set_ylabel(r"$\Delta C = C_{\mathrm{SC}} - C_N$", color="#1f77b4")
    ax2.spines["top"].set_visible(False)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="center", framealpha=0.88)
    ax.set_title(r"(d) Dome Test: Concurrence Does NOT Track the SC Dome ($C_{100}=0$ on Main Dome)")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"part2_low_density_sc_and_phase_diagram.{ext}"), bbox_inches="tight")
    plt.close(fig)


def make_fig_part3() -> None:
    with open(os.path.join(DATA_DIR, "part3_fractional_vs_lattice_audit.json")) as f:
        d3 = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel (a): r-scan Raw vs Lowdin vs Product-state artifact
    ax = axes[0]
    rrows = d3["counterexamples_and_fixes"]["r_scan_rows"]
    rx = np.array([r["rx_over_a"] for r in rrows])
    ax.plot(rx, [r["C_product_artifact"] for r in rrows], "k-", lw=2.2, label=r"Unentangled $T=\infty$ / $n=2$ product")
    ax.plot(rx, [r["C_raw_n1875"] for r in rrows], "--", color="#d62728", lw=1.8, label=r"$n=1.875$ Raw (non-orthogonal)")
    ax.plot(rx, [r["C_lowdin_n1875"] for r in rrows], "-", color="#ff7f0e", lw=2.2, label=r"$n=1.875$ Löwdin (canonical $\equiv 0$)")
    ax.plot(rx, [r["C_raw_n0004"] for r in rrows], ":", color="#1f77b4", lw=1.8, label=r"$n=0.004$ Raw")
    ax.plot(rx, [r["C_lowdin_n0004"] for r in rrows], "-.", color="#2ca02c", lw=1.8, label=r"$n=0.004$ Löwdin")
    ax.axvline(0.25, color="purple", ls=":", lw=1.3, label=r"Manuscript $r=0.25a$ ($C_{prod}=0.5222$)")
    ax.axvline(0.443, color="gray", ls="--", lw=1.0, label=r"Threshold $r_c=0.443a$ ($|S_0|=1/\sqrt{2}$)")
    ax.set_xlabel(r"Separation $r_x / a$ ($r_y = 0$)")
    ax.set_ylabel("Concurrence $C$")
    ax.set_title("(a) Non-Orthogonal Overlap Artifact vs Canonical Löwdin Fix")
    ax.set_xlim(0.05, 2.5)
    ax.set_ylim(-0.04, 1.05)
    ax.legend(fontsize=6.9, loc="lower right", bbox_to_anchor=(0.99, 0.08), framealpha=0.90)

    # Panel (b): BZ periodicity breaking
    ax = axes[1]
    bz = d3["overlap_and_bz_breaking"]["bz_periodicity_breaking"]
    bz_keys = ["BZ_symm_-pi_pi", "BZ_pos_0_2pi", "BZ_half_-pi2_3pi2", "BZ_asym_-pi3_5pi3"]
    bz_lbls = [r"$[-\pi,\pi)^2$", r"$[0,2\pi)^2$", r"$[-\frac{\pi}{2},\frac{3\pi}{2})^2$", r"$[-\frac{\pi}{3},\frac{5\pi}{3})\times\dots$"]
    x = np.arange(4)
    w = 0.25
    v1 = [bz["U75_n1.875"][k]["r025"]["C_spin"] for k in bz_keys]
    v2 = [bz["U75_n0.004"][k]["r025"]["C_spin"] for k in bz_keys]
    v3 = [bz["U75_n0.004"][k]["r100"]["C_spin"] for k in bz_keys]
    ax.bar(x - w, v1, width=w, color="#d62728", label=r"$n=1.875, r=0.25a$ (BZ-dependent!)")
    ax.bar(x, v2, width=w, color="#1f77b4", label=r"$n=0.004, r=0.25a$ (BZ-dependent!)")
    ax.bar(x + w, v3, width=w, color="#2ca02c", label=r"$n=0.004, r=(1,0)a$ (exact periodic)")
    ax.set_xticks(x)
    ax.set_xticklabels(bz_lbls)
    ax.set_ylabel(r"Spin Concurrence $C_{spin}$")
    ax.set_title("(b) BZ-Unit-Cell Dependence at $r=0.25a$ vs Invariance at $(1,0)a$")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=7.2, loc="upper right", framealpha=0.88)

    # Panel (c): Physical lattice site recalculation
    ax = axes[2]
    srows = d3["physical_lattice_sites"]["site_rows"]
    r_order = ["r_025_0_unphysical", "r_1_0", "r_1_1", "r_2_0", "r_2_1", "r_2_2"]
    r_lbls = [r"$(0.25,0)^*$", r"$(1,0)$", r"$(1,1)$", r"$(2,0)$", r"$(2,1)$", r"$(2,2)$"]
    def get_vals(reg, key):
        mp = {r["r_label"]: r[key] for r in srows if r["regime"] == reg}
        return [mp[k] for k in r_order]
    xp = np.arange(len(r_order))
    ax.plot(xp, get_vals("U75_V0.5_n1.875", "C_spin_SC"), "o-", color="#d62728", lw=2.0, label=r"$U=75, n=1.875$ SC ($=0$ at lattice sites!)")
    ax.plot(xp, get_vals("U75_V0.5_n0.004", "C_spin_SC"), "s-", color="#1f77b4", lw=2.0, label=r"$U=75, n=0.004$ SC")
    ax.plot(xp, get_vals("U75_V0.5_n0.004", "C_spin_N"), "^--", color="#333333", lw=1.6, label=r"$U=75, n=0.004$ Normal")
    ax.plot(xp, get_vals("U75_V0.5_n0.020", "C_spin_SC"), "d:", color="#ff7f0e", lw=1.6, label=r"$U=75, n=0.020$ SC")
    ax.plot(xp, get_vals("U30_V0.5_n0.100", "C_spin_SC"), "v-.", color="#9467bd", lw=1.6, label=r"$U=30, n=0.100$ SC ($\Delta C<0$)")
    ax.axvspan(-0.4, 0.45, color="red", alpha=0.08, label="Non-lattice zone ($S_0=0.90$)")
    ax.set_xticks(xp)
    ax.set_xticklabels(r_lbls)
    ax.set_ylabel(r"Spin Concurrence $C_{spin}$")
    ax.set_xlabel(r"Lattice Separation Vector $\mathbf{r}/a$")
    ax.set_title("(c) Recalculation Across Physical Integer Lattice Sites")
    ax.set_ylim(-0.04, 1.32)
    ax.legend(fontsize=6.9, loc="upper right", framealpha=0.90)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"part3_fractional_vs_lattice_audit.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_part1()
    make_fig_part2()
    make_fig_part3()
    print("Generated all 3 audit figures in", FIG_DIR)
