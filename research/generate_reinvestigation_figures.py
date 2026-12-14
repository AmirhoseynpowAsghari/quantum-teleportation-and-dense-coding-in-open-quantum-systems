"""Generate publication-quality figures for the HHM Reinvestigation (Secs. 2-10).

Reads verified data from:
  research/data/hhm_reinvestigation_results.json
  research/data/csv/reinv_test_ab_gauges.csv
  research/data/csv/reinv_benchmarks_r.csv
  research/data/csv/reinv_density_scan_u75.csv
  research/data/csv/reinv_vso_scan_u90.csv
  research/data/csv/reinv_open_system_dynamics.csv

Saves PNG (300 dpi) and PDF figures under research/figs/.
"""
from __future__ import annotations

import csv
import json
import os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CSV_DIR = os.path.join(DATA_DIR, "csv")
FIG_DIR = os.path.join(HERE, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.linewidth": 0.9,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def load_csv(name: str) -> list[dict]:
    with open(os.path.join(CSV_DIR, name), newline="") as f:
        return list(csv.DictReader(f))


def save_both(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"{stem}.{ext}")
        fig.savefig(out, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  Saved {stem}.{{png,pdf}}")


def fig1_gauge_wannier_overlap(res: dict) -> None:
    rows_ab = load_csv("reinv_test_ab_gauges.csv")
    rows_b = load_csv("reinv_benchmarks_r.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # Panel (a): Test A vs Test B across G0..G11
    ax = axes[0]
    g_order = [
        ("G0_HHM_default", "G0"), ("G1_const_shift", "G1"), ("G2_odd_sinkx", "G2"),
        ("G3_even_coskx", "G3"), ("G4_even_C4v", "G4"), ("G5_rel_even", "G5"),
        ("G6_dn_real", "G6"), ("G7_symm_half_theta", "G7"), ("G8_pi_coskxky", "G8"),
        ("G9_chirality_twist", "G9"), ("G10_singular_vortex", "G10"), ("G11_arbitrary_random", "G11"),
    ]
    x = np.arange(len(g_order))
    for case, lbl, col, mk in [
        ("U75_n0.004_V0.5_r10", "U=75, n=0.004, r=(1,0)", "#1b6ca8", "o"),
        ("U75_n1.875_V0.5_r11", "U=75, n=1.875, r=(1,1)", "#d95f02", "s"),
    ]:
        sub = {r["gauge"]: r for r in rows_ab if r["benchmark"] == case}
        ta = [float(sub[g]["TestA_C11"]) for g, _ in g_order]
        tb = [float(sub[g]["TestB_C11"]) for g, _ in g_order]
        ax.plot(x, ta, linestyle="--", marker=mk, ms=4.8, alpha=0.85, color=col,
                label=f"Test A ({lbl})")
        ax.plot(x, tb, linestyle="-", marker="^", ms=4.5, lw=2.0, color=col,
                label=f"Test B ({lbl})")
    ax.set_xticks(x)
    ax.set_xticklabels([s for _, s in g_order], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel(r"Helicity-band concurrence $C^{(1,1)}_{\mathrm{band}}$")
    ax.set_title("(a) Gauge Test A (fixed FT) vs. Test B (orbital-covariant)")
    ax.set_ylim(-0.04, 1.24)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True)

    # Panel (b): Wannier tail |w_dn(Rx,0)| and Rx^2 |w_dn| -> sqrt(2)/pi
    ax = axes[1]
    prof = res["exp5_wannier_profile"]["profile_Nk801"]
    axis_pts = sorted([p for p in prof if p["ry"] == 0 and p["rx"] >= 1], key=lambda p: p["rx"])
    odd_pts = [p for p in axis_pts if p["rx"] % 2 == 1]
    even_pts = [p for p in axis_pts if p["rx"] % 2 == 0]
    rx_odd = np.array([p["rx"] for p in odd_pts], float)
    wd_odd = np.array([p["abs_w_dn"] for p in odd_pts], float)
    rx_all = np.array([p["rx"] for p in odd_pts], float)
    prod_odd = np.array([p["abs_wd_times_R2"] for p in odd_pts], float)

    ax.loglog(rx_odd, wd_odd, "o-", color="#1b6ca8", lw=1.8, ms=5,
              label=r"$|w_\downarrow^{\mathrm{ref}}(R_x,0)|$ (odd $R_x$)")
    if even_pts:
        ax.loglog([p["rx"] for p in even_pts], [max(p["abs_w_dn"], 1e-12) for p in even_pts],
                  "x", color="#999999", ms=6, label=r"Even $R_x+R_y$ ($=0$, $N_k^{-2}$ floor)")
    ax.loglog(rx_odd, (np.sqrt(2.0) / np.pi) / (rx_odd ** 2), "--", color="#d95f02", lw=1.5,
              label=r"Asymptotic $(\sqrt{2}/\pi)/R_x^2$")
    ax.set_xlabel(r"Lattice separation $R_x$ ($R_y=0$)")
    ax.set_ylabel(r"Wannier amplitude $|w_\downarrow^{\mathrm{ref}}(R)|$")
    ax.set_title(r"(b) Real-space helicity orbital ($N_k=801$, $\langle r^2\rangle\sim\ln N_k$)")
    ax.grid(which="both", alpha=0.22)
    ax.legend(loc="lower left", fontsize=7.6)

    # Inset: R_x^2 |w_dn| -> sqrt(2)/pi
    ax_in = ax.inset_axes([0.46, 0.50, 0.50, 0.42])
    ax_in.semilogx(rx_odd, prod_odd, "o-", ms=3.5, color="#1b6ca8", lw=1.3)
    ax_in.axhline(np.sqrt(2.0) / np.pi, ls="--", color="#d95f02", lw=1.2)
    ax_in.set_title(r"$R_x^2|w_\downarrow|\to \sqrt{2}/\pi$", fontsize=7.8, pad=2)
    ax_in.set_ylim(0.30, 0.56)
    ax_in.tick_params(labelsize=7)
    ax_in.grid(alpha=0.25)

    # Panel (c): Fractional r=(0.25,0) unorthogonalized vs Lowdin vs integer r=(1,0)
    ax = axes[2]
    bms = [
        ("U75_n1.875_V0.5", "75, 1.875"),
        ("U75_n0.004_V0.5", "75, 0.004"),
        ("U30_n0.100_V0.5", "30, 0.100"),
        ("U90_n0.300_V0.5", "90, 0.300"),
        ("U90_n0.778_V1.2", "90, 7/9"),
    ]
    xi = np.arange(len(bms))
    w = 0.26
    raw_spin = []; low_spin = []; lat_spin = []; neg_flags = []
    for bm, _ in bms:
        r025 = [r for r in rows_b if r["benchmark"] == bm and r["r_label"] == "r_0.25_0" and r["basis"] == "spin"][0]
        r10 = [r for r in rows_b if r["benchmark"] == bm and r["r_label"] == "r_1_0" and r["basis"] == "spin"][0]
        raw_spin.append(float(r025["C_11"]))
        low_spin.append(float(r025["C_lowdin_11"]))
        lat_spin.append(float(r10["C_11"]))
        neg_flags.append((float(r025["min_eig_11"]), float(r025["S_CHSH_11"])))
    ax.bar(xi - w, raw_spin, width=w, color="#d62728", alpha=0.82,
           label=r"Raw $r=(0.25,0)$ (non-PSD when $W_{AB}\neq 0$)")
    ax.bar(xi, low_spin, width=w, color="#2ca02c", alpha=0.88,
           label=r"Löwdin $r=(0.25,0)$ (canonical, PSD)")
    ax.bar(xi + w, lat_spin, width=w, color="#1f77b4", alpha=0.88,
           label=r"Lattice $r=(1,0)$ (exact, PSD)")
    for idx, (meig, chsh) in enumerate(neg_flags):
        if meig < -1e-6:
            ax.annotate(f"min eig={meig:.2f}\nCHSH={chsh:.2f}",
                        xy=(xi[idx] - w, raw_spin[idx]),
                        xytext=(xi[idx] + 0.15, 0.87),
                        fontsize=7.0, color="#a00000", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#a00000", lw=0.9))
    ax.set_xticks(xi)
    ax.set_xticklabels([s for _, s in bms], fontsize=8.3)
    ax.set_xlabel(r"Benchmark $(U, n)$")
    ax.set_ylabel(r"Spin concurrence $C^{(1,1)}$")
    ax.set_title(r"(c) Non-lattice overlap $|W_{AB}|=0.90$: raw failure vs. Löwdin")
    ax.set_ylim(0.0, 1.30)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2)

    fig.tight_layout()
    save_both(fig, "reinv_fig1_gauge_and_wannier")


def fig2_benchmarks_vso0_ed(res: dict) -> None:
    rows_b = load_csv("reinv_benchmarks_r.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # Panel (a): Spatial profile across integer r for U=75, n=1.875 and n=0.004
    ax = axes[0]
    r_labs = ["r_1_0", "r_1_1", "r_2_0", "r_2_1", "r_2_2"]
    r_lbl_txt = ["(1,0)", "(1,1)", "(2,0)", "(2,1)", "(2,2)"]
    xr = np.arange(len(r_labs))
    for bm, basis, lbl, col, ls, mk in [
        ("U75_n1.875_V0.5", "spin", r"(75, 1.875) spin $C^{(1,1)}$", "#1b6ca8", "-", "o"),
        ("U75_n1.875_V0.5", "spin_corr", r"(75, 1.875) spin $C^{\mathrm{corr}}$", "#1b6ca8", "--", "x"),
        ("U75_n1.875_V0.5", "band", r"(75, 1.875) band $C^{(1,1)}$", "#d95f02", "-", "s"),
        ("U75_n0.004_V0.5", "spin", r"(75, 0.004) spin $C^{(1,1)}$", "#2ca02c", "-", "^"),
        ("U90_n0.300_V0.5", "spin", r"(90, 0.300) normal $C^{(1,1)}$", "#9467bd", "-.", "D"),
    ]:
        vals = []
        for rl in r_labs:
            b_true = "spin" if basis.startswith("spin") else "band"
            rec = [r for r in rows_b if r["benchmark"] == bm and r["r_label"] == rl and r["basis"] == b_true][0]
            vals.append(float(rec["C_corr"] if basis == "spin_corr" else rec["C_11"]))
        ax.plot(xr, vals, linestyle=ls, marker=mk, ms=5.2, lw=1.7, color=col, label=lbl)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbl_txt)
    ax.set_xlabel(r"Lattice separation vector $\mathbf{r}=(r_x, r_y)$")
    ax.set_ylabel("Concurrence")
    ax.set_title(r"(a) Exact $C^{(1,1)}$ vs. $C^{\mathrm{corr}}$ across lattice $\mathbf{r}$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=7.3)

    # Panel (b): Smooth V_SO -> 0+ limit
    ax = axes[1]
    for key, lbl, col, mk in [
        ("n_0.004", r"$n=0.004$ spin $C^{(1,1)}(1,0)$", "#1b6ca8", "o"),
        ("n_0.004", r"$n=0.004$ band $C^{(1,1)}(1,0)$", "#1b6ca8", "^"),
        ("n_1.875", r"$n=1.875$ spin $C^{(1,1)}(1,0)$", "#d95f02", "s"),
        ("n_1.875", r"$n=1.875$ band $C^{(1,1)}(1,0)$", "#d95f02", "D"),
    ]:
        sub = res["exp3_benchmarks_and_limits"]["vso_zero_limit"][key]
        vs = [max(r["V_SO"], 1e-9) for r in sub]
        ys = [r["spin_C11_r10"] if "spin" in lbl else r["band_C11_r10"] for r in sub]
        ls = "-" if "spin" in lbl else "--"
        ax.semilogx(vs, ys, linestyle=ls, marker=mk, ms=5, lw=1.7, color=col, label=lbl)
    ax.set_xticks([1e-9, 1e-8, 1e-5, 1e-3, 1e-2, 1e-1, 0.5])
    ax.set_xticklabels(["0", r"$10^{-8}$", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-2}$", "0.1", "0.5"], fontsize=8)
    ax.set_xlabel(r"Rashba coupling $V_{\mathrm{SO}}$")
    ax.set_ylabel(r"Concurrence $C^{(1,1)}(1,0)$")
    ax.set_title(r"(b) Smooth $V_{\mathrm{SO}}\to 0^+$ limit ($U=75$, $N_k=401$)")
    ax.set_ylim(-0.04, 1.04)
    ax.grid(which="both", alpha=0.22)
    ax.legend(loc="center left", fontsize=7.3)

    # Panel (c): Beyond-BdG Pair-Space ED & Interband Mixing
    ax = axes[2]
    ed4 = res["exp4_pair_transfer_and_ed"]["pair_ed_4x4"]
    labels = [
        f"Np={r['n_pairs']}, V={r['V_SO']}\nv+-={int(r['vpm_scale'])}"
        for r in ed4
    ]
    S_bits = [r["S_Hp_Hm_bits"] for r in ed4]
    covs = [abs(r["Cov_Np_Nm"]) for r in ed4]
    xe = np.arange(len(labels))
    w = 0.36
    ax.bar(xe - w / 2, S_bits, width=w, color="#1b6ca8", label=r"$S(\mathcal{H}_+|\mathcal{H}_-)$ [bits]")
    ax.bar(xe + w / 2, covs, width=w, color="#d95f02", label=r"$|\mathrm{Cov}(N_+,N_-)|$")
    for i, (sv, cv) in enumerate(zip(S_bits, covs)):
        ax.text(xe[i] - w / 2, sv + 0.04, f"{sv:.2f}", ha="center", fontsize=7.2)
        ax.text(xe[i] + w / 2, cv + 0.04, f"{cv:.2f}", ha="center", fontsize=7.2)
    ax.set_xticks(xe)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Interband entanglement / pair covariance")
    ax.set_title(r"(c) $4\times 4$ Eq. (19) ED: $V_{+-}$ driven interband entanglement")
    ax.set_ylim(0, 2.35)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout()
    save_both(fig, "reinv_fig2_rdm_benchmarks_and_ed")


def fig3_density_qpt_u75() -> None:
    rows = load_csv("reinv_density_scan_u75.csv")
    n = np.array([float(r["n"]) for r in rows])
    D0 = np.array([float(r["Delta0"]) for r in rows])
    DS = np.array([float(r["DeltaS"]) for r in rows])
    lam = np.array([float(r["lam_cont"]) for r in rows])
    sC11 = np.array([float(r["spin_C11_r10"]) for r in rows])
    sC11_raw = np.array([float(r["spin_C11_r10_raw"]) for r in rows])
    sCc = np.array([float(r["spin_Ccorr_r10"]) for r in rows])
    bC11 = np.array([float(r["band_C11_r10"]) for r in rows])
    bC11_r11 = np.array([float(r["band_C11_r11"]) for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # Panel (a): Gaps + dual domes + Lifshitz transitions
    ax = axes[0]
    ax.plot(n, D0, "o-", ms=3, lw=1.7, color="#1b6ca8", label=r"$\Delta^0$")
    ax.plot(n, DS, "s-", ms=2.8, lw=1.6, color="#d95f02", label=r"$\Delta^s$")
    ax.axvspan(0.45, 0.62, color="#cccccc", alpha=0.35, label=r"Normal corridor $[0.45, 0.62]$")
    for nL, txt, ytxt in [
        (0.0710, r"$n_L^-=0.071$", 1.55),
        (0.219, r"$n_{c,1}\approx0.22$", 1.10),
        (1.000, r"$n_D=1.00$", 1.75),
        (1.019, r"$n_{c,2}\approx1.02$", 1.30),
        (1.929, r"$n_L^+=1.929$", 1.55),
    ]:
        ax.axvline(nL, ls=":", color="#555555", lw=1.1)
    ax.text(0.16, 1.15, "Dilute\nSC dome", fontsize=7.5, color="#1b6ca8")
    ax.text(1.42, 1.85, "High-density\nSC dome", fontsize=7.6, color="#1b6ca8")
    ax.text(0.535, 0.85, "Normal\n(no SC,\nno QPT)", fontsize=7.5, ha="center", color="#444444")
    ax.set_xlabel(r"Filling $n$")
    ax.set_ylabel("Pair gap parameters")
    ax.set_title(r"(a) Dual SC domes & Lifshitz points ($U=75, V_{\mathrm{SO}}=0.5$)")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-0.3, 2.35)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel (b): C11 vs Ccorr across n
    ax = axes[1]
    ax.plot(n, sC11, "-", lw=2.0, color="#1b6ca8", label=r"Spin $C^{(1,1)}(1,0)$ (exact)")
    ax.plot(n, sCc, "--", lw=1.8, color="#d62728", label=r"Spin $C^{\mathrm{corr}}(1,0)$ (Wootters ESD at $n=0.416$)")
    ax.plot(n, bC11, "-", lw=1.8, color="#2ca02c", label=r"Band $C^{(1,1)}(1,0)$")
    ax.plot(n, bC11_r11, "-.", lw=1.7, color="#9467bd", label=r"Band $C^{(1,1)}(1,1)$")
    ax.axvspan(0.45, 0.62, color="#cccccc", alpha=0.35)
    ax.axvline(0.416, ls=":", color="#d62728", lw=1.2)
    ax.axvline(0.0710, ls=":", color="#2ca02c", lw=1.0)
    ax.axvline(1.929, ls=":", color="#2ca02c", lw=1.0)
    ax.set_xlabel(r"Filling $n$")
    ax.set_ylabel("Concurrence")
    ax.set_title(r"(b) Exact $C^{(1,1)}$ vs. $C^{\mathrm{corr}}$ across $n \in [0.004, 1.98]$")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-0.04, 1.04)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", fontsize=7.3)

    # Panel (c): Zoom in [0.38, 0.68] showing smooth C11 vs Wootters ESD kink in Ccorr
    ax = axes[2]
    m = (n >= 0.38) & (n <= 0.68)
    ax.plot(n[m], sC11[m], "o-", ms=3.5, lw=2.0, color="#1b6ca8", label=r"Spin $C^{(1,1)}(1,0)$ (smooth)")
    ax.plot(n[m], bC11[m], "s-", ms=3.2, lw=1.8, color="#2ca02c", label=r"Band $C^{(1,1)}(1,0)$ (smooth)")
    ax.plot(n[m], sCc[m], "^--", ms=3.8, lw=1.8, color="#d62728", label=r"Spin $C^{\mathrm{corr}}(1,0)$ (kink at $0.416$)")
    ax.axvspan(0.45, 0.62, color="#cccccc", alpha=0.35, label=r"$[0.45, 0.62]$ normal corridor")
    ax.annotate("Wootters ESD\nkink (no QPT)", xy=(0.416, 0.002), xytext=(0.46, 0.035),
                fontsize=7.6, color="#a00000",
                arrowprops=dict(arrowstyle="->", color="#a00000", lw=1.0))
    ax.set_xlabel(r"Filling $n$")
    ax.set_ylabel("Concurrence")
    ax.set_title(r"(c) Normal corridor zoom: smooth $C^{(1,1)}$ vs. ESD artifact")
    ax.set_ylim(-0.01, 0.22)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2)

    fig.tight_layout()
    save_both(fig, "reinv_fig3_density_qpt_u75")


def fig4_vso_qpt_and_conv(res: dict) -> None:
    rows_v = load_csv("reinv_vso_scan_u90.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # Panel (a): U=90, n=0.30 V_SO scan
    ax = axes[0]
    s03 = [r for r in rows_v if abs(float(r["n"]) - 0.30) < 1e-4]
    v = np.array([float(r["V_SO"]) for r in s03])
    d0 = np.array([float(r["Delta0"]) for r in s03])
    sc11 = np.array([float(r["spin_C11_r10"]) for r in s03])
    bc11 = np.array([float(r["band_C11_r10"]) for r in s03])
    lam = np.array([float(r["lam_cont"]) for r in s03])

    ax.plot(v, sc11, "o-", ms=3.5, lw=1.8, color="#1b6ca8", label=r"Spin $C^{(1,1)}(1,0)$")
    ax.plot(v, bc11, "s-", ms=3.5, lw=1.8, color="#2ca02c", label=r"Band $C^{(1,1)}(1,0)$")
    ax.plot(v, d0, "^-", ms=3.5, lw=1.6, color="#d95f02", label=r"$\Delta^0(V_{\mathrm{SO}})$")
    ax.axvline(1.041, ls="--", color="#d95f02", lw=1.3, label=r"$V_c \approx 1.041$ ($\lambda_{\mathrm{cont}}=1$)")
    ax.axvline(1.25, ls=":", color="#555555", lw=1.2, label=r"$V_L \approx 1.25$ ($n_-\to 0$)")
    ax.set_xlabel(r"Rashba coupling $V_{\mathrm{SO}}$")
    ax.set_ylabel(r"Concurrence / gap $\Delta^0$")
    ax.set_title(r"(a) $U=90, n=0.30$: SOC-induced SC & Lifshitz depletion")
    ax.set_ylim(-0.02, 0.42)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2)

    # Panel (b): U=90, n=7/9 V_SO scan (full nodal gap branch!)
    ax = axes[1]
    s79 = [r for r in rows_v if abs(float(r["n"]) - 7.0 / 9.0) < 1e-4]
    v2 = np.array([float(r["V_SO"]) for r in s79])
    d02 = np.array([float(r["Delta0"]) for r in s79])
    ds2 = np.array([float(r["DeltaS"]) for r in s79])
    sc112 = np.array([float(r["spin_C11_r10"]) for r in s79])
    bc112 = np.array([float(r["band_C11_r10"]) for r in s79])

    ax2 = ax.twinx()
    l1, = ax.plot(v2, sc112, "o-", ms=3.5, lw=1.8, color="#1b6ca8", label=r"Spin $C^{(1,1)}(1,0)$")
    l2, = ax.plot(v2, bc112, "s-", ms=3.5, lw=1.8, color="#2ca02c", label=r"Band $C^{(1,1)}(1,0)$")
    l3, = ax2.plot(v2, d02, "^--", ms=3.5, lw=1.6, color="#d95f02", label=r"$\Delta^0$ (nodal SC)")
    l4, = ax2.plot(v2, np.abs(ds2), "v:", ms=3.5, lw=1.5, color="#9467bd", label=r"$|\Delta^s|$")
    ax.axvline(1.149, ls="--", color="#d95f02", lw=1.3)
    ax.text(1.158, 0.056, r"$V_c \approx 1.15$", fontsize=7.8, color="#d95f02")
    ax.set_xlabel(r"Rashba coupling $V_{\mathrm{SO}}$")
    ax.set_ylabel(r"Concurrence $C^{(1,1)}(1,0)$")
    ax2.set_ylabel(r"Nodal gap amplitudes $\Delta^0, |\Delta^s|$", color="#d95f02")
    ax.set_title(r"(b) $U=90, n=7/9$: nodal-gap SC recovery ($V_{\mathrm{SO}}\geq 1.16$)")
    ax.set_ylim(-0.003, 0.065)
    ax2.set_ylim(-0.1, 2.3)
    ax.grid(alpha=0.25)
    ax.legend(handles=[l1, l2, l3, l4], loc="center left", fontsize=7.2)

    # Panel (c): Nk convergence across 101..801
    ax = axes[2]
    conv = res["exp1_convergence_and_trim"]["convergence"]
    for key, lbl, col, mk in [
        ("U75_n1.875_V0.5", "(75, 1.875, 0.5) spin", "#1b6ca8", "o"),
        ("U75_n0.004_V0.5", "(75, 0.004, 0.5) spin", "#2ca02c", "^"),
        ("U30_n0.100_V0.5", "(30, 0.100, 0.5) spin", "#d95f02", "s"),
        ("U90_n0.778_V1.2", "(90, 7/9, 1.2) nodal spin", "#9467bd", "D"),
    ]:
        pts = conv[key]
        nks = [p["Nk"] for p in pts]
        vals = [p["spin_C11_r10"] for p in pts]
        ax.plot(nks, vals, marker=mk, ms=5.2, lw=1.7, color=col, label=lbl)
    ax.set_xticks([101, 201, 401, 601, 801])
    ax.set_xlabel(r"BZ grid size $N_k$")
    ax.set_ylabel(r"Spin concurrence $C^{(1,1)}(1,0)$")
    ax.set_title(r"(c) $N_k$ grid convergence ($101 \to 801$)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", fontsize=7.3)

    fig.tight_layout()
    save_both(fig, "reinv_fig4_vso_qpt_u90")


def fig5_qi_and_open_systems(res: dict) -> None:
    rows_dyn = load_csv("reinv_open_system_dynamics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # Panel (a): Open-system Concurrence C(t) for U75_n1.875_r10_spin & r11_band revival
    ax = axes[0]
    for ch, lbl, col, ls in [
        ("AD_nonmarkov", "AD Non-Markov (spin r10)", "#d62728", "-"),
        ("AD_markov", "AD Markov (spin r10)", "#d95f02", "--"),
        ("OU_deph_indep", "OU Indep Deph (spin r10)", "#1b6ca8", "-."),
        ("OU_deph_common", "OU Common DFS (spin r10)", "#2ca02c", "-"),
    ]:
        sub = [r for r in rows_dyn if r["case"] == "U75_n1.875_V0.5_r10_spin" and r["channel"] == ch]
        t = [float(r["t"]) for r in sub]
        C = [float(r["C"]) for r in sub]
        ax.plot(t, C, linestyle=ls, lw=1.8, color=col, label=lbl)
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.03, 0.74)
    ax.set_xlabel(r"Dimensionless time $\tau$")
    ax.set_ylabel(r"Concurrence $C(\tau)$")
    ax.set_title(r"(a) Entanglement dynamics at $(U=75, n=1.875)$")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2)

    # Inset: band r=(1,1) ESD & revival under AD_nonmarkov
    ax_in = ax.inset_axes([0.50, 0.14, 0.47, 0.30])
    sub_rev = [r for r in rows_dyn if r["case"] == "U75_n1.875_V0.5_r11_band" and r["channel"] == "AD_nonmarkov"]
    t_r = [float(r["t"]) for r in sub_rev if float(r["t"]) <= 25.0]
    c_r = [float(r["C"]) for r in sub_rev if float(r["t"]) <= 25.0]
    ax_in.plot(t_r, c_r, "-", color="#d62728", lw=1.5)
    ax_in.set_title(r"Band $r=(1,1)$ AD ESD & revival", fontsize=7.0, pad=2)
    ax_in.set_ylim(-0.002, 0.015)
    ax_in.set_xlim(3, 20)
    ax_in.tick_params(labelsize=6.5)
    ax_in.grid(alpha=0.25)

    # Panel (b): Teleportation fidelity F_opt(t) vs classical bound 2/3
    ax = axes[1]
    for case, ch, lbl, col, ls in [
        ("U75_n0.004_V0.5_r10_spin", "OU_deph_common", "(75, 0.004) OU Common", "#2ca02c", "-"),
        ("U75_n0.004_V0.5_r10_spin", "OU_deph_indep", "(75, 0.004) OU Indep", "#1b6ca8", "-."),
        ("U75_n0.004_V0.5_r10_spin", "AD_markov", "(75, 0.004) AD Markov", "#d95f02", "--"),
        ("U75_n0.004_V0.5_r10_spin", "AD_nonmarkov", "(75, 0.004) AD Non-Markov", "#d62728", "-"),
        ("U75_n1.875_V0.5_r10_spin", "OU_deph_common", "(75, 1.875) OU Common", "#9467bd", ":"),
    ]:
        sub = [r for r in rows_dyn if r["case"] == case and r["channel"] == ch]
        t = [float(r["t"]) for r in sub]
        F = [float(r["F_opt"]) for r in sub]
        ax.plot(t, F, linestyle=ls, lw=1.8, color=col, label=lbl)
    ax.axhline(2.0 / 3.0, ls="--", color="#333333", lw=1.2, label=r"Classical limit $2/3$")
    ax.set_xlim(0, 40)
    ax.set_ylim(0.55, 1.03)
    ax.set_xlabel(r"Dimensionless time $\tau$")
    ax.set_ylabel(r"Optimal teleportation fidelity $F_{\mathrm{opt}}(\tau)$")
    ax.set_title(r"(b) Quantum teleportation fidelity $F_{\mathrm{opt}}(\tau)$")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), fontsize=6.8)

    # Panel (c): Dense-coding Holevo capacity chi_DC(t) vs classical bound 1 bit
    ax = axes[2]
    for case, ch, lbl, col, ls in [
        ("U75_n0.004_V0.5_r10_spin", "OU_deph_common", "(75, 0.004) OU Common", "#2ca02c", "-"),
        ("U75_n0.004_V0.5_r10_spin", "OU_deph_indep", "(75, 0.004) OU Indep", "#1b6ca8", "-."),
        ("U75_n0.004_V0.5_r10_spin", "AD_markov", "(75, 0.004) AD Markov", "#d95f02", "--"),
        ("U75_n0.004_V0.5_r10_spin", "AD_nonmarkov", "(75, 0.004) AD Non-Markov", "#d62728", "-"),
        ("U75_n1.875_V0.5_r10_spin", "OU_deph_common", "(75, 1.875) OU Common", "#9467bd", ":"),
    ]:
        sub = [r for r in rows_dyn if r["case"] == case and r["channel"] == ch]
        t = [float(r["t"]) for r in sub]
        chi = [float(r["chi_DC"]) for r in sub]
        ax.plot(t, chi, linestyle=ls, lw=1.8, color=col, label=lbl)
    ax.axhline(1.0, ls="--", color="#333333", lw=1.2, label="Classical limit 1 bit")
    ax.set_xlim(0, 40)
    ax.set_ylim(0.45, 2.02)
    ax.set_xlabel(r"Dimensionless time $\tau$")
    ax.set_ylabel(r"Dense-coding Holevo capacity $\chi_{\mathrm{DC}}(\tau)$ [bits]")
    ax.set_title(r"(c) Dense-coding capacity $\chi_{\mathrm{DC}}(\tau)$ & DFS protection")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.2)

    fig.tight_layout()
    save_both(fig, "reinv_fig5_qi_and_open_systems")


def main() -> None:
    print("Generating HHM Reinvestigation figures...")
    with open(os.path.join(DATA_DIR, "hhm_reinvestigation_results.json")) as f:
        res = json.load(f)
    fig1_gauge_wannier_overlap(res)
    fig2_benchmarks_vso0_ed(res)
    fig3_density_qpt_u75()
    fig4_vso_qpt_and_conv(res)
    fig5_qi_and_open_systems(res)
    print("All 5 reinvestigation figures saved to research/figs/.")


if __name__ == "__main__":
    main()
