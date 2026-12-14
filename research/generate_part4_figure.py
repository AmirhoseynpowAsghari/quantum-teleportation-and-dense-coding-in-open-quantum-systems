"""Generate publication-quality 6-panel summary figure for Part 4 audit."""
import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_JSON = os.path.join(HERE, "data", "part4_gauge_invariant_helicity_audit.json")
GAUGE_CSV = os.path.join(HERE, "data", "csv", "part4_gauge_test_12gauges.csv")
OUT_PNG = os.path.join(HERE, "figs", "part4_gauge_invariant_helicity.png")
OUT_PDF = os.path.join(HERE, "figs", "part4_gauge_invariant_helicity.pdf")


def main() -> int:
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    with open(DATA_JSON) as f:
        d = json.load(f)
    with open(GAUGE_CSV) as f:
        g_rows = [r for r in csv.DictReader(f) if r["regime"] == "U75_n0.004"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.2,
        "lines.linewidth": 1.6,
    })
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=200)
    fig.subplots_adjust(hspace=0.34, wspace=0.28, left=0.055, right=0.98, top=0.93, bottom=0.08)

    # Panel A: 12-Gauge Test
    ax = axes[0, 0]
    x = np.arange(len(g_rows))
    g_lbls = [r["gauge"].split("_")[0] for r in g_rows]
    ax.plot(x, [float(r["C_band_r100"]) for r in g_rows], "o-", color="#d62728", label=r"$C_{\mathrm{band}}(1,0)$ [gauge-dep.]")
    ax.plot(x, [float(r["C_spin_r100"]) for r in g_rows], "s--", color="#1f77b4", label=r"$C_{\mathrm{spin}}(1,0) = 0.9636$")
    ax.plot(x, [float(r["C_proj_p_low_r100"]) for r in g_rows], "^-", color="#2ca02c", label=r"$C_{P_+}^{\mathrm{Low}}(1,0) = 0.9718$")
    ax.plot(x, [float(r["C_2rdm_BZ"]) for r in g_rows], "D:", color="#9467bd", label=r"$\overline{C}_{2\text{-RDM}}(\mathbf{k},-\mathbf{k}) = 0.8883$")
    ax.plot(x, [float(r["C_pair_BZ_weighted"]) for r in g_rows], "v-", color="#ff7f0e", label=r"$C_{\mathrm{pair}}^w = 0.0690$")
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylim(-0.04, 1.06)
    ax.set_ylabel("Entanglement measure")
    ax.set_title("(a) 12-Gauge Invariance ($U=75, n=0.004, r=(1,0)a$)")
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", framealpha=0.9)

    # Panel B: Wannier Spread Divergence + Zeeman Extension Inset
    ax = axes[0, 1]
    ws = d["topological_obstruction"]["wannier_spread_vs_Nk"]
    nks = sorted([int(k) for k in ws.keys()])
    for gk, lbl, col, mk in [
        ("G0", r"$G_0$ (smooth, $\langle r^2\rangle \propto \ln N_k$)", "#1f77b4", "o-"),
        ("G4_C4v", r"$G_4$ ($C_{4v}$ smooth)", "#ff7f0e", "s--"),
        ("G8_pi_cos", r"$G_8$ ($\pi\cos k_x\cos k_y$)", "#2ca02c", "^-."),
        ("G7_symm_half", r"$G_7$ ($-\theta_k/2$, $\propto N_k$)", "#d62728", "d:"),
    ]:
        ax.semilogy(nks, [ws[str(n)][gk] for n in nks], mk, color=col, label=lbl)
    ax.set_xlabel(r"Grid size $N_k$")
    ax.set_ylabel(r"Wannier spread $\langle r^2 \rangle_+$ ($a^2$)")
    ax.set_title(r"(b) $\pm\pi$ TRIM Berry Obstruction: Wannier Divergence")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.9)
    # Add text box summarizing TRIM fluxes and Zeeman extension
    ze = d["topological_obstruction"]["separate_extension_zeeman_hz"]
    txt = (
        r"TRIM Berry flux: $\Gamma,M=+\pi$; $X,Y=-\pi$" + "\n"
        + r"Zeeman ext. ($n=1.875$): $S(\mathcal{H}_+|\mathcal{H}_-)$" + "\n"
        + f"$h_z=0\\to 0.6t$: ${ze[0]['S_branch_Fock_G0_bits']:.1e} \\to {ze[-1]['S_branch_Fock_G0_bits']:.4f}$ bits"
    )
    ax.text(0.35, 0.22, txt, transform=ax.transAxes, fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"))

    # Panel C: Nodal QPT at U=90, n=7/9 vs V_SO
    ax = axes[0, 2]
    r_qpt = d["qpts_and_crossovers"]["u90_nstar"]["rows"]
    Vs = [r["V_SO"] for r in r_qpt]
    ax.plot(Vs, [r["S_k_total_bits"] for r in r_qpt], "-", color="#1f77b4", label=r"$S_{\mathbf{k}|\!-\mathbf{k}}$ (bits)")
    ax.plot(Vs, [r["E_N_ferm_BZ_bits"] for r in r_qpt], "--", color="#9467bd", label=r"$E_{\mathcal{N}}^f$ (bits)")
    ax.plot(Vs, [r["C_pair_BZ_weighted"] for r in r_qpt], "-.", color="#ff7f0e", label=r"$C_{\mathrm{pair}}^w$")
    ax.plot(Vs, [r["C_2rdm_BZ"] for r in r_qpt], ":", color="#2ca02c", label=r"$\overline{C}_{2\text{-RDM}}$")
    ax.plot(Vs, [r["w_sing_odlro"] for r in r_qpt], "-", color="#8c564b", label=r"$w_{\mathrm{sing}}^{\mathrm{ODLRO}}$ (<0.5 triplet)")
    ax.plot(Vs, [r["C_spin_100"] for r in r_qpt], "-", color="#7f7f7f", alpha=0.7, label=r"$C_{\mathrm{spin}}(1,0)=0$")
    ax.axvline(1.148741, color="k", ls="--", lw=1.0, label=r"$V_c = 1.1487t$")
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$")
    ax.set_ylabel("Entanglement / singlet weight")
    ax.set_title(r"(c) Nodal QPT ($U=90, n=7/9$): Triplet-Dominated Onset")
    ax.set_ylim(-0.04, 1.12)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", ncol=2, fontsize=6.7, framealpha=0.9)

    # Panel D: Spurious Band ESD vs True GI Measures at U=90, n=0.30
    ax = axes[1, 0]
    r_03 = d["qpts_and_crossovers"]["u90_n03"]["rows"]
    V03 = [r["V_SO"] for r in r_03]
    ax.plot(V03, [r["C_band_025"] for r in r_03], "o-", markersize=3.5, color="#d62728", label=r"$C_{\mathrm{band}}(0.25a)$ [fake ESD!]")
    ax.plot(V03, [r["C_spin_025"] for r in r_03], "--", color="#1f77b4", label=r"$C_{\mathrm{spin}}(0.25a)$")
    ax.plot(V03, [r["C_proj_p_low_100"] for r in r_03], "^-", markersize=3.5, color="#2ca02c", label=r"$C_{P_+}^{\mathrm{Low}}(1,0)$")
    ax.plot(V03, [r["S_k_total_bits"] for r in r_03], "s-", markersize=3.0, color="#9467bd", label=r"$S_{\mathbf{k}|\!-\mathbf{k}}$ (bits)")
    ax.plot(V03, [r["C_pair_BZ_weighted"] for r in r_03], "-.", color="#ff7f0e", label=r"$C_{\mathrm{pair}}^w$")
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$")
    ax.set_ylabel("Entanglement measure")
    ax.set_title(r"(d) Fake Band ESD vs. GI Metrics ($U=90, n=0.30$)")
    ax.set_ylim(-0.03, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=7.0, framealpha=0.9)

    # Panel E: Full Filling Sweep U=75, V_SO=0.5
    ax = axes[1, 1]
    r_f = d["qpts_and_crossovers"]["filling_full"]
    ns = [r["n"] for r in r_f]
    ax.plot(ns, [r["C_spin_100"] for r in r_f], "-", color="#1f77b4", label=r"$C_{\mathrm{spin}}(1,0)$")
    ax.plot(ns, [r["C_proj_p_low_100"] for r in r_f], "--", color="#2ca02c", label=r"$C_{P_+}^{\mathrm{Low}}(1,0)$")
    ax.plot(ns, [r["S_spin_up_bits"] for r in r_f], "-.", color="#8c564b", label=r"$S(\mathcal{H}_\uparrow|\mathcal{H}_\downarrow)$")
    ax.plot(ns, [r["S_k_total_bits"] for r in r_f], "-", color="#9467bd", label=r"$S_{\mathbf{k}|\!-\mathbf{k}}$")
    ax.plot(ns, [r["C_pair_BZ_weighted"] for r in r_f], "-", color="#ff7f0e", label=r"$C_{\mathrm{pair}}^w$")
    ax.plot(ns, [r["C_odlro_spin"] for r in r_f], ":", color="#d62728", label=r"$C_{\mathrm{ODLRO}}^{\mathrm{spin}}$")
    ax.axvline(1.0, color="k", ls=":", lw=0.9, alpha=0.6)
    ax.set_xlabel(r"Filling $n$")
    ax.set_ylabel("Entanglement / entropy")
    ax.set_title(r"(e) Full Filling Phase Scan ($U=75, V_{\mathrm{SO}}=0.5$)")
    ax.set_xlim(0.0, 1.98)
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", ncol=2, fontsize=6.7, framealpha=0.9)

    # Panel F: U-Sweep at n=0.004 (BCS-BEC & 2-body threshold)
    ax = axes[1, 2]
    r_u = d["qpts_and_crossovers"]["interaction_u_sweeps"]["0.004"]["rows"]
    Us = [r["U"] for r in r_u]
    ax.plot(Us, [r["C_spin_100"] for r in r_u], "o-", markersize=3.5, color="#1f77b4", label=r"$C_{\mathrm{spin}}(1,0)$")
    ax.plot(Us, [r["C_proj_p_low_100"] for r in r_u], "^--", markersize=3.5, color="#2ca02c", label=r"$C_{P_+}^{\mathrm{Low}}(1,0)$")
    ax.plot(Us, [r["C_2rdm_BZ"] for r in r_u], "D-", markersize=3.2, color="#9467bd", label=r"$\overline{C}_{2\text{-RDM}}$")
    ax.plot(Us, [r["C_pair_BZ_weighted"] for r in r_u], "s-", markersize=3.2, color="#ff7f0e", label=r"$C_{\mathrm{pair}}^w$")
    ax.plot(Us, [r["C_odlro_spin"] for r in r_u], "v:", markersize=3.5, color="#d62728", label=r"$C_{\mathrm{ODLRO}}^{\mathrm{spin}}$")
    ax.plot(Us, [r["E_N_ferm_BZ_bits"] for r in r_u], "-", color="#17becf", label=r"$E_{\mathcal{N}}^f$ (bits)")
    ax.axvline(93.0, color="k", ls="--", lw=1.0, label=r"$U_c^{\mathrm{2b}}\approx 93t$")
    ax.set_xlabel(r"Interaction $U/t$")
    ax.set_ylabel("Entanglement measure")
    ax.set_title(r"(f) BCS–BEC & Pairing Threshold ($n=0.004, V_{\mathrm{SO}}=0.5$)")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", fontsize=6.8, framealpha=0.9)

    fig.suptitle("Part 4 Audit: Gauge-Invariant Helicity Entanglement vs. Spin, Gauge Artifacts, and QPTs", fontsize=11.5, fontweight="bold")
    fig.savefig(OUT_PNG, dpi=200)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"Saved {OUT_PNG} and {OUT_PDF}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
