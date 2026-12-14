#!/usr/bin/env python3
"""
Generate 5 publication-quality multi-panel figures (PDF + PNG, 300 DPI)
comparing Approach A (rho^corr) vs Approach B (rho^(1,1)) across spin & band bases.
"""

from __future__ import annotations

import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CSV_DIR = os.path.join(DATA_DIR, "csv")
FIG_DIR = os.path.join(HERE, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfcfe",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PAL = {
    "navy": "#1b3a6f",
    "blue": "#2563eb",
    "sky": "#0ea5e9",
    "orange": "#ea580c",
    "amber": "#d97706",
    "green": "#15803d",
    "teal": "#0f766e",
    "red": "#b91c1c",
    "purple": "#7c3aed",
    "slate": "#475569",
    "gray": "#94a3b8",
}


def load_csv(name: str) -> list[dict]:
    with open(os.path.join(CSV_DIR, name), newline="") as f:
        return list(csv.DictReader(f))


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_p = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_p, dpi=300, bbox_inches="tight")
    fig.savefig(png_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def make_fig1(master: dict) -> None:
    """Fig 1: Exact Fock Sector Probabilities, Approach A vs B Benchmarks, & Werner/LU Distances."""
    bench = master["benchmarks"]
    bids = list(bench.keys())
    short = [
        "B1\n(75,1.875,0.5)", "B2\n(75,0.004,0.5)", "B3\n(30,0.10,0.5)",
        "B4\n(90,0.30,0.5)", "B5\n(90,0.778,1.2)", "B6\n(75,0.50,0.5)",
        "B7\n(75,1.875,0)", "B8\n(75,0.004,0)", "B9\n(90,0.30,1.4)"
    ]
    x = np.arange(len(bids))

    fig = plt.figure(figsize=(15.5, 10.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.54, wspace=0.22)

    # Panel A: Spin Concurrence (Approach A vs Approach B vs Bound P11/W * C_B)
    ax1 = fig.add_subplot(gs[0, 0])
    sA_C = [bench[k]["separations"]["r10"]["spin"]["corr"]["C"] for k in bids]
    sB_C = [bench[k]["separations"]["r10"]["spin"]["exact11"]["C"] for k in bids]
    bA_C = [bench[k]["separations"]["r10"]["band"]["corr"]["C"] for k in bids]
    bB_C = [bench[k]["separations"]["r10"]["band"]["exact11"]["C"] for k in bids]
    w = 0.19
    ax1.bar(x - 1.5*w, sB_C, w, color=PAL["blue"], label=r"Approach B Spin $C(\rho^{(1,1)}_{\rm spin})$")
    ax1.bar(x - 0.5*w, sA_C, w, color=PAL["sky"], hatch="//", edgecolor=PAL["navy"], label=r"Approach A Spin $C(\rho^{\rm corr}_{\rm spin})$")
    ax1.bar(x + 0.5*w, bB_C, w, color=PAL["orange"], label=r"Approach B Band $C(\rho^{(1,1)}_{\rm band})$")
    ax1.bar(x + 1.5*w, bA_C, w, color=PAL["amber"], hatch="..", edgecolor="#7c2d12", label=r"Approach A Band $C(\rho^{\rm corr}_{\rm band})$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=7.6, rotation=18, ha="right")
    ax1.set_ylabel("Concurrence $C$")
    ax1.set_ylim(0, 1.24)
    ax1.set_title("(a) Approach A vs. Approach B Concurrence at $r=(1,0)$")
    ax1.legend(loc="upper center", ncol=2, framealpha=0.95, fontsize=7.2)

    # Panel B: 16x16 Fock Sector Weights in Spin Basis (Why Approach A is diluted)
    ax2 = fig.add_subplot(gs[0, 1])
    p00, p10, p11, p21, p22, p_other = [], [], [], [], [], []
    for k in bids:
        pr = bench[k]["separations"]["r10"]["spin"]["fock"]["probs"]
        p00.append(pr["(0,0)"])
        p10.append(pr["(1,0)"] + pr["(0,1)"])
        p11.append(pr["(1,1)"])
        p21.append(pr["(2,1)"] + pr["(1,2)"])
        p22.append(pr["(2,2)"])
        p_other.append(pr["(2,0)"] + pr["(0,2)"])
    p00, p10, p11, p21, p22, p_other = map(np.array, (p00, p10, p11, p21, p22, p_other))
    ax2.bar(x, p00, 0.62, color="#cbd5e1", label=r"$P_{00}$ (vacuum)")
    ax2.bar(x, p10, 0.62, bottom=p00, color="#93c5fd", label=r"$P_{10}+P_{01}$ (single)")
    ax2.bar(x, p11, 0.62, bottom=p00+p10, color=PAL["green"], label=r"$P_{11}$ (entangled qubit)")
    ax2.bar(x, p_other, 0.62, bottom=p00+p10+p11, color="#fde68a", label=r"$P_{20}+P_{02}$")
    ax2.bar(x, p21, 0.62, bottom=p00+p10+p11+p_other, color=PAL["amber"], label=r"$P_{21}+P_{12}$ (A contamination)")
    ax2.bar(x, p22, 0.62, bottom=p00+p10+p11+p_other+p21, color=PAL["red"], label=r"$P_{22}$ (A identity noise)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=7.6, rotation=18, ha="right")
    ax2.set_ylabel("Fock Sector Probability")
    ax2.set_ylim(0, 1.24)
    ax2.set_title(r"(b) Exact $16\times 16$ Fock Sector Breakdown ($r=(1,0)$, Spin)")
    ax2.legend(loc="upper center", ncol=3, framealpha=0.95, fontsize=6.9)

    # Panel C: Werner Trace Distance vs LU-Werner Trace Distance (Rashba Spin-Precession Discovery!)
    ax3 = fig.add_subplot(gs[1, 0])
    sB_Dsing = [bench[k]["separations"]["r10"]["spin"]["exact11"]["werner"]["D_sing_opt"] for k in bids]
    sB_DLU = [bench[k]["separations"]["r10"]["spin"]["exact11"]["werner"]["D_LU_opt"] for k in bids]
    bB_Dsing = [bench[k]["separations"]["r10"]["band"]["exact11"]["werner"]["D_sing_opt"] for k in bids]
    bB_DLU = [bench[k]["separations"]["r10"]["band"]["exact11"]["werner"]["D_LU_opt"] for k in bids]
    ax3.bar(x - 1.5*w, sB_Dsing, w, color=PAL["purple"], label=r"Spin $\rho^{(1,1)}$ $D_{\rm sing}$ (isotropic singlet)")
    ax3.bar(x - 0.5*w, sB_DLU, w, color=PAL["teal"], label=r"Spin $\rho^{(1,1)}$ $D_{\rm LU}$ (local-unitary Werner)")
    ax3.bar(x + 0.5*w, bB_Dsing, w, color=PAL["red"], alpha=0.85, label=r"Band $\rho^{(1,1)}$ $D_{\rm sing}$")
    ax3.bar(x + 1.5*w, bB_DLU, w, color=PAL["amber"], label=r"Band $\rho^{(1,1)}$ $D_{\rm LU}$ (non-Werner)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(short, fontsize=7.6, rotation=18, ha="right")
    ax3.set_ylabel(r"Trace Distance $D(\rho, W)$")
    ax3.set_ylim(0, 0.72)
    ax3.set_title(r"(c) Werner vs. LU-Werner Trace Distance ($D_{\rm LU}^{\rm spin}<10^{-3}$ despite Rashba twist)")
    ax3.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.2)

    # Panel D: Teleportation Fidelity F_opt & Dense Coding chi_DC across B1..B9
    ax4 = fig.add_subplot(gs[1, 1])
    sA_F = [bench[k]["separations"]["r10"]["spin"]["corr"]["F_opt"] for k in bids]
    sB_F = [bench[k]["separations"]["r10"]["spin"]["exact11"]["F_opt"] for k in bids]
    sB_Fs = [bench[k]["separations"]["r10"]["spin"]["exact11"]["F_sing"] for k in bids]
    bB_F = [bench[k]["separations"]["r10"]["band"]["exact11"]["F_opt"] for k in bids]
    ax4.plot(x, sB_F, "o-", color=PAL["blue"], lw=2.0, label=r"Approach B Spin $F_{\rm opt}$")
    ax4.plot(x, sB_Fs, "s--", color=PAL["purple"], lw=1.4, label=r"Approach B Spin $F_{\rm sing}$ (naive singlet)")
    ax4.plot(x, sA_F, "^:", color=PAL["sky"], lw=1.8, label=r"Approach A Spin $F_{\rm opt}$")
    ax4.plot(x, bB_F, "d-.", color=PAL["orange"], lw=1.6, label=r"Approach B Band $F_{\rm opt}$")
    ax4.axhline(2.0 / 3.0, color=PAL["red"], ls="--", lw=1.2, label="Classical limit $2/3$")
    ax4.set_xticks(x)
    ax4.set_xticklabels(short, fontsize=7.6, rotation=18, ha="right")
    ax4.set_ylabel("Teleportation Fidelity $F$")
    ax4.set_ylim(0.45, 1.03)
    ax4.set_title(r"(d) Teleportation Fidelity: $F_{\rm opt}$ vs. $F_{\rm sing}$ vs. Approach A")
    ax4.legend(loc="lower left", ncol=2, framealpha=0.92, fontsize=7.2)

    fig.suptitle(
        "Approach A ($\\rho^{\\rm corr}$) vs. Approach B ($\\rho^{(1,1)}$): Exact $16\\times16$ Fock Decomposition & 9 Benchmark Points",
        fontsize=12.5, fontweight="bold", y=0.98
    )
    save_fig(fig, "density_matrix_comparison_fig1_fock_and_benchmarks")


def make_fig2(master: dict) -> None:
    """Fig 2: Full Filling Scan n in [0.0005, 1.99] at (U=75, V_SO=0.5) & SC Enhancement."""
    rows = master["n_scans"]["main_r10"]
    n = np.array([r["n"] for r in rows])
    D0 = np.array([r["Delta0"] for r in rows])
    sA_C = np.array([r["spin_A_C"] for r in rows])
    sB_C = np.array([r["spin_B_C"] for r in rows])
    bA_C = np.array([r["band_A_C"] for r in rows])
    bB_C = np.array([r["band_B_C"] for r in rows])
    sB_F = np.array([r["spin_B_F_opt"] for r in rows])
    sA_F = np.array([r["spin_A_F_opt"] for r in rows])
    sB_chi = np.array([r["spin_B_chi_DC"] for r in rows])
    sA_chi = np.array([r["spin_A_chi_DC"] for r in rows])
    sB_S = np.array([r["spin_B_S_CHSH"] for r in rows])
    sB_D = np.array([r["spin_B_D_discord"] for r in rows])
    sA_D = np.array([r["spin_A_D_discord"] for r in rows])
    sP11 = np.array([r["spin_P_11"] for r in rows])
    sB_YC = np.array([r["spin_B_Y_C"] for r in rows])
    dSC_sB_C = np.array([r["spin_B_dSC_C"] for r in rows])
    dSC_bB_C = np.array([r["band_B_dSC_C"] for r in rows])
    dSC_sA_C = np.array([r["spin_A_dSC_C"] for r in rows])

    # Shade SC domes (n <= 0.2192 and n >= 1.0194)
    def shade_sc(ax):
        ax.axvspan(0.0, 0.2192, color="#dbeafe", alpha=0.45, zorder=0)
        ax.axvspan(1.0194, 2.0, color="#dbeafe", alpha=0.45, zorder=0)
        for nl in (0.0710, 1.0000, 1.9290):
            ax.axvline(nl, color=PAL["slate"], ls=":", lw=1.0, alpha=0.7)
        for nc in (0.2192, 1.0194):
            ax.axvline(nc, color=PAL["navy"], ls="--", lw=1.0, alpha=0.7)

    fig = plt.figure(figsize=(15.5, 11.2))
    gs = GridSpec(3, 2, figure=fig, hspace=0.38, wspace=0.22)

    # (a) Concurrence A vs B (Spin & Band) + Delta0
    ax1 = fig.add_subplot(gs[0, 0])
    shade_sc(ax1)
    ax1.plot(n, sB_C, "-", color=PAL["blue"], lw=2.2, label=r"Spin B: $C^{(1,1)}$")
    ax1.plot(n, sA_C, "--", color=PAL["sky"], lw=1.9, label=r"Spin A: $C^{\rm corr}$ (zeros out for $n\geq0.42$)")
    ax1.plot(n, bB_C, "-", color=PAL["orange"], lw=1.7, label=r"Band B: $C^{(1,1)}$")
    ax1.plot(n, bA_C, ":", color=PAL["amber"], lw=1.7, label=r"Band A: $C^{\rm corr}$")
    ax1t = ax1.twinx()
    ax1t.plot(n, D0, "-.", color=PAL["green"], lw=1.4, alpha=0.85, label=r"Gap $\Delta_0$")
    ax1t.set_ylabel(r"$\Delta_0$", color=PAL["green"])
    ax1t.set_ylim(-0.02, 0.35)
    ax1.set_xlim(0, 2.0)
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_ylabel("Concurrence $C$")
    ax1.set_title("(a) Concurrence vs. Filling $n$ ($U=75, V_{\\rm SO}=0.5, r=(1,0)$)")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1t.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.1, framealpha=0.92)

    # (b) Teleportation Fidelity F_opt & CHSH S
    ax2 = fig.add_subplot(gs[0, 1])
    shade_sc(ax2)
    ax2.plot(n, sB_F, "-", color=PAL["blue"], lw=2.1, label=r"Spin B: $F_{\rm opt}$")
    ax2.plot(n, sA_F, "--", color=PAL["sky"], lw=1.8, label=r"Spin A: $F_{\rm opt}$")
    ax2.axhline(2.0 / 3.0, color=PAL["red"], ls="--", lw=1.1, label="Classical $F=2/3$")
    ax2.set_xlim(0, 2.0)
    ax2.set_ylim(0.47, 1.03)
    ax2.set_ylabel("Teleportation Fidelity $F_{\\rm opt}$")
    ax2t = ax2.twinx()
    ax2t.plot(n, sB_S, ":", color=PAL["purple"], lw=1.6, label=r"Spin B: $S_{\rm CHSH}$")
    ax2t.axhline(2.0, color=PAL["purple"], ls=":", lw=0.9, alpha=0.6)
    ax2t.set_ylabel(r"CHSH $S$", color=PAL["purple"])
    ax2t.set_ylim(0.0, 3.05)
    ax2.set_title("(b) Teleportation Advantage ($F_{\\rm opt}>2/3$) & Bell Nonlocality ($S>2$)")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2t.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.1, framealpha=0.92)

    # (c) Dense Coding chi_DC & Quantum Discord D
    ax3 = fig.add_subplot(gs[1, 0])
    shade_sc(ax3)
    ax3.plot(n, sB_chi, "-", color=PAL["teal"], lw=2.1, label=r"Spin B: $\chi_{\rm DC}^{(1,1)}$")
    ax3.plot(n, sA_chi, "--", color=PAL["sky"], lw=1.8, label=r"Spin A: $\chi_{\rm DC}^{\rm corr}$")
    ax3.plot(n, sB_D, "-.", color=PAL["purple"], lw=1.8, label=r"Spin B: Discord $D$")
    ax3.plot(n, sA_D, ":", color=PAL["red"], lw=1.6, label=r"Spin A: Discord $D$")
    ax3.axhline(1.0, color=PAL["slate"], ls="--", lw=1.0, label="Classical capacity 1 bit")
    ax3.set_xlim(0, 2.0)
    ax3.set_ylim(-0.05, 2.08)
    ax3.set_ylabel("Information (bits)")
    ax3.set_title("(c) Dense Coding Capacity $\\chi_{\\rm DC}$ & Quantum Discord $D$")
    ax3.legend(loc="upper center", ncol=2, fontsize=7.2, framealpha=0.92)

    # (d) Postselection Probability P_11 & Yield Y_C = P_11 * C_11
    ax4 = fig.add_subplot(gs[1, 1])
    shade_sc(ax4)
    ax4.plot(n, sP11, "-", color=PAL["navy"], lw=2.1, label=r"$P_{11}^{\rm spin}$ (success prob.)")
    ax4.plot(n, sB_YC, "-", color=PAL["green"], lw=2.1, label=r"Yield $Y_C = P_{11} C^{(1,1)}$")
    ax4.plot(n, [r["band_B_Y_C"] for r in rows], "--", color=PAL["orange"], lw=1.6, label=r"Band Yield $Y_C$")
    ax4.set_xlim(0, 2.0)
    ax4.set_ylim(-0.01, 0.30)
    ax4.set_ylabel("Probability / Yield")
    ax4.set_title("(d) Postselection Success $P_{11}$ vs. Entanglement Yield $Y_C$")
    ax4.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    # (e) SC Enhancement Delta_SC = SC - Normal
    ax5 = fig.add_subplot(gs[2, 0])
    shade_sc(ax5)
    ax5.axhline(0.0, color="black", lw=0.8)
    ax5.plot(n, dSC_sB_C, "-", color=PAL["blue"], lw=2.1, label=r"$\Delta_{\rm SC} C^{(1,1)}_{\rm spin}$ (+0.141 low, +0.121 high)")
    ax5.plot(n, dSC_sA_C, "--", color=PAL["sky"], lw=1.7, label=r"$\Delta_{\rm SC} C^{\rm corr}_{\rm spin}$")
    ax5.plot(n, dSC_bB_C, "-", color=PAL["orange"], lw=1.8, label=r"$\Delta_{\rm SC} C^{(1,1)}_{\rm band}$ (+0.192 low, -0.186 high)")
    ax5.set_xlim(0, 2.0)
    ax5.set_xlabel("Filling $n$")
    ax5.set_ylabel(r"$\Delta_{\rm SC} C = C_{\rm SC} - C_{\rm norm}$")
    ax5.set_title("(e) Superconducting vs. Normal-State Concurrence Contrast")
    ax5.legend(loc="lower left", fontsize=7.2, framealpha=0.92)

    # (f) Multi-(U, V_SO) comparison curves of Spin Approach B C^(1,1)
    ax6 = fig.add_subplot(gs[2, 1])
    mc = master["n_scans"]["multi_curves"]
    c_specs = [
        ("U30_V0.5", PAL["red"], "-", "$U=30, V_{\\rm SO}=0.5$"),
        ("U75_V0.5", PAL["blue"], "-", "$U=75, V_{\\rm SO}=0.5$"),
        ("U160_V0.5", PAL["purple"], "--", "$U=160, V_{\\rm SO}=0.5$"),
        ("U75_V0.0", PAL["slate"], ":", "$U=75, V_{\\rm SO}=0.0$"),
        ("U75_V1.5", PAL["teal"], "-.", "$U=75, V_{\\rm SO}=1.5$"),
    ]
    for cname, col, ls, lbl in c_specs:
        if cname == "U75_V0.5":
            ax6.plot(n, sB_C, ls, color=col, lw=2.2, label=lbl)
        else:
            sub = mc[cname]
            ax6.plot([r["n"] for r in sub], [r["spin_B_C"] for r in sub], ls, color=col, lw=1.7, label=lbl)
    ax6.set_xlim(0, 2.0)
    ax6.set_ylim(-0.02, 1.04)
    ax6.set_xlabel("Filling $n$")
    ax6.set_ylabel(r"Spin Approach B $C^{(1,1)}$")
    ax6.set_title("(f) Parameter Sensitivity Across $(U, V_{\\rm SO})$ Regimes ($r=(1,0)$)")
    ax6.legend(loc="upper center", fontsize=7.3, framealpha=0.92)

    fig.suptitle(
        "Full Filling Phase Diagram ($n \\in [0.0005, 1.99]$): SC Domes, Normal-State Fermi-Exchange Entanglement, & Lifshitz Signatures",
        fontsize=12.2, fontweight="bold", y=0.985
    )
    save_fig(fig, "density_matrix_comparison_fig2_density_phase_diagram")


def make_fig3(master: dict) -> None:
    """Fig 3: V_SO Scans, (U=90, n=0.30) Diagnostic Resolution, V_SO->0+, & U Scans."""
    vso = master["vso_u_scans"]["vso"]
    u_data = master["vso_u_scans"]["u"]

    fig = plt.figure(figsize=(15.5, 9.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.22)

    # (a) (U=90, n=0.30) V_SO diagnostic resolution: V_c=1.041 vs V_L=1.254 vs d2/dV2
    ax1 = fig.add_subplot(gs[0, 0])
    r90 = vso["U90_n0.30"]["r10_rows"]
    Vs = np.array([r["V_SO"] for r in r90])
    D0 = np.array([r["Delta0"] for r in r90])
    sB_C = np.array([r["spin_B_C"] for r in r90])
    sA_C = np.array([r["spin_A_C"] for r in r90])
    bB_C = np.array([r["band_B_C"] for r in r90])
    ax1.plot(Vs, sB_C, "-", color=PAL["blue"], lw=2.1, label=r"Spin B $C^{(1,1)}$")
    ax1.plot(Vs, sA_C, "--", color=PAL["sky"], lw=1.7, label=r"Spin A $C^{\rm corr}$")
    ax1.plot(Vs, bB_C, "-", color=PAL["orange"], lw=1.7, label=r"Band B $C^{(1,1)}$")
    ax1.axvline(1.0413, color=PAL["teal"], ls="--", lw=1.3, label=r"$V_{c,\rm cont}=1.041$ ($N_k=801$)")
    ax1.axvline(1.2538, color=PAL["red"], ls=":", lw=1.4, label=r"$V_L=1.254$ (Lifshitz)")
    ax1.axvline(1.28, color=PAL["purple"], ls="-.", lw=1.2, label=r"Prior peak $V=1.28$ ($d^2 C/dV^2$)")
    ax1t = ax1.twinx()
    ax1t.plot(Vs, D0, "-", color=PAL["green"], lw=1.9, alpha=0.85, label=r"$\Delta_0$")
    ax1t.set_ylabel(r"$\Delta_0$", color=PAL["green"])
    ax1.set_xlim(0, 2.0)
    ax1.set_ylim(-0.02, 0.36)
    ax1.set_xlabel(r"$V_{\rm SO}$")
    ax1.set_ylabel("Concurrence $C$")
    ax1.set_title(r"(a) $(U=90, n=0.30)$ Threshold Resolution ($V_c=1.041$ vs. $V_L=1.254$ vs. $1.28$)")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1t.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=6.9, framealpha=0.92)

    # (b) V_SO scans across B5(U90,n7/9), B1(U75,n1.875), B2(U75,n0.004)
    ax2 = fig.add_subplot(gs[0, 1])
    for key, col, lbl in [
        ("U75_n0.004", PAL["blue"], r"$(75, 0.004)$ Spin B $C^{(1,1)}$"),
        ("U75_n1.875", PAL["green"], r"$(75, 1.875)$ Spin B $C^{(1,1)}$"),
        ("U90_n0.778", PAL["red"], r"$(90, 7/9)$ Spin B $C^{(1,1)}$"),
        ("U75_n0.50", PAL["purple"], r"$(75, 0.50)$ Spin B $C^{(1,1)}$ (normal)"),
    ]:
        rr = vso[key]["r10_rows"]
        ax2.plot([r["V_SO"] for r in rr], [r["spin_B_C"] for r in rr], "o-", ms=2.6, lw=1.8, color=col, label=lbl)
    rr004 = vso["U75_n0.004"]["r10_rows"]
    ax2.plot([r["V_SO"] for r in rr004], [r["band_B_C"] for r in rr004], "--", lw=1.7, color=PAL["orange"],
             label=r"$(75, 0.004)$ Band B $C^{(1,1)}$ (drops vs $V_{\rm SO}$)")
    ax2.set_xlim(0, 2.0)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel(r"$V_{\rm SO}$")
    ax2.set_ylabel("Concurrence $C$")
    ax2.set_title(r"(b) $V_{\rm SO}$ Dependence Across Density & SC Regimes ($r=(1,0)$)")
    ax2.legend(loc="center right", fontsize=7.3, framealpha=0.92)

    # (c) U-scans [10, 160]: Gap Delta_0 and Spin B C^(1,1)
    ax3 = fig.add_subplot(gs[1, 0])
    for key, col, lbl in [
        ("V0.5_n1.875", PAL["blue"], r"$V=0.5, n=1.875$"),
        ("V0.5_n0.30", PAL["green"], r"$V=0.5, n=0.30$"),
        ("V1.2_n0.778", PAL["red"], r"$V=1.2, n=7/9$"),
    ]:
        ru = u_data[key]["rows"]
        Us = [r["U"] for r in ru]
        ax3.plot(Us, [r["spin_B_C"] for r in ru], "o-", ms=3.0, lw=1.9, color=col, label=f"Spin B $C$ ({lbl})")
    ax3t = ax3.twinx()
    for key, col in [("V0.5_n1.875", PAL["blue"]), ("V0.5_n0.30", PAL["green"]), ("V1.2_n0.778", PAL["red"])]:
        ru = u_data[key]["rows"]
        ax3t.plot([r["U"] for r in ru], [r["Delta0"] for r in ru], "--", lw=1.3, color=col, alpha=0.65)
    ax3t.set_ylabel(r"$\Delta_0$ (dashed)", color=PAL["slate"])
    ax3.set_xlim(10, 160)
    ax3.set_ylim(-0.02, 0.85)
    ax3.set_xlabel("Correlated-Hopping Coupling $U$")
    ax3.set_ylabel(r"Spin Approach B $C^{(1,1)}$ (solid)")
    ax3.set_title(r"(c) $U \in [10, 160]$ Scan: Concurrence (solid) & Gap $\Delta_0$ (dashed)")
    ax3.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    # (d) V_SO -> 0+ Limit (Spin vs Band) at B1 (n=1.875) & B2 (n=0.004)
    ax4 = fig.add_subplot(gs[1, 1])
    vlim = master["qa_and_convergence"]["vso_zero_limit"]
    vs_lbl = [0.1, 0.01, 0.001, 1e-4, 1e-6, 1e-8]  # represent V=0 as 1e-8 on log axis
    for bid, col_s, col_b, lbl in [
        ("B2_limit_n0.004", PAL["blue"], PAL["orange"], "n=0.004"),
        ("B1_limit_n1.875", PAL["teal"], PAL["red"], "n=1.875"),
    ]:
        recs = vlim[bid]
        ax4.semilogx(vs_lbl, [r["spin_B_C"] for r in recs], "o-", lw=2.0, color=col_s, label=f"Spin B ({lbl})")
        ax4.semilogx(vs_lbl, [r["band_B_C"] for r in recs], "s--", lw=1.8, color=col_b, label=f"Band B ({lbl})")
    ax4.set_xticks(vs_lbl)
    ax4.set_xticklabels(["$10^{-1}$", "$10^{-2}$", "$10^{-3}$", "$10^{-4}$", "$10^{-6}$", "$V=0$"])
    ax4.invert_xaxis()
    ax4.set_ylim(-0.03, 1.06)
    ax4.set_xlabel(r"$V_{\rm SO} \to 0^+$")
    ax4.set_ylabel("Concurrence $C^{(1,1)}$")
    ax4.set_title(r"(d) Smooth $V_{\rm SO}\to 0^+$ Limit ($C_{\rm spin} \to 0.9815 / 0.6851$)")
    ax4.legend(loc="center left", fontsize=7.5, framealpha=0.92)

    fig.suptitle(
        "SOC ($V_{\\rm SO}$), Correlated-Hopping ($U$), Quantum Phase Transition Indicators, & $V_{\\rm SO}\\to 0^+$ Continuity",
        fontsize=12.2, fontweight="bold", y=0.98
    )
    save_fig(fig, "density_matrix_comparison_fig3_vso_u_and_qpt")


def make_fig4(master: dict) -> None:
    """Fig 4: Real-Space Lattice Decay, Noncanonical r=(x,0) Breakdown vs Lowdin, Nk Convergence, & Gauges."""
    rprof = master["r_profiles"]
    qa = master["qa_and_convergence"]

    fig = plt.figure(figsize=(15.5, 9.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.22)

    # (a) Canonical lattice spatial decay B1 & B2 (axial & diagonal clean profiles + scatter for off-axis)
    ax1 = fig.add_subplot(gs[0, 0])
    for bid, col, lbl in [
        ("B2_U75_n0.004_V0.5", PAL["blue"], "B2 (75, 0.004, 0.5) Spin B"),
        ("B1_U75_n1.875_V0.5", PAL["green"], "B1 (75, 1.875, 0.5) Spin B"),
        ("B5_U90_n0.778_V1.2", PAL["red"], "B5 (90, 7/9, 1.2) Spin B"),
    ]:
        rows = rprof[bid]["lattice_rows"]
        axial = sorted([r for r in rows if r["ry"] == 0], key=lambda r: r["rx"])
        diag = sorted([r for r in rows if r["rx"] == r["ry"]], key=lambda r: r["rx"])
        off = [r for r in rows if r["ry"] != 0 and r["rx"] != r["ry"]]
        ax1.plot([r["r_dist"] for r in axial], [r["spin_B_C"] for r in axial], "o-", ms=4.2, lw=1.9, color=col, label=f"{lbl} (axis)")
        ax1.plot([r["r_dist"] for r in diag], [r["spin_B_C"] for r in diag], "d:", ms=4.0, lw=1.3, color=col, alpha=0.8)
        ax1.scatter([r["r_dist"] for r in off], [r["spin_B_C"] for r in off], s=14, color=col, alpha=0.45)
    rows_b2 = sorted([r for r in rprof["B2_U75_n0.004_V0.5"]["lattice_rows"] if r["ry"] == 0], key=lambda r: r["rx"])
    ax1.plot([r["r_dist"] for r in rows_b2], [r["spin_A_C"] for r in rows_b2], "s--", ms=3.5, lw=1.5,
             color=PAL["sky"], label="B2 Spin A ($C^{\\rm corr}$, axis)")
    ax1.set_xlabel(r"Lattice Separation $|\mathbf{r}| / a$")
    ax1.set_ylabel("Concurrence $C$")
    ax1.set_xlim(0.8, 7.3)
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_title(r"(a) Real-Space Decay Across Canonical Lattice Sites $(R_x, R_y)\in\mathbb{Z}^2$")
    ax1.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    # (b) Noncanonical r=(x,0) raw unphysical unnormalized min_eig & P11<0 vs Lowdin orthogonalization at B1
    ax2 = fig.add_subplot(gs[0, 1])
    fr = rprof["B1_U75_n1.875_V0.5"]["frac_rows"]
    raw_rows = [r for r in fr if r["kind"] in ("fractional_raw", "canonical_lattice_x")]
    low_rows = [r for r in fr if r["kind"] == "fractional_lowdin"]
    raw_rows.sort(key=lambda r: r["rx"])
    low_rows.sort(key=lambda r: r["rx"])
    # Use P_11 * min_eig (= minimum eigenvalue of unnormalized sector P_11*rho^(1,1)) to avoid /0 blow-up when P11<=0
    raw_unnorm_eig = [r["spin_P_11"] * r["spin_B_min_eig"] if abs(r["spin_B_min_eig"]) < 1e6 else -abs(r["spin_P_11"]) for r in raw_rows]
    # Also compute exact min_eig on the subset where P11 > 0.05 or plot P_11 itself cleanly!
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.plot([r["rx"] for r in raw_rows], [r["spin_P_11"] for r in raw_rows], "o--", color=PAL["red"],
             lw=1.8, ms=4.0, label=r"Raw $P_{11}^{\rm spin}$ ($>1$ for $x\leq 0.25$, $<0$ at $x=0.75,1.5$!)")
    ax2.plot([r["rx"] for r in raw_rows if r["spin_P_11"] > 0.05],
             [r["spin_B_min_eig"] for r in raw_rows if r["spin_P_11"] > 0.05],
             "s-", color=PAL["orange"], lw=1.9, ms=4.5, label=r"Raw $\rho^{(1,1)}_{\rm spin}$ $\lambda_{\min}$ (valid-$P_{11}$ points, $<0$ for $x<1$)")
    ax2.plot([r["rx"] for r in low_rows], [r["spin_B_min_eig"] for r in low_rows], "^-", color=PAL["green"],
             lw=2.0, ms=4.8, label=r"Löwdin $\rho^{(1,1)}_{\rm spin}$ $\lambda_{\min} > 0$ (all $x$ PSD!)")
    ax2.plot([r["rx"] for r in low_rows], [r["spin_P_11"] for r in low_rows], "d:", color=PAL["teal"],
             lw=1.5, ms=3.5, label=r"Löwdin $P_{11}^{\rm spin} \in (0.01, 0.03)$")
    ax2.set_xlabel(r"Noncanonical Separation $r = (x, 0)$ (B1)")
    ax2.set_ylabel(r"Probability $P_{11}$ / Minimum Eigenvalue $\lambda_{\min}$")
    ax2.set_ylim(-0.42, 1.72)
    ax2.set_title(r"(b) Sub-Lattice Artifact ($r\notin\mathbb{Z}^2$): Raw Breakdown vs. Löwdin Fix")
    ax2.legend(loc="upper right", fontsize=7.0, framealpha=0.94)

    # (c) Nk convergence 101..801 relative to Nk=801
    ax3 = fig.add_subplot(gs[1, 0])
    for bid, col, lbl in [
        ("B1_U75_n1.875_V0.5", PAL["blue"], "B1 (75, 1.875, 0.5)"),
        ("B2_U75_n0.004_V0.5", PAL["teal"], "B2 (75, 0.004, 0.5)"),
        ("B3_U30_n0.100_V0.5", PAL["orange"], "B3 (30, 0.10, 0.5)"),
        ("B4_U90_n0.300_V0.5", PAL["purple"], "B4 (90, 0.30, 0.5)"),
        ("B5_U90_n0.778_V1.2", PAL["red"], "B5 (90, 7/9, 1.2)"),
    ]:
        rows = qa["nk_convergence"][bid]
        ref = rows[-1]["spin_B_C"]
        nks = [r["Nk"] for r in rows[:-1]]
        errs = [max(abs(r["spin_B_C"] - ref), 1e-12) for r in rows[:-1]]
        ax3.semilogy(nks, errs, "o-", lw=1.8, color=col, label=lbl)
    ax3.set_xticks([101, 201, 401, 601])
    ax3.set_xlabel(r"Brillouin-Zone Grid Size $N_k$")
    ax3.set_ylabel(r"$|C^{(1,1)}(N_k) - C^{(1,1)}(801)|$")
    ax3.set_title(r"(c) $N_k$ Convergence ($N_k=401$ Converged to $< 3\times 10^{-5}$)")
    ax3.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    # (d) Gauge Tests G0..G11: Test A fixed-FT vs Test B covariant & Physical Spin invariance
    ax4 = fig.add_subplot(gs[1, 1])
    gs_list = qa["gauges"]
    gx = np.arange(len(gs_list))
    glbls = [g["gauge"].split("_")[0] for g in gs_list]
    ax4.plot(gx, [g["TestA_band_B_C"] for g in gs_list], "o--", color=PAL["red"], lw=1.8,
             label="Test A Band B (naive fixed FT, gauge-variant!)")
    ax4.plot(gx, [g["TestB_band_B_C"] for g in gs_list], "s-", color=PAL["orange"], lw=2.0,
             label=r"Test B Band B (covariant Wannier, err $\leq 4\times 10^{-16}$)")
    ax4.plot(gx, [g["TestA_spin_B_C"] for g in gs_list], "^-", color=PAL["blue"], lw=2.0,
             label=r"Spin B (physical basis, err $\leq 2.2\times 10^{-16}$)")
    ax4.set_xticks(gx)
    ax4.set_xticklabels(glbls, fontsize=8.2)
    ax4.set_ylim(-0.04, 1.07)
    ax4.set_xlabel(r"Helicities Gauge Choice $G_0 \dots G_{11}$ ($B_2$: $n=0.004$)")
    ax4.set_ylabel("Concurrence $C^{(1,1)}$")
    ax4.set_title(r"(d) $G_0\dots G_{11}$ Gauge Invariance: Spin & Covariant Band vs. Fixed FT")
    ax4.legend(loc="center left", fontsize=7.3, framealpha=0.92)

    fig.suptitle(
        "Spatial Profiles, Sub-Lattice Non-Positivity & Löwdin Fix, $N_k$ Convergence, & Gauge Invariance",
        fontsize=12.2, fontweight="bold", y=0.98
    )
    save_fig(fig, "density_matrix_comparison_fig4_spatial_and_convergence")


def make_fig5(master: dict) -> None:
    """Fig 5: Open-System Dynamics Across 5 Channels, DFS, & Many-Body 16x16 vs Postselected."""
    rows = load_csv("density_matrix_comparison_open_systems.csv")

    def get_curve(bid, rl, basis, ch, bath):
        sub = [r for r in rows if r["benchmark"] == bid and r["r_label"] == rl
               and r["basis"] == basis and r["channel"] == ch and r["bath"] == bath]
        sub.sort(key=lambda r: float(r["t"]))
        return {
            "t": np.array([float(r["t"]) for r in sub]),
            "A_C": np.array([float(r["A_C"]) for r in sub]),
            "B_C": np.array([float(r["B_C"]) for r in sub]),
            "A_F": np.array([float(r["A_F_opt"]) for r in sub]),
            "B_F": np.array([float(r["B_F_opt"]) for r in sub]),
            "B_chi": np.array([float(r["B_chi_DC"]) for r in sub]),
            "MB_P11": np.array([float(r["MB_P11_t"]) for r in sub]),
            "MB_C11": np.array([float(r["MB_C11_t"]) for r in sub]),
            "MB_YC": np.array([float(r["MB_Y_C_t"]) for r in sub]),
        }

    fig = plt.figure(figsize=(15.5, 9.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.22)

    # (a) B1 Spin r=(1,0): Channel Comparison (Common OU DFS vs Indep OU, AD Markov, AD Lorentz, Depol)
    ax1 = fig.add_subplot(gs[0, 0])
    specs = [
        ("PD_OU", "common", PAL["teal"], "-", "Common OU Dephasing ($J_z=0$ DFS)"),
        ("PD_OU", "independent", PAL["blue"], "--", "Independent OU Dephasing"),
        ("PD_markov", "independent", PAL["purple"], ":", "Markov Dephasing"),
        ("AD_markov", "independent", PAL["orange"], "-.", "Markov Amplitude Damping"),
        ("AD_lorentz", "independent", PAL["red"], "-", "Lorentzian AD (non-Markovian)"),
        ("Depol", "independent", PAL["slate"], "--", "Depolarizing"),
    ]
    for ch, bth, col, ls, lbl in specs:
        c = get_curve("B1_U75_n1.875_V0.5", "r10", "spin", ch, bth)
        ax1.plot(c["t"], c["B_C"], ls, color=col, lw=1.9, label=lbl)
    ax1.set_xlim(0, 40)
    ax1.set_ylim(-0.02, 0.74)
    ax1.set_xlabel("Dimensionless Time $t$")
    ax1.set_ylabel(r"Spin Approach B $C^{(1,1)}(t)$")
    ax1.set_title("(a) B1 $(75, 1.875, 0.5)$ Spin $r=(1,0)$: Noise Channels & DFS Protection")
    ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # (b) B2 (75, 0.004, 0.5) Approach A vs B under Common OU vs Lorentzian AD
    ax2 = fig.add_subplot(gs[0, 1])
    c_ou_c = get_curve("B2_U75_n0.004_V0.5", "r10", "spin", "PD_OU", "common")
    c_ou_i = get_curve("B2_U75_n0.004_V0.5", "r10", "spin", "PD_OU", "independent")
    c_ad_l = get_curve("B2_U75_n0.004_V0.5", "r10", "spin", "AD_lorentz", "independent")
    ax2.plot(c_ou_c["t"], c_ou_c["B_F"], "-", color=PAL["teal"], lw=2.1, label=r"Common OU B $F_{\rm opt}$ (stays $>0.938$!)")
    ax2.plot(c_ou_c["t"], c_ou_c["A_F"], "--", color=PAL["sky"], lw=1.7, label=r"Common OU A $F_{\rm opt}$")
    ax2.plot(c_ou_i["t"], c_ou_i["B_F"], "-.", color=PAL["blue"], lw=1.8, label=r"Indep OU B $F_{\rm opt}$")
    ax2.plot(c_ad_l["t"], c_ad_l["B_F"], "-", color=PAL["red"], lw=1.8, label=r"Lorentzian AD B $F_{\rm opt}$ (oscillates)")
    ax2.axhline(2.0 / 3.0, color=PAL["slate"], ls=":", lw=1.2, label="Classical $2/3$")
    ax2.set_xlim(0, 40)
    ax2.set_ylim(0.55, 1.02)
    ax2.set_xlabel("Dimensionless Time $t$")
    ax2.set_ylabel("Teleportation Fidelity $F_{\\rm opt}(t)$")
    ax2.set_title("(b) B2 $(75, 0.004, 0.5)$ Spin $r=(1,0)$: Teleportation Under Noise")
    ax2.legend(loc="lower right", fontsize=7.2, framealpha=0.92)

    # (c) ESD & Revival in B1 Band r=(1,1) Lorentzian AD + B2 Spin r=(1,0) Lorentzian AD
    ax3 = fig.add_subplot(gs[1, 0])
    c_b1_b = get_curve("B1_U75_n1.875_V0.5", "r11", "band", "AD_lorentz", "independent")
    c_b2_s = get_curve("B2_U75_n0.004_V0.5", "r10", "spin", "AD_lorentz", "independent")
    ax3.plot(c_b2_s["t"], c_b2_s["B_C"], "-", color=PAL["red"], lw=2.0, label="B2 Spin $r=(1,0)$ $C^{(1,1)}$ (Lorentzian AD)")
    ax3.plot(c_b2_s["t"], c_b2_s["A_C"], "--", color=PAL["amber"], lw=1.7, label="B2 Spin $r=(1,0)$ $C^{\\rm corr}$ (Lorentzian AD)")
    ax3t = ax3.twinx()
    ax3t.plot(c_b1_b["t"], c_b1_b["B_C"], "o-", ms=2.8, color=PAL["purple"], lw=1.8, label="B1 Band $r=(1,1)$ $C^{(1,1)}$ (ESD $t=4.5$, revival $t=11.5$)")
    ax3t.set_ylabel("B1 Band $r=(1,1)$ $C^{(1,1)}(t)$", color=PAL["purple"])
    ax3.set_xlim(0, 25)
    ax3.set_ylim(-0.03, 1.04)
    ax3t.set_ylim(-0.005, 0.11)
    ax3.set_xlabel("Dimensionless Time $t$")
    ax3.set_ylabel("B2 Spin $C(t)$")
    ax3.set_title("(c) Non-Markovian ESD & Revival Under Lorentzian Amplitude Damping")
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3t.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.1, framealpha=0.92)

    # (d) 16x16 Many-Body Particle Loss BEFORE vs AFTER Postselection
    ax4 = fig.add_subplot(gs[1, 1])
    c_mb1 = get_curve("B1_U75_n1.875_V0.5", "r10", "spin", "AD_lorentz", "independent")
    c_mb2 = get_curve("B2_U75_n0.004_V0.5", "r10", "spin", "AD_lorentz", "independent")
    mb2_c11_masked = np.where(c_mb2["MB_P11"] > 1e-10, c_mb2["MB_C11"], np.nan)
    ax4.plot(c_mb1["t"], c_mb1["MB_C11"], "-", color=PAL["red"], lw=2.1, label="B1 $16\\times16$ Many-Body $C^{(1,1)}(t)$ (dies by $t=1$)")
    ax4.plot(c_mb1["t"], c_mb1["B_C"], "--", color=PAL["orange"], lw=1.8, label="B1 $4\\times4$ Postselected $C^{(1,1)}(t)$ (survives + revives)")
    ax4.plot(c_mb2["t"], mb2_c11_masked, "o-", ms=2.6, color=PAL["blue"], lw=2.0, label="B2 $16\\times16$ Many-Body $C^{(1,1)}(t)$ ($>0.96$ where $P_{11}>0$)")
    ax4t = ax4.twinx()
    ax4t.plot(c_mb1["t"], c_mb1["MB_P11"], ":", color=PAL["green"], lw=2.0, label="B1 $P_{11}(t)$ (10x surge from $P_{22}$ decay!)")
    ax4t.set_ylabel("B1 Success Probability $P_{11}(t)$", color=PAL["green"])
    ax4.set_xlim(0, 30)
    ax4.set_ylim(-0.03, 1.05)
    ax4.set_xlabel("Dimensionless Time $t$")
    ax4.set_ylabel("Concurrence $C^{(1,1)}(t)$")
    ax4.set_title("(d) $16\\times16$ Many-Body Loss Before vs. After $(1,1)$ Postselection")
    l1, lb1 = ax4.get_legend_handles_labels()
    l2, lb2 = ax4t.get_legend_handles_labels()
    ax4.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=6.9, framealpha=0.92)

    fig.suptitle(
        "Open Quantum System Dynamics: Noise Channels, $J_z=0$ DFS Protection, Non-Markovian Revivals, & $16\\times16$ Particle Loss",
        fontsize=11.9, fontweight="bold", y=0.98
    )
    save_fig(fig, "density_matrix_comparison_fig5_open_systems")


def main() -> None:
    with open(os.path.join(DATA_DIR, "density_matrix_comparison_results.json")) as f:
        master = json.load(f)
    make_fig1(master)
    make_fig2(master)
    make_fig3(master)
    make_fig4(master)
    make_fig5(master)
    print("All 5 publication figures generated cleanly!")


if __name__ == "__main__":
    main()
