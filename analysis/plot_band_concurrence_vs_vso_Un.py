#!/usr/bin/env python3
"""Helicity (band-basis) concurrence C_band vs. Rashba coupling V_SO/t
across electron fillings n in [0.1, 0.3, 0.5, 0.8, 1.1, 1.4, 1.7] and
Hubbard interactions U/t in {30, 60, 90, 120}.

Uses the exact conditional Wick two-qubit construction in the helicity-band
basis (basis='band') on a periodic Nk=201 Brillouin-zone mesh (cross-checked
against Nk=401), at Delta_t/t = 4.5, T = 0.

Produces:
  - data/band_concurrence_vs_vso_Un.npz
  - reports/band_concurrence_vs_vso_Un.json
  - figs/band_concurrence_vs_vso_by_U.png
  - figs/band_concurrence_vs_vso_by_n.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fast_solver as fs
import helicity_density_matrix as hdm
from analysis.run_n_dependence_protocols import CachedStates, DT

FIGS = ROOT / "figs"
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
for d in (FIGS, DATA, REPORTS):
    d.mkdir(exist_ok=True)

NK = 201
NK_CHECK = 401
U_LIST = [30.0, 60.0, 90.0, 120.0]
N_LIST = [0.1, 0.3, 0.5, 0.8, 1.1, 1.4, 1.7]
VSO_GRID = np.round(np.linspace(0.0, 2.0, 41), 6)
R_VECS = np.array([[0.25, 0.0], [0.50, 0.0], [1.0, 0.0]], dtype=float)
R_ZERO = np.array([[0.0, 0.0]], dtype=float)


def solve_bdg_branch(
    eps: np.ndarray,
    kern: np.ndarray,
    KX: np.ndarray,
    KY: np.ndarray,
    ssin: np.ndarray,
    nk: int,
    U: float,
    n: float,
    nrm: dict,
    prev_sc: np.ndarray | None,
) -> tuple[dict, np.ndarray, float, float, float, bool]:
    """Solve for the lowest-energy self-consistent BdG branch."""
    lam_c, lam_g, v = fs.lambda_exact_and_matrix(eps, kern, nk, DT, nrm["mu"], U)
    seeds: list[list[float]] = []
    if prev_sc is not None:
        seeds.append([float(prev_sc[0]), float(prev_sc[1]), float(prev_sc[2])])
    if U >= 50.0 and lam_g < 0.995 and lam_c < 0.995 and prev_sc is None:
        seeds.extend([[0.24, 1.8, nrm["mu"]], [0.08, -0.09, nrm["mu"]]])
    else:
        seeds.extend([
            [0.24, 1.8, nrm["mu"]],
            [0.08, -0.09, nrm["mu"]],
            [1.5, -5.0, nrm["mu"]],
            [2.5, -7.5, nrm["mu"]],
            [0.6, -2.5, nrm["mu"]],
            [0.5 * v[0], 0.5 * v[1], nrm["mu"]],
            [0.05 * v[0], 0.05 * v[1], nrm["mu"]],
            [0.005 * v[0], 0.005 * v[1], nrm["mu"]],
        ])
    _, nontriv = fs.solve_all(eps, kern, nk, DT, n, seeds, tol=1e-10, early=2)
    eN = nrm["e"]
    sc_cands = []
    for cand in nontriv:
        eS, _, _ = fs.sc_energy(cand, eps, nk, n)
        if eS <= eN + 1e-11:
            sc_cands.append((eS, cand))
    if sc_cands:
        _, best = min(sc_cands, key=lambda item: item[0])
        sc = True
        res = float(np.max(np.abs(fs.residual_fast(best, eps, kern, nk, DT, n))))
    else:
        best = np.array([0.0, 0.0, nrm["mu"]], dtype=float)
        sc = False
        res = 0.0
    bdg = fs.bdg_dict(best, eps, KX, KY, ssin)
    return bdg, best, float(lam_c), float(lam_g), res, sc


def run_sweep() -> dict:
    t0 = time.time()
    nU = len(U_LIST)
    nN = len(N_LIST)
    nV = len(VSO_GRID)
    nR = len(R_VECS)

    C_band = np.zeros((nU, nN, nV, nR), dtype=float)
    sc_mask = np.zeros((nU, nN, nV), dtype=bool)
    pol_band = np.zeros((nU, nN, nV), dtype=float)
    max_gap = np.zeros((nU, nN, nV), dtype=float)
    lam_grid = np.zeros((nU, nN, nV), dtype=float)
    mu_arr = np.zeros((nU, nN, nV), dtype=float)

    prev_sc: dict[tuple[int, int], np.ndarray | None] = {
        (iu, in_): None for iu in range(nU) for in_ in range(nN)
    }

    max_trace_err = 0.0
    max_herm_err = 0.0
    min_eval = 1.0
    max_r0_err = 0.0
    max_res = 0.0

    for iv, vso in enumerate(VSO_GRID):
        sk, ssin, eps, KX, KY, _ = fs.make_grid(NK, Vso=float(vso), periodic=True)
        nrm_by_n = [fs.normal_state(eps, n) for n in N_LIST]
        for iu, U in enumerate(U_LIST):
            kern = fs.kernel_array(sk, ssin, U, DT, float(vso))
            for in_, n in enumerate(N_LIST):
                bdg, best, _, lam_g, res, sc = solve_bdg_branch(
                    eps, kern, KX, KY, ssin, NK, U, n, nrm_by_n[in_], prev_sc[(iu, in_)]
                )
                prev_sc[(iu, in_)] = best if sc else None
                max_res = max(max_res, res)

                st = CachedStates(bdg, "band")
                rhos = st.rho_stack(R_VECS)
                for ir in range(nR):
                    diag = hdm.physical_diagnostics(rhos[ir])
                    max_trace_err = max(max_trace_err, diag["trace_error"])
                    max_herm_err = max(max_herm_err, diag["hermiticity_error"])
                    min_eval = min(min_eval, diag["minimum_eigenvalue"])
                    C_band[iu, in_, iv, ir] = hdm.concurrence(rhos[ir])

                n_plus = float(np.mean(np.abs(bdg["v_ks"][..., 0]) ** 2))
                n_minus = float(np.mean(np.abs(bdg["v_ks"][..., 1]) ** 2))

                # Spot-check r = 0 singlet identity whenever both helicity branches are occupied
                if iv % 10 == 0 and n_minus > 1e-10:
                    rho0 = st.rho_stack(R_ZERO)[0]
                    max_r0_err = max(max_r0_err, float(np.max(np.abs(rho0 - np.outer(hdm.SINGLET, hdm.SINGLET.conj())))))
                sc_mask[iu, in_, iv] = sc
                pol_band[iu, in_, iv] = (n_plus - n_minus) / n
                max_gap[iu, in_, iv] = float(np.max(np.abs(bdg["Delta_ks"])))
                lam_grid[iu, in_, iv] = lam_g
                mu_arr[iu, in_, iv] = float(best[2])

        if (iv + 1) % 8 == 0 or iv == nV - 1:
            print(f"[band-vso] V_SO step {iv + 1}/{nV} (V_SO={vso:.2f}), elapsed {time.time() - t0:.1f}s")

    # Convergence cross-check at Nk = 401 across representative (U, n, V_SO)
    nk_diffs = []
    check_pts = [
        (30.0, 0.1, 0.4),
        (60.0, 0.5, 0.8),
        (90.0, 0.1, 1.4),
        (90.0, 0.8, 1.2),
        (120.0, 1.4, 1.0),
    ]
    for U_val, n_val, vso_val in check_pts:
        iu = U_LIST.index(U_val)
        in_ = N_LIST.index(n_val)
        iv = int(np.argmin(np.abs(VSO_GRID - vso_val)))
        vso_exact = float(VSO_GRID[iv])
        sk4, ssin4, eps4, KX4, KY4, _ = fs.make_grid(NK_CHECK, Vso=vso_exact, periodic=True)
        kern4 = fs.kernel_array(sk4, ssin4, U_val, DT, vso_exact)
        nrm4 = fs.normal_state(eps4, n_val)
        bdg4, _, _, _, _, _ = solve_bdg_branch(eps4, kern4, KX4, KY4, ssin4, NK_CHECK, U_val, n_val, nrm4, None)
        st4 = CachedStates(bdg4, "band")
        c4 = hdm.concurrence(st4.rho_stack(R_VECS[:1])[0])
        nk_diffs.append({
            "U": U_val,
            "n": n_val,
            "V_SO": vso_exact,
            "C_Nk201": float(C_band[iu, in_, iv, 0]),
            "C_Nk401": float(c4),
            "abs_diff": float(abs(C_band[iu, in_, iv, 0] - c4)),
        })

    return {
        "U_list": U_LIST,
        "n_list": N_LIST,
        "V_SO": VSO_GRID,
        "r_vecs": R_VECS,
        "C_band": C_band,
        "sc_mask": sc_mask,
        "pol_band": pol_band,
        "max_gap": max_gap,
        "lam_grid": lam_grid,
        "mu": mu_arr,
        "validation": {
            "max_trace_err": max_trace_err,
            "max_herm_err": max_herm_err,
            "min_eval": min_eval,
            "max_r0_singlet_err": max_r0_err,
            "max_bdg_residual": max_res,
            "Nk201_vs_Nk401_checks": nk_diffs,
            "Nk201_vs_Nk401_max_C_diff": max(x["abs_diff"] for x in nk_diffs),
        },
        "elapsed_sec": time.time() - t0,
    }


def _plot_sc_normal_segments(ax, x, y, sc_bool, color, label):
    """Plot solid segments where SC=True, dashed segments where SC=False, and
    open markers at SC/Normal transitions."""
    # Single invisible handle for legend
    ax.plot([], [], color=color, lw=2.0, ls="-", label=label)
    n = len(x)
    i = 0
    while i < n - 1:
        state = bool(sc_bool[i])
        j = i + 1
        while j < n and bool(sc_bool[j]) == state:
            j += 1
        # Extend by 1 index if transitioning so lines connect seamlessly
        end = min(j + 1, n) if j < n else j
        ls = "-" if state else "--"
        lw = 2.0 if state else 1.7
        alpha = 0.96 if state else 0.85
        ax.plot(x[i:end], y[i:end], color=color, lw=lw, ls=ls, alpha=alpha)
        if j < n:
            # Mark pairing transition point
            ax.plot(x[j], y[j], marker="o", ms=4.2, mfc="white", mec=color, mew=1.3, zorder=5)
        i = j


def make_figures(res: dict) -> None:
    vsos = res["V_SO"]
    C_band = res["C_band"]
    sc_mask = res["sc_mask"]

    n_colors = [
        "#d62728",  # 0.1
        "#ff7f0e",  # 0.3
        "#bcbd22",  # 0.5
        "#2ca02c",  # 0.8
        "#17becf",  # 1.1
        "#1f77b4",  # 1.4
        "#9467bd",  # 1.7
    ]

    # Figure 1: 2x2 grouped by U/t (each panel shows all 7 fillings n at r=(0.25,0)a)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8), constrained_layout=True, sharex=True, sharey=True)
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]
    for iu, U in enumerate(U_LIST):
        ax = axes[iu // 2, iu % 2]
        for in_, n in enumerate(N_LIST):
            _plot_sc_normal_segments(
                ax, vsos, C_band[iu, in_, :, 0], sc_mask[iu, in_, :],
                n_colors[in_], fr"$n = {n:.1f}$"
            )
        # Style guide handles in panel (a)
        if iu == 0:
            ax.plot([], [], color="0.25", lw=2.0, ls="-", label="SC state")
            ax.plot([], [], color="0.25", lw=1.7, ls="--", label="Normal ($\Delta=0$)")
            ax.plot([], [], marker="o", ms=4.2, mfc="white", mec="0.25", mew=1.3, ls="None", label="SC onset $V_c$")
            ax.legend(fontsize=8.0, ncol=2, loc="upper right", framealpha=0.92)
        else:
            ax.legend(fontsize=8.2, ncol=2, loc="upper right", framealpha=0.92)

        ax.set_title(fr"{panel_tags[iu]} Helicity-band concurrence at $U/t = {int(U)}$ ($\mathbf{{r}}=(0.25,0)a$)", fontsize=11.0)
        ax.set_xlim(0.0, 2.0)
        ax.set_ylim(-0.02, 1.03)
        ax.grid(alpha=0.25)

        if iu == 1:
            ax.text(0.62, 0.08, "dilute polarization dip\n& SC revival ($n=0.1$)",
                    fontsize=8.3, color="#a01a1a",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", alpha=0.85))
        if iu == 2:
            ax.annotate(r"band collapse ($n_-\!\to\! 0$)",
                        xy=(0.60, 0.015), xytext=(0.68, 0.24),
                        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
                        fontsize=8.2, color="#a01a1a")
            ax.annotate(r"SC revival",
                        xy=(1.35, 0.11), xytext=(1.42, 0.19),
                        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
                        fontsize=8.2, color="#a01a1a")
        if iu == 3:
            ax.text(1.33, 0.075, r"$n=0.1, 0.3$ collapsed" "\n" r"until $V_{\mathrm{SO}}\gtrsim 1.5t$",
                    fontsize=8.0, color="#444444",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.90))

    for ax in axes[1, :]:
        ax.set_xlabel(r"Rashba spin--orbit coupling $V_{\mathrm{SO}}/t$", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Helicity-band concurrence $C_{\mathrm{band}}$", fontsize=11)

    fig.suptitle(
        r"Helicity (band-basis) concurrence $C_{\mathrm{band}}(V_{\mathrm{SO}})$ across fillings $n$ and interactions $U/t$ ($\Delta_t=4.5t$, $T=0$, $N_k=201$)",
        fontsize=12.2, fontweight="bold"
    )
    fig.savefig(FIGS / "band_concurrence_vs_vso_by_U.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: 2x4 grid — 7 panels by fixed n comparing U/t=30,60,90,120 at r=(0.25,0)a,
    # plus panel (h) showing larger separations r=(0.50,0)a and (1,0)a at n=0.1, 0.3, 0.5
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), constrained_layout=True)
    u_colors = {30.0: "#1f77b4", 60.0: "#2ca02c", 90.0: "#ff7f0e", 120.0: "#d62728"}
    ptags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]

    for in_, n in enumerate(N_LIST):
        ax = axes[in_ // 4, in_ % 4]
        for iu, U in enumerate(U_LIST):
            _plot_sc_normal_segments(
                ax, vsos, C_band[iu, in_, :, 0], sc_mask[iu, in_, :],
                u_colors[U], fr"$U/t={int(U)}$"
            )
        ax.set_title(fr"{ptags[in_]} Filling $n = {n:.1f}$ ($\mathbf{{r}}=(0.25,0)a$)", fontsize=10.5)
        ax.set_xlim(0.0, 2.0)
        ax.set_ylim(-0.02, 1.03)
        ax.grid(alpha=0.25)
        if in_ == 0:
            ax.plot([], [], color="0.25", lw=2.0, ls="-", label="SC")
            ax.plot([], [], color="0.25", lw=1.7, ls="--", label="Normal")
            ax.legend(fontsize=7.6, ncol=2, loc="upper right", framealpha=0.92)
        elif in_ == 6:
            ax.legend(fontsize=8.0, loc="lower left", framealpha=0.92)
        if in_ >= 4:
            ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
        if in_ % 4 == 0:
            ax.set_ylabel(r"$C_{\mathrm{band}}$", fontsize=10)

    # Panel (h): larger separations r=(0.50,0)a and (1,0)a where band concurrence survives
    ax = axes[1, 3]
    ax.plot(vsos, C_band[1, 0, :, 1], color="#2ca02c", lw=2.0, ls="-", label=r"$n=0.1, U=60t, r=0.50a$")
    ax.plot(vsos, C_band[2, 0, :, 1], color="#ff7f0e", lw=2.0, ls="-", label=r"$n=0.1, U=90t, r=0.50a$")
    ax.plot(vsos, C_band[2, 1, :, 1], color="#d62728", lw=1.8, ls="-", label=r"$n=0.3, U=90t, r=0.50a$")
    ax.plot(vsos, C_band[1, 0, :, 2], color="#2ca02c", lw=1.8, ls="--", label=r"$n=0.1, U=60t, (1,0)a$")
    ax.plot(vsos, C_band[2, 0, :, 2], color="#ff7f0e", lw=1.8, ls="--", label=r"$n=0.1, U=90t, (1,0)a$")
    ax.plot(vsos, C_band[2, 2, :, 1], color="#1f77b4", lw=1.7, ls="-.", label=r"$n=0.5, U=90t, r=0.50a$")
    ax.set_title(r"(h) Larger separations: $0.50a$ & $(1,0)a$", fontsize=10.5)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper right", framealpha=0.92)

    fig.suptitle(
        r"Helicity-band concurrence $C_{\mathrm{band}}(V_{\mathrm{SO}})$ by fixed filling $n$ (solid: SC, dashed: Normal, $\circ$: pairing onset $V_c$)",
        fontsize=12.0, fontweight="bold"
    )
    fig.savefig(FIGS / "band_concurrence_vs_vso_by_n.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def compute_vso_derivatives(vsos: np.ndarray, C_band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute first and second finite-difference derivatives w.r.t. V_SO."""
    d1 = np.gradient(C_band, vsos, axis=2, edge_order=2)
    d2 = np.gradient(d1, vsos, axis=2, edge_order=2)
    return d1, d2


def make_derivative_figures(res: dict) -> tuple[np.ndarray, np.ndarray]:
    vsos = res["V_SO"]
    C_band = res["C_band"]
    sc_mask = res["sc_mask"]
    d1, d2 = compute_vso_derivatives(vsos, C_band)

    n_colors = [
        "#d62728",  # 0.1
        "#ff7f0e",  # 0.3
        "#bcbd22",  # 0.5
        "#2ca02c",  # 0.8
        "#17becf",  # 1.1
        "#1f77b4",  # 1.4
        "#9467bd",  # 1.7
    ]

    # Figure 3: 3x4 vertically aligned C, dC/dV_SO, d^2C/dV_SO^2 grouped by U/t
    fig, axes = plt.subplots(3, 4, figsize=(17.2, 11.0), constrained_layout=True, sharex="col")
    col_tags = ["U/t = 30", "U/t = 60", "U/t = 90", "U/t = 120"]
    d1_ylims = [(-0.56, 0.08), (-4.1, 0.65), (-2.3, 1.55), (-2.3, 0.45)]
    d2_ylims = [(-2.8, 1.9), (-22.0, 31.5), (-10.0, 14.5), (-7.5, 13.5)]

    for iu, U in enumerate(U_LIST):
        # Row 0: C_band
        ax0 = axes[0, iu]
        ax1 = axes[1, iu]
        ax2 = axes[2, iu]
        for in_, n in enumerate(N_LIST):
            _plot_sc_normal_segments(ax0, vsos, C_band[iu, in_, :, 0], sc_mask[iu, in_, :], n_colors[in_], fr"$n={n:.1f}$")
            _plot_sc_normal_segments(ax1, vsos, d1[iu, in_, :, 0], sc_mask[iu, in_, :], n_colors[in_], fr"$n={n:.1f}$")
            _plot_sc_normal_segments(ax2, vsos, d2[iu, in_, :, 0], sc_mask[iu, in_, :], n_colors[in_], fr"$n={n:.1f}$")

        ax0.set_title(fr"$({chr(97+iu)})$ {col_tags[iu]} ($\mathbf{{r}}=(0.25,0)a$)", fontsize=10.8)
        ax0.set_xlim(0.0, 2.0)
        ax0.set_ylim(-0.02, 1.03)
        ax0.grid(alpha=0.25)
        if iu == 0:
            ax0.plot([], [], color="0.25", lw=2.0, ls="-", label="SC")
            ax0.plot([], [], color="0.25", lw=1.7, ls="--", label="Normal")
            ax0.plot([], [], marker="o", ms=4.0, mfc="white", mec="0.25", mew=1.2, ls="None", label=r"$V_c$")
            ax0.legend(fontsize=7.2, ncol=2, loc="upper right", framealpha=0.92)
        else:
            ax0.legend(fontsize=7.3, ncol=2, loc="upper right", framealpha=0.92)

        ax1.axhline(0.0, color="0.35", ls=":", lw=0.9)
        ax1.set_title(fr"$({chr(101+iu)})$ First derivative $\partial C_{{\mathrm{{band}}}}/\partial V_{{\mathrm{{SO}}}}$", fontsize=10.2)
        ax1.set_xlim(0.0, 2.0)
        ax1.set_ylim(*d1_ylims[iu])
        ax1.grid(alpha=0.25)

        ax2.axhline(0.0, color="0.35", ls=":", lw=0.9)
        ax2.set_title(fr"$({chr(105+iu)})$ Second derivative $\partial^2 C_{{\mathrm{{band}}}}/\partial V_{{\mathrm{{SO}}}}^2$", fontsize=10.2)
        ax2.set_xlim(0.0, 2.0)
        ax2.set_ylim(*d2_ylims[iu])
        ax2.set_xlabel(r"Rashba spin--orbit coupling $V_{\mathrm{SO}}/t$", fontsize=10.2)
        ax2.grid(alpha=0.25)

        if iu in (2, 3):
            ax1.annotate(r"$n=0.1$ dip" "\n" r"$(-6.91)$", xy=(0.55, d1_ylims[iu][0] + 0.05),
                         xytext=(0.74, d1_ylims[iu][0] + 0.35),
                         arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
                         fontsize=7.6, color="#a01a1a")
            ax2.annotate(r"$n=0.1$ ESD spike" "\n" r"$(-49.5,\, +69.1)$", xy=(0.60, d2_ylims[iu][1] - 0.5),
                         xytext=(0.74, d2_ylims[iu][1] - 4.3),
                         arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
                         fontsize=7.6, color="#a01a1a")

    axes[0, 0].set_ylabel(r"$C_{\mathrm{band}}$", fontsize=10.5)
    axes[1, 0].set_ylabel(r"$\partial C_{\mathrm{band}} / \partial V_{\mathrm{SO}}$ [$t^{-1}$]", fontsize=10.5)
    axes[2, 0].set_ylabel(r"$\partial^2 C_{\mathrm{band}} / \partial V_{\mathrm{SO}}^2$ [$t^{-2}$]", fontsize=10.5)

    fig.suptitle(
        r"Helicity-band concurrence $C_{\mathrm{band}}$ and derivatives $\partial C_{\mathrm{band}}/\partial V_{\mathrm{SO}}$, $\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$ across $U/t$ and $n$ ($\Delta_t=4.5t$, $T=0$, $N_k=201$)",
        fontsize=11.8, fontweight="bold"
    )
    fig.savefig(FIGS / "band_concurrence_derivatives_by_U.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: 2x4 First derivative by fixed filling n + panel (h) at r=(0.50,0)a & (1,0)a
    u_colors = {30.0: "#1f77b4", 60.0: "#2ca02c", 90.0: "#ff7f0e", 120.0: "#d62728"}
    ptags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), constrained_layout=True)
    for in_, n in enumerate(N_LIST):
        ax = axes[in_ // 4, in_ % 4]
        ax.axhline(0.0, color="0.35", ls=":", lw=0.9)
        for iu, U in enumerate(U_LIST):
            _plot_sc_normal_segments(ax, vsos, d1[iu, in_, :, 0], sc_mask[iu, in_, :], u_colors[U], fr"$U/t={int(U)}$")
        ax.set_title(fr"{ptags[in_]} $\partial C_{{\mathrm{{band}}}}/\partial V_{{\mathrm{{SO}}}}$ at $n = {n:.1f}$", fontsize=10.3)
        ax.set_xlim(0.0, 2.0)
        ax.grid(alpha=0.25)
        if in_ == 0:
            ax.plot([], [], color="0.25", lw=2.0, ls="-", label="SC")
            ax.plot([], [], color="0.25", lw=1.7, ls="--", label="Normal")
            ax.legend(fontsize=7.5, ncol=2, loc="lower right", framealpha=0.92)
        elif in_ == 6:
            ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)
        if in_ >= 4:
            ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
        if in_ % 4 == 0:
            ax.set_ylabel(r"$\partial C_{\mathrm{band}}/\partial V_{\mathrm{SO}}$ [$t^{-1}$]", fontsize=10)

    ax = axes[1, 3]
    ax.axhline(0.0, color="0.35", ls=":", lw=0.9)
    ax.plot(vsos, d1[1, 0, :, 1], color="#2ca02c", lw=2.0, ls="-", label=r"$n=0.1, U=60t, 0.50a$")
    ax.plot(vsos, d1[2, 0, :, 1], color="#ff7f0e", lw=2.0, ls="-", label=r"$n=0.1, U=90t, 0.50a$")
    ax.plot(vsos, d1[2, 1, :, 1], color="#d62728", lw=1.8, ls="-", label=r"$n=0.3, U=90t, 0.50a$")
    ax.plot(vsos, d1[1, 0, :, 2], color="#2ca02c", lw=1.8, ls="--", label=r"$n=0.1, U=60t, (1,0)a$")
    ax.plot(vsos, d1[2, 0, :, 2], color="#ff7f0e", lw=1.8, ls="--", label=r"$n=0.1, U=90t, (1,0)a$")
    ax.set_title(r"(h) Larger separations: $0.50a$ & $(1,0)a$", fontsize=10.3)
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="lower right", framealpha=0.92)
    fig.suptitle(
        r"First derivative $\partial C_{\mathrm{band}}/\partial V_{\mathrm{SO}}$ by fixed filling $n$ ($\mathbf{r}=(0.25,0)a$ in (a)--(g); solid: SC, dashed: Normal)",
        fontsize=11.8, fontweight="bold"
    )
    fig.savefig(FIGS / "band_dC_dVso_by_n.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: 2x4 Second derivative by fixed filling n + panel (h) at r=(0.50,0)a & (1,0)a
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), constrained_layout=True)
    for in_, n in enumerate(N_LIST):
        ax = axes[in_ // 4, in_ % 4]
        ax.axhline(0.0, color="0.35", ls=":", lw=0.9)
        for iu, U in enumerate(U_LIST):
            _plot_sc_normal_segments(ax, vsos, d2[iu, in_, :, 0], sc_mask[iu, in_, :], u_colors[U], fr"$U/t={int(U)}$")
        ax.set_title(fr"{ptags[in_]} $\partial^2 C_{{\mathrm{{band}}}}/\partial V_{{\mathrm{{SO}}}}^2$ at $n = {n:.1f}$", fontsize=10.3)
        ax.set_xlim(0.0, 2.0)
        ax.grid(alpha=0.25)
        if in_ == 0:
            ax.plot([], [], color="0.25", lw=2.0, ls="-", label="SC")
            ax.plot([], [], color="0.25", lw=1.7, ls="--", label="Normal")
            ax.legend(fontsize=7.5, ncol=2, loc="upper right", framealpha=0.92)
        elif in_ == 6:
            ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)
        if in_ >= 4:
            ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
        if in_ % 4 == 0:
            ax.set_ylabel(r"$\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$ [$t^{-2}$]", fontsize=10)

    ax = axes[1, 3]
    ax.axhline(0.0, color="0.35", ls=":", lw=0.9)
    ax.plot(vsos, d2[1, 0, :, 1], color="#2ca02c", lw=2.0, ls="-", label=r"$n=0.1, U=60t, 0.50a$")
    ax.plot(vsos, d2[2, 0, :, 1], color="#ff7f0e", lw=2.0, ls="-", label=r"$n=0.1, U=90t, 0.50a$")
    ax.plot(vsos, d2[2, 1, :, 1], color="#d62728", lw=1.8, ls="-", label=r"$n=0.3, U=90t, 0.50a$")
    ax.plot(vsos, d2[1, 0, :, 2], color="#2ca02c", lw=1.8, ls="--", label=r"$n=0.1, U=60t, (1,0)a$")
    ax.plot(vsos, d2[2, 0, :, 2], color="#ff7f0e", lw=1.8, ls="--", label=r"$n=0.1, U=90t, (1,0)a$")
    ax.set_title(r"(h) Larger separations: $0.50a$ & $(1,0)a$", fontsize=10.3)
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="lower right", framealpha=0.92)
    fig.suptitle(
        r"Second derivative $\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$ by fixed filling $n$ ($\mathbf{r}=(0.25,0)a$ in (a)--(g); solid: SC, dashed: Normal)",
        fontsize=11.8, fontweight="bold"
    )
    fig.savefig(FIGS / "band_d2C_dVso2_by_n.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return d1, d2


def main() -> None:
    if "--plot-only" in sys.argv:
        npz = np.load(DATA / "band_concurrence_vs_vso_Un.npz")
        res = {k: npz[k] for k in npz.files}
        make_figures(res)
        d1, d2 = make_derivative_figures(res)
        # Keep cached .npz and .json updated with d1, d2
        np.savez_compressed(
            DATA / "band_concurrence_vs_vso_Un.npz",
            **{k: res[k] for k in res},
            dC_dVso=d1,
            d2C_dVso2=d2,
        )
        rep_path = REPORTS / "band_concurrence_vs_vso_Un.json"
        if rep_path.exists():
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            vsos = res["V_SO"]
            for row in rep["summary"]:
                iu = U_LIST.index(row["U"])
                in_ = N_LIST.index(row["n"])
                s1 = d1[iu, in_, :, 0]
                s2 = d2[iu, in_, :, 0]
                row["dC_dVso_025_range"] = [float(np.min(s1)), float(np.max(s1))]
                row["V_SO_at_min_dC"] = float(vsos[int(np.argmin(s1))])
                row["d2C_dVso2_025_range"] = [float(np.min(s2)), float(np.max(s2))]
                row["V_SO_at_max_d2C"] = float(vsos[int(np.argmax(s2))])
            rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("[band-vso] Regenerated all concurrence and derivative figures from cached .npz")
        return
    res = run_sweep()
    d1, d2 = compute_vso_derivatives(res["V_SO"], res["C_band"])
    np.savez_compressed(
        DATA / "band_concurrence_vs_vso_Un.npz",
        U_list=np.array(res["U_list"]),
        n_list=np.array(res["n_list"]),
        V_SO=res["V_SO"],
        r_vecs=res["r_vecs"],
        C_band=res["C_band"],
        dC_dVso=d1,
        d2C_dVso2=d2,
        sc_mask=res["sc_mask"],
        pol_band=res["pol_band"],
        max_gap=res["max_gap"],
        lam_grid=res["lam_grid"],
        mu=res["mu"],
    )

    summary_rows = []
    for iu, U in enumerate(U_LIST):
        for in_, n in enumerate(N_LIST):
            c25 = res["C_band"][iu, in_, :, 0]
            c50 = res["C_band"][iu, in_, :, 1]
            c100 = res["C_band"][iu, in_, :, 2]
            s1 = d1[iu, in_, :, 0]
            s2 = d2[iu, in_, :, 0]
            sc = res["sc_mask"][iu, in_, :]
            transitions = [
                float(res["V_SO"][k])
                for k in range(1, len(sc))
                if bool(sc[k]) != bool(sc[k - 1])
            ]
            summary_rows.append({
                "U": U,
                "n": n,
                "sc_points": int(np.sum(sc)),
                "total_points": int(len(sc)),
                "sc_transition_V_SO": transitions,
                "C_025_V0": float(c25[0]),
                "C_025_min": float(np.min(c25)),
                "V_SO_at_min": float(res["V_SO"][int(np.argmin(c25))]),
                "C_025_V2": float(c25[-1]),
                "C_050_range": [float(np.min(c50)), float(np.max(c50))],
                "C_100_range": [float(np.min(c100)), float(np.max(c100))],
                "pol_range": [float(np.min(res["pol_band"][iu, in_])), float(np.max(res["pol_band"][iu, in_]))],
                "dC_dVso_025_range": [float(np.min(s1)), float(np.max(s1))],
                "V_SO_at_min_dC": float(res["V_SO"][int(np.argmin(s1))]),
                "d2C_dVso2_025_range": [float(np.min(s2)), float(np.max(s2))],
                "V_SO_at_max_d2C": float(res["V_SO"][int(np.argmax(s2))]),
            })

    report = {
        "parameters": {
            "basis": "band",
            "Delta_t": DT,
            "T": 0.0,
            "Nk": NK,
            "Nk_check": NK_CHECK,
            "U_list": U_LIST,
            "n_list": N_LIST,
            "V_SO_grid": [float(res["V_SO"][0]), float(res["V_SO"][-1]), len(res["V_SO"])],
            "r_vecs": R_VECS.tolist(),
        },
        "validation": res["validation"],
        "summary": summary_rows,
        "elapsed_sec": res["elapsed_sec"],
    }
    (REPORTS / "band_concurrence_vs_vso_Un.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    make_figures(res)
    make_derivative_figures(res)
    print("[band-vso] Validation:", json.dumps(res["validation"], indent=2))
    print(f"[band-vso] Finished in {res['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
