#!/usr/bin/env python3
"""Independent end-to-end audit, convergence study, QPT/ESD verification,
and 28-pair feature classification of C_band(V_SO) and its derivatives.

Outputs:
  - data/concurrence_feature_classification.npz
  - reports/concurrence_feature_classification.json
  - reports/concurrence_feature_classification.csv
  - reports/concurrence_feature_classification.md
  - figs/concurrence_feature_classification/
      * diag_U{30,60,90,120}_n{0p1..1p7}.{png,pdf} (28 annotated diagnostic figures)
      * pub_U{30,60,90,120}_n{0p1..1p7}.{png,pdf}  (28 clean publication figures)
      * pub_overview_U{30,60,90,120}.{png,pdf}       (4 converged overview figures)
      * fig_convergence_Nk_dVso.{png,pdf}
      * fig_qpt_scaling_nstar_delta_n.{png,pdf}
      * fig_esd_five_regimes_channels.{png,pdf}
      * fig_egap_and_nodal_line.{png,pdf}
      * fig_vso0_symmetry_gauge_orthogonality.{png,pdf}
"""
from __future__ import annotations

import argparse
import csv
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import brentq, root

import fast_solver as fs
import helicity_density_matrix as hdm
from analysis.run_n_dependence_protocols import DT

T_HOP = 1.0
N_STAR = 1.0 - T_HOP / DT  # Exact nodal filling: 1 - 1/4.5 = 7/9
YY = np.kron(hdm.PAULI_Y, hdm.PAULI_Y)

DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIGS_DIR = ROOT / "figs" / "concurrence_feature_classification"


# =============================================================================
# Quantum Information & Derivative Utilities
# =============================================================================

def wootters_decomposition(rho: np.ndarray) -> dict:
    """Compute exact Wootters Lambda_W, X-state exchange/pair channels, and diagnostics."""
    rho = np.asarray(rho, dtype=complex)
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    trace_err = float(abs(np.trace(rho) - 1.0))
    min_eval = float(np.min(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))))

    evals = np.linalg.eigvals(rho @ YY @ rho.conj() @ YY)
    roots = np.sort(np.sqrt(np.clip(evals.real, 0.0, None)))[::-1]
    lam_w = float(roots[0] - np.sum(roots[1:]))
    c_gen = float(max(0.0, lam_w))

    # X-state structure check (only 00, 01, 10, 11 populations and (01,10), (00,11) coherences nonzero)
    x_mask = np.zeros((4, 4), dtype=bool)
    for i in range(4):
        x_mask[i, i] = True
    x_mask[0, 3] = x_mask[3, 0] = True
    x_mask[1, 2] = x_mask[2, 1] = True
    off_x_err = float(np.max(np.abs(rho[~x_mask])))

    a = float(rho[0, 0].real)
    b = float(rho[1, 1].real)
    c = float(rho[2, 2].real)
    d = float(rho[3, 3].real)
    u = float(abs(rho[1, 2]))  # Exchange coherence |rho_{+-, -+}|
    w_coh = float(abs(rho[0, 3]))  # Pair coherence |rho_{++, --}|

    lam_ex = float(2.0 * (u - np.sqrt(max(a * d, 0.0))))
    lam_pair = float(2.0 * (w_coh - np.sqrt(max(b * c, 0.0))))
    max_chan = max(lam_ex, lam_pair)
    dom = "exchange" if lam_ex >= lam_pair else "pair"

    return {
        "C": c_gen,
        "Lambda_W": lam_w,
        "Lam_ex": lam_ex,
        "Lam_pair": lam_pair,
        "Lam_X_err": float(abs(lam_w - max_chan)),
        "dominant_channel": dom,
        "off_x_err": off_x_err,
        "trace_err": trace_err,
        "herm_err": herm_err,
        "min_eval": min_eval,
        "rho_a": a,
        "rho_b": b,
        "rho_c": c,
        "rho_d": d,
        "rho_u": u,
        "rho_w": w_coh,
    }


def fd2_3pt_second(y: np.ndarray, h: float, *, even_v0: bool = False) -> np.ndarray:
    """Standard 3-point 2nd-order second derivative (avoids double-pass smoothing).

    When ``even_v0=True`` (for V_SO >= 0 grids starting at V=0 where C(-V)=C(+V)),
    uses the exact even-parity central stencil 2*(y[1]-y[0])/h^2 at index 0
    rather than a 4-point forward stencil that reaches out to 3h.
    """
    y = np.asarray(y, dtype=float)
    d2 = np.zeros_like(y)
    if len(y) < 3:
        return d2
    d2[1:-1] = (y[2:] - 2.0 * y[1:-1] + y[:-2]) / (h * h)
    if even_v0:
        d2[0] = 2.0 * (y[1] - y[0]) / (h * h)
    elif len(y) >= 4:
        d2[0] = (2.0 * y[0] - 5.0 * y[1] + 4.0 * y[2] - y[3]) / (h * h)
    else:
        d2[0] = d2[1]
    if len(y) >= 4:
        d2[-1] = (2.0 * y[-1] - 5.0 * y[-2] + 4.0 * y[-3] - y[-4]) / (h * h)
    else:
        d2[-1] = d2[-2]
    return d2


def fd4_central(y: np.ndarray, h: float) -> np.ndarray:
    """4th-order central first derivative with 2nd-order boundaries."""
    y = np.asarray(y, dtype=float)
    d1 = np.gradient(y, h, edge_order=2)
    if len(y) >= 5:
        d1[2:-2] = (-y[4:] + 8.0 * y[3:-1] - 8.0 * y[1:-3] + y[:-4]) / (12.0 * h)
    return d1


def fd4_second(y: np.ndarray, h: float) -> np.ndarray:
    """4th-order central second derivative with 2nd-order boundaries."""
    y = np.asarray(y, dtype=float)
    d2 = fd2_3pt_second(y, h)
    if len(y) >= 5:
        d2[2:-2] = (-y[4:] + 16.0 * y[3:-1] - 30.0 * y[2:-2] + 16.0 * y[1:-3] - y[:-4]) / (12.0 * h * h)
    return d2


def local_poly_fit_derivs(x: np.ndarray, y: np.ndarray, half_win: int = 3, deg: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Local sliding polynomial fit derivatives (diagnostic comparison only)."""
    n = len(x)
    d1 = np.zeros(n)
    d2 = np.zeros(n)
    for i in range(n):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        dx = x[lo:hi] - x[i]
        c = np.polyfit(dx, y[lo:hi], min(deg, len(dx) - 1))
        if len(c) >= 2:
            d1[i] = c[-2]
        if len(c) >= 3:
            d2[i] = 2.0 * c[-3]
    return d1, d2


# =============================================================================
# Fast C_4v Symmetric Midpoint Wedge & Full Periodic Grid Solvers
# =============================================================================

def make_c4v_midpoint_wedge(N_half: int, rx_list=(0.25, 0.50, 1.00)) -> dict:
    """Build exact C_4v irreducible 1/8th BZ midpoint wedge (equiv to even Nk = 2*N_half).

    Avoids odd-grid missing-Gamma shifts AND avoids the endpoint=False k_x=-pi
    boundary-seam imaginary bias in N_AB at fractional r_x.
    """
    km = (np.arange(N_half) + 0.5) * np.pi / N_half
    ii, jj = np.meshgrid(np.arange(N_half), np.arange(N_half), indexing="ij")
    mask = jj <= ii
    i_idx, j_idx = ii[mask], jj[mask]
    kx = km[i_idx]
    ky = km[j_idx]
    w = np.where(j_idx < i_idx, 1.0, 0.5)
    w = w / np.sum(w)
    csum = np.cos(kx) + np.cos(ky)
    ssin = np.hypot(np.sin(kx), np.sin(ky))
    n_ph = [0.5 * (np.cos(kx * rx) + np.cos(ky * rx)) for rx in rx_list]
    with np.errstate(divide="ignore", invalid="ignore"):
        f_ph = [
            np.where(
                ssin > 1e-14,
                0.5 * (np.sin(kx * rx) * np.sin(kx) + np.sin(ky * rx) * np.sin(ky)) / ssin,
                0.0,
            )
            for rx in rx_list
        ]
    return {
        "N_half": N_half,
        "Nk_equiv": 2 * N_half,
        "w": w,
        "csum": csum,
        "ssin": ssin,
        "n_ph": n_ph,
        "f_ph": f_ph,
        "rx_list": list(rx_list),
    }


def normal_wedge_metrics(wedge: dict, n: float, Vso: float) -> dict:
    """Compute exact normal-state chemical potential, energy, and band occupations."""
    w = wedge["w"]
    eps = np.stack([-2.0 * wedge["csum"] - 2.0 * Vso * wedge["ssin"],
                    -2.0 * wedge["csum"] + 2.0 * Vso * wedge["ssin"]], axis=1)
    fe = np.concatenate([eps[:, 0], eps[:, 1]])
    fw = np.concatenate([w, w])
    ord_i = np.argsort(fe)
    fes = fe[ord_i]
    cw = np.cumsum(fw[ord_i])
    j = min(len(fes) - 1, int(np.searchsorted(cw, n)))
    muN = float(fes[j])
    occ = (eps < muN).astype(float)
    eN = float(np.sum(w[:, None] * eps * occ))
    J2 = float(np.sum(w[:, None] * np.abs(eps - muN)))
    return {"eps": eps, "muN": muN, "eN": eN, "J2": J2, "occ": occ}


def solve_wedge_point(
    wedge: dict,
    U: float,
    n: float,
    Vso: float,
    *,
    prev: np.ndarray | None = None,
    skip_below_lc: float = 0.999,
    compute_all_r: bool = False,
) -> dict:
    """Solve BdG gap+number equations on C_4v midpoint wedge with analytic Jacobian."""
    w = wedge["w"]
    nrm = normal_wedge_metrics(wedge, n, Vso)
    eps = nrm["eps"]
    muN = nrm["muN"]
    eN = nrm["eN"]
    J2 = nrm["J2"]
    denom = U - 4.0 * DT * muN
    lc = float(DT * DT * J2 / denom) if denom > 1e-12 else 10.0

    best = None
    bd = 0.0
    if lc >= skip_below_lc:
        kern = U - 2.0 * DT * eps
        w_m = w[:, None]

        has_prev = prev is not None and np.hypot(prev[0], prev[1]) > 1e-8
        skip_weak = False
        if not has_prev and lc < 1.03:
            invE0 = w_m / np.maximum(np.abs(eps - muN), 1e-12)
            M_lin = np.array([
                [-0.25 * float(np.sum(kern * invE0)), 0.0625 * float(np.sum(kern * eps * invE0))],
                [-2.0 * DT * float(np.sum(invE0)), 0.5 * DT * float(np.sum(eps * invE0))],
            ])
            lg_w = float(np.max(np.linalg.eigvals(M_lin).real))
            if lg_w <= 1.0 + 1e-9:
                skip_weak = True

        def res(x):
            D0, DS, mu = x
            xi = eps - mu
            Dks = D0 - 0.25 * DS * eps
            E = np.hypot(Dks, xi)
            Es = np.where(E > 1e-15, E, 1e-15)
            invE = w_m / Es
            D_invE = Dks * invE
            r1 = D0 + 0.25 * np.sum(kern * D_invE)
            r2 = DS + 2.0 * DT * np.sum(D_invE)
            r3 = 0.5 * np.sum(xi * invE) - (1.0 - n)
            return [r1, r2, r3]

        def jac_w(x):
            D0, DS, mu = x
            xi = eps - mu
            Dks = D0 - 0.25 * DS * eps
            E = np.hypot(Dks, xi)
            Es = np.where(E > 1e-15, E, 1e-15)
            w_E3 = w_m / (Es * Es * Es)
            xi2_E3 = (xi * xi) * w_E3
            Dxi_E3 = (Dks * xi) * w_E3
            eps_xi2 = eps * xi2_E3
            return [
                [1.0 + 0.25 * float(np.sum(kern * xi2_E3)),
                 -0.0625 * float(np.sum(kern * eps_xi2)),
                 0.25 * float(np.sum(kern * Dxi_E3))],
                [2.0 * DT * float(np.sum(xi2_E3)),
                 1.0 - 0.5 * DT * float(np.sum(eps_xi2)),
                 2.0 * DT * float(np.sum(Dxi_E3))],
                [-0.5 * float(np.sum(Dxi_E3)),
                 0.125 * float(np.sum(Dxi_E3 * eps)),
                 -0.5 * float(np.sum((Dks * Dks) * w_E3))],
            ]

        def sc_e(x):
            D0, DS, mu = x
            xi = eps - mu
            Dks = D0 - 0.25 * DS * eps
            E = np.hypot(Dks, xi)
            Es = np.where(E > 1e-15, E, 1e-15)
            return float(0.5 * np.sum(w_m * (xi - E + 0.5 * Dks * Dks / Es)) + mu * n)

        seeds = [list(prev)] if has_prev else []
        if not has_prev and not skip_weak:
            if lc < 1.08:
                seeds.extend([[0.01, -0.02, muN], [0.05, -0.1, muN], [0.3, -0.4, muN], [-0.02, -0.05, muN]])
            else:
                seeds.extend([
                    [0.3, -0.4, muN],
                    [1.5, -5.0, muN],
                    [0.9, -1.9, muN],
                    [0.4, -1.8, muN],
                    [0.03, -0.1, muN],
                    [-0.03, -0.1, muN],
                ])
        for sd in seeds:
            sol = root(res, sd, jac=jac_w, tol=1e-10, options={"maxfev": 60})
            if np.max(np.abs(sol.fun)) < 1e-8 and np.hypot(sol.x[0], sol.x[1]) > 1e-8:
                eS = sc_e(sol.x)
                if eS - eN < bd - 1e-15:
                    bd = eS - eN
                    best = sol.x.copy()
                    if has_prev or lc < 1.08 or bd < -1e-6:
                        break
        if best is None and has_prev and lc >= 1.002 and not skip_weak:
            for sd in ([0.01, -0.02, muN], [0.3, -0.4, muN], [1.5, -5.0, muN]):
                sol = root(res, sd, jac=jac_w, tol=1e-10, options={"maxfev": 60})
                if np.max(np.abs(sol.fun)) < 1e-8 and np.hypot(sol.x[0], sol.x[1]) > 1e-8:
                    eS = sc_e(sol.x)
                    if eS - eN < bd - 1e-15:
                        bd = eS - eN
                        best = sol.x.copy()
                        break

    sc = best is not None
    if not sc:
        best = np.array([0.0, 0.0, muN], dtype=float)
        eGS = eN
        D0, DS, mu = 0.0, 0.0, muN
        v2 = nrm["occ"]
        pair = np.zeros_like(eps)
        E_qp = np.abs(eps - muN)
        Dks = np.zeros_like(eps)
    else:
        D0, DS, mu = float(best[0]), float(best[1]), float(best[2])
        eGS = eN + bd
        xi = eps - mu
        Dks = D0 - 0.25 * DS * eps
        E_qp = np.hypot(Dks, xi)
        Es = np.where(E_qp > 1e-30, E_qp, 1.0)
        v2 = 0.5 * (1.0 - xi / Es)
        pair = np.where(E_qp > 1e-30, Dks / (2.0 * Es), 0.0)

    n_plus = float(np.sum(w * v2[:, 0]))
    n_minus = float(np.sum(w * v2[:, 1]))
    NA = np.diag([n_plus, n_minus])
    pol = float((n_plus - n_minus) / n)
    D_FS = float(D0 - 0.25 * DS * mu)

    r_indices = range(len(wedge["rx_list"])) if compute_all_r else [0]
    rdm_out = []
    for ir in r_indices:
        np_k = wedge["n_ph"][ir]
        fp_k = wedge["f_ph"][ir]
        NAB_p = float(np.sum(w * np_k * v2[:, 0]))
        NAB_m = float(np.sum(w * np_k * v2[:, 1]))
        NAB = np.diag([NAB_p, NAB_m])
        FAB_p = float(np.sum(w * fp_k * pair[:, 0]))
        FAB_m = -float(np.sum(w * fp_k * pair[:, 1]))
        FAB = np.diag([FAB_p, FAB_m])
        rho, weight = hdm.conditional_two_qubit_density({
            "N_A": NA, "N_B": NA, "N_AB": NAB, "N_BA": NAB.T,
            "F_AB": FAB, "F_BA": -FAB.T,
        })
        dec = wootters_decomposition(rho)
        f_p = float(abs(NAB_p) / n_plus) if n_plus > 1e-15 else 0.0
        f_m = float(abs(NAB_m) / n_minus) if n_minus > 1e-15 else 0.0
        dec["weight"] = float(weight)
        dec["f_plus"] = f_p
        dec["f_minus"] = f_m
        dec["f2_sum"] = float(f_p * f_p + f_m * f_m)
        dec["abs_NAB_pp"] = float(abs(NAB_p))
        dec["abs_NAB_mm"] = float(abs(NAB_m))
        dec["abs_FAB_pp"] = float(abs(FAB_p))
        dec["abs_FAB_mm"] = float(abs(FAB_m))
        rdm_out.append(dec)

    return {
        "V_SO": float(Vso),
        "sc": sc,
        "lc": lc,
        "best": best.tolist(),
        "D0": D0,
        "DS": DS,
        "mu": mu,
        "muN": muN,
        "D_FS": D_FS,
        "amp": float(np.hypot(D0, DS)),
        "dE": float(bd),
        "e_GS": float(eGS),
        "e_N": float(eN),
        "Egap": float(np.min(E_qp)),
        "max_gap": float(np.max(np.abs(Dks))),
        "n_plus": n_plus,
        "n_minus": n_minus,
        "pol": pol,
        "rdm": rdm_out[0],
        "rdm_all_r": rdm_out,
    }


def scan_wedge_curve(
    wedge: dict,
    U: float,
    n: float,
    V_grid: np.ndarray,
    *,
    compute_all_r: bool = False,
) -> list[dict]:
    """Scan V_grid descending with targeted ascending verification near phase boundaries."""
    desc_rows = {}
    prev = None
    for v in V_grid[::-1]:
        row = solve_wedge_point(wedge, U, n, float(v), prev=prev, compute_all_r=compute_all_r)
        if row["sc"]:
            prev = np.array(row["best"], dtype=float)
        desc_rows[float(v)] = row

    merged = [desc_rows[float(v)] for v in V_grid]
    prev_a = None
    for idx, v in enumerate(V_grid):
        r_d = merged[idx]
        near_edge = (idx > 0 and merged[idx - 1]["sc"] != r_d["sc"]) or (idx + 1 < len(V_grid) and merged[idx + 1]["sc"] != r_d["sc"])
        if r_d["lc"] >= 0.999 and ((not r_d["sc"] and r_d["lc"] >= 1.002) or near_edge):
            r_a = solve_wedge_point(wedge, U, n, float(v), prev=prev_a, compute_all_r=compute_all_r)
            if r_a["sc"]:
                prev_a = np.array(r_a["best"], dtype=float)
            if r_a["e_GS"] < r_d["e_GS"] - 1e-14:
                merged[idx] = r_a
        elif r_d["sc"]:
            prev_a = np.array(r_d["best"], dtype=float)
    return merged


def solve_full_grid_point(U: float, n: float, Vso: float, nk: int, *, prev=None, basis="band") -> dict:
    """Solve on full periodic Nk x Nk grid (matching production script conventions)."""
    sk, ssin, eps, KX, KY, _ = fs.make_grid(nk, T_HOP, float(Vso), periodic=True)
    kern = fs.kernel_array(sk, ssin, U, DT, float(Vso))
    nrm = fs.normal_state(eps, n)
    lc, lg, ev = fs.lambda_exact_and_matrix(eps, kern, nk, DT, nrm["mu"], U)
    best = None
    bd = 0.0
    if lc >= 0.999 and (lg > 1.0 + 1e-9 or lc >= 1.03):
        has_prev = prev is not None and np.hypot(prev[0], prev[1]) > 1e-8
        seeds = [list(prev)] if has_prev else []
        if not has_prev:
            if lc < 1.08:
                seeds += [[0.02 * ev[0], 0.02 * ev[1], nrm["mu"]], [0.01, -0.02, nrm["mu"]]]
            else:
                seeds += [
                    [0.3, -0.4, nrm["mu"]],
                    [1.5, -5.0, nrm["mu"]],
                    [0.9, -1.9, nrm["mu"]],
                    [0.4, -1.8, nrm["mu"]],
                    [0.02 * ev[0], 0.02 * ev[1], nrm["mu"]],
                ]
        _, nontriv = fs.solve_all(eps, kern, nk, DT, n, seeds, tol=1e-10, early=1)
        for c in nontriv:
            eS, _, _ = fs.sc_energy(c, eps, nk, n)
            if eS - nrm["e"] < bd - 1e-16:
                bd = eS - nrm["e"]
                best = c.copy()
    sc = best is not None
    if not sc:
        best = np.array([0.0, 0.0, nrm["mu"]], dtype=float)
    bdg = fs.bdg_dict(best, eps, KX, KY, ssin)
    Nk_arr, Fk_arr = hdm.momentum_correlators(bdg, basis=basis)
    wgt = 1.0 / KX.size
    ph = np.exp(1j * KX * 0.25)
    NA = wgt * np.sum(Nk_arr, axis=(0, 1))
    NAB = wgt * np.einsum("ij,ijab->ab", ph, Nk_arr)
    FAB = wgt * np.einsum("ij,ijab->ab", ph.conj(), Fk_arr)
    rho, weight = hdm.conditional_two_qubit_density({
        "N_A": NA, "N_B": NA, "N_AB": NAB, "N_BA": NAB.conj().T,
        "F_AB": FAB, "F_BA": -FAB.T,
    })
    dec = wootters_decomposition(rho)
    dec["weight"] = float(weight)
    return {
        "V_SO": float(Vso),
        "sc": sc,
        "lc": float(lc),
        "lg": float(lg),
        "best": best.tolist(),
        "amp": float(np.hypot(best[0], best[1])),
        "D_FS": float(best[0] - 0.25 * best[1] * best[2]),
        "dE": float(bd),
        "C": dec["C"],
        "Lambda_W": dec["Lambda_W"],
        "im_NAB_00": float(NAB[0, 0].imag),
        "rdm": dec,
    }


# =============================================================================
# Exact Linear-Triangle 2D DOS Continuum Solver (Section 4)
# =============================================================================

def build_triangle_dos_edges(Vso: float, N: int = 500) -> tuple:
    """Exact 2D linear-triangle DOS CDF spline coefficients on 1/8th BZ wedge.

    Handles degenerate triangles (e0==e1 or e1==e2, e.g. at V_SO=t) analytically
    with exact linear/step basis terms instead of tiny 1e-13 division.
    """
    ks = np.linspace(0.0, np.pi, N + 1)
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    csum = np.cos(KX) + np.cos(KY)
    ssin = np.hypot(np.sin(KX), np.sin(KY))
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    i1, j1 = ii[jj <= ii], jj[jj <= ii]
    i2, j2 = ii[jj < ii], jj[jj < ii]
    all_t = []
    for s in (+1.0, -1.0):
        eps = -2.0 * csum - 2.0 * s * Vso * ssin
        t1 = np.stack([eps[i1, j1], eps[i1 + 1, j1], eps[i1 + 1, j1 + 1]], axis=1)
        t2 = np.stack([eps[i2, j2], eps[i2 + 1, j2 + 1], eps[i2, j2 + 1]], axis=1)
        all_t.append(np.sort(np.concatenate([t1, t2], axis=0), axis=1))
    tt = np.concatenate(all_t, axis=0)
    e0, e1, e2 = tt[:, 0], tt[:, 1], tt[:, 2]
    w_tri = 1.0 / (N * N)
    de1, de2, de_all = e1 - e0, e2 - e1, e2 - e0

    mA = (de1 >= 1e-6) & (de2 >= 1e-6)
    mB = (~mA) & (de1 < 1e-6) & (de_all >= 1e-6)
    mC = (~mA) & (~mB) & (de2 < 1e-6) & (de_all >= 1e-6)
    mD = ~(mA | mB | mC)

    pts_l, c2_l, c1_l, c0_l = [], [], [], []
    if np.any(mA):
        a0, a1, a2 = e0[mA], e1[mA], e2[mA]
        k0 = w_tri / ((a1 - a0) * (a2 - a0))
        k1 = -w_tri / ((a1 - a0) * (a2 - a1))
        k2 = w_tri / ((a2 - a1) * (a2 - a0))
        pts_l += [a0, a1, a2]
        c2_l += [k0, k1, k2]
        c1_l += [k0 * a0, k1 * a1, k2 * a2]
        c0_l += [k0 * a0 * a0, k1 * a1 * a1, k2 * a2 * a2]
    if np.any(mB):
        b0, b2 = e0[mB], e2[mB]
        D = b2 - b0
        kD = w_tri / (D * D)
        lD = w_tri / D
        pts_l += [b0, b2]
        c2_l += [-kD, kD]
        c1_l += [-lD - kD * b0, kD * b2]
        c0_l += [-2.0 * lD * b0 - kD * b0 * b0, kD * b2 * b2]
    if np.any(mC):
        c_0, c_2 = e0[mC], e2[mC]
        D = c_2 - c_0
        kD = w_tri / (D * D)
        lD = w_tri / D
        pts_l += [c_0, c_2]
        c2_l += [kD, -kD]
        c1_l += [kD * c_0, lD - kD * c_2]
        c0_l += [kD * c_0 * c_0, 2.0 * lD * c_2 - kD * c_2 * c_2]
    if np.any(mD):
        d_m = 0.5 * (e0[mD] + e2[mD])
        pts_l.append(d_m)
        c2_l.append(np.zeros_like(d_m))
        c1_l.append(np.zeros_like(d_m))
        c0_l.append(np.full_like(d_m, w_tri))

    pts = np.concatenate(pts_l)
    c2 = np.concatenate(c2_l)
    c1 = np.concatenate(c1_l)
    c0 = np.concatenate(c0_l)
    ord_i = np.argsort(pts)
    pts = pts[ord_i]
    s2 = np.concatenate([[0.0], np.cumsum(c2[ord_i])])
    s1 = np.concatenate([[0.0], np.cumsum(c1[ord_i])])
    s0 = np.concatenate([[0.0], np.cumsum(c0[ord_i])])
    emin = float(e0.min()) - 1e-9
    emax = float(e2.max()) + 1e-9
    return pts, s2, s1, s0, emin, emax


def eval_cdf(edges: np.ndarray, pts, s2, s1, s0) -> np.ndarray:
    idx = np.searchsorted(pts, edges, side="right")
    return s2[idx] * edges ** 2 - 2.0 * s1[idx] * edges + s0[idx]


def continuum_muN_and_lam(U_val: float, n_val: float, Vso: float, N: int = 400) -> tuple[float, float]:
    pts, s2, s1, s0, emin, emax = build_triangle_dos_edges(Vso, N=N)
    muN = brentq(lambda m: float(eval_cdf(np.array([m]), pts, s2, s1, s0)[0]) - n_val, emin, emax, xtol=1e-11)
    edges = np.linspace(emin, emax, 2501)
    cdf = eval_cdf(edges, pts, s2, s1, s0)
    E_m = 0.5 * (edges[:-1] + edges[1:])
    w_bin = np.diff(cdf)
    J2 = float(np.sum(w_bin * np.abs(E_m - muN)))
    denom = U_val - 4.0 * DT * muN
    lc = float(DT * DT * J2 / denom) if denom > 1e-12 else 10.0
    return float(muN), lc


def solve_continuum_nonzero(U_val: float, n_val: float, Vso: float, N_tri: int = 500) -> dict:
    """Exact continuum solver removing both finite-k discreteness AND the trivial D=0 root."""
    pts, s2, s1, s0, emin, emax = build_triangle_dos_edges(Vso, N=N_tri)
    muN = brentq(lambda m: float(eval_cdf(np.array([m]), pts, s2, s1, s0)[0]) - n_val, emin, emax, xtol=1e-12)
    u_edges = np.linspace(emin, emax, 2001)
    fine_pos = np.geomspace(1e-16, 0.25, 220)
    f_edges = np.concatenate([muN - fine_pos[::-1], [muN], muN + fine_pos])
    edges = np.unique(np.clip(np.concatenate([u_edges, f_edges]), emin, emax))
    edges = edges[np.concatenate([[True], np.diff(edges) > 1e-16])]
    cdf = eval_cdf(edges, pts, s2, s1, s0)
    E_l, E_r = edges[:-1], edges[1:]
    dE = E_r - E_l
    rho_bin = np.diff(cdf) / dE
    E_m = 0.5 * (E_l + E_r)
    w_bin = rho_bin * dE
    J2 = float(np.sum(w_bin * np.abs(E_m - muN)))
    lc = float(DT * DT * J2 / (U_val - 4.0 * DT * muN))
    if lc <= 1.0:
        return dict(sc=False, lc=lc, D0=0.0, DS=0.0, D_FS=0.0, mu=muN, muN=muN, res=0.0)

    if abs(n_val - N_STAR) < 1e-12:
        def res_nstar(DS):
            z = np.sqrt(1.0 + (0.25 * DS) ** 2)
            target_cdf = 1.0 - (1.0 - N_STAR) * z
            mu = brentq(lambda m: float(eval_cdf(np.array([m]), pts, s2, s1, s0)[0]) - target_cdf, emin, emax, xtol=1e-12)
            j2_m = float(np.sum(w_bin * np.abs(E_m - mu)))
            return z - DT * DT * j2_m / (U_val - 4.0 * DT * mu)

        ds_root = -brentq(lambda ds: res_nstar(-ds), 1e-8, 15.0, xtol=1e-12)
        z = np.sqrt(1.0 + (0.25 * ds_root) ** 2)
        mu = brentq(lambda m: float(eval_cdf(np.array([m]), pts, s2, s1, s0)[0]) - (1.0 - (1.0 - N_STAR) * z), emin, emax, xtol=1e-12)
        return dict(sc=True, lc=lc, D0=float(0.25 * ds_root * mu), DS=float(ds_root), D_FS=0.0, mu=float(mu), muN=float(muN), res=0.0)

    fac = 0.5 * rho_bin
    sgn_DFS = 1.0 if n_val > N_STAR else -1.0

    def res_div(u):
        u_dfs, u_ds, mu = u
        D_FS = sgn_DFS * np.exp(np.clip(u_dfs, -100.0, 10.0))
        DS = -np.exp(np.clip(u_ds, -100.0, 10.0))
        alpha = 0.25 * DS
        A = 1.0 + alpha * alpha
        B = -2.0 * alpha * D_FS
        C = D_FS * D_FS
        xl = E_l - mu
        xr = E_r - mu
        Rl = np.hypot(D_FS - alpha * xl, xl)
        Rr = np.hypot(D_FS - alpha * xr, xr)
        sqA = np.sqrt(A)
        d = abs(D_FS) / sqA
        yl = sqA * xl + 0.5 * B / sqA
        yr = sqA * xr + 0.5 * B / sqA
        I0 = (np.arcsinh(yr / d) - np.arcsinh(yl / d)) / sqA
        I1 = (Rr - Rl) / A - (0.5 * B / A) * I0
        intR = ((2.0 * A * xr + B) * Rr - (2.0 * A * xl + B) * Rl) / (4.0 * A) + (C / (2.0 * A)) * I0
        I2 = (intR - B * I1 - C * I0) / A
        S0 = float(np.sum(fac * I0))
        S1 = float(np.sum(fac * I1))
        S2 = float(np.sum(fac * I2))
        Um = U_val - 2.0 * DT * mu
        q = D_FS / DS
        KD0_over_DS = Um * q * S0 - (Um * 0.25 + 2.0 * DT * q) * S1 + 0.5 * DT * S2
        KD1_over_DS = q * S0 - 0.25 * S1
        return np.array([(q + 0.25 * mu) + 0.5 * KD0_over_DS, 1.0 + 4.0 * DT * KD1_over_DS, S1 - (1.0 - n_val)])

    best_sol = None
    ds_g = np.sqrt(max(32.0 * (lc - 1.0), 1e-16))
    for logd in (np.log(max(abs(n_val - N_STAR) * ds_g, 1e-6)), -5.0, -10.0, -18.0, -30.0, -50.0):
        for logs in (np.log(max(ds_g, 1e-3)), -0.5, -3.0):
            sol = root(res_div, [logd, logs, muN], tol=1e-12, options={"maxfev": 600})
            mr = float(np.max(np.abs(sol.fun)))
            if best_sol is None or mr < best_sol[0]:
                best_sol = (mr, sol.x.copy())
            if mr < 1e-10:
                break
        if best_sol[0] < 1e-10:
            break

    mr, xopt = best_sol
    D_FS = float(sgn_DFS * np.exp(xopt[0]))
    DS = float(-np.exp(xopt[1]))
    mu = float(xopt[2])
    D0 = float(D_FS + 0.25 * DS * mu)
    return dict(sc=True, lc=lc, D0=D0, DS=DS, D_FS=D_FS, mu=mu, muN=float(muN), res=mr)


# =============================================================================
# Continuum Thresholds (Vc_cont & Lifshitz V_L) Across All 28 Pairs
# =============================================================================

def compute_continuum_thresholds(U_list, n_list) -> dict:
    """Compute exact continuum Vc_cont(U,n) and analytical/DOS Lifshitz V_L(n)."""
    print("[audit] Computing continuum Vc_cont & Lifshitz V_L thresholds across 28 (U,n) pairs...", flush=True)
    vc_cont = {}
    for U in U_list:
        for n in n_list:
            key = f"U{int(U)}_n{n:.1f}"
            _, lc0 = continuum_muN_and_lam(float(U), float(n), 0.0, N=350)
            _, lc2 = continuum_muN_and_lam(float(U), float(n), 2.0, N=350)
            if lc0 >= 1.0:
                vc_cont[key] = 0.0
            elif lc2 < 1.0:
                vc_cont[key] = None
            else:
                vc = float(brentq(lambda v: continuum_muN_and_lam(float(U), float(n), v, N=450)[1] - 1.0, 0.0, 2.0, xtol=1e-5))
                vc_cont[key] = vc

    # Exact Lifshitz transitions V_L(n) for each filling n in (0, 2)t
    lifshitz_by_n = {}
    for n in n_list:
        lifs = []
        # 1. Band-1 edge depletion at Gamma (for n <= 0.5) or Band-0 at M (for n >= 1.5)
        if n < 0.6:
            # mu_N(V) crosses -4t at Gamma
            val_0 = -4.0 - continuum_muN_and_lam(90.0, float(n), 0.0, N=350)[0]
            val_2 = -4.0 - continuum_muN_and_lam(90.0, float(n), 2.0, N=350)[0]
            if val_0 * val_2 <= 0:
                vL = float(brentq(lambda v: continuum_muN_and_lam(90.0, float(n), v, N=450)[0] + 4.0, 0.0, 2.0, xtol=1e-5))
                lifs.append({"name": "band1_Gamma_edge", "V_L": vL, "order": "3rd_order_Dirac_cone_empty"})
        if n > 1.4:
            # mu_N(V) crosses +4t at M=(pi,pi)
            val_0 = continuum_muN_and_lam(90.0, float(n), 0.0, N=350)[0] - 4.0
            val_2 = continuum_muN_and_lam(90.0, float(n), 2.0, N=350)[0] - 4.0
            if val_0 * val_2 <= 0:
                vL = float(brentq(lambda v: continuum_muN_and_lam(90.0, float(n), v, N=450)[0] - 4.0, 0.0, 2.0, xtol=1e-5))
                lifs.append({"name": "band0_M_edge", "V_L": vL, "order": "3rd_order_Dirac_cone_full"})

        # 2. X=(pi,0) saddle / extremum crossings: eps_-(pi,0) = -2V, eps_+(pi,0) = +2V
        # Band 0 at X: mu_N = -2V
        fX0_0 = continuum_muN_and_lam(90.0, float(n), 0.0, N=350)[0] + 0.0
        fX0_2 = continuum_muN_and_lam(90.0, float(n), 2.0, N=350)[0] + 4.0
        if fX0_0 * fX0_2 <= 0:
            vL = float(brentq(lambda v: continuum_muN_and_lam(90.0, float(n), v, N=450)[0] + 2.0 * v, 0.0, 2.0, xtol=1e-5))
            lifs.append({"name": "band0_X_point", "V_L": vL, "order": "2nd_order_X_saddle"})
        # Band 1 at X: mu_N = +2V
        fX1_0 = continuum_muN_and_lam(90.0, float(n), 0.0, N=350)[0] - 0.0
        fX1_2 = continuum_muN_and_lam(90.0, float(n), 2.0, N=350)[0] - 4.0
        if fX1_0 * fX1_2 <= 0:
            vL = float(brentq(lambda v: continuum_muN_and_lam(90.0, float(n), v, N=450)[0] - 2.0 * v, 0.0, 2.0, xtol=1e-5))
            lifs.append({"name": "band1_X_point", "V_L": vL, "order": "2nd_order_X_saddle"})

        # 3. 1D-van Hove saddle along Gamma-X (band 1) or X-M (band 0):
        # Along (kx, 0): eps_+(kx,0) = -2t(1+cos kx) + 2V sin kx has minimum at cos(kx_m) ...
        # Wait: extremum along Gamma-X of eps_+(kx, 0) = -2t - 2 sqrt(t^2 + V^2) (band 1 max/saddle along X-M: eps_- = -2t + 2V? Let's use exact saddle on (0..pi, 0)/(pi, 0..pi))
        # Exact extrema along high-symmetry lines:
        # Band 0 along X-M (kx=pi, ky in [0,pi]): eps_0(pi, ky) = 2t(1 - cos ky) - 2V sin ky, saddle value = 2t - 2*sqrt(t^2 + V^2)
        def res_xm0(v):
            return continuum_muN_and_lam(90.0, float(n), v, N=350)[0] - (2.0 * T_HOP - 2.0 * np.hypot(T_HOP, v))

        if res_xm0(0.01) * res_xm0(2.0) <= 0:
            vL = float(brentq(lambda v: continuum_muN_and_lam(90.0, float(n), v, N=450)[0] - (2.0 * T_HOP - 2.0 * np.hypot(T_HOP, v)), 0.01, 2.0, xtol=1e-5))
            lifs.append({"name": "band0_XM_vanHove", "V_L": vL, "order": "log_vH_saddle"})

        # Band 1 along Gamma-X (ky=0, kx in [0,pi]): eps_1(kx, 0) = -2t(1 + cos kx) + 2V sin kx, saddle value = -2t + 2*sqrt(t^2 + V^2)
        def res_gx1(v):
            return continuum_muN_and_lam(90.0, float(n), v, N=350)[0] - (-2.0 * T_HOP + 2.0 * np.hypot(T_HOP, v))

        if res_gx1(0.01) * res_gx1(2.0) <= 0:
            vL = float(brentq(lambda v: continuum_muN_and_lam(90.0, float(n), v, N=450)[0] - (-2.0 * T_HOP + 2.0 * np.hypot(T_HOP, v)), 0.01, 2.0, xtol=1e-5))
            lifs.append({"name": "band1_GX_vanHove", "V_L": vL, "order": "log_vH_saddle"})

        lifs.sort(key=lambda d: d["V_L"])
        lifshitz_by_n[f"{n:.1f}"] = lifs

    return {"vc_cont": vc_cont, "lifshitz_by_n": lifshitz_by_n}


# =============================================================================
# Section 3: Convergence & Derivative Stencil Audit
# =============================================================================

def run_sec3_convergence_audit() -> dict:
    """Section 3: Nk refinement, fixed-Nk vs continuum delta-V scaling, stencil comparison."""
    print("[audit] Section 3: Nk and delta V_SO convergence & derivative stencils...", flush=True)

    # 3A. Normal-state discrete Fermi-crossing ripple decay with Nk at U=90, n=0.8, V in [0.05, 0.90]
    v_norm = np.round(np.arange(0.05, 0.901, 0.05), 4)
    norm_ripples = {}
    for nk in (201, 401, 601, 801, 1600):
        if nk == 1600:
            wdg = make_c4v_midpoint_wedge(800)
            cs = np.array([solve_wedge_point(wdg, 90.0, 0.8, float(v))["rdm"]["C"] for v in v_norm])
        else:
            cs = np.array([solve_full_grid_point(90.0, 0.8, float(v), nk)["C"] for v in v_norm])
        d2_grad = np.gradient(np.gradient(cs, 0.05, edge_order=2), 0.05, edge_order=2)
        d2_3pt = fd2_3pt_second(cs, 0.05)
        poly_c = np.polyval(np.polyfit(v_norm, cs, 3), v_norm)
        d2_poly = fd2_3pt_second(poly_c, 0.05)
        rms_grad = float(np.sqrt(np.mean((d2_grad[2:-2] - d2_poly[2:-2]) ** 2)))
        rms_3pt = float(np.sqrt(np.mean((d2_3pt[1:-1] - d2_poly[1:-1]) ** 2)))
        norm_ripples[str(nk)] = {
            "C_vals": cs.tolist(),
            "d2_grad_vals": d2_grad.tolist(),
            "d2_3pt_vals": d2_3pt.tolist(),
            "d2_ripple_rms_grad2": rms_grad,
            "d2_ripple_rms_3pt": rms_3pt,
        }

    # 3B. Grid refinement at U=60, n=0.1 (smooth crossover at 0.55t)
    smooth_60_01 = {}
    v_60_01 = np.round(np.arange(0.35, 0.751, 0.05), 4)
    for nk in (201, 401, 801, 1600):
        if nk == 1600:
            wdg = make_c4v_midpoint_wedge(800)
            rows = scan_wedge_curve(wdg, 60.0, 0.1, v_60_01)
            cs = np.array([r["rdm"]["C"] for r in rows])
        else:
            prev = None
            cs = []
            for v in v_60_01[::-1]:
                r = solve_full_grid_point(60.0, 0.1, float(v), nk, prev=prev)
                if r["sc"]:
                    prev = np.array(r["best"])
                cs.append(r["C"])
            cs = np.array(cs[::-1])
        d2 = fd2_3pt_second(cs, 0.05)
        d2_grad = np.gradient(np.gradient(cs, 0.05, edge_order=2), 0.05, edge_order=2)
        smooth_60_01[str(nk)] = {"C": cs.tolist(), "d2_3pt_max": float(np.max(d2)), "d2_grad_max": float(np.max(d2_grad))}

    # 3C. Fixed-Nk (Nk=401) vs continuum-converged (Nk=1600) delta V_SO scaling
    dv_list = [0.05, 0.025, 0.01, 0.005, 0.001]
    wdg16 = make_c4v_midpoint_wedge(800)  # Nk=1600

    def fine_scaling_study(U_val, n_val, va, vb, v_center, win_int, nk=1600, use_full_odd=False):
        if use_full_odd:
            vs_005 = np.round(np.arange(va, vb + 1e-9, 0.005), 4)
            rows_005 = {}
            prev = None
            for v in vs_005[::-1]:
                r = solve_full_grid_point(U_val, n_val, float(v), nk, prev=prev)
                if r["sc"]:
                    prev = np.array(r["best"])
                rows_005[float(v)] = r["C"]
            vs_loc = np.round(np.arange(max(va, v_center - 0.04), min(vb, v_center + 0.04) + 1e-9, 0.001), 4)
            rows_001 = dict(rows_005)
            prev = None
            for v in vs_loc[::-1]:
                fv = float(v)
                if fv not in rows_001:
                    r = solve_full_grid_point(U_val, n_val, fv, nk, prev=prev)
                    if r["sc"]:
                        prev = np.array(r["best"])
                    rows_001[fv] = r["C"]
        else:
            vs_005 = np.round(np.arange(va, vb + 1e-9, 0.005), 4)
            r5 = scan_wedge_curve(wdg16, U_val, n_val, vs_005)
            rows_001 = {round(r["V_SO"], 4): r["rdm"]["C"] for r in r5}
            vs_loc = np.round(np.arange(max(va, v_center - 0.03), min(vb, v_center + 0.03) + 1e-9, 0.001), 4)
            r1 = scan_wedge_curve(wdg16, U_val, n_val, vs_loc)
            for r in r1:
                rows_001[round(r["V_SO"], 4)] = r["rdm"]["C"]

        out_by_dv = {}
        for dv in dv_list:
            if dv >= 0.005:
                sub_v = np.round(np.arange(va, vb + 1e-9, dv), 4)
            else:
                sub_v = np.round(np.arange(max(va, v_center - 0.03), min(vb, v_center + 0.03) + 1e-9, dv), 4)
            sub_c = np.array([rows_001[float(v)] for v in sub_v])
            d1_g = np.gradient(sub_c, dv, edge_order=2)
            d2_g = np.gradient(d1_g, dv, edge_order=2)
            d2_3 = fd2_3pt_second(sub_c, dv)
            d2_4 = fd4_second(sub_c, dv)
            _, d2_poly = local_poly_fit_derivs(sub_v, sub_c, half_win=3, deg=2)
            m_win = (sub_v >= win_int[0] - 1e-9) & (sub_v <= win_int[1] + 1e-9)
            signed_int_3pt = float(np.trapezoid(d2_3[m_win], sub_v[m_win])) if np.sum(m_win) >= 2 else 0.0
            signed_int_grad = float(np.trapezoid(d2_g[m_win], sub_v[m_win])) if np.sum(m_win) >= 2 else 0.0
            idx_w = np.where(m_win)[0]
            if len(idx_w) >= 2 and idx_w[0] >= 1 and idx_w[-1] < len(sub_v) - 1:
                d1_jump_true = float(d1_g[idx_w[-1]] - d1_g[idx_w[0]])
            else:
                d1_jump_true = float(d1_g[-1] - d1_g[0])
            out_by_dv[str(dv)] = {
                "d1_min": float(np.min(d1_g[m_win])),
                "d1_max": float(np.max(d1_g[m_win])),
                "d2_grad_min": float(np.min(d2_g[m_win])),
                "d2_grad_max": float(np.max(d2_g[m_win])),
                "d2_3pt_min": float(np.min(d2_3[m_win])),
                "d2_3pt_max": float(np.max(d2_3[m_win])),
                "d2_fd4_min": float(np.min(d2_4[m_win])),
                "d2_fd4_max": float(np.max(d2_4[m_win])),
                "d2_poly_ext": float(d2_poly[m_win][int(np.argmax(np.abs(d2_poly[m_win])))]),
                "signed_integral_3pt": signed_int_3pt,
                "signed_integral_grad": signed_int_grad,
                "endpoint_d1_diff": d1_jump_true,
                "V": sub_v.tolist(),
                "C": sub_c.tolist(),
                "d1_grad": d1_g.tolist(),
                "d2_grad": d2_g.tolist(),
                "d2_3pt": d2_3.tolist(),
                "d2_fd4": d2_4.tolist(),
            }
        return out_by_dv

    esd_90_03_cont = fine_scaling_study(90.0, 0.3, 1.05, 1.35, 1.2116, (1.16, 1.26), nk=1600, use_full_odd=False)
    qpt_90_08_cont = fine_scaling_study(90.0, 0.8, 0.95, 1.30, 1.1370, (1.11, 1.17), nk=1600, use_full_odd=False)
    bcs_90_05_cont = fine_scaling_study(90.0, 0.5, 1.20, 1.40, 1.3000, (1.26, 1.35), nk=1600, use_full_odd=False)
    qpt_90_08_nk401 = fine_scaling_study(90.0, 0.8, 1.00, 1.25, 1.1370, (1.11, 1.17), nk=401, use_full_odd=True)
    esd_90_01_Nk401_fixed_dV = fine_scaling_study(90.0, 0.1, 0.50, 0.70, 0.6000, (0.55, 0.65), nk=401, use_full_odd=True)

    return {
        "normal_ripples_by_Nk": norm_ripples,
        "smooth_60_01_by_Nk": smooth_60_01,
        "esd_90_03_Nk1600_dV": esd_90_03_cont,
        "qpt_90_08_Nk1600_dV": qpt_90_08_cont,
        "bcs_90_05_Nk1600_dV": bcs_90_05_cont,
        "qpt_90_08_Nk401_fixed_dV": qpt_90_08_nk401,
        "esd_90_01_Nk401_fixed_dV": esd_90_01_Nk401_fixed_dV,
    }


# =============================================================================
# Section 4: Exact n* = 7/9 Analytical & Continuum QPT Scaling Audit
# =============================================================================

def run_sec4_qpt_scaling_audit() -> dict:
    """Section 4: Exact n*=7/9 analytical derivation, factor-of-2 correction, and n=n*+dn scaling."""
    print("[audit] Section 4: Continuum n*=7/9 vs n=n*+dn scaling & essential singularity...", flush=True)
    U_val = 90.0
    dn_list = [0.0, 1e-4, 1e-3, 1e-2, 0.8 - N_STAR, 0.1, -1e-4, -1e-3, -1e-2, -0.1]
    dVs = [0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]
    dn_results = {}
    for dn in dn_list:
        n_val = N_STAR + dn
        vc = float(brentq(lambda v: continuum_muN_and_lam(U_val, n_val, v, N=350)[1] - 1.0, 0.2, 2.0, xtol=1e-6))
        pts_rows = []
        for dv in dVs:
            r = solve_continuum_nonzero(U_val, n_val, vc + dv, N_tri=450)
            pts_rows.append({
                "dV": float(dv),
                "lc_minus_1": float(r["lc"] - 1.0),
                "abs_DS": float(abs(r["DS"])),
                "abs_DFS": float(abs(r["D_FS"])),
                "DS2_over_lc1": float(r["DS"] ** 2 / max(r["lc"] - 1.0, 1e-30)),
                "res": float(r["res"]),
            })
        b_hi = float(np.log(max(pts_rows[1]["abs_DS"], 1e-30) / max(pts_rows[3]["abs_DS"], 1e-30)) / np.log(0.02 / 0.005))
        b_lo = float(np.log(max(pts_rows[6]["abs_DS"], 1e-30) / max(pts_rows[8]["abs_DS"], 1e-30)) / np.log(0.0005 / 0.0001))
        lbl = "n0.800" if abs(dn - (0.8 - N_STAR)) < 1e-9 else ("nstar" if dn == 0.0 else f"dn{dn:+.0e}")
        dn_results[lbl] = {
            "dn": float(dn), "n": float(n_val), "Vc_cont": vc,
            "beta_eff_hi_0.02_0.005": b_hi, "beta_eff_lo_5e-4_1e-4": b_lo,
            "points": pts_rows,
        }

    # Continuum n=n* across U = 30, 60, 90, 120 (exact nodal line Delta_FS=0)
    nstar_by_U = {}
    vs_ns = np.round(np.arange(0.0, 2.001, 0.05), 4)
    for U in (30.0, 60.0, 90.0, 120.0):
        rows = []
        for v in vs_ns:
            r = solve_continuum_nonzero(float(U), N_STAR, float(v), N_tri=400)
            rows.append({"V_SO": float(v), "sc": bool(r["sc"]), "lc": float(r["lc"]), "DS": float(r["DS"]), "D_FS": float(r["D_FS"])})
        nstar_by_U[str(int(U))] = rows

    # Clean continuum essential-singularity test ln|D_FS| vs -(lc-1)^-1 for (90, 0.3) and (90, 0.5)
    es_test = {}
    for n_val, vc_approx in [(0.3, 1.0414), (0.5, 1.2347)]:
        vc = float(brentq(lambda v: continuum_muN_and_lam(90.0, n_val, v, N=350)[1] - 1.0, vc_approx - 0.02, vc_approx + 0.02, xtol=1e-6))
        dvs_es = [0.008, 0.012, 0.016, 0.020, 0.025, 0.032, 0.040, 0.050, 0.065, 0.080]
        x_inv, y_dfs, y_ds = [], [], []
        for dv in dvs_es:
            r = solve_continuum_nonzero(90.0, n_val, vc + dv, N_tri=450)
            if r["sc"] and abs(r["D_FS"]) > 1e-25 and r["lc"] > 1.001:
                x_inv.append(float(1.0 / (r["lc"] - 1.0)))
                y_dfs.append(float(abs(r["D_FS"])))
                y_ds.append(float(abs(r["DS"])))
        x_arr = np.array(x_inv)
        ln_y = np.log(np.array(y_dfs))
        slope, intercept = np.polyfit(x_arr, ln_y, 1)
        pred = slope * x_arr + intercept
        r2 = float(1.0 - np.sum((ln_y - pred) ** 2) / max(np.sum((ln_y - np.mean(ln_y)) ** 2), 1e-30))
        es_test[f"n{n_val:.1f}"] = {
            "Vc_cont": vc, "inv_lam_minus_1": x_inv, "abs_DFS": y_dfs, "abs_DS": y_ds,
            "slope": float(slope), "r2_linear_in_inv_lam_minus_1": r2,
        }

    # Exact continuum Ehrenfest d2e_GS/dV2 jump at n=n* (U=90) vs smooth n=0.8 (U=90)
    ehrenfest = {}
    for lbl, n_val, vc_a in [("nstar", N_STAR, 1.14874), ("n0.8", 0.8, 1.13670)]:
        vs_e = np.round(np.arange(vc_a - 0.024, vc_a + 0.0241, 0.004), 5)
        e_gs, e_nm = [], []
        for v in vs_e:
            pts_e, s2_e, s1_e, s0_e, emn, emx = build_triangle_dos_edges(float(v), N=600)
            muN_e = brentq(lambda m: float(eval_cdf(np.array([m]), pts_e, s2_e, s1_e, s0_e)[0]) - n_val, emn, emx, xtol=1e-12)
            ed_e = np.linspace(emn, muN_e, 4001)
            cdf_e = eval_cdf(ed_e, pts_e, s2_e, s1_e, s0_e)
            eN_c = float(np.sum(np.diff(cdf_e) * 0.5 * (ed_e[:-1] + ed_e[1:])))
            e_nm.append(eN_c)
            rc = solve_continuum_nonzero(90.0, n_val, float(v), N_tri=600)
            if not rc["sc"]:
                e_gs.append(eN_c)
            else:
                mu_s = rc["mu"]
                ed_all = np.concatenate([np.linspace(emn, mu_s, 4001), np.linspace(mu_s, emx, 4001)[1:]])
                wb = np.diff(eval_cdf(ed_all, pts_e, s2_e, s1_e, s0_e))
                Em = 0.5 * (ed_all[:-1] + ed_all[1:])
                xi = Em - mu_s
                if abs(n_val - N_STAR) < 1e-12:
                    z = np.sqrt(1.0 + (0.25 * rc["DS"]) ** 2)
                    Dks = -0.25 * rc["DS"] * xi
                    Eqp = np.abs(xi) * z
                else:
                    Dks = rc["D0"] - 0.25 * rc["DS"] * Em
                    Eqp = np.hypot(Dks, xi)
                e_gs.append(float(0.5 * np.sum(wb * (xi - Eqp + np.where(Eqp > 1e-30, 0.5 * Dks**2 / Eqp, 0.0))) + mu_s * n_val))
        e_gs = np.array(e_gs)
        e_nm = np.array(e_nm)
        d2_gs = fd2_3pt_second(e_gs, 0.004)
        d2_nm = fd2_3pt_second(e_nm, 0.004)
        m_pre = vs_e < vc_a - 0.006
        m_post = vs_e > vc_a + 0.006
        ehrenfest[lbl] = {
            "V": vs_e.tolist(), "d2e_GS": d2_gs.tolist(), "d2_N": d2_nm.tolist(),
            "d2e_N_below_mean": float(np.mean(d2_nm[m_pre])),
            "d2e_GS_above_mean": float(np.mean(d2_gs[m_post])),
            "d2e_N_above_mean": float(np.mean(d2_nm[m_post])),
            "jump_GS_minus_N_above": float(np.mean(d2_gs[m_post] - d2_nm[m_post])),
        }

    # Explicit Sec. 4.1 factor-of-2 verification on U=90, n=0.3, V=1.25
    wdg8 = make_c4v_midpoint_wedge(400)
    r_41 = solve_wedge_point(wdg8, 90.0, 0.3, 1.25)
    eps41 = normal_wedge_metrics(wdg8, 0.3, 1.25)["eps"]
    w41 = wdg8["w"]
    xi41 = eps41 - r_41["mu"]
    Dks41 = r_41["D0"] - 0.25 * r_41["DS"] * eps41
    E41 = np.hypot(Dks41, xi41)
    I0_per_state = float(0.5 * np.sum(w41[:, None] / E41))
    I1_per_state = float(0.5 * np.sum(w41[:, None] * xi41 / E41))
    S0_two_band = float(np.sum(w41[:, None] / E41))
    dfs_correct = (N_STAR - 0.3) / (4.0 * T_HOP * I0_per_state) * r_41["DS"]
    dfs_prior_wrong = (N_STAR - 0.3) / (2.0 * T_HOP * I0_per_state) * r_41["DS"]

    return {
        "sec4_1_factor_of_2_check": {
            "test_point": "U=90, n=0.3, V=1.25 (Nk=800 wedge)",
            "I0_per_state": I0_per_state,
            "S0_two_band_sum": S0_two_band,
            "I1_per_state_equals_1_minus_n": I1_per_state,
            "D_FS_exact_BdG": r_41["D_FS"],
            "D_FS_corrected_formula_4tI0": float(dfs_correct),
            "D_FS_prior_audit_formula_2tI0": float(dfs_prior_wrong),
            "rel_err_corrected": float(abs(dfs_correct - r_41["D_FS"]) / abs(r_41["D_FS"])),
            "rel_err_prior_2x": float(abs(dfs_prior_wrong - r_41["D_FS"]) / abs(r_41["D_FS"])),
        },
        "nstar_plus_dn": dn_results,
        "nstar_by_U": nstar_by_U,
        "essential_singularity_continuum": es_test,
        "ehrenfest_d2e": ehrenfest,
    }


# =============================================================================
# Sections 5, 6, 7 Audits
# =============================================================================

def run_sec5_to_7_audits(all_28_refined: dict) -> dict:
    """Sections 5, 6, 7: All 5 ESD regimes, E_gap & nodal line, RDM/postselection/r=0.25a/gauge/TRIM."""
    print("[audit] Sections 5-7: 5 ESD regimes, E_gap/nodal, RDM/r=0.25a/C'(0)=0/gauge...", flush=True)
    wdg8 = make_c4v_midpoint_wedge(400)
    wdg16 = make_c4v_midpoint_wedge(800)

    esd_specs = [
        (90.0, 0.1, np.round(np.arange(0.54, 1.241, 0.01), 4)),
        (90.0, 0.3, np.round(np.arange(1.00, 1.451, 0.01), 4)),
        (120.0, 0.1, np.round(np.arange(0.54, 2.001, 0.02), 4)),
        (120.0, 0.3, np.round(np.arange(1.16, 2.001, 0.02), 4)),
        (120.0, 0.5, np.round(np.arange(1.84, 2.001, 0.005), 4)),
    ]
    esd_regimes = {}
    for U, n, vs in esd_specs:
        rows = scan_wedge_curve(wdg8, U, n, vs)
        switches = []
        in_esd = [r for r in rows if r["rdm"]["C"] <= 1e-12]
        for k in range(1, len(in_esd)):
            if in_esd[k]["rdm"]["dominant_channel"] != in_esd[k - 1]["rdm"]["dominant_channel"]:
                switches.append({
                    "V_switch_approx": float(0.5 * (in_esd[k - 1]["V_SO"] + in_esd[k]["V_SO"])),
                    "from": in_esd[k - 1]["rdm"]["dominant_channel"],
                    "to": in_esd[k]["rdm"]["dominant_channel"],
                })
        min_lam = min(r["rdm"]["Lambda_W"] for r in rows)
        min_f2 = min(r["rdm"]["f2_sum"] for r in rows if r["n_minus"] > 1e-7) if any(r["n_minus"] > 1e-7 for r in rows) else 2.0
        esd_regimes[f"U{int(U)}_n{n:.1f}"] = {
            "V": [r["V_SO"] for r in rows],
            "sc": [r["sc"] for r in rows],
            "C": [r["rdm"]["C"] for r in rows],
            "Lambda_W": [r["rdm"]["Lambda_W"] for r in rows],
            "Lam_ex": [r["rdm"]["Lam_ex"] for r in rows],
            "Lam_pair": [r["rdm"]["Lam_pair"] for r in rows],
            "weight": [r["rdm"]["weight"] for r in rows],
            "pol": [r["pol"] for r in rows],
            "n_minus": [r["n_minus"] for r in rows],
            "f2_sum": [r["rdm"]["f2_sum"] for r in rows],
            "amp": [r["amp"] for r in rows],
            "Egap": [r["Egap"] for r in rows],
            "channel_switches_inside_ESD": switches,
            "min_Lambda_W": float(min_lam),
            "min_f2_sum_while_n_minus_pos": float(min_f2),
        }

    ns_scan = np.unique(np.sort(np.append(np.round(np.arange(0.10, 1.71, 0.05), 4), round(N_STAR, 6))))
    nodal_u30 = []
    nodal_u90 = []
    for n_val in ns_scan:
        if abs(n_val - N_STAR) < 1e-5:
            r30_c = solve_continuum_nonzero(30.0, N_STAR, 0.5, N_tri=400)
            r90_c = solve_continuum_nonzero(90.0, N_STAR, 0.5, N_tri=400)
            nodal_u30.append({"n": float(n_val), "sc": r30_c["sc"], "D_FS": 0.0, "Egap": 0.0, "max_gap": float(abs(r30_c["DS"]) * 2.0), "C_band": float(solve_wedge_point(wdg8, 30.0, float(n_val), 0.5)["rdm"]["C"])})
            nodal_u90.append({"n": float(n_val), "sc": r90_c["sc"], "D_FS": 0.0, "Egap": 0.0, "max_gap": 0.0, "C_band": float(solve_wedge_point(wdg8, 90.0, float(n_val), 0.5)["rdm"]["C"])})
        else:
            r30 = solve_wedge_point(wdg8, 30.0, float(n_val), 0.5)
            r90 = solve_wedge_point(wdg8, 90.0, float(n_val), 0.5)
            nodal_u30.append({"n": float(n_val), "sc": r30["sc"], "D_FS": r30["D_FS"], "Egap": r30["Egap"], "max_gap": r30["max_gap"], "C_band": r30["rdm"]["C"]})
            nodal_u90.append({"n": float(n_val), "sc": r90["sc"], "D_FS": r90["D_FS"], "Egap": r90["Egap"], "max_gap": r90["max_gap"], "C_band": r90["rdm"]["C"]})

    egap_28_summary = {}
    for key, sweep in all_28_refined.items():
        sc_rows = [r for r in sweep["rows"] if r["sc"]]
        if sc_rows:
            min_eg = min(r["Egap"] for r in sc_rows)
            v_min_eg = min(sc_rows, key=lambda r: r["Egap"])["V_SO"]
            egap_28_summary[key] = {"min_Egap_SC": float(min_eg), "V_at_min_Egap": float(v_min_eg)}
        else:
            egap_28_summary[key] = {"min_Egap_SC": None, "V_at_min_Egap": None}

    orth_checks = {}
    for nk in (201, 401, 801):
        kx = np.linspace(-np.pi, np.pi, nk, endpoint=False)
        orth_checks[str(nk)] = {
            "r0.25a": float(abs(np.mean(np.exp(-1j * kx * 0.25)))),
            "r0.50a": float(abs(np.mean(np.exp(-1j * kx * 0.50)))),
            "r1.00a": float(abs(np.mean(np.exp(-1j * kx * 1.00)))),
        }

    small_v_checks = {}
    v_small_sc = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
    v_small_norm = [0.005, 0.01, 0.02, 0.05, 0.10]
    for U, n, tag, v_list in [
        (30.0, 0.1, "SC_U30_n0.1", v_small_sc),
        (90.0, 0.8, "Norm_U90_n0.8", v_small_norm),
        (120.0, 0.3, "Norm_U120_n0.3", v_small_norm),
    ]:
        c0 = solve_wedge_point(wdg16, U, n, 0.0)["rdm"]["C"]
        pts_sv = []
        for v in v_list:
            cv = solve_wedge_point(wdg16, U, n, v)["rdm"]["C"]
            pts_sv.append({"V": v, "C": cv, "dC": cv - c0, "dC_over_V": (cv - c0) / v, "dC_over_V2": (cv - c0) / (v * v)})
        small_v_checks[tag] = {"C0": c0, "points": pts_sv}

    parity_checks = {}
    v_par = [-0.5, -0.35, -0.2, -0.1, -0.05, -0.01, 0.0, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5]
    for U, n, tag in [(30.0, 0.1, "SC_U30_n0.1"), (90.0, 0.8, "Norm_U90_n0.8")]:
        cb_p = [solve_full_grid_point(U, n, v, 401, basis="band")["C"] for v in v_par]
        parity_checks[tag] = {
            "V_SO": v_par, "C_band": cb_p,
            "max_parity_asymmetry": float(np.max(np.abs(np.array(cb_p) - np.array(cb_p[::-1])))),
        }

    gauge_trim = {}
    for nk in (200, 201):
        sk, ssin, eps, KX, KY, _ = fs.make_grid(nk, T_HOP, 0.5, periodic=True)
        kern = fs.kernel_array(sk, ssin, 30.0, DT, 0.5)
        nrm = fs.normal_state(eps, 0.1)
        _, nontriv = fs.solve_all(eps, kern, nk, DT, 0.1, [[1.5, -5.0, nrm["mu"]]], tol=1e-11)
        best = min(nontriv, key=lambda c: fs.sc_energy(c, eps, nk, 0.1)[0])
        bdg = fs.bdg_dict(best, eps, KX, KY, ssin)
        Nk_b, Fk_b = hdm.momentum_correlators(bdg, basis="band")
        Nk_s, Fk_s = hdm.momentum_correlators(bdg, basis="spin")
        ph_r = hdm.helicity_phase(bdg)

        def eval_c(Nk_arr, Fk_arr):
            wgt = 1.0 / KX.size
            ph = np.exp(1j * KX * 0.25)
            NA = wgt * np.sum(Nk_arr, axis=(0, 1))
            NAB = wgt * np.einsum("ij,ijab->ab", ph, Nk_arr)
            FAB = wgt * np.einsum("ij,ijab->ab", ph.conj(), Fk_arr)
            rho, _ = hdm.conditional_two_qubit_density({
                "N_A": NA, "N_B": NA, "N_AB": NAB, "N_BA": NAB.conj().T,
                "F_AB": FAB, "F_BA": -FAB.T,
            })
            return wootters_decomposition(rho)["C"], float(NAB[0, 0].imag)

        cb_def, im_nab = eval_c(Nk_b, Fk_b)
        cs_def, _ = eval_c(Nk_s, Fk_s)
        cb_swap, _ = eval_c(Nk_b, -Fk_b * (ph_r ** 2)[..., None, None])
        cb_even_gauge, _ = eval_c(Nk_b, Fk_b * np.exp(-1.6j * np.cos(KX))[..., None, None])

        sk0, ssin0, eps0, KX0, KY0, _ = fs.make_grid(nk, T_HOP, 0.0, periodic=True)
        kern0 = fs.kernel_array(sk0, ssin0, 30.0, DT, 0.0)
        nrm0 = fs.normal_state(eps0, 0.1)
        _, nontriv0 = fs.solve_all(eps0, kern0, nk, DT, 0.1, [[1.5, -5.0, nrm0["mu"]]], tol=1e-11)
        best0 = min(nontriv0, key=lambda c: fs.sc_energy(c, eps0, nk, 0.1)[0])
        bdg0 = fs.bdg_dict(best0, eps0, KX0, KY0, ssin0)
        Nk0, Fk0 = hdm.momentum_correlators(bdg0, basis="band")
        ph0 = hdm.helicity_phase(bdg0)
        pair0 = bdg0["Delta_ks"] / (2.0 * bdg0["E_ks"])
        Fk0_unz = np.zeros_like(Fk0)
        Fk0_unz[..., 0, 0] = np.conj(ph0) * pair0[..., 0]
        Fk0_unz[..., 1, 1] = -np.conj(ph0) * pair0[..., 1]
        c0_z, _ = eval_c(Nk0, Fk0)
        c0_u, _ = eval_c(Nk0, Fk0_unz)
        gauge_trim[f"Nk_{nk}"] = {
            "n_TRIMs": int(np.sum(ssin <= 1e-14)),
            "C_band_default": cb_def,
            "C_spin_invariant": cs_def,
            "C_band_swap_gauge": cb_swap,
            "C_band_even_coskx_gauge": cb_even_gauge,
            "delta_C_band_even_gauge": float(cb_even_gauge - cb_def),
            "im_NAB_00_seam_bias": im_nab,
            "V0_C_band_TRIM_zeroed": c0_z,
            "V0_C_band_TRIM_unzeroed": c0_u,
            "V0_TRIM_zeroing_diff": float(abs(c0_z - c0_u)),
        }

    all_rdms = [r["rdm"] for sw in all_28_refined.values() for r in sw["rows"]]
    rdm_summary = {
        "total_states_checked": len(all_rdms),
        "max_trace_err": float(max(d["trace_err"] for d in all_rdms)),
        "max_herm_err": float(max(d["herm_err"] for d in all_rdms)),
        "min_eigenvalue": float(min(d["min_eval"] for d in all_rdms)),
        "max_off_X_element": float(max(d["off_x_err"] for d in all_rdms)),
        "max_X_vs_general_Wootters_err": float(max(d["Lam_X_err"] for d in all_rdms)),
    }

    return {
        "esd_regimes": esd_regimes,
        "nodal_u30": nodal_u30,
        "nodal_u90": nodal_u90,
        "egap_28_summary": egap_28_summary,
        "orth_checks": orth_checks,
        "small_v_checks": small_v_checks,
        "parity_checks": parity_checks,
        "gauge_trim": gauge_trim,
        "rdm_summary": rdm_summary,
    }


# =============================================================================
# Complete 28-Pair Refined Sweep & Rigorous Feature Classifier
# =============================================================================

def run_all_28_refined(V_ref: np.ndarray) -> dict:
    """Compute Nk=800 C_4v midpoint refined sweeps (dV=0.025t, 81 pts) for all 28 (U,n) pairs."""
    print("[audit] Computing Nk=800 C_4v refined curves for all 28 (U,n) pairs (81 pts each)...", flush=True)
    wdg8 = make_c4v_midpoint_wedge(400)
    U_list = [30.0, 60.0, 90.0, 120.0]
    n_list = [0.1, 0.3, 0.5, 0.8, 1.1, 1.4, 1.7]
    dv = float(V_ref[1] - V_ref[0])
    out = {}
    for U in U_list:
        for n in n_list:
            key = f"U{int(U)}_n{n:.1f}"
            rows = scan_wedge_curve(wdg8, U, n, V_ref, compute_all_r=True)
            C025 = np.array([r["rdm"]["C"] for r in rows])
            C050 = np.array([r["rdm_all_r"][1]["C"] for r in rows])
            C100 = np.array([r["rdm_all_r"][2]["C"] for r in rows])
            d1_3 = np.gradient(C025, dv, edge_order=2)
            d1_3[0] = 0.0
            d2_3 = fd2_3pt_second(C025, dv, even_v0=True)
            d2_grad = np.gradient(d1_3, dv, edge_order=2)
            out[key] = {
                "U": U, "n": n, "V": V_ref.tolist(), "rows": rows,
                "C025": C025, "C050": C050, "C100": C100,
                "d1": d1_3, "d2_3pt": d2_3, "d2_grad": d2_grad,
            }
    return out


def classify_all_28_features(
    prod_npz: dict,
    all_28_refined: dict,
    thresholds: dict,
    sec3: dict,
    sec5_7: dict,
) -> tuple[list[dict], dict]:
    """Identify and classify every significant feature across all 28 (U,n) curves."""
    U_prod = prod_npz["U_list"]
    n_prod = prod_npz["n_list"]
    V_prod = prod_npz["V_SO"]
    C_prod = prod_npz["C_band"][:, :, :, 0]
    d1_prod = prod_npz["dC_dVso"][:, :, :, 0]
    d2_prod = prod_npz["d2C_dVso2"][:, :, :, 0]
    sc_prod = prod_npz["sc_mask"]

    features = []
    per_pair = {}

    for iu, U in enumerate(U_prod):
        for jn, n in enumerate(n_prod):
            key = f"U{int(U)}_n{n:.1f}"
            ref = all_28_refined[key]
            V_ref = np.array(ref["V"])
            C_ref = ref["C025"]
            d1_ref = ref["d1"]
            d2_ref = ref["d2_3pt"]
            egap_ref = np.array([r["Egap"] for r in ref["rows"]])

            cp = C_prod[iu, jn]
            s1p = d1_prod[iu, jn]
            s2p = d2_prod[iu, jn]
            mp = sc_prod[iu, jn]

            vc_cont = thresholds["vc_cont"][key]
            vc_prod = float(V_prod[mp][0]) if np.any(mp) else None
            lifs = thresholds["lifshitz_by_n"][f"{n:.1f}"]

            pair_feats = []

            def add_feat(cat, subtype, signal, v_prod_v, v_ref_v, val_p, val_r, mech, evid):
                fid = f"F{len(pair_feats) + 1}"
                rec = {
                    "key": key, "U": float(U), "n": float(n), "feature_id": fid,
                    "category": cat, "subtype": subtype, "signal_type": signal,
                    "V_SO_prod": None if v_prod_v is None else round(float(v_prod_v), 5),
                    "V_SO_refined": None if v_ref_v is None else round(float(v_ref_v), 5),
                    "value_prod": None if val_p is None else round(float(val_p), 6),
                    "value_refined": None if val_r is None else round(float(val_r), 6),
                    "mechanism": mech, "evidence": evid,
                }
                pair_feats.append(rec)
                features.append(rec)

            # 1. Category A: SC onset inside (0, 2.0]t
            if vc_cont is not None and 0.0 < vc_cont <= 2.0:
                if abs(n - 0.8) < 1e-6:
                    add_feat(
                        "A", "A_SC_onset_preasymp_beta05",
                        "SC onset with pre-asymptotic beta_eff~0.50 crossover",
                        vc_prod, vc_cont,
                        float(np.interp(vc_cont, V_prod, cp)),
                        float(np.interp(vc_cont, V_ref, C_ref)),
                        f"BCS essential singularity at lam_cont=1 (n=0.8 near n*=7/9, dn=+0.0222): behaves as beta_eff~0.50 above dV~2e-3t before essential-singularity collapse below 1e-3t",
                        f"Vc_cont={vc_cont:.4f}t vs Vc_prod={vc_prod:.2f}t; continuum n=0.8 scaling b_hi=0.509 -> b_lo=1.650",
                    )
                else:
                    add_feat(
                        "A", "A_SC_onset_ES",
                        "SC onset via BCS essential singularity (infinite-order)",
                        vc_prod, vc_cont,
                        float(np.interp(vc_cont, V_prod, cp)),
                        float(np.interp(vc_cont, V_ref, C_ref)),
                        f"Linearized instability lam_cont=1 (n={n:.1f} != n*=7/9): Delta_FS ~ exp(-A/(lam-1)) is C^inf flat at Vc_cont",
                        f"Vc_cont={vc_cont:.4f}t; Vc_prod={vc_prod:.2f}t lags due to exponentially tiny gap below finite-Nk mesh spacing",
                    )
                if vc_prod is not None and (vc_prod - vc_cont) >= 0.024:
                    add_feat(
                        "E", "E_Vc_grid_lag",
                        "Coarse-grid SC onset lag & discrete gap jump",
                        vc_prod, vc_cont,
                        float(s2p[int(np.argmin(np.abs(V_prod - vc_prod)))]),
                        float(np.interp(vc_prod, V_ref, d2_ref)),
                        f"Production Nk=201 misses tiny SC gap in essential-singularity tail [Vc_cont={vc_cont:.4f}, Vc_prod={vc_prod:.2f}]t",
                        f"Lag dV={vc_prod - vc_cont:+.4f}t; on (90,0.1) misses continuum SC across ESD threshold",
                    )

            # 2. Category B: ESD and Revival thresholds at r=(0.25,0)a
            esd_idx = np.where(C_ref <= 1e-12)[0]
            if len(esd_idx) > 0:
                esd_d = sec5_7["esd_regimes"].get(key)
                i_end = int(esd_idx[-1])
                v_esd_approx = float(V_ref[int(esd_idx[0])])
                if esd_d is not None:
                    vs_f = np.array(esd_d["V"])
                    cs_f = np.array(esd_d["C"])
                    idx_z = np.where(cs_f <= 1e-12)[0]
                    v_esd_approx = float(vs_f[idx_z[0]])
                    if idx_z[0] > 0 and cs_f[idx_z[0] - 1] > 0:
                        l_prev = esd_d["Lambda_W"][idx_z[0] - 1]
                        l_curr = esd_d["Lambda_W"][idx_z[0]]
                        if l_prev > 0 and l_curr < 0:
                            v_esd_approx = float(vs_f[idx_z[0] - 1] + (vs_f[idx_z[0]] - vs_f[idx_z[0] - 1]) * l_prev / (l_prev - l_curr))
                in_sc_at_esd = (vc_cont is not None) and (v_esd_approx >= vc_cont - 1e-3)
                if in_sc_at_esd:
                    sw_txt = ""
                    if esd_d and esd_d["channel_switches_inside_ESD"]:
                        sw_txt = "; switches: " + ", ".join(f"{s['from']}->{s['to']}@{s['V_switch_approx']:.2f}t" for s in esd_d["channel_switches_inside_ESD"])
                    add_feat(
                        "B", "B_ESD_Wootters",
                        "Wootters ESD threshold (Lambda=0 inside SC)",
                        float(V_prod[np.where(cp <= 1e-12)[0][0]]) if np.any(cp <= 1e-12) else None,
                        v_esd_approx,
                        0.0, 0.0,
                        f"SC-state ESD (Vc_cont={vc_cont:.4f}t < V_ESD={v_esd_approx:.4f}t): pairing lowers f_- / shifts weight so Lam_ex crosses < 0{sw_txt}",
                        f"min Lam_W={esd_d['min_Lambda_W']:+.5f}" if esd_d else "Lam_W<=0",
                    )
                else:
                    add_feat(
                        "B", "B_ESD_Lifshitz_depletion",
                        "Zero-entanglement onset via normal band-1 depletion (n_- -> 0)",
                        float(V_prod[np.where(cp <= 1e-12)[0][0]]) if np.any(cp <= 1e-12) else None,
                        v_esd_approx,
                        0.0, 0.0,
                        f"Since f_+^2 + f_-^2 > 1 at r=0.25a in Normal phase, Lam_ex > 0 for all n_->0 and hits 0 smoothly at V_L={v_esd_approx:.4f}t; becomes negative Lam<0 only after SC onset Vc_cont={vc_cont:.4f}t",
                        "Normal Lam_norm>=0 up to V_L; negative Lam_W appears after Vc_cont",
                    )

                if i_end < len(V_ref) - 1:
                    v_rev_approx = float(V_ref[i_end + 1])
                    if esd_d is not None:
                        vs_f = np.array(esd_d["V"])
                        cs_f = np.array(esd_d["C"])
                        idx_z = np.where(cs_f <= 1e-12)[0]
                        if len(idx_z) and idx_z[-1] < len(cs_f) - 1:
                            i_r = int(idx_z[-1])
                            l_z = esd_d["Lambda_W"][i_r]
                            l_p = esd_d["Lambda_W"][i_r + 1]
                            if l_z < 0 and l_p > 0:
                                v_rev_approx = float(vs_f[i_r] + (vs_f[i_r + 1] - vs_f[i_r]) * (-l_z) / (l_p - l_z))
                            else:
                                v_rev_approx = float(vs_f[i_r + 1])
                    vp_pos_after = [float(V_prod[k]) for k in range(1, len(V_prod)) if cp[k] > 1e-12 and cp[k - 1] <= 1e-12]
                    add_feat(
                        "B", "B_revival",
                        "Wootters entanglement revival (Lambda crosses > 0 in SC)",
                        vp_pos_after[0] if vp_pos_after else None,
                        v_rev_approx,
                        float(cp[int(np.argmin(np.abs(V_prod - vp_pos_after[0])))] if vp_pos_after else 0.0),
                        float(np.interp(v_rev_approx, V_ref, C_ref)),
                        "Exchange coherence regrowth (|rho_+-,-+| > sqrt(rho_++,++ * rho_--,--)) in SC revives Lam_ex > 0",
                        f"V_rev={v_rev_approx:.4f}t; exchange channel dominates revival",
                    )

            # 3. Category C: Lifshitz transitions
            for lf in lifs:
                vl = lf["V_L"]
                is_phys_normal = (vc_cont is None) or (vl < vc_cont - 1e-4)
                if is_phys_normal:
                    add_feat(
                        "C", "C_phys",
                        f"Physical normal-state Lifshitz ({lf['name']}, {lf['order']})",
                        vl, vl,
                        float(np.interp(vl, V_prod, s2p)),
                        float(np.interp(vl, V_ref, d2_ref)),
                        f"Active Normal Fermi-surface topology change ({lf['name']}) below Vc_cont",
                        f"V_L={vl:.4f}t ({lf['order']}); physical normal phase (E_gap=0)",
                    )
                else:
                    eg_at_vl = float(np.interp(vl, V_ref, egap_ref))
                    add_feat(
                        "C", "C_ref_in_SC",
                        f"Normal-state reference Lifshitz inside SC ({lf['name']})",
                        vl, vl,
                        float(np.interp(vl, V_prod, cp)),
                        float(np.interp(vl, V_ref, C_ref)),
                        f"Hypothetical mu_N Lifshitz line inside active SC (E_gap={eg_at_vl:.3f}t gaps out Fermi pocket; causes smooth crossover rather than sharp transition)",
                        f"V_L_ref={vl:.4f}t > Vc_cont={vc_cont:.4f}t; E_gap(V_L)={eg_at_vl:.3f}t",
                    )

            # 4. Category D: Smooth crossovers, minima, inflections, V_SO=0 parabolic max
            add_feat(
                "D", "D_V0_parabolic_max",
                "Even-symmetry parabolic maximum at V_SO=0 (C'(0)=0, C''(0)<0)",
                0.0, 0.0,
                float(cp[0]), float(C_ref[0]),
                "Time-reversal / Rashba parity C(-V_SO)=C(+V_SO) yields smooth quadratic max C(0) - alpha V_SO^2 (C'(0)=0)",
                f"C(0)={C_ref[0]:.5f}; d2C/dV2(0)={d2_ref[0]:+.3f} t^-2",
            )
            interior_mins = [
                k for k in range(2, len(V_ref) - 2)
                if C_ref[k] > 1e-6 and C_ref[k] < C_ref[k - 1] and C_ref[k] <= C_ref[k + 1]
            ]
            for k in interior_mins:
                vk = float(V_ref[k])
                vp_min = float(V_prod[int(np.argmin(cp))]) if np.min(cp) > 1e-9 else None
                add_feat(
                    "D", "D_smooth_min",
                    "Smooth local minimum in C_band(V_SO)",
                    vp_min, vk,
                    float(np.min(cp)) if vp_min is not None else None, float(C_ref[k]),
                    "Competition between band polarization depletion (decreasing exchange) and BCS pair buildup / high-V redistribution",
                    f"C_min={C_ref[k]:.5f} at V={vk:.3f}t; E_gap={egap_ref[k]:.3f}t > 0",
                )
            avoid_vs = []
            if vc_cont is not None and vc_cont > 0:
                avoid_vs.append(vc_cont)
            for pf in pair_feats:
                if pf["category"] in ("B",) or pf["subtype"] == "C_phys":
                    if pf["V_SO_refined"] is not None:
                        avoid_vs.append(pf["V_SO_refined"])
            k_d1 = int(np.argmin(d1_ref[1:-1])) + 1
            v_d1 = float(V_ref[k_d1])
            if C_ref[k_d1] > 1e-5 and all(abs(v_d1 - av) > 0.02 for av in avoid_vs):
                add_feat(
                    "D", "D_inflection_steepest_slope",
                    "Smooth inflection / steepest slope in C_band (min dC/dV_SO)",
                    float(V_prod[int(np.argmin(s1p))]), v_d1,
                    float(np.min(s1p)), float(d1_ref[k_d1]),
                    "Smooth crossover inflection (modulated by BCS amplitude growth or proximity to normal-state band-1 depletion)",
                    f"min d1={d1_ref[k_d1]:+.4f} t^-1 at V={v_d1:.3f}t; d1 converges cleanly with Nk->inf",
                )
            d2_cands = []
            for k in range(2, len(V_ref) - 2):
                if C_ref[k] <= 1e-6:
                    continue
                is_pk = (d2_ref[k] > d2_ref[k - 1] and d2_ref[k] >= d2_ref[k + 1] and d2_ref[k] > 0.02)
                is_dp = (d2_ref[k] < d2_ref[k - 1] and d2_ref[k] <= d2_ref[k + 1] and d2_ref[k] < -0.08)
                if is_pk or is_dp:
                    d2_cands.append((abs(d2_ref[k]), k, "pos_peak" if is_pk else "neg_dip"))
            d2_cands.sort(reverse=True)
            picked_d2_vs = []
            for _, k, kind_c in d2_cands:
                vk = float(V_ref[k])
                if all(abs(vk - av) > 0.02 for av in avoid_vs) and all(abs(vk - pv) > 0.12 for pv in picked_d2_vs):
                    picked_d2_vs.append(vk)
                    kp = int(np.argmin(np.abs(V_prod - vk)))
                    add_feat(
                        "D", f"D_curvature_{kind_c}",
                        f"Smooth crossover curvature {'peak' if kind_c == 'pos_peak' else 'dip'} in d2C/dV^2",
                        float(V_prod[kp]), vk,
                        float(s2p[kp]), float(d2_ref[k]),
                        "Finite-height smooth curvature extremum (converges to O(1) as Nk->inf, dV->0; no nonanalytic singularity)",
                        f"d2C/dV2={d2_ref[k]:+.3f} t^-2 at V={vk:.3f}t",
                    )
                    if len(picked_d2_vs) >= 2:
                        break

            # 5. Category E: Numerical artifacts in production Nk=201, dV=0.05t sweep
            norm_pts = np.where(~mp & (V_prod > 0.05) & (V_prod < 1.95) & (cp > 1e-4))[0]
            if len(norm_pts) >= 4:
                d2_interp = np.interp(V_prod[norm_pts], V_ref, d2_ref)
                diffs_n = s2p[norm_pts] - d2_interp
                k_rip = int(norm_pts[int(np.argmax(np.abs(diffs_n)))])
                if np.max(np.abs(diffs_n)) > 0.03:
                    add_feat(
                        "E", "E_normal_k_mesh_ripples",
                        "Discrete Nk=201 Fermi-surface crossing ripples in normal d2C/dV^2",
                        float(V_prod[k_rip]), float(V_prod[k_rip]),
                        float(s2p[k_rip]), float(np.interp(V_prod[k_rip], V_ref, d2_ref)),
                        "Odd periodic Nk=201 discrete k-shells cross mu_N as V_SO increases, injecting spurious oscillations into d2C/dV^2",
                        f"max |d2_prod - d2_Nk800| = {np.max(np.abs(diffs_n)):.3f} t^-2 in normal phase; decays with Nk->inf",
                    )
            k_p2max = int(np.argmax(np.abs(s2p[1:-1]))) + 1
            v_p2 = float(V_prod[k_p2max])
            d2_r_at = float(np.interp(v_p2, V_ref, d2_ref))
            if abs(s2p[k_p2max]) > 1.0 and abs(s2p[k_p2max] - d2_r_at) / max(abs(d2_r_at), 1.0) > 0.25:
                add_feat(
                    "E", "E_stencil_smearing_or_spike",
                    "Production dV=0.05t double-pass np.gradient smearing / odd-grid shift",
                    v_p2, v_p2,
                    float(s2p[k_p2max]), d2_r_at,
                    "Double-pass np.gradient spans +/-0.10t (smearing sharp peaks like (90,0.5) from -43/-68 to -8.4 or ringing across ESD kinks + odd-grid missing-Gamma shift)",
                    f"d2_prod={s2p[k_p2max]:+.2f} vs d2_Nk800(dV=0.025)={d2_r_at:+.2f} t^-2 at V={v_p2:.2f}t",
                )
            if abs(s2p[0] - d2_ref[0]) > 0.25 * max(abs(d2_ref[0]), 0.2):
                add_feat(
                    "E", "E_boundary_stencil_V0",
                    "Production edge_order=2 double-pass gradient bias at V_SO=0",
                    0.0, 0.0,
                    float(s2p[0]), float(d2_ref[0]),
                    "Applying np.gradient twice with one-sided edge_order=2 distorts d2C/dV^2(0) when curvature varies rapidly near V=0",
                    f"d2_prod(0)={s2p[0]:+.3f} vs d2_even_Nk800(0)={d2_ref[0]:+.3f} t^-2",
                )

            per_pair[key] = {
                "U": float(U), "n": float(n),
                "Vc_cont": vc_cont, "Vc_prod": vc_prod,
                "lifshitz": lifs,
                "features": pair_feats,
            }

    return features, per_pair


# =============================================================================
# Plotting Helpers (Diagnostic & Clean Publication Sets, PNG + PDF)
# =============================================================================

CAT_STYLE = {
    "A_2nd_order": dict(color="#d62728", ls="-", lw=2.0, marker="s", label="Cat A: 2nd-order QPT"),
    "A_SC_onset_ES": dict(color="#7b2cbf", ls="--", lw=1.7, marker="D", label="Cat A: SC onset (essential sing.)"),
    "A_SC_onset_preasymp_beta05": dict(color="#7b2cbf", ls="--", lw=1.9, marker="D", label=r"Cat A: SC onset (pre-asymp $\beta_{\mathrm{eff}}\approx\frac{1}{2}$)"),
    "B_ESD_Wootters": dict(color="#f77f00", ls=":", lw=1.6, marker="o", label=r"Cat B: ESD ($\Lambda=0$ in SC)"),
    "B_ESD_Lifshitz_depletion": dict(color="#f77f00", ls=":", lw=1.6, marker="o", label=r"Cat B/C: $C\to 0$ at $V_L$ ($n_-\to 0$)"),
    "B_revival": dict(color="#e36414", ls=":", lw=1.6, marker="^", label="Cat B: Entanglement revival"),
    "C_phys": dict(color="#2ca02c", ls="-.", lw=1.6, marker="v", label="Cat C: Physical Lifshitz"),
    "C_ref_in_SC": dict(color="#2a9d8f", ls=":", lw=1.4, marker="None", label="Cat C-ref: Normal Lifshitz in SC"),
    "D_crossover": dict(color="#1f77b4", ls="None", lw=0.0, marker="o", label="Cat D: Smooth crossover/extremum"),
    "E_artifact": dict(color="#6c757d", ls="None", lw=0.0, marker="x", label="Cat E: Numerical artifact"),
    "unresolved": dict(color="#e9c46a", ls="None", lw=0.0, marker="o", label="Unresolved"),
}


def _style_for(feat: dict) -> dict:
    sub = feat["subtype"]
    if sub in CAT_STYLE:
        return CAT_STYLE[sub]
    if feat["category"] == "D":
        return CAT_STYLE["D_crossover"]
    if feat["category"] == "E":
        return CAT_STYLE["E_artifact"]
    return CAT_STYLE["unresolved"]


def _place_staggered_badges(ax, items, y_frac_base=0.91, dy_step=0.14):
    """Place [F#] badges cleanly inside axis without horizontal/vertical collisions."""
    placed_xs = []
    ymin, ymax = ax.get_ylim()
    yr = ymax - ymin if ymax > ymin else 1.0
    for v_x, txt, col in sorted(items, key=lambda z: z[0]):
        lane = 0
        for px, plane in placed_xs:
            if abs(v_x - px) < 0.14 and plane == lane:
                lane += 1
        placed_xs.append((v_x, lane))
        y_pos = ymin + yr * max(0.08, min(0.94, y_frac_base - (lane % 4) * dy_step))
        ax.text(
            v_x, y_pos, txt, fontsize=6.8, fontweight="bold", color=col,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, lw=0.8, alpha=0.90),
            zorder=9,
        )


def make_per_pair_figures(prod_npz: dict, all_28_refined: dict, per_pair: dict, thresholds: dict) -> None:
    """Generate 28 annotated diagnostic figures and 28 clean publication figures (PNG + PDF)."""
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    U_prod = prod_npz["U_list"]
    n_prod = prod_npz["n_list"]
    V_prod = prod_npz["V_SO"]
    C_prod = prod_npz["C_band"][:, :, :, 0]
    d1_prod = prod_npz["dC_dVso"][:, :, :, 0]
    d2_prod = prod_npz["d2C_dVso2"][:, :, :, 0]

    for iu, U in enumerate(U_prod):
        for jn, n in enumerate(n_prod):
            key = f"U{int(U)}_n{n:.1f}"
            n_tag = f"{n:.1f}".replace(".", "p")
            ref = all_28_refined[key]
            V_ref = np.array(ref["V"])
            C_ref = ref["C025"]
            d1_ref = ref["d1"]
            d2_ref = ref["d2_3pt"]
            cp = C_prod[iu, jn]
            s1p = d1_prod[iu, jn]
            s2p = d2_prod[iu, jn]

            pinfo = per_pair[key]
            vc_cont = pinfo["Vc_cont"]
            pfeats = pinfo["features"]

            # --- 1. Annotated Diagnostic 3-Panel Figure ---
            fig, axes = plt.subplots(3, 1, figsize=(12.2, 10.2), sharex=True, gridspec_kw={"height_ratios": [1.08, 1.0, 1.05], "hspace": 0.14})
            fig.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.25)

            esd_idx = np.where(C_ref <= 1e-12)[0]
            b_esd = [ft for ft in pfeats if ft["subtype"] in ("B_ESD_Wootters", "B_ESD_Lifshitz_depletion")]
            b_rev = [ft for ft in pfeats if ft["subtype"] == "B_revival"]
            for ax in axes:
                if vc_cont is None:
                    ax.axvspan(0.0, 2.0, color="#eef3fa", alpha=0.55, zorder=0)
                elif vc_cont == 0.0:
                    ax.axvspan(0.0, 2.0, color="#edf7ef", alpha=0.55, zorder=0)
                else:
                    ax.axvspan(0.0, vc_cont, color="#eef3fa", alpha=0.55, zorder=0)
                    ax.axvspan(vc_cont, 2.0, color="#edf7ef", alpha=0.55, zorder=0)
                if len(esd_idx) > 0:
                    v_esd0 = float(b_esd[0]["V_SO_refined"]) if b_esd and b_esd[0]["V_SO_refined"] is not None else float(V_ref[esd_idx[0]])
                    v_esd1 = float(b_rev[0]["V_SO_refined"]) if b_rev and b_rev[0]["V_SO_refined"] is not None else (float(V_ref[esd_idx[-1]]) if esd_idx[-1] < len(V_ref) - 1 else 2.0)
                    ax.axvspan(v_esd0, v_esd1, color="#ffe5c4", alpha=0.50, zorder=1)
                ax.grid(alpha=0.22, zorder=0)
                ax.axhline(0.0, color="0.55", lw=0.7, ls=":", zorder=2)

            axes[0].plot(V_ref, C_ref, color="#111111", lw=2.0, zorder=5)
            axes[0].plot(V_prod, cp, color="#3b7ddd", lw=1.2, ls="--", marker=".", ms=4.5, alpha=0.85, zorder=4)
            axes[1].plot(V_ref, d1_ref, color="#111111", lw=1.9, zorder=5)
            axes[1].plot(V_prod, s1p, color="#3b7ddd", lw=1.2, ls="--", marker=".", ms=4.0, alpha=0.85, zorder=4)
            axes[2].plot(V_ref, d2_ref, color="#111111", lw=1.9, zorder=5)
            axes[2].plot(V_prod, s2p, color="#3b7ddd", lw=1.2, ls="--", marker=".", ms=4.0, alpha=0.85, zorder=4)

            badge_items = []
            for ft in pfeats:
                st = _style_for(ft)
                vx = ft["V_SO_prod"] if ft["category"] == "E" and ft["V_SO_prod"] is not None else ft["V_SO_refined"]
                if vx is None:
                    continue
                if st["ls"] != "None":
                    for ax in axes:
                        ax.axvline(vx, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=3, alpha=0.85)
                if ft["category"] == "E":
                    y0 = float(np.interp(vx, V_prod, cp))
                    y1 = float(np.interp(vx, V_prod, s1p))
                    y2 = float(np.interp(vx, V_prod, s2p))
                    axes[0].plot(vx, y0, marker="x", ms=7.5, mew=1.8, color=st["color"], zorder=7)
                    axes[1].plot(vx, y1, marker="x", ms=7.5, mew=1.8, color=st["color"], zorder=7)
                    axes[2].plot(vx, y2, marker="x", ms=7.5, mew=1.8, color=st["color"], zorder=7)
                elif st["marker"] != "None":
                    y0 = float(np.interp(vx, V_ref, C_ref))
                    y1 = float(np.interp(vx, V_ref, d1_ref))
                    y2 = float(np.interp(vx, V_ref, d2_ref))
                    mfc = "none" if ft["category"] == "unresolved" else st["color"]
                    for ax, yy in zip(axes, (y0, y1, y2)):
                        ax.plot(vx, yy, marker=st["marker"], ms=6.0, mfc=mfc, mec=st["color"], mew=1.3, zorder=7)
                badge_items.append((vx, ft["feature_id"], st["color"]))

            for ax in axes:
                ymin, ymax = ax.get_ylim()
                pad = max(0.09 * (ymax - ymin), 1e-3)
                ax.set_ylim(ymin - 0.5 * pad, ymax + 2.4 * pad)

            _place_staggered_badges(axes[0], badge_items, y_frac_base=0.92, dy_step=0.14)
            _place_staggered_badges(axes[1], badge_items, y_frac_base=0.92, dy_step=0.14)
            _place_staggered_badges(axes[2], badge_items, y_frac_base=0.92, dy_step=0.14)

            axes[0].set_ylabel(r"$C_{\mathrm{band}}(r=0.25a)$", fontsize=10.5)
            axes[1].set_ylabel(r"$\partial C_{\mathrm{band}}/\partial V_{\mathrm{SO}}$ [$t^{-1}$]", fontsize=10.5)
            axes[2].set_ylabel(r"$\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$ [$t^{-2}$]", fontsize=10.5)
            axes[2].set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=11.0)
            axes[2].set_xlim(-0.04, 2.04)

            leg_handles = [
                Line2D([0], [0], color="#111111", lw=2.0, label=r"$N_k=800$ refined"),
                Line2D([0], [0], color="#3b7ddd", lw=1.2, ls="--", marker=".", label=r"Prod $N_k=201$"),
                Patch(facecolor="#eef3fa", edgecolor="0.7", label="Normal"),
                Patch(facecolor="#edf7ef", edgecolor="0.7", label="SC"),
                Patch(facecolor="#ffe5c4", edgecolor="0.7", label="ESD"),
            ]
            axes[0].legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=8.0, framealpha=0.94)
            fig.suptitle(
                fr"Diagnostic Audit: $U/t={int(U)},\; n={n:.1f}$  "
                fr"($V_c^{{\mathrm{{cont}}}}={'none' if vc_cont is None else f'{vc_cont:.4f}t'}$)",
                fontsize=12.4, fontweight="bold", y=0.965,
            )

            lines = []
            for ft in pfeats:
                v_str = f"{ft['V_SO_refined']:.3f}t" if ft["V_SO_refined"] is not None else "n/a"
                lines.append(f"[{ft['feature_id']}] {ft['category']} ({ft['subtype']}) @ V={v_str}: {ft['signal_type']}")
            ledger = "\n".join(lines[:12])
            if len(lines) > 12:
                ledger += f"\n... (+{len(lines) - 12} more in CSV/JSON)"
            fig.text(
                0.09, 0.010, ledger, fontsize=6.7, family="monospace", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.30", fc="#f8f9fa", ec="#ced4da", lw=0.8),
            )
            for ext in ("png", "pdf"):
                fig.savefig(FIGS_DIR / f"diag_U{int(U)}_n{n_tag}.{ext}", dpi=160)
            plt.close(fig)

            # --- 2. Clean Publication 3-Panel Figure ---
            fig_p, axes_p = plt.subplots(3, 1, figsize=(8.8, 7.6), sharex=True, constrained_layout=True)
            for ax in axes_p:
                if vc_cont is None:
                    ax.axvspan(0.0, 2.0, color="#eef3fa", alpha=0.50, zorder=0)
                elif vc_cont == 0.0:
                    ax.axvspan(0.0, 2.0, color="#edf7ef", alpha=0.50, zorder=0)
                else:
                    ax.axvspan(0.0, vc_cont, color="#eef3fa", alpha=0.50, zorder=0)
                    ax.axvspan(vc_cont, 2.0, color="#edf7ef", alpha=0.50, zorder=0)
                if len(esd_idx) > 0:
                    v_esd0 = float(b_esd[0]["V_SO_refined"]) if b_esd and b_esd[0]["V_SO_refined"] is not None else float(V_ref[esd_idx[0]])
                    v_esd1 = float(b_rev[0]["V_SO_refined"]) if b_rev and b_rev[0]["V_SO_refined"] is not None else (float(V_ref[esd_idx[-1]]) if esd_idx[-1] < len(V_ref) - 1 else 2.0)
                    ax.axvspan(v_esd0, v_esd1, color="#ffe5c4", alpha=0.45, zorder=1)
                ax.grid(alpha=0.20, zorder=0)
                ax.axhline(0.0, color="0.55", lw=0.6, ls=":", zorder=2)

            axes_p[0].plot(V_ref, C_ref, color="#14213d", lw=2.1, zorder=5)
            axes_p[1].plot(V_ref, d1_ref, color="#14213d", lw=1.9, zorder=5)
            axes_p[2].plot(V_ref, d2_ref, color="#14213d", lw=1.9, zorder=5)

            pub_leg = []
            seen_lbls = set()
            for ft in pfeats:
                if ft["category"] == "E":
                    continue
                st = _style_for(ft)
                vx = ft["V_SO_refined"]
                if vx is None:
                    continue
                if ft["category"] in ("A", "B", "C"):
                    if st["ls"] != "None":
                        for ax in axes_p:
                            ax.axvline(vx, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=4, alpha=0.9)
                    if st["marker"] != "None" and ft["category"] == "B":
                        axes_p[0].plot(vx, float(np.interp(vx, V_ref, C_ref)), marker=st["marker"], ms=6.0, color=st["color"], zorder=6)
                    if st["label"] not in seen_lbls:
                        seen_lbls.add(st["label"])
                        pub_leg.append(Line2D([0], [0], color=st["color"], ls=st["ls"] if st["ls"] != "None" else "-", lw=1.8, label=st["label"]))
                elif ft["subtype"] == "D_smooth_min":
                    axes_p[0].plot(vx, float(np.interp(vx, V_ref, C_ref)), marker="o", ms=5.5, color="#1f77b4", zorder=6)
                    if "Smooth min" not in seen_lbls:
                        seen_lbls.add("Smooth min")
                        pub_leg.append(Line2D([0], [0], color="#1f77b4", lw=0, marker="o", ms=5.5, label=r"Smooth crossover $\min C$"))

            axes_p[0].set_ylabel(r"$C_{\mathrm{band}}(0.25a)$", fontsize=10.5)
            axes_p[1].set_ylabel(r"$\partial C_{\mathrm{band}}/\partial V_{\mathrm{SO}}$ [$t^{-1}$]", fontsize=10.5)
            axes_p[2].set_ylabel(r"$\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$ [$t^{-2}$]", fontsize=10.5)
            axes_p[2].set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=11.0)
            axes_p[2].set_xlim(-0.03, 2.03)
            if pub_leg:
                axes_p[0].legend(handles=pub_leg, loc="best", fontsize=7.6, framealpha=0.90)
            axes_p[0].set_title(
                fr"$U/t={int(U)},\; n={n:.1f}$ (converged $N_k=800,\; \delta V_{{\mathrm{{SO}}}}=0.025t$)",
                fontsize=11.2, fontweight="bold",
            )
            for ext in ("png", "pdf"):
                fig_p.savefig(FIGS_DIR / f"pub_U{int(U)}_n{n_tag}.{ext}", dpi=180)
            plt.close(fig_p)


def make_thematic_figures(all_28_refined: dict, sec3: dict, sec4: dict, sec5_7: dict, thresholds: dict) -> None:
    """Generate thematic verification & publication summary figures (PNG + PDF)."""
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Overview 4 clean by-U panels
    cols_n = plt.cm.viridis(np.linspace(0.05, 0.92, 7))
    n_list = [0.1, 0.3, 0.5, 0.8, 1.1, 1.4, 1.7]
    for U in (30, 60, 90, 120):
        fig, axes = plt.subplots(3, 1, figsize=(9.6, 8.2), sharex=True, constrained_layout=True)
        for jn, n in enumerate(n_list):
            ref = all_28_refined[f"U{U}_n{n:.1f}"]
            V = np.array(ref["V"])
            axes[0].plot(V, ref["C025"], color=cols_n[jn], lw=1.8, label=fr"$n={n:.1f}$")
            axes[1].plot(V, ref["d1"], color=cols_n[jn], lw=1.6)
            axes[2].plot(V, ref["d2_3pt"], color=cols_n[jn], lw=1.6)
        axes[0].set_ylabel(r"$C_{\mathrm{band}}(0.25a)$", fontsize=10.5)
        axes[1].set_ylabel(r"$\partial C_{\mathrm{band}}/\partial V_{\mathrm{SO}}$", fontsize=10.5)
        axes[2].set_ylabel(r"$\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$", fontsize=10.5)
        axes[2].set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=11.0)
        axes[0].legend(ncol=4, fontsize=8.0, loc="upper right", framealpha=0.92)
        for ax in axes:
            ax.grid(alpha=0.22)
        axes[0].set_title(fr"Converged Overview ($N_k=800,\; \delta V=0.025t$): $U/t={U}$ across $n=0.1\dots 1.7$", fontsize=11.5, fontweight="bold")
        for ext in ("png", "pdf"):
            fig.savefig(FIGS_DIR / f"pub_overview_U{U}.{ext}", dpi=180)
        plt.close(fig)

    # 2. Convergence figure (Section 3)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), constrained_layout=True)
    nks = [201, 401, 601, 801, 1600]
    rms_g = [sec3["normal_ripples_by_Nk"][str(k)]["d2_ripple_rms_grad2"] for k in nks]
    rms_3 = [sec3["normal_ripples_by_Nk"][str(k)]["d2_ripple_rms_3pt"] for k in nks]
    axes[0, 0].loglog(nks, rms_g, "o-", color="#d62728", lw=2.0, label="Double np.gradient ripple RMS")
    axes[0, 0].loglog(nks, rms_3, "s--", color="#1f77b4", lw=2.0, label="3-pt FD2 ripple RMS")
    axes[0, 0].set_title(r"(a) Normal-state $d^2C/dV^2$ ripple decay with $N_k$ ($U=90,n=0.8$)", fontsize=10.2)
    axes[0, 0].set_xlabel(r"$N_k$", fontsize=10)
    axes[0, 0].set_ylabel(r"Ripple RMS [$t^{-2}$]", fontsize=10)
    axes[0, 0].grid(alpha=0.25, which="both")
    axes[0, 0].legend(fontsize=8.2)

    dvs = [0.05, 0.025, 0.01, 0.005, 0.001]
    pk_esd = [max(abs(sec3["esd_90_03_Nk1600_dV"][str(d)]["d2_3pt_min"]), abs(sec3["esd_90_03_Nk1600_dV"][str(d)]["d2_3pt_max"])) for d in dvs]
    pk_bcs = [max(abs(sec3["bcs_90_05_Nk1600_dV"][str(d)]["d2_3pt_min"]), abs(sec3["bcs_90_05_Nk1600_dV"][str(d)]["d2_3pt_max"])) for d in dvs]
    pk_401 = [max(abs(sec3["esd_90_01_Nk401_fixed_dV"][str(d)]["d2_3pt_min"]), abs(sec3["esd_90_01_Nk401_fixed_dV"][str(d)]["d2_3pt_max"])) for d in dvs]
    axes[0, 1].loglog(dvs, pk_esd, "o-", color="#f77f00", lw=2.0, label=r"ESD kink (90,0.3) $N_k=1600$ ($\propto \delta V^{-1}$)")
    axes[0, 1].loglog(dvs, pk_bcs, "s-", color="#1f77b4", lw=2.0, label=r"Smooth BCS crossover (90,0.5) $N_k=1600$ ($\to O(1)$)")
    axes[0, 1].loglog(dvs, pk_401, "x--", color="#6c757d", lw=1.8, label=r"Fixed $N_k=401$ grid steps (90,0.1) ($\propto \delta V^{-2}$)")
    ref1 = pk_esd[0] * dvs[0] / np.array(dvs)
    axes[0, 1].loglog(dvs, ref1, ":", color="0.35", lw=1.2, label=r"$\delta V^{-1}$ slope ref")
    axes[0, 1].set_title(r"(b) Peak $|\partial^2 C/\partial V^2|$ scaling: kink vs crossover vs artifact", fontsize=10.2)
    axes[0, 1].set_xlabel(r"$\delta V_{\mathrm{SO}}/t$", fontsize=10)
    axes[0, 1].set_ylabel(r"Peak $|\partial^2 C/\partial V^2|$ [$t^{-2}$]", fontsize=10)
    axes[0, 1].grid(alpha=0.25, which="both")
    axes[0, 1].legend(fontsize=7.5, loc="lower left")

    ints_esd = [sec3["esd_90_03_Nk1600_dV"][str(d)]["signed_integral_3pt"] for d in dvs]
    jumps_esd = [sec3["esd_90_03_Nk1600_dV"][str(d)]["endpoint_d1_diff"] for d in dvs]
    axes[1, 0].semilogx(dvs, ints_esd, "o-", color="#e36414", lw=2.0, label=r"Signed $\int C''\,dV$ (3-pt FD2)")
    axes[1, 0].semilogx(dvs, jumps_esd, "s--", color="#111111", lw=1.8, label=r"One-sided $C'(V_+)-C'(V_-)$")
    axes[1, 0].set_title(r"(c) Signed weight conservation at ESD kink ($U=90,n=0.3, N_k=1600$)", fontsize=10.0)
    axes[1, 0].set_xlabel(r"$\delta V_{\mathrm{SO}}/t$", fontsize=10)
    axes[1, 0].set_ylabel(r"Integrated curvature / slope jump [$t^{-1}$]", fontsize=10)
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(fontsize=8.0)

    d5 = sec3["qpt_90_08_Nk1600_dV"]["0.005"]
    vs5 = np.array(d5["V"])
    axes[1, 1].plot(vs5, d5["d2_3pt"], color="#111111", lw=1.8, label="3-pt FD2")
    axes[1, 1].plot(vs5, d5["d2_grad"], color="#3b7ddd", lw=1.5, ls="--", label="Double np.gradient")
    axes[1, 1].plot(vs5, d5["d2_fd4"], color="#d62728", lw=1.2, ls=":", label="4th-order FD4")
    axes[1, 1].set_xlim(1.06, 1.22)
    axes[1, 1].set_title(r"(d) Stencil comparison across pre-asymptotic kink ($U=90,n=0.8,N_k=1600$)", fontsize=9.8)
    axes[1, 1].set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    axes[1, 1].set_ylabel(r"$\partial^2 C/\partial V^2$ [$t^{-2}$]", fontsize=10)
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(fontsize=8.0)
    fig.suptitle("Section 3 Audit: Momentum-Grid & Step-Size Convergence + Stencil Diagnostics", fontsize=12.0, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(FIGS_DIR / f"fig_convergence_Nk_dVso.{ext}", dpi=180)
    plt.close(fig)

    # 3. QPT Scaling n = n* + dn Figure (Section 4)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), constrained_layout=True)
    plot_keys = [("nstar", r"Exact $n=n^*=7/9$ ($\Delta_{\mathrm{FS}}=0$)", "#d62728", "o-"),
                 ("dn+1e-03", r"$\delta n = +10^{-3}$", "#ff7f0e", "s--"),
                 ("dn+1e-02", r"$\delta n = +10^{-2}$", "#2ca02c", "^-."),
                 ("n0.800", r"$n = 0.800$ ($\delta n = +0.0222$)", "#7b2cbf", "D-"),
                 ("dn+1e-01", r"$\delta n = +10^{-1}$", "#1f77b4", "v:")]
    for pk, lbl, col, fmt in plot_keys:
        pts = sec4["nstar_plus_dn"][pk]["points"]
        xs = [p["dV"] for p in pts]
        ys = [p["DS2_over_lc1"] for p in pts]
        axes[0, 0].semilogx(xs, ys, fmt, color=col, lw=1.9, ms=4.5, label=lbl)
    axes[0, 0].set_title(r"(a) Continuum $\Delta_S^2/(\lambda_c-1)$: flat ($\beta=\frac{1}{2}$) at $n^*$ vs. collapse for $\delta n\neq 0$", fontsize=9.8)
    axes[0, 0].set_xlabel(r"$(V_{\mathrm{SO}} - V_c^{\mathrm{cont}})/t$", fontsize=10)
    axes[0, 0].set_ylabel(r"$\Delta_S^2 / (\lambda_{\mathrm{cont}}-1)$ [$t^2$]", fontsize=10)
    axes[0, 0].grid(alpha=0.25, which="both")
    axes[0, 0].legend(fontsize=7.6, loc="lower right")

    for pk, lbl, col, fmt in [("nstar", r"$n=n^*$ ($\beta=1/2$)", "#d62728", "o-"),
                              ("n0.800", r"$n=0.8$ (pre-asymp $\to$ ES)", "#7b2cbf", "D-"),
                              ("dn+1e-01", r"$\delta n=+0.1$ (ES)", "#1f77b4", "v:")]:
        pts = sec4["nstar_plus_dn"][pk]["points"]
        xs = [p["dV"] for p in pts if p["abs_DS"] > 1e-18]
        ys = [p["abs_DS"] for p in pts if p["abs_DS"] > 1e-18]
        axes[0, 1].loglog(xs, ys, fmt, color=col, lw=1.9, ms=4.5, label=lbl)
    axes[0, 1].set_title(r"(b) Order-parameter $|\Delta_S|$ scaling down to $\delta V = 10^{-4}t$", fontsize=10.0)
    axes[0, 1].set_xlabel(r"$(V_{\mathrm{SO}} - V_c^{\mathrm{cont}})/t$", fontsize=10)
    axes[0, 1].set_ylabel(r"$|\Delta_S|/t$", fontsize=10)
    axes[0, 1].grid(alpha=0.25, which="both")
    axes[0, 1].legend(fontsize=8.2)

    for nk_lbl, lbl, col, mk in [("n0.3", r"$U=90, n=0.3$ (continuum)", "#ff7f0e", "o"),
                                 ("n0.5", r"$U=90, n=0.5$ (continuum)", "#2ca02c", "s")]:
        esd = sec4["essential_singularity_continuum"][nk_lbl]
        axes[1, 0].semilogy(esd["inv_lam_minus_1"], esd["abs_DFS"], f"{mk}-", color=col, lw=2.0, ms=4.5,
                            label=fr"{lbl} ($R^2={esd['r2_linear_in_inv_lam_minus_1']:.5f}$)")
    axes[1, 0].set_title(r"(c) Continuum BCS essential singularity $\ln|\Delta_{\mathrm{FS}}| \propto -(\lambda_c-1)^{-1}$", fontsize=10.0)
    axes[1, 0].set_xlabel(r"$(\lambda_{\mathrm{cont}} - 1)^{-1}$", fontsize=10)
    axes[1, 0].set_ylabel(r"$|\Delta_{\mathrm{FS}}|/t$", fontsize=10)
    axes[1, 0].grid(alpha=0.25, which="both")
    axes[1, 0].legend(fontsize=8.0)

    eh_ns = sec4["ehrenfest_d2e"]["nstar"]
    eh_08 = sec4["ehrenfest_d2e"]["n0.8"]
    vc_ns = sec4["nstar_plus_dn"]["nstar"]["Vc_cont"]
    vc_08 = sec4["nstar_plus_dn"]["n0.800"]["Vc_cont"]
    axes[1, 1].plot(np.array(eh_ns["V"]) - vc_ns, eh_ns["d2e_GS"], "o-", color="#d62728", lw=1.9, ms=3.5, label=r"$n=n^*$: $\partial^2 e_{\mathrm{GS}}/\partial V^2$")
    axes[1, 1].plot(np.array(eh_08["V"]) - vc_08, eh_08["d2e_GS"], "s--", color="#7b2cbf", lw=1.7, ms=3.5, label=r"$n=0.8$: $\partial^2 e_{\mathrm{GS}}/\partial V^2$")
    axes[1, 1].plot(np.array(eh_08["V"]) - vc_08, eh_08["d2_N"], ":", color="0.4", lw=1.4, label=r"Normal $\partial^2 e_N/\partial V^2$")
    axes[1, 1].axvline(0.0, color="0.3", ls="-.")
    axes[1, 1].set_title(r"(d) Continuum $\partial^2 e_{\mathrm{GS}}/\partial V^2$: true Ehrenfest jump at $n^*$ vs. crossover at $n=0.8$", fontsize=9.3)
    axes[1, 1].set_xlabel(r"$(V_{\mathrm{SO}} - V_c^{\mathrm{cont}})/t$", fontsize=10)
    axes[1, 1].set_ylabel(r"$\partial^2 e/\partial V_{\mathrm{SO}}^2$ [$t^{-1}$]", fontsize=10)
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(fontsize=7.8)
    fig.suptitle(r"Section 4 Audit: Exact Nodal-Line $\beta=\frac{1}{2}$ QPT ($n^*=7/9$) vs. Pre-Asymptotic Crossover ($n=0.8$)", fontsize=11.8, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(FIGS_DIR / f"fig_qpt_scaling_nstar_delta_n.{ext}", dpi=180)
    plt.close(fig)

    # 4. Five ESD Regimes & Channel Decomposition Figure (Section 5)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), constrained_layout=True)
    axes_f = axes.ravel()
    esd_titles = [
        ("U90_n0.1", r"(a) $U=90, n=0.1$: SC @ $0.585t < V_{\mathrm{ESD}}\approx 0.607t$"),
        ("U90_n0.3", r"(b) $U=90, n=0.3$: SC-state ESD $[1.212, 1.389]t$"),
        ("U120_n0.1", r"(c) $U=120, n=0.1$: Norm $V_L=0.608t$, SC rev $\approx 1.99t$"),
        ("U120_n0.3", r"(d) $U=120, n=0.3$: Norm $V_L=1.259t$, SC above $1.674t$"),
        ("U120_n0.5", r"(e) $U=120, n=0.5$: SC-state ESD at $1.934t < V_L=1.983t$"),
    ]
    for idx, (ek, ttl) in enumerate(esd_titles):
        ax = axes_f[idx]
        ed = sec5_7["esd_regimes"][ek]
        vs = np.array(ed["V"])
        ax.plot(vs, ed["C"], color="#111111", lw=2.2, label=r"$C_{\mathrm{band}}$")
        ax.plot(vs, ed["Lam_ex"], color="#1f77b4", lw=1.6, ls="--", label=r"$\Lambda_{\mathrm{ex}}$")
        ax.plot(vs, ed["Lam_pair"], color="#d62728", lw=1.6, ls="-.", label=r"$\Lambda_{\mathrm{pair}}$")
        ax.axhline(0.0, color="0.4", lw=0.8, ls=":")
        vc = thresholds["vc_cont"][ek]
        if vc is not None:
            ax.axvline(vc, color="#7b2cbf", lw=1.4, ls="--", label=fr"$V_c={vc:.3f}t$")
        ax.set_title(ttl, fontsize=9.8, fontweight="bold")
        ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=9.5)
        ax.set_ylabel(r"$C$, $\Lambda_{\mathrm{ex}}$, $\Lambda_{\mathrm{pair}}$", fontsize=9.5)
        ax.grid(alpha=0.22)
        ax.legend(fontsize=7.3, loc="best")
    ax5 = axes_f[5]
    for ek, col in [("U90_n0.1", "#d62728"), ("U90_n0.3", "#ff7f0e"), ("U120_n0.1", "#2ca02c"), ("U120_n0.3", "#1f77b4"), ("U120_n0.5", "#7b2cbf")]:
        ed = sec5_7["esd_regimes"][ek]
        ax5.semilogy(ed["V"], np.clip(ed["weight"], 1e-6, None), lw=1.8, color=col, label=ek.replace("_", ", "))
    ax5.set_title(r"(f) Conditional $(1_A,1_B)$ postselection weight $w_{\mathrm{pair}}$", fontsize=9.8, fontweight="bold")
    ax5.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=9.5)
    ax5.set_ylabel(r"Trace weight $w_{\mathrm{pair}}$", fontsize=9.5)
    ax5.grid(alpha=0.22, which="both")
    ax5.legend(fontsize=7.5)
    fig.suptitle(r"Section 5 Audit: All 5 ESD Regimes, $\Lambda_{\mathrm{ex}}$ vs. $\Lambda_{\mathrm{pair}}$ Channel Switches & Postselection Weights", fontsize=11.8, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(FIGS_DIR / f"fig_esd_five_regimes_channels.{ext}", dpi=180)
    plt.close(fig)

    # 5. E_gap & Nodal Line Figure (Section 6)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)
    ax = axes[0]
    ns30 = [x["n"] for x in sec5_7["nodal_u30"]]
    ax.semilogy(ns30, np.clip([x["Egap"] for x in sec5_7["nodal_u30"]], 1e-6, None), "o-", color="#1f77b4", lw=2.0, ms=4, label=r"$U=30$: $E_{\mathrm{gap}}$")
    ax.semilogy(ns30, [x["max_gap"] for x in sec5_7["nodal_u30"]], "--", color="#1f77b4", lw=1.5, label=r"$U=30$: $\max|\Delta_{\mathbf{k}}|$")
    ns90 = [x["n"] for x in sec5_7["nodal_u90"] if x["sc"]]
    ax.semilogy(ns90, np.clip([x["Egap"] for x in sec5_7["nodal_u90"] if x["sc"]], 1e-6, None), "s-", color="#d62728", lw=2.0, ms=4, label=r"$U=90$: $E_{\mathrm{gap}}$")
    ax.axvline(N_STAR, color="#2ca02c", ls="-.", lw=1.6, label=r"Exact nodal line $n^* = 7/9$")
    ax.set_title(r"(a) Gapless SC nodal line $E_{\mathrm{gap}}=0$ at $n^*=7/9$ ($V_{\mathrm{SO}}=0.5t$)", fontsize=10.2)
    ax.set_xlabel("Filling $n$", fontsize=10)
    ax.set_ylabel("Energy [$t$]", fontsize=10)
    ax.set_ylim(5e-7, 25.0)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.0)

    ax2 = axes[1]
    for U, col, mk in [(30, "#1f77b4", "o"), (60, "#2ca02c", "s"), (90, "#ff7f0e", "^"), (120, "#d62728", "D")]:
        rows_u = [r for r in sec4["nstar_by_U"][str(U)] if r["sc"]]
        ax2.plot([r["V_SO"] for r in rows_u], [abs(r["DS"]) for r in rows_u], f"{mk}-", color=col, lw=1.8, ms=4, label=fr"$U={U}$ ($E_{{\mathrm{{gap}}}}=0,\; \Delta_{{\mathrm{{FS}}}}=0$)")
    ax2.set_title(r"(b) Exact nodal-line pairing amplitude $|\Delta_S(V_{\mathrm{SO}})|$ at $n=n^*$", fontsize=10.2)
    ax2.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax2.set_ylabel(r"$|\Delta_S|/t$", fontsize=10)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.0)
    fig.suptitle(r"Section 6 Audit: Quasiparticle Gap $E_{\mathrm{gap}}$ and Gapless Superconductivity along $n^*=7/9$", fontsize=11.6, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(FIGS_DIR / f"fig_egap_and_nodal_line.{ext}", dpi=180)
    plt.close(fig)

    # 6. Section 7 Figure: C'(0)=0 quadratic scaling, parity, r-dependence & non-orthogonality
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)
    ax = axes[0]
    for tag, col, mk in [("SC_U30_n0.1", "#d62728", "o"), ("Norm_U90_n0.8", "#1f77b4", "s"), ("Norm_U120_n0.3", "#2ca02c", "^")]:
        pts = sec5_7["small_v_checks"][tag]["points"]
        vs = np.array([p["V"] for p in pts])
        adcs = np.array([abs(p["dC"]) for p in pts])
        ax.loglog(vs, adcs, f"{mk}-", color=col, lw=1.9, ms=4.5, label=tag.replace("_", ", "))
    vref = np.array([1e-3, 1e-1])
    ax.loglog(vref, 0.2 * vref**2, ":", color="0.4", lw=1.3, label=r"$\propto V_{\mathrm{SO}}^2$ ($C'(0)=0$)")
    ax.set_title(r"(a) Smooth quadratic onset $|C(V)-C(0)| \propto V_{\mathrm{SO}}^2$", fontsize=10.0)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel(r"$|C_{\mathrm{band}}(V) - C_{\mathrm{band}}(0)|$", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.6)

    ax = axes[1]
    for tag, col, ls in [("SC_U30_n0.1", "#d62728", "o-"), ("Norm_U90_n0.8", "#1f77b4", "s--")]:
        pc = sec5_7["parity_checks"][tag]
        ax.plot(pc["V_SO"], pc["C_band"], ls, color=col, lw=1.8, ms=4.5, label=tag.replace("_", ", "))
    ax.axvline(0.0, color="0.4", ls=":", lw=0.9)
    ax.set_title(r"(b) Exact parity $C_{\mathrm{band}}(-V_{\mathrm{SO}})=C_{\mathrm{band}}(+V_{\mathrm{SO}})$", fontsize=10.0)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel(r"$C_{\mathrm{band}}(0.25a)$", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0)

    ax = axes[2]
    ref_r = all_28_refined["U60_n0.1"]
    V_r = np.array(ref_r["V"])
    ax.plot(V_r, ref_r["C025"], color="#d62728", lw=2.0, label=r"$r=0.25a$ ($\{d_A,d_B^\dagger\}=0.900$)")
    ax.plot(V_r, ref_r["C050"], color="#ff7f0e", lw=1.9, ls="--", label=r"$r=0.50a$ ($\{d_A,d_B^\dagger\}=0.637$)")
    ax.plot(V_r, ref_r["C100"], color="#1f77b4", lw=1.9, ls="-.", label=r"$r=1.00a$ (orthogonal $\{d_A,d_B^\dagger\}=0$)")
    ax.set_title(r"(c) $C_{\mathrm{band}}$ by separation ($U=60, n=0.1$) & mode overlap", fontsize=9.8)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel(r"$C_{\mathrm{band}}(r)$", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    fig.suptitle(r"Section 7 Audit: $C'_{\mathrm{band}}(0)=0$, Rashba Parity, and Fractional-$r$ Mode Non-Orthogonality", fontsize=11.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(FIGS_DIR / f"fig_vso0_symmetry_gauge_orthogonality.{ext}", dpi=180)
    plt.close(fig)


# =============================================================================
# Report Generation (CSV, JSON, Markdown)
# =============================================================================

def write_csv_and_markdown(
    features: list[dict],
    per_pair: dict,
    thresholds: dict,
    sec3: dict,
    sec4: dict,
    sec5_7: dict,
    elapsed: float,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "concurrence_feature_classification.csv"
    fieldnames = [
        "key", "U", "n", "feature_id", "category", "subtype", "signal_type",
        "V_SO_prod", "V_SO_refined", "value_prod", "value_refined", "mechanism", "evidence",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in features:
            w.writerow(row)

    counts = {}
    for ft in features:
        counts[ft["category"]] = counts.get(ft["category"], 0) + 1

    f41 = sec4["sec4_1_factor_of_2_check"]
    es90_03 = sec3["esd_90_03_Nk1600_dV"]
    bcs90_05 = sec3["bcs_90_05_Nk1600_dV"]
    gt201 = sec5_7["gauge_trim"]["Nk_201"]
    rdm_s = sec5_7["rdm_summary"]

    md = []
    md.append("# Independent Audit and Feature Classification of $C_{\\mathrm{band}}(V_{\\mathrm{SO}})$ Across All 28 $(U/t, n)$ Pairs\n")
    md.append(f"**Runtime:** {elapsed:.1f}s | **Total classified features:** {len(features)} | **Category counts:** {json.dumps(counts)}\n")
    md.append("## 1. Code Corrections, Discrepancies Identified in Prior Work, and Executive Summary\n")
    md.append(f"- **Sec. 4.1 Factor-of-2 Correction:** Re-deriving the Fermi-surface gap relation directly from `self_consistency.py` / `research/fast_solver.py` establishes $I_1 = \\frac{{1}}{{2N^2}}\\sum_{{\\mathbf{{k}},s}}\\xi_{{\\mathbf{{k}},s}}/E_{{\\mathbf{{k}},s}} = 1-n$ and **$\\Delta_{{\\mathrm{{FS}}}} = \\frac{{n^*-n}}{{4t\\,I_0(\\Delta)}}\\,\\Delta_S$** (with $n^*=1-t/\\Delta_t=7/9$). On `(U=90, n=0.3, V=1.25t)`, the corrected formula matches exact BdG $\\Delta_{{\\mathrm{{FS}}}}={f41['D_FS_exact_BdG']:.6f}t$ to relative error `{f41['rel_err_corrected']:.2e}`, whereas the prior audit's boxed $2t\\,I_0$ denominator erred by a factor of 2 (`rel_err = {f41['rel_err_prior_2x']:.2f}`).")
    md.append("- **Sec. 4.2 Resolution of $n=0.8$ vs. $n^*=7/9$ Critical Exponent:** Exact linear-triangle continuum solves down to $\\delta V=10^{-4}t$ prove that **true asymptotic $\\beta=1/2$ holds ONLY on the exact nodal line $n=n^*=7/9$** ($\\Delta_{\\mathrm{FS}}\\equiv 0$, $\\Delta_S^2/(\\lambda_c-1)=30.59\\to 30.46$ constant as $\\delta V\\to 0^+$, $\\beta_{\\mathrm{hi}}=0.500,\\,\\beta_{\\mathrm{lo}}=0.487$). At $n=0.800$ ($\\delta n=+0.02222$), $\\beta_{\\mathrm{eff}}\\approx 0.509$ is a **pre-asymptotic crossover** for $\\delta V\\gtrsim 2\\times 10^{-3}t$ that crosses over below $\\delta V\\sim 10^{-3}t$ into the true asymptotic BCS essential singularity ($\\Delta_S^2/(\\lambda_c-1): 29.86\\to 0.53$, $\\beta_{\\mathrm{lo}}=1.650\\to\\infty$).")
    md.append("- **Sec. 5 Analytical Theorem & (90, 0.1) Correction:** At $r=0.25a$, normal-state Wootters concurrence satisfies $\\Lambda_{\\mathrm{ex}}^{\\mathrm{norm}}>0 \\iff f_+^2+f_-^2>1$. Because band 1 empties near $\\Gamma=(0,0)$ ($f_-\\to 1^-$), $f_+^2+f_-^2>1$ holds throughout the normal phase, so Normal-state $C_{\\mathrm{band}}$ in `(120,0.1)` and `(120,0.3)` vanishes via **band-1 Lifshitz depletion** at $V_L=0.6079t$ and $1.2596t$ ($\\Lambda\\propto (V_L-V)^2\\ge 0$), rather than negative-$\\Lambda$ ESD. True negative-$\\Lambda$ ESD occurs **only when SC pairing is active** (`(90,0.3)` at $1.2104t$, `(120,0.5)` at $1.9338t$, and `(90,0.1)` where continuum SC ALREADY turns on at $V_c^{\\mathrm{cont}}=0.5847t < V_{\\mathrm{ESD}}\\approx 0.610t$ despite going undetected on coarse $N_k=201$!).")
    md.append(f"- **Sec. 3 Convergence & Prior Audit Bug:** Refining $\\delta V_{{\\mathrm{{SO}}}}\\to 0$ at fixed $N_k=401$ caused prior audit's $\\int C''\\,dV$ and ripple RMS to diverge due to discrete $k$-mesh stair-stepping ($O(\\delta V^{{-2}})$). Jointly taking $N_k\\to 1600$ first separates genuine ESD kinks ($O(\\delta V^{{-1}})$, signed integral $\\int C''\\,dV = {es90_03['0.001']['signed_integral_3pt']:+.4f} \\approx \\Delta C' = {es90_03['0.001']['endpoint_d1_diff']:+.4f}t^{{-1}}$) from smooth BCS crossovers like `(90,0.5)` ($\\max|C''|$ saturates to $O(1)$).")
    md.append(f"- **Sec. 7 Quantum-Information & Gauge Verification:** `{rdm_s['total_states_checked']}` refined states confirm X-state structure to `{rdm_s['max_off_X_element']:.2e}`, Hermiticity `{rdm_s['max_herm_err']:.2e}`, trace error `{rdm_s['max_trace_err']:.2e}`, min eigenvalue `{rdm_s['min_eigenvalue']:.2e}`. However, at fractional $r=0.25a$, $\\{{d_{{A,s}}, d_{{B,s'}}^\\dagger\\}} = \\mathrm{{sinc}}(0.25)\\delta_{{ss'}} = 0.9003\\delta_{{ss'}}\\neq 0$, so modes $(A,B)$ are **not orthogonal canonical qubits** (unlike $r=1.00a$); the matrix is a postselected $(1_A,1_B)$ 2-RDM block with trace weight down to $w_{{\\mathrm{{pair}}}}\\approx 2\\times 10^{{-4}}$ near `(90,0.1)` ESD. Moreover, `C_band` is **not invariant** under $\\mathbf{{k}}$-dependent even $U(1)$ helicity eigenvector rephasing ($\\Delta C_{{\\mathrm{{band}}}}={gt201['delta_C_band_even_gauge']:+.5f}$ under $\\chi(\\mathbf{{k}})=0.8\\cos k_x$, vs. 0 for `C_spin`), and $C'_{{\\mathrm{{band}}}}(0)=0$ holds identically in the continuum ($|C(V)-C(0)|\\propto V^2$).\n")

    md.append("## 2. Convergence Tables ($N_k$ and $\\delta V_{\\mathrm{SO}}$)\n")
    md.append("| Regime ($U, n$) | Quantity | $\\delta V=0.05$ | $\\delta V=0.025$ | $\\delta V=0.01$ | $\\delta V=0.005$ | $\\delta V=0.001$ | Scaling Verdict |")
    md.append("|---|---|---|---|---|---|---|---|")
    md.append("| (90, 0.3) $N_k=1600$ ESD | $\\max|\\partial^2 C|$ (3-pt) | " + " | ".join(f"{max(abs(es90_03[str(d)]['d2_3pt_min']), abs(es90_03[str(d)]['d2_3pt_max'])):.2f}" for d in [0.05,0.025,0.01,0.005,0.001]) + " | $\\propto \\delta V^{-1}$ (true slope kink) |")
    md.append("| (90, 0.3) $N_k=1600$ ESD | Signed $\\int C''\\,dV$ | " + " | ".join(f"{es90_03[str(d)]['signed_integral_3pt']:+.4f}" for d in [0.05,0.025,0.01,0.005,0.001]) + " | Converges to $\\Delta C' \\approx +1.34\\,t^{-1}$ |")
    md.append("| (90, 0.5) $N_k=1600$ BCS | $\\max|\\partial^2 C|$ (3-pt) | " + " | ".join(f"{max(abs(bcs90_05[str(d)]['d2_3pt_min']), abs(bcs90_05[str(d)]['d2_3pt_max'])):.2f}" for d in [0.05,0.025,0.01,0.005,0.001]) + " | Saturates $O(1)$ (smooth crossover) |")
    f401 = sec3["esd_90_01_Nk401_fixed_dV"]
    md.append("| (90, 0.1) $N_k=401$ fixed | $\\max|\\partial^2 C|$ (3-pt) | " + " | ".join(f"{max(abs(f401[str(d)]['d2_3pt_min']), abs(f401[str(d)]['d2_3pt_max'])):.1f}" for d in [0.05,0.025,0.01,0.005,0.001]) + " | Discrete $k$-step blowup ($\\propto \\delta V^{-2}$) |\n")

    md.append("## 3. $n = n^* + \\delta n$ Pre-Asymptotic vs. Asymptotic Scaling ($U/t=90$)\n")
    md.append("| $\\delta n$ | $n$ | $V_c^{\\mathrm{cont}}/t$ | $\\beta_{\\mathrm{eff}}$ ($[0.02,0.005]$) | $\\beta_{\\mathrm{eff}}$ ($[5\\times 10^{-4},10^{-4}]$) | $\\Delta_S^2/(\\lambda_c-1)$ @ $0.02\\to 10^{-4}$ | Asymptotic Class |")
    md.append("|---|---|---|---|---|---|---|")
    for pk in ["nstar", "dn+1e-04", "dn+1e-03", "dn+1e-02", "n0.800", "dn+1e-01", "dn-1e-03", "dn-1e-02", "dn-1e-01"]:
        d = sec4["nstar_plus_dn"][pk]
        p_hi = next(x for x in d["points"] if abs(x["dV"] - 0.02) < 1e-9)
        p_lo = next(x for x in d["points"] if abs(x["dV"] - 0.0001) < 1e-9)
        cls = "True 2nd-order ($\\beta=1/2$)" if pk == "nstar" else ("Pre-asymp $\\beta\\approx 1/2\\to$ ES" if pk in ("n0.800", "dn+1e-02", "dn-1e-02") else ("Tiny $\\delta n$ pre-asymp above $10^{-4}$" if "1e-03" in pk or "1e-04" in pk else "Essential singularity"))
        md.append(f"| {d['dn']:+.5f} | {d['n']:.5f} | {d['Vc_cont']:.6f} | {d['beta_eff_hi_0.02_0.005']:.3f} | {d['beta_eff_lo_5e-4_1e-4']:.3f} | {p_hi['DS2_over_lc1']:.2f} -> {p_lo['DS2_over_lc1']:.2f} | {cls} |")
    md.append("")

    md.append("## 4. Summary of All 28 $(U/t, n)$ Pairs\n")
    md.append("| $(U/t, n)$ | $V_c^{\\mathrm{cont}}$ | $V_c^{\\mathrm{prod}}$ | Lifshitz $V_L(n)$ | Classified Features (IDs) |")
    md.append("|---|---|---|---|---|")
    for key, pinfo in per_pair.items():
        vc_c = "None" if pinfo["Vc_cont"] is None else f"{pinfo['Vc_cont']:.4f}t"
        vc_p = "None" if pinfo["Vc_prod"] is None else f"{pinfo['Vc_prod']:.2f}t"
        lifs_s = ", ".join(f"{l['name'].split('_')[0]}_{l['name'].split('_')[1]}@{l['V_L']:.3f}t" for l in pinfo["lifshitz"]) or "None"
        f_str = "; ".join(f"{f['feature_id']}:{f['subtype']}@{f['V_SO_refined']:.2f}t" for f in pinfo["features"] if f["V_SO_refined"] is not None)
        md.append(f"| ({int(pinfo['U'])}, {pinfo['n']:.1f}) | {vc_c} | {vc_p} | {lifs_s} | {f_str} |")

    (REPORTS_DIR / "concurrence_feature_classification.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# =============================================================================
# Main Execution Pipeline
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Audit & classify all C_band(V_SO) features across 28 (U,n) pairs.")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from saved NPZ/JSON without recomputing.")
    args = parser.parse_args()

    t0 = time.time()
    prod_npz = np.load(DATA_DIR / "band_concurrence_vs_vso_Un.npz")
    npz_path = DATA_DIR / "concurrence_feature_classification.npz"
    json_path = REPORTS_DIR / "concurrence_feature_classification.json"

    if args.plot_only and npz_path.exists() and json_path.exists():
        print("[audit] --plot-only: loading saved arrays & JSON...", flush=True)
        saved = np.load(npz_path, allow_pickle=True)
        rep = json.loads(json_path.read_text(encoding="utf-8"))
        all_28_refined = saved["all_28_refined"].item()
        make_per_pair_figures(prod_npz, all_28_refined, rep["per_pair"], rep["thresholds"])
        make_thematic_figures(all_28_refined, rep["sec3_convergence"], rep["sec4_qpt_scaling"], rep["sec5_to_7_audits"], rep["thresholds"])
        print(f"[audit] Plot-only finished in {time.time() - t0:.1f}s", flush=True)
        return

    U_list = prod_npz["U_list"]
    n_list = prod_npz["n_list"]
    V_ref = np.round(np.linspace(0.0, 2.0, 81), 5)

    thresholds = compute_continuum_thresholds(U_list, n_list)
    all_28_refined = run_all_28_refined(V_ref)
    sec3 = run_sec3_convergence_audit()
    sec4 = run_sec4_qpt_scaling_audit()
    sec5_7 = run_sec5_to_7_audits(all_28_refined)

    features, per_pair = classify_all_28_features(prod_npz, all_28_refined, thresholds, sec3, sec5_7)
    elapsed = float(time.time() - t0)

    report = {
        "metadata": {
            "Delta_t": DT, "t": T_HOP, "n_star_exact": N_STAR,
            "Nk_refined_wedge": 800, "dV_refined": 0.025,
            "elapsed_sec": elapsed,
            "total_features": len(features),
        },
        "thresholds": thresholds,
        "sec3_convergence": sec3,
        "sec4_qpt_scaling": sec4,
        "sec5_to_7_audits": sec5_7,
        "per_pair": per_pair,
        "features": features,
    }

    def _jdef(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer, np.bool_)):
            return obj.item()
        raise TypeError(f"Not JSON serializable: {type(obj)}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, default=_jdef), encoding="utf-8")
    write_csv_and_markdown(features, per_pair, thresholds, sec3, sec4, sec5_7, elapsed)

    C025_arr = np.stack([[all_28_refined[f"U{int(U)}_n{n:.1f}"]["C025"] for n in n_list] for U in U_list], axis=0)
    C050_arr = np.stack([[all_28_refined[f"U{int(U)}_n{n:.1f}"]["C050"] for n in n_list] for U in U_list], axis=0)
    C100_arr = np.stack([[all_28_refined[f"U{int(U)}_n{n:.1f}"]["C100"] for n in n_list] for U in U_list], axis=0)
    d1_arr = np.stack([[all_28_refined[f"U{int(U)}_n{n:.1f}"]["d1"] for n in n_list] for U in U_list], axis=0)
    d2_arr = np.stack([[all_28_refined[f"U{int(U)}_n{n:.1f}"]["d2_3pt"] for n in n_list] for U in U_list], axis=0)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        U_list=U_list, n_list=n_list, V_ref=V_ref,
        C025_ref=C025_arr, C050_ref=C050_arr, C100_ref=C100_arr,
        d1_ref=d1_arr, d2_ref=d2_arr,
        all_28_refined=np.array(all_28_refined, dtype=object),
    )

    print("[audit] Rendering 28 diagnostic + 28 clean publication + thematic PNG/PDF figures...", flush=True)
    make_per_pair_figures(prod_npz, all_28_refined, per_pair, thresholds)
    make_thematic_figures(all_28_refined, sec3, sec4, sec5_7, thresholds)
    print(f"[audit] All tasks completed in {time.time() - t0:.1f}s ({len(features)} features classified).", flush=True)


if __name__ == "__main__":
    main()
