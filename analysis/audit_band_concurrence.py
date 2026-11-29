#!/usr/bin/env python3
"""Rigorous physical, mathematical, and numerical validation audit of the
helicity (band-basis) concurrence results across Issues 1--5.

Produces:
  - data/band_concurrence_audit.npz
  - reports/band_concurrence_audit.json
  - figs/audit_issue1_U90_n03_esd_revival.png
  - figs/audit_issue2_qpt_scaling.png
  - figs/audit_issue3_convergence.png
  - figs/audit_issue4_5_gaps_and_symmetry.png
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
from scipy.optimize import fsolve

import fast_solver as fs
import helicity_density_matrix as hdm
from analysis.run_n_dependence_protocols import CachedStates, DT

FIGS = ROOT / "figs"
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
for d in (FIGS, DATA, REPORTS):
    d.mkdir(exist_ok=True)

R025 = np.array([[0.25, 0.0]], dtype=float)
YY = np.kron(hdm.PAULI_Y, hdm.PAULI_Y)


def exact_cont_gap(D0: float, DS: float, mu: float, eps: np.ndarray) -> tuple[float, float]:
    """Exact continuum minimum quasiparticle gap min_{k,s} E_{k,s} and D_FS."""
    a = -DS / 4.0
    eps_opt = (mu - a * D0) / (1.0 + a * a)
    vals = []
    for s in (0, 1):
        emin, emax = float(eps[..., s].min()), float(eps[..., s].max())
        ec = float(np.clip(eps_opt, emin, emax))
        vals.append(float(np.hypot(D0 + a * ec, ec - mu)))
    return min(vals), float(D0 + a * mu)


def wootters_lambda(rho: np.ndarray) -> tuple[float, np.ndarray]:
    """Return unclipped Wootters Lambda = l1 - l2 - l3 - l4 and sorted roots."""
    ev = np.linalg.eigvals(rho @ YY @ rho.conj() @ YY)
    roots = np.sort(np.sqrt(np.clip(ev.real, 0.0, None)))[::-1]
    lam = float(roots[0] - np.sum(roots[1:]))
    return lam, roots


def solve_point(
    eps: np.ndarray,
    kern: np.ndarray,
    KX: np.ndarray,
    KY: np.ndarray,
    ssin: np.ndarray,
    nk: int,
    U: float,
    n: float,
    prev: np.ndarray | None = None,
    extra_seeds: list[list[float]] | None = None,
    phase025: np.ndarray | None = None,
) -> dict:
    """Solve for the lowest-energy BdG state and extract all physical/RDM observables."""
    nrm = fs.normal_state(eps, n)
    lc, lg, v = fs.lambda_exact_and_matrix(eps, kern, nk, DT, nrm["mu"], U)
    if prev is None and U >= 50.0 and lg < 0.990 and lc < 0.990 and not extra_seeds:
        nontriv = []
    else:
        seeds: list[list[float]] = []
        if prev is not None:
            seeds.append([float(prev[0]), float(prev[1]), float(prev[2])])
        if extra_seeds:
            seeds.extend(extra_seeds)
        seeds.extend([
            [0.3, -0.4, nrm["mu"]],
            [0.9, -1.9, nrm["mu"]],
            [0.03 * v[0], 0.03 * v[1], nrm["mu"]],
        ])
        _, nontriv = fs.solve_all(eps, kern, nk, DT, n, seeds, tol=1e-10, early=1)
    best = None
    best_dE = 0.0
    for cand in nontriv:
        eS, _, _ = fs.sc_energy(cand, eps, nk, n)
        res = float(np.max(np.abs(fs.residual_fast(cand, eps, kern, nk, DT, n))))
        if res < 1e-9 and (eS - nrm["e"]) < best_dE - 1e-15:
            best_dE = float(eS - nrm["e"])
            best = cand

    sc = best is not None
    if not sc:
        best = np.array([0.0, 0.0, nrm["mu"]], dtype=float)
        best_dE = 0.0

    bdg = fs.bdg_dict(best, eps, KX, KY, ssin)
    N_k, F_k = hdm.momentum_correlators(bdg, basis="band")
    wgt = 1.0 / float(KX.size)
    ph = phase025 if phase025 is not None else np.exp(1j * (KX * 0.25))
    N_A = wgt * np.sum(N_k, axis=(0, 1))
    N_AB = wgt * np.einsum("ij,ijab->ab", ph, N_k)
    F_AB = wgt * np.einsum("ij,ijab->ab", ph.conj(), F_k)
    corr = {
        "N_A": N_A,
        "N_B": N_A.copy(),
        "N_AB": N_AB,
        "N_BA": N_AB.conj().T,
        "F_AB": F_AB,
        "F_BA": -F_AB.T,
    }
    rho, _ = hdm.conditional_two_qubit_density(corr)
    diag = hdm.physical_diagnostics(rho)
    lam_w, roots = wootters_lambda(rho)
    C_band = max(0.0, lam_w)

    n_plus = float(corr["N_A"][0, 0].real)
    n_minus = float(corr["N_A"][1, 1].real)
    pol = (n_plus - n_minus) / n

    egap_grid = float(np.min(bdg["E_ks"]))
    egap_cont, d_fs = exact_cont_gap(float(best[0]), float(best[1]), float(best[2]), eps)
    max_gap = float(np.max(np.abs(bdg["Delta_ks"])))

    return {
        "sc": sc,
        "best": best,
        "dE": best_dE,
        "e_GS": float(nrm["e"] + best_dE),
        "e_N": float(nrm["e"]),
        "mu_N": float(nrm["mu"]),
        "mu": float(best[2]),
        "D0": float(best[0]),
        "DS": float(best[1]),
        "amp": float(np.hypot(best[0], best[1])),
        "D_FS": float(d_fs),
        "Egap_grid": egap_grid,
        "Egap_cont": float(egap_cont),
        "max_gap": max_gap,
        "lam_cont": float(lc),
        "lam_grid": float(lg),
        "n_plus": n_plus,
        "n_minus": n_minus,
        "pol": float(pol),
        "C_band": float(C_band),
        "Lambda_W": float(lam_w),
        "wootters_roots": roots,
        "abs_NAB_pp": float(abs(corr["N_AB"][0, 0])),
        "abs_NAB_mm": float(abs(corr["N_AB"][1, 1])),
        "abs_FAB_pp": float(abs(corr["F_AB"][0, 0])),
        "abs_FAB_mm": float(abs(corr["F_AB"][1, 1])),
        "rho_01_01": float(rho[1, 1].real),
        "rho_01_10": float(abs(rho[1, 2])),
        "rho_00_11": float(abs(rho[0, 3])),
        "rho_00_00": float(rho[0, 0].real),
        "rho_11_11": float(rho[3, 3].real),
        "trace_err": diag["trace_error"],
        "herm_err": diag["hermiticity_error"],
        "min_eval": diag["minimum_eigenvalue"],
        "e1_min": float(eps[..., 1].min()),
    }


def scan_desc(U: float, n: float, vsos: np.ndarray, nk: int) -> list[dict]:
    """Scan vsos descending so SC continuation stays smoothly locked down to V_c."""
    prev = None
    out = []
    for vso in vsos[::-1]:
        sk, ssin, eps, KX, KY, _ = fs.make_grid(nk, Vso=float(vso), periodic=True)
        kern = fs.kernel_array(sk, ssin, U, DT, float(vso))
        row = solve_point(eps, kern, KX, KY, ssin, nk, U, n, prev=prev)
        row["V_SO"] = float(vso)
        prev = row["best"] if row["sc"] else None
        out.append(row)
    return out[::-1]


def sym_wedge(Nk: int, U: float, Vso: float, t: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1/8 BZ C4v symmetry-reduced grid for even Nk."""
    M = Nk // 2
    k1 = np.linspace(0.0, np.pi, M + 1)
    w1 = np.full(M + 1, 2.0)
    w1[0] = 1.0
    w1[-1] = 1.0
    ix, iy = np.tril_indices(M + 1)
    kx, ky = k1[ix], k1[iy]
    w = w1[ix] * w1[iy] * np.where(ix != iy, 2.0, 1.0) / float(Nk * Nk)
    ssin = np.sqrt(np.sin(kx) ** 2 + np.sin(ky) ** 2)
    sk = 0.5 * (np.cos(kx) + np.cos(ky))
    eps = np.empty((len(kx), 2))
    eps[..., 0] = -2.0 * t * (np.cos(kx) + np.cos(ky)) - 2.0 * Vso * ssin
    eps[..., 1] = -2.0 * t * (np.cos(kx) + np.cos(ky)) + 2.0 * Vso * ssin
    s_prime = np.array([1.0, -1.0])
    kern = U + 8.0 * DT * sk[:, None] + 4.0 * (DT / t) * Vso * s_prime[None, :] * ssin[:, None]
    return eps, kern, w


def solve_wedge_line(U: float, n: float, vsos: np.ndarray, Nk: int = 1600) -> list[dict]:
    """High-resolution continuum-limit solver on 1/8 C4v wedge."""
    prev = None
    rows = []
    for vso in vsos[::-1]:
        eps, kern, w = sym_wedge(Nk, U, float(vso))
        flat_e = np.concatenate([eps[:, 0], eps[:, 1]])
        flat_w = np.concatenate([w, w])
        idx = np.argsort(flat_e)
        es, ws = flat_e[idx], flat_w[idx]
        cw = np.cumsum(ws)
        j = int(np.searchsorted(cw, n))
        muN = float(0.5 * (es[max(0, j - 1)] + es[min(len(es) - 1, j)]) if abs(cw[max(0, j - 1)] - n) < 1e-12 else es[min(len(es) - 1, j)])
        xiN = eps - muN
        eN = float(0.5 * np.sum(w[:, None] * (xiN - np.abs(xiN))) + muN * n)
        J2 = float(np.sum(w[:, None] * np.abs(xiN)))
        lc = float(DT * DT * J2 / (U - 4.0 * DT * muN)) if (U - 4.0 * DT * muN) > 0 else np.inf

        def res(x):
            D0, DS, mu = x
            Dks = D0 - (DS / 4.0) * eps
            xi = eps - mu
            E = np.clip(np.sqrt(Dks * Dks + xi * xi), 1e-13, None)
            DoE = Dks / E
            return np.array([
                D0 + 0.25 * np.sum(w[:, None] * kern * DoE),
                DS + 2.0 * DT * np.sum(w[:, None] * DoE),
                0.5 * np.sum(w[:, None] * xi / E) - (1.0 - n),
            ])

        def jac(x):
            D0, DS, mu = x
            Dks = D0 - (DS / 4.0) * eps
            xi = eps - mu
            E = np.clip(np.sqrt(Dks * Dks + xi * xi), 1e-13, None)
            E3 = E * E * E
            x2E3 = (xi * xi) / E3
            DxE3 = (Dks * xi) / E3
            return np.array([
                [1.0 + 0.25 * np.sum(w[:, None] * kern * x2E3), 0.25 * np.sum(w[:, None] * kern * (-eps / 4.0) * x2E3), 0.25 * np.sum(w[:, None] * kern * DxE3)],
                [2.0 * DT * np.sum(w[:, None] * x2E3), 1.0 + 2.0 * DT * np.sum(w[:, None] * (-eps / 4.0) * x2E3), 2.0 * DT * np.sum(w[:, None] * DxE3)],
                [-0.5 * np.sum(w[:, None] * DxE3), 0.5 * np.sum(w[:, None] * DxE3 * eps / 4.0), -0.5 * np.sum(w[:, None] * Dks * Dks / E3)],
            ])

        seeds = [list(prev)] if prev is not None else []
        if prev is None and lc < 0.992:
            seeds = []
        else:
            seeds += [[0.3, -0.5, muN], [0.05, -0.1, muN], [0.003, -0.005, muN], [1e-4, -3e-4, muN], [0.24, 1.8, muN]]
        best = None
        best_dE = 0.0
        for s in seeds:
            sol, _, _, _ = fsolve(res, np.array(s, float), fprime=jac, full_output=True, xtol=1e-12, maxfev=300)
            if float(np.max(np.abs(res(sol)))) < 1e-9 and np.hypot(sol[0], sol[1]) > 1e-8:
                D0, DS, mu = sol
                Dks = D0 - (DS / 4.0) * eps
                xi = eps - mu
                E = np.clip(np.sqrt(Dks * Dks + xi * xi), 1e-13, None)
                eS = float(0.5 * np.sum(w[:, None] * (xi - E + Dks * Dks / (2.0 * E))) + mu * n)
                if eS - eN < best_dE:
                    best_dE = eS - eN
                    best = sol
            if best is not None and prev is not None and s is seeds[0]:
                break
        if best is not None:
            prev = best
            dfs = abs(float(best[0] - best[1] * best[2] / 4.0))
            amp = float(np.hypot(best[0], best[1]))
            rows.append(dict(V_SO=float(vso), sc=True, lc=lc, lam_cont=lc, dE=best_dE, D0=float(best[0]), DS=float(best[1]), mu=float(best[2]), amp=amp, D_FS=dfs))
        else:
            prev = None
            rows.append(dict(V_SO=float(vso), sc=False, lc=lc, lam_cont=lc, dE=0.0, D0=0.0, DS=0.0, mu=muN, amp=0.0, D_FS=0.0))
    return rows[::-1]


def fd4_central(y: np.ndarray, h: float) -> np.ndarray:
    """4th-order central first derivative (2nd-order at 2-pt boundary)."""
    d = np.gradient(y, h, edge_order=2)
    if len(y) >= 5:
        d[2:-2] = (-y[4:] + 8.0 * y[3:-1] - 8.0 * y[1:-3] + y[:-4]) / (12.0 * h)
    return d


def fd4_second(y: np.ndarray, h: float) -> np.ndarray:
    """4th-order central second derivative (2nd-order at boundary)."""
    d2 = np.gradient(np.gradient(y, h, edge_order=2), h, edge_order=2)
    if len(y) >= 5:
        d2[2:-2] = (-y[4:] + 16.0 * y[3:-1] - 30.0 * y[2:-2] + 16.0 * y[1:-3] - y[:-4]) / (12.0 * h * h)
    return d2


def extract_rows(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=float)


def main() -> None:
    t0 = time.time()
    report: dict = {}

    # ------------------------------------------------------------------
    # ISSUE 1: U=90, n=0.3 detailed anatomy at Nk=201, 401, 601
    # ------------------------------------------------------------------
    print("[audit] Issue 1: U=90, n=0.3 scans (Nk=201, 401, 601)...", flush=True)
    v_i1_401 = np.round(np.arange(0.90, 1.551, 0.005), 5)
    v_i1_601 = np.round(np.arange(1.00, 1.501, 0.01), 5)
    v_i1_201 = np.round(np.arange(0.90, 1.551, 0.005), 5)
    i1_201 = scan_desc(90.0, 0.3, v_i1_201, 201)
    i1_401 = scan_desc(90.0, 0.3, v_i1_401, 401)
    i1_601 = scan_desc(90.0, 0.3, v_i1_601, 601)

    # Locate exact thresholds on Nk=401 and Nk=601
    def _zero_cross(vs, y):
        crosses = []
        for k in range(len(vs) - 1):
            if (y[k] > 0 >= y[k + 1]) or (y[k] <= 0 < y[k + 1]):
                frac = -y[k] / (y[k + 1] - y[k]) if y[k + 1] != y[k] else 0.0
                crosses.append(float(vs[k] + frac * (vs[k + 1] - vs[k])))
        return crosses

    vs4 = extract_rows(i1_401, "V_SO")
    lam4 = extract_rows(i1_401, "Lambda_W")
    esd_rev_401 = _zero_cross(vs4, lam4)
    lc4 = extract_rows(i1_401, "lam_cont")
    vc_cont_401 = _zero_cross(vs4, lc4 - 1.0)
    muN4 = extract_rows(i1_401, "mu_N")
    e1m4 = extract_rows(i1_401, "e1_min")
    vlif_401 = _zero_cross(vs4, muN4 - e1m4)

    vs6 = extract_rows(i1_601, "V_SO")
    lam6 = extract_rows(i1_601, "Lambda_W")
    esd_rev_601 = _zero_cross(vs6, lam6)
    lc6 = extract_rows(i1_601, "lam_cont")
    vc_cont_601 = _zero_cross(vs6, lc6 - 1.0)

    # Also summarize ALL ESD cases in the original 4x7x41 sweep
    orig = np.load(DATA / "band_concurrence_vs_vso_Un.npz")
    orig_esd = []
    for iu, U_val in enumerate(orig["U_list"]):
        for in_, n_val in enumerate(orig["n_list"]):
            c0 = orig["C_band"][iu, in_, :, 0]
            scm = orig["sc_mask"][iu, in_, :]
            esd_idx = np.where(c0 <= 1e-12)[0]
            if len(esd_idx):
                sc_on = np.where(scm)[0]
                vc_grid = float(orig["V_SO"][sc_on[0]]) if len(sc_on) else None
                esd_v = [float(orig["V_SO"][k]) for k in esd_idx]
                esd_sc = [bool(scm[k]) for k in esd_idx]
                orig_esd.append({
                    "U": float(U_val),
                    "n": float(n_val),
                    "Vc_grid_Nk201": vc_grid,
                    "V_ESD_start": esd_v[0],
                    "V_ESD_end": esd_v[-1],
                    "SC_at_ESD_start": esd_sc[0],
                    "any_SC_inside_ESD": any(esd_sc),
                    "revived": bool(esd_idx[-1] < len(c0) - 1 and c0[esd_idx[-1] + 1] > 0),
                    "V_rev_grid": float(orig["V_SO"][esd_idx[-1] + 1]) if esd_idx[-1] < len(c0) - 1 else None,
                })

    report["issue1"] = {
        "U90_n03_Nk401": {
            "Vc_cont_lam1": vc_cont_401[0] if vc_cont_401 else None,
            "V_Lif_muN_eq_e1min": vlif_401[0] if vlif_401 else None,
            "V_ESD_and_V_rev_Lambda0": esd_rev_401,
            "min_Lambda_W": float(np.min(lam4)),
            "V_at_min_Lambda_W": float(vs4[int(np.argmin(lam4))]),
            "at_V125": next(r for r in i1_401 if abs(r["V_SO"] - 1.25) < 1e-6),
        },
        "U90_n03_Nk601": {
            "Vc_cont_lam1": vc_cont_601[0] if vc_cont_601 else None,
            "V_ESD_and_V_rev_Lambda0": esd_rev_601,
            "at_V125": next(r for r in i1_601 if abs(r["V_SO"] - 1.25) < 1e-6),
        },
        "all_ESD_cases_in_production_grid": orig_esd,
    }

    # ------------------------------------------------------------------
    # ISSUE 2: QPT energy, critical exponent beta, and n* = 7/9 dichotomy
    # ------------------------------------------------------------------
    print("[audit] Issue 2: QPT thermodynamics & scaling fits...", flush=True)
    # Near n* = 7/9: U=90, n=0.8 (dv=0.002) and U=120, n=0.8 (dv=0.002) at Nk=401 & 601
    v_90_08 = np.round(np.arange(1.110, 1.2301, 0.002), 5)
    v_120_08 = np.round(np.arange(1.740, 1.8601, 0.002), 5)
    i2_90_08_401 = scan_desc(90.0, 0.8, v_90_08, 401)
    i2_120_08_401 = scan_desc(120.0, 0.8, v_120_08, 401)
    v_90_08_601 = np.round(np.arange(1.120, 1.2001, 0.004), 5)
    i2_90_08_601 = scan_desc(90.0, 0.8, v_90_08_601, 601)

    def fit_beta_powerlaw(rows: list[dict], v_win: float = 0.04) -> dict:
        vs = extract_rows(rows, "V_SO")
        amps = extract_rows(rows, "amp")
        lcs = extract_rows(rows, "lam_cont")
        dEs = extract_rows(rows, "dE")
        # Continuum V_c from lam_cont = 1
        vc_idx = int(np.where(lcs >= 1.0)[0][0])
        frac = (1.0 - lcs[vc_idx - 1]) / (lcs[vc_idx] - lcs[vc_idx - 1])
        vc_lc = float(vs[vc_idx - 1] + frac * (vs[vc_idx] - vs[vc_idx - 1]))
        # Linear fit of amp^2 vs V_SO in [vc_lc + 0.004, vc_lc + v_win]
        mask_fit = (amps > 0.05) & (vs >= vc_lc + 0.003) & (vs <= vc_lc + v_win)
        slope, intercept = np.polyfit(vs[mask_fit], amps[mask_fit] ** 2, 1)
        vc_amp2 = float(-intercept / slope)
        # Log-log fit of amp vs (V - vc_amp2)
        mask_ll = (amps > 0.05) & (vs > vc_amp2 + 0.003) & (vs <= vc_amp2 + v_win)
        beta_fit, c_ll = np.polyfit(np.log(vs[mask_ll] - vc_amp2), np.log(amps[mask_ll]), 1)
        # Check dE scaling: log|dE| vs log(V - vc_amp2) (expect 2.0 for beta=1/2)
        gamma_e, _ = np.polyfit(np.log(vs[mask_ll] - vc_amp2), np.log(np.abs(dEs[mask_ll])), 1)
        return {
            "Vc_lam_cont": vc_lc,
            "Vc_amp2_intercept": vc_amp2,
            "beta_loglog": float(beta_fit),
            "dE_power_loglog": float(gamma_e),
            "amp2_r2": float(1.0 - np.sum((amps[mask_fit] ** 2 - (slope * vs[mask_fit] + intercept)) ** 2) / np.sum((amps[mask_fit] ** 2 - np.mean(amps[mask_fit] ** 2)) ** 2)),
        }

    # Away from n*: U=90, n=0.3 and n=0.5 on Nk=1600 C4v wedge to verify essential singularity
    w_90_03 = solve_wedge_line(90.0, 0.3, np.round(np.arange(1.02, 1.321, 0.015), 5), Nk=1600)
    w_90_05 = solve_wedge_line(90.0, 0.5, np.round(np.arange(1.22, 1.381, 0.01), 5), Nk=1600)
    w_90_08 = solve_wedge_line(90.0, 0.8, np.round(np.arange(1.12, 1.221, 0.005), 5), Nk=1600)

    # Fit log|D_FS| vs 1/(lc - 1) for w_90_03 in exponential tail [1.05..1.18]
    tail_03 = [r for r in w_90_03 if r["sc"] and 1.003 < r["lc"] < 1.045]
    x_inv = np.array([1.0 / (r["lc"] - 1.0) for r in tail_03])
    y_log = np.array([np.log(r["D_FS"]) for r in tail_03])
    slope_es, int_es = np.polyfit(x_inv, y_log, 1) if len(x_inv) >= 3 else (0.0, 0.0)
    r2_es = float(1.0 - np.sum((y_log - (slope_es * x_inv + int_es)) ** 2) / np.sum((y_log - np.mean(y_log)) ** 2)) if len(x_inv) >= 3 else 0.0

    # Check finite jump in d^2 e_GS / dV_SO^2 at U=90, n=0.8
    vs_90_08 = extract_rows(i2_90_08_401, "V_SO")
    eGS_90_08 = extract_rows(i2_90_08_401, "e_GS")
    eN_90_08 = extract_rows(i2_90_08_401, "e_N")
    de_sc = fd4_central(eGS_90_08, 0.002)
    de_n = fd4_central(eN_90_08, 0.002)
    d2e_sc = fd4_second(eGS_90_08, 0.002)
    d2e_n = fd4_second(eN_90_08, 0.002)
    # One-sided d2e/dV^2 just below vs just above V_c (at 1.132 vs 1.144..1.156)
    idx_pre = (vs_90_08 >= 1.116) & (vs_90_08 <= 1.132)
    idx_post = (vs_90_08 >= 1.144) & (vs_90_08 <= 1.160)

    report["issue2"] = {
        "n_star_exact": float(1.0 - 1.0 / DT),
        "U90_n08_Nk401_fit": fit_beta_powerlaw(i2_90_08_401),
        "U90_n08_Nk601_fit": fit_beta_powerlaw(i2_90_08_601),
        "U120_n08_Nk401_fit": fit_beta_powerlaw(i2_120_08_401),
        "U90_n08_d2e_jump": {
            "d2e_N_below_Vc_mean": float(np.mean(d2e_n[idx_pre])),
            "d2e_SC_above_Vc_mean": float(np.mean(d2e_sc[idx_post])),
            "d2e_N_above_Vc_mean": float(np.mean(d2e_n[idx_post])),
            "jump_d2e_SC_minus_N": float(np.mean(d2e_sc[idx_post] - d2e_n[idx_post])),
        },
        "U90_n03_Nk1600_essential_singularity": {
            "slope_logDFS_vs_inv_lam_minus_1": float(slope_es),
            "r2_essential_singularity": r2_es,
            "n_points": len(tail_03),
        },
        "U90_n08_Nk1600_fit": fit_beta_powerlaw(w_90_08),
    }

    # ------------------------------------------------------------------
    # ISSUE 3: Nk convergence (201, 401, 601, 801) & dV_SO scaling (0.05..0.005)
    # ------------------------------------------------------------------
    print(f"[audit] Issue 3 ({time.time()-t0:.1f}s): Nk convergence & dV_SO peak/oscillation scaling...", flush=True)
    # 3A. Normal-state oscillation amplitude at U=90, n=0.8, V_SO in [0.75, 1.05] (dv=0.05) across Nk=201,401,601,801
    v_norm_win = np.round(np.arange(0.70, 1.101, 0.05), 4)
    norm_osc_by_nk = {}
    for nk in (201, 401, 601, 801):
        rows = scan_desc(90.0, 0.8, v_norm_win, nk)
        c = extract_rows(rows, "C_band")
        d1 = np.gradient(c, 0.05, edge_order=2)
        d2 = np.gradient(d1, 0.05, edge_order=2)
        # Smooth cubic polynomial baseline to isolate discrete-k Fermi-surface ripple in d2
        poly2 = np.polyval(np.polyfit(v_norm_win, c, 3), v_norm_win)
        d2_base = np.gradient(np.gradient(poly2, 0.05, edge_order=2), 0.05, edge_order=2)
        rms_ripple = float(np.sqrt(np.mean((d2[1:-1] - d2_base[1:-1]) ** 2)))
        norm_osc_by_nk[str(nk)] = {
            "C_at_090": float(c[4]),
            "d2_at_090": float(d2[4]),
            "d2_ripple_rms": rms_ripple,
            "C_vals": c.tolist(),
            "d2_vals": d2.tolist(),
        }

    # 3B. Grid convergence across Nk=201,401,601,801 at U=30 n=0.1 (smooth SC) and U=90 n=0.1 (ESD+revival)
    print(f"[audit] Issue 3B ({time.time()-t0:.1f}s): U=30 & U=90 Nk convergence...", flush=True)
    v_30_01 = np.round(np.arange(0.20, 0.801, 0.05), 4)
    v_90_01 = np.round(np.arange(0.40, 1.401, 0.05), 4)
    conv_30_01 = {}
    conv_90_01 = {}
    for nk in (201, 401, 601, 801):
        print(f"  [3B] Nk={nk} ({time.time()-t0:.1f}s)...", flush=True)
        r30 = scan_desc(30.0, 0.1, v_30_01, nk)
        c30 = extract_rows(r30, "C_band")
        d1_30 = np.gradient(c30, 0.05, edge_order=2)
        d2_30 = np.gradient(d1_30, 0.05, edge_order=2)
        conv_30_01[str(nk)] = {
            "C_030": float(c30[2]), "d1_030": float(d1_30[2]), "d2_050": float(d2_30[6]),
            "D0_030": float(r30[2]["D0"]), "mu_030": float(r30[2]["mu"]),
        }
        r90 = scan_desc(90.0, 0.1, v_90_01, nk)
        c90 = extract_rows(r90, "C_band")
        d1_90 = np.gradient(c90, 0.05, edge_order=2)
        d2_90 = np.gradient(d1_90, 0.05, edge_order=2)
        conv_90_01[str(nk)] = {
            "min_d1": float(np.min(d1_90)), "max_d2": float(np.max(d2_90)),
            "min_d2": float(np.min(d2_90)), "C_140": float(c90[-1]),
            "pol_055": float(r90[3]["pol"]),
        }

    # 3C. Step-size scaling dV in {0.05, 0.025, 0.01, 0.005} at Nk=401 around:
    #   (i) ESD corner (U=90, n=0.1, V in [0.40, 0.80]),
    #  (ii) QPT pairing kink (U=90, n=0.8, V in [0.95, 1.35]),
    # (iii) Normal window (U=90, n=0.8, V in [0.80, 1.10])
    dv_list = [0.05, 0.025, 0.01, 0.005]
    v_esd_fine = np.round(np.arange(0.40, 0.801, 0.005), 5)
    rows_esd_fine = scan_desc(90.0, 0.1, v_esd_fine, 401)
    v_qpt_fine = np.round(np.arange(0.80, 1.351, 0.005), 5)
    rows_qpt_fine = scan_desc(90.0, 0.8, v_qpt_fine, 401)

    esd_dv_scaling = {}
    qpt_dv_scaling = {}
    for dv in dv_list:
        step = int(round(dv / 0.005))
        # ESD (U=90, n=0.1)
        sub_e = rows_esd_fine[::step]
        vs_e = extract_rows(sub_e, "V_SO")
        c_e = extract_rows(sub_e, "C_band")
        d1_e = np.gradient(c_e, dv, edge_order=2)
        d2_e = np.gradient(d1_e, dv, edge_order=2)
        # Integrated positive spike weight around V=0.60 [0.50, 0.70]
        m_spike = (vs_e >= 0.50 - 1e-9) & (vs_e <= 0.70 + 1e-9)
        pos_mask = m_spike & (d2_e > 0)
        area_e = float(np.sum(d2_e[pos_mask]) * dv)
        # FWHM of positive peak
        pk = float(np.max(d2_e[m_spike]))
        above_half = vs_e[m_spike][d2_e[m_spike] >= 0.5 * pk]
        fwhm_e = float(max(dv, above_half[-1] - above_half[0] + dv)) if len(above_half) else dv
        esd_dv_scaling[str(dv)] = {
            "d1_min": float(np.min(d1_e)),
            "d2_max": pk,
            "V_at_d2_max": float(vs_e[m_spike][int(np.argmax(d2_e[m_spike]))]),
            "positive_spike_area": area_e,
            "approx_width": fwhm_e,
        }

        # QPT (U=90, n=0.8)
        sub_q = rows_qpt_fine[::step]
        vs_q = extract_rows(sub_q, "V_SO")
        c_q = extract_rows(sub_q, "C_band")
        d1_q = np.gradient(c_q, dv, edge_order=2)
        d2_q = np.gradient(d1_q, dv, edge_order=2)
        d1_q4 = fd4_central(c_q, dv)
        d2_q4 = fd4_second(c_q, dv)
        m_q = (vs_q >= 1.05 - 1e-9) & (vs_q <= 1.30 + 1e-9)
        m_norm = (vs_q >= 0.85 - 1e-9) & (vs_q <= 1.05 + 1e-9)
        poly_n = np.polyval(np.polyfit(vs_q[m_norm], c_q[m_norm], 2), vs_q[m_norm])
        d2_poly = np.gradient(np.gradient(poly_n, dv, edge_order=2), dv, edge_order=2)
        norm_rms_dv = float(np.sqrt(np.mean((d2_q[m_norm][1:-1] - d2_poly[1:-1]) ** 2)))
        qpt_dv_scaling[str(dv)] = {
            "d1_min_around_Vc": float(np.min(d1_q[m_q])),
            "d2_min_around_Vc": float(np.min(d2_q[m_q])),
            "d2_max_around_Vc": float(np.max(d2_q[m_q])),
            "d2_fd4_max_around_Vc": float(np.max(d2_q4[m_q])),
            "integrated_d2_across_Vc": float(np.sum(d2_q[m_q]) * dv),
            "normal_d2_ripple_rms": norm_rms_dv,
        }

    # One-sided vs central derivative comparison across V_c for U=90, n=0.8 (dv=0.005)
    vs_qf = extract_rows(rows_qpt_fine, "V_SO")
    c_qf = extract_rows(rows_qpt_fine, "C_band")
    # Normal up to 1.135 (index where V_SO=1.135), SC from 1.140 onward
    idx_vc_left = int(np.argmin(np.abs(vs_qf - 1.135)))
    idx_vc_right = int(np.argmin(np.abs(vs_qf - 1.140)))
    # 2nd-order one-sided first derivative
    d1_left = float((3.0 * c_qf[idx_vc_left] - 4.0 * c_qf[idx_vc_left - 1] + c_qf[idx_vc_left - 2]) / (2.0 * 0.005))
    d1_right = float((-3.0 * c_qf[idx_vc_right] + 4.0 * c_qf[idx_vc_right + 1] - c_qf[idx_vc_right + 2]) / (2.0 * 0.005))
    d1_central_vc = fd4_central(c_qf, 0.005)[idx_vc_right]
    d2_central_vc = fd4_second(c_qf, 0.005)[idx_vc_right]

    report["issue3"] = {
        "normal_osc_by_Nk": norm_osc_by_nk,
        "conv_U30_n01_by_Nk": conv_30_01,
        "conv_U90_n01_by_Nk": conv_90_01,
        "esd_dv_scaling_U90_n01": esd_dv_scaling,
        "qpt_dv_scaling_U90_n08": qpt_dv_scaling,
        "one_sided_at_Vc_U90_n08": {
            "d1_left_Vc_minus": d1_left,
            "d1_right_Vc_plus": d1_right,
            "d1_slope_jump": float(d1_right - d1_left),
            "d1_central_straddling": float(d1_central_vc),
            "d2_central_straddling": float(d2_central_vc),
        },
    }

    # ------------------------------------------------------------------
    # ISSUE 4: Exact continuum gap E_gap across n and nodal line n* = 7/9
    # ------------------------------------------------------------------
    print("[audit] Issue 4: E_gap and nodal line n* = 7/9...", flush=True)
    ns_i4 = np.round(np.arange(0.10, 1.71, 0.05), 4)
    # Add exact n* = 7/9 into the sweep
    ns_i4 = np.unique(np.sort(np.append(ns_i4, round(7.0 / 9.0, 6))))
    i4_u30 = []
    i4_u90 = []
    sk4, ssin4, eps4, KX4, KY4, _ = fs.make_grid(401, Vso=0.5, periodic=True)
    kern30 = fs.kernel_array(sk4, ssin4, 30.0, DT, 0.5)
    kern90 = fs.kernel_array(sk4, ssin4, 90.0, DT, 0.5)
    for n_val in ns_i4:
        r30 = solve_point(eps4, kern30, KX4, KY4, ssin4, 401, 30.0, float(n_val))
        r90 = solve_point(eps4, kern90, KX4, KY4, ssin4, 401, 90.0, float(n_val))
        i4_u30.append({"n": float(n_val), "sc": r30["sc"], "D_FS": r30["D_FS"], "Egap_cont": r30["Egap_cont"], "max_gap": r30["max_gap"], "C_band": r30["C_band"]})
        i4_u90.append({"n": float(n_val), "sc": r90["sc"], "D_FS": r90["D_FS"], "Egap_cont": r90["Egap_cont"], "max_gap": r90["max_gap"], "C_band": r90["C_band"]})

    report["issue4"] = {
        "V_SO_05_U30_scan_by_n": i4_u30,
        "V_SO_05_U90_scan_by_n": i4_u90,
        "nodal_point_U30_nstar": next(x for x in i4_u30 if abs(x["n"] - 7.0 / 9.0) < 1e-4),
    }

    # ------------------------------------------------------------------
    # ISSUE 5: V_SO=0 degeneracy, symmetry, gauge/SU(2) invariance, RDM validity
    # ------------------------------------------------------------------
    print("[audit] Issue 5: V_SO=0 symmetry & gauge checks...", flush=True)
    v_sym = np.array([-0.5, -0.05, -0.01, -0.002, -0.0005, 0.0, 0.0005, 0.002, 0.01, 0.05, 0.5])
    sym_rows = []
    for U_val, n_val, tag in [(30.0, 0.1, "SC_U30_n01"), (90.0, 0.8, "Norm_U90_n08")]:
        c_b_list, c_s_list = [], []
        for vso in v_sym:
            sk, ssin, eps, KX, KY, _ = fs.make_grid(401, Vso=float(vso), periodic=True)
            kern = fs.kernel_array(sk, ssin, U_val, DT, float(vso))
            row = solve_point(eps, kern, KX, KY, ssin, 401, U_val, n_val)
            bdg = fs.bdg_dict(row["best"], eps, KX, KY, ssin)
            c_b_list.append(row["C_band"])
            c_s_list.append(hdm.concurrence(CachedStates(bdg, "spin").rho_stack(R025)[0]))
        max_parity_err = float(np.max(np.abs(np.array(c_b_list) - np.array(c_b_list[::-1]))))
        sym_rows.append({
            "case": tag,
            "V_SO": v_sym.tolist(),
            "C_band": c_b_list,
            "C_spin": c_s_list,
            "max_parity_asymmetry": max_parity_err,
        })

    # Local SU(2) vs k-dependent spin rotation at V_SO=0, U=30, n=0.1, Nk=401
    sk0, ssin0, eps0, KX0, KY0, _ = fs.make_grid(401, Vso=0.0, periodic=True)
    kern0 = fs.kernel_array(sk0, ssin0, 30.0, DT, 0.0)
    r0 = solve_point(eps0, kern0, KX0, KY0, ssin0, 401, 30.0, 0.1)
    bdg0 = fs.bdg_dict(r0["best"], eps0, KX0, KY0, ssin0)
    Nk0, Fk0 = hdm.momentum_correlators(bdg0, basis="band")
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    W, _ = np.linalg.qr(A)
    N_loc = np.einsum("ai,klij,bj->klab", W.conj(), Nk0, W)
    F_loc = np.einsum("ai,klij,bj->klab", W, Fk0, W)
    ph = np.exp(1j * (KX0 * 0.25))
    wgt = 1.0 / KX0.size
    rho_loc, _ = hdm.conditional_two_qubit_density({
        "N_A": wgt * np.sum(N_loc, axis=(0, 1)),
        "N_B": wgt * np.sum(N_loc, axis=(0, 1)),
        "N_AB": wgt * np.einsum("kl,klab->ab", ph, N_loc),
        "N_BA": (wgt * np.einsum("kl,klab->ab", ph, N_loc)).conj().T,
        "F_AB": wgt * np.einsum("kl,klab->ab", ph.conj(), F_loc),
        "F_BA": -(wgt * np.einsum("kl,klab->ab", ph.conj(), F_loc)).T,
    })
    c_spin0 = hdm.concurrence(CachedStates(bdg0, "spin").rho_stack(R025)[0])

    # Max trace / Hermiticity / eigenvalue errors across all new evaluations
    all_rows = i1_201 + i1_401 + i1_601 + i2_90_08_401 + i2_120_08_401 + rows_esd_fine + rows_qpt_fine
    report["issue5"] = {
        "symmetry_checks": sym_rows,
        "V0_C_band": float(r0["C_band"]),
        "V0_C_spin": float(c_spin0),
        "V0_local_SU2_invariance_err": float(abs(hdm.concurrence(rho_loc) - r0["C_band"])),
        "rdm_diagnostics_all_audit_runs": {
            "total_states_checked": len(all_rows),
            "max_trace_err": float(max(r["trace_err"] for r in all_rows)),
            "max_herm_err": float(max(r["herm_err"] for r in all_rows)),
            "min_eigenvalue": float(min(r["min_eval"] for r in all_rows)),
        },
    }

    report["elapsed_sec"] = float(time.time() - t0)

    # Save arrays & JSON
    np.savez_compressed(
        DATA / "band_concurrence_audit.npz",
        i1_vs_401=extract_rows(i1_401, "V_SO"),
        i1_C_401=extract_rows(i1_401, "C_band"),
        i1_Lam_401=extract_rows(i1_401, "Lambda_W"),
        i1_pol_401=extract_rows(i1_401, "pol"),
        i1_dE_401=extract_rows(i1_401, "dE"),
        i1_D0_401=extract_rows(i1_401, "D0"),
        i1_FAB_401=extract_rows(i1_401, "abs_FAB_pp"),
        i1_NAB_401=extract_rows(i1_401, "abs_NAB_pp"),
        i2_90_08_vs=vs_90_08,
        i2_90_08_amp=extract_rows(i2_90_08_401, "amp"),
        i2_90_08_dE=extract_rows(i2_90_08_401, "dE"),
        i2_90_08_C=extract_rows(i2_90_08_401, "C_band"),
        i2_90_08_d2e_sc=d2e_sc,
        i2_90_08_d2e_n=d2e_n,
    )
    def _json_default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer, np.bool_)):
            return obj.item()
        raise TypeError(f"Not JSON serializable: {type(obj)}")

    (REPORTS / "band_concurrence_audit.json").write_text(
        json.dumps(report, indent=2, default=_json_default), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Generate 4 Publication-Quality Audit Figures
    # ------------------------------------------------------------------
    make_audit_figures(
        i1_201, i1_401, i1_601,
        i2_90_08_401, i2_120_08_401, w_90_03, w_90_05, w_90_08,
        d2e_sc, d2e_n,
        norm_osc_by_nk, rows_esd_fine, rows_qpt_fine, esd_dv_scaling, qpt_dv_scaling,
        i4_u30, i4_u90, sym_rows, report,
    )
    print(f"[audit] Completed full validation suite in {report['elapsed_sec']:.1f}s")


def make_audit_figures(
    i1_201, i1_401, i1_601,
    i2_90_08_401, i2_120_08_401, w_90_03, w_90_05, w_90_08,
    d2e_sc, d2e_n,
    norm_osc_by_nk, rows_esd_fine, rows_qpt_fine, esd_dv_scaling, qpt_dv_scaling,
    i4_u30, i4_u90, sym_rows, report,
) -> None:
    # Figure A: Issue 1 — U=90, n=0.3 resolution of V_c, ESD inside SC, and revival
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    vs4 = extract_rows(i1_401, "V_SO")
    vs6 = extract_rows(i1_601, "V_SO")
    vc_cont = report["issue1"]["U90_n03_Nk401"]["Vc_cont_lam1"]
    vesd, vrev = report["issue1"]["U90_n03_Nk401"]["V_ESD_and_V_rev_Lambda0"]
    vlif = report["issue1"]["U90_n03_Nk401"]["V_Lif_muN_eq_e1min"]

    ax = axes[0, 0]
    ax.plot(vs4, extract_rows(i1_401, "C_band"), color="#d62728", lw=2.2, label=r"$C_{\mathrm{band}} = \max(0,\Lambda)$ ($N_k=401$)")
    ax.plot(vs4, extract_rows(i1_401, "Lambda_W"), color="#1f77b4", lw=1.8, ls="--", label=r"Wootters $\Lambda = \lambda_1 - \lambda_2 - \lambda_3 - \lambda_4$")
    ax.plot(vs6, extract_rows(i1_601, "C_band"), color="k", lw=1.2, ls=":", label=r"$C_{\mathrm{band}}$ ($N_k=601$)")
    ax.axhline(0.0, color="0.4", lw=0.9, ls=":")
    ax.axvline(vc_cont, color="#2ca02c", lw=1.3, ls="-.", label=fr"$V_c^{{\mathrm{{cont}}}}={vc_cont:.3f}t$")
    ax.axvspan(vesd, vrev, color="#ff7f0e", alpha=0.14, label=fr"SC-state ESD $[{vesd:.2f},{vrev:.2f}]t$")
    ax.set_title(r"(a) $U=90t,\, n=0.3$: ESD occurs INSIDE the SC phase", fontsize=10.5)
    ax.set_ylabel(r"$C_{\mathrm{band}}$, $\Lambda$", fontsize=10)
    ax.set_xlim(0.90, 1.55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)

    ax = axes[0, 1]
    ax.semilogy(vs4, np.clip(extract_rows(i1_401, "amp"), 1e-6, None), color="#2ca02c", lw=2.0, label=r"$\sqrt{\Delta_0^2+\Delta_S^2}$ ($N_k=401$)")
    ax.semilogy(vs6, np.clip(extract_rows(i1_601, "amp"), 1e-6, None), color="#1f77b4", lw=1.6, ls="--", label=r"$\sqrt{\Delta_0^2+\Delta_S^2}$ ($N_k=601$)")
    ax.semilogy(vs4, np.clip(-extract_rows(i1_401, "dE"), 1e-12, None), color="#9467bd", lw=1.7, label=r"$e_{\mathrm{N}} - e_{\mathrm{SC}}$")
    ax.axvline(vc_cont, color="#2ca02c", lw=1.3, ls="-.")
    ax.axvline(vlif, color="0.3", lw=1.2, ls="--", label=fr"Normal band-1 Lifshitz $V_L={vlif:.3f}t$")
    ax.axvspan(vesd, vrev, color="#ff7f0e", alpha=0.14)
    ax.set_title(r"(b) Order parameter & condensation energy across ESD", fontsize=10.5)
    ax.set_ylabel("Amplitude / energy gain", fontsize=10)
    ax.set_xlim(0.90, 1.55)
    ax.set_ylim(1e-11, 2.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)

    ax = axes[1, 0]
    ax.plot(vs4, extract_rows(i1_401, "pol"), color="#d62728", lw=2.0, label=r"Band polarization $P_{\mathrm{band}}=(n_+-n_-)/n$")
    ax.plot(vs4, extract_rows(i1_401, "rho_00_00"), color="#1f77b4", lw=1.7, ls="--", label=r"$\rho_{++,++}$ (polarized weight)")
    ax.plot(vs4, 2.0 * extract_rows(i1_401, "rho_01_01"), color="#2ca02c", lw=1.7, label=r"$\rho_{+-,+-} + \rho_{-+,-+}$")
    ax.axvspan(vesd, vrev, color="#ff7f0e", alpha=0.14)
    ax.set_title(r"(c) Helicity polarization peak ($P_{\mathrm{band}} \approx 0.9993$ at $1.23t$)", fontsize=10.5)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel("Weight / Polarization", fontsize=10)
    ax.set_xlim(0.90, 1.55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="center right", framealpha=0.92)

    ax = axes[1, 1]
    ax.plot(vs4, extract_rows(i1_401, "abs_FAB_pp"), color="#2ca02c", lw=2.0, label=r"$|F_{AB,++}|$ (pair)")
    ax.plot(vs4, extract_rows(i1_401, "abs_FAB_mm"), color="#9467bd", lw=2.0, ls="--", label=r"$|F_{AB,--}|$ (pair)")
    ax.plot(vs4, extract_rows(i1_401, "rho_00_11"), color="#d62728", lw=2.0, label=r"$|\rho_{++,--}| = |F_{AB,++}||F_{AB,--}|$")
    ax.plot(vs4, extract_rows(i1_401, "rho_01_10"), color="#1f77b4", lw=1.7, ls="-.", label=r"$|\rho_{+-,-+}|$ (exchange coherence)")
    ax.axvspan(vesd, vrev, color="#ff7f0e", alpha=0.14)
    ax.set_title(r"(d) Mechanism of ESD & revival: pair coherence vs. $\rho_{++,++}$", fontsize=10.5)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel("Correlator / Matrix element", fontsize=10)
    ax.set_xlim(0.90, 1.55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)

    fig.suptitle(r"Issue 1 Audit: $U/t=90,\, n=0.3$ — Separation of $V_c$, SC-State ESD, and Revival", fontsize=12.0, fontweight="bold")
    fig.savefig(FIGS / "audit_issue1_U90_n03_esd_revival.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure B: Issue 2 — Dichotomy at n* = 7/9 vs general n != n*
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    vs_90_08 = extract_rows(i2_90_08_401, "V_SO")
    amp_90_08 = extract_rows(i2_90_08_401, "amp")
    vc_90 = report["issue2"]["U90_n08_Nk401_fit"]["Vc_amp2_intercept"]
    beta_90 = report["issue2"]["U90_n08_Nk401_fit"]["beta_loglog"]

    vs_120_08 = extract_rows(i2_120_08_401, "V_SO")
    amp_120_08 = extract_rows(i2_120_08_401, "amp")
    vc_120 = report["issue2"]["U120_n08_Nk401_fit"]["Vc_amp2_intercept"]
    beta_120 = report["issue2"]["U120_n08_Nk401_fit"]["beta_loglog"]

    ax = axes[0, 0]
    ax.plot(vs_90_08 - vc_90, amp_90_08 ** 2, color="#1f77b4", lw=2.1, label=fr"$U=90, n=0.8$ ($\beta={beta_90:.3f}$)")
    ax.plot(vs_120_08 - vc_120, amp_120_08 ** 2, color="#d62728", lw=2.1, ls="--", label=fr"$U=120, n=0.8$ ($\beta={beta_120:.3f}$)")
    ax.axvline(0.0, color="0.4", ls=":", lw=1.0)
    ax.set_title(r"(a) Near $n^* = 1 - t/\Delta_t \approx 0.778$: linear $\Delta^2 \propto V_{\mathrm{SO}}-V_c$", fontsize=10.3)
    ax.set_xlabel(r"$(V_{\mathrm{SO}} - V_c)/t$", fontsize=10)
    ax.set_ylabel(r"$\Delta_0^2 + \Delta_S^2$ [$t^2$]", fontsize=10)
    ax.set_xlim(-0.015, 0.06)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.92)

    ax = axes[0, 1]
    ax.plot(vs_90_08, d2e_sc, color="#1f77b4", lw=2.0, label=r"$\partial^2 e_{\mathrm{GS}}/\partial V_{\mathrm{SO}}^2$ (SC + N)")
    ax.plot(vs_90_08, d2e_n, color="0.45", lw=1.6, ls="--", label=r"$\partial^2 e_{\mathrm{N}}/\partial V_{\mathrm{SO}}^2$ (Normal)")
    ax.axvline(vc_90, color="#2ca02c", lw=1.2, ls="-.", label=fr"$V_c={vc_90:.4f}t$")
    ax.set_title(r"(b) Thermodynamic jump $\Delta(\partial^2 e/\partial V_{\mathrm{SO}}^2)$ at $U=90, n=0.8$", fontsize=10.3)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel(r"$\partial^2 e/\partial V_{\mathrm{SO}}^2$ [$t^{-1}$]", fontsize=10)
    ax.set_xlim(1.11, 1.21)
    ax.set_ylim(-1.35, -0.25)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.92)

    ax = axes[1, 0]
    t03 = [r for r in w_90_03 if r["sc"] and r["lc"] > 1.002]
    x_inv03 = np.array([1.0 / (r["lc"] - 1.0) for r in t03])
    y_dfs03 = np.array([r["D_FS"] for r in t03])
    ax.semilogy(x_inv03, y_dfs03, "o-", color="#ff7f0e", lw=2.0, ms=4.5, label=r"$U=90, n=0.3$ ($N_k=1600$)")
    t05 = [r for r in w_90_05 if r["sc"] and r["lc"] > 1.002]
    x_inv05 = np.array([1.0 / (r["lc"] - 1.0) for r in t05])
    y_dfs05 = np.array([r["D_FS"] for r in t05])
    ax.semilogy(x_inv05, y_dfs05, "s-", color="#2ca02c", lw=2.0, ms=4.5, label=r"$U=90, n=0.5$ ($N_k=1600$)")
    ax.set_title(r"(c) Away from $n^*$: essential singularity $\ln|\Delta_{\mathrm{FS}}| \propto -(\lambda_+-1)^{-1}$", fontsize=10.3)
    ax.set_xlabel(r"$(\lambda_{\mathrm{cont}} - 1)^{-1}$", fontsize=10)
    ax.set_ylabel(r"$|\Delta_{\mathrm{FS}}|/t$", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.2, loc="upper right", framealpha=0.92)

    ax = axes[1, 1]
    c90_08 = extract_rows(i2_90_08_401, "C_band")
    d1_c = fd4_central(c90_08, 0.002)
    d2_c = fd4_second(c90_08, 0.002)
    ax.plot(vs_90_08, d1_c, color="#2ca02c", lw=2.0, label=r"$\partial C_{\mathrm{band}}/\partial V_{\mathrm{SO}}$ ($N_k=401$)")
    ax2 = ax.twinx()
    ax2.plot(vs_90_08, d2_c, color="#d62728", lw=1.6, ls="--", label=r"$\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$")
    ax.axvline(vc_90, color="0.3", ls="-.", lw=1.1)
    ax.set_title(r"(d) Concurrence slope cusp & 2nd-deriv spike at $V_c$ ($U=90, n=0.8$)", fontsize=10.3)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel(r"$\partial C/\partial V_{\mathrm{SO}}$ [$t^{-1}$]", color="#2ca02c", fontsize=10)
    ax2.set_ylabel(r"$\partial^2 C/\partial V_{\mathrm{SO}}^2$ [$t^{-2}$]", color="#d62728", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left", framealpha=0.92)
    ax.set_xlim(1.11, 1.21)
    ax.grid(alpha=0.25)

    fig.suptitle(r"Issue 2 Audit: Genuine QPT Thermodynamics & Critical Scaling ($\beta=1/2$ vs. Essential Singularity)", fontsize=11.8, fontweight="bold")
    fig.savefig(FIGS / "audit_issue2_qpt_scaling.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure C: Issue 3 — Nk and dV_SO convergence + normal-state ripples
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)
    v_norm_win = np.round(np.arange(0.70, 1.101, 0.05), 4)
    ax = axes[0, 0]
    for nk, col in [("201", "#d62728"), ("401", "#ff7f0e"), ("601", "#2ca02c"), ("801", "#1f77b4")]:
        ax.plot(v_norm_win[1:-1], norm_osc_by_nk[nk]["d2_vals"][1:-1], "o-", color=col, lw=1.7, ms=4, label=fr"$N_k={nk}$ (RMS={norm_osc_by_nk[nk]['d2_ripple_rms']:.3f})")
    ax.set_title(r"(a) Normal-state $\partial^2 C/\partial V_{\mathrm{SO}}^2$ ripple decay with $N_k$ ($U=90, n=0.8$)", fontsize=10.2)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel(r"$\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$ [$t^{-2}$]", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.92)

    ax = axes[0, 1]
    dvs = sorted(float(k) for k in esd_dv_scaling)
    pks = [esd_dv_scaling[str(d)]["d2_max"] for d in dvs]
    areas = [esd_dv_scaling[str(d)]["positive_spike_area"] for d in dvs]
    ax.loglog(dvs, pks, "o-", color="#d62728", lw=2.0, label=r"Peak $\max\,\partial^2 C/\partial V_{\mathrm{SO}}^2 \propto \delta V_{\mathrm{SO}}^{-1}$")
    ax.loglog(dvs, areas, "s--", color="#1f77b4", lw=2.0, label=r"Integrated weight $\int \partial^2 C = \Delta C'$ (const)")
    # Reference 1/dv line
    ref = pks[0] * dvs[0] / np.array(dvs)
    ax.loglog(dvs, ref, ":", color="0.4", lw=1.3, label=r"$\propto \delta V_{\mathrm{SO}}^{-1}$ reference")
    ax.set_title(r"(b) Wootters ESD spike scaling ($U=90, n=0.1, V\approx 0.60t$)", fontsize=10.2)
    ax.set_xlabel(r"Step size $\delta V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel("Amplitude / Integrated weight", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.8, loc="lower left", framealpha=0.92)

    ax = axes[1, 0]
    for dv, col in [(0.05, "#d62728"), (0.025, "#ff7f0e"), (0.01, "#2ca02c"), (0.005, "#1f77b4")]:
        step = int(round(dv / 0.005))
        sub = rows_qpt_fine[::step]
        vs = extract_rows(sub, "V_SO")
        c = extract_rows(sub, "C_band")
        d2 = np.gradient(np.gradient(c, dv, edge_order=2), dv, edge_order=2)
        ax.plot(vs, d2, color=col, lw=1.6, label=fr"$\delta V_{{\mathrm{{SO}}}}={dv}$")
    ax.set_title(r"(c) $QPT$ derivative spike & normal noise vs. $\delta V_{\mathrm{SO}}$ ($U=90, n=0.8, N_k=401$)", fontsize=10.0)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel(r"$\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$ [$t^{-2}$]", fontsize=10)
    ax.set_xlim(0.85, 1.32)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    ax = axes[1, 1]
    vs_f = extract_rows(rows_qpt_fine, "V_SO")
    c_f = extract_rows(rows_qpt_fine, "C_band")
    d2_fd2 = np.gradient(np.gradient(c_f, 0.005, edge_order=2), 0.005, edge_order=2)
    d2_fd4 = fd4_second(c_f, 0.005)
    ax.plot(vs_f, d2_fd2, color="#1f77b4", lw=1.7, label=r"2nd-order central ($\delta V=0.005$)")
    ax.plot(vs_f, d2_fd4, color="#d62728", lw=1.4, ls="--", label=r"4th-order central ($\delta V=0.005$)")
    ax.set_title(r"(d) 2nd- vs. 4th-order finite difference across $V_c$ ($U=90, n=0.8$)", fontsize=10.2)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel(r"$\partial^2 C_{\mathrm{band}}/\partial V_{\mathrm{SO}}^2$ [$t^{-2}$]", fontsize=10)
    ax.set_xlim(1.06, 1.24)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    fig.suptitle(r"Issue 3 Audit: Momentum Grid ($N_k$) & Step-Size ($\delta V_{\mathrm{SO}}$) Convergence", fontsize=12.0, fontweight="bold")
    fig.savefig(FIGS / "audit_issue3_convergence.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure D: Issue 4 (E_gap vs max_gap & nodal n*=7/9) and Issue 5 (V_SO=0 symmetry & basis)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6), constrained_layout=True)
    ax = axes[0]
    ns30 = [x["n"] for x in i4_u30]
    ax.semilogy(ns30, np.clip([x["Egap_cont"] for x in i4_u30], 1e-6, None), "o-", color="#1f77b4", lw=2.0, ms=4, label=r"$U=30$: $E_{\mathrm{gap}}^{\mathrm{cont}}$")
    ax.semilogy(ns30, [x["max_gap"] for x in i4_u30], "--", color="#1f77b4", lw=1.5, label=r"$U=30$: $\max_{\mathbf{k}}|\Delta_{\mathbf{k}}|$")
    ns90 = [x["n"] for x in i4_u90 if x["sc"]]
    ax.semilogy(ns90, np.clip([x["Egap_cont"] for x in i4_u90 if x["sc"]], 1e-6, None), "s-", color="#d62728", lw=2.0, ms=4, label=r"$U=90$: $E_{\mathrm{gap}}^{\mathrm{cont}}$")
    ax.axvline(7.0 / 9.0, color="#2ca02c", ls="-.", lw=1.4, label=r"Exact nodal line $n^* = 1 - t/\Delta_t = 7/9$")
    ax.set_title(r"(a) Issue 4: $E_{\mathrm{gap}}^{\mathrm{cont}}=0$ at $n^*=7/9$ even when $\max|\Delta_{\mathbf{k}}|>5t$", fontsize=10.2)
    ax.set_xlabel("Filling $n$", fontsize=10)
    ax.set_ylabel("Energy scale [$t$]", fontsize=10)
    ax.set_ylim(5e-7, 25.0)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.8, loc="lower left", framealpha=0.92)

    ax = axes[1]
    lbl_map = {"SC_U30_n01": r"$U=30, n=0.1$ (SC)", "Norm_U90_n08": r"$U=90, n=0.8$ (Normal)"}
    for sr, col, ls in zip(sym_rows, ["#d62728", "#1f77b4"], ["o-", "s--"]):
        vs = np.array(sr["V_SO"])
        cb = np.array(sr["C_band"])
        cs = np.array(sr["C_spin"])
        lbl = lbl_map.get(sr["case"], sr["case"])
        ax.plot(vs, cb, ls, color=col, lw=1.8, ms=4, label=fr"{lbl}: $C_{{\mathrm{{band}}}}$")
        ax.plot(vs, cs, ":", color=col, lw=1.8, label=fr"{lbl}: $C_{{\mathrm{{spin}}}}$")
    ax.axvline(0.0, color="0.4", ls=":", lw=1.0)
    ax.set_title(r"(b) Issue 5: $C_{\mathrm{band}}(-V_{\mathrm{SO}})=C_{\mathrm{band}}(+V_{\mathrm{SO}})$ & $V_{\mathrm{SO}}=0$ basis split", fontsize=10.2)
    ax.set_xlabel(r"$V_{\mathrm{SO}}/t$", fontsize=10)
    ax.set_ylabel("Concurrence", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", framealpha=0.92)

    fig.suptitle(r"Issues 4 & 5 Audit: Bogoliubov Nodal Line $n^*=7/9$, Gapless SC, and $V_{\mathrm{SO}}\!\to\! 0$ Basis Symmetry", fontsize=11.6, fontweight="bold")
    fig.savefig(FIGS / "audit_issue4_5_gaps_and_symmetry.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
