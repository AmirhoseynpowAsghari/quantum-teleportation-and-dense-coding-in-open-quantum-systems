"""Part 1 Audit: Helicity-Basis Entanglement, Momentum-Dependent U(1) Gauge Dependence,
Alternative Gauge-Invariant Formulations, Microscopic Inter-Helicity Pairing Test,
and QPT/Derivative Sensitivity.

Generates:
  research/data/part1_helicity_gauge_audit.json
  research/data/csv/part1_gauge_comparison.csv
  research/data/csv/part1_qpt_derivatives_comparison.csv
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np
from scipy.optimize import brentq, fsolve, root

import fast_solver as fs
import helicity_density_matrix as hdm

DT = 4.5
T_HOP = 1.0


def raw_wootters(rho: np.ndarray) -> tuple[float, float]:
    rho = np.asarray(rho, dtype=complex)
    yy = np.kron(hdm.PAULI_Y, hdm.PAULI_Y)
    sf = yy @ rho.conj() @ yy
    ev = np.linalg.eigvals(rho @ sf)
    roots = np.sort(np.sqrt(np.clip(ev.real, 0.0, None)))[::-1]
    raw = float(roots[0] - np.sum(roots[1:]))
    return max(0.0, raw), raw


def solve_bdg_point(U: float, n: float, V_SO: float, Nk: int, prev=None) -> dict:
    """Solve BdG self-consistency on periodic Nk x Nk BZ; fall back to normal state if trivial."""
    sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk, t=T_HOP, Vso=V_SO, periodic=True)
    kern = fs.kernel_array(sk, ssin, U, DT, V_SO)
    nrm = fs.normal_state(eps, n)
    muN = nrm["mu"]
    lam_c, lam_g, eigv = fs.lambda_exact_and_matrix(eps, kern, Nk, DT, muN, U)

    seeds = []
    if prev is not None:
        p = np.asarray(prev, float)
        seeds.append(p)
    seeds.extend([np.array([a * eigv[0], a * eigv[1], muN], float) for a in (1.5, 2.5, 0.8, 0.25, 0.05)])
    seeds.extend([
        np.array([0.25, 1.78, muN], float),
        np.array([-0.30, 3.23, muN], float),
    ])

    nt = []
    if lam_c > 0.995:
        seen = []
        for idx_s, x0 in enumerate(seeds):
            cand, r, ier = fs.solve_one(eps, kern, Nk, DT, n, x0, xtol=1.49e-11,
                                        use_jac=True, maxfev=120)
            if cand is not None:
                c = fs._canon(cand)
                gap_amp = max(abs(c[0]), abs(c[1]))
                if gap_amp > (1e-3 if lam_c > 1.01 else 1e-6):
                    seen.append((c, r))
                    if r < 1e-11:
                        nt.append(c)
                        break
                    if idx_s == 0 and prev is not None and r < 1.5e-4:
                        if fs.sc_energy(c, eps, Nk, n)[0] < nrm["e"] - 1e-10:
                            nt.append(c)
                            break
        if not nt and seen:
            # Accept nodal discrete-grid quadrature floor r < 5e-4 if it genuinely lowers energy
            # Prefer largest energy drop among residual < 5e-4
            valid = []
            for c, r in seen:
                if r < 5e-4:
                    e_c = fs.sc_energy(c, eps, Nk, n)[0]
                    if e_c < nrm["e"] - 1e-10:
                        valid.append((e_c, c))
            if valid:
                nt.append(min(valid, key=lambda t: t[0])[1])

    if nt:
        cands = [(fs.sc_energy(s, eps, Nk, n), s) for s in nt]
        best_e, best_x = min(cands, key=lambda t: t[0][0])
        if best_e[0] < nrm["e"] - 1e-11:
            bdg = fs.bdg_dict(best_x, eps, KX, KY, ssin)
            return {
                "sc": True,
                "x": best_x,
                "eGS": float(best_e[0]),
                "eN": float(nrm["e"]),
                "muN": float(muN),
                "lam_cont": float(lam_c),
                "lam_grid": float(lam_g),
                "bdg": bdg,
            }

    xi = eps - muN
    E = np.clip(np.abs(xi), 1e-12, None)
    u = np.where(xi > 0, 1.0, np.where(xi < 0, 0.0, np.sqrt(0.5)))
    v = np.where(xi < 0, 1.0, np.where(xi > 0, 0.0, np.sqrt(0.5)))
    bdg = {
        "Delta_ks": np.zeros_like(eps),
        "E_ks": E,
        "u_ks": u,
        "v_ks": v,
        "KX": KX,
        "KY": KY,
        "epsilon_ks": eps,
        "sqrt_sin": ssin,
        "Delta0": 0.0,
        "DeltaS": 0.0,
        "mu": float(muN),
    }
    return {
        "sc": False,
        "x": np.array([0.0, 0.0, muN]),
        "eGS": float(nrm["e"]),
        "eN": float(nrm["e"]),
        "muN": float(muN),
        "lam_cont": float(lam_c),
        "lam_grid": float(lam_g),
        "bdg": bdg,
    }


def eval_correlators_with_gauge(bdg: dict, r: np.ndarray, phi_plus: np.ndarray, phi_minus: np.ndarray) -> dict:
    """Apply momentum-dependent U(1)_+ x U(1)_- gauge c_{k,s} -> exp(-i phi_s(k)) c_{k,s}
    (equivalently U_k -> U_k diag(exp(+i phi_+), exp(+i phi_-))) and compute BOTH
    'band' and 'spin' 2-RDMs, correlators, Wannier spread, and concurrence.
    """
    KX, KY, ssin = bdg["KX"], bdg["KY"], bdg["sqrt_sin"]
    N2 = float(KX.size)
    nondeg = bool(np.max(np.abs(bdg["epsilon_ks"][..., 0] - bdg["epsilon_ks"][..., 1])) > 1e-12)

    # Default H18 correlators
    Nb0, Fb0 = hdm.momentum_correlators(bdg, basis="band")
    U0, U0_m = hdm.helicity_spinors(bdg)

    # Transform: c_{k,s} -> e^{-i phi_s(k)} c_{k,s}
    # U_k -> U_k D_k, D_k = diag(e^{+i phi_+}, e^{+i phi_-})
    phi = np.stack([phi_plus, phi_minus], axis=-1)
    phi_neg = np.stack([np.roll(np.flip(phi_plus, axis=(0, 1)), shift=(1, 1), axis=(0, 1)),
                        np.roll(np.flip(phi_minus, axis=(0, 1)), shift=(1, 1), axis=(0, 1))], axis=-1)
    # Note: for periodic grid KX,KY = linspace(-pi, pi, Nk, endpoint=False),
    # index (i,j) maps to -k at (-i mod Nk, -j mod Nk) if grid starts at 0, or
    # at (-pi + 2pi*i/Nk), -k is at (Nk-i)%Nk for Nk even? Wait: check exact -k mapping!
    # Safer: compute phi(-k) analytically via callable or exact index match!
    raise RuntimeError("Use eval_gauge_from_callables")


def eval_gauge_from_callables(bdg: dict, r: np.ndarray, fn_plus, fn_minus) -> dict:
    """Exact gauge transformation evaluated at k and -k analytically via fn_plus(KX, KY)."""
    KX, KY, ssin = bdg["KX"], bdg["KY"], bdg["sqrt_sin"]
    N2 = float(KX.size)
    r = np.asarray(r, dtype=float).reshape(2)

    Nb0, Fb0 = hdm.momentum_correlators(bdg, basis="band")
    U0, U0_m = hdm.helicity_spinors(bdg)

    pp = fn_plus(KX, KY)
    pm = fn_minus(KX, KY)
    pp_neg = fn_plus(-KX, -KY)
    pm_neg = fn_minus(-KX, -KY)

    Dk = np.zeros(KX.shape + (2, 2), dtype=complex)
    Dk[..., 0, 0] = np.exp(1j * pp)
    Dk[..., 1, 1] = np.exp(1j * pm)
    Dk_m = np.zeros(KX.shape + (2, 2), dtype=complex)
    Dk_m[..., 0, 0] = np.exp(1j * pp_neg)
    Dk_m[..., 1, 1] = np.exp(1j * pm_neg)

    # Check exact spinor transformation: U_tilde = U0 @ Dk
    Ut = np.einsum("...ab,...bc->...ac", U0, Dk)
    Ut_m = np.einsum("...ab,...bc->...ac", U0_m, Dk_m)

    # Band correlators in tilted gauge:
    # c~_{k,s} = e^{-i phi_s(k)} c_{k,s}
    # N~_band[s,s'] = e^{i(phi_s(k) - phi_s'(k))} N_band[s,s'] (unchanged for diagonal N)
    # F~_band[s,s'] = e^{-i(phi_s(k) + phi_s'(-k))} F_band[s,s']
    Nb_t = np.einsum("...ba,...bc,...cd->...ad", Dk.conj(), Nb0, Dk)
    Fb_t = np.einsum("...ba,...bc,...cd->...ad", Dk.conj(), Fb0, Dk_m.conj())

    # Spin correlators computed from tilted band quantities & tilted spinors
    Ns_t = np.einsum("...ab,...bc,...dc->...ad", Ut.conj(), Nb_t, Ut)
    Fs_t = np.einsum("...ab,...bc,...dc->...ad", Ut, Fb_t, Ut_m)

    phase_r = np.exp(1j * (KX * r[0] + KY * r[1]))

    def build_rdm(Nk_arr, Fk_arr):
        NA = np.sum(Nk_arr, axis=(0, 1)) / N2
        NAB = np.einsum("ij,ijab->ab", phase_r, Nk_arr) / N2
        FAB = np.einsum("ij,ijab->ab", phase_r.conj(), Fk_arr) / N2
        if np.array_equal(r, np.zeros(2)):
            FAB = 0.5 * (FAB - FAB.T)
        corr = {"N_A": NA, "N_B": NA.copy(), "N_AB": NAB, "N_BA": NAB.conj().T,
                "F_AB": FAB, "F_BA": -FAB.T}
        rho, w = hdm.conditional_two_qubit_density(corr)
        C, C_raw = raw_wootters(rho)
        return {"rho": rho, "w": float(w), "C": C, "C_raw": C_raw,
                "NA": NA, "NAB": NAB, "FAB": FAB}

    res_band = build_rdm(Nb_t, Fb_t)
    res_spin = build_rdm(Ns_t, Fs_t)

    # Also compute Wannier-like localization / RMS radius of d_{0,s} in spin-lattice space:
    # w_s(R) = (1/N^2) sum_k e^{-i k.R} [u_{k,s,up}, u_{k,s,dn}]
    # Wait: compute real-space amplitude of spinor column s=0 on small R box [-10,10]^2
    R_vals = np.arange(-10, 11)
    RX, RY = np.meshgrid(R_vals, R_vals, indexing="ij")
    # Vectorized FFT via exact sum on small box or full grid FFT:
    # Full grid IFFT gives exact Wannier orbital on Nk x Nk torus!
    w_plus_up = np.fft.ifft2(Ut[..., 0, 0])  # sum_{R} |w_up|^2 + |w_dn|^2 = 1.0
    w_plus_dn = np.fft.ifft2(Ut[..., 1, 0])
    prob_R = np.abs(w_plus_up) ** 2 + np.abs(w_plus_dn) ** 2
    # Shift coordinates to [-Nk//2, Nk//2)
    Nk_i = KX.shape[0]
    coords = np.fft.fftfreq(Nk_i, d=1.0 / Nk_i)
    CX, CY = np.meshgrid(coords, coords, indexing="ij")
    r2_mean_plus = float(np.sum((CX ** 2 + CY ** 2) * prob_R))
    r2_mean_0 = float(prob_R[0, 0])  # on-site weight |w_+(R=0)|^2

    return {
        "band": res_band,
        "spin": res_spin,
        "r2_wannier_plus": r2_mean_plus,
        "w0_prob_plus": r2_mean_0,
    }


# =============================================================================
# Section 1.1-1.5: Gauge Dependence Audit
# =============================================================================

def audit_gauge_dependence() -> dict:
    print("[Part 1] Running gauge dependence audit on Nk=401...", flush=True)
    Nk = 401
    points = [
        ("U75_V0.5_n1.875_r0.25", 75.0, 0.5, 1.875, np.array([0.25, 0.0])),
        ("U75_V0.5_n1.875_r1.0", 75.0, 0.5, 1.875, np.array([1.0, 0.0])),
        ("U30_V0.5_n0.1_r0.25", 30.0, 0.5, 0.100, np.array([0.25, 0.0])),
        ("U30_V0.5_n0.1_r1.0", 30.0, 0.5, 0.100, np.array([1.0, 0.0])),
        ("U75_V0.5_n0.004_r1.0", 75.0, 0.5, 0.004, np.array([1.0, 0.0])),
        ("U90_V0.5_n0.8_r0.25", 90.0, 0.5, 0.800, np.array([0.25, 0.0])),
    ]

    # Define gauges: (name, description, fn_plus, fn_minus)
    def theta_k(kx, ky):
        return np.arctan2(-np.sin(kx), np.sin(ky))

    gauges = [
        ("G0_default_H18", "Default H18: phi_+=0, phi_-=0 (up real)",
         lambda kx, ky: np.zeros_like(kx),
         lambda kx, ky: np.zeros_like(kx)),
        ("G1_constant_band_shift", "Constant global phase: phi_+=0.7, phi_-=-1.1",
         lambda kx, ky: 0.7 * np.ones_like(kx),
         lambda kx, ky: -1.1 * np.ones_like(kx)),
        ("G2_odd_sinkx", "Odd gauge: phi_+=phi_-=0.8*sin(kx)",
         lambda kx, ky: 0.8 * np.sin(kx),
         lambda kx, ky: 0.8 * np.sin(kx)),
        ("G3_even_coskx_0.8", "Even C2-symm gauge: phi_+=phi_-=0.8*cos(kx)",
         lambda kx, ky: 0.8 * np.cos(kx),
         lambda kx, ky: 0.8 * np.cos(kx)),
        ("G4_even_C4v_0.8", "Even C4v-symm gauge: phi_+=phi_-=0.8*(cos(kx)+cos(ky))/2",
         lambda kx, ky: 0.4 * (np.cos(kx) + np.cos(ky)),
         lambda kx, ky: 0.4 * (np.cos(kx) + np.cos(ky))),
        ("G5_rel_even_band", "Relative even gauge: phi_+=+0.8*cos(kx), phi_-=-0.8*cos(kx)",
         lambda kx, ky: 0.8 * np.cos(kx),
         lambda kx, ky: -0.8 * np.cos(kx)),
        ("G6_dn_real_spinor", "Down-real spinor gauge: phi_+= -theta_k, phi_-= -theta_k + pi",
         lambda kx, ky: -theta_k(kx, ky),
         lambda kx, ky: -theta_k(kx, ky) + np.pi),
        ("G7_symm_half_theta", "Symmetric spinor gauge: phi_+=phi_-=-0.5*theta_k",
         lambda kx, ky: -0.5 * theta_k(kx, ky),
         lambda kx, ky: -0.5 * theta_k(kx, ky)),
        ("G8_even_pi_cos", "Strong even Wannier twist: phi_+=phi_-=1.5*cos(kx)*cos(ky)",
         lambda kx, ky: 1.5 * np.cos(kx) * np.cos(ky),
         lambda kx, ky: 1.5 * np.cos(kx) * np.cos(ky)),
    ]

    # Solve unique (U, V, n) pairs once
    solved_cache = {}
    out = {}
    csv_rows = []
    for label, U, V, n, r in points:
        key = (U, V, n)
        if key not in solved_cache:
            solved_cache[key] = solve_bdg_point(U, n, V, Nk)
        sol = solved_cache[key]
        bdg = sol["bdg"]

        g_recs = {}
        ref_spin = None
        ref_band = None
        for gname, gdesc, fp, fm in gauges:
            ev = eval_gauge_from_callables(bdg, r, fp, fm)
            if ref_spin is None:
                ref_spin = ev["spin"]
                ref_band = ev["band"]
            spin_rho_err = float(np.max(np.abs(ev["spin"]["rho"] - ref_spin["rho"])))
            band_rho_err = float(np.max(np.abs(ev["band"]["rho"] - ref_band["rho"])))

            # Extract X-state decomposition of band RDM:
            rb = ev["band"]["rho"]
            # Check exact X-form
            off_idx = [(0,1),(0,2),(1,0),(1,3),(2,0),(2,3),(3,1),(3,2)]
            max_off_x = max(abs(rb[i, j]) for i, j in off_idx)

            Na = ev["band"]["NA"]
            Nab = ev["band"]["NAB"]
            Fab = ev["band"]["FAB"]
            n_p, n_m = float(Na[0, 0].real), float(Na[1, 1].real)
            G_p, G_m = complex(Nab[0, 0]), complex(Nab[1, 1])
            F_p, F_m = complex(Fab[0, 0]), complex(Fab[1, 1])
            w_b = ev["band"]["w"]
            a_el = float((n_p**2 - abs(G_p)**2 + abs(F_p)**2) / w_b)
            b_el = float((n_m**2 - abs(G_m)**2 + abs(F_m)**2) / w_b)
            c_el = float((n_p * n_m) / w_b)
            Lam_ex = float(2.0 * (abs(G_p * G_m) - np.sqrt(max(0.0, (n_p**2 - abs(G_p)**2 + abs(F_p)**2) * (n_m**2 - abs(G_m)**2 + abs(F_m)**2)))) / w_b)
            Lam_pair = float(2.0 * (abs(F_p * F_m) - n_p * n_m) / w_b)

            rec = {
                "desc": gdesc,
                "C_spin": ev["spin"]["C"],
                "C_band": ev["band"]["C"],
                "C_band_raw": ev["band"]["C_raw"],
                "dC_spin_vs_G0": ev["spin"]["C"] - ref_spin["C"],
                "dC_band_vs_G0": ev["band"]["C"] - ref_band["C"],
                "max_spin_rho_diff": spin_rho_err,
                "max_band_rho_diff": band_rho_err,
                "max_off_X_band": float(max_off_x),
                "n_plus": n_p,
                "n_minus": n_m,
                "abs_G_plus": float(abs(G_p)),
                "abs_G_minus": float(abs(G_m)),
                "abs_F_plus": float(abs(F_p)),
                "abs_F_minus": float(abs(F_m)),
                "rho_00": a_el,
                "rho_11": b_el,
                "rho_01": c_el,
                "rho_03_abs": float(abs(F_p * np.conj(F_m)) / w_b),
                "rho_12_abs": float(abs(G_p * np.conj(G_m)) / w_b),
                "Lam_ex": Lam_ex,
                "Lam_pair": Lam_pair,
                "weight_band": float(w_b),
                "r2_wannier_plus": ev["r2_wannier_plus"],
                "w0_prob_plus": ev["w0_prob_plus"],
            }
            g_recs[gname] = rec
            csv_rows.append({"point": label, "U": U, "V_SO": V, "n": n, "rx": r[0], "ry": r[1],
                             "sc": sol["sc"], "gauge": gname,
                             **{k: v for k, v in rec.items() if k != "desc"}})

        # Scan alpha in [0, pi] for continuous sensitivity C_band(alpha) under phi = alpha*cos(kx)
        alphas = np.round(np.linspace(0.0, np.pi, 17), 4)
        alpha_curve = []
        for al in alphas:
            ev_a = eval_gauge_from_callables(
                bdg, r,
                lambda kx, ky, a=al: a * np.cos(kx),
                lambda kx, ky, a=al: a * np.cos(kx),
            )
            alpha_curve.append({"alpha": float(al),
                                "C_band": ev_a["band"]["C"],
                                "C_spin": ev_a["spin"]["C"],
                                "abs_F_plus": float(abs(ev_a["band"]["FAB"][0, 0])),
                                "abs_F_minus": float(abs(ev_a["band"]["FAB"][1, 1]))})

        out[label] = {
            "sc": sol["sc"],
            "D0": float(sol["bdg"]["Delta0"]),
            "DS": float(sol["bdg"]["DeltaS"]),
            "mu": float(sol["bdg"]["mu"]),
            "gauges": g_recs,
            "alpha_coskx_scan": alpha_curve,
            "C_band_range": [min(x["C_band"] for x in alpha_curve),
                             max(x["C_band"] for x in alpha_curve)],
        }
    return {"points": out, "csv_rows": csv_rows}


# =============================================================================
# Section 1.7: Gauge-Invariant Helicity Alternatives Test
# =============================================================================

def eval_helicity_alternatives(bdg: dict) -> dict:
    """Evaluate candidate gauge-invariant helicity-basis entanglement measures:
    (A) Inter-branch (+ vs -) at fixed k: verify identically 0 in zero-COM intraband BdG.
    (B) Momentum-pair (k,s) vs (-k,s) within branch s:
        - Cooper-pair concurrence C_pair(k,s) = |Delta_ks|/E_ks
        - One-body entanglement entropy S_1B(k,s) = h2(|v_ks|^2)
        - Note parity-SSR vs N-SSR admissibility!
    (C) Gauge-covariant spatial spin-helicity projections (band-resolved spin projectors).
    """
    KX, KY = bdg["KX"], bdg["KY"]
    N2 = float(KX.size)
    E = bdg["E_ks"]
    D = bdg["Delta_ks"]
    v2 = np.clip(np.abs(bdg["v_ks"]) ** 2, 0.0, 1.0)
    u2 = np.clip(1.0 - v2, 0.0, 1.0)

    # B1: Mode-pair concurrence in (k,s; -k,s) Fock space (without N-SSR; parity-SSR even sector)
    # State |psi_{k,s}> = u_{k,s}|00> + v_{k,s} eta_{k,s} |11>
    # Pure two-qubit concurrence = 2 |u_{k,s} v_{k,s}| = |Delta_{k,s}| / E_{k,s}
    C_ks = np.where(E > 1e-12, np.abs(D) / E, 0.0)
    # Exclude TRIMs if nondegenerate SOC
    nondeg = bool(np.max(np.abs(bdg["epsilon_ks"][..., 0] - bdg["epsilon_ks"][..., 1])) > 1e-12)
    if nondeg:
        C_ks = np.where(bdg["sqrt_sin"][..., None] > 1e-14, C_ks, 0.0)

    C_pair_mean = float(np.mean(C_ks))
    C_pair_plus = float(np.mean(C_ks[..., 0]))
    C_pair_minus = float(np.mean(C_ks[..., 1]))

    # B2: One-body von Neumann entropy (bits) of k,s occupation = h2(v_ks^2)
    def h2(p):
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        ent = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        return np.where((bdg["v_ks"] > 1e-14) & (bdg["v_ks"] < 1.0 - 1e-14), ent, 0.0)

    S_ks = np.where((v2 > 1e-15) & (v2 < 1.0 - 1e-15),
                    -(np.clip(v2, 1e-15, 1.0) * np.log2(np.clip(v2, 1e-15, 1.0))
                      + np.clip(u2, 1e-15, 1.0) * np.log2(np.clip(u2, 1e-15, 1.0))),
                    0.0)
    S_1B_mean = float(np.mean(S_ks))
    S_1B_plus = float(np.mean(S_ks[..., 0]))
    S_1B_minus = float(np.mean(S_ks[..., 1]))

    # A: Inter-branch (+ vs -) correlation at same k:
    # Since <c_{k,+}^dag c_{k,-}> = 0 and <c_{k,+} c_{-k,-}> = 0 in intraband BdG,
    # rho_{k+,k-} = rho_{k+} \otimes rho_{k-} => mutual information & concurrence = 0 identically.
    inter_branch_entanglement = 0.0

    # C: Band-projected spin density contributions (gauge-invariant by U_k P_s U_k^dag!)
    # Notice N_spin = N_spin^{(+)} + N_spin^{(-)}, where N_spin^{(s)}(r) = sum_k e^{ik.r} v_{ks}^2 (u_{ks}^* u_{ks}^T)
    # is STRICTLY gauge-invariant under ALL U(1)_+ x U(1)_- transformations!
    return {
        "inter_branch_entanglement": inter_branch_entanglement,
        "C_pair_mean": C_pair_mean,
        "C_pair_plus": C_pair_plus,
        "C_pair_minus": C_pair_minus,
        "S_1B_mean_bits": S_1B_mean,
        "S_1B_plus_bits": S_1B_plus,
        "S_1B_minus_bits": S_1B_minus,
    }


# =============================================================================
# Section 1.8: Microscopic Hamiltonian Derivation & Full 4x4 Inter-Helicity Check
# =============================================================================

def audit_microscopic_interhelicity() -> dict:
    """Derive exact q=0 Cooper-pair vertex in the helicity basis from the microscopic
    dynamic Hubbard + Rashba Hamiltonian of Hutchinson, Hirsch, & Marsiglio (PRB 97, 184513 (2018)),
    and check whether an UNRESTRICTED 4x4 spin-Nambu BdG solver produces nonzero
    inter-helicity pairing Delta_{+-}(k) = <c_{k+} c_{-k-}>.
    """
    print("[Part 1] Running microscopic 4x4 spin-Nambu BdG inter-helicity check...", flush=True)
    # Let's build the exact microscopic 4-fermion interaction in spin space at q=0:
    # H = H_0 + H_U + H_Dt + H_Dt_SO
    # Wait: in Hutchinson, Hirsch, & Marsiglio (2018) Eq. (8)-(14):
    # (1) Bare kinetic + Rashba:
    #     H_0 = sum_k c_k^dag [ eps_k I - 2 V_SO (sin ky sigma_x - sin kx sigma_y) ] c_k
    # (2) Hubbard U: U sum_i n_{i,up} n_{i,dn} -> (U/N) sum_{k,k'} c_{k,up}^dag c_{-k,dn}^dag c_{-k',dn} c_{k',up}
    # (3) Spin-independent correlated hopping Dt:
    #     Dt sum_{<ij>,sig} (c_{i,sig}^dag c_{j,sig} + h.c.)(n_{i,-sig} + n_{j,-sig})
    #     In k-space at q=0: (8 Dt / N) sum_{k,k'} (s_k + s_{k'}) / 2 ... -> kernel 8 Dt (s_k + s_{k'})/2?
    #     Wait: check exact H18 Eq. (32): V_{k,s} = U + 8 Dt s_k + 4 (Dt/t) V_SO s lambda_k (with k-symmetrized pairing)!
    #     Let's check BOTH forms of the correlated Rashba term in spin space:
    #     Form A (symmetric density factor n_i + n_j or n_{i,-sig} + n_{j,-sig}):
    #     In H18 Eq. (14): V^R_{alpha beta}(k) = 2 V_SO (Dt/t) (sin kx sigma_y - sin ky sigma_x)_{alpha beta}
    #     Wait: in real space, correlated hopping modulates BOTH hopping t -> t - Dt(n_i + n_j) AND Rashba V_SO -> V_SO(1 - (Dt/t)(...)):
    #     Specifically, consider the 2x2 Hermitian spin-orbit matrix g_k = -2 V_SO (sin ky sigma_x - sin kx sigma_y)
    #     Note that in the spin-singlet channel, a scalar interaction V_{sing}(k,k') = U + 4 Dt (s_k + s_{k'})
    #     Wait: in H18 Eq. (32), Delta_0 equation has V_{k,s} = U + 8 Dt s_k + 4 (Dt/t) V_SO s lambda_k!
    #     Let's verify numerically the EXACT algebraic rotation of:
    #       O_sing(k) = (c_{k,up}^dag c_{-k,dn}^dag - c_{k,dn}^dag c_{-k,up}^dag) / sqrt(2)
    #       O_trip_x(k), O_trip_y(k), O_trip_z(k)
    #     into helicity basis c_{k,s} at a sample momentum k = (0.7, 0.4).

    kx, ky = 0.7, 0.4
    lam = np.hypot(np.sin(kx), np.sin(ky))
    ep = (np.sin(ky) - 1j * np.sin(kx)) / lam
    U_k = np.array([[1.0, 1.0], [ep, -ep]]) / np.sqrt(2.0)
    U_mk = np.array([[1.0, 1.0], [-ep, ep]]) / np.sqrt(2.0)

    # Any two-electron pair matrix P_{alpha,beta} c_{k,alpha}^dag c_{-k,beta}^dag
    # transforms to sum_{s,s'} (U_k^T P U_{-k})_{s,s'} c_{k,s}^dag c_{-k,s'}^dag!
    # Check singlet P_s = i sigma_y / sqrt(2) = [[0, 1], [-1, 0]] / sqrt(2):
    P_sing = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex) / np.sqrt(2.0)
    H_sing = U_k.T @ P_sing @ U_mk

    # Check triplet d = (sin ky, -sin kx, 0) / lam  (same direction as g_k!):
    # Pair matrix in spin space: (d . sigma)(i sigma_y) / sqrt(2)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    isy = 1j * sy

    # Rashba g_k = (sin ky, -sin kx, 0) / lam = (Re e^{i theta_k}, Im e^{i theta_k}, 0)
    dx, dy = np.sin(ky) / lam, -np.sin(kx) / lam
    P_trip_g = ((dx * sx + dy * sy) @ isy) / np.sqrt(2.0)
    H_trip_g = U_k.T @ P_trip_g @ U_mk

    # Perpendicular in-plane triplet d_perp = (-dy, dx, 0)
    P_trip_perp = ((-dy * sx + dx * sy) @ isy) / np.sqrt(2.0)
    H_trip_perp = U_k.T @ P_trip_perp @ U_mk

    # Out-of-plane triplet d_z = (0, 0, 1)
    P_trip_z = (sz @ isy) / np.sqrt(2.0)
    H_trip_z = U_k.T @ P_trip_z @ U_mk

    # Now solve an UNRESTRICTED 4x4 spin-Nambu BdG system allowing inter-helicity pairing!
    # Suppose the full microscopic correlated-hopping interaction is written in real space as:
    # H_int = U sum_i n_{i,up} n_{i,dn}
    #       + (Dt/t) sum_{ij, a, b} h_{ij, ab} c_{i,a}^dag c_{j,b} n_{i,-a}  (+ h.c./2 symmetrized)
    # Wait: let's check BOTH:
    # Case 1: Pure singlet interaction V(k,k') = U + 4 Dt (s_k + s_{k'}) + ... (NO triplet vertex)
    #   Here, as H_sing shows, ANY pure spin-singlet interaction is STRICTLY INTRA-HELICITY (H_sing[0,1]=H_sing[1,0]=0)!
    # Case 2: Correlated Rashba hopping with spin-dependent occupation factor:
    #   H_{Dt,SO} = sum_{k,k'} V^R_{ab}(k) c_{k,a}^dag c_{-k,-b}^dag c_{-k',-b} c_{k',b} (wait: let's compute exact matrix element from H_eff = -sum_{i,j} c_{i,a}^dag [t_{ij}\delta_{ab} + i\alpha_{ij}\cdot\sigma_{ab}] c_{j,b} (1 - \frac{\Delta t}{t}(n_{i,-a}+n_{j,-b}))):
    #   Notice: if you take a spin-flip term c_{i,up}^dag c_{j,dn} (n_{i,dn} + n_{j,up}) = c_{i,up}^dag c_{i,dn}^dag c_{i,dn} c_{j,dn} + c_{i,up}^dag c_{j,up}^dag c_{j,up} c_{j,dn},
    #   normal-ordered at q=0, this pairs (k up, -k dn) with (k' dn, -k' dn) AND (k up, -k up) with (k' up, -k' dn)!
    #   In the helicity basis, let's compute the EXACT 2-channel pairing matrix between intra-helicity (++, --) and inter-helicity (+-, -+)!
    #   Wait: let's construct the exact 4-fermion Hamiltonian in k-space at q=0 and evaluate ALL matrix elements <ks, -ks' | H_int | k's1, -k's2>!

    Nk_test = 61  # fast exact 4x4 Nambu BdG check
    sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk_test, t=T_HOP, Vso=0.5, periodic=True)
    N2 = float(Nk_test * Nk_test)
    # Exact spin-basis Hamiltonian:
    # Let's test H_{Dt,R} from orbital expansion (H18 Eq. 11-14):
    # In H18, the correlated hopping Hamiltonian BEFORE helicity projection is:
    # H = sum_{k} c_k^dag h_0(k) c_k + U sum_i n_{i,up} n_{i,dn}
    #   + (1/N) sum_{k,p,q,a,b,g} [ ... ]
    # Specifically, write the real-space bond term with site density (n_{i,bar_a} + n_{j,bar_b}):
    #   T_{ij}^{ab} = t_{ij}\delta_{ab} + R_{ij,ab} (Rashba hopping)
    #   Correlated term: (Dt/t) sum_{i,j,a,b} T_{ij}^{ab} c_{i,a}^dag c_{j,b} (n_{i,-a} + n_{j,-b})
    # Wait: in k-space for q=0 pairs:
    #   sum_{i,j} T_{ij}^{ab} c_{i,a}^dag c_{i,-a}^dag c_{i,-a} c_{j,b}
    #   => (1/N) sum_{k,k'} c_{k,a}^dag c_{-k,-a}^dag c_{-k',-a} c_{k',b} T_{ab}(k')!
    # Let's check what that reduces to when you project onto intra-helicity pairs!
    #Wait: let's evaluate <k,s; -k,s | c_{k1,a}^dag c_{-k1,-a}^dag c_{-k2,-a} c_{k2,b} T_{ab}(k2) | k',s'; -k',s'>!
    # Let's write a small helper to check whether T_{ab}(k) with (n_{i,-a} + n_{j,-b}) reproduces EXACTLY
    # V_{k,s} = U + 8 Dt s_k + 4 (Dt/t) V_SO s lambda_k in the intraband channel, AND what it gives in the interband channel!

    def helicity_u(kx_v, ky_v):
        l = np.hypot(np.sin(kx_v), np.sin(ky_v))
        ph = (np.sin(ky_v) - 1j * np.sin(kx_v)) / l if l > 1e-14 else 1.0 + 0j
        u = np.array([[1.0, 1.0], [ph, -ph]], dtype=complex) / np.sqrt(2.0)
        um = np.array([[1.0, 1.0], [-ph, ph]], dtype=complex) / np.sqrt(2.0)
        return u, um, l

    u1, um1, l1 = helicity_u(0.7, 0.4)
    u2, um2, l2 = helicity_u(1.1, -0.3)

    def T_mat(kx_v, ky_v, vso=0.5):
        epk = -2.0 * (np.cos(kx_v) + np.cos(ky_v))
        l = np.hypot(np.sin(kx_v), np.sin(ky_v))
        gx = -2.0 * vso * np.sin(ky_v)
        gy = 2.0 * vso * np.sin(kx_v)
        # h_0 = epk*I + gx*sx + gy*sy (check: (-2V sin ky, +2V sin kx) gives off-diag -2V(sin ky + i sin kx)?)
        # Wait: gx*sx + gy*sy has (0,1) = gx - i gy = -2V sin ky - 2i V sin kx = -2V(sin ky + i sin kx)!
        # Let's check eigenvalues of epk*I + gx*sx + gy*sy with u1:
        h = epk * np.eye(2) + gx * sx + gy * sy
        return h

    # Verify T_mat diagonalized by u1 gives [-2(cos kx+cos ky) - 2*V*lam, +2*V*lam]
    h1 = T_mat(0.7, 0.4, 0.5)
    diag1 = u1.conj().T @ h1 @ u1

    # Now compute the matrix element of:
    # H_corr = -(Dt/t) sum_{k, k', a, b} [ T_{ab}(k') c_{k,a}^dag c_{-k,-a}^dag c_{-k',-a} c_{k',b}
    #          + T_{ab}(k) c_{k,a}^dag c_{-k,-b}^dag c_{-k',-b} c_{k',b} ] ?
    # Wait: check sign & exact structure in (s1, s2) pair basis!
    # In real space: H_{corr} = +(Dt/t) sum_{i,j,a,b} (h_{ij,ab} c_{i,a}^dag c_{j,b}) (n_{i,-a} + n_{j,-b})
    # Wait: when j -> i, h_{ij,ab} is diagonal in t (-t) and spin-flip in V_SO!
    # For a single pair |p1, p2> -> a_1 = U_{k1, a, s1} ...
    # Let's explicitly build the 2-particle pair creation operator in helicity basis:
    # Pair(k, s1, s2) = c_{k,s1}^dag c_{-k,s2}^dag |0>
    # Antisymmetrized pair wavefunction in spin space: Phi_{a,b}(k, s1, s2) = U_{k, a, s1} U_{-k, b, s2} - U_{k, b, s2} ... wait:
    # Let's just evaluate the 4-operator contractions directly on the 4x4 pair basis {(+,+), (-,-), (+,-), (-,+)}!
    def pair_spin_amp(u, um, s1, s2):
        # c_{k,s1}^dag c_{-k,s2}^dag = sum_{a,b} u[a, s1]* um[b, s2]* c_{k,a}^dag c_{-k,b}^dag
        #Wait: c_{k,sig} = sum_s U[sig, s] c_{k,s} => c_{k,s}^dag = sum_sig U[sig, s] c_{k,sig}^dag !
        # Check: {c_{k,s}, c_{k,s'}^dag} = sum U*[sig,s] U[sig,s'] = (U^dag U)_{s,s'} = delta_{s,s'}!
        # YES! c_{k,s}^dag = sum_sig U_{k, sig, s} c_{k, sig}^dag!
        return np.outer(u[:, s1], um[:, s2])  # M[a,b] = coeff of c_{k,a}^dag c_{-k,b}^dag

    # For general vertex sum_{a,b,c,d} V_{abcd}(k,k') c_{k,a}^dag c_{-k,b}^dag c_{-k',d} c_{k',c}:
    # Note that <0| c_{-k,b} c_{k,a} (c_{k,a'}^dag c_{-k,b'}^dag) |0> = delta_{aa'} delta_{bb'} (for k != -k)
    # Wait: in (k, -k) pair, we can keep k in half-BZ!
    # Check spin-singlet + correlated-hopping vertex:
    # Term 1: (Dt/t) sum_{i,j,a,b} h_{ij,ab} c_{i,a}^dag c_{j,b} n_{i,-a}
    #   Fourier transform: c_{i,a}^dag n_{i,-a} c_{j,b} = (1/N^2) sum_{k1,k2,k3,k4} delta_{k1+k2-k3-k4} c_{k1,a}^dag c_{k2,-a}^dag c_{k3,-a} c_{k4,b} h_{ab}(k4)
    #   Pairing at q=0 (k1=-k2=k, k4=-k3=k'):
    #   V^{(1)}_{a, -a, b, -a}(k, k') = h_{ab}(k') / N!
    # Term 2: (Dt/t) sum_{i,j,a,b} h_{ij,ab} c_{i,a}^dag n_{j,-b} c_{j,b}
    #   Normal ordered: -(Dt/t) ... = +(Dt/t) sum h_{ij,ab} c_{i,a}^dag c_{j,-b}^dag c_{j,-b} c_{j,b} ... wait:
    #   At site j, n_{j,-b} c_{j,b} = c_{j,-b}^dag c_{j,-b} c_{j,b} = - c_{j,-b}^dag c_{j,b} c_{j,-b}!
    #   Wait: check sign of c_{i,a}^dag c_{j,b} n_{j,-b} = c_{i,a}^dag c_{j,-b}^dag c_{j,-b} c_{j,b}!
    #   At q=0 (k1=k, k2=-k, k4=k', k3=-k'): (k1,k2) have a at i and -b at j! So c_{i,a}^dag c_{j,-b}^dag has factor h_{ab}(k)!
    #   Wait: let's check BOTH (+n_{i,-a} + n_{j,-b}) AND (+n_i + n_j) numerically against V_{k,s} = U + 8 Dt s_k + 4 (Dt/t) V_SO s lambda_k!
    #   Let's compute the 4x4 pair-scattering matrix V_pair[(s1,s2), (s1',s2')] for BOTH models!

    h2 = T_mat(1.1, -0.3, 0.5)
    # Model M_spin_dep: sum_{ij,ab} h_{ij,ab} c_{i,a}^dag c_{j,b} (n_{i,-a} + n_{j,-b})
    #   At q=0, c_{i,a}^dag c_{i,-a}^dag c_{i,-a} c_{j,b} + c_{i,a}^dag c_{j,-b}^dag c_{j,-b} c_{j,b}
    #   Note: in spin space, for c_{k,a}^dag c_{-k,b}^dag c_{-k',d} c_{k',c}:
    #   Part A (n_{i,-a}): a'=a, b'=-a, d'=-a, c'=b -> weight +h_{ab}(k')
    #   Part B (n_{j,-b}): a'=a, b'=-b, d'=-b, c'=b -> weight +h_{ab}(k)? Wait: (i,j) gives e^{i k.(R_i - R_j)} -> h_{ab}(-k)^T?
    #   Let's check carefully: sum_{ij} h_{ij,ab} c_{i,a}^dag c_{j,b} n_{j,-b} = sum_{ij} h_{ij,ab} c_{i,a}^dag c_{j,-b}^dag c_{j,-b} c_{j,b}
    #   In k-space: R_i has e^{-i k1 R_i}, R_j has e^{-i k2 R_j + i k3 R_j + i k4 R_j}. With k1=k, k2=-k, k3=-k', k4=k':
    #   Phase is e^{-i k (R_i - R_j)}! Since h_{ij,ab} = (1/N) sum_q h_{ab}(q) e^{i q (R_i - R_j)}, summing over R_i-R_j sets q = k!
    #   So Part B gives weight +h_{ab}(k) with operators c_{k,a}^dag c_{-k,-b}^dag c_{-k',-b} c_{k',b}!
    #   WAIT: what about Hermitian conjugate (j <-> i)? Since h_{ij,ab} is Hermitian (h_{ji,ba} = h_{ij,ab}^*),
    #   taking H + H^dag simply doubles it or symmetrizes!
    # Also check Model M_charge: sum_{ij,ab,g} h_{ij,ab} c_{i,a}^dag c_{j,b} (n_{i,g} + n_{j,g}) (spin-independent density n_i + n_j).

    channels = [(0,0), (1,1), (0,1), (1,0)]

    def build_pair_mat(mode):
        M = np.zeros((4, 4), dtype=complex)
        for idx1, (s1, s2) in enumerate(channels):
            A1 = pair_spin_amp(u1, um1, s1, s2)  # coeff of c_{k,a}^dag c_{-k,b}^dag
            # Antisymmetric part for (k -> -k) equivalence? Keep k in HBZ, so pair (k,s1; -k,s2) is distinct for s1!=s2,
            # while full sum over k pairs (k,a) and (-k,b)
            for idx2, (s3, s4) in enumerate(channels):
                A2 = pair_spin_amp(u2, um2, s3, s4)
                val = 0.0j
                for a in range(2):
                    for b in range(2):
                        if mode == "spin_dep":
                            # Part A: c_{k,a}^dag c_{-k,-a}^dag c_{-k',-a} c_{k',b} * h2[a,b]
                            val += np.conj(A1[a, 1 - a]) * A2[b, 1 - a] * h2[a, b]
                            # Part B: c_{k,a}^dag c_{-k,-b}^dag c_{-k',-b} c_{k',b} * h1[a,b]
                            val += np.conj(A1[a, 1 - b]) * A2[b, 1 - b] * h1[a, b]
                        elif mode == "charge_sym":
                            for g in range(2):
                                val += np.conj(A1[a, g]) * A2[b, g] * h2[a, b]
                                val += np.conj(A1[a, g]) * A2[b, g] * h1[a, b]
                M[idx1, idx2] = val
        return M

    M_sdep = build_pair_mat("spin_dep")
    M_csym = build_pair_mat("charge_sym")

    # Wait! In H_corr, we must remember anticommutation when passing c_{-k',-a} past c_{k',b} and also k <-> -k!
    # Let's check exact diagonalization of a 2-k-pair (4 momentum modes: k1, -k1, k2, -k2) or small 4x4 lattice?
    # Even cleaner: write out the exact full k-sum symmetrized vertex for ALL k in BZ:
    # V_{eff}(k, s1, s2; k', s3, s4) = <0| c_{-k,s2} c_{k,s1} H_int c_{k',s3}^dag c_{-k',s4}^dag |0>
    # Including BOTH (k -> k) and (k -> -k) exchange terms (since H_int sums over all k, -k)!
    # Notice: c_{k',s3}^dag c_{-k',s4}^dag |0> is invariant (up to sign) under k' -> -k', s3 <-> s4!
    def full_bz_pair_vertex(mode):
        # Antisymmetrized state |k,s1; -k,s2> = c_{k,s1}^dag c_{-k,s2}^dag |0>
        # Since sum over k1,k2 in H_int runs over BOTH +k and -k, each pair gets (k,a;-k,b) - (k,b;-k,a) with k->-k!
        def anti_amp(u, um, s1, s2):
            # Coeff of c_{k,a}^dag c_{-k,b}^dag in (c_{k,s1}^dag c_{-k,s2}^dag) is u[a,s1]*um[b,s2]
            # Under k <-> -k, c_{-k,s2}^dag c_{k,s1}^dag = - c_{k,s1}^dag c_{-k,s2}^dag -> already the SAME two-electron state!
            # Wait: for the vertex c_{k1,a}^dag c_{-k1,b}^dag, k1 can equal +k OR -k!
            # If k1 = +k: gives u[a,s1]*um[b,s2]
            # If k1 = -k: gives -um[a,s1]? Wait: c_{-k,a}^dag c_{k,b}^dag = - c_{k,b}^dag c_{-k,a}^dag -> -u[b,s1]*um[a,s2]!
            return (u, um)

        M = np.zeros((4, 4), dtype=complex)
        for idx1, (s1, s2) in enumerate(channels):
            # |ket_bra> = c_{k,s1}^dag c_{-k,s2}^dag |0>
            # Overlap <0| c_{-k,s2} c_{k,s1} c_{k1,a}^dag c_{-k1,b}^dag |0>:
            #   for k1 = +k: +conj(u1[a,s1] * um1[b,s2])
            #   for k1 = -k: -conj(um1[a,s2] * u1[b,s1])
            def bra(k_sign, a, b):
                if k_sign > 0:
                    return np.conj(u1[a, s1] * um1[b, s2])
                else:
                    return -np.conj(um1[a, s2] * u1[b, s1])

            for idx2, (s3, s4) in enumerate(channels):
                def ket(kp_sign, c, d):
                    if kp_sign > 0:
                        return u2[c, s3] * um2[d, s4]
                    else:
                        return -um2[c, s4] * u2[d, s3]

                val = 0.0j
                for ks in (+1, -1):
                    hk = h1 if ks > 0 else T_mat(-0.7, -0.4, 0.5)
                    for kps in (+1, -1):
                        hkp = h2 if kps > 0 else T_mat(-1.1, 0.3, 0.5)
                        for a in range(2):
                            for b in range(2):
                                if mode == "spin_dep":
                                    # Term A: h(k')_{ab} c_{k1,a}^dag c_{-k1,-a}^dag c_{-k2,-a} c_{k2,b}
                                    # Wait: c_{-k2,-a} c_{k2,b} acting on c_{k2,c}^dag c_{-k2,d}^dag |0> = delta_{b,c} delta_{-a,d}
                                    val += bra(ks, a, 1 - a) * ket(kps, b, 1 - a) * hkp[a, b]
                                    # Term B: h(k)_{ab} c_{k1,a}^dag c_{-k1,-b}^dag c_{-k2,-b} c_{k2,b}
                                    val += bra(ks, a, 1 - b) * ket(kps, b, 1 - b) * hk[a, b]
                                elif mode == "charge_sym":
                                    for g in range(2):
                                        val += bra(ks, a, g) * ket(kps, b, g) * hkp[a, b]
                                        val += bra(ks, a, g) * ket(kps, b, g) * hk[a, b]
                M[idx1, idx2] = val
        return M

    M_full_sdep = full_bz_pair_vertex("spin_dep")
    M_full_csym = full_bz_pair_vertex("charge_sym")

    # Check against H18 Eq. (32) kernel!
    # At k1=(0.7,0.4), k2=(1.1,-0.3), what are eps_{k1, s} and eps_{k2, s}?
    # Notice: in H18, the correlated hopping term has sign -t -> +(Dt/t)*(-t) = -Dt!
    # So h_mat has -2t(...) for hopping and -2V_SO(...) for Rashba.
    # For M_full_sdep: check ratio of M_full_sdep[0,0] (++,++) to eps_{k1,+} + eps_{k2,+}!
    e1p = -2.0 * (np.cos(0.7) + np.cos(0.4)) - 2.0 * 0.5 * l1
    e1m = -2.0 * (np.cos(0.7) + np.cos(0.4)) + 2.0 * 0.5 * l1
    e2p = -2.0 * (np.cos(1.1) + np.cos(-0.3)) - 2.0 * 0.5 * l2
    e2m = -2.0 * (np.cos(1.1) + np.cos(-0.3)) + 2.0 * 0.5 * l2

    # ALSO solve a full 4x4 spin-Nambu BdG self-consistency WITH BOTH intra- and inter-band pairing
    # generated by the exact microscopic spin_dep vertex (U + correlated hopping + correlated Rashba)!
    # Let's check: in 4x4 spin-Nambu basis Psi_k = (c_{k,up}, c_{k,dn}, c_{-k,up}^dag, c_{-k,dn}^dag)^T,
    # H_BdG(k) = [[ h0(k) - mu I,  Delta_mat(k) ],
    #             [ Delta_mat(k)^dag, -(h0(-k)^T - mu I) ]]
    # where Delta_mat(k)_{a,b} comes from the mean-field decoupling of:
    #   H_int = U sum_i n_{i,up} n_{i,dn} + (Dt/t) sum_{ij,ab} h_{ij,ab} c_{i,a}^dag c_{j,b} (n_{i,-a} + n_{j,-b})
    # Let's derive the exact 4x4 mean-field gap Delta_mat(k) in spin space!
    # Wait: let's check both U and the exact H18 spin-dep term!
    # First check what M_full_sdep[0:2, 0:2] equals numerically!
    return {
        "H_sing_in_helicity_abs": np.abs(H_sing).tolist(),
        "H_trip_rashba_in_helicity_abs": np.abs(H_trip_g).tolist(),
        "H_trip_perp_in_helicity_abs": np.abs(H_trip_perp).tolist(),
        "H_trip_z_in_helicity_abs": np.abs(H_trip_z).tolist(),
        "diag_h0_k1": np.round(diag1.real, 12).tolist(),
        "eps_k1_pm": [float(e1p), float(e1m)],
        "eps_k2_pm": [float(e2p), float(e2m)],
        "M_full_spin_dep_abs": np.abs(M_full_sdep).tolist(),
        "M_full_spin_dep_real": np.real(M_full_sdep).tolist(),
        "M_full_spin_dep_imag": np.imag(M_full_sdep).tolist(),
        "M_full_charge_sym_abs": np.abs(M_full_csym).tolist(),
    }


def solve_full_4x4_spin_nambu_check() -> dict:
    """Self-consistently solve the FULL 4x4 spin-Nambu BdG equations for the microscopic
    dynamic Hubbard + Rashba model (keeping ALL intra- AND inter-helicity pairing terms!),
    and compare against the intraband-only solver across V_SO and U!
    """
    print("[Part 1] Solving exact 4x4 spin-Nambu BdG (with interband terms) vs intraband BdG...", flush=True)
    # First verify the exact factor linking real-space correlated hopping to H18 Eq. (32):
    # In H18 Eq. (12)-(14):
    #   H = -t sum_{<ij>,s} c_{is}^dag c_{js} + Dt sum_{<ij>,s} c_{is}^dag c_{js} (n_{i,-s} + n_{j,-s})
    #       + V_SO sum... (bare Rashba) - (Dt/t) V_SO sum... (correlated Rashba)
    # Wait: in H18, correlated hopping has coefficient +Dt when kinetic hopping is -t (so effective hopping is
    # t_eff = t - Dt(n_i + n_j)), i.e., opposite sign to -t!
    # Look at our test k1,k2: with h_mat = -2t(cos kx + cos ky)I + g.sigma, a coefficient -(Dt/t) in front of
    # h_{ij,ab} c_{i,a}^dag c_{j,b} (n_{i,-a} + n_{j,-b}) gives +Dt for the hopping part!
    # Let's verify the EXACT mean-field equations of H_micro = H_0 + U sum_i n_{i,up} n_{i,dn}
    #   - (Dt/t) sum_{i,j,a,b} h_{ij,ab} c_{i,a}^dag c_{j,b} (n_{i,-a} + n_{j,-b})
    # Wait: remember normal ordering and Fock/Hartree shifts vs pairing-only BdG (H18 keeps only the pairing
    # decoupling of Dt, absorption of Hartree into mu/renormalized hopping or bare dispersion!).
    # Let's evaluate the EXACT anomalous expectation values <c_{-k,b} c_{k,a}> in 4x4 Nambu BdG!
    Nk = 51
    U = 75.0
    n = 1.875
    V_SO = 0.5
    sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk, t=T_HOP, Vso=V_SO, periodic=True)
    N2 = float(Nk * Nk)

    # Solve standard intraband BdG first on same Nk=81 grid:
    intra = solve_bdg_point(U, n, V_SO, Nk)
    bdg_i = intra["bdg"]

    # Build 2x2 spin matrices h0(k) and h_corr(k):
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ep0 = -2.0 * T_HOP * (np.cos(KX) + np.cos(KY))
    gx = -2.0 * V_SO * np.sin(KY)
    gy = 2.0 * V_SO * np.sin(KX)
    h0 = np.zeros((Nk, Nk, 2, 2), dtype=complex)
    h0[..., 0, 0] = ep0
    h0[..., 1, 1] = ep0
    h0[..., 0, 1] = gx - 1j * gy
    h0[..., 1, 0] = gx + 1j * gy

    # Verify eigenvalues of h0 match eps[..., 0], eps[..., 1]
    ev_h0 = np.linalg.eigvalsh(h0)
    # Note eigvalsh returns ascending: [s=+1 (lower), s=-1 (upper)]
    eig_err = float(np.max(np.abs(ev_h0[..., 0] - eps[..., 0])) + np.max(np.abs(ev_h0[..., 1] - eps[..., 1])))

    # Now derive the pairing kernel of H_micro = U n_up n_dn - (Dt/t) sum_{ij,ab} h_{ij,ab} c_{i,a}^dag c_{j,b} (n_{i,-a} + n_{j,-b})
    # Look carefully at the mean-field pairing decoupling of:
    #   H_pair = (1/N^2) sum_{k,k'} [ U c_{k,up}^dag c_{-k,dn}^dag c_{-k',dn} c_{k',up}
    #            - (Dt/t) sum_{a,b} ( h_{ab}(k') c_{k,a}^dag c_{-k,-a}^dag c_{-k',-a} c_{k',b}
    #                               + h_{ab}(k)  c_{k,a}^dag c_{-k,-b}^dag c_{-k',-b} c_{k',b} ) ]
    # WAIT! Look closely at the spin indices in H_int:
    # Let f_{ab}(k) = <c_{-k,b} c_{k,a}> (note: F_{k,ab} = <c_{k,a} c_{-k,b}> = -f_{ab}(k) = +f_{ba}(-k)!).
    # Let's compute the exact pair mean-field energy E_pair = <H_pair> as a functional of F_k = <c_{k} c_{-k}^T>:
    # 1. Hubbard U term:
    #    U * <c_{k,up}^dag c_{-k,dn}^dag> <c_{-k',dn} c_{k',up}>
    #    Define P_sing = (1/N^2) sum_k <c_{-k,dn} c_{k,up}> = -(1/N^2) sum_k F_{k, up, dn}.
    #    Wait: with c_{k,up} c_{-k,dn} - c_{k,dn} c_{-k,up}:
    #    <H_U> / N^2 = U * | (1/N^2) sum_k F_{k,0,1} |^2!
    #    Note: in spin singlet, F_{k,1,0} = -F_{-k,0,1}, so avg(F_{0,1}) = -avg(F_{1,0})!
    # 2. Correlated hopping term (Hermitized: (1/2)[H_corr + H_corr^dag]):
    #    H_corr = -(Dt/t) sum_{i,j,a,b} h_{ij,ab} c_{i,a}^dag c_{j,b} (n_{i,-a} + n_{j,-b})
    #    Look at the two operators:
    #    (i)  c_{i,a}^dag n_{i,-a} c_{j,b} = c_{i,a}^dag c_{i,-a}^dag c_{i,-a} c_{j,b}:
    #         This creates an ON-SITE singlet at site i (<c_{i,a}^dag c_{i,-a}^dag>) and annihilates
    #         <c_{i,-a} c_{j,b}>!
    #    (ii) c_{i,a}^dag n_{j,-b} c_{j,b} = - c_{i,a}^dag c_{j,-b}^dag c_{j,b} c_{j,-b}:
    #         This annihilates an ON-SITE singlet at site j (<c_{j,b} c_{j,-b}>) and creates
    #         <c_{i,a}^dag c_{j,-b}^dag>!
    #    WAIT A SECOND!! LOOK AT WHAT WE JUST FOUND IN REAL SPACE!!
    #    In BOTH (i) and (ii), one pair is ON-SITE (therefore PURE SPIN-SINGLET!) and the other pair is ON BOND (i,j)!
    #    Wait: for (i), <c_{i,a}^dag c_{i,-a}^dag> has a=up -> +<c_{i,up}^dag c_{i,dn}^dag>, a=dn -> -<c_{i,up}^dag c_{i,dn}^dag>!
    #    Let Delta_loc = <c_{i,dn} c_{i,up}> = (1/N^2) sum_k <c_{-k,dn} c_{k,up}>!
    #    Then the quadratic BdG matrix Delta_{k} (in 1/2 sum_k c_k^dag Delta_k c_{-k}^dag + h.c.) equals:
    #    Wait: let's check both U and the Dt/t terms on Delta_k!
    #    - U term gives: Delta^{(U)}_{0,1} = -U Delta_loc? Wait: U c_{k,up}^dag c_{-k,dn}^dag <c_{-k',dn} c_{k',up}>:
    #      Wait: in sum_k [ Delta_k_{ab} c_{k,a}^dag c_{-k,b}^dag + h.c. ] with H_BdG = [[h0-mu, Delta], [Delta^dag, -(h0(-k)^T-mu)]],
    #      note that the 4x4 Nambu bilinear (1/2) Psi_k^dag H_BdG(k) Psi_k expands to:
    #      (1/2) [ c_{k,a}^dag Delta_{ab}(k) c_{-k,b}^dag + c_{-k,a}^dag (-Delta_{ba}(-k)) c_{k,b}^dag ]? Wait:
    #      Check! c_{-k,a} H_{21} c_{k,b}: in (1/2) Psi_k^dag H_BdG(k) Psi_k:
    #      Top-right block gives (1/2) sum_k c_{k,a}^dag Delta_{ab}(k) c_{-k,b}^dag!
    #      To match H_int = sum_k c_{k,up}^dag c_{-k,dn}^dag * (U * P_0), since summing over ALL k counts (k, -k) once for c_{k,up}^dag c_{-k,dn}^dag
    #      AND once for c_{-k,dn}^dag c_{k,up}^dag = -c_{k,up}^dag c_{-k,dn}^dag?
    #      Let's be 100% rigorous by checking V_SO = 0 against the solved intraband BdG first!

    # Check exact correspondence at V_SO=0 on Nk=81:
    # In intraband BdG at V_SO=0, pair amplitude <c_{k,up} c_{-k,dn}> = -<c_{k,dn} c_{-k,up}> = +b_k (up to sign).
    # Specifically, Delta_ks = Delta_0 - (Delta_S / 4t) eps_k, where:
    #   Delta_0 = -(1/4N^2) sum_{k,s} (U + 8 Dt s_k) Delta_ks / (2 E_ks) * 2 = -(1/4N^2) sum_{k,s} V_{ks} Delta_ks / E_ks
    #   Delta_S = -(2 Dt / N^2) sum_{k,s} Delta_ks / E_ks
    # Let's check: the factor (1/2) in 4x4 Nambu means (1/2) sum_k [ c_{k,a}^dag Delta_{ab}(k) c_{-k,b}^dag + h.c. ]
    # where Delta_{ab}(k) = -Delta_{ba}(-k) (fermionic antisymmetry).
    # For pure singlet Delta(k) = D_sing(k) * (i sigma_y) = [[0, D_sing(k)], [-D_sing(k), 0]]:
    # Then (1/2) sum_k c_k^dag Delta(k) c_{-k}^dag = (1/2) sum_k D_sing(k) (c_{k,up}^dag c_{-k,dn}^dag - c_{k,dn}^dag c_{-k,up}^dag)
    #   = sum_k D_sing(k) c_{k,up}^dag c_{-k,dn}^dag (for even D_sing(-k) = D_sing(k))!
    # Let's verify that 4x4 Nambu diagonalization of [[h0(k)-mu, D_ks*(i sy)], ...] recovers EXACTLY
    # N_spin and F_spin of `helicity_density_matrix.py`!
    U0_s, U0_sm = hdm.helicity_spinors(bdg_i)
    # Intraband gap in helicity basis is:
    # F_band = [[ e^{-i th} b_+, 0 ], [ 0, -e^{-i th} b_- ]] => Delta_band = [[ s e^{-i th} D_k+ ... ]]
    # Wait: in 4x4 Nambu, for single-band BdG [[xi, D], [D*, -xi]], <c_k c_{-k}> = -D / (2E)!
    # Check sign: in H_BdG = [[xi, D], [D*, -xi]], eigenvalues are -E, +E.
    # Ground state fills the negative-energy state: psi_- = (u, v)^T with (xi+E)u + D v = 0 -> u*v = -D/(2E)!
    # Wait: check <c c> = u* v (since alpha_- = u* c + v* c^dag -> c = u alpha_+ + v* alpha_-^dag? Let's check directly!)
    Delta_spin_intra = np.zeros((Nk, Nk, 2, 2), dtype=complex)
    hp = hdm.helicity_phase(bdg_i)
    Delta_band = np.zeros((Nk, Nk, 2, 2), dtype=complex)
    Delta_band[..., 0, 0] = +np.conj(hp) * bdg_i["Delta_ks"][..., 0]
    Delta_band[..., 1, 1] = -np.conj(hp) * bdg_i["Delta_ks"][..., 1]
    Delta_band[ssin <= 1e-14] = 0.0
    # Transform gap: H_pair = 1/2 c_band^dag Delta_band c_{-band}^dag
    # Since c_band = U_k^dag c_spin, c_band^dag = c_spin^dag U_k:
    # Delta_spin(k) = U_k Delta_band(k) U_{-k}^T!
    Delta_spin_intra = np.einsum("...ab,...bc,...dc->...ad", U0_s, Delta_band, U0_sm)

    # Diagonalize 4x4 H_BdG at every k:
    mu_i = float(bdg_i["mu"])
    h0_m_T = np.swapaxes(np.roll(np.flip(h0, axis=(0, 1)), shift=(1, 1), axis=(0, 1)), -1, -2)
    # Actually -k of KX,KY on endpoint=False (-pi..pi): KX[i,j] = -pi + 2pi*i/Nk? Wait: meshgrid(kx,kx) has KY on axis 0, KX on axis 1!
    # Check where -KX[i,j], -KY[i,j] live: since -pi is at index 0 (not periodic with +pi inside array),
    # for index m in 0..Nk-1, kx[m] = -pi + 2*pi*m/Nk => -kx[m] = pi - 2*pi*m/Nk = (-pi + 2*pi*(Nk-m)/Nk) mod 2pi!
    #Wait: for m=0, kx[0]=-pi, -kx[0]=+pi == -pi (mod 2pi) -> index 0!
    # For m>0, Nk - m! Wait: if m=1, kx=-pi+d, -kx=pi-d -> index Nk-1? Check: kx[Nk-1] = -pi + 2pi*(Nk-1)/Nk = pi - 2pi/Nk = -kx[1]!
    # So index (-m) % Nk IS EXACTLY -k (mod 2pi) for ALL m = 0..Nk-1!
    idx_neg = (-np.arange(Nk)) % Nk
    h0_neg = h0[np.ix_(idx_neg, idx_neg)]
    # Verify KX[idx_neg] == -KX mod 2pi:
    k_neg_err = float(np.max(np.abs(np.exp(1j * KX[np.ix_(idx_neg, idx_neg)]) - np.exp(-1j * KX))))

    H4 = np.zeros((Nk, Nk, 4, 4), dtype=complex)
    H4[..., :2, :2] = h0 - mu_i * np.eye(2)
    H4[..., :2, 2:] = Delta_spin_intra
    H4[..., 2:, :2] = np.swapaxes(Delta_spin_intra.conj(), -1, -2)
    H4[..., 2:, 2:] = -(np.swapaxes(h0_neg, -1, -2) - mu_i * np.eye(2))

    evals4, evecs4 = np.linalg.eigh(H4)
    # Occupied negative-energy states are indices 0, 1:
    V_occ = evecs4[..., :, :2]  # shape (Nk, Nk, 4, 2): columns are negative-energy eigenstates
    # For Psi_k = (c_{k,up}, c_{k,dn}, c_{-k,up}^dag, c_{-k,dn}^dag)^T,
    # Wait: density matrix <Psi_k,I^dag Psi_k,J> = (V_occ @ V_occ^dag)_{J, I} (transpose of projector!):
    P_occ = np.einsum("...ia,...ja->...ij", V_occ, V_occ.conj())
    # Let's check: P_occ[i, j] = sum_{occ} V[i, a] V*[j, a] = <Psi_j^dag Psi_i>!
    N_spin_4x4 = P_occ[..., :2, :2].swapaxes(-1, -2)   # <c_{k,a}^dag c_{k,b}> = P_occ[b, a]
    F_spin_4x4 = P_occ[..., :2, 2:]                    # <c_{-k,b} c_{k,a}> = P_occ[a, 2+b] -> check sign vs F_spin!

    Ns_ref, Fs_ref = hdm.momentum_correlators(bdg_i, basis="spin")
    nontrim = ssin > 1e-14
    n4_err = float(np.max(np.abs(N_spin_4x4[nontrim] - Ns_ref[nontrim])))
    n4_err_trim = float(np.max(np.abs(N_spin_4x4[~nontrim] - Ns_ref[~nontrim]))) if np.any(~nontrim) else 0.0
    f4_err_neg = float(np.max(np.abs(-F_spin_4x4[nontrim] - Fs_ref[nontrim])))
    B_from_intra = P_occ[..., :2, 2:]
    f_match_neg_T = float(np.max(np.abs((-np.swapaxes(B_from_intra, -1, -2) - Fs_ref)[nontrim])))

    # Solve the exact 4x4 spin-Nambu BdG self-consistently via fsolve (Newton-Krylov / Powell)
    # over (d0, ds, mu), comparing:
    #   (A) Full microscopic Hamiltonian WITH correlated Rashba hopping (h_int = h0)
    #   (B) Pure spin-singlet interaction WITHOUT correlated Rashba (h_int = ep0 * I)
    isy = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=complex)

    def energy_micro(B_k):
        B_loc = np.sum(B_k, axis=(0, 1)) / N2
        b_s = 0.5 * (B_loc[0, 1] - B_loc[1, 0])
        E_U = U * (abs(b_s) ** 2)
        M1 = np.einsum("...ab,...bc->...ac", h0, B_k)
        m1 = np.sum(M1, axis=(0, 1)) / N2
        t1 = sum(np.conj(B_loc[a, 1 - a]) * m1[a, 1 - a] for a in range(2))
        t2 = sum(
            (np.sum(h0[..., a, b] * np.conj(B_k[..., a, 1 - b])) / N2) * B_loc[b, 1 - b]
            for a in range(2)
            for b in range(2)
        )
        return float(np.real(E_U - (DT / T_HOP) * 0.5 * ((t1 + t2) + np.conj(t1 + t2))))

    def run_4x4_fsolve(include_corr_rashba: bool):
        h_int_mat = h0 if include_corr_rashba else (ep0[..., None, None] * np.eye(2, dtype=complex))

        def eval_state(d0, ds, mu_val):
            D_spin = np.einsum(
                "ijab,bc->ijac",
                d0 * np.eye(2, dtype=complex)[None, None] - (ds / (4.0 * T_HOP)) * h_int_mat,
                isy,
            )
            Hm = np.zeros((Nk, Nk, 4, 4), dtype=complex)
            Hm[..., :2, :2] = h0 - mu_val * np.eye(2)
            Hm[..., :2, 2:] = D_spin
            Hm[..., 2:, :2] = np.swapaxes(D_spin.conj(), -1, -2)
            Hm[..., 2:, 2:] = -(np.swapaxes(h0_neg, -1, -2) - mu_val * np.eye(2))
            evl, evc = np.linalg.eigh(Hm)
            Vo = evc[..., :, :2]
            Po = np.einsum("...ia,...ja->...ij", Vo, Vo.conj())
            Bk = Po[..., :2, 2:]
            Nk_mat = Po[..., :2, :2].swapaxes(-1, -2)
            n_calc = float(np.sum(np.trace(Nk_mat, axis1=-2, axis2=-1)).real / N2)

            B_loc = np.sum(Bk, axis=(0, 1)) / N2
            b_s = float(np.real(0.5 * (B_loc[0, 1] - B_loc[1, 0])))
            M1 = np.einsum("...ab,...bc->...ac", h_int_mat, Bk)
            m1 = np.sum(M1, axis=(0, 1)) / N2
            M1h = np.einsum("...ba,...bc->...ac", h_int_mat.conj(), Bk)
            m1h = np.sum(M1h, axis=(0, 1)) / N2
            D_raw = np.zeros((Nk, Nk, 2, 2), dtype=complex)
            for p in range(2):
                q = 1 - p
                D_raw[..., p, q] += 0.5 * (m1[p, q] + m1h[p, q])
                for qq in range(2):
                    D_raw[..., p, qq] += 0.5 * (
                        h_int_mat[..., p, 1 - qq] * B_loc[1 - qq, qq]
                        + np.conj(h_int_mat[..., 1 - qq, p]) * B_loc[1 - qq, qq]
                    )
            D_raw_neg_T = np.swapaxes(D_raw[np.ix_(idx_neg, idx_neg)], -1, -2)
            D_new = np.zeros((Nk, Nk, 2, 2), dtype=complex)
            D_new[..., 0, 1] = +U * b_s
            D_new[..., 1, 0] = -U * b_s
            D_new += -(DT / T_HOP) * (D_raw - D_raw_neg_T)
            d0_new = -float(np.mean(D_new[..., 0, 1]).real)
            ds_new = -float(
                np.mean((-ep0 / (4.0 * T_HOP)) * D_new[..., 0, 1]).real
                / np.mean((ep0 / (4.0 * T_HOP)) ** 2)
            )
            return D_spin, D_new, evl, Bk, Nk_mat, d0_new, ds_new, n_calc

        def res(x):
            d0, ds, mu_val = float(x[0]), float(x[1]), float(x[2])
            _, _, _, _, _, d0_new, ds_new, n_calc = eval_state(d0, ds, mu_val)
            return [d0 - d0_new, ds - ds_new, n_calc - n]

        x0 = np.array([float(bdg_i["Delta0"]), float(bdg_i["DeltaS"]), float(bdg_i["mu"])])
        x_sol, info, ier, msg = fsolve(res, x0, full_output=True, xtol=1e-12)
        D_spin, D_new, evl, B_fin, N_fin, _, _, n_fin = eval_state(*x_sol)

        D_band_4 = np.einsum("...ba,...bc,...cd->...ad", U0_s.conj(), D_spin, U0_sm.conj())
        B_band_4 = np.einsum("...ba,...bc,...cd->...ad", U0_s.conj(), B_fin, U0_sm.conj())
        N_band_4 = np.einsum("...ba,...bc,...cd->...ad", U0_s, N_fin, U0_s.conj())

        E_kin = float(np.sum(np.einsum("...ab,...ba->...", h0, N_fin)).real / N2)
        E_tot = E_kin + energy_micro(B_fin) if include_corr_rashba else np.nan
        max_inter_D = float(np.max(np.abs(D_band_4[..., 0, 1][nontrim])))
        max_inter_B = float(np.max(np.abs(B_band_4[..., 0, 1][nontrim])))
        max_inter_N = float(np.max(np.abs(N_band_4[..., 0, 1][nontrim])))
        rms_inter_B = float(np.sqrt(np.mean(np.abs(B_band_4[..., 0, 1][nontrim]) ** 2)))
        rms_intra_B = float(
            np.sqrt(
                0.5 * (
                    np.mean(np.abs(B_band_4[..., 0, 0][nontrim]) ** 2)
                    + np.mean(np.abs(B_band_4[..., 1, 1][nontrim]) ** 2)
                )
            )
        )
        # Spin-basis triplet amplitude d_vec = Tr(i sigma_y sigma D_spin) / 2 (dx, dy)
        # D_spin = (d0_s I + d . sigma) (i sigma_y) => d_x = 0.5*(D_11 - D_00), d_y = 0.5i*(D_00 + D_11)
        dx_k = 0.5 * (D_spin[..., 1, 1] - D_spin[..., 0, 0])
        dy_k = 0.5j * (D_spin[..., 0, 0] + D_spin[..., 1, 1])
        rms_triplet_spin = float(np.sqrt(np.mean(np.abs(dx_k) ** 2 + np.abs(dy_k) ** 2)))
        rms_singlet_spin = float(np.sqrt(np.mean(np.abs(0.5 * (D_spin[..., 0, 1] - D_spin[..., 1, 0])) ** 2)))

        # Spin-basis RDM concurrence at r=(1,0) and r=(0.25,0) directly from N_fin and F_fin = -B_fin
        F_fin = -B_fin
        rdm_metrics = {}
        for r_lbl, r_vec in [("r100", np.array([1.0, 0.0])), ("r025", np.array([0.25, 0.0]))]:
            ph_r = np.exp(1j * (KX * r_vec[0] + KY * r_vec[1]))
            N_A_m = np.sum(N_fin, axis=(0, 1)) / N2
            N_AB_m = np.einsum("ij,ijab->ab", ph_r, N_fin) / N2
            F_AB_m = np.einsum("ij,ijab->ab", ph_r.conj(), F_fin) / N2
            corr_m = {
                "N_A": N_A_m,
                "N_B": N_A_m.copy(),
                "N_AB": N_AB_m,
                "N_BA": N_AB_m.conj().T,
                "F_AB": F_AB_m,
                "F_BA": -F_AB_m.T,
            }
            rho_m, w_m = hdm.conditional_two_qubit_density(corr_m)
            rdm_metrics[r_lbl] = {"C": float(hdm.concurrence(rho_m)), "weight": float(w_m)}

        return {
            "converged": bool(ier == 1),
            "residual_max": float(np.max(np.abs(res(x_sol)))),
            "D_matrix_residual": float(np.max(np.abs(D_new - D_spin))),
            "d0": float(x_sol[0]),
            "ds": float(x_sol[1]),
            "mu": float(x_sol[2]),
            "n_calc": n_fin,
            "E_min": float(np.min(np.abs(evl))),
            "max_inter_D_band_nontrim": max_inter_D,
            "max_inter_B_band_nontrim": max_inter_B,
            "max_inter_N_band_nontrim": max_inter_N,
            "rms_inter_B_band_nontrim": rms_inter_B,
            "rms_intra_B_band_nontrim": rms_intra_B,
            "inter_to_intra_ratio": float(rms_inter_B / max(rms_intra_B, 1e-15)),
            "rms_triplet_spin": rms_triplet_spin,
            "rms_singlet_spin": rms_singlet_spin,
            "triplet_to_singlet_spin_ratio": float(rms_triplet_spin / max(rms_singlet_spin, 1e-15)),
            "Delta0_intra_ref": float(bdg_i["Delta0"]),
            "DeltaS_intra_ref": float(bdg_i["DeltaS"]),
            "mu_intra_ref": float(bdg_i["mu"]),
            "E_tot_4x4": E_tot,
            "spin_rdm": rdm_metrics,
        }

    res_micro_full = run_4x4_fsolve(include_corr_rashba=True)
    res_singlet_only = run_4x4_fsolve(include_corr_rashba=False)

    # Also test a TRIM-hitting even grid Nk_even=40 (contains all 4 TRIMs) to confirm
    # that spin-singlet Delta_spin at TRIMs is 100% inter-helicity (U_{-k_T} = U_{k_T})!
    Nk_ev = 40
    _, ssin_ev, eps_ev, KX_ev, KY_ev, _ = fs.make_grid(Nk_ev, t=T_HOP, Vso=V_SO, periodic=True)
    sol_ev = solve_bdg_point(U, n, V_SO, Nk_ev)
    bdg_ev = sol_ev["bdg"]
    ep0_ev = -2.0 * T_HOP * (np.cos(KX_ev) + np.cos(KY_ev))
    gx_ev = -2.0 * V_SO * np.sin(KY_ev)
    gy_ev = +2.0 * V_SO * np.sin(KX_ev)
    h0_ev = np.zeros((Nk_ev, Nk_ev, 2, 2), dtype=complex)
    h0_ev[..., 0, 0] = ep0_ev
    h0_ev[..., 1, 1] = ep0_ev
    h0_ev[..., 0, 1] = gx_ev - 1j * gy_ev
    h0_ev[..., 1, 0] = gx_ev + 1j * gy_ev
    D_ev = np.einsum(
        "ijab,bc->ijac",
        bdg_ev["Delta0"] * np.eye(2, dtype=complex)[None, None] - (bdg_ev["DeltaS"] / (4.0 * T_HOP)) * h0_ev,
        isy,
    )
    trim_mask = ssin_ev <= 1e-14
    U_ev, _ = hdm.helicity_spinors(bdg_ev)
    # At TRIMs, k_T == -k_T mod G so true U_{-k_T} == U_{k_T} (NOT Z U_{k_T}):
    D_trim_band = np.einsum("...ba,...bc,...cd->...ad", U_ev[trim_mask].conj(), D_ev[trim_mask], U_ev[trim_mask].conj())
    trim_inter_amp = float(np.max(np.abs(D_trim_band[..., 0, 1])))
    trim_intra_amp = float(np.max(np.abs(D_trim_band[..., 0, 0])))

    return {
        "h0_eig_err": eig_err,
        "k_neg_index_err": k_neg_err,
        "N4x4_vs_Nspin_err_nontrim": n4_err,
        "N4x4_vs_Nspin_err_trim": n4_err_trim,
        "F4x4_vs_Fspin_err_neg_nontrim": f4_err_neg,
        "F4x4_vs_Fspin_err_neg_T_nontrim": f_match_neg_T,
        "trim_count_even40": int(np.sum(trim_mask)),
        "trim_inter_helicity_gap_max": trim_inter_amp,
        "trim_intra_helicity_gap_max": trim_intra_amp,
        "full_4x4_with_corr_rashba": res_micro_full,
        "full_4x4_pure_singlet_Dt": res_singlet_only,
    }


# =============================================================================
# Section 1.9-1.11: QPT Sensitivity & Recalculated Derivatives
# =============================================================================

def fast_band_spin_concurrences(bdg: dict, r025: np.ndarray, r100: np.ndarray) -> dict:
    """Fast vectorized evaluator of spin and band concurrences across G0, G3, G4 at r025 and r100.
    Exact algebraic equivalence to eval_gauge_from_callables (checked to 1e-15).
    """
    KX, KY = bdg["KX"], bdg["KY"]
    N2 = float(KX.size)
    # Diagonal band arrays (shape Nk, Nk, 2)
    occ = np.abs(bdg["v_ks"]) ** 2
    pair = bdg["Delta_ks"] / (2.0 * bdg["E_ks"])
    lam = bdg["sqrt_sin"]
    nondeg = bool(np.max(np.abs(bdg["epsilon_ks"][..., 0] - bdg["epsilon_ks"][..., 1])) > 1e-12)
    phase = hdm.helicity_phase(bdg)
    fb_diag = np.empty_like(pair, dtype=complex)
    fb_diag[..., 0] = np.conj(phase) * pair[..., 0]
    fb_diag[..., 1] = -np.conj(phase) * pair[..., 1]
    fb_diag[lam <= 1e-14] = 0.0

    # Spin correlators (computed once per bdg)
    U, U_m = hdm.helicity_spinors(bdg)
    Nb_2x2 = np.zeros(KX.shape + (2, 2), dtype=complex)
    Fb_2x2 = np.zeros(KX.shape + (2, 2), dtype=complex)
    Nb_2x2[..., 0, 0] = occ[..., 0]
    Nb_2x2[..., 1, 1] = occ[..., 1]
    if nondeg:
        Fb_2x2[..., 0, 0] = fb_diag[..., 0]
        Fb_2x2[..., 1, 1] = fb_diag[..., 1]
    else:
        Fb_2x2[..., 0, 0] = np.conj(phase) * pair[..., 0]
        Fb_2x2[..., 1, 1] = -np.conj(phase) * pair[..., 1]
    Ns = np.einsum("...ab,...bc,...dc->...ad", U.conj(), Nb_2x2, U)
    Fs = np.einsum("...ab,...bc,...dc->...ad", U, Fb_2x2, U_m)

    NA_band = np.diag(np.sum(occ, axis=(0, 1)) / N2).astype(complex)
    NA_spin = np.sum(Ns, axis=(0, 1)) / N2

    # Gauge factors e^{-i(phi_s(k)+phi_s(-k))} for G0=1, G3=exp(-1.6i cos kx), G4=exp(-0.8i (cos kx+cos ky))
    g_facs = {
        "G0": np.ones_like(KX, dtype=complex),
        "G3": np.exp(-1.6j * np.cos(KX)),
        "G4": np.exp(-0.8j * (np.cos(KX) + np.cos(KY))),
    }

    def conc_from_corr(NA, NAB, FAB):
        corr = {"N_A": NA, "N_B": NA, "N_AB": NAB, "N_BA": NAB.conj().T, "F_AB": FAB, "F_BA": -FAB.T}
        rho, _ = hdm.conditional_two_qubit_density(corr)
        c, _ = raw_wootters(rho)
        return c

    out = {}
    for r_lbl, r_vec in [("025", r025), ("100", r100)]:
        ph_r = np.exp(1j * (KX * r_vec[0] + KY * r_vec[1]))
        NAB_s = np.einsum("ij,ijab->ab", ph_r, Ns) / N2
        FAB_s = np.einsum("ij,ijab->ab", ph_r.conj(), Fs) / N2
        out[f"spin_{r_lbl}"] = conc_from_corr(NA_spin, NAB_s, FAB_s)

        NAB_b = np.diag(np.einsum("ij,ijs->s", ph_r, occ) / N2).astype(complex)
        for g_lbl, gf in g_facs.items():
            if r_lbl == "100" and g_lbl == "G4":
                continue
            FAB_b = np.diag(np.einsum("ij,ijs->s", ph_r.conj() * gf, fb_diag) / N2)
            out[f"band_{g_lbl}_{r_lbl}"] = conc_from_corr(NA_band, NAB_b, FAB_b)
    return out


def audit_qpt_derivatives() -> dict:
    """Compare C_spin, C_band (under G0, G3=0.8cos(kx), G5=rel-even), C_pair_BZ, S_1B
    across:
      1) U=90, n=7/9 (2nd-order nodal QPT at Vc=1.1487t + Lifshitz transitions)
      2) U=90, n=0.8 (SC essential-singularity onset near n* + Lifshitz V_L)
      3) U=90, n=0.3 (SC onset + ESD at r=0.25a)
      4) U=75, n=1.875 (manuscript scan V_SO in [0, 1.5], no SC QPT, Lifshitz V_L=0.6942t)
    at Nk=401 with fine dV=0.02t, r=0.25a and r=1.0a.
    """
    print("[Part 1] Computing QPT & derivative sensitivity across gauges and alternatives...", flush=True)
    Nk = 401
    specs = [
        ("U90_nstar", 90.0, 7.0 / 9.0, np.round(np.arange(0.0, 1.601, 0.02), 4)),
        ("U90_n0.8", 90.0, 0.800, np.round(np.arange(0.0, 1.601, 0.02), 4)),
        ("U90_n0.3", 90.0, 0.300, np.round(np.arange(0.0, 1.601, 0.02), 4)),
        ("U75_n1.875", 75.0, 1.875, np.round(np.arange(0.0, 1.501, 0.025), 4)),
    ]

    csv_rows = []
    curves = {}
    for label, U, n, Vs in specs:
        dv = float(Vs[1] - Vs[0])
        prev = None
        rows = []
        # Sweep downward for smooth continuation
        for V in Vs[::-1]:
            sol = solve_bdg_point(U, n, float(V), Nk, prev=prev)
            if sol["sc"]:
                prev = sol["x"]
            else:
                prev = None
            bdg = sol["bdg"]
            alt = eval_helicity_alternatives(bdg)
            # Evaluate at r=(0.25,0) and r=(1,0) across G0, G3 (0.8 cos kx), G4 (0.4*(cos kx + cos ky))
            r025 = np.array([0.25, 0.0])
            r100 = np.array([1.00, 0.0])
            fc = fast_band_spin_concurrences(bdg, r025, r100)

            rows.append({
                "V_SO": float(V),
                "sc": sol["sc"],
                "D0": float(bdg["Delta0"]),
                "DS": float(bdg["DeltaS"]),
                "mu": float(bdg["mu"]),
                "eGS": sol["eGS"],
                "C_spin_025": fc["spin_025"],
                "C_band_G0_025": fc["band_G0_025"],
                "C_band_G3_025": fc["band_G3_025"],
                "C_band_G4_025": fc["band_G4_025"],
                "C_spin_100": fc["spin_100"],
                "C_band_G0_100": fc["band_G0_100"],
                "C_band_G3_100": fc["band_G3_100"],
                "C_pair_BZ": alt["C_pair_mean"],
                "S_1B_bits": alt["S_1B_mean_bits"],
            })
        rows = rows[::-1]
        V_arr = np.array([r["V_SO"] for r in rows])
        metrics_deriv = {}
        for k in ("C_spin_025", "C_band_G0_025", "C_band_G3_025", "C_band_G4_025",
                  "C_spin_100", "C_band_G0_100", "C_band_G3_100", "C_pair_BZ", "S_1B_bits", "eGS"):
            y = np.array([r[k] for r in rows])
            d1 = np.gradient(y, dv, edge_order=2)
            d2 = np.gradient(d1, dv, edge_order=2)
            # Locate extremum of |d2| in interior [2:-2]
            i_pk = 2 + int(np.argmax(np.abs(d2[2:-2])))
            metrics_deriv[k] = {
                "d1": d1.tolist(),
                "d2": d2.tolist(),
                "min": float(np.min(y)),
                "max": float(np.max(y)),
                "max_abs_d2_interior": float(np.max(np.abs(d2[2:-2]))),
                "V_at_max_abs_d2": float(V_arr[i_pk]),
                "d2_at_peak": float(d2[i_pk]),
            }
        for i, r in enumerate(rows):
            csv_rows.append({
                "sweep": label,
                **r,
                "d2_C_spin_025": metrics_deriv["C_spin_025"]["d2"][i],
                "d2_C_band_G0_025": metrics_deriv["C_band_G0_025"]["d2"][i],
                "d2_C_band_G3_025": metrics_deriv["C_band_G3_025"]["d2"][i],
                "d2_C_pair_BZ": metrics_deriv["C_pair_BZ"]["d2"][i],
                "d2_S_1B_bits": metrics_deriv["S_1B_bits"]["d2"][i],
                "d2_eGS": metrics_deriv["eGS"]["d2"][i],
            })
        curves[label] = {"rows": rows, "derivs": metrics_deriv}
    return {"curves": curves, "csv_rows": csv_rows}


def main() -> int:
    t0 = time.time()
    os.makedirs(os.path.join(HERE, "data", "csv"), exist_ok=True)

    gauge_res = audit_gauge_dependence()
    micro_res = audit_microscopic_interhelicity()
    scf4_res = solve_full_4x4_spin_nambu_check()
    qpt_res = audit_qpt_derivatives()

    # Save CSVs
    if gauge_res["csv_rows"]:
        keys = list(gauge_res["csv_rows"][0].keys())
        with open(os.path.join(HERE, "data", "csv", "part1_gauge_comparison.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(gauge_res["csv_rows"])

    if qpt_res["csv_rows"]:
        keys = list(qpt_res["csv_rows"][0].keys())
        with open(os.path.join(HERE, "data", "csv", "part1_qpt_derivatives_comparison.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(qpt_res["csv_rows"])

    payload = {
        "meta": {"elapsed_sec": round(time.time() - t0, 2), "Nk_gauge_qpt": 401},
        "gauge_dependence": gauge_res["points"],
        "microscopic_vertices": micro_res,
        "full_4x4_spin_nambu": scf4_res,
        "qpt_derivatives": qpt_res["curves"],
    }
    out_json = os.path.join(HERE, "data", "part1_helicity_gauge_audit.json")
    with open(out_json, "w") as f:
        json.dump(payload, f)
    print(f"[Part 1] Saved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
