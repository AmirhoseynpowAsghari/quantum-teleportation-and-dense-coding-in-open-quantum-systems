"""Comprehensive Fresh HHM (arXiv:1801.08988) Reinvestigation Suite.

Covers Sections 2-10:
  Exp 1: Nk convergence (101..801) & TRIM/shifted-BZ handling across all 6 benchmark points
  Exp 2: Spectral projector P_s(k)|up>, canonical lattice anticommutation, & Test A vs Test B
         across G0..G11 + random gauge phases
  Exp 3: Exact occupation-conditioned two-qubit RDM rho^(1,1) (Pi_A^(1) Pi_B^(1)) vs
         4-operator correlation matrix rho^corr & Oh-Kim spin RDM across integer lattice
         vectors {(1,0),(1,1),(2,0),(2,1),(2,2)} and fractional r=(0.25, 0) (raw vs Lowdin),
         plus V_SO -> 0+ limit & normal-vs-anomalous decomposition
  Exp 4: Exact Eq. (13) -> Eq. (14) -> Eq. (20) kernel check, coupled gap equations &
         V_{+-}(k,k') ablation, 4x4 BZ pair-space ED (Eq. 19), & 3x3 full real-space ED
         (Eqs. 2+13) quantifying beyond-BdG interband entanglement S(H_+|H_-)
  Exp 5: Real-space HHM helicity orbital w_s^ref(R) profile, odd/even parity selection rule,
         1/|R|^2 algebraic tail, norm conservation, & Wannier spread <r^2> ~ ln(Nk)
  Exp 6: Density scan n in [0.004, 1.98] (U=75, V_SO=0.5), dense scan n in [0.40, 0.70],
         & V_SO scans at (U=90, n=0.30) and (U=90, n=7/9) locating exact Lifshitz, SC, &
         thermodynamic derivative signatures vs Wootters/gauge artifacts
  Exp 7: Quantum information protocols (C, F_sing, F_opt, chi_DC, S_CHSH) & non-Markovian
         open-system dynamics (Lorentzian AD & OU independent/common dephasing, ESD, revivals)

Outputs:
  research/data/hhm_reinvestigation_results.json
  research/data/csv/reinv_benchmarks_r.csv
  research/data/csv/reinv_test_ab_gauges.csv
  research/data/csv/reinv_density_scan_u75.csv
  research/data/csv/reinv_vso_scan_u90.csv
  research/data/csv/reinv_open_system_dynamics.csv
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from itertools import combinations

import numpy as np
from scipy import linalg

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import fast_solver as fs
import helicity_density_matrix as hdm
import evolution as evo

T_HOP = 1.0
DT = 4.5

I2 = np.eye(2, dtype=complex)
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
PAULIS = (PAULI_X, PAULI_Y, PAULI_Z)
SINGLET = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / np.sqrt(2.0)

DATA_DIR = os.path.join(HERE, "data")
CSV_DIR = os.path.join(DATA_DIR, "csv")
os.makedirs(CSV_DIR, exist_ok=True)


# =============================================================================
# 1. Exact BdG Solver (Strict Residual & Continuation)
# =============================================================================

def make_grid_shifted(Nk: int, t: float = 1.0, Vso: float = 0.0,
                      shift_x: float = 0.0, shift_y: float = 0.0):
    kx = -np.pi + shift_x + 2.0 * np.pi * np.arange(Nk) / Nk
    ky = -np.pi + shift_y + 2.0 * np.pi * np.arange(Nk) / Nk
    KX, KY = np.meshgrid(kx, ky)
    sk = 0.5 * (np.cos(KX) + np.cos(KY))
    ssin = np.sqrt(np.sin(KX) ** 2 + np.sin(KY) ** 2)
    e0 = -4.0 * t * sk
    eps = np.stack([e0 - 2.0 * Vso * ssin, e0 + 2.0 * Vso * ssin], axis=-1)
    return sk, ssin, eps, KX, KY


def solve_hhm_bdg(U: float, n: float, V_SO: float, Nk: int,
                  prev=None, shift=(0.0, 0.0)) -> dict:
    """Solve HHM Eqs. (32)-(34), (37)-(38) with strict convergence check."""
    if shift == (0.0, 0.0):
        sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk, t=T_HOP, Vso=V_SO, periodic=True)
    else:
        sk, ssin, eps, KX, KY = make_grid_shifted(Nk, t=T_HOP, Vso=V_SO,
                                                  shift_x=shift[0], shift_y=shift[1])
    kern = fs.kernel_array(sk, ssin, U, DT, V_SO)
    nrm = fs.normal_state(eps, n)
    muN = float(nrm["mu"])
    lam_c, lam_g, eigv = fs.lambda_exact_and_matrix(eps, kern, Nk, DT, muN, U)

    seeds = []
    if prev is not None:
        seeds.append(np.asarray(prev, float))
    seeds.extend([
        np.array([0.22, -0.78, muN], float),
        np.array([0.25, 1.78, muN], float),
        np.array([0.08, -0.09, muN], float),
    ])
    for sign_v in (+1.0, -1.0):
        for a in (1.2, 0.3):
            seeds.append(np.array([sign_v * a * eigv[0], sign_v * a * eigv[1], muN], float))

    nt = []
    if lam_c > 0.998 or lam_g > 0.998 or prev is not None:
        run_seeds = seeds if (lam_c > 0.998 or lam_g > 0.998) else seeds[:1]
        for idx_s, x0 in enumerate(run_seeds):
            cand, r, _ = fs.solve_one(eps, kern, Nk, DT, n, x0, xtol=1e-12,
                                      use_jac=True, maxfev=160)
            if cand is not None and 1e-10 < r < 5e-2:
                c2, r2, _ = fs.solve_one(eps, kern, Nk, DT, n, cand, xtol=1e-12,
                                         use_jac=False, maxfev=120)
                if c2 is not None and r2 < r:
                    cand, r = c2, r2
            if cand is not None:
                c = fs._canon(cand)
                if max(abs(c[0]), abs(c[1])) > 1e-7 and r < 1e-3:
                    e_sc = float(fs.sc_energy(c, eps, Nk, n)[0])
                    if e_sc < nrm["e"] - 1e-10:
                        nt.append((e_sc, r, c))
                        if r < 1e-10 or (idx_s == 0 and prev is not None):
                            break
    if nt:
        best_e, best_r, best_x = min(nt, key=lambda t: t[0])
        bdg = fs.bdg_dict(best_x, eps, KX, KY, ssin)
        return {
            "sc": True,
            "x": best_x,
            "res": float(best_r),
            "muN": muN,
            "eGS": float(best_e),
            "eN": float(nrm["e"]),
            "lam_cont": float(lam_c),
            "lam_grid": float(lam_g),
            "bdg": bdg,
        }

    xi = eps - muN
    E = np.clip(np.abs(xi), 1e-12, None)
    u = np.where(xi > 0, 1.0, np.where(xi < 0, 0.0, np.sqrt(0.5)))
    v = np.where(xi < 0, 1.0, np.where(xi > 0, 0.0, np.sqrt(0.5)))
    return {
        "sc": False,
        "x": np.array([0.0, 0.0, muN]),
        "res": 0.0,
        "muN": muN,
        "eGS": float(nrm["e"]),
        "eN": float(nrm["e"]),
        "lam_cont": float(lam_c),
        "lam_grid": float(lam_g),
        "bdg": {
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
            "mu": muN,
        },
    }


# =============================================================================
# 2. Exact 4-Mode Pfaffian Wick Projection (rho^(1,1)) & RDM Metrics
# =============================================================================

def pfaffian_exact(A: np.ndarray) -> complex:
    A = np.array(A, dtype=complex, copy=True)
    n = A.shape[0]
    if n == 0:
        return 1.0 + 0.0j
    pf = 1.0 + 0.0j
    for k in range(0, n, 2):
        sub = np.abs(A[k, k + 1:])
        p = int(np.argmax(sub)) + k + 1
        if abs(A[k, p]) < 1e-30:
            return 0.0j
        if p != k + 1:
            A[[k + 1, p], :] = A[[p, k + 1], :]
            A[:, [k + 1, p]] = A[:, [p, k + 1]]
            pf = -pf
        a = A[k, k + 1]
        pf *= a
        if k + 2 < n:
            u = A[k, k + 2:]
            v = A[k + 1, k + 2:]
            A[k + 2:, k + 2:] -= (np.outer(u, v) - np.outer(v, u)) / a
    return pf


def wick_pf(ops: list[tuple[str, int]], N4: np.ndarray, F4: np.ndarray) -> complex:
    m = len(ops)
    if m == 0:
        return 1.0 + 0.0j
    M = np.zeros((m, m), dtype=complex)
    for r in range(m):
        t1, i1 = ops[r]
        for c in range(r + 1, m):
            t2, i2 = ops[c]
            if t1 == "dag" and t2 == "ann":
                val = N4[i1, i2]
            elif t1 == "ann" and t2 == "dag":
                val = (1.0 if i1 == i2 else 0.0) - N4[i2, i1]
            elif t1 == "ann" and t2 == "ann":
                val = F4[i1, i2]
            else:
                val = np.conj(F4[i2, i1])
            M[r, c] = val
            M[c, r] = -val
    return pfaffian_exact(M)


def exact_11_rdm_from_correlators(NA: np.ndarray, NB: np.ndarray, NAB: np.ndarray,
                                  FAB: np.ndarray, FAA: np.ndarray, FBB: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact occupation-conditioned (1,1) two-qubit RDM via Pi_A^(1) Pi_B^(1)."""
    N4 = np.zeros((4, 4), dtype=complex)
    N4[:2, :2] = NA
    N4[2:, 2:] = NB
    N4[:2, 2:] = NAB
    N4[2:, :2] = NAB.conj().T

    F4 = np.zeros((4, 4), dtype=complex)
    F4[:2, :2] = 0.5 * (FAA - FAA.T)
    F4[2:, 2:] = 0.5 * (FBB - FBB.T)
    F4[:2, 2:] = FAB
    F4[2:, :2] = -FAB.T

    n8 = wick_pf([("dag", 0), ("dag", 1), ("ann", 1), ("ann", 0),
                  ("dag", 2), ("dag", 3), ("ann", 3), ("ann", 2)], N4, F4)
    rho_u = np.zeros((4, 4), dtype=complex)
    for a in (0, 1):
        for b in (0, 1):
            for ap in (0, 1):
                for bp in (0, 1):
                    val = wick_pf([("dag", ap), ("ann", a), ("dag", 2 + bp), ("ann", 2 + b)], N4, F4)
                    if a == ap:
                        val -= wick_pf([("dag", 0), ("dag", 1), ("ann", 1), ("ann", 0),
                                        ("dag", 2 + bp), ("ann", 2 + b)], N4, F4)
                    if b == bp:
                        val -= wick_pf([("dag", ap), ("ann", a),
                                        ("dag", 2), ("dag", 3), ("ann", 3), ("ann", 2)], N4, F4)
                    if a == ap and b == bp:
                        val += n8
                    rho_u[2 * a + b, 2 * ap + bp] = val
    rho_u = 0.5 * (rho_u + rho_u.conj().T)
    P11 = float(np.trace(rho_u).real)
    return rho_u / max(P11, 1e-30), P11


def correlators_from_momentum(N_k: np.ndarray, F_k: np.ndarray, KX: np.ndarray, KY: np.ndarray,
                              r: np.ndarray) -> dict:
    r = np.asarray(r, dtype=float).reshape(2)
    w = 1.0 / float(KX.size)
    NA = w * np.sum(N_k, axis=(0, 1))
    FAA = w * np.sum(F_k, axis=(0, 1))
    FAA = 0.5 * (FAA - FAA.T)
    ph = np.exp(1j * (KX * r[0] + KY * r[1]))
    NAB = w * np.einsum("ij,ijab->ab", ph, N_k)
    FAB = w * np.einsum("ij,ijab->ab", ph.conj(), F_k)
    if np.allclose(r, 0.0):
        FAB = 0.5 * (FAB - FAB.T)
    return {
        "N_A": NA, "N_B": NA.copy(), "N_AB": NAB, "N_BA": NAB.conj().T,
        "F_AB": FAB, "F_BA": -FAB.T, "F_AA": FAA, "F_BB": FAA.copy(),
    }


def lowdin_two_site_correlators(N_k: np.ndarray, F_k: np.ndarray, KX: np.ndarray, KY: np.ndarray,
                                r: np.ndarray) -> tuple[dict, float]:
    """Lowdin-orthogonalized 4-mode correlators at arbitrary (possibly fractional) r."""
    r = np.asarray(r, dtype=float).reshape(2)
    w = 1.0 / float(KX.size)
    ph = np.exp(1j * (KX * r[0] + KY * r[1]))
    s_ab = float(np.real(w * np.sum(ph)))  # symmetric when r has sin-odd averaged? Check complex!
    s_c = w * np.sum(ph)
    S = np.eye(4, dtype=complex)
    S[:2, 2:] = s_c * I2
    S[2:, :2] = np.conj(s_c) * I2
    evals, evecs = np.linalg.eigh(S)
    S_min_half = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.conj().T
    overlap_norm = float(abs(s_c))

    c_raw = correlators_from_momentum(N_k, F_k, KX, KY, r)
    N4 = np.zeros((4, 4), dtype=complex)
    N4[:2, :2] = c_raw["N_A"]; N4[2:, 2:] = c_raw["N_B"]
    N4[:2, 2:] = c_raw["N_AB"]; N4[2:, :2] = c_raw["N_BA"]
    F4 = np.zeros((4, 4), dtype=complex)
    F4[:2, :2] = c_raw["F_AA"]; F4[2:, 2:] = c_raw["F_BB"]
    F4[:2, 2:] = c_raw["F_AB"]; F4[2:, :2] = c_raw["F_BA"]

    # If a_vec = S^{-1/2} c_vec, then <a^dag a> = S^{-1/2}^T <c^dag c> S^{-1/2}^* -> check!
    # Wait: N_ij = <c_i^dag c_j> = [S^{1/2}^T ...]? Let a_p = sum_q L_{pq} c_q with L = S^{-1/2}.
    # Then {a_p, a_q^dag} = sum_{r,s} L_{pr} L_{qs}^* {c_r, c_s^dag} = (L S^T L^dag) -> Wait!
    # Notice {c_r, c_s^dag} = <0|c_r c_s^dag|0> = S_{rs} (or S_{sr} depending on convention)!
    # Let's check: c_{R,s} = (1/sqrt(N)) sum_k e^{i k.R} c_{k,s} => {c_{A,a}, c_{B,b}^dag} = (1/N) sum_k e^{-i k.r} delta_{ab} = conj(s_c) delta_{ab}!
    # And N_AB[a,b] = <c_{A,a}^dag c_{B,b}> = (1/N) sum_k e^{i k.r} N_k[a,b]!
    # So the 4-mode overlap matrix O_{pq} = {c_p, c_q^dag} has O[:2, 2:] = conj(s_c) * I2 = S^T!
    # Wait: with O = [[I, s_c^* I], [s_c I, I]], if a_p = sum_q L_{pq} c_q with L = O^{-1/2},
    # then {a_p, a_q^dag} = (L O L^dag)_{pq} = I_{pq}!
    # And N_new[p,q] = <a_p^dag a_q> = sum_{r,s} L_{pr}^* L_{qs} <c_r^dag c_s> = (L^* N4 L^T)_{pq} = (L_T N4 L_T^dag)? Let's write explicitly:
    # (L.conj() @ N4 @ L.T) and F_new[p,q] = <a_p a_q> = (L @ F4 @ L.T)!
    O = S.T.copy()
    oeigs, oevecs = np.linalg.eigh(O)
    L = oevecs @ np.diag(1.0 / np.sqrt(oeigs)) @ oevecs.conj().T
    N4_new = L.conj() @ N4 @ L.T
    F4_new = L @ F4 @ L.T
    F4_new = 0.5 * (F4_new - F4_new.T)
    return {
        "N_A": N4_new[:2, :2], "N_B": N4_new[2:, 2:],
        "N_AB": N4_new[:2, 2:], "N_BA": N4_new[2:, :2],
        "F_AB": F4_new[:2, 2:], "F_BA": F4_new[2:, :2],
        "F_AA": F4_new[:2, :2], "F_BB": F4_new[2:, 2:],
    }, overlap_norm


def oh_kim_spin_rdm(bdg: dict, r: np.ndarray) -> tuple[np.ndarray, float]:
    """Original V_SO=0 spin-singlet Oh-Kim X-state RDM using spin-basis correlators."""
    Nk = bdg["KX"].shape[0]
    N_k, F_k = hdm.momentum_correlators(bdg, basis="spin")
    c = correlators_from_momentum(N_k, F_k, bdg["KX"], bdg["KY"], r)
    n0 = float(0.5 * np.trace(c["N_A"]).real)
    G = float(0.5 * np.trace(c["N_AB"]).real)
    F = float(0.5 * (c["F_AB"][0, 1] - c["F_AB"][1, 0]).real)
    p = n0 ** 2 - G ** 2
    q = n0 ** 2 + F ** 2
    rho_u = np.array([
        [p, 0, 0, 0],
        [0, q, -(G ** 2 + F ** 2), 0],
        [0, -(G ** 2 + F ** 2), q, 0],
        [0, 0, 0, p],
    ], dtype=complex)
    w = float(2.0 * (p + q))
    return rho_u / max(w, 1e-30), w


def raw_and_clipped_concurrence(rho: np.ndarray) -> tuple[float, float]:
    rho = np.asarray(rho, dtype=complex)
    yy = np.kron(PAULI_Y, PAULI_Y)
    sf = yy @ rho.conj() @ yy
    ev = np.linalg.eigvals(rho @ sf)
    roots = np.sort(np.sqrt(np.clip(ev.real, 0.0, None)))[::-1]
    raw = float(roots[0] - np.sum(roots[1:]))
    return max(0.0, raw), raw


def full_qi_metrics(rho: np.ndarray) -> dict:
    """Compute exact C, F_sing, exact SU(2)xSU(2) FEF & F_opt, chi_DC, S_CHSH."""
    rho = np.asarray(rho, dtype=complex)
    rho = 0.5 * (rho + rho.conj().T)
    rho = rho / np.trace(rho).real
    C, C_raw = raw_and_clipped_concurrence(rho)
    Fs = float(np.real(SINGLET.conj() @ rho @ SINGLET))
    F_sing = (2.0 * Fs + 1.0) / 3.0

    T = np.array([[float(np.real(np.trace(rho @ np.kron(a, b)))) for b in PAULIS]
                  for a in PAULIS], dtype=float)
    sv = np.linalg.svd(T, compute_uv=False)
    detT = float(np.linalg.det(T))
    # Exact SU(2)xSU(2) Badziag-Horodecki FEF:
    f_fef = 0.25 * (1.0 + sv[0] + sv[1] + (sv[2] if detT <= 0.0 else -sv[2]))
    f_fef = float(np.clip(f_fef, 0.0, 1.0))
    F_opt = (2.0 * f_fef + 1.0) / 3.0
    S_CHSH = float(2.0 * np.sqrt(sv[0] ** 2 + sv[1] ** 2))

    # Dense coding Holevo chi = 1 + S(rho_B) - S(rho_AB)
    rho_B = np.trace(rho.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    ev_AB = np.clip(np.linalg.eigvalsh(rho).real, 0.0, 1.0)
    ev_B = np.clip(np.linalg.eigvalsh(rho_B).real, 0.0, 1.0)
    S_AB = float(-np.sum(ev_AB[ev_AB > 1e-15] * np.log2(ev_AB[ev_AB > 1e-15])))
    S_B = float(-np.sum(ev_B[ev_B > 1e-15] * np.log2(ev_B[ev_B > 1e-15])))
    chi_DC = float(np.clip(1.0 + S_B - S_AB, 0.0, 2.0))

    min_eig = float(np.min(np.linalg.eigvalsh(rho).real))
    return {
        "C": C, "C_raw": C_raw, "Fs": Fs, "F_sing": F_sing,
        "f_FEF": f_fef, "F_opt": F_opt, "detT": detT,
        "S_CHSH": S_CHSH, "chi_DC": chi_DC, "S_AB": S_AB, "S_B": S_B,
        "min_eig": min_eig,
    }


def evaluate_all_rdms_at_r(bdg: dict, r: np.ndarray, do_lowdin: bool = False) -> dict:
    KX, KY = bdg["KX"], bdg["KY"]
    out = {}
    for basis in ("spin", "band"):
        N_k, F_k = hdm.momentum_correlators(bdg, basis=basis)
        c = correlators_from_momentum(N_k, F_k, KX, KY, r)
        rho_corr, w_corr = hdm.conditional_two_qubit_density(c)
        rho_11, P_11 = exact_11_rdm_from_correlators(
            c["N_A"], c["N_B"], c["N_AB"], c["F_AB"], c["F_AA"], c["F_BB"]
        )
        # Normal-only (F=0) comparison
        z2 = np.zeros((2, 2), dtype=complex)
        rho_norm_corr, _ = hdm.conditional_two_qubit_density(
            {"N_A": c["N_A"], "N_B": c["N_B"], "N_AB": c["N_AB"], "N_BA": c["N_BA"], "F_AB": z2, "F_BA": z2}
        )
        rho_norm_11, P_11_norm = exact_11_rdm_from_correlators(
            c["N_A"], c["N_B"], c["N_AB"], z2, z2, z2
        )

        rec = {
            "W_AB": float(w_corr),
            "P_11": float(P_11),
            "P_11_norm": float(P_11_norm),
            "corr": full_qi_metrics(rho_corr),
            "exact11": full_qi_metrics(rho_11),
            "norm_corr_C": full_qi_metrics(rho_norm_corr)["C"],
            "norm_11_C": full_qi_metrics(rho_norm_11)["C"],
            "rho_11_diag": np.real(np.diag(rho_11)).tolist(),
            "abs_rho11_03": float(abs(rho_11[0, 3])),
            "abs_rho11_12": float(abs(rho_11[1, 2])),
            "abs_FAB": [[float(abs(c["F_AB"][i, j])) for j in range(2)] for i in range(2)],
            "abs_NAB": [[float(abs(c["N_AB"][i, j])) for j in range(2)] for i in range(2)],
        }
        if do_lowdin:
            c_low, ov = lowdin_two_site_correlators(N_k, F_k, KX, KY, r)
            rho_low_c, w_low = hdm.conditional_two_qubit_density(c_low)
            rho_low_11, p_low = exact_11_rdm_from_correlators(
                c_low["N_A"], c_low["N_B"], c_low["N_AB"], c_low["F_AB"], c_low["F_AA"], c_low["F_BB"]
            )
            rec["lowdin_overlap"] = ov
            rec["lowdin_W_AB"] = float(w_low)
            rec["lowdin_P_11"] = float(p_low)
            rec["lowdin_corr"] = full_qi_metrics(rho_low_c)
            rec["lowdin_11"] = full_qi_metrics(rho_low_11)
        out[basis] = rec

    rho_ok, w_ok = oh_kim_spin_rdm(bdg, r)
    out["oh_kim"] = {"W_AB": float(w_ok), **full_qi_metrics(rho_ok)}
    return out


# =============================================================================
# Experiment 1: Nk Convergence & TRIM / Shifted-BZ Audit
# =============================================================================

def run_exp1_convergence_and_trim(cache: dict) -> dict:
    print("[Exp 1] Running Nk convergence & TRIM/shifted-BZ audit...", flush=True)
    bench_pts = [
        ("U75_n1.875_V0.5", 75.0, 1.875, 0.5),
        ("U75_n0.004_V0.5", 75.0, 0.004, 0.5),
        ("U30_n0.100_V0.5", 30.0, 0.100, 0.5),
        ("U90_n0.300_V0.5", 90.0, 0.300, 0.5),
        ("U90_n0.778_V1.2", 90.0, 7.0 / 9.0, 1.2),
        ("U75_n0.500_V0.5", 75.0, 0.500, 0.5),
    ]
    conv = {}
    for label, U, n, V in bench_pts:
        rows = []
        prev = None
        for Nk in (101, 201, 401, 601, 801):
            key = (U, round(n, 8), V, Nk, (0.0, 0.0))
            if key not in cache:
                cache[key] = solve_hhm_bdg(U, n, V, Nk, prev=prev)
            sol = cache[key]
            if sol["sc"]:
                prev = sol["x"]
            ev10 = evaluate_all_rdms_at_r(sol["bdg"], np.array([1.0, 0.0]))
            ev11 = evaluate_all_rdms_at_r(sol["bdg"], np.array([1.0, 1.0]))
            rows.append({
                "Nk": Nk, "sc": sol["sc"],
                "Delta0": float(sol["bdg"]["Delta0"]),
                "DeltaS": float(sol["bdg"]["DeltaS"]),
                "mu": float(sol["bdg"]["mu"]),
                "eGS": float(sol["eGS"]),
                "spin_C11_r10": ev10["spin"]["exact11"]["C"],
                "spin_Ccorr_r10": ev10["spin"]["corr"]["C"],
                "band_C11_r10": ev10["band"]["exact11"]["C"],
                "band_C11_r11": ev11["band"]["exact11"]["C"],
                "band_P11_r10": ev10["band"]["P_11"],
                "band_P11_r11": ev11["band"]["P_11"],
            })
        conv[label] = rows

    # TRIM handling test on U=75, n=1.875, V=0.5 and U=75, n=0.004, V=0.5
    trim_tests = {}
    for label, U, n, V in [("U75_n1.875_V0.5", 75.0, 1.875, 0.5),
                           ("U75_n0.004_V0.5", 75.0, 0.004, 0.5)]:
        recs = []
        for gtype, Nk, shift in [
            ("odd_201", 201, (0.0, 0.0)),
            ("even_200_unshifted", 200, (0.0, 0.0)),
            ("even_200_shifted", 200, (np.pi / 200.0, np.pi / 200.0)),
            ("odd_401", 401, (0.0, 0.0)),
            ("even_400_shifted", 400, (np.pi / 400.0, np.pi / 400.0)),
        ]:
            key = (U, round(n, 8), V, Nk, shift)
            if key not in cache:
                cache[key] = solve_hhm_bdg(U, n, V, Nk, shift=shift)
            sol = cache[key]
            bdg = sol["bdg"]
            n_trim = int(np.sum(bdg["sqrt_sin"] < 1e-12))
            ev10 = evaluate_all_rdms_at_r(bdg, np.array([1.0, 0.0]))
            ev11 = evaluate_all_rdms_at_r(bdg, np.array([1.0, 1.0]))
            recs.append({
                "grid": gtype, "Nk": Nk, "n_TRIMs": n_trim,
                "Delta0": float(bdg["Delta0"]), "DeltaS": float(bdg["DeltaS"]),
                "spin_C11_r10": ev10["spin"]["exact11"]["C"],
                "band_C11_r10": ev10["band"]["exact11"]["C"],
                "band_C11_r11": ev11["band"]["exact11"]["C"],
            })
        trim_tests[label] = recs
    return {"convergence": conv, "trim_tests": trim_tests}


# =============================================================================
# Experiment 2: Spectral Projector & Test A vs Test B Across G0-G11 + Random
# =============================================================================

def run_exp2_projector_and_gauges(cache: dict) -> tuple[dict, list[dict]]:
    print("[Exp 2] Testing spectral projector, lattice anticommutators, & Test A vs B...", flush=True)
    Nk = 401
    key0 = (75.0, round(0.004, 8), 0.5, Nk, (0.0, 0.0))
    if key0 not in cache:
        cache[key0] = solve_hhm_bdg(75.0, 0.004, 0.5, Nk)
    bdg = cache[key0]["bdg"]
    KX, KY, lam = bdg["KX"], bdg["KY"], bdg["sqrt_sin"]
    mask_off = lam > 1e-12

    # 1. Spectral projector proof: |u_{k,s}^ref> = P_s(k)|up>/sqrt(<up|P_s(k)|up>)
    # h_0(k) = eps_k I - 2 V_SO (sin ky sx - sin kx sy)
    # P_s(k) = (I + s * n_hat . sigma)/2 where n_hat = (-sin ky, sin kx, 0) / lam_k
    #Wait: check sign! H_0(k) has -2 V_SO (sin ky sx + i sin kx ...)?
    # Check Eq. (14): -2 V_SO [ sin ky (up dn + dn up) + i sin kx (up dn - dn up) ]
    # = -2 V_SO [ sin ky sx - sin kx sy ].
    # Eigenvalues: eps_k - 2 s V_SO lam_k.
    # For eigenvector (1, s e^{i theta_k})^T / sqrt(2) with e^{i theta} = (sin ky - i sin kx)/lam_k:
    # (sin ky sx - sin kx sy) (1, s e^{i theta})^T = ( s (sin ky + i sin kx) e^{i theta}, sin ky - i sin kx )^T
    # = s * lam_k * (1, s e^{i theta})^T !!
    # So P_s(k) = (I + s (sin ky sx - sin kx sy)/lam_k) / 2 !
    e_theta = (np.sin(KY[mask_off]) - 1j * np.sin(KX[mask_off])) / lam[mask_off]
    # Apply P_s|up>: P_s = 1/2 [[1, s(sin ky + i sin kx)/lam], [s(sin ky - i sin kx)/lam, 1]]
    up_comp = 0.5 * np.ones_like(e_theta, dtype=complex)
    dn_comp_p = 0.5 * e_theta
    dn_comp_m = -0.5 * e_theta
    norm_p = np.sqrt(np.abs(up_comp) ** 2 + np.abs(dn_comp_p) ** 2)
    u_proj_p = np.stack([up_comp / norm_p, dn_comp_p / norm_p], axis=-1)
    u_proj_m = np.stack([up_comp / norm_p, dn_comp_m / norm_p], axis=-1)
    U_hhm, _ = hdm.helicity_spinors(bdg)
    err_proj_p = float(np.max(np.abs(u_proj_p - U_hhm[mask_off, :, 0])))
    err_proj_m = float(np.max(np.abs(u_proj_m - U_hhm[mask_off, :, 1])))

    # Check canonical anticommutator {a_{R,s}^ref, a_{R',s'}^{ref,dag}} = delta_{R,R'} delta_{s,s'}
    # Compute overlap matrix on integer R in {(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)}!
    r_int = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    max_lat_anticomm_err = 0.0
    for i, r1 in enumerate(r_int):
        for j, r2 in enumerate(r_int):
            dr = (r2[0] - r1[0], r2[1] - r1[1])
            val = float(abs(np.mean(np.exp(1j * (KX * dr[0] + KY * dr[1])))))
            target = 1.0 if i == j else 0.0
            max_lat_anticomm_err = max(max_lat_anticomm_err, abs(val - target))

    # Test A vs Test B across G0..G11 + random on 3 benchmarks!
    theta_k = np.angle(hdm.helicity_phase(bdg))
    rng = np.random.default_rng(2026)
    rand_p = rng.uniform(-np.pi, np.pi, size=KX.shape)
    rand_m = rng.uniform(-np.pi, np.pi, size=KX.shape)
    gauges = {
        "G0_HHM_default": (np.zeros_like(KX), np.zeros_like(KX)),
        "G1_const_shift": (np.full_like(KX, 0.7), np.full_like(KX, -1.1)),
        "G2_odd_sinkx": (0.8 * np.sin(KX), 0.8 * np.sin(KX)),
        "G3_even_coskx": (0.8 * np.cos(KX), 0.8 * np.cos(KX)),
        "G4_even_C4v": (0.4 * (np.cos(KX) + np.cos(KY)), 0.4 * (np.cos(KX) + np.cos(KY))),
        "G5_rel_even": (0.8 * np.cos(KX), -0.8 * np.cos(KX)),
        "G6_dn_real": (-theta_k, -theta_k + np.pi),
        "G7_symm_half_theta": (-0.5 * theta_k, -0.5 * theta_k),
        "G8_pi_coskxky": (np.pi * np.cos(KX) * np.cos(KY), -np.pi * np.cos(KX) * np.cos(KY)),
        "G9_chirality_twist": (0.5 * np.cos(2 * KX) + 0.7 * np.sin(KX + KY), -0.9 * np.cos(KY)),
        "G10_singular_vortex": (theta_k, -2.0 * theta_k),
        "G11_arbitrary_random": (rand_p, rand_m),
    }

    def reflect(arr):
        return np.roll(np.roll(arr[::-1, ::-1], 1, axis=0), 1, axis=1)

    csv_rows = []
    test_ab_summary = {}
    bench_ab = [
        ("U75_n0.004_V0.5_r10", 75.0, 0.004, 0.5, np.array([1.0, 0.0])),
        ("U30_n0.100_V0.5_r10", 30.0, 0.100, 0.5, np.array([1.0, 0.0])),
        ("U75_n1.875_V0.5_r11", 75.0, 1.875, 0.5, np.array([1.0, 1.0])),
    ]
    w = 1.0 / float(KX.size)
    for b_lbl, U, n, V, rvec in bench_ab:
        key = (U, round(n, 8), V, Nk, (0.0, 0.0))
        if key not in cache:
            cache[key] = solve_hhm_bdg(U, n, V, Nk)
        bdg_b = cache[key]["bdg"]
        Nb, Fb = hdm.momentum_correlators(bdg_b, basis="band")
        ph_r = np.exp(1j * (KX * rvec[0] + KY * rvec[1]))
        NA = w * np.sum(Nb, axis=(0, 1))
        NAB = w * np.einsum("ij,ijab->ab", ph_r, Nb)

        ref_C11_B = None
        ref_Cc_B = None
        recs = {}
        for gname, (pp, pm) in gauges.items():
            pp_mk, pm_mk = reflect(pp), reflect(pm)
            F_phi = np.zeros_like(Fb)
            F_phi[..., 0, 0] = np.exp(-1j * (pp + pp_mk)) * Fb[..., 0, 0]
            F_phi[..., 1, 1] = np.exp(-1j * (pm + pm_mk)) * Fb[..., 1, 1]

            # Test A: unweighted FT of gauge-transformed F_phi (different orbital!)
            FAB_A = w * np.einsum("ij,ijab->ab", ph_r.conj(), F_phi)
            FAA_A = w * np.sum(F_phi, axis=(0, 1))
            FAA_A = 0.5 * (FAA_A - FAA_A.T)
            rc_A, _ = hdm.conditional_two_qubit_density(
                {"N_A": NA, "N_B": NA, "N_AB": NAB, "N_BA": NAB.conj().T, "F_AB": FAB_A, "F_BA": -FAB_A.T}
            )
            r11_A, p11_A = exact_11_rdm_from_correlators(NA, NA, NAB, FAB_A, FAA_A, FAA_A)
            Cc_A = full_qi_metrics(rc_A)["C"]
            C11_A = full_qi_metrics(r11_A)["C"]

            # Test B: orbital-compensated FT W_{R,s}(k) = e^{i k.R + i phi_s(k)} (same orbital a^ref!)
            F_B = np.zeros_like(F_phi)
            F_B[..., 0, 0] = np.exp(1j * (pp + pp_mk)) * F_phi[..., 0, 0]
            F_B[..., 1, 1] = np.exp(1j * (pm + pm_mk)) * F_phi[..., 1, 1]
            FAB_B = w * np.einsum("ij,ijab->ab", ph_r.conj(), F_B)
            FAA_B = w * np.sum(F_B, axis=(0, 1))
            FAA_B = 0.5 * (FAA_B - FAA_B.T)
            rc_B, _ = hdm.conditional_two_qubit_density(
                {"N_A": NA, "N_B": NA, "N_AB": NAB, "N_BA": NAB.conj().T, "F_AB": FAB_B, "F_BA": -FAB_B.T}
            )
            r11_B, p11_B = exact_11_rdm_from_correlators(NA, NA, NAB, FAB_B, FAA_B, FAA_B)
            Cc_B = full_qi_metrics(rc_B)["C"]
            C11_B = full_qi_metrics(r11_B)["C"]

            if ref_C11_B is None:
                ref_C11_B = C11_B
                ref_Cc_B = Cc_B

            recs[gname] = {
                "TestA_Ccorr": Cc_A, "TestA_C11": C11_A, "TestA_P11": p11_A,
                "TestB_Ccorr": Cc_B, "TestB_C11": C11_B, "TestB_P11": p11_B,
                "TestB_C11_diff": abs(C11_B - ref_C11_B),
                "TestB_Ccorr_diff": abs(Cc_B - ref_Cc_B),
            }
            csv_rows.append({"benchmark": b_lbl, "gauge": gname, **recs[gname]})
        test_ab_summary[b_lbl] = recs

    return {
        "projector_err_plus": err_proj_p,
        "projector_err_minus": err_proj_m,
        "max_integer_lattice_anticomm_err": max_lat_anticomm_err,
        "test_ab": test_ab_summary,
    }, csv_rows


# =============================================================================
# Experiment 3: Integer Lattice + r=0.25a Benchmarks & V_SO -> 0 Limit
# =============================================================================

def run_exp3_benchmarks_and_limits(cache: dict) -> tuple[dict, list[dict]]:
    print("[Exp 3] Computing integer lattice & fractional benchmarks + V_SO -> 0+ limit...", flush=True)
    Nk = 401
    pts = [
        ("U75_n1.875_V0.5", 75.0, 1.875, 0.5),
        ("U75_n0.004_V0.5", 75.0, 0.004, 0.5),
        ("U30_n0.100_V0.5", 30.0, 0.100, 0.5),
        ("U90_n0.300_V0.5", 90.0, 0.300, 0.5),
        ("U90_n0.300_V1.2", 90.0, 0.300, 1.2),
        ("U90_n0.778_V1.2", 90.0, 7.0 / 9.0, 1.2),
        ("U75_n0.500_V0.5", 75.0, 0.500, 0.5),
        ("U75_n0.550_V0.5", 75.0, 0.550, 0.5),
        ("U75_n0.600_V0.5", 75.0, 0.600, 0.5),
    ]
    r_vecs = [
        ("r_1_0", np.array([1.0, 0.0]), False),
        ("r_1_1", np.array([1.0, 1.0]), False),
        ("r_2_0", np.array([2.0, 0.0]), False),
        ("r_2_1", np.array([2.0, 1.0]), False),
        ("r_2_2", np.array([2.0, 2.0]), False),
        ("r_0.25_0", np.array([0.25, 0.0]), True),
    ]

    out = {}
    csv_rows = []
    for label, U, n, V in pts:
        key = (U, round(n, 8), V, Nk, (0.0, 0.0))
        if key not in cache:
            cache[key] = solve_hhm_bdg(U, n, V, Nk)
        sol = cache[key]
        bdg = sol["bdg"]
        rec_r = {}
        for rlbl, rvec, do_low in r_vecs:
            ev = evaluate_all_rdms_at_r(bdg, rvec, do_lowdin=do_low)
            rec_r[rlbl] = ev
            for basis in ("spin", "band"):
                b = ev[basis]
                csv_rows.append({
                    "benchmark": label, "U": U, "n": n, "V_SO": V, "sc": sol["sc"],
                    "r_label": rlbl, "rx": rvec[0], "ry": rvec[1], "basis": basis,
                    "W_AB": b["W_AB"], "P_11": b["P_11"],
                    "C_corr": b["corr"]["C"], "C_11": b["exact11"]["C"], "C_11_norm_only": b["norm_11_C"],
                    "F_opt_11": b["exact11"]["F_opt"], "F_sing_11": b["exact11"]["F_sing"],
                    "chi_DC_11": b["exact11"]["chi_DC"], "S_CHSH_11": b["exact11"]["S_CHSH"],
                    "min_eig_11": b["exact11"]["min_eig"],
                    "C_oh_kim": ev["oh_kim"]["C"],
                    "C_lowdin_11": b["lowdin_11"]["C"] if do_low else np.nan,
                })
        out[label] = {
            "sc": sol["sc"], "Delta0": float(bdg["Delta0"]), "DeltaS": float(bdg["DeltaS"]),
            "mu": float(bdg["mu"]), "eGS": sol["eGS"], "by_r": rec_r,
        }

    # V_SO -> 0+ vs V_SO = 0 study at n=0.004 and n=1.875 (U=75, Nk=401)
    vso_limit = {}
    for n_val in (0.004, 1.875):
        rows = []
        for V in (0.0, 1e-8, 1e-5, 1e-3, 1e-2, 0.1, 0.5):
            key = (75.0, round(n_val, 8), V, Nk, (0.0, 0.0))
            if key not in cache:
                cache[key] = solve_hhm_bdg(75.0, n_val, V, Nk)
            sol = cache[key]
            ev10 = evaluate_all_rdms_at_r(sol["bdg"], np.array([1.0, 0.0]))
            ev11 = evaluate_all_rdms_at_r(sol["bdg"], np.array([1.0, 1.0]))
            rows.append({
                "V_SO": V, "Delta0": float(sol["bdg"]["Delta0"]), "DeltaS": float(sol["bdg"]["DeltaS"]),
                "spin_C11_r10": ev10["spin"]["exact11"]["C"],
                "spin_Ccorr_r10": ev10["spin"]["corr"]["C"],
                "band_C11_r10": ev10["band"]["exact11"]["C"],
                "band_Ccorr_r10": ev10["band"]["corr"]["C"],
                "band_C11_r11": ev11["band"]["exact11"]["C"],
                "spin_C11_r11": ev11["spin"]["exact11"]["C"],
            })
        vso_limit[f"n_{n_val}"] = rows

    return {"benchmarks": out, "vso_zero_limit": vso_limit}, csv_rows


# =============================================================================
# Experiment 4: Exact Eq.(13)->(20) Pair-Transfer & Beyond-BdG Exact Diag
# =============================================================================

def run_exp4_pair_transfer_and_ed(cache: dict) -> dict:
    print("[Exp 4] Running V_{+-} coupled-gap ablation & Exact Diagonalization (4x4 pair & 3x3 lattice)...", flush=True)
    # 4a) Exact 4x4 BZ Eq. (19)-(20) seniority-0 ED (6 non-TRIM k-pairs = 12 orbitals)
    Lx, Ly = 4, 4
    pairs_k = []
    seen = set()
    for nx in range(Lx):
        for ny in range(Ly):
            kx = 2 * np.pi * nx / Lx; ky = 2 * np.pi * ny / Ly
            if np.sqrt(np.sin(kx) ** 2 + np.sin(ky) ** 2) < 1e-12:
                continue
            neg = ((-nx) % Lx, (-ny) % Ly)
            if (nx, ny) not in seen and neg not in seen:
                seen.add((nx, ny)); seen.add(neg)
                pairs_k.append((kx, ky))

    def run_pair_ed(U, Dt, Vso, npairs, vpm_scale=1.0):
        orbs = []
        for kx, ky in pairs_k:
            eps0 = -2 * T_HOP * (np.cos(kx) + np.cos(ky))
            sk = 0.5 * (np.cos(kx) + np.cos(ky))
            lam = np.sqrt(np.sin(kx) ** 2 + np.sin(ky) ** 2)
            ek = (np.sin(ky) - 1j * np.sin(kx)) / lam
            for s in (+1, -1):
                orbs.append((kx, ky, eps0 - 2 * s * Vso * lam, sk, lam, ek, s))
        M_orb = len(orbs)
        basis = list(combinations(range(M_orb), npairs))
        idx_map = {b: i for i, b in enumerate(basis)}
        dim = len(basis)
        H = np.zeros((dim, dim), dtype=complex)
        N_lat = Lx * Ly
        for i, b in enumerate(basis):
            bset = set(b)
            for m in b:
                H[i, i] += 2.0 * orbs[m][2]
            for m in b:
                _, _, _, sk_p, lam_p, ek_p, sp = orbs[m]
                for mp in range(M_orb):
                    if mp != m and mp in bset:
                        continue
                    _, _, _, sk, lam, ek, s = orbs[mp]
                    V_ss = sp * ek_p * s * np.conj(ek) * (
                        U + 8 * Dt * (sk + sk_p) + 4 * Vso * (Dt / T_HOP) * (sp * lam_p + s * lam)
                    )
                    if s != sp:
                        V_ss *= vpm_scale
                    new_b = tuple(sorted((bset - {m}) | {mp}))
                    H[idx_map[new_b], i] += V_ss / N_lat
        evals, evecs = np.linalg.eigh(H)
        psi = evecs[:, 0]
        plus_cfgs, minus_cfgs = {}, {}
        for b in basis:
            bp = tuple(m for m in b if m % 2 == 0)
            bm = tuple(m for m in b if m % 2 == 1)
            plus_cfgs.setdefault(bp, len(plus_cfgs))
            minus_cfgs.setdefault(bm, len(minus_cfgs))
        Psi_mat = np.zeros((len(plus_cfgs), len(minus_cfgs)), dtype=complex)
        for i, b in enumerate(basis):
            bp = tuple(m for m in b if m % 2 == 0)
            bm = tuple(m for m in b if m % 2 == 1)
            Psi_mat[plus_cfgs[bp], minus_cfgs[bm]] = psi[i]
        svals = np.linalg.svd(Psi_mat, compute_uv=False)
        probs = svals ** 2
        probs = probs[probs > 1e-14]
        S_pm = float(-np.sum(probs * np.log2(probs)))
        np_arr = np.array([sum(2 for m in b if m % 2 == 0) for b in basis], dtype=float)
        nm_arr = np.array([sum(2 for m in b if m % 2 == 1) for b in basis], dtype=float)
        w = np.abs(psi) ** 2
        Np = float(np.sum(w * np_arr)); Nm = float(np.sum(w * nm_arr))
        cov_pm = float(np.sum(w * (np_arr - Np) * (nm_arr - Nm)))
        return {"E0": float(evals[0]), "S_Hp_Hm_bits": S_pm, "Np": Np, "Nm": Nm, "Cov_Np_Nm": cov_pm, "dim": dim}

    pair_ed = []
    for U_v, Dt_v, V_v, npairs, vpm_s in [
        (75.0, 4.5, 0.5, 2, 1.0),
        (75.0, 4.5, 0.5, 2, 0.0),
        (75.0, 4.5, 0.5, 3, 1.0),
        (75.0, 4.5, 0.0, 2, 1.0),
        (-6.0, 0.0, 0.5, 2, 1.0),
    ]:
        rec = run_pair_ed(U_v, Dt_v, V_v, npairs, vpm_s)
        rec.update({"U": U_v, "Dt": Dt_v, "V_SO": V_v, "n_pairs": npairs, "vpm_scale": vpm_s})
        pair_ed.append(rec)

    # 4b) BdG coupled gap V_{+-} ablation at U=75, n=1.875, V_SO=0.5 (Nk=201)
    # Check V_{++}, V_{--}, V_{+-} self-consistency decomposition!
    Nk_ab = 201
    key_ab = (75.0, round(1.875, 8), 0.5, Nk_ab, (0.0, 0.0))
    if key_ab not in cache:
        cache[key_ab] = solve_hhm_bdg(75.0, 1.875, 0.5, Nk_ab)
    bdg = cache[key_ab]["bdg"]
    # Compute bar-Delta_{k,s} contributions from s'=s vs s'=-s in Eq. (22)!
    # barDelta_{k,s} = -(1/(2N)) sum_{k',s'} [U + 8 Dt(s_k+s_k') + 4 Vso(Dt/t)(s' lam_k' + s lam_k)] * b_{k',s'}
    sk = 0.5 * (np.cos(bdg["KX"]) + np.cos(bdg["KY"]))
    lam = bdg["sqrt_sin"]
    b_ks = bdg["Delta_ks"] / (2.0 * bdg["E_ks"])
    N2 = float(bdg["KX"].size)
    # Summed moments:
    B_s = [float(np.sum(b_ks[..., s]) / N2) for s in (0, 1)]
    B_sk = [float(np.sum(sk * b_ks[..., s]) / N2) for s in (0, 1)]
    B_lam = [float(np.sum(lam * b_ks[..., s]) / N2) for s in (0, 1)]
    # Evaluate RMS gap contribution at Fermi energy from same-band (s'=s) vs pair-transfer (s'=-s):
    s_vals = (+1.0, -1.0)
    contrib = {}
    for s_idx, s in enumerate(s_vals):
        # barDelta from s'
        for sp_idx, sp in enumerate(s_vals):
            part = -0.5 * (
                (75.0 + 8.0 * DT * sk) * B_s[sp_idx]
                + 8.0 * DT * B_sk[sp_idx]
                + 4.0 * 0.5 * DT * (sp * B_lam[sp_idx] + s * lam * B_s[sp_idx])
            )
            contrib[f"rms_barDelta_{s:+.0f}_from_{sp:+.0f}"] = float(np.sqrt(np.mean(part ** 2)))

    # 4c) 3x3 full real-space lattice ED (Eqs. 2+13) for Ne=2 and Ne=16
    Lx3, Ly3, N3, nmodes3 = 3, 3, 9, 18
    def site3(x, y): return (x % Lx3) * Ly3 + (y % Ly3)
    full_3x3 = []
    for Ne in (2, 16):
        states = [m for m in range(1 << nmodes3) if m.bit_count() == Ne]
        idx_map = {m: i for i, m in enumerate(states)}
        dim = len(states)
        H = np.zeros((dim, dim), dtype=complex)
        def app(i_st, mask, p, q, coeff):
            if not ((mask >> q) & 1): return
            par = (mask & ((1 << q) - 1)).bit_count()
            m1 = mask ^ (1 << q)
            if (m1 >> p) & 1: return
            par += (m1 & ((1 << p) - 1)).bit_count()
            H[idx_map[m1 | (1 << p)], i_st] += coeff * ((-1.0) ** par)
        for i_st, mask in enumerate(states):
            for i in range(N3):
                if ((mask >> (2 * i)) & 1) and ((mask >> (2 * i + 1)) & 1):
                    H[i_st, i_st] += 75.0
            for x in range(Lx3):
                for y in range(Ly3):
                    i = site3(x, y)
                    for j in (site3(x + 1, y), site3(x, y + 1)):
                        for sig in (0, 1):
                            p, q = 2 * i + sig, 2 * j + sig
                            app(i_st, mask, p, q, -1.0); app(i_st, mask, q, p, -1.0)
                            no = ((mask >> (2 * i + 1 - sig)) & 1) + ((mask >> (2 * j + 1 - sig)) & 1)
                            if no:
                                app(i_st, mask, p, q, DT * no); app(i_st, mask, q, p, DT * no)
                    iy, ix = site3(x, y + 1), site3(x + 1, y)
                    for a in (0, 1):
                        for b in (0, 1):
                            if abs(PAULI_X[a, b]) > 0:
                                c0 = 1j * 0.5 * PAULI_X[a, b]; p, q = 2 * i + a, 2 * iy + b
                                app(i_st, mask, p, q, c0); app(i_st, mask, q, p, c0.conj())
                                nb = ((mask >> (2 * i + b)) & 1) + ((mask >> (2 * iy + a)) & 1)
                                if nb:
                                    app(i_st, mask, p, q, -c0 * DT * nb); app(i_st, mask, q, p, -c0.conj() * DT * nb)
                            if abs(PAULI_Y[a, b]) > 0:
                                c0 = -1j * 0.5 * PAULI_Y[a, b]; p, q = 2 * i + a, 2 * ix + b
                                app(i_st, mask, p, q, c0); app(i_st, mask, q, p, c0.conj())
                                nb = ((mask >> (2 * i + b)) & 1) + ((mask >> (2 * ix + a)) & 1)
                                if nb:
                                    app(i_st, mask, p, q, -c0 * DT * nb); app(i_st, mask, q, p, -c0.conj() * DT * nb)
        evals, evecs = np.linalg.eigh(H)
        psi = evecs[:, 0]
        U_k = np.zeros((nmodes3, nmodes3), dtype=complex)
        for kxi in range(Lx3):
            for kyi in range(Ly3):
                kx = 2 * np.pi * kxi / Lx3; ky = 2 * np.pi * kyi / Ly3
                kid = kxi * Ly3 + kyi
                lk = np.sqrt(np.sin(kx) ** 2 + np.sin(ky) ** 2)
                ek = (np.sin(ky) - 1j * np.sin(kx)) / lk if lk > 1e-12 else 1.0
                for s_idx, sv in enumerate((+1, -1)):
                    for rx in range(Lx3):
                        for ry in range(Ly3):
                            R = site3(rx, ry)
                            ph = np.exp(1j * (kx * rx + ky * ry)) / np.sqrt(2.0 * N3)
                            U_k[2 * R, 2 * kid + s_idx] = ph
                            U_k[2 * R + 1, 2 * kid + s_idx] = ph * sv * ek
        N1_sp = np.zeros((nmodes3, nmodes3), dtype=complex)
        for p in range(nmodes3):
            for q in range(nmodes3):
                val = 0j
                for i_st, mask in enumerate(states):
                    if not ((mask >> q) & 1): continue
                    par = (mask & ((1 << q) - 1)).bit_count()
                    m1 = mask ^ (1 << q)
                    if (m1 >> p) & 1: continue
                    par += (m1 & ((1 << p) - 1)).bit_count()
                    val += np.conj(psi[idx_map[m1 | (1 << p)]]) * psi[i_st] * ((-1.0) ** par)
                N1_sp[p, q] = val
        N1_k = U_k.conj().T @ N1_sp @ U_k
        max_n_pm = max(abs(N1_k[2 * kid, 2 * kid + 1]) for kid in range(N3))

        # Exact real-space U_R
        U_R = np.zeros((nmodes3, nmodes3), dtype=complex)
        for rx in range(Lx3):
            for ry in range(Ly3):
                R = site3(rx, ry)
                for s_idx in (0, 1):
                    for kxi in range(Lx3):
                        for kyi in range(Ly3):
                            kx = 2 * np.pi * kxi / Lx3; ky = 2 * np.pi * kyi / Ly3
                            kid = kxi * Ly3 + kyi
                            U_R[:, 2 * R + s_idx] += np.exp(-1j * (kx * rx + ky * ry)) / np.sqrt(N3) * U_k[:, 2 * kid + s_idx]

        # Exact HHM-band (1,1) concurrence at r=(1,0) and (1,1)
        if Ne == 2:
            A = np.zeros((nmodes3, nmodes3), dtype=complex)
            for p in range(nmodes3):
                for q in range(p + 1, nmodes3):
                    A[p, q] = psi[idx_map[(1 << p) | (1 << q)]]; A[q, p] = -A[p, q]
            A_hel = U_R.conj().T @ A @ U_R.conj()
            res_band = {}
            for rlbl, sb in [("r_1_0", site3(1, 0)), ("r_1_1", site3(1, 1))]:
                vec = np.array([[A_hel[a, 2 * sb + b] for b in (0, 1)] for a in (0, 1)]).reshape(4)
                p11 = float(np.sum(np.abs(vec) ** 2))
                res_band[rlbl] = {"P11": p11, "C11": full_qi_metrics(np.outer(vec, vec.conj()) / p11)["C"]}
        else:
            full_mask = (1 << nmodes3) - 1
            H2 = np.zeros((nmodes3, nmodes3), dtype=complex)
            for p in range(nmodes3):
                for q in range(p + 1, nmodes3):
                    H2[p, q] = psi[idx_map[full_mask ^ (1 << p) ^ (1 << q)]] * ((-1.0) ** (p + q))
                    H2[q, p] = -H2[p, q]
            H2_hel = U_R.T @ H2 @ U_R
            res_band = {}
            for rlbl, sb in [("r_1_0", site3(1, 0)), ("r_1_1", site3(1, 1))]:
                vec = np.array([[H2_hel[1 - a, 2 * sb + (1 - b)] for b in (0, 1)] for a in (0, 1)]).reshape(4) * np.array([1, -1, -1, 1])
                p11 = float(np.sum(np.abs(vec) ** 2))
                res_band[rlbl] = {"P11": p11, "C11": full_qi_metrics(np.outer(vec, vec.conj()) / p11)["C"]}
        full_3x3.append({"Ne": Ne, "n": Ne / 9.0, "E0": float(evals[0]), "max_abs_Nk_pm": float(max_n_pm), "band": res_band})

    return {"pair_ed_4x4": pair_ed, "bdg_vpm_decomposition": contrib, "full_ed_3x3": full_3x3}


# =============================================================================
# Experiment 5: Real-Space HHM Helicity Orbital Profile w_s^ref(R) & <r^2>
# =============================================================================

def run_exp5_wannier_profile() -> dict:
    print("[Exp 5] Computing HHM real-space helicity orbital w_s^ref(R) decay & <r^2>...", flush=True)
    Nk_w = 801
    kx = np.linspace(-np.pi, np.pi, Nk_w, endpoint=False)
    KX, KY = np.meshgrid(kx, kx)
    lam = np.sqrt(np.sin(KX) ** 2 + np.sin(KY) ** 2)
    ph = np.where(lam > 1e-14, (np.sin(KY) - 1j * np.sin(KX)) / np.maximum(lam, 1e-15), 1.0)
    coords = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 1), (3, 0), (3, 2), (5, 0),
              (7, 0), (11, 0), (15, 0), (21, 0), (31, 0), (41, 0)]
    profile = []
    for rx, ry in coords:
        fac = np.exp(-1j * (KX * rx + KY * ry))
        wu = np.mean(fac) / np.sqrt(2.0)
        wd = np.mean(fac * np.conj(ph)) / np.sqrt(2.0)
        R2 = rx ** 2 + ry ** 2
        profile.append({
            "rx": rx, "ry": ry, "R2": R2,
            "abs_w_up": float(abs(wu)), "abs_w_dn": float(abs(wd)),
            "prob": float(abs(wu) ** 2 + abs(wd) ** 2),
            "abs_wd_times_R2": float(abs(wd) * R2),
        })

    # Spread <r^2> scaling with Nk (101..601)
    spread_scaling = []
    for Nk_s in (101, 201, 401, 601):
        kxs = np.linspace(-np.pi, np.pi, Nk_s, endpoint=False)
        KXs, KYs = np.meshgrid(kxs, kxs)
        lams = np.sqrt(np.sin(KXs) ** 2 + np.sin(KYs) ** 2)
        phs = np.where(lams > 1e-14, (np.sin(KYs) - 1j * np.sin(KXs)) / np.maximum(lams, 1e-15), 1.0)
        w_up = np.fft.ifft2(np.full((Nk_s, Nk_s), 1.0 / np.sqrt(2.0)))
        w_dn = np.fft.ifft2(phs / np.sqrt(2.0))
        prob = np.abs(w_up) ** 2 + np.abs(w_dn) ** 2
        c_fft = np.fft.fftfreq(Nk_s, d=1.0 / Nk_s)
        CX, CY = np.meshgrid(c_fft, c_fft, indexing="ij")
        r2_mean = float(np.sum((CX ** 2 + CY ** 2) * prob))
        spread_scaling.append({"Nk": Nk_s, "total_norm": float(np.sum(prob)), "r2_spread": r2_mean})
    return {"profile_Nk801": profile, "spread_scaling": spread_scaling, "asymptotic_sqrt2_over_pi": float(np.sqrt(2) / np.pi)}


# =============================================================================
# Experiment 6: Density Scans (U=75, V_SO=0.5) & V_SO Scans (U=90)
# =============================================================================

def run_exp6_scans() -> tuple[dict, list[dict], list[dict]]:
    print("[Exp 6] Running filling scan (U=75, V_SO=0.5) & V_SO scans (U=90) on Nk=301...", flush=True)
    Nk = 301

    # 6a) Filling scan n in [0.004, 1.98] (including dense zoom [0.40, 0.70])
    n_grid = sorted(set(
        list(np.round(np.linspace(0.004, 0.40, 28), 5))
        + list(np.round(np.linspace(0.41, 0.70, 30), 5))
        + list(np.round(np.linspace(0.72, 1.98, 40), 5))
    ))
    rows_n = []
    prev = None
    for idx_n, n_val in enumerate(n_grid):
        sol = solve_hhm_bdg(75.0, float(n_val), 0.5, Nk, prev=prev)
        prev = sol["x"] if sol["sc"] else None
        bdg = sol["bdg"]
        ev10 = evaluate_all_rdms_at_r(bdg, np.array([1.0, 0.0]))
        ev11 = evaluate_all_rdms_at_r(bdg, np.array([1.0, 1.0]))
        ev025 = evaluate_all_rdms_at_r(bdg, np.array([0.25, 0.0]))
        rows_n.append({
            "n": float(n_val), "sc": sol["sc"],
            "Delta0": float(bdg["Delta0"]), "DeltaS": float(bdg["DeltaS"]),
            "mu": float(bdg["mu"]), "eGS": sol["eGS"], "eN": sol["eN"], "lam_cont": sol["lam_cont"],
            "spin_C11_r10": ev10["spin"]["exact11"]["C"],
            "spin_C11_r10_raw": ev10["spin"]["exact11"]["C_raw"],
            "spin_C11_r10_norm": ev10["spin"]["norm_11_C"],
            "spin_Ccorr_r10": ev10["spin"]["corr"]["C"],
            "spin_Fopt_r10": ev10["spin"]["exact11"]["F_opt"],
            "spin_chi_r10": ev10["spin"]["exact11"]["chi_DC"],
            "spin_CHSH_r10": ev10["spin"]["exact11"]["S_CHSH"],
            "spin_P11_r10": ev10["spin"]["P_11"],
            "band_C11_r10": ev10["band"]["exact11"]["C"],
            "band_C11_r10_raw": ev10["band"]["exact11"]["C_raw"],
            "band_C11_r10_norm": ev10["band"]["norm_11_C"],
            "band_Ccorr_r10": ev10["band"]["corr"]["C"],
            "band_C11_r11": ev11["band"]["exact11"]["C"],
            "band_Fopt_r11": ev11["band"]["exact11"]["F_opt"],
            "band_chi_r11": ev11["band"]["exact11"]["chi_DC"],
            "band_CHSH_r11": ev11["band"]["exact11"]["S_CHSH"],
            "band_P11_r11": ev11["band"]["P_11"],
            "spin_Ccorr_r025": ev025["spin"]["corr"]["C"],
            "band_Ccorr_r025": ev025["band"]["corr"]["C"],
        })
        if (idx_n + 1) % 25 == 0:
            print(f"  [Exp 6a] {idx_n + 1}/{len(n_grid)} filling points done", flush=True)

    # 6b) V_SO scans at (U=90, n=0.30) and (U=90, n=7/9)
    rows_v = []
    for n_val, v_list in [
        (0.30, np.round(np.linspace(0.0, 1.5, 41), 5)),
        (7.0 / 9.0, np.round(np.linspace(0.7, 1.5, 41), 5)),
    ]:
        prev = None
        for V in v_list:
            sol = solve_hhm_bdg(90.0, float(n_val), float(V), Nk, prev=prev)
            prev = sol["x"] if sol["sc"] else None
            bdg = sol["bdg"]
            ev10 = evaluate_all_rdms_at_r(bdg, np.array([1.0, 0.0]))
            ev11 = evaluate_all_rdms_at_r(bdg, np.array([1.0, 1.0]))
            rows_v.append({
                "n": float(n_val), "V_SO": float(V), "sc": sol["sc"],
                "Delta0": float(bdg["Delta0"]), "DeltaS": float(bdg["DeltaS"]),
                "mu": float(bdg["mu"]), "eGS": sol["eGS"], "eN": sol["eN"], "lam_cont": sol["lam_cont"],
                "spin_C11_r10": ev10["spin"]["exact11"]["C"],
                "spin_Ccorr_r10": ev10["spin"]["corr"]["C"],
                "spin_C11_r10_raw": ev10["spin"]["exact11"]["C_raw"],
                "band_C11_r10": ev10["band"]["exact11"]["C"],
                "band_Ccorr_r10": ev10["band"]["corr"]["C"],
                "band_C11_r11": ev11["band"]["exact11"]["C"],
                "band_Ccorr_r11": ev11["band"]["corr"]["C"],
                "spin_Fopt_r10": ev10["spin"]["exact11"]["F_opt"],
                "spin_chi_r10": ev10["spin"]["exact11"]["chi_DC"],
                "spin_CHSH_r10": ev10["spin"]["exact11"]["S_CHSH"],
            })
        print(f"  [Exp 6b] V_SO scan at n={n_val:.3f} done", flush=True)

    # Find Lifshitz & SC onset points in U=75 scan and U=90 scans
    # At U=75, V_SO=0.5: E_min = -4*(1+sqrt(0.5*0.25)) = -4.7071, E_saddle = -2*(1+sqrt(1+0.25)) = -4.2361
    # Dirac node energy = 0 (at (0,0)? No: eps(0,0) = -4t, eps(pi,0)=0; wait mu=0 is Dirac/cone crossing at (0,pi), (pi,0), (0,0), (pi,pi)!)
    sc_n = [r for r in rows_n if r["sc"]]
    sc_v_03 = [r for r in rows_v if abs(r["n"] - 0.30) < 1e-6 and r["sc"]]
    sc_v_79 = [r for r in rows_v if abs(r["n"] - 7.0/9.0) < 1e-6 and r["sc"]]
    summary = {
        "u75_low_sc_max_n": max((r["n"] for r in sc_n if r["n"] < 1.0), default=None),
        "u75_high_sc_min_n": min((r["n"] for r in sc_n if r["n"] > 1.0), default=None),
        "u90_n0.30_vc_lower": min((r["V_SO"] for r in sc_v_03), default=None),
        "u90_n0.778_vc_lower": min((r["V_SO"] for r in sc_v_79), default=None),
    }
    return summary, rows_n, rows_v


# =============================================================================
# Experiment 7: Open-System Dynamics (Amplitude Damping & Dephasing)
# =============================================================================

def run_exp7_open_system(cache: dict) -> tuple[dict, list[dict]]:
    print("[Exp 7] Running non-Markovian amplitude-damping & OU dephasing dynamics...", flush=True)
    Nk = 401
    t_grid = np.linspace(0.0, 80.0, 161)
    cases = [
        ("U75_n1.875_V0.5_r10_spin", 75.0, 1.875, 0.5, np.array([1.0, 0.0]), "spin"),
        ("U75_n1.875_V0.5_r11_band", 75.0, 1.875, 0.5, np.array([1.0, 1.0]), "band"),
        ("U75_n0.004_V0.5_r10_spin", 75.0, 0.004, 0.5, np.array([1.0, 0.0]), "spin"),
        ("U75_n0.004_V0.5_r10_band", 75.0, 0.004, 0.5, np.array([1.0, 0.0]), "band"),
        ("U30_n0.100_V0.5_r10_spin", 30.0, 0.100, 0.5, np.array([1.0, 0.0]), "spin"),
    ]
    channels = [
        ("AD_nonmarkov", "amp", "independent", 1.5, 0.1),
        ("AD_markov", "amp", "independent", 0.05, 5.0),
        ("OU_deph_indep", "dephasing", "independent", 0.2, 0.1),
        ("OU_deph_common", "dephasing", "common", 0.2, 0.1),
    ]

    csv_rows = []
    summary = {}
    for cname, U, n, V, rvec, basis in cases:
        key = (U, round(n, 8), V, Nk, (0.0, 0.0))
        if key not in cache:
            cache[key] = solve_hhm_bdg(U, n, V, Nk)
        bdg = cache[key]["bdg"]
        N_k, F_k = hdm.momentum_correlators(bdg, basis=basis)
        c = correlators_from_momentum(N_k, F_k, bdg["KX"], bdg["KY"], rvec)
        rho0_11, _ = exact_11_rdm_from_correlators(c["N_A"], c["N_B"], c["N_AB"], c["F_AB"], c["F_AA"], c["F_BB"])

        ch_summary = {}
        for ch_name, kind, bath, gam, Gam in channels:
            C_series = []
            Fopt_series = []
            chi_series = []
            chsh_series = []
            for t in t_grid:
                rt = evo.evolve_rho(rho0_11, float(t), kind=kind, bath=bath,
                                    gammaA=gam, GammaA=Gam, gammaB=gam, GammaB=Gam)
                m = full_qi_metrics(rt)
                C_series.append(m["C"])
                Fopt_series.append(m["F_opt"])
                chi_series.append(m["chi_DC"])
                chsh_series.append(m["S_CHSH"])
                csv_rows.append({
                    "case": cname, "channel": ch_name, "t": float(t),
                    "C": m["C"], "F_opt": m["F_opt"], "F_sing": m["F_sing"],
                    "chi_DC": m["chi_DC"], "S_CHSH": m["S_CHSH"],
                })
            C_arr = np.array(C_series)
            zero_idx = np.where(C_arr <= 1e-9)[0]
            t_esd = float(t_grid[zero_idx[0]]) if len(zero_idx) > 0 else None
            # Check revival after ESD
            has_revival = False
            max_revival = 0.0
            if t_esd is not None:
                after = C_arr[zero_idx[0]:]
                if np.max(after) > 1e-4:
                    has_revival = True
                    max_revival = float(np.max(after))
            ch_summary[ch_name] = {
                "C_t0": float(C_arr[0]),
                "t_ESD": t_esd,
                "has_revival": has_revival,
                "max_revival_C": max_revival,
                "F_opt_t0": float(Fopt_series[0]),
                "t_tel_quantum_limit": float(t_grid[np.where(np.array(Fopt_series) > 2.0 / 3.0)[0][-1]]) if any(f > 2.0 / 3.0 for f in Fopt_series) else None,
                "chi_DC_t0": float(chi_series[0]),
                "S_CHSH_t0": float(chsh_series[0]),
            }
        summary[cname] = ch_summary
    return summary, csv_rows


def write_csv(path: str, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved CSV -> {path} ({len(rows)} rows)", flush=True)


def main():
    t0 = time.time()
    cache = {}

    exp1 = run_exp1_convergence_and_trim(cache)
    print(f"  -> Exp 1 done ({time.time() - t0:.1f}s)", flush=True)
    # Drop heavy Nk=601/801 grids from cache to keep memory low
    for k in list(cache.keys()):
        if k[3] not in (401, 201):
            del cache[k]

    exp2, rows_ab = run_exp2_projector_and_gauges(cache)
    print(f"  -> Exp 2 done ({time.time() - t0:.1f}s)", flush=True)
    exp3, rows_bench = run_exp3_benchmarks_and_limits(cache)
    print(f"  -> Exp 3 done ({time.time() - t0:.1f}s)", flush=True)
    exp4 = run_exp4_pair_transfer_and_ed(cache)
    print(f"  -> Exp 4 done ({time.time() - t0:.1f}s)", flush=True)
    exp5 = run_exp5_wannier_profile()
    print(f"  -> Exp 5 done ({time.time() - t0:.1f}s)", flush=True)

    # Keep only the 3 Nk=401 cases needed by Exp 7
    keep_keys = {
        (75.0, round(1.875, 8), 0.5, 401, (0.0, 0.0)),
        (75.0, round(0.004, 8), 0.5, 401, (0.0, 0.0)),
        (30.0, round(0.100, 8), 0.5, 401, (0.0, 0.0)),
    }
    for k in list(cache.keys()):
        if k not in keep_keys:
            del cache[k]

    exp6_sum, rows_n, rows_v = run_exp6_scans()
    print(f"  -> Exp 6 done ({time.time() - t0:.1f}s)", flush=True)
    exp7, rows_dyn = run_exp7_open_system(cache)
    print(f"  -> Exp 7 done ({time.time() - t0:.1f}s)", flush=True)

    write_csv(os.path.join(CSV_DIR, "reinv_test_ab_gauges.csv"), rows_ab)
    write_csv(os.path.join(CSV_DIR, "reinv_benchmarks_r.csv"), rows_bench)
    write_csv(os.path.join(CSV_DIR, "reinv_density_scan_u75.csv"), rows_n)
    write_csv(os.path.join(CSV_DIR, "reinv_vso_scan_u90.csv"), rows_v)
    write_csv(os.path.join(CSV_DIR, "reinv_open_system_dynamics.csv"), rows_dyn)

    master = {
        "exp1_convergence_and_trim": exp1,
        "exp2_projector_and_gauges": exp2,
        "exp3_benchmarks_and_limits": exp3,
        "exp4_pair_transfer_and_ed": exp4,
        "exp5_wannier_profile": exp5,
        "exp6_scans_summary": exp6_sum,
        "exp7_open_system_summary": exp7,
        "elapsed_sec": float(time.time() - t0),
    }
    out_json = os.path.join(DATA_DIR, "hhm_reinvestigation_results.json")
    with open(out_json, "w") as f:
        json.dump(master, f, indent=2)
    print(f"\n[DONE] All 7 experiments finished in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
