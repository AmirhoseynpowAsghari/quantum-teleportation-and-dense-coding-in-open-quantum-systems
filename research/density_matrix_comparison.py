"""Comprehensive Theoretical & Numerical Comparison: Approach A (rho^corr) vs. Approach B (rho^(1,1))
in the Hirsch-Marsiglio-Hutchinson (HHM) Correlated-Hopping Rashba Superconductor (PRB 97, 184513 (2018)).

Computes and exports:
  1. Master JSON archive: research/data/density_matrix_comparison_results.json
  2. CSV datasets in research/data/csv/:
       - density_matrix_comparison_benchmarks.csv
       - density_matrix_comparison_n_scan.csv
       - density_matrix_comparison_vso_scan.csv
       - density_matrix_comparison_u_scan.csv
       - density_matrix_comparison_r_profiles.csv
       - density_matrix_comparison_open_systems.csv
       - density_matrix_comparison_convergence.csv

All BdG solutions use exact periodic k-space grids (default Nk=401, verified up to Nk=801),
exact HHM parameters (Delta_t/t = 4.5, t = 1.0, h = 0), and HHM reference helicity spinor
|u_{k,s}^ref> = (1/sqrt(2)) (1, s e^{i theta_k})^T.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import fast_solver as fs
import fidelity as fid_mod
import helicity_density_matrix as hdm
import hhm_reinvestigation as hr

DATA_DIR = os.path.join(HERE, "data")
CSV_DIR = os.path.join(DATA_DIR, "csv")
os.makedirs(CSV_DIR, exist_ok=True)

I2 = np.eye(2, dtype=complex)
I4 = np.eye(4, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
PAULIS = (SX, SY, SZ)

PSI_MINUS = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / np.sqrt(2.0)
PSI_PLUS = np.array([0.0, 1.0, 1.0, 0.0], dtype=complex) / np.sqrt(2.0)
PHI_PLUS = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / np.sqrt(2.0)
PHI_MINUS = np.array([1.0, 0.0, 0.0, -1.0], dtype=complex) / np.sqrt(2.0)
BELL_STATES = {
    "Psi-": PSI_MINUS,
    "Psi+": PSI_PLUS,
    "Phi+": PHI_PLUS,
    "Phi-": PHI_MINUS,
}
RHO_PSI_MINUS = np.outer(PSI_MINUS, PSI_MINUS.conj())

# Precompute Fibonacci sphere (512 directions) for fast vectorized Quantum Discord
_M_DISC = 512
_idx_d = np.arange(_M_DISC, dtype=float) + 0.5
_phi_d = np.pi * (1.0 + 5.0 ** 0.5) * _idx_d
_cos_d = 1.0 - 2.0 * _idx_d / _M_DISC
_sin_d = np.sqrt(np.clip(1.0 - _cos_d ** 2, 0.0, 1.0))
SPHERE_N = np.vstack([_sin_d * np.cos(_phi_d), _sin_d * np.sin(_phi_d), _cos_d])

# Precompute 4-mode Jordan-Wigner creation/annihilation matrices in 16D Fock space
# Bit ordering: 0 -> (A,0), 1 -> (A,1), 2 -> (B,0), 3 -> (B,1)
CDAG_16 = []
for _m in range(4):
    _op = np.zeros((16, 16), dtype=complex)
    for _st in range(16):
        if not ((_st >> _m) & 1):
            _sgn = (-1) ** bin(_st & ((1 << _m) - 1)).count("1")
            _op[_st | (1 << _m), _st] = _sgn
    CDAG_16.append(_op)
CM_16 = [op.conj().T for op in CDAG_16]
NUM_16 = [CDAG_16[m] @ CM_16[m] for m in range(4)]

_IDX_BY_N = {0: [0], 1: [1, 2], 2: [3]}
SECTOR_INDS_16 = {
    (nA, nB): [(sA | (sB << 2)) for sA in _IDX_BY_N[nA] for sB in _IDX_BY_N[nB]]
    for nA in (0, 1, 2) for nB in (0, 1, 2)
}
INDS_11_16 = [5, 9, 6, 10]   # |A0 B0>, |A0 B1>, |A1 B0>, |A1 B1>
INDS_12A_16 = [13, 14]       # |A0, 2_B>, |A1, 2_B>
INDS_21B_16 = [7, 11]        # |2_A, B0>, |2_A, B1>


def _h2_scalar(x: float) -> float:
    if x <= 1e-15 or x >= 1.0 - 1e-15:
        return 0.0
    return float(-x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x))


def _h2_vec(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.0, 1.0)
    out = np.zeros_like(p)
    m = (p > 1e-15) & (p < 1.0 - 1e-15)
    pm = p[m]
    out[m] = -pm * np.log2(pm) - (1.0 - pm) * np.log2(1.0 - pm)
    return out


def _svn_bits(mat: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(0.5 * (mat + mat.conj().T)).real
    ev = ev[ev > 1e-15]
    return float(-np.sum(ev * np.log2(ev)))


# =============================================================================
# 1. Extended Two-Qubit QI Metrics, Quantum Discord, & Closest Werner Analysis
# =============================================================================

def quantum_discord_fano(rho: np.ndarray, refine: bool = True) -> tuple[float, float, float]:
    """Compute I(A:B), classical correlation J(A|B), and quantum discord D(A|B)
    via global Bloch-sphere search over projective rank-1 POVMs on B + Nelder-Mead."""
    rho = 0.5 * (rho + rho.conj().T)
    tr = float(np.trace(rho).real)
    if tr <= 0:
        return 0.0, 0.0, 0.0
    rho = rho / tr
    min_ev = float(np.min(np.linalg.eigvalsh(rho).real))
    if min_ev < -1e-6:
        # Non-PSD state (e.g. raw fractional r=0.25a) cannot yield valid entropic discord
        return float("nan"), float("nan"), float("nan")

    rho_A = np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    rho_B = np.trace(rho.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    SA = _svn_bits(rho_A)
    SB = _svn_bits(rho_B)
    SAB = _svn_bits(rho)
    I_AB = max(0.0, SA + SB - SAB)

    a = np.array([float(np.real(np.trace(rho @ np.kron(p, I2)))) for p in PAULIS])
    b = np.array([float(np.real(np.trace(rho @ np.kron(I2, p)))) for p in PAULIS])
    T = np.array([[float(np.real(np.trace(rho @ np.kron(p1, p2)))) for p2 in PAULIS]
                  for p1 in PAULIS], dtype=float)

    def cond_S(N_mat: np.ndarray) -> np.ndarray:
        bn = b @ N_mat
        pp = np.clip(0.5 * (1.0 + bn), 1e-15, 1.0)
        pm = np.clip(0.5 * (1.0 - bn), 1e-15, 1.0)
        Tn = T @ N_mat
        rp = np.clip(np.linalg.norm(a[:, None] + Tn, axis=0) / (2.0 * pp), 0.0, 1.0)
        rm = np.clip(np.linalg.norm(a[:, None] - Tn, axis=0) / (2.0 * pm), 0.0, 1.0)
        return pp * _h2_vec(0.5 * (1.0 + rp)) + pm * _h2_vec(0.5 * (1.0 + rm))

    vals = cond_S(SPHERE_N)
    k0 = int(np.argmin(vals))
    min_cond = float(vals[k0])
    if refine:
        n0 = SPHERE_N[:, k0]
        th0 = float(np.arccos(np.clip(n0[2], -1.0, 1.0)))
        ph0 = float(np.arctan2(n0[1], n0[0]))
        res = minimize(
            lambda x: float(cond_S(np.array([
                [np.sin(x[0]) * np.cos(x[1])],
                [np.sin(x[0]) * np.sin(x[1])],
                [np.cos(x[0])],
            ]))[0]),
            x0=[th0, ph0],
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 45},
        )
        min_cond = float(min(min_cond, res.fun))

    J_AB = max(0.0, SA - min_cond)
    D_AB = float(np.clip(I_AB - J_AB, 0.0, I_AB))
    return float(I_AB), float(J_AB), float(D_AB)


def partial_transpose_B(rho: np.ndarray) -> np.ndarray:
    r4 = rho.reshape(2, 2, 2, 2)
    return r4.transpose(0, 3, 2, 1).reshape(4, 4)


def su2_from_angles(a: float, b: float, c: float) -> np.ndarray:
    """Euler parameterization U(a,b,c) in SU(2)."""
    ca, sa = np.cos(0.5 * a), np.sin(0.5 * a)
    return np.array([
        [np.exp(0.5j * (b + c)) * ca, np.exp(0.5j * (b - c)) * sa],
        [-np.exp(-0.5j * (b - c)) * sa, np.exp(-0.5j * (b + c)) * ca],
    ], dtype=complex)


def werner_analysis(rho: np.ndarray, do_lu: bool = True) -> dict:
    """Compute exact trace distance to closest canonical singlet Werner state rho_W(p),
    closest of the 4 canonical Bell-Werner states, and (optionally) LU-equivalent Werner state."""
    rho = 0.5 * (rho + rho.conj().T)
    rho = rho / np.trace(rho).real

    def td_sing(p: float) -> float:
        rw = p * RHO_PSI_MINUS + (1.0 - p) * (I4 / 4.0)
        ev = np.linalg.eigvalsh(rho - rw).real
        return float(0.5 * np.sum(np.abs(ev)))

    res = minimize_scalar(td_sing, bounds=(-1.0 / 3.0, 1.0), method="bounded")
    p_sing_opt = float(res.x)
    D_sing_opt = float(res.fun)
    Fs = float(np.real(PSI_MINUS.conj() @ rho @ PSI_MINUS))
    p_proj = float(np.clip((4.0 * Fs - 1.0) / 3.0, -1.0 / 3.0, 1.0))
    D_sing_proj = td_sing(p_proj)

    best_bell = "Psi-"
    best_D_bell = D_sing_opt
    best_p_bell = p_sing_opt
    for bname, psi in BELL_STATES.items():
        if bname == "Psi-":
            continue
        rb = np.outer(psi, psi.conj())
        r_b = minimize_scalar(
            lambda p, rb=rb: float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho - (p * rb + (1.0 - p) * (I4 / 4.0))).real))),
            bounds=(-1.0 / 3.0, 1.0),
            method="bounded",
        )
        if float(r_b.fun) < best_D_bell:
            best_D_bell = float(r_b.fun)
            best_p_bell = float(r_b.x)
            best_bell = bname

    out = {
        "p_sing_opt": p_sing_opt,
        "D_sing_opt": D_sing_opt,
        "p_sing_proj": p_proj,
        "D_sing_proj": D_sing_proj,
        "best_bell": best_bell,
        "p_bell_opt": best_p_bell,
        "D_bell_opt": best_D_bell,
    }
    if do_lu:
        # Start from proper-rotation SVD of T (aligns T -> -diag(s1,s2,sign*s3)!) + multi-start Nelder-Mead
        T = np.array([[float(np.real(np.trace(rho @ np.kron(p1, p2)))) for p2 in PAULIS]
                      for p1 in PAULIS], dtype=float)
        U_svd, _, Vt_svd = np.linalg.svd(T)
        # Convert O in SO(3) to SU(2) via trace formula or optimize Euler angles starting from random + 0
        def obj_lu(params: np.ndarray) -> float:
            UA = su2_from_angles(params[0], params[1], params[2])
            UB = su2_from_angles(params[3], params[4], params[5])
            UAB = np.kron(UA, UB)
            rho_rot = UAB @ rho @ UAB.conj().T
            p_w = float(np.clip(params[6], -1.0 / 3.0, 1.0))
            rw = p_w * RHO_PSI_MINUS + (1.0 - p_w) * (I4 / 4.0)
            return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho_rot - rw).real)))

        best_val = D_sing_opt
        best_p_lu = p_sing_opt
        rng = np.random.default_rng(7)
        starts = [np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, best_p_bell]),
                  np.array([np.pi, 0.0, 0.0, 0.0, 0.0, 0.0, best_p_bell]),
                  np.array([0.0, np.pi, 0.0, 0.0, 0.0, 0.0, best_p_bell]),
                  np.array([0.0, 0.0, np.pi, 0.0, 0.0, 0.0, best_p_bell])]
        for _ in range(4):
            starts.append(np.concatenate([rng.uniform(-np.pi, np.pi, 6), [max(0.0, best_p_bell)]]))
        for x0 in starts:
            r_lu = minimize(obj_lu, x0, method="Powell", options={"xtol": 1e-6, "ftol": 1e-8, "maxiter": 250})
            if float(r_lu.fun) < best_val:
                best_val = float(r_lu.fun)
                best_p_lu = float(np.clip(r_lu.x[6], -1.0 / 3.0, 1.0))
        out["p_LU_opt"] = best_p_lu
        out["D_LU_opt"] = best_val
    return out


def full_qi_metrics_extended(rho: np.ndarray, compute_discord: bool = True,
                             compute_werner: bool = True, do_lu_werner: bool = False) -> dict:
    """Compute complete two-qubit QI metric suite on arbitrary 4x4 matrix."""
    rho = np.asarray(rho, dtype=complex)
    rho = 0.5 * (rho + rho.conj().T)
    tr = float(np.trace(rho).real)
    rho = rho / max(tr, 1e-30)

    ev_rho = np.linalg.eigvalsh(rho).real
    min_eig = float(np.min(ev_rho))
    psd_ok = bool(min_eig >= -1e-9)

    # Concurrence (Wootters)
    yy = np.kron(SY, SY)
    ev_sf = np.linalg.eigvals(rho @ (yy @ rho.conj() @ yy))
    roots = np.sort(np.sqrt(np.clip(ev_sf.real, 0.0, None)))[::-1]
    C_raw = float(roots[0] - np.sum(roots[1:]))
    C = float(max(0.0, C_raw))
    E_F = _h2_scalar(0.5 * (1.0 + np.sqrt(max(0.0, 1.0 - C ** 2))))

    # Negativity & Log-Negativity
    rho_tb = partial_transpose_B(rho)
    ev_tb = np.linalg.eigvalsh(0.5 * (rho_tb + rho_tb.conj().T)).real
    negativity = float(np.sum(np.abs(ev_tb[ev_tb < 0.0])))
    log_negativity = float(np.log2(max(1.0, 1.0 + 2.0 * negativity)))

    # Singlet & triplet fractions, max Bell overlap
    bell_overlaps = {k: float(np.real(v.conj() @ rho @ v)) for k, v in BELL_STATES.items()}
    Fs = bell_overlaps["Psi-"]
    F_sing = float((2.0 * Fs + 1.0) / 3.0)
    F_Bell_max = float(max(bell_overlaps.values()))

    # Bloch-Fano decomposition & exact Badziag-Horodecki det(T)-corrected FEF + CHSH
    a_vec = np.array([float(np.real(np.trace(rho @ np.kron(p, I2)))) for p in PAULIS])
    b_vec = np.array([float(np.real(np.trace(rho @ np.kron(I2, p)))) for p in PAULIS])
    T = np.array([[float(np.real(np.trace(rho @ np.kron(p1, p2)))) for p2 in PAULIS]
                  for p1 in PAULIS], dtype=float)
    sv = np.linalg.svd(T, compute_uv=False)
    detT = float(np.linalg.det(T))
    f_FEF = float(np.clip(0.25 * (1.0 + sv[0] + sv[1] + (sv[2] if detT <= 0.0 else -sv[2])), 0.0, 1.0))
    F_opt = float((2.0 * f_FEF + 1.0) / 3.0)
    S_CHSH = float(2.0 * np.sqrt(sv[0] ** 2 + sv[1] ** 2))

    # Entropies, purity, mutual information, Pauli-ensemble Holevo chi_DC
    purity = float(np.real(np.trace(rho @ rho)))
    if psd_ok:
        rho_A = np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)
        rho_B = np.trace(rho.reshape(2, 2, 2, 2), axis1=0, axis2=2)
        S_A = _svn_bits(rho_A)
        S_B = _svn_bits(rho_B)
        S_AB = _svn_bits(rho)
        I_AB = float(max(0.0, S_A + S_B - S_AB))
        chi_DC = float(np.clip(1.0 + S_B - S_AB, 0.0, 2.0))
    else:
        S_A = S_B = S_AB = I_AB = chi_DC = float("nan")

    if compute_discord and psd_ok:
        _, J_AB, D_discord = quantum_discord_fano(rho, refine=True)
    else:
        J_AB = D_discord = float("nan")

    out = {
        "C": C,
        "C_raw": C_raw,
        "E_F": E_F,
        "negativity": negativity,
        "log_negativity": log_negativity,
        "Fs": Fs,
        "F_sing": F_sing,
        "f_FEF": f_FEF,
        "F_opt": F_opt,
        "detT": detT,
        "T_sv": [float(x) for x in sv],
        "norm_a": float(np.linalg.norm(a_vec)),
        "norm_b": float(np.linalg.norm(b_vec)),
        "F_Bell_max": F_Bell_max,
        "bell_Psi_m": bell_overlaps["Psi-"],
        "bell_Psi_p": bell_overlaps["Psi+"],
        "bell_Phi_p": bell_overlaps["Phi+"],
        "bell_Phi_m": bell_overlaps["Phi-"],
        "P_triplet": float(1.0 - Fs),
        "S_CHSH": S_CHSH,
        "chi_DC": chi_DC,
        "I_AB": I_AB,
        "J_AB": J_AB,
        "D_discord": D_discord,
        "purity": purity,
        "S_AB": S_AB,
        "S_A": S_A,
        "S_B": S_B,
        "min_eig": min_eig,
        "psd_ok": psd_ok,
    }
    if compute_werner and psd_ok:
        out["werner"] = werner_analysis(rho, do_lu=do_lu_werner)
    return out


# =============================================================================
# 2. Exact 16x16 Fock RDM & Cross-Validation Against Wick Projection
# =============================================================================

def build_16x16_fock_rdm(c: dict) -> dict:
    """Reconstruct exact 16x16 Gaussian two-site Fock RDM rho_Fock from 2x2 correlators,
    extract all 9 (n_A, n_B) sector weights, verify exact Approach A decomposition,
    and cross-check against Pfaffian Wick rho^(1,1)."""
    N4 = np.zeros((4, 4), dtype=complex)
    N4[:2, :2] = c["N_A"]
    N4[2:, 2:] = c["N_B"]
    N4[:2, 2:] = c["N_AB"]
    N4[2:, :2] = c["N_BA"]

    F4 = np.zeros((4, 4), dtype=complex)
    F4[:2, :2] = 0.5 * (c["F_AA"] - c["F_AA"].T)
    F4[2:, 2:] = 0.5 * (c["F_BB"] - c["F_BB"].T)
    F4[:2, 2:] = c["F_AB"]
    F4[2:, :2] = -c["F_AB"].T

    rho16 = np.zeros((16, 16), dtype=complex)
    for s1 in range(16):
        p1 = bin(s1).count("1") % 2
        for s2 in range(s1, 16):
            if (bin(s2).count("1") % 2) != p1:
                continue
            ops = []
            for m in range(4):
                if (s2 >> m) & 1:
                    ops.append(("dag", m))
            for q in range(4):
                ops.append(("ann", q))
                ops.append(("dag", q))
            for l in range(3, -1, -1):
                if (s1 >> l) & 1:
                    ops.append(("ann", l))
            val = hr.wick_pf(ops, N4, F4)
            rho16[s1, s2] = val
            if s1 != s2:
                rho16[s2, s1] = np.conj(val)
    rho16 = 0.5 * (rho16 + rho16.conj().T)

    probs = {k: float(np.real(np.trace(rho16[np.ix_(inds, inds)])))
             for k, inds in SECTOR_INDS_16.items()}
    # Marginal number statistics
    pA = {na: sum(probs[(na, nb)] for nb in (0, 1, 2)) for na in (0, 1, 2)}
    mean_nA = pA[1] + 2.0 * pA[2]
    var_nA = (pA[1] + 4.0 * pA[2]) - mean_nA ** 2

    rho11_unnorm = rho16[np.ix_(INDS_11_16, INDS_11_16)]
    rho12_A_unnorm = rho16[np.ix_(INDS_12A_16, INDS_12A_16)]
    rho21_B_unnorm = rho16[np.ix_(INDS_21B_16, INDS_21B_16)]
    P22 = probs[(2, 2)]

    rho_corr_decomp = (
        rho11_unnorm
        + np.kron(rho12_A_unnorm, I2)
        + np.kron(I2, rho21_B_unnorm)
        + P22 * I4
    )
    W_AB_decomp = probs[(1, 1)] + 2.0 * (probs[(1, 2)] + probs[(2, 1)]) + 4.0 * P22
    return {
        "rho16": rho16,
        "min_eig_16": float(np.min(np.linalg.eigvalsh(rho16).real)),
        "trace_16": float(np.trace(rho16).real),
        "probs": probs,
        "pA": pA,
        "mean_nA": float(mean_nA),
        "var_nA": float(var_nA),
        "rho11_unnorm": rho11_unnorm,
        "rho12_A_unnorm": rho12_A_unnorm,
        "rho21_B_unnorm": rho21_B_unnorm,
        "rho_corr_decomp": rho_corr_decomp,
        "W_AB_decomp": float(W_AB_decomp),
    }


def add_yields_and_fallback(rec_11: dict, P_11: float, W_AB: float) -> dict:
    """Compute operational particle-number-weighted indicators & heralded fallback fidelity."""
    q_dil = float(P_11 / max(W_AB, 1e-30))
    return {
        "P_11": float(P_11),
        "W_AB": float(W_AB),
        "q_dil": q_dil,
        "Y_C": float(P_11 * rec_11["C"]),
        "Y_E": float(P_11 * rec_11["E_F"]),
        "Y_F": float(P_11 * max(0.0, rec_11["F_opt"] - 2.0 / 3.0)),
        "Y_F_raw": float(P_11 * (rec_11["F_opt"] - 2.0 / 3.0)),
        "Y_chi": float(P_11 * max(0.0, rec_11["chi_DC"] - 1.0)),
        "F_overall": float(P_11 * rec_11["F_opt"] + (1.0 - P_11) * (2.0 / 3.0)),
        "chi_overall": float(P_11 * rec_11["chi_DC"] + (1.0 - P_11) * 1.0),
    }


def prepare_momentum_bundle(bdg: dict) -> dict:
    """Compute spin & band momentum correlators ONCE per BdG solution (6x faster analytical map, exact to 1e-16)."""
    occ = np.abs(bdg["v_ks"]) ** 2
    pair = bdg["Delta_ks"] / (2.0 * bdg["E_ks"])
    ph = hdm.helicity_phase(bdg)
    lam = bdg["sqrt_sin"]
    nondeg = bool(np.max(np.abs(bdg["epsilon_ks"][..., 0] - bdg["epsilon_ks"][..., 1])) > 1e-12)

    n_p, n_m = occ[..., 0], occ[..., 1]
    f_p = np.where(lam <= 1e-14, 0.0, np.conj(ph) * pair[..., 0])
    f_m = np.where(lam <= 1e-14, 0.0, -np.conj(ph) * pair[..., 1])

    Nb = np.zeros(n_p.shape + (2, 2), dtype=complex)
    Nb[..., 0, 0] = n_p
    Nb[..., 1, 1] = n_m
    Fb = np.zeros_like(Nb)
    Fb[..., 0, 0] = f_p
    Fb[..., 1, 1] = f_m

    f_p_s = f_p if nondeg else np.conj(ph) * pair[..., 0]
    f_m_s = f_m if nondeg else -np.conj(ph) * pair[..., 1]
    Ns = np.zeros_like(Nb)
    Ns[..., 0, 0] = 0.5 * (n_p + n_m)
    Ns[..., 1, 1] = Ns[..., 0, 0]
    Ns[..., 0, 1] = 0.5 * ph * (n_p - n_m)
    Ns[..., 1, 0] = np.conj(Ns[..., 0, 1])

    Fs = np.zeros_like(Nb)
    Fs[..., 0, 0] = 0.5 * (f_p_s + f_m_s)
    Fs[..., 1, 1] = -0.5 * (ph ** 2) * (f_p_s + f_m_s)
    Fs[..., 0, 1] = 0.5 * ph * (-f_p_s + f_m_s)
    Fs[..., 1, 0] = -Fs[..., 0, 1]

    return {
        "KX": bdg["KX"],
        "KY": bdg["KY"],
        "spin": (Ns, Fs),
        "band": (Nb, Fb),
    }


def evaluate_pair_full(bdg_or_bundle: dict, r: np.ndarray, *, compute_discord: bool = True,
                       compute_werner: bool = False, do_lu_werner: bool = False,
                       verify_fock: bool = False, do_lowdin: bool = False) -> dict:
    """Evaluate BOTH Approach A (rho^corr) and Approach B (rho^(1,1)) in BOTH spin & band bases."""
    if "spin" in bdg_or_bundle and "band" in bdg_or_bundle:
        bundle = bdg_or_bundle
    else:
        bundle = prepare_momentum_bundle(bdg_or_bundle)
    KX, KY = bundle["KX"], bundle["KY"]
    out = {}
    for basis in ("spin", "band"):
        N_k, F_k = bundle[basis]
        c = hr.correlators_from_momentum(N_k, F_k, KX, KY, r)
        rho_corr, W_AB = hdm.conditional_two_qubit_density(c)
        rho_11, P_11 = hr.exact_11_rdm_from_correlators(
            c["N_A"], c["N_B"], c["N_AB"], c["F_AB"], c["F_AA"], c["F_BB"]
        )
        m_corr = full_qi_metrics_extended(
            rho_corr, compute_discord=compute_discord,
            compute_werner=compute_werner, do_lu_werner=do_lu_werner,
        )
        m_11 = full_qi_metrics_extended(
            rho_11, compute_discord=compute_discord,
            compute_werner=compute_werner, do_lu_werner=do_lu_werner,
        )
        yields = add_yields_and_fallback(m_11, P_11, W_AB)

        # Single-site occupancy stats from N_A, F_AA directly (O(1) formula valid even without building 16x16!)
        # <n_{A,up} n_{A,dn}> = N_A[0,0]*N_A[1,1] - |N_A[0,1]|^2 + |F_AA[0,1]|^2
        d_occ = float(np.real(
            c["N_A"][0, 0] * c["N_A"][1, 1]
            - abs(c["N_A"][0, 1]) ** 2
            + abs(c["F_AA"][0, 1]) ** 2
        ))
        n_site = float(np.real(np.trace(c["N_A"])))
        var_nA_wick = float(
            n_site + 2.0 * d_occ - n_site ** 2
        )

        # Exact T_corr / T_11 ratio check
        rec = {
            "W_AB": float(W_AB),
            "P_11": float(P_11),
            "d_occ_A": d_occ,
            "n_site_A": n_site,
            "var_nA": var_nA_wick,
            "corr": m_corr,
            "exact11": m_11,
            "yields": yields,
            "rho_corr": rho_corr,
            "rho_11": rho_11,
        }
        if verify_fock:
            fock = build_16x16_fock_rdm(c)
            err_11 = float(np.max(np.abs(fock["rho11_unnorm"] - P_11 * rho_11)))
            err_corr = float(np.max(np.abs(fock["rho_corr_decomp"] - W_AB * rho_corr)))
            rec["fock"] = {
                "probs": {f"({k[0]},{k[1]})": v for k, v in fock["probs"].items()},
                "min_eig_16": fock["min_eig_16"],
                "trace_16": fock["trace_16"],
                "err_11_vs_wick": err_11,
                "err_corr_vs_decomp": err_corr,
                "err_W_sum": float(abs(W_AB - fock["W_AB_decomp"])),
                "var_nA": fock["var_nA"],
            }
        if do_lowdin:
            c_low, ov = hr.lowdin_two_site_correlators(N_k, F_k, KX, KY, r)
            rho_lc, w_lc = hdm.conditional_two_qubit_density(c_low)
            rho_l11, p_l11 = hr.exact_11_rdm_from_correlators(
                c_low["N_A"], c_low["N_B"], c_low["N_AB"], c_low["F_AB"], c_low["F_AA"], c_low["F_BB"]
            )
            rec["lowdin"] = {
                "overlap": float(ov),
                "W_AB": float(w_lc),
                "P_11": float(p_l11),
                "corr": full_qi_metrics_extended(rho_lc, compute_discord=compute_discord, compute_werner=False),
                "exact11": full_qi_metrics_extended(rho_l11, compute_discord=compute_discord, compute_werner=False),
                "yields": add_yields_and_fallback(
                    full_qi_metrics_extended(rho_l11, compute_discord=False, compute_werner=False),
                    p_l11, w_lc
                ),
            }
        out[basis] = rec
    return out


def make_normal_sol(sol: dict) -> dict:
    """Return exact Delta=0 normal-state BdG structure at the same (U, n, V_SO, Nk)."""
    eps = sol["bdg"]["epsilon_ks"]
    muN = float(sol["muN"])
    xi = eps - muN
    return {
        "sc": False,
        "x": np.array([0.0, 0.0, muN]),
        "muN": muN,
        "eGS": float(sol["eN"]),
        "eN": float(sol["eN"]),
        "lam_cont": float(sol["lam_cont"]),
        "bdg": {
            "Delta_ks": np.zeros_like(eps),
            "E_ks": np.clip(np.abs(xi), 1e-12, None),
            "u_ks": np.where(xi > 0, 1.0, np.where(xi < 0, 0.0, np.sqrt(0.5))),
            "v_ks": np.where(xi < 0, 1.0, np.where(xi > 0, 0.0, np.sqrt(0.5))),
            "KX": sol["bdg"]["KX"],
            "KY": sol["bdg"]["KY"],
            "epsilon_ks": eps,
            "sqrt_sin": sol["bdg"]["sqrt_sin"],
            "Delta0": 0.0,
            "DeltaS": 0.0,
            "mu": muN,
        },
    }


def flatten_metric_row(meta: dict, res_sc: dict, res_norm: dict | None = None) -> dict:
    """Flatten Approach A & B spin & band metrics (+ SC enhancement if res_norm given) into CSV/JSON row."""
    row = dict(meta)
    for basis in ("spin", "band"):
        b = res_sc[basis]
        row[f"{basis}_W_AB"] = round(b["W_AB"], 8)
        row[f"{basis}_P_11"] = round(b["P_11"], 8)
        row[f"{basis}_q_dil"] = round(b["yields"]["q_dil"], 8)
        row[f"{basis}_d_occ"] = round(b["d_occ_A"], 8)
        row[f"{basis}_var_nA"] = round(b["var_nA"], 8)
        for app_key, app_lbl in (("corr", "A"), ("exact11", "B")):
            m = b[app_key]
            for fld in ("C", "C_raw", "E_F", "negativity", "log_negativity", "Fs", "F_sing",
                        "f_FEF", "F_opt", "detT", "F_Bell_max", "S_CHSH", "chi_DC",
                        "I_AB", "D_discord", "purity", "S_AB", "min_eig", "norm_a"):
                val = m[fld]
                row[f"{basis}_{app_lbl}_{fld}"] = round(float(val), 7) if np.isfinite(val) else None
        for yk in ("Y_C", "Y_E", "Y_F", "Y_chi", "F_overall", "chi_overall"):
            row[f"{basis}_B_{yk}"] = round(b["yields"][yk], 7)
        if res_norm is not None:
            bn = res_norm[basis]
            for app_key, app_lbl in (("corr", "A"), ("exact11", "B")):
                ms, mn = b[app_key], bn[app_key]
                for fld in ("C", "F_opt", "chi_DC", "S_CHSH", "D_discord"):
                    vs, vn = ms[fld], mn[fld]
                    row[f"{basis}_{app_lbl}_dSC_{fld}"] = (
                        round(float(vs - vn), 7) if (np.isfinite(vs) and np.isfinite(vn)) else None
                    )
            row[f"{basis}_dSC_P11"] = round(b["P_11"] - bn["P_11"], 7)
    return row


def solve_bdg_clean(U: float, n: float, V_SO: float, Nk: int,
                    prev: np.ndarray | None = None, shift=(0.0, 0.0)) -> dict:
    """Strict BdG solver eliminating ~1e-7 trivial-noise traps & supporting strong-coupling branches."""
    if shift == (0.0, 0.0):
        sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk, t=hr.T_HOP, Vso=V_SO, periodic=True)
    else:
        sk, ssin, eps, KX, KY = hr.make_grid_shifted(Nk, t=hr.T_HOP, Vso=V_SO,
                                                     shift_x=shift[0], shift_y=shift[1])
    kern = fs.kernel_array(sk, ssin, U, hr.DT, V_SO)
    nrm = fs.normal_state(eps, n)
    muN = float(nrm["mu"])
    lam_c, lam_g, eigv = fs.lambda_exact_and_matrix(eps, kern, Nk, hr.DT, muN, U)

    seeds = []
    if prev is not None and max(abs(prev[0]), abs(prev[1])) > 1e-4:
        seeds.append(np.asarray(prev, float))
    seeds.extend([
        np.array([0.22, -0.78, muN], float),
        np.array([0.25, 1.78, muN], float),
        np.array([0.08, -0.09, muN], float),
        np.array([1.2, -2.5, muN], float),
    ])
    if lam_c > 1.5:
        seeds.append(np.array([2.5, -5.0, muN], float))
    for sign_v in (+1.0, -1.0):
        for a in (1.2, 0.3):
            seeds.append(np.array([sign_v * a * eigv[0], sign_v * a * eigv[1], muN], float))

    nt = []
    if lam_c > 0.998 or lam_g > 0.998 or prev is not None:
        run_seeds = seeds if (lam_c > 0.998 or lam_g > 0.998) else seeds[:1]
        for idx_s, x0 in enumerate(run_seeds):
            cand, r, _ = fs.solve_one(eps, kern, Nk, hr.DT, n, x0, xtol=1e-12,
                                      use_jac=True, maxfev=160)
            if cand is not None:
                c_pre = fs._canon(cand)
                if max(abs(c_pre[0]), abs(c_pre[1])) > 1e-5 and 1e-10 < r < 5e-2:
                    c2, r2, _ = fs.solve_one(eps, kern, Nk, hr.DT, n, cand, xtol=1e-12,
                                             use_jac=False, maxfev=130)
                    if c2 is not None and r2 < r:
                        cand, r = c2, r2
                c = fs._canon(cand)
                if max(abs(c[0]), abs(c[1])) > 1e-5 and r < 5e-4:
                    e_sc = float(fs.sc_energy(c, eps, Nk, n)[0])
                    if e_sc < nrm["e"] - 1e-9:
                        nt.append((e_sc, r, c))
                        if r < 1e-9 or (idx_s == 0 and prev is not None and max(abs(c[0]), abs(c[1])) > 1e-3):
                            break
    if nt:
        best_e, best_r, best_x = min(nt, key=lambda t: t[0])
        bdg = fs.bdg_dict(best_x, eps, KX, KY, ssin)
        return {
            "sc": True, "x": best_x, "res": float(best_r), "muN": muN,
            "eGS": float(best_e), "eN": float(nrm["e"]),
            "lam_cont": float(lam_c), "lam_grid": float(lam_g), "bdg": bdg,
        }
    xi = eps - muN
    E = np.clip(np.abs(xi), 1e-12, None)
    u = np.where(xi > 0, 1.0, np.where(xi < 0, 0.0, np.sqrt(0.5)))
    v = np.where(xi < 0, 1.0, np.where(xi > 0, 0.0, np.sqrt(0.5)))
    return {
        "sc": False, "x": np.array([0.0, 0.0, muN]), "res": 0.0, "muN": muN,
        "eGS": float(nrm["e"]), "eN": float(nrm["e"]),
        "lam_cont": float(lam_c), "lam_grid": float(lam_g),
        "bdg": {
            "Delta_ks": np.zeros_like(eps), "E_ks": E, "u_ks": u, "v_ks": v,
            "KX": KX, "KY": KY, "epsilon_ks": eps, "sqrt_sin": ssin,
            "Delta0": 0.0, "DeltaS": 0.0, "mu": muN,
        },
    }


def solve_cached(cache: dict, U: float, n: float, V_SO: float, Nk: int,
                 prev: np.ndarray | None = None, shift=(0.0, 0.0), keep_in_cache: bool = False) -> dict:
    key = (round(U, 6), round(n, 8), round(V_SO, 6), Nk, shift)
    if key in cache:
        return cache[key]
    sol = solve_bdg_clean(U, n, V_SO, Nk, prev=prev, shift=shift)
    if keep_in_cache:
        cache[key] = sol
    return sol


# =============================================================================
# 3. Benchmark Suite (9 Benchmarks + Normal vs SC + Lattice r + Noncanonical r=0.25a)
# =============================================================================

def run_benchmarks(cache: dict) -> tuple[dict, list[dict]]:
    print("[1/6] Running 9 benchmarks + 16x16 Fock cross-check + Werner + r=0.25a...", flush=True)
    Nk = 401
    benchmarks = [
        ("B1_U75_n1.875_V0.5", 75.0, 1.875, 0.5, "High-density SC (main benchmark)"),
        ("B2_U75_n0.004_V0.5", 75.0, 0.004, 0.5, "Ultra-dilute nodal SC (continuum-like)"),
        ("B3_U30_n0.100_V0.5", 30.0, 0.100, 0.5, "Weak-U dilute SC"),
        ("B4_U90_n0.300_V0.5", 90.0, 0.300, 0.5, "Normal correlated metal (below V_c=1.041)"),
        ("B5_U90_n0.778_V1.2", 90.0, 7.0 / 9.0, 1.2, "Strong-SOC nodal SC (n=7/9)"),
        ("B6_U75_n0.500_V0.5", 75.0, 0.500, 0.5, "Normal metallic corridor (n=0.50)"),
        ("B7_U75_n1.875_V0.0", 75.0, 1.875, 0.0, "Zero-SOC high-density SU(2) benchmark"),
        ("B8_U75_n0.004_V0.0", 75.0, 0.004, 0.0, "Zero-SOC dilute SU(2) Werner benchmark"),
        ("B9_U90_n0.300_V1.4", 90.0, 0.300, 1.4, "Post-Lifshitz SOC-induced SC (V>V_L=1.254)"),
    ]
    r_canon = [
        ("r10", (1.0, 0.0)), ("r11", (1.0, 1.0)), ("r20", (2.0, 0.0)),
        ("r21", (2.0, 1.0)), ("r22", (2.0, 2.0)), ("r30", (3.0, 0.0)),
        ("r33", (3.0, 3.0)), ("r40", (4.0, 0.0)),
    ]

    summary = {}
    csv_rows = []
    for bid, U, n, V_SO, desc in benchmarks:
        sol = solve_cached(cache, U, n, V_SO, Nk, keep_in_cache=True)
        sol_n = make_normal_sol(sol)
        bdg = sol["bdg"]
        b_sc = prepare_momentum_bundle(bdg)
        b_nm = prepare_momentum_bundle(sol_n["bdg"])
        N_k = b_sc["band"][0]
        n_plus = float(np.mean(N_k[..., 0, 0].real))
        n_minus = float(np.mean(N_k[..., 1, 1].real))
        E_min = float(np.min(bdg["E_ks"]))

        b_dict = {
            "id": bid, "desc": desc, "U": U, "n": n, "V_SO": V_SO,
            "sc": sol["sc"], "Delta0": float(bdg["Delta0"]), "DeltaS": float(bdg["DeltaS"]),
            "mu": float(bdg["mu"]), "muN": float(sol["muN"]),
            "eGS": float(sol["eGS"]), "eN": float(sol["eN"]),
            "lam_cont": float(sol["lam_cont"]), "E_min": E_min,
            "n_plus": n_plus, "n_minus": n_minus,
            "separations": {},
        }

        for r_lbl, r_tup in r_canon:
            r_vec = np.array(r_tup, dtype=float)
            is_r10 = (r_lbl == "r10")
            ev_sc = evaluate_pair_full(
                b_sc, r_vec,
                compute_discord=True, compute_werner=is_r10,
                do_lu_werner=is_r10, verify_fock=is_r10,
            )
            ev_nm = evaluate_pair_full(
                b_nm, r_vec,
                compute_discord=True, compute_werner=is_r10 and (bid == "B1_U75_n1.875_V0.5"),
                do_lu_werner=is_r10 and (bid == "B1_U75_n1.875_V0.5"),
                verify_fock=False,
            )
            row = flatten_metric_row({
                "benchmark": bid, "desc": desc, "U": U, "n": round(n, 8), "V_SO": V_SO,
                "sc": sol["sc"], "Delta0": round(float(bdg["Delta0"]), 7),
                "DeltaS": round(float(bdg["DeltaS"]), 7),
                "r_label": r_lbl, "rx": r_tup[0], "ry": r_tup[1],
                "r_dist": round(float(np.hypot(*r_tup)), 6), "kind": "SC_or_GS",
            }, ev_sc, ev_nm)
            csv_rows.append(row)

            # Save rich detail (matrices, 16x16 Fock probs, Werner) for r=(1,0) and key radii
            sep_rec = {}
            for basis in ("spin", "band"):
                eb = ev_sc[basis]
                eb_n = ev_nm[basis]
                sep_rec[basis] = {
                    "W_AB": eb["W_AB"], "P_11": eb["P_11"],
                    "d_occ_A": eb["d_occ_A"], "var_nA": eb["var_nA"],
                    "corr": eb["corr"], "exact11": eb["exact11"], "yields": eb["yields"],
                    "normal_corr": eb_n["corr"], "normal_exact11": eb_n["exact11"],
                    "normal_P11": eb_n["P_11"], "normal_W_AB": eb_n["W_AB"],
                }
                if is_r10:
                    sep_rec[basis]["rho_corr_real"] = np.round(eb["rho_corr"].real, 7).tolist()
                    sep_rec[basis]["rho_corr_imag"] = np.round(eb["rho_corr"].imag, 7).tolist()
                    sep_rec[basis]["rho_11_real"] = np.round(eb["rho_11"].real, 7).tolist()
                    sep_rec[basis]["rho_11_imag"] = np.round(eb["rho_11"].imag, 7).tolist()
                    sep_rec[basis]["fock"] = eb["fock"]
            b_dict["separations"][r_lbl] = sep_rec

            if bid == "B1_U75_n1.875_V0.5" and is_r10:
                csv_rows.append(flatten_metric_row({
                    "benchmark": bid, "desc": "Normal state (Delta=0) at B1",
                    "U": U, "n": round(n, 8), "V_SO": V_SO,
                    "sc": False, "Delta0": 0.0, "DeltaS": 0.0,
                    "r_label": r_lbl, "rx": r_tup[0], "ry": r_tup[1],
                    "r_dist": 1.0, "kind": "Normal_Delta0",
                }, ev_nm, None))

        # Separate noncanonical r=(0.25, 0) probe (raw + Lowdin) on B1, B2, B5, B7
        if bid in ("B1_U75_n1.875_V0.5", "B2_U75_n0.004_V0.5", "B5_U90_n0.778_V1.2", "B7_U75_n1.875_V0.0"):
            ev_025 = evaluate_pair_full(b_sc, np.array([0.25, 0.0]), compute_discord=False,
                                        compute_werner=False, do_lowdin=True)
            b_dict["noncanonical_r025"] = {
                basis: {
                    "raw_W_AB": ev_025[basis]["W_AB"], "raw_P_11": ev_025[basis]["P_11"],
                    "raw_corr": ev_025[basis]["corr"], "raw_exact11": ev_025[basis]["exact11"],
                    "lowdin": ev_025[basis]["lowdin"],
                } for basis in ("spin", "band")
            }
            csv_rows.append(flatten_metric_row({
                "benchmark": bid, "desc": "Noncanonical fractional r=(0.25,0) RAW",
                "U": U, "n": round(n, 8), "V_SO": V_SO, "sc": sol["sc"],
                "Delta0": round(float(bdg["Delta0"]), 7), "DeltaS": round(float(bdg["DeltaS"]), 7),
                "r_label": "r025_raw_NONCANONICAL", "rx": 0.25, "ry": 0.0, "r_dist": 0.25, "kind": "Noncanonical_Raw",
            }, ev_025, None))
            # Also export Lowdin row cleanly
            ev_low = {
                basis: {
                    "W_AB": ev_025[basis]["lowdin"]["W_AB"],
                    "P_11": ev_025[basis]["lowdin"]["P_11"],
                    "d_occ_A": ev_025[basis]["d_occ_A"],
                    "var_nA": ev_025[basis]["var_nA"],
                    "corr": ev_025[basis]["lowdin"]["corr"],
                    "exact11": ev_025[basis]["lowdin"]["exact11"],
                    "yields": ev_025[basis]["lowdin"]["yields"],
                } for basis in ("spin", "band")
            }
            csv_rows.append(flatten_metric_row({
                "benchmark": bid, "desc": "Noncanonical fractional r=(0.25,0) LOWDIN",
                "U": U, "n": round(n, 8), "V_SO": V_SO, "sc": sol["sc"],
                "Delta0": round(float(bdg["Delta0"]), 7), "DeltaS": round(float(bdg["DeltaS"]), 7),
                "r_label": "r025_lowdin_NONCANONICAL", "rx": 0.25, "ry": 0.0, "r_dist": 0.25, "kind": "Noncanonical_Lowdin",
            }, ev_low, None))

        summary[bid] = b_dict
    return summary, csv_rows


# =============================================================================
# 4. Full Density Scans, Multi-(U, V_SO) Grid, & Derivative QPT Diagnostics
# =============================================================================

def add_derivatives(rows: list[dict], x_key: str, y_keys: list[str]) -> dict:
    """Compute exact 1st & 2nd derivatives wrt x_key on non-uniform grid via numpy.gradient."""
    xs = np.array([r[x_key] for r in rows], dtype=float)
    derivs = {}
    for yk in y_keys:
        vals = np.array([np.nan if r.get(yk) is None else float(r[yk]) for r in rows], dtype=float)
        if np.any(np.isnan(vals)):
            derivs[yk] = {"x_peak_d2": None, "max_abs_d2": None}
            continue
        d1 = np.gradient(vals, xs, edge_order=2)
        d2 = np.gradient(d1, xs, edge_order=2)
        for i, r in enumerate(rows):
            r[f"d1_{yk}"] = round(float(d1[i]), 6)
            r[f"d2_{yk}"] = round(float(d2[i]), 6)
        i_pk = 2 + int(np.argmax(np.abs(d2[2:-2])))
        derivs[yk] = {
            "x_peak_d2": round(float(xs[i_pk]), 6),
            "d2_at_peak": round(float(d2[i_pk]), 6),
            "max_abs_d2": round(float(np.max(np.abs(d2[2:-2]))), 6),
        }
    return derivs


def run_density_scans(cache: dict) -> tuple[dict, list[dict]]:
    print("[2/6] Running dense n in [0.0005, 1.99] scan + multi-(U, V_SO) grid...", flush=True)
    Nk = 401
    # Canonical high-resolution density grid at (U=75, V_SO=0.5)
    n_grid_main = sorted(set(
        [0.0005, 0.001, 0.002, 0.004, 0.006, 0.0074, 0.009, 0.012, 0.018, 0.025, 0.035, 0.050,
         0.065, 0.071, 0.080, 0.100, 0.125, 0.150, 0.175, 0.190, 0.205, 0.215, 0.220, 0.225,
         0.235, 0.250, 0.275, 0.300, 0.350, 0.380, 0.400, 0.415, 0.420, 0.435, 0.450, 0.480,
         0.500, 0.525, 0.550, 0.580, 0.600, 0.625, 0.650, 0.700, 0.750, 7.0/9.0, 0.800, 0.850,
         0.900, 0.950, 0.980, 1.000, 1.015, 1.022, 1.030, 1.045, 1.060, 1.080, 1.100, 1.150,
         1.200, 1.250, 1.300, 1.350, 1.400, 1.450, 1.500, 1.550, 1.600, 1.650, 1.700, 1.750,
         1.800, 1.850, 1.875, 1.900, 1.929, 1.950, 1.970, 1.985, 1.990]
    ))
    r_list = [("r10", (1.0, 0.0)), ("r11", (1.0, 1.0)), ("r20", (2.0, 0.0)),
              ("r21", (2.0, 1.0)), ("r30", (3.0, 0.0))]

    csv_rows = []
    main_r10_rows = []
    # Sweep n>=0.004 upwards, and n<0.004 downwards from n=0.004 so ultra-low-n follows sqrt(n) branch cleanly
    n_hi = [n for n in n_grid_main if n >= 0.004]
    n_lo = [n for n in n_grid_main if n < 0.004][::-1]
    sol_004 = solve_cached(cache, 75.0, 0.004, 0.5, Nk)
    prev_lo = sol_004["x"] if (sol_004["sc"] and abs(sol_004["bdg"]["Delta0"]) > 1e-3) else None
    n_order = [(n, "lo") for n in n_lo] + [(n, "hi") for n in n_hi]

    prev_hi = None
    tmp_rows = []
    for idx_n, (n, branch) in enumerate(n_order):
        pv = prev_lo if branch == "lo" else prev_hi
        sol = solve_cached(cache, 75.0, float(n), 0.5, Nk, prev=pv)
        if branch == "lo":
            prev_lo = sol["x"] if (sol["sc"] and abs(sol["bdg"]["Delta0"]) > 1e-4) else None
        else:
            prev_hi = sol["x"] if (sol["sc"] and abs(sol["bdg"]["Delta0"]) > 1e-4) else None
        sol_n = make_normal_sol(sol)
        bdg = sol["bdg"]
        b_sc = prepare_momentum_bundle(bdg)
        b_nm = prepare_momentum_bundle(sol_n["bdg"])
        N_k = b_sc["band"][0]
        n_plus = float(np.mean(N_k[..., 0, 0].real))
        n_minus = float(np.mean(N_k[..., 1, 1].real))
        E_min = float(np.min(bdg["E_ks"]))
        for r_lbl, r_tup in r_list:
            r_vec = np.array(r_tup, dtype=float)
            ev_sc = evaluate_pair_full(b_sc, r_vec, compute_discord=(r_lbl in ("r10", "r11")), compute_werner=False)
            ev_nm = evaluate_pair_full(b_nm, r_vec, compute_discord=(r_lbl in ("r10", "r11")), compute_werner=False)
            row = flatten_metric_row({
                "sweep": "main_U75_V0.5", "U": 75.0, "V_SO": 0.5, "n": round(float(n), 6),
                "r_label": r_lbl, "rx": r_tup[0], "ry": r_tup[1],
                "sc": sol["sc"], "Delta0": round(float(bdg["Delta0"]), 7),
                "DeltaS": round(float(bdg["DeltaS"]), 7), "mu": round(float(bdg["mu"]), 7),
                "eGS": round(float(sol["eGS"]), 8), "eN": round(float(sol["eN"]), 8),
                "lam_cont": round(float(sol["lam_cont"]), 6), "E_min": round(E_min, 7),
                "n_plus": round(n_plus, 7), "n_minus": round(n_minus, 7),
            }, ev_sc, ev_nm)
            tmp_rows.append(row)
        if (idx_n + 1) % 20 == 0:
            print(f"  [n_scan main] {idx_n+1}/{len(n_order)} done", flush=True)

    # Sort back into ascending n order
    r_rank = {lbl: i for i, (lbl, _) in enumerate(r_list)}
    tmp_rows.sort(key=lambda r: (r["n"], r_rank[r["r_label"]]))
    csv_rows.extend(tmp_rows)
    main_r10_rows = [r for r in tmp_rows if r["r_label"] == "r10"]

    # Derivatives along main_U75_V0.5 r=(1,0)
    deriv_cols = [
        "eGS", "Delta0", "spin_A_C", "spin_B_C", "band_A_C", "band_B_C",
        "spin_B_F_opt", "spin_B_chi_DC", "spin_B_S_CHSH", "spin_B_D_discord",
        "spin_B_I_AB", "spin_P_11", "spin_B_Y_C", "spin_B_F_overall",
    ]
    main_derivs = add_derivatives(main_r10_rows, "n", deriv_cols)

    # Secondary parameter curves at r=(1,0) for multi-U & multi-V_SO interactive exploration
    n_grid_sub = [0.002, 0.004, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40,
                  0.50, 0.60, 0.70, 7.0/9.0, 0.90, 1.00, 1.10, 1.25, 1.40, 1.55, 1.70, 1.875, 1.95]
    multi_curves = {}
    configs_uv = [
        ("U30_V0.5", 30.0, 0.5), ("U50_V0.5", 50.0, 0.5), ("U90_V0.5", 90.0, 0.5),
        ("U120_V0.5", 120.0, 0.5), ("U160_V0.5", 160.0, 0.5),
        ("U75_V0.0", 75.0, 0.0), ("U75_V0.25", 75.0, 0.25), ("U75_V0.8", 75.0, 0.8),
        ("U75_V1.2", 75.0, 1.2), ("U75_V1.5", 75.0, 1.5),
    ]
    for clbl, U, V_SO in configs_uv:
        prev = None
        sub_rows = []
        for n in n_grid_sub[::-1]:
            sol = solve_cached(cache, U, float(n), V_SO, Nk, prev=prev)
            prev = sol["x"] if (sol["sc"] and abs(sol["bdg"]["Delta0"]) > 1e-4) else None
            sol_n = make_normal_sol(sol)
            bdg = sol["bdg"]
            b_sc = prepare_momentum_bundle(bdg)
            b_nm = prepare_momentum_bundle(sol_n["bdg"])
            ev_sc = evaluate_pair_full(b_sc, np.array([1.0, 0.0]), compute_discord=False, compute_werner=False)
            ev_nm = evaluate_pair_full(b_nm, np.array([1.0, 0.0]), compute_discord=False, compute_werner=False)
            row = flatten_metric_row({
                "sweep": clbl, "U": U, "V_SO": V_SO, "n": round(float(n), 6),
                "r_label": "r10", "rx": 1.0, "ry": 0.0,
                "sc": sol["sc"], "Delta0": round(float(bdg["Delta0"]), 7),
                "DeltaS": round(float(bdg["DeltaS"]), 7), "mu": round(float(bdg["mu"]), 7),
                "eGS": round(float(sol["eGS"]), 8), "eN": round(float(sol["eN"]), 8),
                "lam_cont": round(float(sol["lam_cont"]), 6),
                "E_min": round(float(np.min(bdg["E_ks"])), 7),
                "n_plus": round(float(np.mean(np.abs(bdg["v_ks"][..., 0]) ** 2)), 7),
                "n_minus": round(float(np.mean(np.abs(bdg["v_ks"][..., 1]) ** 2)), 7),
            }, ev_sc, ev_nm)
            sub_rows.append(row)
        sub_rows.sort(key=lambda r: r["n"])
        csv_rows.extend(sub_rows)
        multi_curves[clbl] = sub_rows

    # Also compute exact Lifshitz densities at V_SO=0.5 (Nk=801)
    sk8, ss8, eps8, _, _, _ = fs.make_grid(801, t=1.0, Vso=0.5, periodic=True)
    # Check densities where upper band bottom (-4*1? no, E_+ has min & saddle) crosses mu
    n_sc_low = [r["n"] for r in main_r10_rows if r["sc"] and r["n"] < 0.5]
    n_sc_high = [r["n"] for r in main_r10_rows if r["sc"] and r["n"] > 0.5]
    summary = {
        "u75_v0.5_sc_low_max_n": max(n_sc_low) if n_sc_low else None,
        "u75_v0.5_sc_high_min_n": min(n_sc_high) if n_sc_high else None,
        "u75_v0.5_deriv_peaks": main_derivs,
        "main_r10_rows_count": len(main_r10_rows),
    }
    return {"summary": summary, "main_r10": main_r10_rows, "multi_curves": multi_curves}, csv_rows


# =============================================================================
# 5. V_SO Scans, U Scans, & V_SO -> 0+ Limit + (U=90, n=0.30) Resolution
# =============================================================================

def run_vso_and_u_scans(cache: dict) -> tuple[dict, list[dict], list[dict]]:
    print("[3/6] Running V_SO in [0, 2.0] and U in [10, 160] scans...", flush=True)
    Nk = 401
    V_grid_dense = sorted(set(
        list(np.round(np.linspace(0.0, 2.0, 41), 4))
        + [1.02, 1.041, 1.06, 1.08, 1.12, 1.16, 1.20, 1.24, 1.254, 1.26, 1.28, 1.32]
    ))
    vso_specs = [
        ("U90_n0.30", 90.0, 0.30),
        ("U90_n0.778", 90.0, 7.0 / 9.0),
        ("U75_n1.875", 75.0, 1.875),
        ("U75_n0.50", 75.0, 0.50),
        ("U75_n0.004", 75.0, 0.004),
    ]
    vso_csv = []
    vso_summary = {}
    for slbl, U, n in vso_specs:
        prev = None
        r10_rows = []
        # Sweep from high V_SO downwards for smooth continuation across V_c!
        tmp_rows = []
        for V in V_grid_dense[::-1]:
            sol = solve_cached(cache, U, n, float(V), Nk, prev=prev)
            prev = sol["x"] if (sol["sc"] and abs(sol["bdg"]["Delta0"]) > 1e-4) else None
            sol_n = make_normal_sol(sol)
            bdg = sol["bdg"]
            b_sc = prepare_momentum_bundle(bdg)
            b_nm = prepare_momentum_bundle(sol_n["bdg"])
            N_k = b_sc["band"][0]
            n_plus = float(np.mean(N_k[..., 0, 0].real))
            n_minus = float(np.mean(N_k[..., 1, 1].real))
            E_min = float(np.min(bdg["E_ks"]))
            for r_lbl, r_tup in (("r10", (1.0, 0.0)), ("r11", (1.0, 1.0)), ("r20", (2.0, 0.0))):
                if slbl in ("U75_n0.50", "U75_n0.004") and r_lbl != "r10":
                    continue
                ev_sc = evaluate_pair_full(b_sc, np.array(r_tup), compute_discord=(r_lbl == "r10"))
                ev_nm = evaluate_pair_full(b_nm, np.array(r_tup), compute_discord=(r_lbl == "r10"))
                row = flatten_metric_row({
                    "sweep": slbl, "U": U, "n": round(n, 8), "V_SO": float(V),
                    "r_label": r_lbl, "rx": r_tup[0], "ry": r_tup[1],
                    "sc": sol["sc"], "Delta0": round(float(bdg["Delta0"]), 7),
                    "DeltaS": round(float(bdg["DeltaS"]), 7), "mu": round(float(bdg["mu"]), 7),
                    "eGS": round(float(sol["eGS"]), 8), "eN": round(float(sol["eN"]), 8),
                    "lam_cont": round(float(sol["lam_cont"]), 6), "E_min": round(E_min, 7),
                    "n_plus": round(n_plus, 7), "n_minus": round(n_minus, 7),
                }, ev_sc, ev_nm)
                tmp_rows.append(row)
                if r_lbl == "r10":
                    r10_rows.append(row)
        tmp_rows = tmp_rows[::-1]
        r10_rows = r10_rows[::-1]
        derivs = add_derivatives(r10_rows, "V_SO", [
            "eGS", "Delta0", "spin_A_C", "spin_B_C", "band_A_C", "band_B_C",
            "spin_B_F_opt", "spin_B_chi_DC", "spin_B_D_discord", "spin_P_11",
        ])
        vso_csv.extend(tmp_rows)
        vso_summary[slbl] = {"deriv_peaks": derivs, "r10_rows": r10_rows}

    # Exact U90 n=0.30 Vc_cont and V_L audit (Nk=401 and Nk=801)
    u90_res = {}
    for nk_c in (201, 401, 801):
        def f_lam(V, nk=nk_c):
            sk, ss, ep, _, _, _ = fs.make_grid(nk, t=1.0, Vso=float(V), periodic=True)
            mu = fs.normal_state(ep, 0.30)["mu"]
            kn = fs.kernel_array(sk, ss, 90.0, 4.5, float(V))
            return fs.lambda_exact_and_matrix(ep, kn, nk, 4.5, mu, 90.0)[0] - 1.0
        def f_lif(V, nk=nk_c):
            _, _, ep, _, _, _ = fs.make_grid(nk, t=1.0, Vso=float(V), periodic=True)
            mu = fs.normal_state(ep, 0.30)["mu"]
            return float(np.min(ep[..., 1] - mu))
        u90_res[f"Nk{nk_c}"] = {
            "Vc_cont": round(float(brentq(f_lam, 0.5, 1.5)), 6),
            "V_Lifshitz": round(float(brentq(f_lif, 0.5, 1.6)), 6),
        }
    vso_summary["u90_n0.30_resolution"] = u90_res

    # U scans in [10, 160]
    U_grid = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0,
              70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0,
              130.0, 140.0, 150.0, 160.0]
    u_specs = [
        ("V0.5_n1.875", 0.5, 1.875),
        ("V0.5_n0.30", 0.5, 0.30),
        ("V1.2_n0.778", 1.2, 7.0 / 9.0),
    ]
    u_csv = []
    u_summary = {}
    for ulbl, V_SO, n in u_specs:
        prev = None
        ur_rows = []
        for U in U_grid[::-1]:
            sol = solve_cached(cache, float(U), n, V_SO, Nk, prev=prev)
            prev = sol["x"] if (sol["sc"] and abs(sol["bdg"]["Delta0"]) > 1e-4) else None
            sol_n = make_normal_sol(sol)
            bdg = sol["bdg"]
            b_sc = prepare_momentum_bundle(bdg)
            b_nm = prepare_momentum_bundle(sol_n["bdg"])
            ev_sc = evaluate_pair_full(b_sc, np.array([1.0, 0.0]), compute_discord=True)
            ev_nm = evaluate_pair_full(b_nm, np.array([1.0, 0.0]), compute_discord=True)
            row = flatten_metric_row({
                "sweep": ulbl, "U": float(U), "V_SO": V_SO, "n": round(n, 8),
                "r_label": "r10", "rx": 1.0, "ry": 0.0,
                "sc": sol["sc"], "Delta0": round(float(bdg["Delta0"]), 7),
                "DeltaS": round(float(bdg["DeltaS"]), 7), "mu": round(float(bdg["mu"]), 7),
                "eGS": round(float(sol["eGS"]), 8), "eN": round(float(sol["eN"]), 8),
                "lam_cont": round(float(sol["lam_cont"]), 6),
                "E_min": round(float(np.min(bdg["E_ks"])), 7),
            }, ev_sc, ev_nm)
            ur_rows.append(row)
        ur_rows.sort(key=lambda r: r["U"])
        u_csv.extend(ur_rows)
        derivs_u = add_derivatives(ur_rows, "U", ["eGS", "Delta0", "spin_B_C", "spin_B_F_opt", "spin_P_11"])
        u_summary[ulbl] = {"deriv_peaks": derivs_u, "rows": ur_rows}

    return {"vso": vso_summary, "u": u_summary}, vso_csv, u_csv


# =============================================================================
# 6. Real-Space 2D Lattice Profiles + Noncanonical r=(x,0) Study
# =============================================================================

def run_r_profiles(cache: dict) -> tuple[dict, list[dict]]:
    print("[4/6] Computing 2D real-space lattice profiles & noncanonical r=(x,0) check...", flush=True)
    Nk = 401
    r_csv = []
    out = {}
    targets = [
        ("B1_U75_n1.875_V0.5", 75.0, 1.875, 0.5),
        ("B2_U75_n0.004_V0.5", 75.0, 0.004, 0.5),
        ("B5_U90_n0.778_V1.2", 90.0, 7.0 / 9.0, 1.2),
        ("B7_U75_n1.875_V0.0", 75.0, 1.875, 0.0),
    ]
    lattice_pts = [(rx, ry) for rx in range(0, 6) for ry in range(0, 6) if not (rx == 0 and ry == 0)]
    for bid, U, n, V_SO in targets:
        bdg = solve_cached(cache, U, n, V_SO, Nk)["bdg"]
        b_sc = prepare_momentum_bundle(bdg)
        lat_rows = []
        for rx, ry in lattice_pts:
            if ry > rx:  # C4v symmetry Rx <-> Ry for pure spatial profile (verify rx==ry vs rx!=ry)
                continue
            ev = evaluate_pair_full(b_sc, np.array([rx, ry], float), compute_discord=False)
            row = flatten_metric_row({
                "benchmark": bid, "U": U, "n": round(n, 8), "V_SO": V_SO,
                "kind": "canonical_lattice", "rx": float(rx), "ry": float(ry),
                "r_dist": round(float(np.hypot(rx, ry)), 6),
            }, ev, None)
            r_csv.append(row)
            lat_rows.append(row)

        # Noncanonical fractional r=(x, 0) probe on B1 and B2
        frac_rows = []
        if bid in ("B1_U75_n1.875_V0.5", "B2_U75_n0.004_V0.5"):
            for x in [0.10, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]:
                ev0 = evaluate_pair_full(b_sc, np.array([x, 0.0]), compute_discord=False, do_lowdin=(abs(x % 1.0) > 1e-6))
                row_raw = flatten_metric_row({
                    "benchmark": bid, "U": U, "n": round(n, 8), "V_SO": V_SO,
                    "kind": "fractional_raw" if abs(x % 1.0) > 1e-6 else "canonical_lattice_x",
                    "rx": float(x), "ry": 0.0, "r_dist": float(x),
                }, ev0, None)
                r_csv.append(row_raw)
                frac_rows.append(row_raw)
                if "lowdin" in ev0["spin"]:
                    ev_low = {
                        basis: {
                            "W_AB": ev0[basis]["lowdin"]["W_AB"],
                            "P_11": ev0[basis]["lowdin"]["P_11"],
                            "d_occ_A": ev0[basis]["d_occ_A"],
                            "var_nA": ev0[basis]["var_nA"],
                            "corr": ev0[basis]["lowdin"]["corr"],
                            "exact11": ev0[basis]["lowdin"]["exact11"],
                            "yields": ev0[basis]["lowdin"]["yields"],
                        } for basis in ("spin", "band")
                    }
                    row_low = flatten_metric_row({
                        "benchmark": bid, "U": U, "n": round(n, 8), "V_SO": V_SO,
                        "kind": "fractional_lowdin", "rx": float(x), "ry": 0.0, "r_dist": float(x),
                    }, ev_low, None)
                    row_low["lowdin_overlap"] = round(ev0["spin"]["lowdin"]["overlap"], 6)
                    r_csv.append(row_low)
                    frac_rows.append(row_low)
        out[bid] = {"lattice_rows": lat_rows, "frac_rows": frac_rows}
    return out, r_csv


# =============================================================================
# 7. Open-System Quantum Channels (Extracted 4x4 vs Many-Body 16x16 + CPTP Audit)
# =============================================================================

def kraus_1q_channel(channel: str, t: float) -> tuple[list[np.ndarray], float]:
    """Return 1-qubit CPTP Kraus operators [K_i] and parameter eta/p, checking sum K^\dag K = I."""
    if channel == "AD_markov":
        gamma = 0.05
        eta = float(np.exp(-gamma * t))
        K = [np.array([[1.0, 0.0], [0.0, np.sqrt(eta)]], complex),
             np.array([[0.0, np.sqrt(1.0 - eta)], [0.0, 0.0]], complex)]
        param = eta
    elif channel == "AD_lorentz":
        # Non-Markovian underdamped Lorentzian AD (gamma=1.5, Gamma=0.1 from config.py)
        eta = fid_mod.eta_amp_lorentz(t, 1.5, 0.1)
        K = [np.array([[1.0, 0.0], [0.0, np.sqrt(eta)]], complex),
             np.array([[0.0, np.sqrt(1.0 - eta)], [0.0, 0.0]], complex)]
        param = eta
    elif channel == "PD_markov":
        gamma = 0.05
        eta = float(np.exp(-gamma * t))
        K = [np.sqrt(0.5 * (1.0 + eta)) * I2, np.sqrt(0.5 * (1.0 - eta)) * SZ]
        param = eta
    elif channel == "PD_OU":
        # Ornstein-Uhlenbeck non-Markovian dephasing (nu=0.2, Gamma=0.1)
        eta = fid_mod.eta_dephasing_OU(t, 0.2, 0.1)
        K = [np.sqrt(0.5 * (1.0 + eta)) * I2, np.sqrt(0.5 * (1.0 - eta)) * SZ]
        param = eta
    elif channel == "Depol":
        gamma_d = 0.03
        p = float(np.clip(1.0 - np.exp(-gamma_d * t), 0.0, 1.0))
        K = [np.sqrt(max(0.0, 1.0 - 0.75 * p)) * I2,
             np.sqrt(0.25 * p) * SX,
             np.sqrt(0.25 * p) * SY,
             np.sqrt(0.25 * p) * SZ]
        param = p
    else:
        raise ValueError(f"Unknown channel {channel}")
    return K, param


def apply_2q_channel(rho0: np.ndarray, channel: str, bath: str, t: float) -> tuple[np.ndarray, float]:
    """Evolve 4x4 state under CPTP channel (independent or common dephasing) and return Kraus completeness err."""
    if bath == "common":
        if channel not in ("PD_markov", "PD_OU"):
            raise ValueError("Common bath applies only to dephasing channels.")
        if channel == "PD_markov":
            s2 = 2.0 * 0.05 * t
        else:
            nu, Gam = 0.2, 0.1
            s2 = (nu ** 2 / Gam ** 2) * (Gam * t + np.exp(-Gam * t) - 1.0)
        # Collective S_z = (sigma_z^A + sigma_z^B)/2 => eigenvalues [+1, 0, 0, -1]
        # Single-spin coherence decays by exp(-0.5 * s2 * 1^2) = eta_OU(t)!
        Jz = np.array([+1.0, 0.0, 0.0, -1.0])
        delta = Jz[:, None] - Jz[None, :]
        rho_t = np.exp(-0.5 * s2 * (delta ** 2)) * rho0
        rho_t = 0.5 * (rho_t + rho_t.conj().T)
        rho_t /= np.trace(rho_t).real
        return rho_t, 0.0

    K1, _ = kraus_1q_channel(channel, t)
    comp = np.zeros((2, 2), dtype=complex)
    for A in K1:
        comp += A.conj().T @ A
    cptp_err = float(np.max(np.abs(comp - I2)))
    rho_t = np.zeros((4, 4), dtype=complex)
    for A in K1:
        for B in K1:
            Kab = np.kron(A, B)
            rho_t += Kab @ rho0 @ Kab.conj().T
    rho_t = 0.5 * (rho_t + rho_t.conj().T)
    rho_t /= np.trace(rho_t).real
    return rho_t, cptp_err


def apply_16x16_fock_channel(rho16: np.ndarray, channel: str, bath: str, t: float) -> tuple[np.ndarray, float]:
    """Apply genuine many-body CPTP channel on 16x16 two-site Fock state BEFORE postselection:
      - AD_markov / AD_lorentz: 4-mode fermionic particle loss c_{l,sigma} to vacuum reservoir!
      - PD_markov / PD_OU (indep/common): spin-z dephasing S_l^z = (n_{l,up} - n_{l,dn})/2!
    Returns (evolved rho16, CPTP completeness error)."""
    if channel in ("AD_markov", "AD_lorentz"):
        eta = float(np.exp(-0.05 * t)) if channel == "AD_markov" else fid_mod.eta_amp_lorentz(t, 1.5, 0.1)
        rho = rho16.copy()
        max_err = 0.0
        for m in range(4):
            K0 = np.eye(16, dtype=complex) - (1.0 - np.sqrt(eta)) * NUM_16[m]
            K1 = np.sqrt(1.0 - eta) * CM_16[m]
            max_err = max(max_err, float(np.max(np.abs(K0.conj().T @ K0 + K1.conj().T @ K1 - np.eye(16)))))
            rho = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
        rho = 0.5 * (rho + rho.conj().T)
        rho /= np.trace(rho).real
        return rho, max_err

    if channel in ("PD_markov", "PD_OU"):
        # Local spin-z operator on A and B in 16-state basis (zero on n=0 and n=2!)
        SzA = 0.5 * (NUM_16[0] - NUM_16[1])
        SzB = 0.5 * (NUM_16[2] - NUM_16[3])
        diagA = np.real(np.diag(SzA))  # values in {-0.5, 0, +0.5}
        diagB = np.real(np.diag(SzB))
        if bath == "common":
            s2 = 2.0 * 0.05 * t if channel == "PD_markov" else (0.2 ** 2 / 0.1 ** 2) * (0.1 * t + np.exp(-0.1 * t) - 1.0)
            Jz = 2.0 * (diagA + diagB)  # eigenvalues in {-2,-1,0,+1,+2}; for (1,1) matches [+1,0,0,-1]!
            #Wait: check (1,1) eigenvalues! 2*(+0.5 + 0.5) = +2! Wait: in apply_2q_channel, Jz = [+1, 0, 0, -1] uses (sig_z^A+sig_z^B)/2 = diagA + diagB!
            # So Jz_16 = diagA + diagB gives EXACTLY [+1, 0, 0, -1] on the (1,1) sector!
            Jz16 = diagA + diagB
            dJ = Jz16[:, None] - Jz16[None, :]
            rho = np.exp(-0.5 * s2 * (dJ ** 2)) * rho16
            return 0.5 * (rho + rho.conj().T), 0.0
        else:
            # Independent S_z dephasing with 1q spin coherence eta(t) = exp(-0.5*s2)
            eta = float(np.exp(-0.05 * t)) if channel == "PD_markov" else fid_mod.eta_dephasing_OU(t, 0.2, 0.1)
            # In (1,1) sector |up> has diag=+0.5, |dn> has diag=-0.5 => (da-da')^2 = 1 for off-diag, 0 for diag and n!=1!
            # Check: exp(-(-ln(eta)) * (da-da')^2) = eta^((da-da')^2) = eta for |up><dn|, 1 for |up><up| or |n!=1>!
            dA = (diagA[:, None] - diagA[None, :]) ** 2
            dB = (diagB[:, None] - diagB[None, :]) ** 2
            rho = (eta ** (dA + dB)) * rho16
            return 0.5 * (rho + rho.conj().T), 0.0
    raise ValueError(f"Channel {channel} not supported in 16x16")


def run_open_systems(cache: dict) -> tuple[dict, list[dict]]:
    print("[5/6] Running open-system dynamics (5 channels + DFS + 16x16 many-body vs postselected)...", flush=True)
    Nk = 401
    t_grid = np.array(sorted(set(
        list(np.round(np.linspace(0.0, 20.0, 41), 3))
        + list(np.round(np.linspace(20.0, 80.0, 31), 3))
    )))
    cases = [
        ("B1_U75_n1.875_V0.5", 75.0, 1.875, 0.5, "r10", (1.0, 0.0)),
        ("B1_U75_n1.875_V0.5", 75.0, 1.875, 0.5, "r11", (1.0, 1.0)),
        ("B2_U75_n0.004_V0.5", 75.0, 0.004, 0.5, "r10", (1.0, 0.0)),
        ("B5_U90_n0.778_V1.2", 90.0, 7.0 / 9.0, 1.2, "r10", (1.0, 0.0)),
        ("B7_U75_n1.875_V0.0", 75.0, 1.875, 0.0, "r10", (1.0, 0.0)),
    ]
    channels = [
        ("AD_markov", "independent"),
        ("AD_lorentz", "independent"),
        ("PD_markov", "independent"),
        ("PD_OU", "independent"),
        ("PD_OU", "common"),
        ("Depol", "independent"),
    ]

    rows = []
    max_cptp_err = 0.0
    min_eig_all = 1.0
    summary = {"t_grid": t_grid.tolist(), "cases": []}

    for bid, U, n, V_SO, r_lbl, r_tup in cases:
        bdg = solve_cached(cache, U, n, V_SO, Nk)["bdg"]
        r_vec = np.array(r_tup, dtype=float)
        for basis in ("spin", "band"):
            N_k, F_k = hdm.momentum_correlators(bdg, basis=basis)
            c = hr.correlators_from_momentum(N_k, F_k, bdg["KX"], bdg["KY"], r_vec)
            rho_corr0, W_AB0 = hdm.conditional_two_qubit_density(c)
            rho_11_0, P_11_0 = hr.exact_11_rdm_from_correlators(
                c["N_A"], c["N_B"], c["N_AB"], c["F_AB"], c["F_AA"], c["F_BB"]
            )
            fock0 = build_16x16_fock_rdm(c)
            rho16_0 = fock0["rho16"]

            for ch, bath in channels:
                for t in t_grid:
                    rho_c_t, err_c = apply_2q_channel(rho_corr0, ch, bath, float(t))
                    rho_11_t, err_11 = apply_2q_channel(rho_11_0, ch, bath, float(t))
                    max_cptp_err = max(max_cptp_err, err_c, err_11)
                    mc = full_qi_metrics_extended(rho_c_t, compute_discord=False, compute_werner=False)
                    m11 = full_qi_metrics_extended(rho_11_t, compute_discord=False, compute_werner=False)
                    min_eig_all = min(min_eig_all, mc["min_eig"], m11["min_eig"])

                    uh_init_A = fid_mod.fidelity_uhlmann(rho_c_t, rho_corr0)
                    uh_init_B = fid_mod.fidelity_uhlmann(rho_11_t, rho_11_0)
                    uh_sing_A = fid_mod.fidelity_uhlmann(rho_c_t, RHO_PSI_MINUS)
                    uh_sing_B = fid_mod.fidelity_uhlmann(rho_11_t, RHO_PSI_MINUS)

                    # Full 16x16 many-body evolution BEFORE postselection (for AD & PD channels)
                    mb_P11 = P_11_0
                    mb_C11 = m11["C"]
                    mb_Fopt11 = m11["F_opt"]
                    mb_chi11 = m11["chi_DC"]
                    mb_YC = P_11_0 * m11["C"]
                    mb_Fov = P_11_0 * m11["F_opt"] + (1.0 - P_11_0) * (2.0 / 3.0)
                    if ch in ("AD_markov", "AD_lorentz", "PD_markov", "PD_OU"):
                        rho16_t, err_16 = apply_16x16_fock_channel(rho16_0, ch, bath, float(t))
                        max_cptp_err = max(max_cptp_err, err_16)
                        r11_mb_u = rho16_t[np.ix_(INDS_11_16, INDS_11_16)]
                        mb_P11 = float(np.real(np.trace(r11_mb_u)))
                        if mb_P11 > 1e-12:
                            r11_mb = r11_mb_u / mb_P11
                            mmb = full_qi_metrics_extended(r11_mb, compute_discord=False, compute_werner=False)
                            min_eig_all = min(min_eig_all, mmb["min_eig"])
                            mb_C11, mb_Fopt11, mb_chi11 = mmb["C"], mmb["F_opt"], mmb["chi_DC"]
                        else:
                            mb_C11, mb_Fopt11, mb_chi11 = 0.0, 2.0 / 3.0, 1.0
                        mb_YC = mb_P11 * mb_C11
                        mb_Fov = mb_P11 * mb_Fopt11 + (1.0 - mb_P11) * (2.0 / 3.0)

                    rows.append({
                        "benchmark": bid, "r_label": r_lbl, "basis": basis,
                        "channel": ch, "bath": bath, "t": float(t),
                        "A_C": round(mc["C"], 6), "A_F_opt": round(mc["F_opt"], 6),
                        "A_chi_DC": round(mc["chi_DC"], 6), "A_S_CHSH": round(mc["S_CHSH"], 6),
                        "A_uhlmann_init": round(uh_init_A, 6), "A_uhlmann_sing": round(uh_sing_A, 6),
                        "B_C": round(m11["C"], 6), "B_F_opt": round(m11["F_opt"], 6),
                        "B_chi_DC": round(m11["chi_DC"], 6), "B_S_CHSH": round(m11["S_CHSH"], 6),
                        "B_uhlmann_init": round(uh_init_B, 6), "B_uhlmann_sing": round(uh_sing_B, 6),
                        "B_F_overall_fixedP11": round(P_11_0 * m11["F_opt"] + (1.0 - P_11_0) * (2.0 / 3.0), 6),
                        "MB_P11_t": round(mb_P11, 7), "MB_C11_t": round(mb_C11, 6),
                        "MB_Fopt11_t": round(mb_Fopt11, 6), "MB_chi11_t": round(mb_chi11, 6),
                        "MB_Y_C_t": round(mb_YC, 6), "MB_F_overall_t": round(mb_Fov, 6),
                    })
    summary["max_cptp_err"] = float(max_cptp_err)
    summary["min_eig_all"] = float(min_eig_all)
    summary["row_count"] = len(rows)
    return summary, rows


# =============================================================================
# 8. QA Convergence, TRIMs, V_SO -> 0+ Limit, & G0-G11 Gauge Tests
# =============================================================================

def run_convergence_and_qa(cache: dict) -> tuple[dict, list[dict]]:
    print("[6/6] Running Nk convergence, TRIM, V_SO -> 0+, & G0-G11 gauge tests...", flush=True)
    conv_csv = []
    out = {"nk_convergence": {}, "trim": {}, "vso_zero_limit": {}, "gauges": {}}

    # 8a) Nk convergence across 5 key benchmarks
    for bid, U, n, V_SO in [
        ("B1_U75_n1.875_V0.5", 75.0, 1.875, 0.5),
        ("B2_U75_n0.004_V0.5", 75.0, 0.004, 0.5),
        ("B3_U30_n0.100_V0.5", 30.0, 0.100, 0.5),
        ("B4_U90_n0.300_V0.5", 90.0, 0.300, 0.5),
        ("B5_U90_n0.778_V1.2", 90.0, 7.0 / 9.0, 1.2),
    ]:
        recs = []
        prev = None
        for Nk in (101, 201, 401, 601, 801):
            sol = solve_cached(cache, U, n, V_SO, Nk, prev=prev)
            if sol["sc"]:
                prev = sol["x"]
            ev10 = evaluate_pair_full(sol["bdg"], np.array([1.0, 0.0]), compute_discord=False)
            rec = {
                "test": "nk_conv", "benchmark": bid, "Nk": Nk, "sc": sol["sc"],
                "Delta0": round(float(sol["bdg"]["Delta0"]), 7),
                "DeltaS": round(float(sol["bdg"]["DeltaS"]), 7),
                "mu": round(float(sol["bdg"]["mu"]), 7),
                "spin_A_C": round(ev10["spin"]["corr"]["C"], 7),
                "spin_B_C": round(ev10["spin"]["exact11"]["C"], 7),
                "band_A_C": round(ev10["band"]["corr"]["C"], 7),
                "band_B_C": round(ev10["band"]["exact11"]["C"], 7),
                "spin_P11": round(ev10["spin"]["P_11"], 7),
                "band_P11": round(ev10["band"]["P_11"], 7),
            }
            conv_csv.append(rec)
            recs.append(rec)
        out["nk_convergence"][bid] = recs

    # 8b) Even vs odd shifted TRIM checks
    for bid, U, n, V_SO in [("B1_U75_n1.875_V0.5", 75.0, 1.875, 0.5), ("B2_U75_n0.004_V0.5", 75.0, 0.004, 0.5)]:
        recs = []
        for glbl, Nk, shift in [
            ("odd_201", 201, (0.0, 0.0)),
            ("even_200_unshifted", 200, (0.0, 0.0)),
            ("even_200_shifted", 200, (np.pi / 200.0, np.pi / 200.0)),
            ("odd_401", 401, (0.0, 0.0)),
            ("even_400_shifted", 400, (np.pi / 400.0, np.pi / 400.0)),
        ]:
            sol = solve_cached(cache, U, n, V_SO, Nk, shift=shift)
            ev10 = evaluate_pair_full(sol["bdg"], np.array([1.0, 0.0]), compute_discord=False)
            rec = {
                "test": f"trim_{glbl}", "benchmark": bid, "Nk": Nk, "sc": sol["sc"],
                "Delta0": round(float(sol["bdg"]["Delta0"]), 7),
                "DeltaS": round(float(sol["bdg"]["DeltaS"]), 7),
                "mu": round(float(sol["bdg"]["mu"]), 7),
                "spin_A_C": round(ev10["spin"]["corr"]["C"], 7),
                "spin_B_C": round(ev10["spin"]["exact11"]["C"], 7),
                "band_A_C": round(ev10["band"]["corr"]["C"], 7),
                "band_B_C": round(ev10["band"]["exact11"]["C"], 7),
                "spin_P11": round(ev10["spin"]["P_11"], 7),
                "band_P11": round(ev10["band"]["P_11"], 7),
            }
            conv_csv.append(rec)
            recs.append(rec)
        out["trim"][bid] = recs

    # 8c) V_SO -> 0+ limit at (75, 1.875) and (75, 0.004)
    for bid, U, n in [("B1_limit_n1.875", 75.0, 1.875), ("B2_limit_n0.004", 75.0, 0.004)]:
        recs = []
        for V in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 0.0):
            sol = solve_cached(cache, U, n, float(V), 401)
            ev10 = evaluate_pair_full(sol["bdg"], np.array([1.0, 0.0]), compute_discord=False)
            rec = {
                "test": f"vso_limit_V{V:g}", "benchmark": bid, "Nk": 401, "sc": sol["sc"],
                "Delta0": round(float(sol["bdg"]["Delta0"]), 7),
                "DeltaS": round(float(sol["bdg"]["DeltaS"]), 7),
                "mu": round(float(sol["bdg"]["mu"]), 7),
                "spin_A_C": round(ev10["spin"]["corr"]["C"], 7),
                "spin_B_C": round(ev10["spin"]["exact11"]["C"], 7),
                "band_A_C": round(ev10["band"]["corr"]["C"], 7),
                "band_B_C": round(ev10["band"]["exact11"]["C"], 7),
                "spin_P11": round(ev10["spin"]["P_11"], 7),
                "band_P11": round(ev10["band"]["P_11"], 7),
            }
            conv_csv.append(rec)
            recs.append(rec)
        out["vso_zero_limit"][bid] = recs

    # 8d) Gauge invariance G0..G11 (Test A fixed-FT vs Test B covariant) on BOTH Approach A and Approach B!
    bdg_g = solve_cached(cache, 75.0, 0.004, 0.5, 401)["bdg"]
    KX, KY = bdg_g["KX"], bdg_g["KY"]
    theta_k = np.angle(hdm.helicity_phase(bdg_g))
    rng = np.random.default_rng(2026)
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
        "G11_arbitrary_random": (rng.uniform(-np.pi, np.pi, KX.shape), rng.uniform(-np.pi, np.pi, KX.shape)),
    }
    def reflect(arr):
        return np.roll(np.roll(arr[::-1, ::-1], 1, axis=0), 1, axis=1)

    Nb, Fb = hdm.momentum_correlators(bdg_g, basis="band")
    Ns, Fs = hdm.momentum_correlators(bdg_g, basis="spin")
    w = 1.0 / float(KX.size)
    r_vec = np.array([1.0, 0.0])
    ph_r = np.exp(1j * (KX * r_vec[0] + KY * r_vec[1]))
    cb_ref = hr.correlators_from_momentum(Nb, Fb, KX, KY, r_vec)
    cs_ref = hr.correlators_from_momentum(Ns, Fs, KX, KY, r_vec)
    ref_A_band = hdm.conditional_two_qubit_density(cb_ref)[0]
    ref_B_band, _ = hr.exact_11_rdm_from_correlators(
        cb_ref["N_A"], cb_ref["N_B"], cb_ref["N_AB"], cb_ref["F_AB"], cb_ref["F_AA"], cb_ref["F_BB"]
    )
    ref_B_spin, _ = hr.exact_11_rdm_from_correlators(
        cs_ref["N_A"], cs_ref["N_B"], cs_ref["N_AB"], cs_ref["F_AB"], cs_ref["F_AA"], cs_ref["F_BB"]
    )

    g_recs = []
    for glbl, (ph_p, ph_m) in gauges.items():
        # Transform k-space helicity correlators under c_{k,s} -> e^{-i phi_s(k)} c_{k,s}
        Ph = np.stack([np.exp(1j * ph_p), np.exp(1j * ph_m)], axis=-1)
        Ph_m = np.stack([np.exp(1j * reflect(ph_p)), np.exp(1j * reflect(ph_m))], axis=-1)
        # Wait: if |u'_s> = e^{i phi_s} |u_s>, then c'_s = e^{-i phi_s} c_s =>
        # N'[a,b] = e^{i phi_a - i phi_b} N[a,b] = N (diagonal),
        # F'[a,b] = e^{-i phi_a(k) - i phi_b(-k)} F[a,b]!
        # Test A: fixed real-space FT kernel exp(i k.r) after transforming k-space orbital gauge!
        Fb_p = np.einsum("ija,ijab,ijb->ijab", Ph.conj(), Fb, Ph_m.conj())
        NA = w * np.sum(Nb, axis=(0, 1))
        FAA_A = 0.5 * (w * np.sum(Fb_p, axis=(0, 1)) - (w * np.sum(Fb_p, axis=(0, 1))).T)
        NAB_A = w * np.einsum("ij,ijab->ab", ph_r, Nb)
        FAB_A = w * np.einsum("ij,ijab->ab", ph_r.conj(), Fb_p)
        rho_A_tA, _ = hdm.conditional_two_qubit_density(
            {"N_A": NA, "N_B": NA, "N_AB": NAB_A, "N_BA": NAB_A.conj().T, "F_AB": FAB_A, "F_BA": -FAB_A.T}
        )
        rho_B_tA, _ = hr.exact_11_rdm_from_correlators(NA, NA, NAB_A, FAB_A, FAA_A, FAA_A)
        # Test B: covariant FT transformed back to reference Wannier orbitals (cancels Ph exactly) + physical spin basis invariance!
        Fb_cov = np.einsum("ija,ijab,ijb->ijab", Ph, Fb_p, Ph_m)
        FAA_B = 0.5 * (w * np.sum(Fb_cov, axis=(0, 1)) - (w * np.sum(Fb_cov, axis=(0, 1))).T)
        FAB_B = w * np.einsum("ij,ijab->ab", ph_r.conj(), Fb_cov)
        rho_A_tB, _ = hdm.conditional_two_qubit_density(
            {"N_A": NA, "N_B": NA, "N_AB": NAB_A, "N_BA": NAB_A.conj().T, "F_AB": FAB_B, "F_BA": -FAB_B.T}
        )
        rho_B_tB, _ = hr.exact_11_rdm_from_correlators(NA, NA, NAB_A, FAB_B, FAA_B, FAA_B)

        # Physical spin basis is invariant under arbitrary band gauge even WITHOUT covariant Wannier pullback!
        U_hhm, Um_hhm = hdm.helicity_spinors(bdg_g)
        Ug = np.einsum("...ab,...b->...ab", U_hhm, Ph)
        Ugm = np.einsum("...ab,...b->...ab", Um_hhm, Ph_m)
        Ns_tA = np.einsum("...ab,...bc,...dc->...ad", Ug.conj(), Nb, Ug)
        Fs_tA = np.einsum("...ab,...bc,...dc->...ad", Ug, Fb_p, Ugm)
        cs_tA = hr.correlators_from_momentum(Ns_tA, Fs_tA, KX, KY, r_vec)
        rho_B_spin_tA, _ = hr.exact_11_rdm_from_correlators(
            cs_tA["N_A"], cs_tA["N_B"], cs_tA["N_AB"], cs_tA["F_AB"], cs_tA["F_AA"], cs_tA["F_BB"]
        )

        g_recs.append({
            "gauge": glbl,
            "TestA_band_A_C": round(hdm.concurrence(rho_A_tA), 7),
            "TestA_band_B_C": round(hdm.concurrence(rho_B_tA), 7),
            "TestB_band_A_C": round(hdm.concurrence(rho_A_tB), 7),
            "TestB_band_B_C": round(hdm.concurrence(rho_B_tB), 7),
            "TestA_spin_B_C": round(hdm.concurrence(rho_B_spin_tA), 7),
            "err_TestB_band_A": float(np.max(np.abs(rho_A_tB - ref_A_band))),
            "err_TestB_band_B": float(np.max(np.abs(rho_B_tB - ref_B_band))),
            "err_TestA_spin_B": float(np.max(np.abs(rho_B_spin_tA - ref_B_spin))),
        })
    out["gauges"] = g_recs
    return out, conv_csv


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    # Preserve union of all keys across rows cleanly
    keys = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    t0 = time.time()
    cache: dict[Any, dict] = {}

    bench_summary, bench_csv = run_benchmarks(cache)
    print(f"  [1/6 done @ {time.time()-t0:.1f}s]", flush=True)
    n_data, n_csv = run_density_scans(cache)
    print(f"  [2/6 done @ {time.time()-t0:.1f}s]", flush=True)
    vu_data, vso_csv, u_csv = run_vso_and_u_scans(cache)
    print(f"  [3/6 done @ {time.time()-t0:.1f}s]", flush=True)
    r_data, r_csv = run_r_profiles(cache)
    print(f"  [4/6 done @ {time.time()-t0:.1f}s]", flush=True)
    os_summary, os_csv = run_open_systems(cache)
    print(f"  [5/6 done @ {time.time()-t0:.1f}s]", flush=True)
    qa_summary, conv_csv = run_convergence_and_qa(cache)
    print(f"  [6/6 done @ {time.time()-t0:.1f}s]", flush=True)

    write_csv(os.path.join(CSV_DIR, "density_matrix_comparison_benchmarks.csv"), bench_csv)
    write_csv(os.path.join(CSV_DIR, "density_matrix_comparison_n_scan.csv"), n_csv)
    write_csv(os.path.join(CSV_DIR, "density_matrix_comparison_vso_scan.csv"), vso_csv)
    write_csv(os.path.join(CSV_DIR, "density_matrix_comparison_u_scan.csv"), u_csv)
    write_csv(os.path.join(CSV_DIR, "density_matrix_comparison_r_profiles.csv"), r_csv)
    write_csv(os.path.join(CSV_DIR, "density_matrix_comparison_open_systems.csv"), os_csv)
    write_csv(os.path.join(CSV_DIR, "density_matrix_comparison_convergence.csv"), conv_csv)

    master = {
        "meta": {
            "elapsed_sec": round(time.time() - t0, 2),
            "Nk_default": 401,
            "Delta_t": 4.5,
            "t_hop": 1.0,
            "bdg_cached_solves": len(cache),
        },
        "benchmarks": bench_summary,
        "n_scans": n_data,
        "vso_u_scans": vu_data,
        "r_profiles": r_data,
        "open_systems": os_summary,
        "qa_and_convergence": qa_summary,
    }
    json_path = os.path.join(DATA_DIR, "density_matrix_comparison_results.json")
    with open(json_path, "w") as f:
        json.dump(master, f, indent=2)

    print(f"DONE in {time.time() - t0:.2f}s! Cached BdG solves={len(cache)}")
    print("Wrote JSON:", json_path)
    print(f"CSV counts: bench={len(bench_csv)}, n={len(n_csv)}, vso={len(vso_csv)}, "
          f"u={len(u_csv)}, r={len(r_csv)}, open={len(os_csv)}, conv={len(conv_csv)}")


if __name__ == "__main__":
    main()
