"""Part 2 Audit: Low-Density Re-Entrant Superconductivity & Spin-Entanglement Enhancement
(0.8409 -> 0.9636 at U/t=75, V_SO/t=0.5, r=(1,0)a, n=0.004).

Generates:
  research/data/part2_low_density_sc_audit.json
  research/data/csv/part2_low_density_profile.csv
  research/data/csv/part2_phase_grid_U_n.csv
  research/data/csv/part2_full_filling_dome.csv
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
from scipy.optimize import brentq, fsolve

import evolution as evo
import fast_solver as fs
import helicity_density_matrix as hdm
import holevo as hol
import teleportation as tel

DT = 4.5
T_HOP = 1.0


def horodecki_bell_chsh(rho: np.ndarray) -> float:
    """Exact maximum CHSH parameter S_max = 2 sqrt(m1 + m2) from the spin-correlation
    matrix T_{ij} = Tr(rho sigma_i x sigma_j); Bell nonlocality holds iff S_max > 2.
    """
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    T = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            T[i, j] = float(np.real(np.trace(rho @ np.kron(paulis[i], paulis[j]))))
    evals = np.sort(np.linalg.eigvalsh(T.T @ T))[::-1]
    return float(2.0 * np.sqrt(max(0.0, evals[0] + evals[1])))


def full_metrics_from_rho(rho: np.ndarray, weight: float) -> dict:
    rm = hdm.resource_metrics(rho)
    dm = hdm.dense_coding_metrics(rho)
    return {
        "C": float(rm["concurrence"]),
        "singlet_fraction": float(rm["singlet_fraction"]),
        "F_sing": float(rm["fixed_reference_average_fidelity"]),
        "fef": float(rm["fully_entangled_fraction"]),
        "F_opt": float(rm["optimized_average_fidelity"]),
        "S_CHSH": horodecki_bell_chsh(rho),
        "chi_bits": float(dm["holevo_pauli_bits"]),
        "P_AB": float(weight),
        "purity": float(np.real(np.trace(rho @ rho))),
    }


def solve_bdg_robust(U: float, n: float, V_SO: float, Nk: int, kBT: float = 0.0, prev=None) -> dict:
    """Solve BdG at T=0 or finite kBT on periodic Nk x Nk BZ, returning both SC and Normal state."""
    sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk, t=T_HOP, Vso=V_SO, periodic=True)
    kern = fs.kernel_array(sk, ssin, U, DT, V_SO)
    N2 = float(Nk * Nk)

    if kBT == 0.0:
        nrm = fs.normal_state(eps, n)
        muN = nrm["mu"]
        eN = nrm["e"]
        lam_c, lam_g, eigv = fs.lambda_exact_and_matrix(eps, kern, Nk, DT, muN, U)

        seeds = []
        if prev is not None:
            seeds.append(np.asarray(prev, float))
        seeds.extend([np.array([a * eigv[0], a * eigv[1], muN], float) for a in (1.5, 0.5, 0.15, 0.03)])
        seeds.extend([
            np.array([0.25, 1.78, muN], float),
            np.array([-0.30, 3.23, muN], float),
            np.array([0.20, -0.50, eps.min() - 0.1], float),
        ])

        nt = []
        if lam_c > 0.985 or prev is not None:
            run_seeds = seeds if lam_c > 0.985 else seeds[:1]
            for idx_s, x0 in enumerate(run_seeds):
                cand, r, ier = fs.solve_one(eps, kern, Nk, DT, n, x0, xtol=1.49e-11, use_jac=True, maxfev=120)
                if cand is not None:
                    c = fs._canon(cand)
                    if max(abs(c[0]), abs(c[1])) > 1e-6 and r < 1e-10:
                        nt.append(c)
                        break
                    if max(abs(c[0]), abs(c[1])) > 1e-5 and r < 2e-4:
                        nt.append(c)
        if nt:
            cands = [(fs.sc_energy(s, eps, Nk, n)[0], s) for s in nt]
            best_e, best_x = min(cands, key=lambda t: t[0])
            if best_e < eN - 1e-12:
                bdg = fs.bdg_dict(best_x, eps, KX, KY, ssin)
                return {
                    "sc": True,
                    "x": best_x,
                    "eGS": float(best_e),
                    "eN": float(eN),
                    "muN": float(muN),
                    "lam_cont": float(lam_c),
                    "lam_grid": float(lam_g),
                    "bdg": bdg,
                    "eps": eps,
                    "KX": KX,
                    "KY": KY,
                    "ssin": ssin,
                }
        # Normal state fallback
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
            "eGS": float(eN),
            "eN": float(eN),
            "muN": float(muN),
            "lam_cont": float(lam_c),
            "lam_grid": float(lam_g),
            "bdg": bdg,
            "eps": eps,
            "KX": KX,
            "KY": KY,
            "ssin": ssin,
        }
    else:
        # Finite-temperature Fermi-Dirac normal and tanh(beta*E/2) BdG
        beta = 1.0 / kBT
        def n_err(mu_v):
            arg = np.clip(beta * (eps - mu_v), -500.0, 500.0)
            f = 1.0 / (np.exp(arg) + 1.0)
            return float(np.sum(f) / N2) - n

        muN = float(brentq(n_err, eps.min() - 20.0 * kBT - 2.0, eps.max() + 20.0 * kBT + 2.0, xtol=1e-12))

        def res_T(x):
            D0, DS, mu_v = float(x[0]), float(x[1]), float(x[2])
            Dks = D0 - (DS / 4.0) * eps
            xi = eps - mu_v
            E = np.clip(np.sqrt(Dks * Dks + xi * xi), 1e-12, None)
            th = np.tanh(np.clip(0.5 * beta * E, 0.0, 500.0))
            thE = th / E
            r1 = D0 + np.sum(kern * Dks * thE) / (4.0 * N2)
            r2 = DS + 2.0 * DT * np.sum(Dks * thE) / N2
            r3 = np.sum(xi * thE) / (2.0 * N2) - (1.0 - n)
            return np.array([r1, r2, r3])

        lam_c, lam_g, eigv = fs.lambda_exact_and_matrix(eps, kern, Nk, DT, muN, U)
        seeds = []
        if prev is not None:
            seeds.append(np.asarray(prev, float))
        seeds.extend([np.array([a * eigv[0], a * eigv[1], muN], float) for a in (1.5, 0.4, 0.08)])
        nt = []
        for x0 in seeds:
            sol, info, ier, _ = fsolve(res_T, x0, full_output=True, xtol=1e-11, maxfev=300)
            r = float(np.max(np.abs(res_T(sol))))
            c = fs._canon(sol)
            if r < 1e-9 and max(abs(c[0]), abs(c[1])) > 1e-6:
                nt.append(c)
                break
        if nt:
            best_x = nt[0]
            D0, DS, mu_v = float(best_x[0]), float(best_x[1]), float(best_x[2])
            Dks = D0 - (DS / 4.0) * eps
            xi = eps - mu_v
            E = np.clip(np.sqrt(Dks * Dks + xi * xi), 1e-12, None)
            f_E = 1.0 / (np.exp(np.clip(beta * E, -500.0, 500.0)) + 1.0)
            u2 = 0.5 * (1.0 + xi / E)
            v2 = 0.5 * (1.0 - xi / E)
            # Thermal occupation <c^dag c> = u^2 f(E) + v^2 (1 - f(E)) = 0.5*(1 - (xi/E)*tanh(beta E / 2))
            occ = u2 * f_E + v2 * (1.0 - f_E)
            th = np.tanh(np.clip(0.5 * beta * E, 0.0, 500.0))
            pair = (Dks / (2.0 * E)) * th
            bdg = {
                "Delta_ks": Dks,
                "E_ks": E,
                "u_ks": np.sqrt(np.clip(1.0 - occ, 0.0, 1.0)),
                "v_ks": np.sqrt(np.clip(occ, 0.0, 1.0)),
                "thermal_pair": pair,
                "KX": KX,
                "KY": KY,
                "epsilon_ks": eps,
                "sqrt_sin": ssin,
                "Delta0": D0,
                "DeltaS": DS,
                "mu": mu_v,
            }
            sc_flag = True
        else:
            best_x = np.array([0.0, 0.0, muN])
            xi = eps - muN
            E = np.clip(np.abs(xi), 1e-12, None)
            occ = 1.0 / (np.exp(np.clip(beta * xi, -500.0, 500.0)) + 1.0)
            bdg = {
                "Delta_ks": np.zeros_like(eps),
                "E_ks": E,
                "u_ks": np.sqrt(np.clip(1.0 - occ, 0.0, 1.0)),
                "v_ks": np.sqrt(np.clip(occ, 0.0, 1.0)),
                "thermal_pair": np.zeros_like(eps),
                "KX": KX,
                "KY": KY,
                "epsilon_ks": eps,
                "sqrt_sin": ssin,
                "Delta0": 0.0,
                "DeltaS": 0.0,
                "mu": float(muN),
            }
            sc_flag = False
        return {
            "sc": sc_flag,
            "x": best_x,
            "eGS": np.nan,
            "eN": np.nan,
            "muN": float(muN),
            "lam_cont": float(lam_c),
            "lam_grid": float(lam_g),
            "bdg": bdg,
            "eps": eps,
            "KX": KX,
            "KY": KY,
            "ssin": ssin,
        }


def _fast_rdm(NA: np.ndarray, NAB: np.ndarray, FAB: np.ndarray) -> tuple[np.ndarray, float]:
    NB = NA
    NBA = NAB.conj().T
    # rho[2a+b, 2a'+b'] = NB[b',b]*NA[a',a] - NBA[b',a]*NAB[a',b] + conj(FAB[a',b'])*FAB[a,b]
    t1 = np.einsum("db,ca->abcd", NB, NA)
    t2 = np.einsum("da,cb->abcd", NBA, NAB)
    f_vec = FAB.reshape(4)
    rho = (t1 - t2).reshape(4, 4) + np.outer(f_vec, f_vec.conj())
    rho = 0.5 * (rho + rho.conj().T)
    wt = float(np.trace(rho).real)
    return rho / wt, wt


def _k_corrs_from_bdg(bdg_d: dict, basis: str = "spin", zero_F: bool = False) -> tuple[np.ndarray, np.ndarray]:
    occ = np.abs(bdg_d["v_ks"]) ** 2
    n0, n1 = occ[..., 0], occ[..., 1]
    if zero_F:
        b0 = np.zeros_like(n0)
        b1 = np.zeros_like(n1)
    elif "thermal_pair" in bdg_d:
        pair = bdg_d["thermal_pair"]
        b0, b1 = pair[..., 0], pair[..., 1]
    else:
        pair = bdg_d["Delta_ks"] / (2.0 * bdg_d["E_ks"])
        b0, b1 = pair[..., 0], pair[..., 1]

    lam = bdg_d["sqrt_sin"]
    nondeg = bool(np.max(np.abs(bdg_d["epsilon_ks"][..., 0] - bdg_d["epsilon_ks"][..., 1])) > 1e-12)
    phase = hdm.helicity_phase(bdg_d)
    if (basis == "band" or nondeg) and not zero_F:
        mask = lam <= 1e-14
        if np.any(mask):
            b0 = np.where(mask, 0.0, b0)
            b1 = np.where(mask, 0.0, b1)

    shape = bdg_d["KX"].shape
    Nk_arr = np.zeros(shape + (2, 2), dtype=complex)
    Fk_arr = np.zeros(shape + (2, 2), dtype=complex)
    if basis == "band":
        Nk_arr[..., 0, 0] = n0
        Nk_arr[..., 1, 1] = n1
        if not zero_F:
            cph = np.conj(phase)
            Fk_arr[..., 0, 0] = cph * b0
            Fk_arr[..., 1, 1] = -cph * b1
    else:
        # Exact closed-form U* diag(n+,n-) U^T and U diag(e^{-ith} b+, -e^{-ith} b-) U_-^T:
        diag_n = 0.5 * (n0 + n1)
        off_n = 0.5 * (n0 - n1) * phase
        Nk_arr[..., 0, 0] = diag_n
        Nk_arr[..., 1, 1] = diag_n
        Nk_arr[..., 0, 1] = off_n
        Nk_arr[..., 1, 0] = np.conj(off_n)
        if not zero_F:
            sing = 0.5 * (b0 + b1)
            trip = 0.5 * (b0 - b1)
            Fk_arr[..., 0, 1] = -sing
            Fk_arr[..., 1, 0] = +sing
            Fk_arr[..., 0, 0] = np.conj(phase) * trip
            Fk_arr[..., 1, 1] = -phase * trip
    return Nk_arr, Fk_arr


def eval_normal_sc_normonly_multi(sol: dict, r_list: list[np.ndarray], basis: str = "spin") -> list[dict]:
    """Fast vectorized evaluation of N, normonly, and SC RDMs at multiple r vectors."""
    bdg_sc = sol["bdg"]
    eps = sol["eps"]
    muN = sol["muN"]
    if "thermal_pair" in bdg_sc:
        bdg_N = sol.get("bdg_N")
    else:
        xi_N = eps - muN
        E_N = np.clip(np.abs(xi_N), 1e-12, None)
        uN = np.where(xi_N > 0, 1.0, np.where(xi_N < 0, 0.0, np.sqrt(0.5)))
        vN = np.where(xi_N < 0, 1.0, np.where(xi_N > 0, 0.0, np.sqrt(0.5)))
        bdg_N = {
            "Delta_ks": np.zeros_like(eps), "E_ks": E_N, "u_ks": uN, "v_ks": vN,
            "KX": sol["KX"], "KY": sol["KY"], "epsilon_ks": eps, "sqrt_sin": sol["ssin"],
            "Delta0": 0.0, "DeltaS": 0.0, "mu": float(muN),
        }

    Nk_SC, Fk_SC = _k_corrs_from_bdg(bdg_sc, basis=basis, zero_F=False)
    Nk_N, _ = _k_corrs_from_bdg(bdg_N, basis=basis, zero_F=True) if bdg_N is not None else (Nk_SC, None)

    KX, KY = sol["KX"], sol["KY"]
    w = 1.0 / KX.size
    NA_SC = w * np.sum(Nk_SC, axis=(0, 1))
    NA_N = w * np.sum(Nk_N, axis=(0, 1))
    Z2 = np.zeros((2, 2), dtype=complex)

    out_list = []
    for r in r_list:
        r = np.asarray(r, dtype=float).reshape(2)
        ph = np.exp(1j * (KX * r[0] + KY * r[1]))
        NAB_SC = w * np.einsum("ij,ijab->ab", ph, Nk_SC)
        FAB_SC = w * np.einsum("ij,ijab->ab", ph.conj(), Fk_SC)
        NAB_N = w * np.einsum("ij,ijab->ab", ph, Nk_N)
        if np.array_equal(r, np.zeros(2)):
            FAB_SC = 0.5 * (FAB_SC - FAB_SC.T)

        rho_SC, w_SC = _fast_rdm(NA_SC, NAB_SC, FAB_SC)
        rho_NO, w_NO = _fast_rdm(NA_SC, NAB_SC, Z2)
        rho_N, w_N = _fast_rdm(NA_N, NAB_N, Z2)
        out_list.append({
            "N": {"rho": rho_N, "weight": w_N, "N_A": NA_N, "N_AB": NAB_N, "F_AB": Z2},
            "normonly": {"rho": rho_NO, "weight": w_NO, "N_A": NA_SC, "N_AB": NAB_SC, "F_AB": Z2},
            "SC": {"rho": rho_SC, "weight": w_SC, "N_A": NA_SC, "N_AB": NAB_SC, "F_AB": FAB_SC},
        })
    return out_list


def eval_normal_sc_normonly(sol: dict, r: np.ndarray, basis: str = "spin") -> dict:
    """Evaluate strictly Normal (Delta=0), Norm-Only (N_SC with F=0), and Full SC RDMs."""
    return eval_normal_sc_normonly_multi(sol, [r], basis=basis)[0]


# =============================================================================
# Section 2.1: Headline Reproduction, Nk Convergence, Finite-T Sensitivity
# =============================================================================

def audit_headline_and_convergence() -> dict:
    print("[Part 2] Auditing headline 0.841 -> 0.964, Nk convergence, and finite-T sensitivity...", flush=True)
    U, V_SO, n = 75.0, 0.5, 0.0040
    r100 = np.array([1.0, 0.0])

    nk_table = {}
    for Nk in (100, 101, 201, 401, 801, 1201):
        sol = solve_bdg_robust(U, n, V_SO, Nk, kBT=0.0)
        spin_res = eval_normal_sc_normonly(sol, r100, basis="spin")
        band_res = eval_normal_sc_normonly(sol, r100, basis="band")
        n_filled_k = int(np.sum(sol["eps"] < sol["muN"]))
        nk_table[str(Nk)] = {
            "Nk": Nk,
            "n_filled_kpts": n_filled_k,
            "sc": sol["sc"],
            "D0": float(sol["bdg"]["Delta0"]),
            "DS": float(sol["bdg"]["DeltaS"]),
            "mu": float(sol["bdg"]["mu"]),
            "muN": float(sol["muN"]),
            "E_min": float(sol["eps"].min()),
            "E_F": float(sol["muN"] - sol["eps"].min()),
            "spin_N": full_metrics_from_rho(spin_res["N"]["rho"], spin_res["N"]["weight"]),
            "spin_normonly": full_metrics_from_rho(spin_res["normonly"]["rho"], spin_res["normonly"]["weight"]),
            "spin_SC": full_metrics_from_rho(spin_res["SC"]["rho"], spin_res["SC"]["weight"]),
            "band_N": full_metrics_from_rho(band_res["N"]["rho"], band_res["N"]["weight"]),
            "band_SC": full_metrics_from_rho(band_res["SC"]["rho"], band_res["SC"]["weight"]),
        }

    # Finite-temperature study at Nk=601
    Nk_T = 601
    temp_table = []
    prev_T = None
    for kBT in (0.0, 1e-4, 5e-4, 1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 6e-2):
        sol = solve_bdg_robust(U, n, V_SO, Nk_T, kBT=kBT, prev=prev_T)
        if sol["sc"]:
            prev_T = sol["x"]
        else:
            prev_T = None
        if kBT > 0.0:
            beta = 1.0 / kBT
            xi_N = sol["eps"] - sol["muN"]
            occ_N = 1.0 / (np.exp(np.clip(beta * xi_N, -500.0, 500.0)) + 1.0)
            sol["bdg_N"] = {
                "Delta_ks": np.zeros_like(sol["eps"]),
                "E_ks": np.clip(np.abs(xi_N), 1e-12, None),
                "u_ks": np.sqrt(np.clip(1.0 - occ_N, 0.0, 1.0)),
                "v_ks": np.sqrt(np.clip(occ_N, 0.0, 1.0)),
                "thermal_pair": np.zeros_like(sol["eps"]),
                "KX": sol["KX"],
                "KY": sol["KY"],
                "epsilon_ks": sol["eps"],
                "sqrt_sin": sol["ssin"],
                "Delta0": 0.0,
                "DeltaS": 0.0,
                "mu": float(sol["muN"]),
            }
        sp = eval_normal_sc_normonly(sol, r100, basis="spin")
        temp_table.append({
            "kBT": float(kBT),
            "sc": sol["sc"],
            "D0": float(sol["bdg"]["Delta0"]),
            "DS": float(sol["bdg"]["DeltaS"]),
            "mu": float(sol["bdg"]["mu"]),
            "muN": float(sol["muN"]),
            "C_N": float(hdm.concurrence(sp["N"]["rho"])),
            "C_normonly": float(hdm.concurrence(sp["normonly"]["rho"])),
            "C_SC": float(hdm.concurrence(sp["SC"]["rho"])),
            "P_AB_N": float(sp["N"]["weight"]),
            "P_AB_SC": float(sp["SC"]["weight"]),
        })

    # Exact Tc via bisection of linear instability or gap onset at Nk=601
    sk, ssin, eps, _, _, _ = fs.make_grid(Nk_T, t=T_HOP, Vso=V_SO, periodic=True)
    kern = fs.kernel_array(sk, ssin, U, DT, V_SO)
    N2 = float(Nk_T * Nk_T)

    def max_eig_T(kBT):
        beta = 1.0 / kBT
        muN = float(brentq(lambda m: float(np.sum(1.0 / (np.exp(np.clip(beta * (eps - m), -500.0, 500.0)) + 1.0)) / N2) - n,
                           eps.min() - 20.0 * kBT - 2.0, eps.max() + 20.0 * kBT + 2.0, xtol=1e-12))
        xi = eps - muN
        E = np.clip(np.abs(xi), 1e-12, None)
        thE = np.tanh(np.clip(0.5 * beta * E, 0.0, 500.0)) / E
        M = np.array([
            [-np.sum(kern * thE) / (4.0 * N2), np.sum(kern * eps * thE) / (4.0 * N2 * 4.0)],
            [-2.0 * DT * np.sum(thE) / N2, 2.0 * DT * np.sum(eps * thE) / (N2 * 4.0)],
        ])
        return float(np.max(np.linalg.eigvals(M).real)) - 1.0

    lo_T, hi_T = 0.001, 0.25
    while max_eig_T(lo_T) < 0 and lo_T > 1e-6:
        lo_T *= 0.2
    while max_eig_T(hi_T) > 0 and hi_T < 5.0:
        hi_T *= 2.0
    Tc = float(brentq(max_eig_T, lo_T, hi_T, xtol=1e-7)) if (max_eig_T(lo_T) > 0 and max_eig_T(hi_T) < 0) else 0.0
    return {"Nk_convergence": nk_table, "finite_T": temp_table, "Tc_linear_Nk601": Tc}


# =============================================================================
# Section 2.2-2.3: Decomposition, n -> 0+ Limit, P_AB, Bell-CHSH, BCS-BEC
# =============================================================================

def audit_low_density_profile_and_bcs_bec() -> dict:
    print("[Part 2] Computing ultra-low-density profile, Bell-CHSH, P_AB, and BCS-BEC diagnostics...", flush=True)
    U, V_SO = 75.0, 0.5
    Nk = 801
    r100 = np.array([1.0, 0.0])
    ns = [0.0005, 0.001, 0.002, 0.004, 0.007, 0.01, 0.02, 0.04, 0.07, 0.10,
          0.14, 0.18, 0.20, 0.215, 0.225, 0.25, 0.30]

    sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk, t=T_HOP, Vso=V_SO, periodic=True)
    N2 = float(Nk * Nk)
    E_min = float(eps.min())  # -4 sqrt(1 + V_SO^2 / 2) = -4.24264069
    # Distance matrix on periodic Nk x Nk lattice for Cooper pair RMS size xi_pair
    coords = np.fft.fftfreq(Nk, d=1.0 / Nk)
    CX, CY = np.meshgrid(coords, coords, indexing="ij")
    R2 = CX ** 2 + CY ** 2

    rows = []
    prev = None
    headline_detail = {}

    for n in ns:
        sol = solve_bdg_robust(U, n, V_SO, Nk, prev=prev)
        if sol["sc"]:
            prev = sol["x"]
        else:
            prev = None
        bdg = sol["bdg"]
        sp = eval_normal_sc_normonly(sol, r100, basis="spin")
        bd = eval_normal_sc_normonly(sol, r100, basis="band")

        # BCS-BEC & Cooper-pair diagnostics
        E_F = float(sol["muN"] - E_min)
        mu_rel = float(bdg["mu"] - E_min)
        # Anomalous pair wavefunction phi_s(k) = D_ks / (2 E_ks) -> pair density sum |phi|^2 / n
        uv = bdg["Delta_ks"] / (2.0 * bdg["E_ks"])
        # Condensate fraction n_pair / n = (2 / (n N^2)) sum_{k,s} |u_ks v_ks|^2 (Leggett / Yang ODLRO)
        pair_weight = float(np.sum(uv ** 2) / N2)
        cond_frac = float(2.0 * pair_weight / n) if sol["sc"] else 0.0

        # Cooper pair RMS radius in real space for s=+1 branch (dominant lower helicity band)
        if sol["sc"] and np.max(np.abs(uv[..., 0])) > 1e-12:
            # Note: full spin-pair wavefunction in real space is F_spin(R)
            _, F_spin_k = hdm.momentum_correlators(bdg, basis="spin")
            F_R = np.fft.ifft2(F_spin_k, axes=(0, 1))
            prob_pair = np.sum(np.abs(F_R) ** 2, axis=(-2, -1))
            prob_pair /= np.sum(prob_pair)
            xi_pair = float(np.sqrt(np.sum(R2 * prob_pair)))
            # Gap on the lower-band Fermi surface contour (minimum |eps_0 - mu|):
            fs_mask = np.abs(eps[..., 0] - bdg["mu"]) < 0.05
            gap_fs = float(np.mean(np.abs(bdg["Delta_ks"][..., 0][fs_mask]))) if np.any(fs_mask) else float(np.min(bdg["E_ks"][..., 0]))
        else:
            xi_pair = np.nan
            gap_fs = 0.0

        d_ee = float(1.0 / np.sqrt(n))
        m_N = full_metrics_from_rho(sp["N"]["rho"], sp["N"]["weight"])
        m_NO = full_metrics_from_rho(sp["normonly"]["rho"], sp["normonly"]["weight"])
        m_SC = full_metrics_from_rho(sp["SC"]["rho"], sp["SC"]["weight"])

        # Unconditional 2-site particle-number sector weights P00, P01, P10, P11 (=P_AB)
        # Using Wick's theorem on 2 sites A, B (4 spin-orbital modes, total density n per site):
        # <n_A> = n, <n_B> = n, <n_A n_B> = sum_{a,b} <b_b^dag a_a^dag a_a b_b> = P_AB (=w)
        # Wait: <n_A n_B> = <n_A^{(1)} n_B^{(1)}> + higher? Wait: on 1 site with 2 spin modes,
        # n_site = n_up + n_dn in {0, 1, 2}!
        # Exact single-site probabilities: p2_site = <n_{i,up} n_{i,dn}>, p1_site = n - 2 p2, p0 = 1 - n + p2.
        NA_mat = sp["SC"]["N_A"]
        FAB_mat = sp["SC"]["F_AB"]
        NAB_mat = sp["SC"]["N_AB"]
        F_loc = hdm.position_correlators(bdg, np.zeros(2), basis="spin")["F_AB"]
        p2_site = float(np.real(NA_mat[0, 0] * NA_mat[1, 1] - abs(NA_mat[0, 1]) ** 2 + abs(F_loc[0, 1]) ** 2))
        p1_site = float(max(0.0, n - 2.0 * p2_site))
        p0_site = float(max(0.0, 1.0 - n + p2_site))
        # Exact <n_A n_B> = w (= Tr(rho_unnorm)):
        nA_nB = float(sp["SC"]["weight"])
        norm_F2 = float(np.sum(np.abs(FAB_mat) ** 2))
        norm_N2 = float(np.real(np.trace(NA_mat) ** 2 - np.trace(NAB_mat.conj().T @ NAB_mat)))

        rec = {
            "n": float(n),
            "sc": sol["sc"],
            "D0": float(bdg["Delta0"]),
            "DS": float(bdg["DeltaS"]),
            "mu": float(bdg["mu"]),
            "muN": float(sol["muN"]),
            "E_F": E_F,
            "mu_minus_Emin": mu_rel,
            "mu_over_EF": float(mu_rel / E_F) if E_F > 1e-12 else np.nan,
            "gap_FS": gap_fs,
            "gap_over_EF": float(gap_fs / E_F) if E_F > 1e-12 else np.nan,
            "lam_cont": float(sol["lam_cont"]),
            "cond_frac": cond_frac,
            "xi_pair_a": xi_pair,
            "d_ee_a": d_ee,
            "xi_over_d_ee": float(xi_pair / d_ee) if np.isfinite(xi_pair) else np.nan,
            "eN": float(sol["eN"]),
            "eGS": float(sol["eGS"]),
            "E_cond": float(sol["eN"] - sol["eGS"]),
            "C_N": m_N["C"],
            "C_normonly": m_NO["C"],
            "C_SC": m_SC["C"],
            "Delta_C": float(m_SC["C"] - m_N["C"]),
            "C_band_N": float(hdm.concurrence(bd["N"]["rho"])),
            "C_band_SC": float(hdm.concurrence(bd["SC"]["rho"])),
            "P_AB_N": m_N["P_AB"],
            "P_AB_normonly": m_NO["P_AB"],
            "P_AB_SC": m_SC["P_AB"],
            "weight_normal_part": norm_N2,
            "weight_pair_F2_part": norm_F2,
            "F2_over_N2_ratio": float(norm_F2 / max(norm_N2, 1e-18)),
            "p0_site": p0_site,
            "p1_site": p1_site,
            "p2_site": p2_site,
            "F_sing_N": m_N["F_sing"],
            "F_sing_SC": m_SC["F_sing"],
            "F_opt_N": m_N["F_opt"],
            "F_opt_SC": m_SC["F_opt"],
            "S_CHSH_N": m_N["S_CHSH"],
            "S_CHSH_SC": m_SC["S_CHSH"],
            "chi_N": m_N["chi_bits"],
            "chi_SC": m_SC["chi_bits"],
        }
        rows.append(rec)

        if abs(n - 0.004) < 1e-9:
            # Save detailed 4x4 matrices in computational and Bell singlet/triplet bases
            singlet = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2)
            t0 = np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2)
            tp = np.array([1, 0, 0, 0], dtype=complex)
            tm = np.array([0, 0, 0, 1], dtype=complex)
            U_bell = np.column_stack([singlet, t0, tp, tm])
            headline_detail = {
                "correlators_N": {k: np.round(v, 8).tolist() for k, v in
                                  [("NA_real", sp["N"]["N_A"].real), ("NAB_real", sp["N"]["N_AB"].real),
                                   ("NAB_imag", sp["N"]["N_AB"].imag)]},
                "correlators_SC": {k: np.round(v, 8).tolist() for k, v in
                                   [("NA_real", sp["SC"]["N_A"].real), ("NAB_real", sp["SC"]["N_AB"].real),
                                    ("NAB_imag", sp["SC"]["N_AB"].imag), ("FAB_real", sp["SC"]["F_AB"].real),
                                    ("FAB_imag", sp["SC"]["F_AB"].imag)]},
                "rho_N_real": np.round(sp["N"]["rho"].real, 6).tolist(),
                "rho_N_imag": np.round(sp["N"]["rho"].imag, 6).tolist(),
                "rho_normonly_real": np.round(sp["normonly"]["rho"].real, 6).tolist(),
                "rho_SC_real": np.round(sp["SC"]["rho"].real, 6).tolist(),
                "rho_SC_imag": np.round(sp["SC"]["rho"].imag, 6).tolist(),
                "bell_basis_diag_N": np.round(np.diag(U_bell.conj().T @ sp["N"]["rho"] @ U_bell).real, 6).tolist(),
                "bell_basis_diag_normonly": np.round(np.diag(U_bell.conj().T @ sp["normonly"]["rho"] @ U_bell).real, 6).tolist(),
                "bell_basis_diag_SC": np.round(np.diag(U_bell.conj().T @ sp["SC"]["rho"] @ U_bell).real, 6).tolist(),
            }

    # Exact analytical n -> 0+ limit of C_N(r, V_SO) from the 4 degenerate Rashba minima (+-kd, +-kd)
    kd = float(np.arctan(V_SO / (np.sqrt(2.0) * T_HOP)))
    # At the 4 minima (+-kd, +-kd), lambda = sqrt(2)*sin(kd), spinor angle gives:
    # sum_{4 minima} (1/4) e^{i k.r} * (1/2)[I - (sin ky sx - sin kx sy)/lam]
    # Check for r=(1,0)a: (1/4) sum e^{i s_x kd} * (I - (-s_x sin kd sy)/sqrt(2)/sin kd? wait):
    # Let's compute exact 4-point average directly and analytically:
    #   4 minima: (sx*kd, sy*kd) with sx, sy in {+1, -1}:
    #   N_k = (n/2) * (1/2) [ I + (sin ky sx - sin kx sy) / lam ]? Wait: check sign from U_k* diag(1,0) U_k^T:
    #   At k, N_spin = 1/2 [[1, e^{-ith}], [e^{ith}, 1]] = 1/2 (I + cos th sx + sin th sy) where e^{ith}=(sin ky - i sin kx)/lam
    #   At r=(1,0): avg e^{i kx} = cos kd; avg e^{i kx} * sin kx / lam = i sin kd * sin kd / (sqrt(2) sin kd) = i sin kd / sqrt(2)
    #   So N_AB / (n/2) = cos(kd) * I - (sin(kd)/sqrt(2)) * i sy? Wait: let's evaluate BOTH the exact 4-minima formula and check against n=0.0005!
    c_analytical_r100 = {}
    for Vv in (0.0, 0.25, 0.5, 1.0):
        kdv = float(np.arctan(Vv / (np.sqrt(2.0) * T_HOP)))
        # Exact analytical 4-minima N_AB / (n/2) for r=(rx, ry):
        # At (sx*kdv, sy*kdv): e^{i th} = (sy - i sx)/sqrt(2) (for Vv>0!)
        # Actually for Vv=0, kdv=0 => N_AB/(n/2) = I, C_N = 1!
        NA_4 = 0.5 * np.eye(2, dtype=complex)
        NAB_4 = np.zeros((2, 2), dtype=complex)
        if Vv == 0.0:
            NAB_4 = 0.5 * np.eye(2, dtype=complex)
        else:
            for sxx in (1.0, -1.0):
                for syy in (1.0, -1.0):
                    ephi = (syy - 1j * sxx) / np.sqrt(2.0)
                    Nk4 = 0.5 * np.array([[1.0, np.conj(ephi)], [ephi, 1.0]], dtype=complex)
                    NAB_4 += 0.25 * np.exp(1j * sxx * kdv) * Nk4
        corr4 = {"N_A": NA_4, "N_B": NA_4, "N_AB": NAB_4, "N_BA": NAB_4.conj().T,
                 "F_AB": np.zeros((2, 2), dtype=complex), "F_BA": np.zeros((2, 2), dtype=complex)}
        rho4, _ = hdm.conditional_two_qubit_density(corr4)
        c_analytical_r100[str(Vv)] = {
            "kd_rad": kdv,
            "E_min": float(-4.0 * np.sqrt(T_HOP ** 2 + 0.5 * Vv ** 2)),
            "C_N_n0_exact": float(hdm.concurrence(rho4)),
        }

    # Exact 2-body vacuum bound-state check at n = 0 (mu <= E_min)
    # In the empty lattice, a 2-body singlet/Rashba pair bound state exists at energy E_2b = 2 * mu_b < 2 * E_min
    # iff the 2x2 Thouless/Lippmann-Schwinger kernel M(mu_b) has eigenvalue == 1 for some mu_b < E_min!
    sk_b, ssin_b, eps_b, _, _, _ = fs.make_grid(401, t=T_HOP, Vso=V_SO, periodic=True)
    kern_b = fs.kernel_array(sk_b, ssin_b, U, DT, V_SO)
    N2_b = float(401 * 401)
    E_min_b = float(eps_b.min())
    vac_bound_check = {}
    for U_chk in (10.0, 30.0, 50.0, 75.0, 90.0, 115.0):
        kern_u = fs.kernel_array(sk_b, ssin_b, U_chk, DT, V_SO)
        lam_vac, lam_grid_vac, _ = fs.lambda_exact_and_matrix(eps_b, kern_u, 401, DT, E_min_b - 1e-6, U_chk)
        # Check eigenvalue at mu = E_min - 1e-4:
        U_eff_vac = float(U_chk - 4.0 * DT * E_min_b)
        has_bound = bool(lam_grid_vac > 1.0)
        if has_bound:
            def eig_m1(m):
                _, lg, _ = fs.lambda_exact_and_matrix(eps_b, kern_u, 401, DT, m, U_chk)
                return lg - 1.0
            mu_2b = float(brentq(eig_m1, E_min_b - 20.0, E_min_b - 1e-7, xtol=1e-8))
            E_bind = float(2.0 * (E_min_b - mu_2b))
        else:
            mu_2b = np.nan
            E_bind = 0.0
        vac_bound_check[str(U_chk)] = {
            "U_eff_at_Emin": U_eff_vac,
            "lam_vac_at_Emin": float(lam_grid_vac),
            "has_2body_vacuum_bound_state": has_bound,
            "E_bind_2body": E_bind,
        }

    return {
        "profile_rows": rows,
        "headline_n0004_detail": headline_detail,
        "analytical_n0_CN_r100": c_analytical_r100,
        "vacuum_2body_bound_state": vac_bound_check,
    }


# =============================================================================
# Section 2.4: Non-Markovian Decoherence Persistence at n=0.004
# =============================================================================

def audit_non_markovian_persistence() -> dict:
    print("[Part 2] Checking non-Markovian decoherence persistence for n=0.004 Normal vs SC...", flush=True)
    sol = solve_bdg_robust(75.0, 0.004, 0.5, 601)
    sp = eval_normal_sc_normonly(sol, np.array([1.0, 0.0]), basis="spin")
    t_grid = np.linspace(0.0, 25.0, 126)

    channels = [
        ("AD_nonmarkovian", {"kind": "amp", "bath": "independent", "gammaA": 1.5, "GammaA": 0.1, "gammaB": 1.5, "GammaB": 0.1}),
        ("OU_dephasing_indep", {"kind": "dephasing", "bath": "independent", "gammaA": 0.2, "GammaA": 0.1, "gammaB": 0.2, "GammaB": 0.1}),
        ("OU_dephasing_common", {"kind": "dephasing", "bath": "common", "gammaA": 0.2, "GammaA": 0.1, "gammaB": 0.2, "GammaB": 0.1}),
    ]
    out = {"t_grid": t_grid.tolist(), "channels": {}}
    for cname, kw in channels:
        out["channels"][cname] = {}
        for sname in ("N", "normonly", "SC"):
            rho0 = sp[sname]["rho"]
            Cs, Fopts, S_chsh = [], [], []
            for tt in t_grid:
                rt = evo.evolve_rho(rho0, float(tt), **kw)
                Cs.append(float(hdm.concurrence(rt)))
                Fopts.append(float(tel.optimized_teleportation_fidelity(rt)))
                S_chsh.append(horodecki_bell_chsh(rt))
            # Find time where F_opt > 2/3 and time of first ESD (if any) and revival peak
            Cs_arr = np.array(Cs)
            F_arr = np.array(Fopts)
            quantum_adv_frac = float(np.mean(F_arr > 2.0 / 3.0))
            t_below_23 = next((float(t_grid[i]) for i in range(len(t_grid)) if F_arr[i] <= 2.0 / 3.0), float(t_grid[-1]))
            bell_viol_t = next((float(t_grid[i]) for i in range(len(t_grid)) if S_chsh[i] <= 2.0), float(t_grid[-1])) if S_chsh[0] > 2.0 else 0.0
            out["channels"][cname][sname] = {
                "C_t": Cs,
                "F_opt_t": Fopts,
                "S_CHSH_t": S_chsh,
                "C_0": float(Cs[0]),
                "C_min": float(np.min(Cs_arr)),
                "t_first_below_classical_F23": t_below_23,
                "t_first_below_Bell_2": bell_viol_t,
                "frac_time_quantum_tel": quantum_adv_frac,
                "revival_count_C": int(np.sum((Cs_arr[1:-1] > Cs_arr[:-2]) & (Cs_arr[1:-1] > Cs_arr[2:]))),
            }
    return out


# =============================================================================
# Section 2.5: (n, U/t, V_SO/t, r/a) Phase Diagrams & Full-Filling Dome Test
# =============================================================================

def audit_phase_diagrams_and_dome() -> dict:
    print("[Part 2] Mapping (n, U), (n, V_SO), r/a dependence, and full-filling dome test...", flush=True)
    Nk = 401
    r100 = np.array([1.0, 0.0])
    r110 = np.array([1.0, 1.0])
    r200 = np.array([2.0, 0.0])

    # 1) (n, U) map at V_SO = 0.5
    Us = [30.0, 50.0, 75.0, 90.0, 115.0]
    ns_grid = [0.004, 0.01, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.35, 0.45, 0.60]
    grid_rows = []
    for U in Us:
        prev = None
        for n in ns_grid:
            sol = solve_bdg_robust(U, n, 0.5, Nk, prev=prev)
            if sol["sc"]:
                prev = sol["x"]
            else:
                prev = None
            sp100, sp110, sp200 = eval_normal_sc_normonly_multi(sol, [r100, r110, r200], basis="spin")
            grid_rows.append({
                "U": float(U),
                "V_SO": 0.5,
                "n": float(n),
                "sc": sol["sc"],
                "D0": float(sol["bdg"]["Delta0"]),
                "DS": float(sol["bdg"]["DeltaS"]),
                "mu": float(sol["bdg"]["mu"]),
                "E_cond": float(sol["eN"] - sol["eGS"]),
                "C_N_100": float(hdm.concurrence(sp100["N"]["rho"])),
                "C_SC_100": float(hdm.concurrence(sp100["SC"]["rho"])),
                "Delta_C_100": float(hdm.concurrence(sp100["SC"]["rho"]) - hdm.concurrence(sp100["N"]["rho"])),
                "C_N_110": float(hdm.concurrence(sp110["N"]["rho"])),
                "C_SC_110": float(hdm.concurrence(sp110["SC"]["rho"])),
                "C_N_200": float(hdm.concurrence(sp200["N"]["rho"])),
                "C_SC_200": float(hdm.concurrence(sp200["SC"]["rho"])),
                "P_AB_SC_100": float(sp100["SC"]["weight"]),
                "F_opt_SC_100": float(tel.optimized_teleportation_fidelity(sp100["SC"]["rho"])),
            })

    # 2) (n, V_SO) map at U = 75
    vso_map = {}
    for V in (0.0, 0.25, 0.5, 1.0):
        prev = None
        vrows = []
        for n in [0.004, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35]:
            sol = solve_bdg_robust(75.0, n, V, Nk, prev=prev)
            if sol["sc"]:
                prev = sol["x"]
            else:
                prev = None
            sp = eval_normal_sc_normonly(sol, r100, basis="spin")
            vrows.append({
                "n": float(n),
                "sc": sol["sc"],
                "D0": float(sol["bdg"]["Delta0"]),
                "DS": float(sol["bdg"]["DeltaS"]),
                "C_N_100": float(hdm.concurrence(sp["N"]["rho"])),
                "C_SC_100": float(hdm.concurrence(sp["SC"]["rho"])),
                "Delta_C_100": float(hdm.concurrence(sp["SC"]["rho"]) - hdm.concurrence(sp["N"]["rho"])),
            })
        vso_map[str(V)] = vrows

    # 3) Full filling dome test at U=75, V_SO=0.5, n in [0.004, 1.98]
    ns_full = np.concatenate([
        np.array([0.004, 0.02, 0.05, 0.10, 0.15, 0.20, 0.22, 0.25]),
        np.round(np.arange(0.30, 1.981, 0.05), 4),
    ])
    dome_rows = []
    prev = None
    for n in ns_full:
        sol = solve_bdg_robust(75.0, float(n), 0.5, Nk, prev=prev)
        if sol["sc"]:
            prev = sol["x"]
        else:
            prev = None
        sp100, sp025 = eval_normal_sc_normonly_multi(sol, [r100, np.array([0.25, 0.0])], basis="spin")
        bdg = sol["bdg"]
        gap_rms = float(np.sqrt(np.mean(bdg["Delta_ks"] ** 2))) if sol["sc"] else 0.0
        dome_rows.append({
            "n": float(n),
            "sc": sol["sc"],
            "D0": float(bdg["Delta0"]),
            "DS": float(bdg["DeltaS"]),
            "gap_rms": gap_rms,
            "E_cond": float(sol["eN"] - sol["eGS"]),
            "C_N_100": float(hdm.concurrence(sp100["N"]["rho"])),
            "C_SC_100": float(hdm.concurrence(sp100["SC"]["rho"])),
            "Delta_C_100": float(hdm.concurrence(sp100["SC"]["rho"]) - hdm.concurrence(sp100["N"]["rho"])),
            "C_N_025": float(hdm.concurrence(sp025["N"]["rho"])),
            "C_SC_025": float(hdm.concurrence(sp025["SC"]["rho"])),
            "Delta_C_025": float(hdm.concurrence(sp025["SC"]["rho"]) - hdm.concurrence(sp025["N"]["rho"])),
        })

    return {"U_n_grid": grid_rows, "VSO_n_map": vso_map, "full_filling_dome": dome_rows}


def main() -> int:
    t0 = time.time()
    os.makedirs(os.path.join(HERE, "data", "csv"), exist_ok=True)

    conv_res = audit_headline_and_convergence()
    prof_res = audit_low_density_profile_and_bcs_bec()
    nm_res = audit_non_markovian_persistence()
    phase_res = audit_phase_diagrams_and_dome()

    # Save CSVs
    for fname, rows in [
        ("part2_low_density_profile.csv", prof_res["profile_rows"]),
        ("part2_phase_grid_U_n.csv", phase_res["U_n_grid"]),
        ("part2_full_filling_dome.csv", phase_res["full_filling_dome"]),
    ]:
        if rows:
            with open(os.path.join(HERE, "data", "csv", fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    payload = {
        "meta": {"elapsed_sec": round(time.time() - t0, 2)},
        "headline_and_convergence": conv_res,
        "low_density_and_bcs_bec": prof_res,
        "non_markovian_persistence": nm_res,
        "phase_diagrams_and_dome": phase_res,
    }
    out_json = os.path.join(HERE, "data", "part2_low_density_sc_audit.json")
    with open(out_json, "w") as f:
        json.dump(payload, f)
    print(f"[Part 2] Saved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
