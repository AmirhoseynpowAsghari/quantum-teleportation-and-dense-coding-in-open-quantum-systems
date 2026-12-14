"""Part 3 Audit: Non-Lattice Separation r = (0.25, 0)a Artifact, Mode Overlap,
BZ Periodicity Breaking, Unentangled Product Counterexamples, Orthogonalization Fixes,
r = 0 Critique, and Full Recalculation at Physical Lattice Vectors.

Generates:
  research/data/part3_fractional_vs_lattice_audit.json
  research/data/csv/part3_r_overlap_scan.csv
  research/data/csv/part3_physical_lattice_sites.csv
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

import evolution as evo
import fast_solver as fs
import helicity_density_matrix as hdm
import teleportation as tel

DT = 4.5
T_HOP = 1.0


def solve_bdg_clean(U: float, n: float, V_SO: float, Nk: int, prev=None) -> dict:
    sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk, t=T_HOP, Vso=V_SO, periodic=True)
    kern = fs.kernel_array(sk, ssin, U, DT, V_SO)
    nrm = fs.normal_state(eps, n)
    muN = nrm["mu"]
    lam_c, lam_g, eigv = fs.lambda_exact_and_matrix(eps, kern, Nk, DT, muN, U)

    seeds = []
    if prev is not None:
        seeds.append(np.asarray(prev, float))
    seeds.extend([np.array([a * eigv[0], a * eigv[1], muN], float) for a in (1.5, 0.5, 0.15, 0.03)])
    seeds.extend([
        np.array([0.25, 1.78, muN], float),
        np.array([-0.30, 3.23, muN], float),
    ])

    nt = []
    if lam_c > 0.985 or prev is not None:
        run_seeds = seeds if lam_c > 0.985 else seeds[:1]
        for x0 in run_seeds:
            cand, r, ier = fs.solve_one(eps, kern, Nk, DT, n, x0, xtol=1.49e-11, use_jac=True, maxfev=140)
            if cand is not None:
                c = fs._canon(cand)
                if max(abs(c[0]), abs(c[1])) > 1e-6 and r < 1e-10:
                    nt.append(c)
                    break
                if max(abs(c[0]), abs(c[1])) > 1e-5 and r < 3e-4:
                    nt.append(c)
    if nt:
        best_e, best_x = min([(fs.sc_energy(s, eps, Nk, n)[0], s) for s in nt], key=lambda t: t[0])
        if best_e < nrm["e"] - 1e-11:
            return {"sc": True, "x": best_x, "muN": float(muN), "eps": eps, "KX": KX, "KY": KY, "ssin": ssin,
                    "bdg": fs.bdg_dict(best_x, eps, KX, KY, ssin)}
    xi = eps - muN
    E = np.clip(np.abs(xi), 1e-12, None)
    u = np.where(xi > 0, 1.0, np.where(xi < 0, 0.0, np.sqrt(0.5)))
    v = np.where(xi < 0, 1.0, np.where(xi > 0, 0.0, np.sqrt(0.5)))
    return {
        "sc": False, "x": np.array([0.0, 0.0, muN]), "muN": float(muN),
        "eps": eps, "KX": KX, "KY": KY, "ssin": ssin,
        "bdg": {"Delta_ks": np.zeros_like(eps), "E_ks": E, "u_ks": u, "v_ks": v,
                "KX": KX, "KY": KY, "epsilon_ks": eps, "sqrt_sin": ssin,
                "Delta0": 0.0, "DeltaS": 0.0, "mu": float(muN)},
    }


def _fast_rdm(NA: np.ndarray, NB: np.ndarray, NAB: np.ndarray, FAB: np.ndarray) -> tuple[np.ndarray, float]:
    NBA = NAB.conj().T
    t1 = np.einsum("db,ca->abcd", NB, NA)
    t2 = np.einsum("da,cb->abcd", NBA, NAB)
    f_vec = FAB.reshape(4)
    rho = (t1 - t2).reshape(4, 4) + np.outer(f_vec, f_vec.conj())
    rho = 0.5 * (rho + rho.conj().T)
    wt = float(np.trace(rho).real)
    return rho / wt, wt


def horodecki_bell(rho: np.ndarray) -> float:
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    T = np.array([[np.real(np.trace(rho @ np.kron(paulis[i], paulis[j]))) for j in range(3)] for i in range(3)])
    ev = np.sort(np.linalg.eigvalsh(T.T @ T))[::-1]
    return float(2.0 * np.sqrt(max(0.0, ev[0] + ev[1])))


# =============================================================================
# Section 3.1: Mode Anticommutator, Wannier Expansion, BZ Periodicity Breaking
# =============================================================================

def audit_overlap_and_bz_breaking() -> dict:
    print("[Part 3] Computing mode anticommutator, Wannier expansion, and BZ periodicity breaking...", flush=True)
    # 1) Exact anticommutator {d_{A,s}, d_{B,s'}^dag} across Nk grids at r = (0.25, 0)a
    r025 = np.array([0.25, 0.0])
    s_analytic = float(np.sinc(0.25) * np.sinc(0.0))  # numpy.sinc(x) = sin(pi x)/(pi x)!
    anticomm_by_nk = {}
    for Nk in (100, 101, 201, 401, 801):
        kx = np.linspace(-np.pi, np.pi, Nk, endpoint=False)
        KX, KY = np.meshgrid(kx, kx)
        # Note d_A = (1/N) sum_k c_k, d_B = (1/N) sum_k e^{i k.r} c_k
        # => {d_A, d_B^dag} = (1/N^2) sum_k e^{-i k.r}
        S_num = complex(np.mean(np.exp(-1j * (KX * r025[0] + KY * r025[1]))))
        anticomm_by_nk[str(Nk)] = {
            "S_real": float(S_num.real),
            "S_imag": float(S_num.imag),
            "S_abs": float(abs(S_num)),
            "S_abs_sq": float(abs(S_num) ** 2),
            "err_vs_sinc": float(abs(abs(S_num) - s_analytic)),
        }

    # Real-space Wannier weights w(Rx) = sinc(0.25 - Rx) for d_{r=(0.25,0)} = sum_Rx w(Rx) c_{Rx, 0}
    rx_sites = list(range(-4, 5))
    wannier_weights = {
        str(rx): {"w": float(np.sinc(0.25 - rx)), "prob": float(np.sinc(0.25 - rx) ** 2)}
        for rx in rx_sites
    }

    # 2) BZ Periodicity Breaking test at U=75, V_SO=0.5, n=1.875 and n=0.004, Nk=401
    Nk = 401
    bz_shifts = [
        ("BZ_symm_-pi_pi", -np.pi, -np.pi),
        ("BZ_pos_0_2pi", 0.0, 0.0),
        ("BZ_half_-pi2_3pi2", -0.5 * np.pi, -0.5 * np.pi),
        ("BZ_asym_-pi3_5pi3", -np.pi / 3.0, -np.pi / 4.0),
    ]
    bz_results = {}
    for label, U, n in [("U75_n1.875", 75.0, 1.875), ("U75_n0.004", 75.0, 0.004)]:
        sol_base = solve_bdg_clean(U, n, 0.5, Nk)
        bdg_b = sol_base["bdg"]
        Ns_base, Fs_base = hdm.momentum_correlators(bdg_b, basis="spin")
        bz_results[label] = {}
        for bz_name, kx0, ky0 in bz_shifts:
            # Shift KX, KY to [kx0, kx0 + 2pi) while preserving periodic physical correlators N(k), F(k):
            kx_sh = np.linspace(kx0, kx0 + 2.0 * np.pi, Nk, endpoint=False)
            ky_sh = np.linspace(ky0, ky0 + 2.0 * np.pi, Nk, endpoint=False)
            KXs, KYs = np.meshgrid(kx_sh, ky_sh)
            # Re-evaluate bdg_dict and N_spin, F_spin on shifted BZ (all physical k-correlators are 2pi-periodic!)
            ss_sh = np.sqrt(np.sin(KXs) ** 2 + np.sin(KYs) ** 2)
            eps_sh = np.empty((Nk, Nk, 2))
            cos_sh = np.cos(KXs) + np.cos(KYs)
            eps_sh[..., 0] = -2.0 * T_HOP * cos_sh - 2.0 * 0.5 * ss_sh
            eps_sh[..., 1] = -2.0 * T_HOP * cos_sh + 2.0 * 0.5 * ss_sh
            bdg_sh = fs.bdg_dict(sol_base["x"], eps_sh, KXs, KYs, ss_sh)
            if not sol_base["sc"]:
                xi_s = eps_sh - sol_base["muN"]
                bdg_sh["Delta_ks"] = np.zeros_like(eps_sh)
                bdg_sh["E_ks"] = np.clip(np.abs(xi_s), 1e-12, None)
                bdg_sh["v_ks"] = np.where(xi_s < 0, 1.0, np.where(xi_s > 0, 0.0, np.sqrt(0.5)))
                bdg_sh["u_ks"] = np.where(xi_s > 0, 1.0, np.where(xi_s < 0, 0.0, np.sqrt(0.5)))

            bz_results[label][bz_name] = {}
            for r_lbl, r_vec in [("r025", np.array([0.25, 0.0])), ("r100", np.array([1.0, 0.0]))]:
                ds = hdm.density_at_separation(bdg_sh, r_vec, basis="spin")
                db = hdm.density_at_separation(bdg_sh, r_vec, basis="band")
                bz_results[label][bz_name][r_lbl] = {
                    "C_spin": float(hdm.concurrence(ds["rho"])),
                    "C_band": float(hdm.concurrence(db["rho"])),
                    "weight_spin": float(ds["weight"]),
                    "NAB_00_abs": float(abs(ds["N_AB"][0, 0])),
                    "FAB_01_abs": float(abs(ds["F_AB"][0, 1])),
                }

    return {
        "analytic_sinc_025": s_analytic,
        "analytic_sinc_sq_025": float(s_analytic ** 2),
        "anticomm_by_Nk": anticomm_by_nk,
        "wannier_weights_rx": wannier_weights,
        "bz_periodicity_breaking": bz_results,
    }


# =============================================================================
# Section 3.2-3.4: Product Counterexamples, PSD Proof, Lowdin/GS Fixes, r-scan
# =============================================================================

def orthogonalized_rdm(NA: np.ndarray, NB: np.ndarray, NAB: np.ndarray, FAB: np.ndarray,
                       S0: complex, method: str = "lowdin") -> tuple[np.ndarray, float]:
    """Apply canonical mode orthogonalization S^{-1/2} (Lowdin) or Gram-Schmidt
    to the two-mode spin-degenerate pair (d_A, d_B) with overlap {d_{A,s}, d_{B,s'}^dag} = S0 delta_{s,s'}.
    Writing d~_alpha = sum_{beta in {A,B}} C_{alpha, beta} d_beta (where C = S^{-1/2} or GS):
      N~_{alpha, beta} = <d~_alpha^dag d~_beta> = C^* N C^T  (in mode-space 2x2 block matrix!)
      F~_{alpha, beta} = <d~_alpha d~_beta>     = C   F C^T
    Then extract off-site block (0,1) for RDM!
    Wait: for symmetric Lowdin when S_0 = |S_0| e^{i phi}, write d_tilde = C [d_A, d_B]^T
    with C S C^dag = I_2 (since {d_a, d_b^dag} = S_{a,b}!).
    """
    if abs(S0) >= 1.0 - 1e-12:
        raise ValueError("Modes coincide (|S0| = 1): orthogonalization undefined.")
    S_mat = np.array([[1.0, S0], [np.conj(S0), 1.0]], dtype=complex)
    if method == "lowdin":
        evals, evecs = np.linalg.eigh(S_mat)
        C = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.conj().T
    elif method == "gram_schmidt":
        # d~_A = d_A, d~_B = (d_B - S0^* d_A) / sqrt(1 - |S0|^2)
        # Check {d~_A, d~_B^dag} = (S0 - S0)/... = 0; {d~_B, d~_B^dag} = (1 - |S0|^2)/(1 - |S0|^2) = 1!
        C = np.array([
            [1.0, 0.0],
            [-np.conj(S0) / np.sqrt(1.0 - abs(S0) ** 2), 1.0 / np.sqrt(1.0 - abs(S0) ** 2)],
        ], dtype=complex)
    else:
        raise ValueError(method)

    # Verify C @ S @ C^dag == I_2!
    ortho_err = float(np.max(np.abs(C @ S_mat @ C.conj().T - np.eye(2))))
    assert ortho_err < 1e-12, f"Orthogonalization error: {ortho_err}"

    # Block 4x4 mode-spin normal matrix N_blk[alpha, s, beta, s'] = <d_{alpha,s}^dag d_{beta,s'}>
    # Note: N_AB[s, s'] = <d_{A,s}^dag d_{B,s'}>, N_BA = N_AB^dag!
    N_blk = np.zeros((2, 2, 2, 2), dtype=complex)
    N_blk[0, :, 0, :] = NA
    N_blk[1, :, 1, :] = NB
    N_blk[0, :, 1, :] = NAB
    N_blk[1, :, 0, :] = NAB.conj().T

    # On-site F_AA = F_BB (singlet) — wait: for F~_{AB} = <d~_A d~_B>, we need F_AA = <d_A d_A>, F_BB = <d_B d_B>!
    # Wait: pass F_AA (= F_loc) for full exact transformation! For pure product F=0, F_blk = 0!
    # We'll support optional F_AA via global wrapper below; here assume F_AA is handled by caller!
    raise RuntimeError("Use orthogonalized_rdm_with_Floc")


def orthogonalized_rdm_with_Floc(NA: np.ndarray, NB: np.ndarray, NAB: np.ndarray,
                                 FAB: np.ndarray, FAA: np.ndarray, S0: complex,
                                 method: str = "lowdin") -> tuple[np.ndarray, float]:
    S_mat = np.array([[1.0, S0], [np.conj(S0), 1.0]], dtype=complex)
    if method == "lowdin":
        evals, evecs = np.linalg.eigh(S_mat)
        C = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.conj().T
    elif method == "gram_schmidt":
        C = np.array([
            [1.0, 0.0],
            [-np.conj(S0) / np.sqrt(1.0 - abs(S0) ** 2), 1.0 / np.sqrt(1.0 - abs(S0) ** 2)],
        ], dtype=complex)
    else:
        raise ValueError(method)

    # Check: d~_{alpha, s} = sum_beta C_{alpha, beta} d_{beta, s}
    # => <d~_{a,s}^dag d~_{b,s'}> = sum_{m,n} C^*_{a,m} C_{b,n} <d_{m,s}^dag d_{n,s'}>
    N_blk = np.zeros((2, 2, 2, 2), dtype=complex)
    N_blk[0, :, 0, :] = NA
    N_blk[1, :, 1, :] = NB
    N_blk[0, :, 1, :] = NAB
    N_blk[1, :, 0, :] = NAB.conj().T
    N_t = np.einsum("am,msnt,bn->asbt", C.conj(), N_blk, C)

    # F_blk[m, s, n, s'] = <d_{m,s} d_{n,s'}>
    F_blk = np.zeros((2, 2, 2, 2), dtype=complex)
    F_blk[0, :, 0, :] = FAA
    F_blk[1, :, 1, :] = FAA
    F_blk[0, :, 1, :] = FAB
    F_blk[1, :, 0, :] = -FAB.T
    F_t = np.einsum("am,msnt,bn->asbt", C, F_blk, C)

    return _fast_rdm(N_t[0, :, 0, :], N_t[1, :, 1, :], N_t[0, :, 1, :], F_t[0, :, 1, :])


def audit_counterexamples_and_fixes() -> dict:
    print("[Part 3] Computing product counterexamples, r-scan, Lowdin/GS fixes, and r=0 critique...", flush=True)
    # Exact analytical counterexample formula for ANY momentum-independent unentangled product state
    # N_k = (n/2) I_2, F_k = 0:
    # N_A = (n/2) I_2, N_AB = (n/2) S0 I_2
    # => rho_unnorm diagonal: [0.25 n^2 (1-|S0|^2), 0.25 n^2, 0.25 n^2, 0.25 n^2 (1-|S0|^2)]
    #    off-diagonal (01,10): -0.25 n^2 |S0|^2
    #    weight = n^2 (1 - 0.5 |S0|^2)
    #    concurrence = max(0, (2 |S0|^2 - 1) / (2 - |S0|^2))  (INDEPENDENT OF n!!)
    r025 = np.array([0.25, 0.0])
    S0_025 = float(np.sinc(0.25))
    c_prod_025 = (2.0 * S0_025 ** 2 - 1.0) / (2.0 - S0_025 ** 2)

    # Verify numerically on Nk=401 for T=inf (n=1.0), filled band (n=2.0), and n=0.1 product state!
    Nk = 401
    kx = np.linspace(-np.pi, np.pi, Nk, endpoint=False)
    KX, KY = np.meshgrid(kx, kx)
    counterexamples = {}
    for lbl, n_val in [("T_inf_n1.0", 1.0), ("filled_band_n2.0", 2.0), ("uncorr_product_n0.5", 0.5)]:
        NA = 0.5 * n_val * np.eye(2, dtype=complex)
        S_num = complex(np.mean(np.exp(1j * (KX * r025[0] + KY * r025[1]))))
        NAB = 0.5 * n_val * S_num * np.eye(2, dtype=complex)
        Z2 = np.zeros((2, 2), dtype=complex)
        rho_raw, w_raw = _fast_rdm(NA, NA, NAB, Z2)
        evals_raw = np.linalg.eigvalsh(rho_raw)
        rho_low, w_low = orthogonalized_rdm_with_Floc(NA, NA, NAB, Z2, Z2, np.conj(S_num), method="lowdin")
        rho_gs, w_gs = orthogonalized_rdm_with_Floc(NA, NA, NAB, Z2, Z2, np.conj(S_num), method="gram_schmidt")
        counterexamples[lbl] = {
            "n": n_val,
            "S_abs": float(abs(S_num)),
            "rho_raw_min_eig": float(np.min(evals_raw)),
            "C_raw_spurious": float(hdm.concurrence(rho_raw)),
            "C_analytic_formula": float(c_prod_025),
            "C_lowdin_fixed": float(hdm.concurrence(rho_low)),
            "C_gram_schmidt_fixed": float(hdm.concurrence(rho_gs)),
            "F_opt_raw": float(tel.optimized_teleportation_fidelity(rho_raw)),
            "S_CHSH_raw": horodecki_bell(rho_raw),
        }

    # Compare raw vs Lowdin vs GS vs T=inf artifact across r/a in [0.05, 3.0] for U=75, V_SO=0.5, n=1.875 and n=0.004!
    sol_1875 = solve_bdg_clean(75.0, 1.875, 0.5, Nk)
    sol_0004 = solve_bdg_clean(75.0, 0.004, 0.5, Nk)
    Ns_1875, Fs_1875 = hdm.momentum_correlators(sol_1875["bdg"], basis="spin")
    Ns_0004, Fs_0004 = hdm.momentum_correlators(sol_0004["bdg"], basis="spin")
    NA_1875 = np.mean(Ns_1875, axis=(0, 1))
    FAA_1875 = 0.5 * (np.mean(Fs_1875, axis=(0, 1)) - np.mean(Fs_1875, axis=(0, 1)).T)
    NA_0004 = np.mean(Ns_0004, axis=(0, 1))
    FAA_0004 = 0.5 * (np.mean(Fs_0004, axis=(0, 1)) - np.mean(Fs_0004, axis=(0, 1)).T)

    r_vals = sorted(set(
        list(np.round(np.arange(0.05, 3.01, 0.05), 3)) + [0.25, 0.443, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
    ))
    r_scan_rows = []
    for rx in r_vals:
        ph = np.exp(1j * KX * rx)
        S0 = complex(np.mean(ph.conj()))
        # Product artifact at (rx, 0)
        C_prod = max(0.0, (2.0 * abs(S0) ** 2 - 1.0) / (2.0 - abs(S0) ** 2))

        NAB_1 = np.einsum("ij,ijab->ab", ph, Ns_1875) / (Nk * Nk)
        FAB_1 = np.einsum("ij,ijab->ab", ph.conj(), Fs_1875) / (Nk * Nk)
        rho_raw_1, w_1 = _fast_rdm(NA_1875, NA_1875, NAB_1, FAB_1)

        NAB_2 = np.einsum("ij,ijab->ab", ph, Ns_0004) / (Nk * Nk)
        FAB_2 = np.einsum("ij,ijab->ab", ph.conj(), Fs_0004) / (Nk * Nk)
        rho_raw_2, w_2 = _fast_rdm(NA_0004, NA_0004, NAB_2, FAB_2)

        if abs(S0) < 1.0 - 1e-10:
            rho_low_1, _ = orthogonalized_rdm_with_Floc(NA_1875, NA_1875, NAB_1, FAB_1, FAA_1875, S0, "lowdin")
            rho_gs_1, _ = orthogonalized_rdm_with_Floc(NA_1875, NA_1875, NAB_1, FAB_1, FAA_1875, S0, "gram_schmidt")
            rho_low_2, _ = orthogonalized_rdm_with_Floc(NA_0004, NA_0004, NAB_2, FAB_2, FAA_0004, S0, "lowdin")
            C_low_1 = float(hdm.concurrence(rho_low_1))
            C_gs_1 = float(hdm.concurrence(rho_gs_1))
            C_low_2 = float(hdm.concurrence(rho_low_2))
        else:
            C_low_1 = C_gs_1 = C_low_2 = np.nan

        r_scan_rows.append({
            "rx_over_a": float(rx),
            "S0_abs": float(abs(S0)),
            "S0_sq": float(abs(S0) ** 2),
            "C_product_artifact": float(C_prod),
            "C_raw_n1875": float(hdm.concurrence(rho_raw_1)),
            "C_lowdin_n1875": C_low_1,
            "C_gs_n1875": C_gs_1,
            "C_raw_n0004": float(hdm.concurrence(rho_raw_2)),
            "C_lowdin_n0004": C_low_2,
        })

    # r=0 onsite check for U=75, V_SO=0.5, n=1.875 and n=0.004
    r0_crit = {}
    for lbl, sol in [("U75_n1.875", sol_1875), ("U75_n0.004", sol_0004)]:
        d0 = hdm.density_at_separation(sol["bdg"], np.zeros(2), basis="spin")
        r0_crit[lbl] = {
            "C_r0": float(hdm.concurrence(d0["rho"])),
            "weight_r0": float(d0["weight"]),
            "rho_r0_real": np.round(d0["rho"].real, 6).tolist(),
            "purity_r0": float(np.real(np.trace(d0["rho"] @ d0["rho"]))),
        }

    return {
        "counterexamples_r025": counterexamples,
        "r_scan_rows": r_scan_rows,
        "r0_onsite_critique": r0_crit,
    }


# =============================================================================
# Section 3.5: Full Physical-Site Recalculation at Integer Lattice Vectors
# =============================================================================

def audit_physical_lattice_sites() -> dict:
    print("[Part 3] Recalculating all physical metrics at integer lattice sites (1,0), (1,1), (2,0), (2,1), (2,2)...", flush=True)
    Nk = 401
    r_vecs = [
        ("r_025_0_unphysical", np.array([0.25, 0.0])),
        ("r_1_0", np.array([1.0, 0.0])),
        ("r_1_1", np.array([1.0, 1.0])),
        ("r_2_0", np.array([2.0, 0.0])),
        ("r_2_1", np.array([2.0, 1.0])),
        ("r_2_2", np.array([2.0, 2.0])),
    ]

    regimes = [
        ("U75_V0.5_n1.875", 75.0, 0.5, 1.875),
        ("U40_V0.5_n1.875", 40.0, 0.5, 1.875),
        ("U115_V0.5_n1.875", 115.0, 0.5, 1.875),
        ("U75_V0.5_n0.004", 75.0, 0.5, 0.004),
        ("U75_V0.5_n0.020", 75.0, 0.5, 0.020),
        ("U30_V0.5_n0.100", 30.0, 0.5, 0.100),
        ("U90_V1.2_n0.778", 90.0, 1.2, 7.0 / 9.0),
        ("U90_V1.2_n0.800", 90.0, 1.2, 0.800),
        ("U90_V1.2_n0.300", 90.0, 1.2, 0.300),
    ]

    rows = []
    for reg_lbl, U, V_SO, n in regimes:
        sol = solve_bdg_clean(U, n, V_SO, Nk)
        bdg_sc = sol["bdg"]
        xi_N = sol["eps"] - sol["muN"]
        bdg_N = {
            "Delta_ks": np.zeros_like(sol["eps"]),
            "E_ks": np.clip(np.abs(xi_N), 1e-12, None),
            "u_ks": np.where(xi_N > 0, 1.0, np.where(xi_N < 0, 0.0, np.sqrt(0.5))),
            "v_ks": np.where(xi_N < 0, 1.0, np.where(xi_N > 0, 0.0, np.sqrt(0.5))),
            "KX": sol["KX"], "KY": sol["KY"], "epsilon_ks": sol["eps"], "sqrt_sin": sol["ssin"],
            "Delta0": 0.0, "DeltaS": 0.0, "mu": float(sol["muN"]),
        }
        for r_lbl, r_vec in r_vecs:
            d_sp_sc = hdm.density_at_separation(bdg_sc, r_vec, basis="spin")
            d_sp_n = hdm.density_at_separation(bdg_N, r_vec, basis="spin")
            d_bd_sc = hdm.density_at_separation(bdg_sc, r_vec, basis="band")
            d_bd_n = hdm.density_at_separation(bdg_N, r_vec, basis="band")
            rm = hdm.resource_metrics(d_sp_sc["rho"])
            dm = hdm.dense_coding_metrics(d_sp_sc["rho"])
            rows.append({
                "regime": reg_lbl,
                "U": U,
                "V_SO": V_SO,
                "n": float(n),
                "sc": sol["sc"],
                "r_label": r_lbl,
                "rx": float(r_vec[0]),
                "ry": float(r_vec[1]),
                "dist_a": float(np.hypot(r_vec[0], r_vec[1])),
                "C_spin_N": float(hdm.concurrence(d_sp_n["rho"])),
                "C_spin_SC": float(rm["concurrence"]),
                "Delta_C_spin": float(rm["concurrence"] - hdm.concurrence(d_sp_n["rho"])),
                "C_band_N": float(hdm.concurrence(d_bd_n["rho"])),
                "C_band_SC": float(hdm.concurrence(d_bd_sc["rho"])),
                "P_AB_SC": float(d_sp_sc["weight"]),
                "F_sing_SC": float(rm["fixed_reference_average_fidelity"]),
                "F_opt_SC": float(rm["optimized_average_fidelity"]),
                "S_CHSH_SC": horodecki_bell(d_sp_sc["rho"]),
                "chi_Holevo_SC": float(dm["holevo_pauli_bits"]),
            })

    # Also test Non-Markovian AD/OU evolution at U=75, V_SO=0.5, n=1.875 for r=(0.25,0) vs (1,0) vs (1,1) vs (2,0)
    # and n=0.004 for r=(1,0), (1,1), (2,0):
    sol_1875 = solve_bdg_clean(75.0, 1.875, 0.5, Nk)
    sol_0004 = solve_bdg_clean(75.0, 0.004, 0.5, Nk)
    t_grid = np.linspace(0.0, 20.0, 101)
    nm_lattice = {}
    for reg_lbl, sol in [("n1.875", sol_1875), ("n0.004", sol_0004)]:
        nm_lattice[reg_lbl] = {}
        for r_lbl, r_vec in r_vecs[:4]:
            d_sp = hdm.density_at_separation(sol["bdg"], r_vec, basis="spin")
            rho0 = d_sp["rho"]
            Cs_ad = [float(hdm.concurrence(evo.evolve_rho(rho0, float(t), kind="amp", bath="independent",
                                                         gammaA=1.5, GammaA=0.1, gammaB=1.5, GammaB=0.1)))
                     for t in t_grid]
            Cs_ou = [float(hdm.concurrence(evo.evolve_rho(rho0, float(t), kind="dephasing", bath="independent",
                                                         gammaA=0.2, GammaA=0.1, gammaB=0.2, GammaB=0.1)))
                     for t in t_grid]
            nm_lattice[reg_lbl][r_lbl] = {
                "C0": float(Cs_ad[0]),
                "AD_t_esd": next((float(t_grid[i]) for i, c in enumerate(Cs_ad) if c < 1e-6), float(t_grid[-1])),
                "AD_has_revival": bool(np.any((np.array(Cs_ad)[1:-1] > np.array(Cs_ad)[:-2] + 1e-4)
                                              & (np.array(Cs_ad)[1:-1] > np.array(Cs_ad)[2:] + 1e-4))),
                "AD_max_revival": float(np.max(Cs_ad[np.argmax(np.array(Cs_ad) < 1e-6):])) if np.any(np.array(Cs_ad) < 1e-6) else 0.0,
                "OU_t_esd": next((float(t_grid[i]) for i, c in enumerate(Cs_ou) if c < 1e-6), float(t_grid[-1])),
            }

    return {"site_rows": rows, "nm_lattice_comparison": nm_lattice}


def main() -> int:
    t0 = time.time()
    os.makedirs(os.path.join(HERE, "data", "csv"), exist_ok=True)

    ov_res = audit_overlap_and_bz_breaking()
    cx_res = audit_counterexamples_and_fixes()
    site_res = audit_physical_lattice_sites()

    for fname, rows in [
        ("part3_r_overlap_scan.csv", cx_res["r_scan_rows"]),
        ("part3_physical_lattice_sites.csv", site_res["site_rows"]),
    ]:
        if rows:
            with open(os.path.join(HERE, "data", "csv", fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    payload = {
        "meta": {"elapsed_sec": round(time.time() - t0, 2)},
        "overlap_and_bz_breaking": ov_res,
        "counterexamples_and_fixes": cx_res,
        "physical_lattice_sites": site_res,
    }
    out_json = os.path.join(HERE, "data", "part3_fractional_vs_lattice_audit.json")
    with open(out_json, "w") as f:
        json.dump(payload, f)
    print(f"[Part 3] Saved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
