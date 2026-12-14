"""Part 4 Research Suite: Gauge-Invariant Quantum Entanglement in the Helicity Basis.

Investigates:
  1. Topological obstruction & No-Go diagnostics for real-space helicity modes:
     Berry connection, quantized +/-pi Berry fluxes at all 4 TRIMs, Wannier spread
     scaling with Nk, path-dependent parallel transport holonomy.
  2. Gauge-invariance verification across 12 U(1)_+ x U(1)_- gauges (G0..G11)
     and 4 Brillouin-zone cells for ALL candidate formulations:
       - A1: Branch Fock partition (H_+ | H_-) [incl. Zeeman h_z!=0 extension check]
       - A2: k | -k mode entropy, mutual info, and parity/number SSR (1,1) & even concurrences
       - D1: Fixed-k normalized Cooper-pair concurrence C_pair(k) & weighted BZ average
       - D2: Exact 2-RDM rho^(2)(k,-k) concurrence
       - D3: Global ODLRO Cooper-pair spin-traced state C_ODLRO_spin (singlet-triplet mixing)
       - B1: Gauge-invariant spectral-projector real-space RDMs rho^(+)(r), rho^(-)(r)
             (both raw non-orthogonal and Lowdin-orthogonalized S^{-1/2})
  3. Direct comparison: when spin and helicity concurrences MUST be mathematically identical
     vs when they legitimately differ (H_up|H_dn vs H_+|H_-, projector-resolved branches,
     ODLRO singlet-triplet interference).
  4. Full QPT & Crossover benchmark:
       - Nodal QPT + SC onset (U=90, n=7/9, 0.8, 0.3 vs V_SO)
       - Dirac-Lifshitz, van Hove, & SC dome onsets (U=75, V_SO=0.5 vs n in [0.004, 1.98])
       - Normal-state Lifshitz vs V_SO (U=75, n=1.0 & n=0.45)
       - Interaction sweep U/t in [10, 140] (SC onset at n=0.004 and n=1.875)
       - BCS-BEC crossover (n in [0.0005, 0.20])

Outputs:
  research/data/part4_gauge_invariant_helicity_audit.json
  research/data/csv/part4_gauge_test_12gauges.csv
  research/data/csv/part4_qpt_vso_u90_nstar.csv
  research/data/csv/part4_filling_lifshitz_sc.csv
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

import fast_solver as fs
import helicity_density_matrix as hdm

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
    if lam_c > 1.0 or lam_g > 1.0 or prev is not None:
        run_seeds = seeds if (lam_c > 1.0 or lam_g > 1.0) else seeds[:1]
        for x0 in run_seeds:
            cand, r, ier = fs.solve_one(eps, kern, Nk, DT, n, x0, xtol=1.49e-11, use_jac=True, maxfev=200)
            if cand is not None:
                if 1e-10 < r < 1e-2:
                    c2, r2, _ = fs.solve_one(eps, kern, Nk, DT, n, cand, xtol=1.49e-11, use_jac=False, maxfev=120)
                    if c2 is not None and r2 < r:
                        cand, r = c2, r2
                c = fs._canon(cand)
                if max(abs(c[0]), abs(c[1])) > 1e-6 and r < 1e-10:
                    nt.append(c)
                    break
                if (lam_c > 1.0 or lam_g > 1.0) and max(abs(c[0]), abs(c[1])) > 1e-5 and r < 1e-3:
                    nt.append(c)
    if nt:
        best_e, best_x = min([(fs.sc_energy(s, eps, Nk, n)[0], s) for s in nt], key=lambda t: t[0])
        if best_e < nrm["e"] - 1e-9:
            bdg = fs.bdg_dict(best_x, eps, KX, KY, ssin)
            return {"sc": True, "x": best_x, "muN": float(muN), "eGS": float(best_e), "eN": float(nrm["e"]),
                    "eps": eps, "KX": KX, "KY": KY, "ssin": ssin, "bdg": bdg}

    xi = eps - muN
    E = np.clip(np.abs(xi), 1e-12, None)
    u = np.where(xi > 0, 1.0, np.where(xi < 0, 0.0, np.sqrt(0.5)))
    v = np.where(xi < 0, 1.0, np.where(xi > 0, 0.0, np.sqrt(0.5)))
    return {
        "sc": False, "x": np.array([0.0, 0.0, muN]), "muN": float(muN), "eGS": float(nrm["e"]), "eN": float(nrm["e"]),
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


def _h2_bits(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.0, 1.0)
    q = 1.0 - p
    out = np.zeros_like(p)
    m1 = p > 1e-15
    m2 = q > 1e-15
    out[m1] -= p[m1] * np.log2(p[m1])
    out[m2] -= q[m2] * np.log2(q[m2])
    return out


# =============================================================================
# Core Gauge-Invariant Metrics Calculator
# =============================================================================

def compute_gi_helicity_metrics(sol: dict, r_vecs: dict[str, np.ndarray] | None = None,
                                phi_p: np.ndarray | None = None, phi_m: np.ndarray | None = None) -> dict:
    """Compute ALL candidate gauge-invariant helicity-basis and spin-basis metrics.

    Optionally accepts arbitrary gauge phases phi_p(k), phi_m(k) applied via:
      a_{k,s} -> e^{i phi_s(k)} a_{k,s}  (i.e. u_s -> e^{-i phi_s} u_s, F_s -> e^{i(phi_s(k)+phi_s(-k))} F_s)
    so we can directly prove invariance in one unified call!
    """
    bdg = sol["bdg"]
    KX, KY = bdg["KX"], bdg["KY"]
    lam = bdg["sqrt_sin"]
    Nk = KX.shape[0]
    u = np.abs(bdg["u_ks"])
    v = np.abs(bdg["v_ks"])
    # Exact signed intraband pair amplitude matching helicity_density_matrix.py (keeps sign flips of Delta_{k,s}!):
    # Note fast_solver.bdg_dict stores |u_ks| and |v_ks|, so u_ks * conj(v_ks) would drop sgn(Delta_ks);
    # using Delta_ks / (2 E_ks) preserves exact sign reversals across nodal lines & helicity branches!
    b_ks = bdg["Delta_ks"] / (2.0 * bdg["E_ks"])  # shape (Nk, Nk, 2), signed real
    # Mask TRIM points identically to hdm:
    trim = lam <= 1e-14
    b0 = np.where(trim, 0.0, b_ks[..., 0])
    b1 = np.where(trim, 0.0, b_ks[..., 1])

    u0, u1 = u[..., 0], u[..., 1]
    v0, v1 = v[..., 0], v[..., 1]
    n0, n1 = v0 ** 2, v1 ** 2

    # Construct explicit F_{k,s} in the specified gauge (defaults to G0):
    phase = hdm.helicity_phase(bdg)
    has_custom_gauge = (phi_p is not None) or (phi_m is not None)
    if phi_p is None:
        phi_p = np.zeros_like(KX)
    if phi_m is None:
        phi_m = np.zeros_like(KX)
    # Under U_{k,s} -> U_{k,s}^{(0)} e^{-i phi_s(k)} => a_{k,s} -> e^{i phi_s(k)} a_{k,s}
    # Pair correlator F_{k,s} = <a_{-k,s} a_{k,s}> = s * conj(phase) * b_s * exp(i*(phi_s(k) + phi_s(-k)))
    idx_neg = (-np.arange(Nk)) % Nk
    if has_custom_gauge:
        phi_p_neg = phi_p[np.ix_(idx_neg, idx_neg)]
        phi_m_neg = phi_m[np.ix_(idx_neg, idx_neg)]
    else:
        phi_p_neg = phi_p
        phi_m_neg = phi_m
    F_p = (+1.0) * np.conj(phase) * b0 * np.exp(1j * (phi_p + phi_p_neg))
    F_m = (-1.0) * np.conj(phase) * b1 * np.exp(1j * (phi_m + phi_m_neg))

    # --- 1. Momentum-Space Fock & Parity/Number SSR Metrics (3A) ---
    # 1a) H_+ | H_- branch entanglement (vanishes outside TRIMs in singlet model)
    S_branch_Fock = 0.0
    # 1b) k | -k mode entropy (S_+ + S_- in bits; mutual info I = 2 S)
    S_k_plus = _h2_bits(n0)
    S_k_minus = _h2_bits(n1)
    S_k_total = S_k_plus + S_k_minus
    S_k_plus_bar = float(np.mean(S_k_plus))
    S_k_minus_bar = float(np.mean(S_k_minus))
    S_k_total_bar = float(np.mean(S_k_total))
    I_k_negk_bits = 2.0 * S_k_total_bar

    # Compare H_up | H_dn spin-Fock partition entanglement!
    # In spin basis at (k, -k), trace out spin-down across all k:
    # Single-k spin-up RDM of |psi_{k,+}> x |psi_{k,-}> on (k up, -k up):
    # Note |psi_+> x |psi_-> is a Gaussian state with 1-RDM N_spin (2x2) and F_spin (2x2)!
    # For a Gaussian pure state at (k,-k), the reduced state on (k up, -k up) is Gaussian with:
    # 2x2 correlation matrix Gamma_up = [[N_uu, -F_uu], [-F_uu^*, 1-N_uu]] (or N_uu, F_uu)!
    # Even simpler: 4x4 Hermitian covariance eigenvalues of 2-mode Bogoliubov block:
    # Wait: N_spin[0,0] = 0.5*(n0+n1), F_spin[0,0] = 0.5*conj(phase)*(b0-b1) => eigenvalues of
    # Majorana/Bogoliubov 2x2 block [[N_uu - 0.5, F_uu], [F_uu^*, 0.5 - N_uu]] are +/- sqrt((N_uu-0.5)^2 + |F_uu|^2)!
    # Wait: let's verify! For a single-spin pair (k up, -k up), in (c_{k up}, c_{-k up}^dag):
    # Check eigenvalues of G_up = [[N_uu, F_uu], [F_uu^*, 1-N_uu]] (since <-k up^dag -k up> = N_uu, <k up -k up> = F_uu)!
    # At k, -k, G_up has eigenvalues lam_+/- = 0.5 +/- sqrt((N_uu - 0.5)^2 + |F_uu|^2)? NO! Trace(G_up) = 1?
    # Wait: for a general 2-mode state (c_{k up}, c_{-k up}^dag), <c_k^dag c_k> = N_uu, <c_{-k} c_{-k}^dag> = 1 - N_uu,
    # Wait! In |0> + v c_k^dag c_{-k}^dag |0>, <c_{-k} c_{-k}^dag> = 1 - |v|^2 = |u|^2, and <c_k^dag c_k> = |v|^2 => sum = 1!
    # Check eigenvalues of G_2mode = [[|v|^2, u^* v], [u v^*, |u|^2]]: trace=1, det=0 => eigs (0, 1) -> pure!
    # Check for spin-up reduced 2x2 block: N_uu = 0.5*(n0+n1), |F_uu| = 0.5*|b0-b1|!
    # Let mu_up = 0.5 + sqrt((N_uu - 0.5)^2 + |F_uu|^2), nu_up = 1 - mu_up!
    # Wait: on a single pair (k, -k), tracing out (k dn, -k dn) leaves TWO spin-up modes (k up, -k up) in a 2-mode Gaussian state
    # whose 4x4 BdG covariance has eigenvalues (mu_up, 1-mu_up) TWICE -> entropy = 2 * h_2(mu_up)?
    # Check: when V_SO=0, n0=n1=n, b0=b1=b => N_uu = n, F_uu = 0 => mu_up = max(n, 1-n) => entropy of (k up, -k up) = 2 * h_2(n)?
    # Wait! For |psi> = (u + v c_{k up}^dag c_{-k dn}^dag)(u + v c_{-k up}^dag c_{k dn}^dag)|0>:
    # Tracing out dn leaves rho_{k up} (entropy h_2(n)) x rho_{-k up} (entropy h_2(n)) => TOTAL entropy = 2 * h_2(n)!
    # AND on a half-BZ (summing over HBZ, i.e., per (k,-k) pair divided by 2 per k-mode):
    # Wait: for k in full BZ, the spin-up Fock entropy per k-mode is S_up(k) = h_2(mu_up)!
    # Check normal state with V_SO > 0 on Rashba ring (n0=1, n1=0, b0=b1=0): N_uu = 0.5, |F_uu| = 0 => mu_up = 0.5 => h_2(0.5) = 1.0 bit per k-mode!
    N_uu = 0.5 * (n0 + n1)
    F_uu_abs = 0.5 * np.abs(b0 - b1)
    rad_up = np.sqrt((N_uu - 0.5) ** 2 + F_uu_abs ** 2)
    mu_up = 0.5 + rad_up
    S_spin_up_per_k = float(np.mean(_h2_bits(mu_up)))  # H_up | H_dn entropy per k-mode!

    # 1c) Parity-SSR & Particle-number-SSR (N_k=1, N_{-k}=1) projected entanglement:
    # Weights of sectors at (k, -k):
    p_11 = (v0 * u1) ** 2 + (u0 * v1) ** 2
    p_even = (u0 * u1) ** 2 + (v0 * v1) ** 2
    num_pair_11 = 2.0 * np.abs(F_p * F_m)
    C_ssr_odd_k = np.where(p_11 > 1e-14, num_pair_11 / np.maximum(p_11, 1e-15), 0.0)
    C_ssr_even_k = np.where(p_even > 1e-14, num_pair_11 / np.maximum(p_even, 1e-15), 0.0)
    EOF_ssr_odd_k = p_11 * C_ssr_odd_k  # weighted accessible SSR concurrence per pair
    EOF_ssr_parity_k = p_11 * C_ssr_odd_k + p_even * C_ssr_even_k

    # 1d) Fermionic logarithmic negativity E_N^f(k) (Shapourian-Shiozaki-Ryu 2017):
    # For parity-even Gaussian state |psi_{k,s}> = u_s|0> + v_s a_{k,s}^dag a_{-k,s}^dag|0>,
    # fermionic partial transpose trace norm is 1 + 2|u_s v_s| => E_N^f = log2(1+2|u_+v_+|) + log2(1+2|u_-v_-|)!
    E_N_ferm_k = np.log2(1.0 + 2.0 * np.abs(b0)) + np.log2(1.0 + 2.0 * np.abs(b1))
    E_N_ferm_BZ = float(np.mean(E_N_ferm_k))

    # --- 2. Cooper-Pair Helicity Formulations (3D) ---
    # 2a) Normalized anomalous pair state |Phi_pair(k)> = (F_+ |+,+> + F_- |-,->)/sqrt(|F_+|^2+|F_-|^2)
    denom_pair = np.abs(F_p) ** 2 + np.abs(F_m) ** 2
    C_pair_k = np.where(denom_pair > 1e-16, num_pair_11 / np.maximum(denom_pair, 1e-18), 0.0)
    C_pair_BZ_unweighted = float(np.mean(C_pair_k[~trim]))
    C_pair_BZ_weighted = float(np.sum(num_pair_11) / max(np.sum(denom_pair), 1e-18)) if np.sum(denom_pair) > 1e-16 else 0.0

    # 2b) Exact 2-RDM rho^(2)(k, -k) concurrence (including double occupancy):
    W_2rdm = n0 + n1 + 2.0 * n0 * n1
    raw_2rdm = 2.0 * np.maximum(0.0, np.abs(F_p * F_m) - n0 * n1)
    C_2rdm_k = np.where(W_2rdm > 1e-14, raw_2rdm / np.maximum(W_2rdm, 1e-15), 0.0)
    C_2rdm_BZ = float(np.mean(C_2rdm_k[~trim]))

    # 2c) Global ODLRO Cooper-pair spin-traced state & spin-momentum entanglement:
    # Check singlet-triplet weights of physical spin pair F_spin = U_s F_band U_m^T!
    sum_b_sq = float(np.sum(b0 ** 2 + b1 ** 2))
    if sum_b_sq > 1e-16:
        sum_b0_b1_signed = float(np.sum(b0 * b1))
        sum_abs_b0_b1 = float(np.sum(np.abs(b0 * b1)))
        w_sing_odlro = 0.5 + sum_b0_b1_signed / sum_b_sq
        C_odlro_spin = float(max(0.0, 2.0 * w_sing_odlro - 1.0))  # = max(0, 2 sum(b0*b1)/sum(b0^2+b1^2))
        C_odlro_upper = float(2.0 * sum_abs_b0_b1 / sum_b_sq)
        # Purity & von Neumann entropy of spin-traced ODLRO state:
        trip_amp = (1.0 - w_sing_odlro) / 2.0
        eigs_odlro = np.array([w_sing_odlro, trip_amp, trip_amp])
        S_odlro_spin_bits = float(np.sum([-e * np.log2(e) for e in eigs_odlro if e > 1e-15]))
        # Particle 1 ODLRO entropy (spin + momentum):
        p_odlro = np.concatenate([b0.ravel() ** 2, b1.ravel() ** 2]) / sum_b_sq
        p_nz = p_odlro[p_odlro > 1e-18]
        S_odlro_total_bits = float(-np.sum(p_nz * np.log2(p_nz)))
    else:
        w_sing_odlro = 0.0
        C_odlro_spin = 0.0
        C_odlro_upper = 0.0
        S_odlro_spin_bits = 0.0
        S_odlro_total_bits = 0.0

    # --- 3. Gauge-Invariant Spectral Projectors P_s(k) in Real Space (3B) ---
    # Construct P_s(k) = (I + s g_hat(k) . sigma) / 2, where h0 = ep0*I - 2*V_SO*(sin ky sx - sin kx sy)
    # Note: lower band (s=0 -> "+") has eigenstate with g_hat = +(sin ky, -sin kx, 0)/lam,
    # Wait: check exact sign from U_k^{(0)} = [[1, 1], [phase, -phase]]/sqrt(2), phase=(sin ky - i sin kx)/lam!
    # Compute U_k diag(1,0) U_k^dag:
    # [[1/2, 1/2 conj(phase)], [1/2 phase, 1/2]] = 1/2 [I + (sin ky sx + sin kx sy)/lam]!
    # CHECK: phase = (sin ky - i sin kx)/lam => Re(phase)=sin ky/lam, Im(phase)=-sin kx/lam =>
    # U_k Pi_+ U_k^dag = 1/2 [[1, Re - i Im], [Re + i Im, 1]] = 1/2 [I + (sin ky sx - sin kx sy)/lam]!
    # Verified: h0 = ep0 I - 2 V_SO (sin ky sx - sin kx sy), so lower energy (s=0, ep0 - 2V_SO lam) HAS +1 * (sin ky sx - sin kx sy)/lam!
    gx = np.where(trim, 0.0, np.sin(KY) / np.maximum(lam, 1e-15))
    gy = np.where(trim, 0.0, -np.sin(KX) / np.maximum(lam, 1e-15))
    # Build P_plus(k), P_minus(k) as (Nk, Nk, 2, 2):
    P_p = np.zeros((Nk, Nk, 2, 2), dtype=complex)
    P_p[..., 0, 0] = 0.5
    P_p[..., 1, 1] = 0.5
    P_p[..., 0, 1] = 0.5 * (gx - 1j * gy)
    P_p[..., 1, 0] = 0.5 * (gx + 1j * gy)
    P_m = np.eye(2, dtype=complex)[None, None, :, :] - P_p
    P_p[trim] = 0.5 * np.eye(2, dtype=complex)
    P_m[trim] = 0.5 * np.eye(2, dtype=complex)

    # Verify numerically against U_k(phi): F_k^{(s)} = P_s(k) F_spin(k) P_s(-k)^T
    # Compute F_spin in G0 AND verify gauge cancellation:
    U_s_phi = np.zeros((Nk, Nk, 2, 2), dtype=complex)
    U_s_phi[..., 0, 0] = np.exp(-1j * phi_p) / np.sqrt(2.0)
    U_s_phi[..., 1, 0] = phase * np.exp(-1j * phi_p) / np.sqrt(2.0)
    U_s_phi[..., 0, 1] = np.exp(-1j * phi_m) / np.sqrt(2.0)
    U_s_phi[..., 1, 1] = -phase * np.exp(-1j * phi_m) / np.sqrt(2.0)
    if has_custom_gauge:
        U_m_phi = U_s_phi[np.ix_(idx_neg, idx_neg)]
    else:
        U_m_phi = np.einsum("ab,...bc->...ac", np.diag([1.0, -1.0]), U_s_phi)

    Nb_k = np.zeros((Nk, Nk, 2, 2), dtype=complex)
    Fb_k = np.zeros((Nk, Nk, 2, 2), dtype=complex)
    Nb_k[..., 0, 0], Nb_k[..., 1, 1] = n0, n1
    Fb_k[..., 0, 0], Fb_k[..., 1, 1] = F_p, F_m

    N_spin_k = np.einsum("...ab,...bc,...dc->...ad", U_s_phi.conj(), Nb_k, U_s_phi)
    F_spin_k = np.einsum("...ab,...bc,...dc->...ad", U_s_phi, Fb_k, U_m_phi)

    # Projected correlators via gauge-invariant projectors (exact for d_r^{(s)} = (1/N) sum_k e^{i k.r} P_s(k)^* c_k):
    # Note P_p(-k) = P_m(k) analytically since g_{-k} = -g_k (works on ANY shifted BZ box!),
    # N^{(s)}(k) = P_s(k) N_spin(k) P_s(k), F^{(s)}(k) = P_s(k)^* F_spin(k) P_s(-k),
    # and {d_0^{(s)}, d_r^{(s)dag}} = (1/N^2) sum_k e^{-i k.r} P_s(k)^*.
    P_p_neg = P_m
    P_m_neg = P_p
    N_p_k = np.einsum("...ab,...bc,...cd->...ad", P_p, N_spin_k, P_p)
    N_m_k = np.einsum("...ab,...bc,...cd->...ad", P_m, N_spin_k, P_m)
    F_p_k = np.einsum("...ab,...bc,...cd->...ad", P_p.conj(), F_spin_k, P_p_neg)
    F_m_k = np.einsum("...ab,...bc,...cd->...ad", P_m.conj(), F_spin_k, P_m_neg)
    # Zero TRIM anomalous in projected form consistently:
    F_p_k[trim] = 0.0
    F_m_k[trim] = 0.0

    # Real-space spin & projector-resolved observables at requested lattice vectors:
    if r_vecs is None:
        r_vecs = {"r100": np.array([1.0, 0.0])}
    w = 1.0 / (Nk * Nk)
    NA_sp = w * np.sum(N_spin_k, axis=(0, 1))
    FAA_sp = w * np.sum(F_spin_k, axis=(0, 1))
    FAA_sp = 0.5 * (FAA_sp - FAA_sp.T)
    NA_p = w * np.sum(N_p_k, axis=(0, 1))
    NA_m = w * np.sum(N_m_k, axis=(0, 1))
    FAA_p = w * np.sum(F_p_k, axis=(0, 1))
    FAA_p = 0.5 * (FAA_p - FAA_p.T)
    FAA_m = w * np.sum(F_m_k, axis=(0, 1))
    FAA_m = 0.5 * (FAA_m - FAA_m.T)

    # Also compute band-basis (gauge-dependent!) for direct comparison:
    NA_bd = w * np.sum(Nb_k, axis=(0, 1))

    real_space = {}
    for r_lbl, r_vec in r_vecs.items():
        ph = np.exp(1j * (KX * r_vec[0] + KY * r_vec[1]))
        NAB_sp = w * np.einsum("ij,ijab->ab", ph, N_spin_k)
        FAB_sp = w * np.einsum("ij,ijab->ab", ph.conj(), F_spin_k)
        rho_sp, wt_sp = _fast_rdm(NA_sp, NA_sp, NAB_sp, FAB_sp)

        NAB_bd = w * np.einsum("ij,ijab->ab", ph, Nb_k)
        FAB_bd = w * np.einsum("ij,ijab->ab", ph.conj(), Fb_k)
        rho_bd, wt_bd = _fast_rdm(NA_bd, NA_bd, NAB_bd, FAB_bd)

        # Projector-resolved raw & Lowdin-orthogonalized (4x4 mode-spin overlap matrix!)
        NAB_p = w * np.einsum("ij,ijab->ab", ph, N_p_k)
        FAB_p = w * np.einsum("ij,ijab->ab", ph.conj(), F_p_k)
        rho_p_raw, _ = _fast_rdm(NA_p, NA_p, NAB_p, FAB_p)

        NAB_m = w * np.einsum("ij,ijab->ab", ph, N_m_k)
        FAB_m = w * np.einsum("ij,ijab->ab", ph.conj(), F_m_k)
        rho_m_raw, _ = _fast_rdm(NA_m, NA_m, NAB_m, FAB_m)

        # Exact 4x4 mode overlap matrix S^{(s)} = [[S_AA, S_AB], [S_AB^dag, S_AA]] where
        # {d_{0}^{(s)}, (d_r^{(s)})^dag} = (1/N^2) sum_k e^{-i k.r} P_s(k)^*:
        S_AA_p = w * np.sum(P_p.conj(), axis=(0, 1))
        S_AB_p = w * np.einsum("ij,ijab->ab", ph.conj(), P_p.conj())

        def lowdin_proj(S_AA, S_AB, NA, NAB, FAB, FAA):
            S4 = np.zeros((4, 4), dtype=complex)
            S4[:2, :2] = S_AA
            S4[2:, 2:] = S_AA
            S4[:2, 2:] = S_AB
            S4[2:, :2] = S_AB.conj().T
            ev, evec = np.linalg.eigh(S4)
            C = evec @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-12))) @ evec.conj().T
            N4 = np.zeros((4, 4), dtype=complex)
            N4[:2, :2] = NA
            N4[2:, 2:] = NA
            N4[:2, 2:] = NAB
            N4[2:, :2] = NAB.conj().T
            F4 = np.zeros((4, 4), dtype=complex)
            F4[:2, :2] = FAA
            F4[2:, 2:] = FAA
            F4[:2, 2:] = FAB
            F4[2:, :2] = -FAB.T
            Nt = C.conj() @ N4 @ C.T
            Ft = C @ F4 @ C.T
            return _fast_rdm(Nt[:2, :2], Nt[2:, 2:], Nt[:2, 2:], Ft[:2, 2:]), float(np.max(np.abs(S_AB))), float(ev.min())

        (rho_p_low, wt_p_low), sab_p_max, s4_min_p = lowdin_proj(S_AA_p, S_AB_p, NA_p, NAB_p, FAB_p, FAA_p)
        S_AA_m = np.eye(2, dtype=complex) - S_AA_p
        S_AB_m = -S_AB_p
        (rho_m_low, wt_m_low), sab_m_max, s4_min_m = lowdin_proj(S_AA_m, S_AB_m, NA_m, NAB_m, FAB_m, FAA_m)

        real_space[r_lbl] = {
            "C_spin": float(hdm.concurrence(rho_sp)),
            "C_band_gauge": float(hdm.concurrence(rho_bd)),
            "C_proj_plus_raw": float(hdm.concurrence(rho_p_raw)),
            "C_proj_minus_raw": float(hdm.concurrence(rho_m_raw)),
            "C_proj_plus_lowdin": float(hdm.concurrence(rho_p_low)),
            "C_proj_minus_lowdin": float(hdm.concurrence(rho_m_low)),
            "proj_S_AB_max": sab_p_max,
            "proj_S4_min_eig": min(s4_min_p, s4_min_m),
            "P_AB_spin": float(wt_sp),
            "P_AB_band_gauge": float(wt_bd),
            "P_AB_proj_plus_lowdin": float(wt_p_low),
            "P_AB_proj_minus_lowdin": float(wt_m_low),
        }

    return {
        "S_branch_Fock_bits": S_branch_Fock,
        "S_k_plus_bits": S_k_plus_bar,
        "S_k_minus_bits": S_k_minus_bar,
        "S_k_total_bits": S_k_total_bar,
        "I_k_negk_bits": I_k_negk_bits,
        "S_spin_up_Fock_per_k_bits": S_spin_up_per_k,
        "E_N_ferm_BZ_bits": E_N_ferm_BZ,
        "C_ssr_odd_avg": float(np.mean(C_ssr_odd_k[~trim])),
        "EOF_ssr_odd_avg": float(np.mean(EOF_ssr_odd_k[~trim])),
        "EOF_ssr_parity_avg": float(np.mean(EOF_ssr_parity_k[~trim])),
        "p11_avg": float(np.mean(p_11[~trim])),
        "C_pair_BZ_unweighted": C_pair_BZ_unweighted,
        "C_pair_BZ_weighted": C_pair_BZ_weighted,
        "C_2rdm_BZ": C_2rdm_BZ,
        "C_odlro_spin": C_odlro_spin,
        "C_odlro_upper": C_odlro_upper,
        "w_sing_odlro": float(w_sing_odlro),
        "S_odlro_spin_bits": S_odlro_spin_bits,
        "S_odlro_total_bits": S_odlro_total_bits,
        "real_space": real_space,
    }


# =============================================================================
# Section 4.1: No-Go Proof & Topological Wannier Obstruction + Parallel Transport
# =============================================================================

def audit_topological_obstruction() -> dict:
    print("[Part 4] Auditing Berry flux, Wannier spread scaling, and parallel transport...", flush=True)
    # 1) Quantized Berry flux around the 4 TRIMs for G0: A_+ = -1/2 grad(theta_k)
    def loop_berry_flux(kx0: float, ky0: float, radius: float = 0.08, n_pts: int = 400) -> float:
        ths = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        kx = kx0 + radius * np.cos(ths)
        ky = ky0 + radius * np.sin(ths)
        lam = np.sqrt(np.sin(kx) ** 2 + np.sin(ky) ** 2)
        ph = (np.sin(ky) - 1j * np.sin(kx)) / lam
        u = np.stack([np.ones_like(ph), ph], axis=-1) / np.sqrt(2.0)
        # Discrete Wilson loop product of <u_j | u_{j+1}> around closed loop!
        ov = np.sum(np.conj(u) * np.roll(u, -1, axis=0), axis=-1)
        return float(np.sum(np.angle(ov)))  # should be +/- pi!

    trim_fluxes = {
        "Gamma_(0,0)": loop_berry_flux(0.0, 0.0),
        "X_(pi,0)": loop_berry_flux(np.pi, 0.0),
        "Y_(0,pi)": loop_berry_flux(0.0, np.pi),
        "M_(pi,pi)": loop_berry_flux(np.pi, np.pi),
    }

    # 2) Wannier spread <r^2>_+ scaling with Nk for gauges G0, G4, G7, G8!
    spread_scaling = {}
    for Nk in (51, 101, 201, 401, 801):
        kx = np.linspace(-np.pi, np.pi, Nk, endpoint=False)
        KX, KY = np.meshgrid(kx, kx)
        lam = np.sqrt(np.sin(KX) ** 2 + np.sin(KY) ** 2)
        trim = lam <= 1e-14
        ph = np.where(trim, 1.0 + 0j, (np.sin(KY) - 1j * np.sin(KX)) / np.maximum(lam, 1e-15))
        theta = np.angle(ph)
        gauges = {
            "G0": np.zeros_like(KX),
            "G4_C4v": 0.8 * (np.cos(KX) + np.cos(KY)),
            "G7_symm_half": -0.5 * theta,
            "G8_pi_cos": np.pi * np.cos(KX) * np.cos(KY),
        }
        spread_scaling[str(Nk)] = {}
        for gn, phi in gauges.items():
            # Bloch vector u_+(k) = [1, ph]/sqrt(2) * exp(-i phi)
            u0 = np.exp(-1j * phi) / np.sqrt(2.0)
            u1 = ph * np.exp(-1j * phi) / np.sqrt(2.0)
            # Compute Wannier state w(R) by 2D FFT: <r^2> = sum_R (rx^2 + ry^2) |w(R)|^2
            w0 = np.fft.ifft2(u0) * Nk  # normalized sum |w|^2 = 1/2
            w1 = np.fft.ifft2(u1) * Nk
            prob = np.abs(w0) ** 2 + np.abs(w1) ** 2
            prob /= np.sum(prob)
            rx = np.fft.fftfreq(Nk) * Nk
            RX, RY = np.meshgrid(rx, rx)
            r2 = float(np.sum((RX ** 2 + RY ** 2) * prob))
            spread_scaling[str(Nk)][gn] = r2

    # 3) Path-dependent parallel transport test across BZ (Nk = 101)
    Nk_pt = 101
    kx = np.linspace(-np.pi, np.pi, Nk_pt, endpoint=False)
    KX, KY = np.meshgrid(kx, kx)
    lam = np.sqrt(np.sin(KX) ** 2 + np.sin(KY) ** 2)
    ph = np.where(lam <= 1e-14, 1.0 + 0j, (np.sin(KY) - 1j * np.sin(KX)) / np.maximum(lam, 1e-15))
    U0 = np.stack([np.ones_like(ph), ph], axis=-1) / np.sqrt(2.0)  # (Nk, Nk, 2)
    # Reference point at index (25, 25) -> roughly (-pi/2, -pi/2)
    i0, j0 = Nk_pt // 4, Nk_pt // 4
    def pt_from_ref(order: str) -> np.ndarray:
        U_pt = np.zeros_like(U0)
        U_pt[i0, j0] = U0[i0, j0]
        # Walk along axis 0 or 1 with cyclic steps using <u_new|u_old> phase alignment
        def step(vec_ref, vec_new):
            ov = np.vdot(vec_new, vec_ref)
            return vec_new * (ov / abs(ov)) if abs(ov) > 1e-12 else vec_new
        if order == "xy":
            for j in range(j0 + 1, j0 + Nk_pt):
                jj, jp = j % Nk_pt, (j - 1) % Nk_pt
                U_pt[i0, jj] = step(U_pt[i0, jp], U0[i0, jj])
            for j in range(Nk_pt):
                for i in range(i0 + 1, i0 + Nk_pt):
                    ii, ip = i % Nk_pt, (i - 1) % Nk_pt
                    U_pt[ii, j] = step(U_pt[ip, j], U0[ii, j])
        else:
            for i in range(i0 + 1, i0 + Nk_pt):
                ii, ip = i % Nk_pt, (i - 1) % Nk_pt
                U_pt[ii, j0] = step(U_pt[ip, j0], U0[ii, j0])
            for i in range(Nk_pt):
                for j in range(j0 + 1, j0 + Nk_pt):
                    jj, jp = j % Nk_pt, (j - 1) % Nk_pt
                    U_pt[i, jj] = step(U_pt[i, jp], U0[i, jj])
        return U_pt

    U_xy = pt_from_ref("xy")
    U_yx = pt_from_ref("yx")
    # Extract phases relative to U0 and evaluate C_band under both parallel-transport gauges at U=75, V=0.5, n=0.004!
    sol_pt = solve_bdg_clean(75.0, 0.004, 0.5, Nk_pt)
    phi_xy = -np.angle(np.sum(np.conj(U0) * U_xy, axis=-1))
    phi_yx = -np.angle(np.sum(np.conj(U0) * U_yx, axis=-1))
    # Compare phase difference across k where path encloses TRIM (0,0):
    path_diff_max = float(np.max(np.abs(np.exp(2j * phi_xy) - np.exp(2j * phi_yx))))
    m_xy = compute_gi_helicity_metrics(sol_pt, {"r100": np.array([1.0, 0.0])}, phi_p=phi_xy, phi_m=-phi_xy)
    m_yx = compute_gi_helicity_metrics(sol_pt, {"r100": np.array([1.0, 0.0])}, phi_p=phi_yx, phi_m=-phi_yx)

    # 4) Marzari-Vanderbilt-style smooth-gauge Wannier spread minimization (Nk=51)
    # Show that even minimizing <r^2>_+ over smooth periodic phases gives a nontrivial,
    # non-unique spread (prevented from exponential atomic localization by the +/-pi TRIM vortices):
    from scipy.optimize import minimize
    Nk_mv = 51
    kx_mv = np.linspace(-np.pi, np.pi, Nk_mv, endpoint=False)
    KXm, KYm = np.meshgrid(kx_mv, kx_mv)
    lam_mv = np.sqrt(np.sin(KXm) ** 2 + np.sin(KYm) ** 2)
    ph_mv = np.where(lam_mv <= 1e-14, 1.0 + 0j, (np.sin(KYm) - 1j * np.sin(KXm)) / np.maximum(lam_mv, 1e-15))
    rx_mv = np.fft.fftfreq(Nk_mv) * Nk_mv
    RXm, RYm = np.meshgrid(rx_mv, rx_mv)
    R2m = RXm ** 2 + RYm ** 2

    def spread_of_phi(phi_arr):
        u0 = np.exp(-1j * phi_arr) / np.sqrt(2.0)
        u1 = ph_mv * np.exp(-1j * phi_arr) / np.sqrt(2.0)
        w0 = np.fft.ifft2(u0) * Nk_mv
        w1 = np.fft.ifft2(u1) * Nk_mv
        prob = np.abs(w0) ** 2 + np.abs(w1) ** 2
        prob /= np.sum(prob)
        return float(np.sum(R2m * prob))

    # Optimize even C4-symmetric 3-harmonic smooth gauge c1*(cos kx+cos ky) + c2*cos kx*cos ky + c3*(cos 2kx+cos 2ky)
    def phi_ansatz(p):
        return (
            p[0] * (np.cos(KXm) + np.cos(KYm))
            + p[1] * np.cos(KXm) * np.cos(KYm)
            + p[2] * (np.cos(2 * KXm) + np.cos(2 * KYm))
        )

    res_mv0 = minimize(lambda p: spread_of_phi(phi_ansatz(p)), [0.0, 0.0, 0.0], method="BFGS")
    res_mv1 = minimize(lambda p: spread_of_phi(phi_ansatz(p)), [1.2, -0.8, 0.4], method="BFGS")
    sol_mv = solve_bdg_clean(75.0, 0.004, 0.5, Nk_mv)
    m_mv_g0 = compute_gi_helicity_metrics(sol_mv, {"r100": np.array([1.0, 0.0])})
    m_mv_opt0 = compute_gi_helicity_metrics(
        sol_mv, {"r100": np.array([1.0, 0.0])}, phi_p=phi_ansatz(res_mv0.x), phi_m=phi_ansatz(res_mv0.x)
    )

    # 5) Separate Extension: Broken-TRS Zeeman field h_z != 0 -> nonzero interband pairing & nonzero S(H_+ | H_-)!
    # Clearly marked as a separate extension outside the original h_z=0 Hamiltonian.
    zeeman_ext = []
    Nk_z = 51
    sol_z0 = solve_bdg_clean(75.0, 1.875, 0.5, Nk_z)
    KXz, KYz = sol_z0["KX"], sol_z0["KY"]
    lam_z = sol_z0["ssin"]
    trim_z = lam_z <= 1e-14
    ph_z = hdm.helicity_phase(sol_z0["bdg"])
    ep0_z = -2.0 * T_HOP * (np.cos(KXz) + np.cos(KYz))
    mu_z = float(sol_z0["bdg"]["mu"])
    U_z0 = np.zeros((Nk_z, Nk_z, 2, 2), dtype=complex)
    U_z0[..., 0, 0] = 1.0 / np.sqrt(2.0)
    U_z0[..., 1, 0] = ph_z / np.sqrt(2.0)
    U_z0[..., 0, 1] = 1.0 / np.sqrt(2.0)
    U_z0[..., 1, 1] = -ph_z / np.sqrt(2.0)
    # Add random gauge phi_p, phi_m to verify S(H_+ | H_-) is strictly gauge-invariant!
    rng_z = np.random.default_rng(77)
    phi_pz = rng_z.uniform(-np.pi, np.pi, size=(Nk_z, Nk_z))
    phi_mz = rng_z.uniform(-np.pi, np.pi, size=(Nk_z, Nk_z))
    U_zG = U_z0.copy()
    U_zG[..., :, 0] *= np.exp(-1j * phi_pz)[..., None]
    U_zG[..., :, 1] *= np.exp(-1j * phi_mz)[..., None]

    idx_neg_z = (-np.arange(Nk_z)) % Nk_z
    for hz in (0.0, 0.05, 0.15, 0.30, 0.60):
        S_branch_vals_g0, S_branch_vals_gR = [], []
        inter_amp = []
        for i in range(Nk_z):
            for j in range(Nk_z):
                if trim_z[i, j]:
                    continue
                im, jm = idx_neg_z[i], idx_neg_z[j]
                e0 = ep0_z[i, j] - mu_z
                gx_ij = -2.0 * 0.5 * np.sin(KYz[i, j])
                gy_ij = +2.0 * 0.5 * np.sin(KXz[i, j])
                hk = np.array([[e0 + hz, gx_ij - 1j * gy_ij], [gx_ij + 1j * gy_ij, e0 - hz]], dtype=complex)
                hmk = np.array([[e0 + hz, -gx_ij + 1j * gy_ij], [-gx_ij - 1j * gy_ij, e0 - hz]], dtype=complex)
                Dp, Dm = sol_z0["bdg"]["Delta_ks"][i, j, 0], sol_z0["bdg"]["Delta_ks"][i, j, 1]
                Uk0, Umk0 = U_z0[i, j], U_z0[im, jm]
                Dspin = Uk0 @ np.diag([-Dp * np.conj(ph_z[i, j]), +Dm * np.conj(ph_z[i, j])]) @ Umk0.T
                Hbdg = np.block([[hk, Dspin], [Dspin.conj().T, -hmk.T]])
                _, evec = np.linalg.eigh(Hbdg)
                Pocc = evec[:, :2] @ evec[:, :2].conj().T
                N_sp = Pocc[:2, :2].T
                F_sp = Pocc[:2, 2:]
                for U_arr, out_list, is_g0 in ((U_z0, S_branch_vals_g0, True), (U_zG, S_branch_vals_gR, False)):
                    Uk = U_arr[i, j]
                    Umk = U_arr[im, jm]
                    Nb = Uk.T @ N_sp @ Uk.conj()
                    Fb = Uk.conj().T @ F_sp @ Umk.conj()
                    if is_g0:
                        inter_amp.append(abs(Fb[0, 1]))
                    G_p = np.array([[Nb[0, 0], Fb[0, 0]], [np.conj(Fb[0, 0]), 1.0 - Nb[0, 0]]], dtype=complex)
                    nus = np.clip(np.linalg.eigvalsh(G_p).real, 0.0, 1.0)
                    out_list.append(float(np.sum(_h2_bits(nus))))
        s_g0 = 0.5 * float(np.mean(S_branch_vals_g0))
        s_gR = 0.5 * float(np.mean(S_branch_vals_gR))
        zeeman_ext.append({
            "hz": hz,
            "rms_F_interband": float(np.sqrt(np.mean(np.square(inter_amp)))),
            "S_branch_Fock_G0_bits": s_g0,
            "S_branch_Fock_Grand_bits": s_gR,
            "gauge_diff": abs(s_g0 - s_gR),
        })

    return {
        "trim_berry_flux_rad": trim_fluxes,
        "wannier_spread_vs_Nk": spread_scaling,
        "marzari_vanderbilt_Nk51": {
            "r2_G0": spread_of_phi(np.zeros_like(KXm)),
            "r2_opt0": float(res_mv0.fun),
            "params_opt0": res_mv0.x.tolist(),
            "r2_opt1": float(res_mv1.fun),
            "params_opt1": res_mv1.x.tolist(),
            "C_band_r100_G0": m_mv_g0["real_space"]["r100"]["C_band_gauge"],
            "C_band_r100_MVopt0": m_mv_opt0["real_space"]["r100"]["C_band_gauge"],
        },
        "parallel_transport_xy_vs_yx": {
            "max_exp2iphi_diff": path_diff_max,
            "C_band_PT_xy": m_xy["real_space"]["r100"]["C_band_gauge"],
            "C_band_PT_yx": m_yx["real_space"]["r100"]["C_band_gauge"],
            "C_spin": m_xy["real_space"]["r100"]["C_spin"],
        },
        "separate_extension_zeeman_hz": zeeman_ext,
    }


# =============================================================================
# Section 4.2: 12-Gauge Invariance Proof & Comparison Across 4 BZ Conventions
# =============================================================================

def audit_12gauges_and_bz() -> tuple[dict, list[dict]]:
    print("[Part 4] Verifying analytical & numerical invariance across 12 gauges G0..G11 & 4 BZ cells...", flush=True)
    Nk = 401
    sol_0004 = solve_bdg_clean(75.0, 0.004, 0.5, Nk)
    sol_0100 = solve_bdg_clean(30.0, 0.100, 0.5, Nk)
    sol_1875 = solve_bdg_clean(75.0, 1.875, 0.5, Nk)

    KX, KY = sol_0004["KX"], sol_0004["KY"]
    ph = hdm.helicity_phase(sol_0004["bdg"])
    theta = np.angle(ph)
    rng = np.random.default_rng(2026)
    rand_p = rng.uniform(-np.pi, np.pi, size=KX.shape)
    rand_m = rng.uniform(-np.pi, np.pi, size=KX.shape)

    gauge_map = {
        "G0_default": (np.zeros_like(KX), np.zeros_like(KX)),
        "G1_const_pi4": (np.full_like(KX, np.pi / 4.0), np.zeros_like(KX)),
        "G2_odd_sinkx": (np.sin(KX), np.sin(KY)),
        "G3_even_coskx": (0.8 * np.cos(KX), 0.8 * np.cos(KX)),
        "G4_even_C4v": (0.8 * (np.cos(KX) + np.cos(KY)), 0.8 * (np.cos(KX) + np.cos(KY))),
        "G5_rel_even": (0.4 * np.cos(KX), -0.4 * np.cos(KX)),
        "G6_dn_real": (-theta, -theta - np.pi),
        "G7_symm_half": (-0.5 * theta, -0.5 * theta),
        "G8_pi_cos": (np.pi * np.cos(KX) * np.cos(KY), -np.pi * np.cos(KX) * np.cos(KY)),
        "G9_chirality_twist": (0.5 * np.cos(2 * KX) + 0.7 * np.sin(KX + KY), -0.9 * np.cos(KY)),
        "G10_singular_vortex": (theta, -2.0 * theta),
        "G11_arbitrary_random": (rand_p, rand_m),
    }

    r_vecs = {"r100": np.array([1.0, 0.0]), "r110": np.array([1.0, 1.0])}
    rows = []
    summary = {}
    for reg_lbl, sol in [("U75_n0.004", sol_0004), ("U30_n0.100", sol_0100), ("U75_n1.875", sol_1875)]:
        reg_res = {}
        for gname, (pp, pm) in gauge_map.items():
            m = compute_gi_helicity_metrics(sol, r_vecs, phi_p=pp, phi_m=pm)
            row = {
                "regime": reg_lbl,
                "gauge": gname,
                "C_band_r100": m["real_space"]["r100"]["C_band_gauge"],
                "C_spin_r100": m["real_space"]["r100"]["C_spin"],
                "C_proj_p_low_r100": m["real_space"]["r100"]["C_proj_plus_lowdin"],
                "C_proj_m_low_r100": m["real_space"]["r100"]["C_proj_minus_lowdin"],
                "S_k_total_bits": m["S_k_total_bits"],
                "S_spin_up_bits": m["S_spin_up_Fock_per_k_bits"],
                "C_ssr_odd_avg": m["C_ssr_odd_avg"],
                "EOF_ssr_odd_avg": m["EOF_ssr_odd_avg"],
                "C_pair_BZ_unweighted": m["C_pair_BZ_unweighted"],
                "C_pair_BZ_weighted": m["C_pair_BZ_weighted"],
                "C_2rdm_BZ": m["C_2rdm_BZ"],
                "C_odlro_spin": m["C_odlro_spin"],
                "w_sing_odlro": m["w_sing_odlro"],
            }
            rows.append(row)
            reg_res[gname] = row

        # Compute max spread across ALL 12 gauges for each metric:
        spreads = {}
        for key in list(rows[-1].keys())[2:]:
            vals = [reg_res[g][key] for g in gauge_map]
            spreads[key] = float(max(vals) - min(vals))
        summary[reg_lbl] = {"base_G0": reg_res["G0_default"], "max_spread_12gauges": spreads}

    # Check BZ cell invariance at r=(1,0)a across 4 equivalent BZ domains:
    bz_shifts = [(-np.pi, -np.pi), (0.0, 0.0), (-0.5 * np.pi, -0.5 * np.pi), (-np.pi / 3.0, -np.pi / 4.0)]
    bz_vals = []
    for kx0, ky0 in bz_shifts:
        kx_s = np.linspace(kx0, kx0 + 2.0 * np.pi, Nk, endpoint=False)
        ky_s = np.linspace(ky0, ky0 + 2.0 * np.pi, Nk, endpoint=False)
        KXs, KYs = np.meshgrid(kx_s, ky_s)
        ss_s = np.sqrt(np.sin(KXs) ** 2 + np.sin(KYs) ** 2)
        eps_s = np.empty((Nk, Nk, 2))
        cos_s = np.cos(KXs) + np.cos(KYs)
        eps_s[..., 0] = -2.0 * T_HOP * cos_s - 2.0 * 0.5 * ss_s
        eps_s[..., 1] = -2.0 * T_HOP * cos_s + 2.0 * 0.5 * ss_s
        bdg_s = fs.bdg_dict(sol_0004["x"], eps_s, KXs, KYs, ss_s)
        sol_s = {**sol_0004, "KX": KXs, "KY": KYs, "ssin": ss_s, "eps": eps_s, "bdg": bdg_s}
        m_s = compute_gi_helicity_metrics(sol_s, {"r100": np.array([1.0, 0.0])})
        bz_vals.append(m_s)
    bz_spread = {
        k: float(max(v[k] for v in bz_vals) - min(v[k] for v in bz_vals))
        for k in ("S_k_total_bits", "EOF_ssr_odd_avg", "E_N_ferm_BZ_bits", "C_pair_BZ_weighted", "C_odlro_spin")
    }
    bz_spread["C_proj_plus_lowdin_r100"] = float(
        max(v["real_space"]["r100"]["C_proj_plus_lowdin"] for v in bz_vals)
        - min(v["real_space"]["r100"]["C_proj_plus_lowdin"] for v in bz_vals)
    )

    # Analytical & numerical benchmark checks (10-point validation: T=inf, V_SO=0, Nk convergence):
    # 1) T=inf unentangled mixed product state (N_spin = 0.5 I_2, F_spin = 0, i.e. n0=n1=0.5, b0=b1=0):
    KX0, KY0, ss0 = sol_0004["KX"], sol_0004["KY"], sol_0004["ssin"]
    sol_Tinf = {
        **sol_0004,
        "sc": False,
        "bdg": {
            "Delta_ks": np.zeros((Nk, Nk, 2)), "E_ks": np.ones((Nk, Nk, 2)),
            "u_ks": np.full((Nk, Nk, 2), np.sqrt(0.5)), "v_ks": np.full((Nk, Nk, 2), 0.0),
            # Wait: to set n0=n1=0.5 and F=0 (classical T=inf mixture), pass direct correlator via v_ks=sqrt(0.5), u_ks=0?
            # Wait: compute_gi_helicity_metrics computes b_ks = u_ks * conj(v_ks) and n = |v|^2!
            # Setting u_ks=0, v_ks=sqrt(0.5) gives n0=n1=0.5 and b_ks=0 (exact T=inf N_k=0.5 I, F_k=0)!
            "KX": KX0, "KY": KY0, "epsilon_ks": sol_0004["eps"], "sqrt_sin": ss0,
            "Delta0": 0.0, "DeltaS": 0.0, "mu": 0.0,
        },
    }
    sol_Tinf["bdg"]["u_ks"][:] = 0.0
    sol_Tinf["bdg"]["v_ks"][:] = np.sqrt(0.5)
    m_Tinf = compute_gi_helicity_metrics(sol_Tinf, {"r100": np.array([1.0, 0.0]), "r025": np.array([0.25, 0.0])})

    # 2) V_SO = 0 pure spin-singlet BCS limit (U=75, n=1.875, V_SO=0):
    sol_v0 = solve_bdg_clean(75.0, 1.875, 0.0, 201)
    m_v0 = compute_gi_helicity_metrics(sol_v0, {"r100": np.array([1.0, 0.0])})

    # 3) Nk grid convergence across (101, 201, 401, 801) at (U=75, n=0.004, V=0.5) & nodal critical (U=90, n=7/9, V=1.15):
    conv_checks = {}
    for reg_lbl, U_c, n_c, V_c in [
        ("U75_n0.004_V0.5", 75.0, 0.004, 0.5),
        ("U90_nstar_V1.15", 90.0, 7.0 / 9.0, 1.15),
    ]:
        conv_rows = []
        for Nk_c in (101, 201, 401, 801):
            sol_c = solve_bdg_clean(U_c, n_c, V_c, Nk_c)
            mc = compute_gi_helicity_metrics(sol_c, {"r100": np.array([1.0, 0.0])})
            conv_rows.append({
                "Nk": Nk_c,
                "eGS": sol_c["eGS"],
                "C_spin_100": mc["real_space"]["r100"]["C_spin"],
                "C_proj_p_low_100": mc["real_space"]["r100"]["C_proj_plus_lowdin"],
                "S_k_total_bits": mc["S_k_total_bits"],
                "E_N_ferm_BZ_bits": mc["E_N_ferm_BZ_bits"],
                "EOF_ssr_odd_avg": mc["EOF_ssr_odd_avg"],
                "C_pair_BZ_weighted": mc["C_pair_BZ_weighted"],
                "C_2rdm_BZ": mc["C_2rdm_BZ"],
                "C_odlro_spin": mc["C_odlro_spin"],
            })
        conv_checks[reg_lbl] = conv_rows

    return {
        "regimes": summary,
        "bz_cell_spread": bz_spread,
        "T_inf_check": {
            "C_spin_100": m_Tinf["real_space"]["r100"]["C_spin"],
            "C_spin_025": m_Tinf["real_space"]["r025"]["C_spin"],
            "C_proj_p_low_100": m_Tinf["real_space"]["r100"]["C_proj_plus_lowdin"],
            "C_proj_p_low_025": m_Tinf["real_space"]["r025"]["C_proj_plus_lowdin"],
            "C_ssr_odd_avg": m_Tinf["C_ssr_odd_avg"],
            "C_pair_BZ_weighted": m_Tinf["C_pair_BZ_weighted"],
            "C_2rdm_BZ": m_Tinf["C_2rdm_BZ"],
            "C_odlro_spin": m_Tinf["C_odlro_spin"],
            "E_N_ferm_BZ_bits": m_Tinf["E_N_ferm_BZ_bits"],
        },
        "VSO_0_BCS_check": {
            "S_k_total_bits": m_v0["S_k_total_bits"],
            "S_spin_up_bits": m_v0["S_spin_up_Fock_per_k_bits"],
            "C_pair_BZ_weighted": m_v0["C_pair_BZ_weighted"],
            "C_odlro_spin": m_v0["C_odlro_spin"],
            "C_spin_100": m_v0["real_space"]["r100"]["C_spin"],
            "C_proj_p_low_100": m_v0["real_space"]["r100"]["C_proj_plus_lowdin"],
        },
        "nk_convergence": conv_checks,
    }, rows


# =============================================================================
# Section 4.3: QPT & Crossover Benchmarks (V_SO, n, U)
# =============================================================================

def _derivs(x: np.ndarray, y: np.ndarray) -> dict:
    d1 = np.gradient(y, x, edge_order=2)
    d2 = np.gradient(d1, x, edge_order=2)
    # Interior peak excluding 1 boundary index
    idx = int(np.argmax(np.abs(d2[1:-1]))) + 1
    return {
        "d1": d1.tolist(), "d2": d2.tolist(),
        "x_peak": float(x[idx]), "max_abs_d2": float(abs(d2[idx])), "d2_peak": float(d2[idx]),
    }


def audit_qpts_and_crossovers() -> tuple[dict, list[dict], list[dict]]:
    print("[Part 4] Running QPT & Crossover sweeps (V_SO at U=90, full filling n, normal Lifshitz, U onset)...", flush=True)
    Nk = 401
    r_vecs = {"r100": np.array([1.0, 0.0]), "r025": np.array([0.25, 0.0])}

    # --- Sweep 1: U=90, n=7/9 Nodal QPT vs V_SO in [0.0, 1.60] ---
    Vs_u90 = np.round(np.concatenate([np.arange(0.0, 1.06, 0.05), np.arange(1.08, 1.41, 0.02), np.arange(1.44, 1.61, 0.04)]), 4)
    rows_u90_nstar = []
    prev = None
    for V in Vs_u90:
        sol = solve_bdg_clean(90.0, 7.0 / 9.0, float(V), Nk, prev=prev)
        prev = sol["x"] if sol["sc"] else None
        m = compute_gi_helicity_metrics(sol, r_vecs)
        rows_u90_nstar.append({
            "V_SO": float(V), "sc": sol["sc"], "D0": float(sol["bdg"]["Delta0"]), "DS": float(sol["bdg"]["DeltaS"]),
            "E_min_qp": float(np.min(sol["bdg"]["E_ks"])), "eGS": sol["eGS"],
            "C_spin_100": m["real_space"]["r100"]["C_spin"],
            "C_spin_025": m["real_space"]["r025"]["C_spin"],
            "C_band_025": m["real_space"]["r025"]["C_band_gauge"],
            "C_proj_p_low_100": m["real_space"]["r100"]["C_proj_plus_lowdin"],
            "C_proj_m_low_100": m["real_space"]["r100"]["C_proj_minus_lowdin"],
            "S_k_total_bits": m["S_k_total_bits"],
            "I_k_negk_bits": m["I_k_negk_bits"],
            "S_k_plus_bits": m["S_k_plus_bits"],
            "S_k_minus_bits": m["S_k_minus_bits"],
            "S_spin_up_bits": m["S_spin_up_Fock_per_k_bits"],
            "E_N_ferm_BZ_bits": m["E_N_ferm_BZ_bits"],
            "EOF_ssr_odd_avg": m["EOF_ssr_odd_avg"],
            "C_pair_BZ_unweighted": m["C_pair_BZ_unweighted"],
            "C_pair_BZ_weighted": m["C_pair_BZ_weighted"],
            "C_2rdm_BZ": m["C_2rdm_BZ"],
            "C_odlro_spin": m["C_odlro_spin"],
            "w_sing_odlro": m["w_sing_odlro"],
            "P_AB_spin_100": m["real_space"]["r100"]["P_AB_spin"],
            "P_AB_proj_p_100": m["real_space"]["r100"]["P_AB_proj_plus_lowdin"],
        })

    # Compute derivatives on U90_nstar:
    V_arr = np.array([r["V_SO"] for r in rows_u90_nstar])
    u90_nstar_derivs = {
        col: _derivs(V_arr, np.array([r[col] for r in rows_u90_nstar]))
        for col in ("eGS", "C_spin_100", "C_spin_025", "C_band_025", "C_proj_p_low_100", "C_proj_m_low_100",
                    "S_k_total_bits", "S_k_minus_bits", "S_spin_up_bits", "E_N_ferm_BZ_bits", "EOF_ssr_odd_avg",
                    "C_pair_BZ_weighted", "C_2rdm_BZ", "C_odlro_spin", "w_sing_odlro")
    }

    # --- Sweep 2: U=90, n=0.30 (spurious band ESD test) vs V_SO ---
    Vs_03 = np.round(np.arange(0.80, 1.56, 0.04), 4)
    rows_u90_n03 = []
    prev = None
    for V in Vs_03:
        sol = solve_bdg_clean(90.0, 0.30, float(V), Nk, prev=prev)
        prev = sol["x"] if sol["sc"] else None
        m = compute_gi_helicity_metrics(sol, r_vecs)
        rows_u90_n03.append({
            "V_SO": float(V), "sc": sol["sc"], "eGS": sol["eGS"],
            "C_spin_100": m["real_space"]["r100"]["C_spin"],
            "C_spin_025": m["real_space"]["r025"]["C_spin"],
            "C_band_025": m["real_space"]["r025"]["C_band_gauge"],
            "C_proj_p_low_100": m["real_space"]["r100"]["C_proj_plus_lowdin"],
            "S_k_total_bits": m["S_k_total_bits"],
            "S_spin_up_bits": m["S_spin_up_Fock_per_k_bits"],
            "EOF_ssr_odd_avg": m["EOF_ssr_odd_avg"],
            "C_pair_BZ_weighted": m["C_pair_BZ_weighted"],
            "C_odlro_spin": m["C_odlro_spin"],
        })
    V03_arr = np.array([r["V_SO"] for r in rows_u90_n03])
    u90_n03_derivs = {
        col: _derivs(V03_arr, np.array([r[col] for r in rows_u90_n03]))
        for col in ("eGS", "C_spin_100", "C_band_025", "C_proj_p_low_100", "S_k_total_bits",
                    "EOF_ssr_odd_avg", "C_pair_BZ_weighted", "C_odlro_spin")
    }

    # --- Sweep 3: Normal-State Dirac-Lifshitz & van Hove vs V_SO at fixed n=0.20, 0.45, and 1.00 ---
    # Notice at U_eff repulsive / Delta=0, what happens as V_SO crosses band-splitting Lifshitz/Dirac points?!
    Vs_nrm = np.round(np.arange(0.0, 2.21, 0.05), 4)
    rows_nrm_lifshitz = []
    for n_test in (0.20, 0.45, 1.00):
        sub_r = []
        for V in Vs_nrm:
            sk, ssin, eps, KX, KY, _ = fs.make_grid(Nk, t=T_HOP, Vso=float(V), periodic=True)
            nrm = fs.normal_state(eps, n_test)
            muN = nrm["mu"]
            xi = eps - muN
            sol_nrm = {
                "sc": False, "x": np.array([0.0, 0.0, muN]), "muN": float(muN), "eGS": float(nrm["e"]),
                "eps": eps, "KX": KX, "KY": KY, "ssin": ssin,
                "bdg": {"Delta_ks": np.zeros_like(eps), "E_ks": np.clip(np.abs(xi), 1e-12, None),
                        "u_ks": np.where(xi > 0, 1.0, 0.0), "v_ks": np.where(xi < 0, 1.0, 0.0),
                        "KX": KX, "KY": KY, "epsilon_ks": eps, "sqrt_sin": ssin,
                        "Delta0": 0.0, "DeltaS": 0.0, "mu": float(muN)},
            }
            m = compute_gi_helicity_metrics(sol_nrm, {"r100": np.array([1.0, 0.0])})
            sub_r.append({
                "n": n_test, "V_SO": float(V), "muN": float(muN), "eN": float(nrm["e"]),
                "n_plus": float(np.mean(sol_nrm["bdg"]["v_ks"][..., 0] ** 2)),
                "n_minus": float(np.mean(sol_nrm["bdg"]["v_ks"][..., 1] ** 2)),
                "C_spin_100": m["real_space"]["r100"]["C_spin"],
                "C_proj_p_low_100": m["real_space"]["r100"]["C_proj_plus_lowdin"],
                "C_proj_m_low_100": m["real_space"]["r100"]["C_proj_minus_lowdin"],
                "S_spin_up_bits": m["S_spin_up_Fock_per_k_bits"],
            })
        Va = np.array([r["V_SO"] for r in sub_r])
        rows_nrm_lifshitz.append({
            "n": n_test,
            "rows": sub_r,
            "derivs": {c: _derivs(Va, np.array([r[c] for r in sub_r]))
                       for c in ("eN", "n_minus", "C_spin_100", "C_proj_p_low_100", "S_spin_up_bits")},
        })

    # --- Sweep 4: Full Filling Sweep n in [0.0005, 1.96] at U=75, V_SO=0.5 ---
    # Covers BCS-BEC crossover (n=0.0005..0.05), lower SC exit (n~0.25), normal Lifshitz/Dirac (n=0.3..0.98),
    # upper SC onset (n~0.99), and main SC dome (n=1.0..1.95)!
    ns_full = np.unique(np.round(np.concatenate([
        np.array([0.0005, 0.001, 0.002, 0.004, 0.007, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20, 0.23, 0.25, 0.27]),
        np.arange(0.30, 1.961, 0.05),
        np.array([0.88, 0.92, 0.96, 0.98, 1.02]),
    ]), 4))
    rows_filling = []
    prev = None
    for n in ns_full:
        sol = solve_bdg_clean(75.0, float(n), 0.5, Nk, prev=prev)
        prev = sol["x"] if sol["sc"] else None
        m = compute_gi_helicity_metrics(sol, {"r100": np.array([1.0, 0.0])})
        E_min_band = float(np.min(sol["eps"]))
        rows_filling.append({
            "n": float(n), "sc": sol["sc"], "mu": float(sol["bdg"]["mu"]), "muN": float(sol["muN"]),
            "mu_minus_Emin": float(sol["bdg"]["mu"] - E_min_band),
            "D0": float(sol["bdg"]["Delta0"]), "DS": float(sol["bdg"]["DeltaS"]),
            "gap_rms": float(np.sqrt(np.mean(sol["bdg"]["Delta_ks"] ** 2))) if sol["sc"] else 0.0,
            "eGS": sol["eGS"],
            "n_minus": float(np.mean(np.abs(sol["bdg"]["v_ks"][..., 1]) ** 2)),
            "C_spin_100": m["real_space"]["r100"]["C_spin"],
            "C_proj_p_low_100": m["real_space"]["r100"]["C_proj_plus_lowdin"],
            "C_proj_m_low_100": m["real_space"]["r100"]["C_proj_minus_lowdin"],
            "S_k_total_bits": m["S_k_total_bits"],
            "S_k_plus_bits": m["S_k_plus_bits"],
            "S_k_minus_bits": m["S_k_minus_bits"],
            "S_spin_up_bits": m["S_spin_up_Fock_per_k_bits"],
            "E_N_ferm_BZ_bits": m["E_N_ferm_BZ_bits"],
            "EOF_ssr_odd_avg": m["EOF_ssr_odd_avg"],
            "C_pair_BZ_weighted": m["C_pair_BZ_weighted"],
            "C_2rdm_BZ": m["C_2rdm_BZ"],
            "C_odlro_spin": m["C_odlro_spin"],
            "w_sing_odlro": m["w_sing_odlro"],
            "P_AB_spin_100": m["real_space"]["r100"]["P_AB_spin"],
            "P_AB_proj_p_100": m["real_space"]["r100"]["P_AB_proj_plus_lowdin"],
        })
    n_arr = np.array([r["n"] for r in rows_filling])
    filling_derivs = {
        col: _derivs(n_arr, np.array([r[col] for r in rows_filling]))
        for col in ("eGS", "C_spin_100", "C_proj_p_low_100", "S_k_total_bits",
                    "S_spin_up_bits", "E_N_ferm_BZ_bits", "EOF_ssr_odd_avg",
                    "C_pair_BZ_weighted", "C_2rdm_BZ", "C_odlro_spin")
    }

    # --- Sweep 5: Interaction Sweep U/t in [10, 140] at n=0.004 (SC onset near U~93) & n=1.875 ---
    Us = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 82.0, 86.0, 90.0, 93.0, 96.0, 102.0, 110.0, 120.0, 140.0]
    u_sweeps = {}
    for n_test in (0.004, 1.875):
        sub_u = []
        prev = None
        for U in Us:
            sol = solve_bdg_clean(float(U), n_test, 0.5, Nk, prev=prev)
            prev = sol["x"] if sol["sc"] else None
            m = compute_gi_helicity_metrics(sol, {"r100": np.array([1.0, 0.0]), "r025": np.array([0.25, 0.0])})
            sub_u.append({
                "U": float(U), "n": n_test, "sc": sol["sc"], "eGS": sol["eGS"],
                "gap_rms": float(np.sqrt(np.mean(sol["bdg"]["Delta_ks"] ** 2))) if sol["sc"] else 0.0,
                "C_spin_100": m["real_space"]["r100"]["C_spin"],
                "C_proj_p_low_100": m["real_space"]["r100"]["C_proj_plus_lowdin"],
                "S_k_total_bits": m["S_k_total_bits"],
                "S_spin_up_bits": m["S_spin_up_Fock_per_k_bits"],
                "E_N_ferm_BZ_bits": m["E_N_ferm_BZ_bits"],
                "EOF_ssr_odd_avg": m["EOF_ssr_odd_avg"],
                "C_pair_BZ_weighted": m["C_pair_BZ_weighted"],
                "C_2rdm_BZ": m["C_2rdm_BZ"],
                "C_odlro_spin": m["C_odlro_spin"],
            })
        Ua = np.array([r["U"] for r in sub_u])
        u_sweeps[str(n_test)] = {
            "rows": sub_u,
            "derivs": {c: _derivs(Ua, np.array([r[c] for r in sub_u]))
                       for c in ("eGS", "C_spin_100", "S_k_total_bits", "E_N_ferm_BZ_bits", "EOF_ssr_odd_avg", "C_pair_BZ_weighted", "C_odlro_spin")},
        }

    return {
        "u90_nstar": {"rows": rows_u90_nstar, "derivs": u90_nstar_derivs},
        "u90_n03": {"rows": rows_u90_n03, "derivs": u90_n03_derivs},
        "normal_lifshitz_vso": rows_nrm_lifshitz,
        "filling_full": rows_filling,
        "filling_derivs": filling_derivs,
        "interaction_u_sweeps": u_sweeps,
    }, rows_u90_nstar, rows_filling


def main() -> int:
    t0 = time.time()
    os.makedirs(os.path.join(HERE, "data", "csv"), exist_ok=True)

    topo = audit_topological_obstruction()
    gauge_sum, gauge_rows = audit_12gauges_and_bz()
    qpts, rows_u90, rows_fill = audit_qpts_and_crossovers()

    for fname, rows in [
        ("part4_gauge_test_12gauges.csv", gauge_rows),
        ("part4_qpt_vso_u90_nstar.csv", rows_u90),
        ("part4_filling_lifshitz_sc.csv", rows_fill),
    ]:
        if rows:
            with open(os.path.join(HERE, "data", "csv", fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    payload = {
        "meta": {"elapsed_sec": round(time.time() - t0, 2)},
        "topological_obstruction": topo,
        "gauge_invariance_12gauges": gauge_sum,
        "qpts_and_crossovers": qpts,
    }
    out_json = os.path.join(HERE, "data", "part4_gauge_invariant_helicity_audit.json")
    with open(out_json, "w") as f:
        json.dump(payload, f)
    print(f"[Part 4] Saved {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
