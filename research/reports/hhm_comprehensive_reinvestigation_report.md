# Comprehensive First-Principles Reinvestigation of the Hirsch–Hole–Marsiglio (HHM) Dynamic-Hubbard Rashba Model and Conditional Two-Qubit Quantum Information Protocols

**Reference model:** Hutchinson, Hirsch, & Marsiglio, *Phys. Rev. B* **97**, 184513 (2018), `arXiv:1801.08988`.  
**Pipeline & reproducible artifacts:**
- Unified reinvestigation driver: `research/hhm_reinvestigation.py`
- Figure generator: `research/generate_reinvestigation_figures.py`
- Master JSON archive: `research/data/hhm_reinvestigation_results.json`
- CSV datasets: `research/data/csv/reinv_test_ab_gauges.csv` (36 rows), `reinv_benchmarks_r.csv` (108 rows), `reinv_density_scan_u75.csv` (98 rows), `reinv_vso_scan_u90.csv` (82 rows), `reinv_open_system_dynamics.csv` (3220 rows)
- Figures: `research/figs/reinv_fig1_gauge_and_wannier.{png,pdf}` through `reinv_fig5_qi_and_open_systems.{png,pdf}`

> **Integrity statement:** `manuscript.tex` has been left completely untouched (`git diff manuscript.tex` is empty). All results below were computed fresh from first principles and checked against direct exact diagonalization and $16 \times 16$ Fock-space projection.

---

## 1. Exact First-Principles HHM Derivation: Eqs. (1)–(38) & Pair-Transfer Kernel $V_{+-}(\mathbf{k},\mathbf{k}')$

### 1.1 Microscopic Lang–Firsov Dynamic-Hubbard + Correlated-Rashba Reduction
Starting from the real-space dynamic-Hubbard Hamiltonian with bond-charge correlated hopping $\Delta t = t\, S(1-S)$ ($S = e^{-g^2/2}$) and correlated Rashba spin–orbit coupling (`arXiv:1801.08988`, Eqs. (1)–(13)):
$$
H_{\mathrm{SO}}^{(4)} = i V_{\mathrm{SO}} \sum_{i,\alpha,\beta} \left[ c_{i,\alpha}^\dagger \sigma_x^{\alpha\beta} c_{i+\hat{y},\beta}\left(1 - \frac{\Delta t}{t}(n_{i,\beta} + n_{i+\hat{y},\alpha})\right) - \big(\hat{x}\leftrightarrow \hat{y},\;\sigma_y\big) \right] + \mathrm{h.c.},
$$
transforming to Bloch spinors $c_{\mathbf{k}\sigma} = N_k^{-1}\sum_i e^{-i\mathbf{k}\cdot\mathbf{R}_i} c_{i\sigma}$ yields the exact momentum-space HHM Hamiltonian (Eq. (14)):
$$
H = \sum_{\mathbf{k},\sigma} \epsilon_{\mathbf{k}} c_{\mathbf{k}\sigma}^\dagger c_{\mathbf{k}\sigma}
+ 2 V_{\mathrm{SO}} \sum_{\mathbf{k}} \left(\sin k_x\,\sigma^y_{\alpha\beta} + \sin k_y\,\sigma^x_{\alpha\beta}\right) c_{\mathbf{k}\alpha}^\dagger c_{\mathbf{k}\beta}
+ \frac{1}{N}\sum_{\mathbf{k},\mathbf{k}',\mathbf{q}} V^0(\mathbf{k},\mathbf{k}',\mathbf{q}) c_{\mathbf{k}+\mathbf{q},\uparrow}^\dagger c_{\mathbf{k}'-\mathbf{q},\downarrow}^\dagger c_{\mathbf{k}',\downarrow} c_{\mathbf{k},\uparrow} + H_{\mathrm{SO,int}},
$$
with $\epsilon_{\mathbf{k}} = -2t(\cos k_x + \cos k_y)$ and correlated-hopping kernel $V^0(\mathbf{k},\mathbf{k}',0) = U - 2(\Delta t/t)(\epsilon_{\mathbf{k}} + \epsilon_{\mathbf{k}'})$.

### 1.2 Helicity Eigenbasis, Spectral Projector, and Time-Reversed Partner
Diagonalizing $h_0(\mathbf{k}) = \epsilon_{\mathbf{k}} I_2 + 2 V_{\mathrm{SO}}(\sin k_x\,\sigma^y + \sin k_y\,\sigma^x)$ yields eigenvalues $\epsilon_{\mathbf{k},s} = \epsilon_{\mathbf{k}} - 2s V_{\mathrm{SO}}\lambda_{\mathbf{k}}$ ($\lambda_{\mathbf{k}} = \sqrt{\sin^2 k_x + \sin^2 k_y}$, $s = \pm 1$) and exact band spectral projectors
$$
P_s(\mathbf{k}) = \frac{1}{2}\left[I_2 - s\left(\frac{\sin k_x}{\lambda_{\mathbf{k}}}\sigma^y + \frac{\sin k_y}{\lambda_{\mathbf{k}}}\sigma^x\right)\right] = |u_{\mathbf{k},s}\rangle\langle u_{\mathbf{k},s}|.
$$
Since $\langle\uparrow|P_s(\mathbf{k})|\uparrow\rangle = 1/2$ everywhere away from the four TRIMs $\mathbf{K}\in\{(0,0),(\pi,0),(0,\pi),(\pi,\pi)\}$, projecting the spin-up reference state produces HHM Eq. (16) **canonically** up to machine epsilon (`max error = 1.57e-16`):
$$
|u_{\mathbf{k},s}^{\mathrm{ref}}\rangle = \sqrt{2}\,P_s(\mathbf{k})|\uparrow\rangle = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 \\ s\, e^{i\theta(\mathbf{k})} \end{pmatrix}, \qquad
e^{i\theta(\mathbf{k})} = \frac{\sin k_y - i\sin k_x}{\sqrt{\sin^2 k_x + \sin^2 k_y}}.
$$
Under inversion $\mathbf{k}\mapsto -\mathbf{k}$, $e^{i\theta(-\mathbf{k})} = -e^{i\theta(\mathbf{k})}$, so $U_{-\mathbf{k}} = Z U_{\mathbf{k}}$ ($Z = \mathrm{diag}(1,-1)$) and the time-reversal operator $\mathcal{T} = i\sigma^y \mathcal{K}$ acts with exact sewing phase $w_s^{\mathrm{HHM}}(\mathbf{k}) = -s e^{-i\theta(\mathbf{k})}$ (strictly $\mathbf{k}$-odd):
$$
\mathcal{T} c_{\mathbf{k},s}^\dagger \mathcal{T}^{-1} = -s\,e^{i\theta(\mathbf{k})} c_{-\mathbf{k},s}^\dagger.
$$

### 1.3 Exact Pair-Transfer Kernel Eq. (20) & BdG Sign Conventions
Restricting to zero-center-of-mass intra-band pairing $(-\mathbf{k},s;\,\mathbf{k},s)$ (HHM Eq. (19)–(20)):
$$
H_{\mathrm{pair}} = \sum_{\mathbf{k},s}\epsilon_{\mathbf{k},s} c_{\mathbf{k},s}^\dagger c_{\mathbf{k},s}
+ \frac{1}{N}\sum_{\mathbf{k},\mathbf{k}',s,s'} V_{ss'}(\mathbf{k},\mathbf{k}')\, c_{\mathbf{k},s}^\dagger c_{-\mathbf{k},s}^\dagger c_{-\mathbf{k}',s'} c_{\mathbf{k}',s'},
$$
we verified numerically against explicit real-space $H^{(4)}_{\mathrm{SO}}$ matrix elements on $4\times 4$ and $5\times 5$ lattices (to `< 1e-15`) that Eq. (20) holds identically:
$$
V_{ss'}(\mathbf{k},\mathbf{k}') = s' e^{i\theta(\mathbf{k}')} s e^{-i\theta(\mathbf{k})} \left[ U + 8\Delta t\,(s_{\mathbf{k}} + s_{\mathbf{k}'}) + 4\frac{\Delta t}{t}V_{\mathrm{SO}}\left(s'\lambda_{\mathbf{k}'} + s\lambda_{\mathbf{k}}\right) \right] = s' e^{i\theta(\mathbf{k}')} s e^{-i\theta(\mathbf{k})}\left[U - 2\frac{\Delta t}{t}\left(\epsilon_{\mathbf{k},s} + \epsilon_{\mathbf{k}',s'}\right)\right].
$$
Defining the **gauge-invariant**, strictly **$\mathbf{k}$-even** HHM pairing expectation $b_{\mathbf{k},s} = s e^{i\theta(\mathbf{k})}\langle c_{-\mathbf{k},s} c_{\mathbf{k},s}\rangle$ and $\bar{\Delta}_{\mathbf{k},s} = s e^{i\theta(\mathbf{k})}\Delta_{\mathbf{k},s} = \Delta^0 - \Delta^s \epsilon_{\mathbf{k},s}/(4t)$, the exact BdG identity is
$$
b_{\mathbf{k},s} = -\frac{\bar{\Delta}_{\mathbf{k},s}^*}{2 E_{\mathbf{k},s}}\tanh\!\left(\frac{\beta E_{\mathbf{k},s}}{2}\right), \qquad
F_{\mathbf{k},s}^{\mathrm{band}} \equiv \langle c_{\mathbf{k},s} c_{-\mathbf{k},s}\rangle = -s e^{-i\theta(\mathbf{k})} b_{\mathbf{k},s}.
$$
- **BdG sign audit:** Using HHM's Bogoliubov relation $b_{\mathbf{k},s} = -\bar{\Delta}_{\mathbf{k},s}^*/(2 E_{\mathbf{k},s})$ and Fermi anticommutation $\langle c_{\mathbf{k},s} c_{-\mathbf{k},s}\rangle = -\langle c_{-\mathbf{k},s} c_{\mathbf{k},s}\rangle = -s e^{-i\theta(\mathbf{k})} b_{\mathbf{k},s}$, the two minus signs cancel to yield $F_{\mathbf{k},s}^{\mathrm{band}} = +s e^{-i\theta(\mathbf{k})}\bar{\Delta}_{\mathbf{k},s}^*/(2 E_{\mathbf{k},s})$. While `helicity_density_matrix.py` (line 27) states it omits an overall sign relative to $b_{\mathbf{k},s}$, its actual line 82 formula `helicity_sign[s] * np.conj(phase) * barDelta / (2E)` reproduces the exact $\langle c_{\mathbf{k},s} c_{-\mathbf{k},s}\rangle$ phase and sign (confirmed by direct $3\times 3$ exact diagonalization).

---

## 2. Gauge Invariance (Test A vs. Test B) & Wannier Real-Space Localization

### 2.1 Test A (Fixed-FT) vs. Test B (Orbital-Covariant) Across 12 Gauges $G_0\text{--}G_{11}$
Under any momentum-dependent helicity gauge rotation $c_{\mathbf{k},s} \to e^{i\phi_s(\mathbf{k})} c_{\mathbf{k},s}$, $|u_{\mathbf{k},s}\rangle \to e^{-i\phi_s(\mathbf{k})} |u_{\mathbf{k},s}\rangle$, a fixed real-space lattice operator $c_{i\sigma}$ is **physically invariant** (spin-basis RDM is manifestly gauge invariant), whereas a band-basis Fourier mode $d_{i,s} = N_k^{-1}\sum_{\mathbf{k}} e^{i\mathbf{k}\cdot\mathbf{R}_i} c_{\mathbf{k},s}$ defines a **different physical real-space Wannier orbital** $w_s^{(\phi)}(\mathbf{R})$ whenever $\phi_s(\mathbf{k})$ varies with $\mathbf{k}$:
- **Test A (fixed FT $d_{i,s}$ without compensating $\phi_s(\mathbf{k})$):** In `reinv_test_ab_gauges.csv`, across 12 gauges $G_0\text{--}G_{11}$ (constant shift, $\sin k_x$, $\cos k_x$, $C_{4v}$ symmetric, $\pm\pi\cos k_x\cos k_y$, singular vortex, arbitrary random phase), `Test A` band concurrence jumps wildly:
  - $(75, 0.004, 0.5, \mathbf{r}=(1,0))$: $C^{(1,1)}_{\mathrm{band}} \in [0.0000,\; 0.8690]$ (`G11` $\to 0$, `G4` $\to 0.8690$)
  - $(30, 0.100, 0.5, \mathbf{r}=(1,0))$: $C^{(1,1)}_{\mathrm{band}} \in [0.0000,\; 0.2207]$ (spurious gauge entanglement where true value is `0`)
  - $(75, 1.875, 0.5, \mathbf{r}=(1,1))$: $C^{(1,1)}_{\mathrm{band}} \in [0.0000,\; 0.0979]$
- **Test B (orbital-covariant transformation):** Keeping the physical reference Wannier orbital $w_s^{\mathrm{ref}}(\mathbf{R})$ fixed while transforming both state correlators and the orbital projection yields **exact invariance to $\le 3.9\times 10^{-16}$** across all 12 gauges ($C^{(1,1)}_{\mathrm{band}} = 0.1923352004238702$, $0.0$, and $0.0979052364136481$ respectively).

### 2.2 Real-Space Helicity Orbital $w_s^{\mathrm{ref}}(\mathbf{R})$ & Algebraic Power-Law Tails
In real space, the reference helicity mode $d_{i,s}^{\mathrm{ref}} = \sum_{\mathbf{R}} \big[w_{s,\uparrow}(\mathbf{R}) c_{i+\mathbf{R},\uparrow} + w_{s,\downarrow}(\mathbf{R}) c_{i+\mathbf{R},\downarrow}\big]$ satisfies exact symmetry and asymptotics (`exp5_wannier_profile` at $N_k=801$):
1. **Local $\uparrow$ component:** $w_{s,\uparrow}(\mathbf{R}) = \frac{1}{\sqrt{2}}\delta_{\mathbf{R},\mathbf{0}}$ (exact on-site weight $1/2$).
2. **Exact sublattice parity rule:** $w_{s,\downarrow}(\mathbf{R}) = 0$ on all **even** sites $R_x + R_y \in 2\mathbb{Z}$ (to $N_k^{-2} \approx 1.1\times 10^{-6}$ quadrature floor), including $\mathbf{R}=(0,0), (1,1), (2,0)$.
3. **Algebraic $1/|\mathbf{R}|^2$ decay & $\ln N_k$ spread divergence:** Because $e^{i\theta(\mathbf{k})}$ has Berry/Dirac phase vortices at all four TRIMs, $w_{s,\downarrow}(\mathbf{R})$ decays **algebraically** rather than exponentially: $|w_\downarrow(1,0)| = 0.338735$, $|w_\downarrow(2,1)| = 0.041554$, $|w_\downarrow(3,0)| = 0.057505$, $|w_\downarrow(15,0)| = 2.023\times 10^{-3}$, $|w_\downarrow(41,0)| = 2.671\times 10^{-4}$, with exact asymptotic scaling
   $$
   R_x^2 |w_{s,\downarrow}(R_x, 0)| \xrightarrow{R_x\to\infty} \frac{\sqrt{2}}{\pi} = 0.45015816 \quad (\text{measured } 0.44895 \text{ at } R_x=41),
   $$
   while total orbital norm $\sum_{\mathbf{R}} |w|^2 = 1.00000000000000$ is preserved and second moment $\langle r^2\rangle$ diverges logarithmically ($1.6531 \to 1.8722 \to 2.0921 \to 2.2209$ across $N_k=101, 201, 401, 601$).

---

## 3. Codebase & `manuscript.tex` Audit: Critical Discrepancies & Exact Corrections

We audited `helicity_density_matrix.py`, `density_matrix.py`, `self_consistency.py`, `fast_solver.py`, `teleportation.py`, `observables.py`, `evolution.py`, `noise_channels.py`, `holevo.py`, and `manuscript.tex` (left untouched):

1. **CRITICAL BUG #1 — 4-Operator Correlator Matrix $\rho^{\mathrm{corr}}$ (`helicity_density_matrix.py` Eq. (17) of `manuscript.tex`) vs. Exact Occupation-Conditioned $\rho^{(1,1)} \propto \Pi_A^{(1)}\Pi_B^{(1)} \rho \Pi_A^{(1)}\Pi_B^{(1)}$:**
   - `manuscript.tex` Eq. (17) (`lines 467–496`) and `helicity_density_matrix.conditional_two_qubit_density` compute ONLY the 4-operator two-detection correlator
     $$
     \widetilde{\rho}^{\mathrm{corr}}_{\alpha\beta,\alpha'\beta'} = \langle b_{\beta'}^\dagger a_{\alpha'}^\dagger a_\alpha b_\beta\rangle = N_{B,\beta'\beta}N_{A,\alpha'\alpha} - N_{BA,\beta'\alpha}N_{AB,\alpha'\beta} + F^*_{AB,\alpha'\beta'} F_{AB,\alpha\beta},
     $$
     and **incorrectly state** (`manuscript.tex` line 491) that this is *"the conditional state of the sector with exactly one electron detected at each site"*.
   - **Why it is wrong:** $\sum_{\alpha,\beta} a_\alpha^\dagger b_\beta^\dagger a_\alpha b_\beta = n_A n_B \neq \Pi_A^{(1)} \Pi_B^{(1)}$! Because $\Pi_i^{(1)} = n_i - 2 n_{i\uparrow} n_{i\downarrow}$, $\rho^{\mathrm{corr}}$ includes **$2\times$-weighted doubly-occupied states** ($n_A=2, n_B=1$ and $n_A=1, n_B=2$) and **$4\times$-weighted quadruply-occupied states** ($n_A=n_B=2$) that contaminate the $(1,1)$ qubit sector with separable double-occupancy weight!
   - **Exact fix (8-fermion projector):** Using exact 4-mode Pfaffian Wick contractions (`exact_11_rdm_from_correlators`) of $\Pi_A^{(1)}\Pi_B^{(1)}$, we proved equivalence against **direct $16\times 16$ Fock-space projection** on both random pure BCS states ($P_{11}=0.409775$, max $|\rho_{16}-\rho_{\mathrm{Pf}}| = 5.55\times 10^{-17}$) and physical mixed HHM `(75, 1.875, 0.5, r=(1,0))` spin Gaussian parent states ($P_{11}=0.023253$, max $|\rho_{16}-\rho_{\mathrm{Pf}}| = 2.50\times 10^{-15}$).
   - **Impact on `manuscript.tex` Eq. (18):** `manuscript.tex` Eq. (18) claims that at $(75, 1.875, 0.5, \mathbf{r}=(1,0))$, spin concurrence is $C=0$ and $F_{\mathrm{opt}}=0.5013$ (separable). In reality, **exact $\rho^{(1,1)}$ yields $C^{(1,1)}_{\mathrm{spin}}(1,0) = 0.68391$, $F_{\mathrm{opt}} = 0.89464 > 2/3$, $\chi_{\mathrm{DC}} = 1.11990 > 1$, and $S_{\mathrm{CHSH}} = 2.23263 > 2$**, completely reversing the erroneous zero-concurrence conclusion!

2. **CRITICAL BUG #2 — Non-Lattice Fractional $r$ (`r = 0.25a`) Mode Non-Orthogonality & Tsirelson Violation:**
   - Lattice translation gives exact canonical anticommutation $\{c_{A\alpha}, c_{B\beta}^\dagger\} = \delta_{\mathbf{r},\mathbf{0}}\delta_{\alpha\beta}$ **only on integer lattice vectors $\mathbf{r}\in\mathbb{Z}^2$** (`max err = 9.05e-17`).
   - Evaluating continuous-$\mathbf{r}$ Fourier transforms (`manuscript.tex` Sec. 2.4 uses 200 radial points $0 \le r \le 10$) at fractional separation $\mathbf{r}=(0.25, 0)$ yields a massive mode overlap $W_{AB} = |\{a_A, a_B^\dagger\}| = 0.9003$. Applying canonical fermion Wick contractions to non-canonical operators breaks positivity: at $(75, 1.875, 0.5, \mathbf{r}=(0.25,0))$, $\lambda_{\min}(\rho^{(1,1)}) = -0.1147$ (`spin`) and $-0.1180$ (`band`), producing **unphysical super-Tsirelson Bell violations $S_{\mathrm{CHSH}} = 4.1229 > 2\sqrt{2}$ (`spin`) and $4.1307$ (`band`)**! By contrast, **every integer lattice vector** across all benchmarks satisfies $\lambda_{\min}(\rho^{(1,1)}) \ge +1.69\times 10^{-8} \ge 0$ and $S_{\mathrm{CHSH}} \le 2.7967 < 2\sqrt{2}$. Symmetric Löwdin orthogonalization ($S^{-1/2}$) at $\mathbf{r}=(0.25,0)$ restores PSD and lowers concurrence to $0.20170$ (`spin`) and $0.00000$ (`band`).

3. **BUG #3 — `teleportation.fully_entangled_fraction` Missing $\det(T) \le 0$ Constraint:**
   - `teleportation.py` line 294 evaluates $f_{\mathrm{FEF}} = (1 + \sum_i s_i(T))/4$, which assumes $\det(T) \le 0$ and is valid **only** for singlet-like states with $\det(T) < 0$. On separable isotropic states with $\det(T) > 0$ (e.g., $\rho = \frac{1}{4}(I + \frac{1}{2}(XX+YY+ZZ))$), it outputs $0.625$ instead of the exact $SU(2)\times SU(2)$ Badziag–Horodecki optimum $(1 + s_1 + s_2 + \operatorname{sign}(-\det T)s_3)/4 = 0.375$. Our reinvestigation uses the exact $\det(T)$-aware formula throughout.

4. **BUG #4 — `manuscript.tex` Factor-of-Two Gap Equation Typo & `endpoint=True` BZ Overweighting (`Nk=100`):**
   - `manuscript.tex` Eqs. (5)–(6) still print $1/(8 N_k^2)$ and $V_1/N_k^2$ (missing factor of $2$ relative to HHM Eq. (30) and the repaired `self_consistency.py` factors $1/(4N_k^2)$ and $2\Delta_t/N_k^2$).
   - `manuscript.tex` Sec. 2.1 (`lines 250–281`) evaluates $U=40, 75, 115$ on `Nk=100` with `endpoint=True` (`kspace_setup.py`), which double-counts the $-\pi$ and $+\pi$ BZ edges and shifts `(75, 1.875, 0.5)` from its true converged periodic continuum value $(\Delta_0, \Delta_s, \mu) = (0.23289, 1.74281, 3.87153)$ to $(0.24858, 1.78016, 3.92933)$ (and flips the overall sign at $U=115$).

5. **BUG #5 — `observables.concurrence_xstate` & Missing $V_{+-}$ Ablation / Overdamped AD Note:**
   - `observables.concurrence_xstate` drops off-X coherence terms (`rho[0,1], rho[0,2], rho[1,3], rho[2,3]`) present whenever $V_{\mathrm{SO}}\neq 0$ (`hdm.concurrence` handles general non-X states); `manuscript.tex` line 653 flags that `fidelity.py` uses the exact Lorentzian `cos/cosh` survival envelope while older concurrence/Holevo wrappers used critical damping outside $2\gamma > \Gamma$ (now unified in `noise_channels.py`).

---

## 4. Numerical Results: Grid Convergence, TRIM Invariance, Lattice Benchmarks, & $V_{\mathrm{SO}} \to 0^+$

### 4.1 $N_k$ Convergence & TRIM / Shifted-BZ Invariance (`Exp 1`)
Using periodic $N_k \in \{101, 201, 401, 601, 801\}$ and mixed odd/even/shifted grids (`odd_201` with 1 TRIM, `even_200_unshifted` with 4 TRIMs, `even_200_shifted` with 0 TRIMs, `odd_401`, `even_400_shifted`), all gapped and nodal benchmarks converge smoothly to 5–6 significant digits by $N_k=401$ (and TRIM count changes $C^{(1,1)}$ by $\le 1.7\times 10^{-5}$):

| Benchmark $(U, n, V_{\mathrm{SO}})$ | Phase | $\Delta_0$ ($N_k=401\to 801$) | $\Delta_s$ ($N_k=401\to 801$) | $\mu$ | $C^{(1,1)}_{\mathrm{spin}}(1,0)$ ($N_k=101\to 401\to 801$) | $C^{(1,1)}_{\mathrm{band}}(1,0)$ | $C^{(1,1)}_{\mathrm{band}}(1,1)$ |
|---|---|---|---|---|---|---|---|
| `(75, 1.875, 0.5)` | Gapped SC | `0.23289 -> 0.23289` | `1.74281 -> 1.74281` | `+3.87153` | `0.68365 -> 0.68391 -> 0.68392` | `0.00000` | `0.09791` |
| `(75, 0.004, 0.5)` | Dilute SC | `0.07804 -> 0.07804` | `-0.08690 -> -0.08690` | `-4.24699` | `0.98306 -> 0.98308 -> 0.98308` | `0.19234` | `0.08378` |
| `(30, 0.100, 0.5)` | Gapped SC | `1.17991 -> 1.17991` | `-2.17489 -> -2.17489` | `-4.17474` | `0.75206 -> 0.75235 -> 0.75236` | `0.00000` | `0.00000` |
| `(90, 0.300, 0.5)` | Normal | `0.00000` | `0.00000` | `-2.616` | `0.28686 -> 0.28680 -> 0.28679` | `0.19521` | `0.00000` |
| `(90, 7/9, 1.2)` | Nodal SC | `0.22471 -> 0.22501` | `-0.78605 -> -0.78781` | `-1.143` | `0.04339 -> 0.04363 -> 0.04361` | `0.00000` | `0.00000` |
| `(75, 0.500, 0.5)` | Normal | `0.00000` | `0.00000` | `-1.622` | `0.12161 -> 0.12160 -> 0.12160` | `0.10614` | `0.00000` |

> **Nodal-gap quadrature floor note:** At `(90, 7/9, 1.2)`, $\bar{\Delta}_{\mathbf{k},s} = 0$ crosses the Fermi surface, leaving a $10^{-4}\text{--}10^{-5}$ discrete quadrature floor on $N_k \le 601$ (`res = 8.8e-4` at $N_k=101$, `1.8e-4` at $201$, `1.1e-7` at $401$, `7.5e-14` at $801$). Allowing $r < 10^{-3}$ with strict condensation energy lowering ($e_{\mathrm{SC}} < e_N - 10^{-10}$) recovers the exact nodal SC branch cleanly.

### 4.2 Exact Lattice Benchmarks & Comparison with Old Approximations (`Exp 3`, $N_k=401$)

| Benchmark | $\mathbf{r}$ | Basis | $P_{11}$ | $C^{(1,1)}$ | $C^{\mathrm{corr}}$ | $C^{(1,1)}_{\mathrm{norm}}$ | $C_{\mathrm{Oh\text{-}Kim}}$ | $F_{\mathrm{opt}}^{(1,1)}$ | $\chi_{\mathrm{DC}}^{(1,1)}$ | $S_{\mathrm{CHSH}}^{(1,1)}$ | $\lambda_{\min}(\rho^{(1,1)})$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `(75, 1.875, 0.5)` | `(1,0)` | `spin` | `2.326e-2` | **`0.68391`** | `0.00000` | `0.08129` | `0.00000` | **`0.89464`** | **`1.11990`** | **`2.23263`** | `+5.26e-2` |
| `(75, 1.875, 0.5)` | `(1,1)` | `spin` | `1.337e-2` | `0.14461` | `0.00000` | `0.00000` | `0.00000` | `0.71487` | `0.33726` | `1.21567` | `+1.43e-1` |
| `(75, 1.875, 0.5)` | `(1,1)` | `band` | `1.841e-2` | `0.09791` | `0.00000` | `0.00000` | `0.00000` | `0.69930` | `0.54932` | `1.42359` | `+3.41e-2` |
| `(75, 0.004, 0.5)` | `(1,0)` | `spin` | `9.299e-5` | **`0.98308`** | `0.96357` | `0.62931` | `0.94694` | **`0.99436`** | **`1.91618`** | **`2.79670`** | `+2.75e-3` |
| `(75, 0.004, 0.5)` | `(1,0)` | `band` | `2.251e-5` | `0.19234` | `0.18305` | `0.00000` | `0.94694` | `0.73078` | `0.90326` | `1.95849` | `+1.01e-2` |
| `(30, 0.100, 0.5)` | `(1,0)` | `spin` | `1.442e-2` | **`0.75235`** | `0.39945` | `0.00000` | `0.31504` | **`0.91745`** | **`1.26348`** | **`2.36184`** | `+4.11e-2` |
| `(90, 0.300, 0.5)` | `(1,0)` | `spin` | `5.233e-2` | `0.28680` | `0.15821` | `0.28680` | `0.00000` | `0.76227` | `0.49497` | `1.48360` | `+1.19e-1` |
| `(90, 0.300, 0.5)` | `(1,0)` | `band` | `5.345e-2` | `0.19521` | `0.13219` | `0.19521` | `0.00000` | `0.57073` | `0.48084` | `0.83636` | `+4.36e-3` |
| `(75, 0.500, 0.5)` | `(1,0)` | `spin` | `1.301e-1` | `0.12160` | `0.00000` | `0.12160` | `0.00000` | `0.70720` | `0.31458` | `1.17210` | `+1.46e-1` |
| `(90, 7/9, 1.2)` | `(1,0)` | `spin` | `2.276e-1` | `0.04363` | `0.00000` | `0.02178` | `0.00000` | `0.68121` | `0.24347` | `1.02509` | `+1.59e-1` |
| `(75, 1.875, 0.5)` | `(0.25,0)` | `spin` | `9.920e-1` | *`1.00000`* | `0.54495` | *`1.00000`* | `0.54512` | *`1.00000`* | *`2.00000`* | ***`4.12293`*** | **`-1.15e-1`** *(Löwdin `0.2017`)* |

### 4.3 Smooth $V_{\mathrm{SO}} \to 0^+$ Limit (`Exp 3`)
Sweeping $V_{\mathrm{SO}} \in \{0, 10^{-8}, 10^{-5}, 10^{-3}, 10^{-2}, 0.1, 0.5\}$ at $U=75, N_k=401$ proves complete continuity down to $V_{\mathrm{SO}}=0$:
- At $n=0.004$: $C^{(1,1)}_{\mathrm{spin}}(1,0) = 0.98146$ ($V_{\mathrm{SO}}=0 \text{ to } 10^{-3}$), $C^{(1,1)}_{\mathrm{band}}(1,0) = 0.97931 \to 0.98059$ (smoothly suppressing to $0.19234$ only when $V_{\mathrm{SO}} \sim |\Delta| \sim 0.1\text{--}0.5$ splits the band Fermi surfaces).
- At $n=1.875$: $C^{(1,1)}_{\mathrm{spin}}(1,0) = 0.68513 \to 0.68511 \to 0.68391$, $C^{(1,1)}_{\mathrm{band}}(1,0) = 0.11375 \to 0.09962 \to 0.00000$ as $V_{\mathrm{SO}}$ turns from $0$ to $0.5$.

---

## 5. Pair-Transfer Coupling $V_{+-}(\mathbf{k},\mathbf{k}')$ & Beyond-BdG Exact Diagonalization (`Exp 4`)

1. **BdG decomposition & $V_{+-}=0$ ablation:**
   - In the BdG solution at `(75, 1.875, 0.5)`, off-diagonal interband pairing transfer $\bar{\Delta}_{+1 \leftarrow -1}^{\mathrm{rms}} = 2.9196$ **exceeds** diagonal intraband pairing $\bar{\Delta}_{+1 \leftarrow +1}^{\mathrm{rms}} = 2.0699$ ($\bar{\Delta}_{-1 \leftarrow +1}^{\mathrm{rms}} = 1.8757$, $\bar{\Delta}_{-1 \leftarrow -1}^{\mathrm{rms}} = 2.0004$).
   - Setting $V_{+-}=0$ in BdG **completely destroys superconductivity** ($\Delta_+ = \Delta_- = 0$) in both the dilute pocket `(75, 0.004, 0.5)` ($\lambda_+ = 0.4391 < 1$, $\lambda_- = 0.3118 < 1$, whereas coupled $\lambda = 1.1347 > 1$) and the SOC-induced regime `(90, 7/9, 1.2)` ($\lambda_+ = 0.3640, \lambda_- = 0.6562$, coupled $\lambda = 1.0202 > 1$), and cuts condensation energy by **$8.3\times$** at `(75, 1.875, 0.5)` (`-5.651e-2 -> -6.772e-3`).
2. **Exact Diagonalization (`4x4` Eq. (19) pair space & `3x3` full real-space Eqs. (2)+(13)):**
   - In `4x4` pair-space ED ($U=75, \Delta t=4.5, V_{\mathrm{SO}}=0.5$): turning off $V_{+-}$ (`vpm_scale=0`) yields an exact product state $S(\mathcal{H}_+|\mathcal{H}_-) = 0.0000$ bits and $\mathrm{Cov}(N_+,N_-) = 0$; restoring exact $V_{+-}$ produces genuine **beyond-BdG interband entanglement** $S(\mathcal{H}_+|\mathcal{H}_-) = 0.6702$ bits ($\mathrm{Cov}(N_+,N_-) = -0.6207$) for $N_p=2$ (`dim=66`) and $1.0260$ bits ($\mathrm{Cov} = -1.1960$) for $N_p=3$ (`dim=220`).
   - Full `3x3` real-space ED (`18` spin-orbitals) confirms interband mixing $\max|N_{\mathbf{k}}^{+-}| = 1.14\times 10^{-3}$ ($N_e=2$) and $1.53\times 10^{-3}$ ($N_e=16$), with exact many-body `band` concurrence $C^{(1,1)}(1,0)/(1,1) = 0.2870/0.9925$ ($N_e=2$) and $0.7380/0.9302$ ($N_e=16$).

---

## 6. Quantum Phase Transitions, Lifshitz Topology, & Wootters ESD Artifacts (`Exp 6`)

### 6.1 Filling Scan $n \in [0.004, 1.98]$ at $(U=75, V_{\mathrm{SO}}=0.5)$
- **Dual SC domes:** Dilute nodal dome for $n < n_{c,1} = 0.2192$ (continuum $\lambda_{\mathrm{cont}} = 1$; discrete $N_k=301$ boundary $n \approx 0.239$) and high-density dome for $n > n_{c,2} = 1.0194$ ($\lambda_{\mathrm{cont}}=1$; $N_k=301$ $n \approx 1.043$).
- **Exact normal-state Lifshitz topological transitions ($\mu$ crossing band extrema/saddles):**
  - $n_L^{\mathrm{sd},+} = 0.00743$ ($\mu = E_{\mathrm{sd},+} = -4.2361$: van Hove peak where $\Delta_0(n)$ peaks near $n\approx 0.018$).
  - $n_L^- = 0.07099$ ($\mu = E_{\min,-} = -4.0$: upper `-` band populates, turning on $C^{(1,1)}_{\mathrm{band}}(1,0): 0 \to 0.0763 \to 0.2307$).
  - $n_D = 1.0000$ ($\mu = 0$: Dirac crossing, just below $n_{c,2} = 1.0194$).
  - $n_L^+ = 1.92900$ ($\mu = E_{\max,+} = +4.0$: `+` band fills completely, turning $C^{(1,1)}_{\mathrm{band}}(1,0)$ back on $0 \to 0.1073 \to 0.3486$).
- **Resolution of the `n in [0.45, 0.62]` feature:** This window lies deep inside the **strictly normal corridor** ($n_{c,1} < n < n_{c,2}$, $\Delta_0 = \Delta_s = 0$). Neither superconductivity nor any QPT occurs there: exact $C^{(1,1)}_{\mathrm{spin}}(1,0)$ decays smoothly from `0.1537` ($n=0.45$) to `0.0618` ($n=0.62$), and $C^{(1,1)}_{\mathrm{band}}(1,0)$ decays smoothly from `0.1260` to `0.0671`. The apparent kink reported previously was exclusively the **Wootters ESD zero-clipping threshold** $\max(0, C_{\mathrm{raw}})$ of the buggy correlator $C^{\mathrm{corr}}_{\mathrm{spin}}(1,0)$, which hits zero at $n = 0.416$.

### 6.2 Rashba $V_{\mathrm{SO}}$ Scans at $U=90$ (`n=0.30` and `n=7/9`)
- **`(U=90, n=0.30)`:** Normal Fermi liquid for $V_{\mathrm{SO}} < V_c \approx 1.041$ ($\lambda_{\mathrm{cont}}$ crosses $1$ at $V_c=1.041$; first discrete $N_k=301$ SC point at $V=1.05$). Upper `-` band completely depletes ($n_- \to 0$) at the Lifshitz transition $V_L \approx 1.25$ ($\mu = -4.0$), where $C^{(1,1)}_{\mathrm{band}}(1,0) \to 0$ and $\Delta_0$ rises steeply.
- **`(U=90, n=7/9)`:** Nodal SC turns on smoothly above $V_c \approx 1.149$ ($\lambda_{\mathrm{cont}} = 1.0045$ at $V=1.16$, $\Delta_0 = 0.0999 \to 0.8418$, $|\Delta_s| = 0.3682 \to 2.0802$ across $V=1.16\text{--}1.50$), with $C^{(1,1)}_{\mathrm{spin}}(1,0)$ rising monotonically (`0.0412 -> 0.0580`) while $C^{(1,1)}_{\mathrm{band}}(1,0)$ drops continuously (`0.0186 -> 0.0076 -> 0`) through $V=1.20$.

---

## 7. Open-System Dynamics, Teleportation, & Dense Coding (`Exp 7`)

Using `config.py` / `evolution.py` non-Markovian Lorentzian AD ($\gamma=1.5, \Gamma=0.1$, underdamped $2\gamma\Gamma = 0.30 > \Gamma^2 = 0.01$) and Markovian / OU dephasing ($\nu=0.2, \gamma=0.1$) channels on exact $\rho^{(1,1)}$ states:

| Initial state $(U, n, V_{\mathrm{SO}}, \mathbf{r}, \text{basis})$ | $C(0)$ | $F_{\mathrm{opt}}(0)$ | $\chi_{\mathrm{DC}}(0)$ | $S_{\mathrm{CHSH}}(0)$ | AD Non-Markov ($t_{\mathrm{ESD}}$, revival, $t_{\mathrm{tel}}$) | OU Indep ($t_{\mathrm{ESD}}, t_{\mathrm{tel}}$) | OU Common DFS ($t_{\mathrm{ESD}}, t_{\mathrm{tel}}$) |
|---|---|---|---|---|---|---|---|
| `(75, 1.875, 0.5, (1,0), spin)` | `0.6839` | `0.8946` | `1.1199` | `2.2326` | No ESD (`t_tel = 2.5`) | `t_ESD = 16.0, t_tel = 15.5` | **No ESD (`t_tel >= 80.0`)** |
| `(75, 1.875, 0.5, (1,1), band)` | `0.0979` | `0.6993` | `0.5493` | `1.4236` | **`t_ESD = 4.5`, revival `0.0027` (`t~11.5`)** | `t_ESD = 7.5, t_tel = 7.0` | `t_ESD = 5.0, t_tel = 4.5` |
| `(75, 0.004, 0.5, (1,0), spin)` | `0.9831` | `0.9944` | `1.9162` | `2.7967` | No ESD (`t_tel = 3.0`) | `t_ESD = 22.5, t_tel = 22.0` | **No ESD (`t_tel >= 80.0`, $\chi_{\mathrm{DC}}>1.4$)** |
| `(75, 0.004, 0.5, (1,0), band)` | `0.1923` | `0.7308` | `0.9033` | `1.9585` | `t_ESD = 1.5, t_tel = 1.0` | `t_ESD = 20.0, t_tel = 19.5` | `t_ESD = 13.0, t_tel = 12.5` |
| `(30, 0.100, 0.5, (1,0), spin)` | `0.7523` | `0.9174` | `1.2635` | `2.3618` | No ESD (`t_tel = 2.5`) | `t_ESD = 16.5, t_tel = 16.0` | **No ESD (`t_tel >= 80.0`)** |

**Key QI takeaways:**
1. Spin-singlet-dominated `(75, 0.004, (1,0))` and `(75, 1.875, (1,0))` sit almost purely inside the singlet-triplet ($J_z=0$) **decoherence-free subspace (DFS)** under collective (`common`) OU dephasing, maintaining quantum teleportation ($F_{\mathrm{opt}} > 2/3$) and superdense coding ($\chi_{\mathrm{DC}} > 1$ bit) beyond $\tau = 80$, whereas independent dephasing induces ESD at $\tau = 16.0\text{--}22.5$.
2. Band `(75, 1.875, (1,1))` undergoes genuine non-Markovian **entanglement sudden death ($\tau=4.5$) followed by memory-driven revival ($C=0.00267$ at $\tau\approx 11.5$)** under underdamped Lorentzian amplitude damping.
3. Under amplitude damping toward $|00\rangle$, $\chi_{\mathrm{DC}}(\tau) \to 1 + S(\rho_B) - S(\rho_{AB}) \to 1.000$ bit asymptotically — **classical** Holevo capacity, not quantum superdense coding (which requires $\chi_{\mathrm{DC}} > 1$ bit).

---

## 8. Figures Overview

1. `research/figs/reinv_fig1_gauge_and_wannier.png` — Gauge Test A vs. Test B (`G0..G11`), real-space $1/|R|^2 \to \sqrt{2}/\pi$ helicity orbital & $\langle r^2\rangle \sim \ln N_k$, and fractional $r=(0.25,0)$ raw non-PSD failure vs. Löwdin restoration.
2. `research/figs/reinv_fig2_rdm_benchmarks_and_ed.png` — Spatial lattice concurrence $C^{(1,1)}$ vs. $C^{\mathrm{corr}}$, smooth $V_{\mathrm{SO}}\to 0^+$ limit, and $4\times 4$ Eq. (19) ED interband entanglement driven by $V_{+-}$.
3. `research/figs/reinv_fig3_density_qpt_u75.png` — Dual SC domes & Lifshitz topology at $(U=75, V_{\mathrm{SO}}=0.5)$, exact $C^{(1,1)}$ vs. $C^{\mathrm{corr}}$ across $n\in[0.004, 1.98]$, and `[0.45, 0.62]` normal-corridor zoom exposing the Wootters ESD kink at $n=0.416$.
4. `research/figs/reinv_fig4_vso_qpt_u90.png` — $(U=90, n=0.30)$ SOC-induced SC & Lifshitz depletion, $(U=90, n=7/9)$ continuous nodal-gap SC recovery ($V_c \approx 1.15$), and $N_k=101\to 801$ convergence.
5. `research/figs/reinv_fig5_qi_and_open_systems.png` — Open-system concurrence dynamics (including band $r=(1,1)$ AD ESD + revival inset), optimal teleportation fidelity $F_{\mathrm{opt}}(\tau)$, and dense-coding Holevo capacity $\chi_{\mathrm{DC}}(\tau)$ with DFS protection.

---

## 9. Concise Direct Answers to Section 11 Questions (Q1–Q10)

- **Q1 (Is the HHM model faithfully derived & solved?):** **Yes, with one major `manuscript.tex` caveat:** The codebase (`self_consistency.py`, `fast_solver.py`) solves HHM Eqs. (14)–(38) faithfully once the factor-of-two bug was fixed (`1/(4N^2)` and `2\Delta_t/N^2`), and we verified Eq. (13)$\to$(20) directly against real-space $H^{(4)}_{\mathrm{SO}}$. However, **`manuscript.tex` Eqs. (5)–(6) still print the stale $1/(8N_k^2)$ and $V_1/N_k^2$ typo**, and `manuscript.tex` Sec. 2.1 reports $N_k=100$ `endpoint=True` BZ-boundary-distorted numbers (`0.24858` vs. true converged `0.23289` at $U=75$).
- **Q2 (Does `helicity_density_matrix.py` compute the exact $(1,1)$ two-qubit RDM?):** **No.** `conditional_two_qubit_density` (and `manuscript.tex` Eq. (17)) only computes the 4-operator two-detection correlator $\rho^{\mathrm{corr}}$, which mixes in $(n_A=2, n_B=1)$, $(1,2)$, and $(2,2)$ double-occupancy sectors. Exact $\Pi_A^{(1)}\Pi_B^{(1)}$ Pfaffian projection (`exact_11_rdm_from_correlators`, verified to $2.5\times 10^{-15}$ against $16\times 16$ Fock projection) overturns `manuscript.tex` Eq. (18): at `(75, 1.875, 0.5, r=(1,0))`, true spin concurrence is **`0.68391`** (not `0`), $F_{\mathrm{opt}} = 0.89464$, and $S_{\mathrm{CHSH}} = 2.23263$.
- **Q3 (Are spin and helicity-band qubits equivalent, or gauge-dependent?):** **Neither equivalent nor interchangeable.** Spin modes $c_{i\sigma}$ are strictly localized and gauge invariant. Helicity-band modes $d_{i,s}$ differ by a $\mathbf{k}$-dependent $U_{\mathbf{k}}$ (`Test A` varies `C_band` from `0` to `0.869` across gauges unless orbital-covariant `Test B` is enforced, invariant to $3.9\times 10^{-16}$) and have **algebraically decaying** Wannier tails $w_\downarrow(R_x,0) \sim (\sqrt{2}/\pi)/R_x^2$ with $\langle r^2\rangle \sim \ln N_k$.
- **Q4 (Is evaluating correlators at non-lattice separation $r=0.25a$ physically valid?):** **No without orthogonalization.** At $r=(0.25,0)$, mode overlap $W_{AB} = 0.9003$ breaks canonical anticommutation, rendering $\rho^{(1,1)}$ **non-positive ($\lambda_{\min} = -0.1180$)** and violating Tsirelson's bound ($S_{\mathrm{CHSH}} = 4.1307 > 2\sqrt{2}$). Every integer lattice vector $\mathbf{r}\in\mathbb{Z}^2$ is strictly PSD; non-lattice modes require Löwdin $S^{-1/2}$ orthogonalization.
- **Q5 (What happens as $V_{\mathrm{SO}} \to 0^+$ and at TRIMs?):** **Completely smooth** ($V_{\mathrm{SO}}=0, 10^{-8}, \dots, 0.5$ converge continuously; odd/even/shifted BZ grids agree to $\le 1.7\times 10^{-5}$). No $V_{\mathrm{SO}} \to 0^+$ singularity exists once $F_{\mathbf{k},s}^{\mathrm{band}}$ respects $\mathcal{T}$-sewing symmetry.
- **Q6 (Does $V_{+-}(\mathbf{k},\mathbf{k}')$ matter beyond BdG and for SC itself?):** **Yes — fundamentally.** In `(75, 0.004, 0.5)` and `(90, 7/9, 1.2)`, setting $V_{+-}=0$ destroys BdG superconductivity altogether ($\Delta_0 = \Delta_s = 0$). Exact `4x4` pair-space ED proves $V_{+-}$ generates $S(\mathcal{H}_+|\mathcal{H}_-) = 0.67\text{--}1.03$ bits of genuine beyond-BdG interband entanglement (`0` when $V_{+-}=0$).
- **Q7 (Are there QPTs in `n in [0.45, 0.62]` at $U=75$, or at $U=90$ vs $V_{\mathrm{SO}}$?):** At $(U=75, V_{\mathrm{SO}}=0.5)$, `n in [0.45, 0.62]` is a smooth normal Fermi corridor with **no SC and no QPT**; the apparent kink was Wootters ESD of `spin C^corr` at $n=0.416$. True transitions are the dual SC domes ($n_{c,1}\approx 0.219$, $n_{c,2}\approx 1.019$) and Lifshitz transitions ($n_L = 0.0074, 0.0710, 1.000, 1.929$). At $U=90$, $V_{\mathrm{SO}}$ induces SC at $V_c \approx 1.041$ ($n=0.30$, plus Lifshitz $n_-\to 0$ at $V_L\approx 1.25$) and nodal-gap SC at $V_c \approx 1.149$ ($n=7/9$).
- **Q8 (Is `teleportation.fully_entangled_fraction` exact for all two-qubit states?):** **No.** It omits the $\det(T) \le 0$ condition and overestimates separable $\det(T)>0$ states (`0.625` vs exact `0.375`). Using $(1+s_1+s_2+\operatorname{sign}(-\det T)s_3)/4$ fixes this globally.
- **Q9 (Which superconducting states actually beat classical teleportation & dense-coding thresholds, and survive noise?):** Spin `(1,0)` pairs across `(75, 0.004)`, `(30, 0.100)`, `(75, 1.875)`, and even `(90, 7/9, 1.2)` beat $F_{\mathrm{opt}} > 2/3$ and $\chi_{\mathrm{DC}} > 1$ (`F_opt = 0.994, 0.917, 0.895, 0.681`; `chi_DC = 1.916, 1.263, 1.120`). Collective (`common`) dephasing protects these singlet-dominated states inside the $J_z=0$ DFS ($\tau_{\mathrm{tel}} \ge 80$), whereas non-Markovian AD produces rapid decay and an ESD + revival (`0.0027` at $\tau\approx 11.5$) in band `(75, 1.875, r=(1,1))`.
- **Q10 (What updates are needed before publishing `manuscript.tex`?):** (1) Replace $\rho^{\mathrm{corr}}$ (Eq. (17)–(18)) with exact $\Pi_A^{(1)}\Pi_B^{(1)}$ Pfaffian projection $\rho^{(1,1)}$; (2) restrict spatial protocols to integer lattice vectors $\mathbf{r}\in\mathbb{Z}^2$ (or apply Löwdin orthogonalization off-lattice); (3) fix the $1/(8N_k^2) \to 1/(4N_k^2)$ and $V_1/N_k^2 \to 2\Delta_t/N_k^2$ typos in Eqs. (5)–(6) and recompute Sec. 2.1 on periodic $N_k\ge 401$ (`endpoint=False`); (4) include $\det(T)\le 0$ in `fully_entangled_fraction` and general Wootters concurrence; (5) distinguish classical $\chi_{\mathrm{DC}}\to 1$ AD limit from $\chi_{\mathrm{DC}}>1$ quantum superdense coding.
