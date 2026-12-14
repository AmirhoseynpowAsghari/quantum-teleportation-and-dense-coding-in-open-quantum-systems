# Validation, Invariance, & Codebase Audit Report: Approach A ($\rho^{\mathrm{corr}}$) vs. Approach B ($\rho^{(1,1)}$)

**Scope:** Exhaustive numerical, algebraic, gauge, CPTP, codebase, and headless DOM verification of `research/density_matrix_comparison.py`, `research/generate_density_matrix_comparison_figures.py`, and `research/reports/density_matrix_comparison_interactive.html`.

---

## 1. Exact Algebraic & $16\times 16$ Fock Cross-Checks

| Test / Identity | Tested Configurations | Maximum Observed Error | Status |
|---|---|---|---|
| Exact $16\times 16$ Fock $\Pi_{1,1}\rho_{16}\Pi_{1,1}$ vs. 4-mode Wick Pfaffian $P_{11}\rho^{(1,1)}$ | All 9 benchmarks ($B_1\dots B_9$), both `spin` & `band` at $\mathbf{r}=(1,0)$ | **$1.44\times 10^{-16}$** ($B_1$ spin); $6.78\times 10^{-21}$ ($B_2$) | PASS |
| Fock sector expansion $W_{AB}\rho^{\mathrm{corr}} = P_{11}\rho^{(1,1)} + \tilde\rho_A^{(1,2)}\!\otimes I_2 + I_2\!\otimes\tilde\rho_B^{(2,1)} + P_{22}I_4$ | All 9 benchmarks ($B_1\dots B_9$), both `spin` & `band` | **$1.11\times 10^{-16}$** | PASS |
| $W_{AB} = \langle n_A n_B\rangle = P_{11} + 2(P_{12}+P_{21}) + 4 P_{22}$ | All 9 benchmarks ($B_1\dots B_9$), both `spin` & `band` | **$8.88\times 10^{-16}$** | PASS |
| Correlation tensor scaling $T^{\mathrm{corr}} = (P_{11}/W_{AB}) T^{(1,1)}$ | Checked across $B_1\dots B_9$ | **$\le 6.38\times 10^{-17}$** | PASS |
| Vectorized Bloch–Fano Quantum Discord (`512` Fibonacci sphere + Nelder–Mead) vs. exact analytical Werner Discord | Exact Werner family ($p \in [0,1]$) | **$\le 9.99\times 10^{-16}$** | PASS |

---

## 2. Positivity, Hermiticity, & Noncanonical Sub-Lattice Diagnostics

- **Canonical lattice separations ($\mathbf{r} \in \mathbb{Z}^2 \setminus \{0\}$):** Every evaluated $\rho^{\mathrm{corr}}$ and $\rho^{(1,1)}$ across all benchmarks, $n$-scans, $V_{\mathrm{SO}}$-scans, $U$-scans, and 2D spatial profiles satisfies $\mathrm{Tr}(\rho)=1.0$, Hermiticity ($\|\rho-\rho^\dagger\|_\infty < 10^{-15}$), and positive semidefiniteness ($\lambda_{\min} \ge 0$).
- **Noncanonical fractional separations ($\mathbf{r}=(x,0) \notin \mathbb{Z}^2$, $B_1$):** Because non-integer Fourier-shifted mode operators violate orthogonal anticommutation $\{c_A, c_B^\dagger\} = O_{AB} \ne 0$:
  - Raw $P_{11}$ becomes unphysical: $P_{11} = 1.616 > 1$ at $x=0.10$, $0.992$ at $x=0.25$, and **negative** at $x=0.75$ ($-0.0818$), $x=1.25$ ($-0.0072$), $x=1.50$ ($-0.0308$).
  - Raw $\rho^{(1,1)}_{\mathrm{spin}}$ gives $\lambda_{\min} = -0.1147 < 0$ ($-0.1180$ in band) and unphysical Bell violation $S_{\mathrm{CHSH}} = 4.1229 > 2\sqrt{2}$ at $x=0.25$.
  - **Löwdin symmetric orthogonalization** restores exact fermionic CARs, yielding $P_{11} \in (0.01, 0.03)$, $\lambda_{\min} \ge +0.0492 > 0$, and $S_{\mathrm{CHSH}} \le 2.260$ at every tested $x \in [0.10, 3.00]$.

---

## 3. Grid Convergence, TRIM, $V_{\mathrm{SO}}\to 0^+$, & Gauge Invariance ($G_0\dots G_{11}$)

- **$N_k$ Convergence ($N_k = 101, 201, 401, 601, 801$):**
  - $B_1$: $C^{(1,1)}_{\mathrm{spin}} = 0.683652 \to 0.683859 \to 0.683912 \to 0.683921 \to 0.683925$ ($N_k=401$ error $= 1.3\times 10^{-5}$).
  - $B_2$: $0.983063 \to 0.983073 \to 0.983076 \to 0.983076 \to 0.983076$ ($< 10^{-6}$).
  - $B_3$: $0.752058 \to 0.752290 \to 0.752348 \to 0.752359 \to 0.752363$ ($1.5\times 10^{-5}$).
  - $B_4$: $0.286863 \to 0.286820 \to 0.286798 \to 0.286784 \to 0.286788$ ($1.0\times 10^{-5}$).
  - $B_5$: $0.043391 \to 0.043646 \to 0.043630 \to 0.043641 \to 0.043608$ ($2.2\times 10^{-5}$).
- **TRIM Checks ($B_1, B_2$):** Odd ($201, 401$), even unshifted ($200$), and half-grid shifted ($200, 400$) grids agree to $\le 9\times 10^{-5}$ ($0.68384\text{--}0.68393$ on $B_1$, $0.983069\text{--}0.983077$ on $B_2$).
- **$V_{\mathrm{SO}}\to 0^+$ Continuity:** Smooth convergence from $V_{\mathrm{SO}}=10^{-1} \to 10^{-6} \to 0$:
  - $B_2$ ($n=0.004$): Spin $0.97953 \to 0.98146$; Band $0.41617 \to 0.97931$.
  - $B_1$ ($n=1.875$): Spin $0.68521 \to 0.68513$; Band $0.09962 \to 0.11375$.
- **Gauge Invariance $G_0\dots G_{11}$ ($B_2$, $n=0.004$):**
  - **Test A (naive fixed FT in band basis):** gauge-variant ($C^{(1,1)}_{\mathrm{band}}$ drifts across $0.00000 \dots 0.86895$ under $G_3, G_4, G_5, G_9, G_{11}$).
  - **Test B (covariant Wannier pullback):** invariant to **$\le 4.03\times 10^{-16}$** ($C^{(1,1)}_{\mathrm{band}}=0.19234$ identically across all $G_0\dots G_{11}$).
  - **Physical Spin Basis:** invariant even under Test A without pullback to **$\le 2.22\times 10^{-16}$** ($C^{(1,1)}_{\mathrm{spin}}=0.98308$).

---

## 4. Open-System CPTP Verification & Existing Codebase / Manuscript Audit

- **CPTP & Positivity Audit (`4,260` open-system evaluations):** Maximum Kraus completeness error $\max \|\sum_\alpha K_\alpha^\dagger K_\alpha - I\|_\infty = \mathbf{2.22\times 10^{-16}}$; minimum evolved density-matrix eigenvalue across all 5 channels, both bases, and $16\times 16$ many-body states is **$\lambda_{\min} = +5.87\times 10^{-14} \ge 0$**.
- **Existing Codebase Findings (Left Untouched for Faithful Audit):**
  1. `helicity_density_matrix.py` & `manuscript.tex` Eqs. (17)–(18) implement Approach A ($\rho^{\mathrm{corr}}$) rather than Approach B ($\rho^{(1,1)}$).
  2. `teleportation.py` (`fully_entangled_fraction`) omits the Badziag–Horodecki $\det(T) \le 0$ sign constraint (reporting $0.625$ instead of true $0.375$ on $\det(T)>0$ separable states).
  3. `observables.py` (`concurrence_xstate`) drops off-X-form coherences that are nonzero under Rashba SOC in off-diagonal spin/band sectors.
  4. `evolution.py` vs. `fidelity.py`: `evolution.py` uses $J_z = \mathrm{diag}(+1, 0, 0, -1)$ ($S_z$), whereas `fidelity.py` uses $\mathrm{diag}(+2, 0, 0, -2)$ ($\sigma_z$ sum, $4\times$ stronger collective dephasing exponent $s_2$).
  5. `manuscript.tex` Eqs. (5)–(6) retain stale $1/(8N_k^2)$ and $V_1/N_k^2$ normalization factors already corrected in `self_consistency.py`, and Sec. 2.1 uses `Nk=100, endpoint=True`.
- **Solver Continuation Fix During Audit:** During sweep diagnostics we uncovered and eliminated trivial-noise ($\sim 10^{-7}$) `fsolve` seed trapping in `U`-scans (`V1.2_n0.778` for $U \le 85$, `V0.5_n0.30` for $U \le 15$), ultra-low-filling $n \le 0.002$, and `U90_n0.778` at $V_{\mathrm{SO}}=2.0$ by enforcing downward continuation and strict condensation-energy/residual filtering (`solve_bdg_clean`), leaving zero branch discontinuities across all 1,300+ sweep points.

---

## 5. Offline Interactive Dashboard Verification (`jsdom`)

Tested `research/reports/density_matrix_comparison_interactive.html` (`9.79 MB`, inline `plotly.js-dist-min 4.3.1`) via Node + `jsdom`:
- External HTTP(S) `<script>` / `<link>` tags: **`0`** (100% offline self-contained).
- Sanitized RFC-8259 JSON payload (`allow_nan=False`).
- Exercised all **`11` tabs**, **`89` dropdown option changes**, search input filtering (`54` total rows $\to$ `6` filtered `"B2"` rows), and **`204` `Plotly.newPlot` calls** with **`0` runtime errors** and **`0` `NaN`/`undefined` trace coordinates**.
