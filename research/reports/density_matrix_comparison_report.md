# Comprehensive Comparison of Two-Site Reduced Density Matrix Formulations ($\rho^{\mathrm{corr}}$ vs. $\rho^{(1,1)}$) in the Correlated-Hopping Rashba Superconductor

**Repository:** `AmirhoseynpowAsghari/quantum-teleportation-and-dense-coding-in-open-quantum-systems`  
**Primary Analysis Script:** `research/density_matrix_comparison.py`  
**Master Dataset:** `research/data/density_matrix_comparison_results.json` & `research/data/csv/density_matrix_comparison_*.csv` (7 CSVs)  
**Interactive Offline Dashboard:** `research/reports/density_matrix_comparison_interactive.html`  
**Publication Figures:** `research/figs/density_matrix_comparison_fig{1..5}_*.{pdf,png}`  

---

## Executive Summary

We perform a rigorous, first-principles comparison between **Approach A** (two-particle Green's-function / density-density conditioned density matrix $\rho^{\mathrm{corr}}$) and **Approach B** (exact $(1,1)$ particle-number-projected two-qubit reduced density matrix $\rho^{(1,1)}$ via 4-mode Pfaffian Wick contraction) across both the **physical spin basis** $\{\uparrow, \downarrow\}$ and the **Rashba helicity-band basis** $\{+, -\}$, in the Hirsch–Hubbard correlated-hopping + Rashba spin–orbit-coupled (HHM) 2D superconductor ($t=1.0$, $\Delta t=4.5$, $N_k=401$ periodic Brillouin zone, verified to $N_k=801$).

### Core Findings

1. **Exact $16\times 16$ Fock Equivalence Theorem (verified to $\le 1.44\times 10^{-16}$):**  
   On orthogonal Wannier/spin modes, the full 4-fermionic-mode $16\times 16$ density matrix decomposes into conserved local-occupancy sectors $(n_A, n_B) \in \{0,1,2\}^2$. Approach A ($\tilde\rho^{\mathrm{corr}}$) is **always positive semidefinite** on orthogonal lattice sites and equals the exact linear mixture:
   $$W_{AB}\,\rho^{\mathrm{corr}} = P_{11}\,\rho^{(1,1)} + \big(\tilde\rho_A^{(1,2)} \otimes I_2\big) + \big(I_2 \otimes \tilde\rho_B^{(2,1)}\big) + P_{22}\,I_4, \qquad W_{AB} = \langle n_A n_B\rangle = P_{11} + 2(P_{12}+P_{21}) + 4 P_{22}.$$
   Because $(1,2)$, $(2,1)$, and $(2,2)$ blocks carry **zero off-diagonal two-qubit Bell coherence**, the spin correlation matrix satisfies $T^{\mathrm{corr}} = (P_{11}/W_{AB})\,T^{(1,1)}$ identically ($\le 6.38\times 10^{-17}$), proving the rigorous hierarchy:
   $$C(\rho^{\mathrm{corr}}) \le q_{\mathrm{dil}}\,C(\rho^{(1,1)}) \le C(\rho^{(1,1)}), \qquad q_{\mathrm{dil}} \equiv \frac{P_{11}}{W_{AB}}.$$

2. **Why `helicity_density_matrix.py` & `manuscript.tex` Eqs. (17)–(18) Collapsed at High Filling:**  
   At the manuscript benchmark $B_1=(U=75, n=1.875, V_{\mathrm{SO}}=0.5, \mathbf{r}=(1,0))$, doubly occupied pairs dominate ($P_{22}=0.78697$, $P_{12}=P_{21}=0.08866$, $P_{11}=0.02326$, $W_{AB}=3.52577$, $q_{\mathrm{dil}}=0.00660$). Consequently $\rho^{\mathrm{corr}}$ mixes $99.34\%$ classical identity/marginals into $0.66\%$ singlet weight, collapsing concurrence to $C^{\mathrm{corr}}_{\mathrm{spin}}=0$ and $F_{\mathrm{opt}}^{\mathrm{corr}}=0.50260$. By contrast, exact $(1,1)$ projection yields **$C^{(1,1)}_{\mathrm{spin}}=0.68391$**, **$F_{\mathrm{opt}}=0.89464$**, **$\chi_{\mathrm{DC}}=1.11990$ bits** (quantum dense coding advantage $>1$), **$S_{\mathrm{CHSH}}=2.23263$** (Bell violation $>2$), and **$D=0.60517$ bits**. Across the entire filling range $n \in [0.42, 1.99]$, $C^{\mathrm{corr}}_{\mathrm{spin}} \equiv 0$, whereas $C^{(1,1)}_{\mathrm{spin}} > 0$ for *all* $n \in (0, 2)$ except near zero-crossing nodes in intermediate regimes, reaching $0.97297$ at $n=1.99$.

3. **Rashba Spin-Precession Geometry ($D_{\mathrm{sing}}$ vs. $D_{\mathrm{LU}}$ Discovery):**  
   At $V_{\mathrm{SO}}=0$ ($B_7, B_8$), $\rho^{(1,1)}_{\mathrm{spin}}$ is an **exact isotropic singlet Werner state** ($D_{\mathrm{sing}} = 0.00000$). Turning on $V_{\mathrm{SO}} > 0$ breaks $SU(2)$ spin conservation via spatial Rashba spin precession across $\mathbf{r}=(1,0)$, driving the isotropic singlet trace distance $D_{\mathrm{sing}}$ up to **$0.27\text{--}0.35$** ($B_1$: $0.34506$, $B_2$: $0.28922$, $B_5$: $0.27027$, $B_9$: $0.32941$). Yet optimizing over **local unitaries** $U_A \otimes U_B \in SU(2)\times SU(2)$ reveals **$D_{\mathrm{LU}} < 10^{-3}$** ($B_1$: $0.00016$, $B_2$: $0.00013$, $B_5$: $0.00000$, $B_9$: $0.00093$)! Thus $\rho^{(1,1)}_{\mathrm{spin}}$ remains a **locally-unitarily rotated Werner state**, explaining why naive singlet teleportation fidelity $F_{\mathrm{sing}}$ drops sharply at $V_{\mathrm{SO}}>0$ (e.g., $0.79411$ at $B_1$, $0.60775$ at $B_9$) while Badziag–Horodecki optimal fidelity $F_{\mathrm{opt}}$ recovers full entanglement utility ($0.89464$ at $B_1$, $0.75487$ at $B_9$). Conversely, in the **helicity-band basis**, $n_+ \ne n_-$ produces large local polarization ($\|\vec{a}\| \le 0.9444$) and genuinely non-Werner states ($D_{\mathrm{LU}} = 0.29\text{--}0.63$).

4. **Resolution of $(U=90, n=0.30)$ Thresholds ($V_{\mathrm{SO}} = 1.041$ vs. $1.254$ vs. $1.28$):**  
   At $(U=90, n=0.30, \Delta t=4.5)$, the continuum linearized pairing instability crosses $\lambda_{\mathrm{cont}}=1$ at **$V_{c,\mathrm{cont}} = 1.04127$** ($N_k=801$; $1.04059$ at $N_k=401$). Between $V_{\mathrm{SO}}=1.041$ and $1.20$, the system sits in an exponentially weak BCS regime ($\Delta_0 < 3\times 10^{-3}$) until the **upper helicity band empties at the Lifshitz transition $V_L = 1.25384$** ($N_k=801$; $1.24761$ at $N_k=401$). The resulting Van Hove DOS jump triggers rapid SC gap growth ($\Delta_0 = 0.1116$ at $V=1.26$, $0.1767$ at $V=1.28$), producing sharp curvature peaks in $\partial^2/\partial V_{\mathrm{SO}}^2$ at $V=1.25\text{--}1.28$ (matching prior `part1` audit peak $1.28$).

5. **Open Quantum Systems & $16\times 16$ Particle Loss Before vs. After Postselection:**  
   All 5 Kraus channels satisfy CPTP trace preservation ($\le 2.22\times 10^{-16}$) and PSD ($\lambda_{\min} \ge 5.87\times 10^{-14}$). Under **Common Ornstein–Uhlenbeck dephasing**, $\rho^{(1,1)}_{\mathrm{spin}}$ at $\mathbf{r}=(1,0)$ relaxes inside the **$J_z=0$ decoherence-free subspace (DFS)**, retaining $C=0.3823, F_{\mathrm{opt}}=0.7941$ at $B_1$ and $C=0.8139, F_{\mathrm{opt}}=0.9380, \chi_{\mathrm{DC}}=1.4453$ at $B_2$ through $t=80$. Under **Lorentzian amplitude damping**, $B_1$ band $\mathbf{r}=(1,1)$ exhibits entanglement sudden death ($t=4.5$) and non-Markovian revival ($C=0.00267$ at $t=11.5$). Crucially, propagating the full **$16\times 16$ fermionic Fock state** under single-particle loss before postselection reveals a dramatic **filling dichotomy**: at high filling $B_1$, decay of $P_{22}=0.787$ pumps $P_{11}(t)$ up $10\times$ to $0.247$ (Markov) / $0.170$ (Lorentzian), but floods $(1,1)$ with unentangled broken on-site pairs so $C^{(1,1)}_{\mathrm{MB}}(t) \to 0$ by $t=1$; at ultra-dilute $B_2$ ($n=0.004$), $P_{22} \sim 10^{-9}$, so surviving postselected $(1,1)$ pairs retain $C^{(1,1)}_{\mathrm{MB}}(t) > 0.963$ at all non-nodal times while $P_{11}(t)$ decays exponentially.

---

## 1. Formal Definitions & Literature Context

| Concept | Approach A ($\rho^{\mathrm{corr}}$) | Approach B ($\rho^{(1,1)}$) |
|---|---|---|
| **Physical Operational Meaning** | Two-particle density-density conditional 2-spin RDM normalizing $\langle c^\dagger_{A\alpha} c^\dagger_{B\beta} c_{B\beta'} c_{A\alpha'}\rangle / \langle n_A n_B\rangle$. Includes $(1,2),(2,1),(2,2)$ backgrounds with weight $1, 1, 2, 4$. | Exact operational Wiseman–Vaccaro particle-entanglement sector projected onto **exactly 1 particle on site $A$ and 1 particle on site $B$**: $\rho^{(1,1)} = \Pi_{1,1}\rho_{AB}\Pi_{1,1} / P_{11}$. |
| **Canonical References** | Oh & Kim, *PRB* **71**, 144523 (2005); Aranzadi & Tamborenea, *PRB* **108**, 115408 (2023); Banouni et al., *MPLA* **39**, 2450128 (2024); `helicity_density_matrix.py` / `manuscript.tex` Eqs. (17)–(18). | Wiseman & Vaccaro, *PRL* **91**, 097902 (2003); Dowling, Doherty & Wiseman, *PRA* **73**, 052323 (2006) (Table 2 explicit A-vs-B map); Ramšak et al., *EPL* **86**, 40003 (2009); Mazza et al., *NJP* **17**, 013015 (2015). |
| **Where They Agree** | Dilute BEC-like limit ($n \ll 1$, e.g. $B_2, B_8$ at $n=0.004$): $P_{12}, P_{21}, P_{22} \ll P_{11} \implies q_{\mathrm{dil}} \to 0.987\text{--}0.9999$, so Approach A approaches Approach B ($C^A = 0.96357$ vs. $C^B = 0.98308$). | Exact upper bound $C^A \le q_{\mathrm{dil}} C^B$ holds universally; approaches $C^A / C^B \to 1$ as $n \to 0$. |
| **Where They Diverge** | High filling / metallic / large-$V_{\mathrm{SO}}$ regimes ($n \ge 0.42$ at $U=75, V_{\mathrm{SO}}=0.5$): $P_{22} \gg P_{11}$ destroys entanglement ($C^A \equiv 0$, $F^A_{\mathrm{opt}} \approx 0.50$) and breaks particle-hole symmetry. | Captures genuine $(1,1)$ spin/band Bell pairs all the way to $n \to 2$ ($C^B = 0.68391$ at $n=1.875$, $0.97297$ at $n=1.99$), restoring particle-hole continuity of spin singlet extraction. |

---

## 2. Benchmark Comparison Matrix ($N_k=401$, $r=(1,0)$, Spin & Helicity-Band Bases)

### 2.1 Spin Basis $\{\uparrow,\downarrow\}$ at $\mathbf{r}=(1,0)$

| Benchmark $(U, n, V_{\mathrm{SO}})$ | SC ($\Delta_0$) | $P_{11}$ | $q_{\mathrm{dil}}=\frac{P_{11}}{W_{AB}}$ | $C^A$ | $C^B$ | $F_{\mathrm{opt}}^A$ | $F_{\mathrm{opt}}^B$ | $F_{\mathrm{sing}}^B$ | $\chi_{\mathrm{DC}}^B$ | $S_{\mathrm{CHSH}}^B$ | $D_{\mathrm{disc}}^B$ | $Y_C$ | $D_{\mathrm{sing}}^B$ / $D_{\mathrm{LU}}^B$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $B_1\ (75, 1.875, 0.5)$ | Yes ($0.23289$) | $0.02326$ | $0.00660$ | $0.00000$ | **$0.68391$** | $0.50260$ | **$0.89464$** | $0.79411$ | **$1.11990$** | **$2.2326$** | $0.60517$ | $0.01591$ | $0.3451$ / **$0.00016$** |
| $B_2\ (75, 0.004, 0.5)$ | Yes ($0.07804$) | $0.00009$ | $0.98685$ | $0.96357$ | **$0.98308$** | $0.98786$ | **$0.99436$** | $0.93797$ | **$1.91618$** | **$2.7967$** | $0.96544$ | $0.00009$ | $0.2892$ / **$0.00013$** |
| $B_3\ (30, 0.100, 0.5)$ | Yes ($1.17991$) | $0.01442$ | $0.71821$ | $0.39945$ | **$0.75235$** | $0.79982$ | **$0.91745$** | $0.81642$ | **$1.26348$** | **$2.3618$** | $0.67363$ | $0.01085$ | $0.3558$ / **$0.00027$** |
| $B_4\ (90, 0.300, 0.5)$ | No ($0.00000$) | $0.05233$ | $0.83657$ | $0.15821$ | **$0.28680$** | $0.71940$ | **$0.76227$** | $0.69720$ | $0.49497$ | $1.4836$ | $0.28623$ | $0.01501$ | $0.2263$ / **$0.00000$** |
| $B_5\ (90, 7/9, 1.2)$ | Yes ($0.22529$) | $0.22771$ | $0.43013$ | $0.00000$ | **$0.04363$** | $0.57795$ | **$0.68121$** | $0.51414$ | $0.24347$ | $1.0251$ | $0.14653$ | $0.00993$ | $0.2703$ / **$0.00000$** |
| $B_6\ (75, 0.500, 0.5)$ | No ($0.00000$) | $0.13005$ | $0.66320$ | $0.00000$ | **$0.12160$** | $0.63742$ | **$0.70720$** | $0.65145$ | $0.31458$ | $1.1721$ | $0.18689$ | $0.01581$ | $0.1862$ / **$0.00001$** |
| $B_7\ (75, 1.875, 0.0)$ | Yes ($0.24234$) | $0.02130$ | $0.00604$ | $0.00000$ | **$0.68513$** | $0.50239$ | **$0.89504$** | $0.89504$ | **$1.12232$** | **$2.2347$** | $0.60684$ | $0.01459$ | $0.0000$ / **$0.00000$** |
| $B_8\ (75, 0.004, 0.0)$ | Yes ($0.00131$) | $0.00001$ | $0.99990$ | $0.98130$ | **$0.98146$** | $0.99377$ | **$0.99382$** | $0.99382$ | **$1.90937$** | **$2.7935$** | $0.96362$ | $0.00001$ | $0.0000$ / **$0.00000$** |
| $B_9\ (90, 0.300, 1.4)$ | Yes ($0.62198$) | $0.05389$ | $0.78881$ | $0.10314$ | **$0.26462$** | $0.70105$ | **$0.75487$** | $0.60775$ | $0.46835$ | $1.4431$ | $0.27030$ | $0.01426$ | $0.3294$ / **$0.00093$** |

### 2.2 Helicity-Band Basis $\{+,-\}$ at $\mathbf{r}=(1,0)$

| Benchmark | $P_{11}^{\mathrm{band}}$ | $q_{\mathrm{dil}}^{\mathrm{band}}$ | $C^A$ | $C^B$ | $F_{\mathrm{opt}}^A$ | $F_{\mathrm{opt}}^B$ | $\chi_{\mathrm{DC}}^B$ | $S_{\mathrm{CHSH}}^B$ | $D_{\mathrm{disc}}^B$ | $\|\vec{a}\|$ | $D_{\mathrm{LU}}^B$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $B_1\ (75, 1.875, 0.5)$ | $0.01314$ | $0.00374$ | $0.00000$ | $0.00000$ | $0.50043$ | $0.61545$ | $0.37953$ | $0.9640$ | $0.01247$ | $0.6215$ | $0.36372$ |
| $B_2\ (75, 0.004, 0.5)$ | $0.00002$ | $0.98659$ | $0.18305$ | $0.19234$ | $0.72768$ | $0.73078$ | $0.90326$ | $1.9585$ | $0.04559$ | $0.7412$ | $0.50589$ |
| $B_3\ (30, 0.100, 0.5)$ | $0.01067$ | $0.85854$ | $0.00000$ | $0.00000$ | $0.56221$ | $0.57246$ | $0.13018$ | $0.8270$ | $0.00030$ | $0.1004$ | $0.13480$ |
| $B_4\ (90, 0.300, 0.5)$ | $0.05345$ | $0.87450$ | $0.13219$ | $0.19521$ | $0.56186$ | $0.57073$ | $0.48084$ | $0.8364$ | $0.15389$ | $0.5748$ | $0.30884$ |
| $B_5\ (90, 7/9, 1.2)$ | $0.42836$ | $0.74009$ | $0.00000$ | $0.00000$ | $0.60424$ | $0.64084$ | $0.77077$ | $1.6749$ | $0.01745$ | $0.9167$ | $0.58999$ |
| $B_6\ (75, 0.500, 0.5)$ | $0.14615$ | $0.72211$ | $0.00000$ | $0.10614$ | $0.54690$ | $0.56495$ | $0.39975$ | $0.7439$ | $0.11553$ | $0.5461$ | $0.29415$ |
| $B_7\ (75, 1.875, 0.0)$ | $0.01065$ | $0.00303$ | $0.00000$ | $0.11375$ | $0.50062$ | $0.70458$ | $0.31305$ | $1.2048$ | $0.14916$ | $0.0000$ | $0.02912$ |
| $B_8\ (75, 0.004, 0.0)$ | $0.00001$ | $0.99994$ | $0.97922$ | $0.97931$ | $0.99307$ | $0.99310$ | $1.90067$ | $2.7904$ | $0.95520$ | $0.0000$ | $0.00068$ |
| $B_9\ (90, 0.300, 1.4)$ | $0.06033$ | $0.95825$ | $0.00000$ | $0.00000$ | $0.65731$ | $0.66417$ | $0.85013$ | $1.8636$ | $0.00131$ | $0.9444$ | $0.62732$ |

---

## 3. Direct Answers to Questions Q1–Q15

- **Q1 (Formal A vs. B equivalence & Fock proof):** Proven identically in spin and band bases to $\le 1.44\times 10^{-16}$. On orthogonal sites, $W_{AB}\rho^{\mathrm{corr}}$ equals $P_{11}\rho^{(1,1)}$ plus separable $(1,2),(2,1)$ blocks and $P_{22} I_4$. Hence $T^{\mathrm{corr}}=(P_{11}/W_{AB})T^{(1,1)}$ ($\le 6.38\times 10^{-17}$) and $C^A \le q_{\mathrm{dil}} C^B$ always.
- **Q2 (Why A fails at $n\ge 0.42$ and why `helicity_density_matrix.py` gave $C=0$):** At $U=75, V_{\mathrm{SO}}=0.5$, $C^{\mathrm{corr}}_{\mathrm{spin}}$ vanishes at $n=0.420$ ($0.00136$ at $n=0.415 \to 0.0$ at $n=0.420$) and remains identically zero across $[0.42, 1.99]$, because $q_{\mathrm{dil}}$ shrinks from $0.75$ down to $0.0066$ at $B_1$ (and $0.0003$ at $n=1.99$), pushing $T^{\mathrm{corr}}$ below the $1/3$ Werner threshold.
- **Q3 (Spin vs. helicity-band physics & $V_{\mathrm{SO}}\to 0^+$ continuity):** Spin $\rho^{(1,1)}$ has zero local polarization ($\|\vec{a}\|=0$) and carries full singlet-pair entanglement ($C^B=0.6839$ at $B_1$, $0.9831$ at $B_2$). Helicity-band $\rho^{(1,1)}$ reflects band population imbalance ($n_+ \ne n_-$), creating large local polarization ($\|\vec{a}\| \le 0.944$) and interference zeros ($B_1, B_3, B_5, B_9$ have $C^B_{\mathrm{band}}=0$, while $B_1$ at $\mathbf{r}=(1,1)$ has $C^B_{\mathrm{band}}=0.0979$). As $V_{\mathrm{SO}}\to 0^+$, spin converges smoothly to $V_{\mathrm{SO}}=0$ ($0.98146$ at $B_2$, $0.68513$ at $B_1$), and band converges smoothly to $0.97931$ ($B_2$) and $0.11375$ ($B_1$).
- **Q4 (SC vs. normal-state origin of entanglement $\Delta_{\mathrm{SC}}$):** In the normal state, Fermi-exchange antisymmetry creates substantial short-range spin entanglement ($C_{\mathrm{norm}}=0.56326$ at $B_1$, $0.28680$ at $B_4$, $0.12160$ at $B_6$). Superconductivity genuinely boosts spin entanglement at $\mathbf{r}=(1,0)$ across both domes ($\Delta_{\mathrm{SC}} C^B = +0.14135$ at $n=0.004$; $+0.12065$ at $n=1.875$), while **suppressing** helicity-band concurrence at high filling ($\Delta_{\mathrm{SC}} C^B_{\mathrm{band}} = -0.18614$ at $B_1$) via particle-hole mixing between $\pm$ bands.
- **Q5 (Operational teleportation $F_{\mathrm{opt}}$ vs. $F_{\mathrm{sing}}$, dense coding $\chi_{\mathrm{DC}}$, & Bell-CHSH $S$):** $F_{\mathrm{sing}}$ underestimates fidelity whenever $V_{\mathrm{SO}}>0$ because Rashba hopping precesses the singlet axis; Badziag–Horodecki $F_{\mathrm{opt}}$ exceeds the classical limit $2/3$ across all 9 spin benchmarks ($0.6812\text{--}0.9944$), whereas Approach A falls below $2/3$ for $B_1, B_5, B_6, B_7$. Dense coding beats 1 bit ($\chi_{\mathrm{DC}}>1$) in $B_1, B_2, B_3, B_7, B_8$ under Approach B (max $1.9162$ bits) vs. only $B_2, B_8$ under Approach A. Bell violation ($S>2$) occurs in $B_1, B_2, B_3, B_7, B_8$ (max $2.7967$).
- **Q6 (Quantum discord $D$ vs. entanglement $E_F$):** Even where entanglement vanishes ($B_4$ $\mathbf{r}=(1,1)$, $B_5$ $\mathbf{r}=(1,0)$ band, normal-state high-density $n\in[0.6,1.1]$), non-zero quantum discord persists ($D=0.012\text{--}0.187$), peaking at $0.96544$ ($B_2$).
- **Q7 (Werner & LU-Werner geometry):** Spin $\rho^{(1,1)}$ is $SU(2)$-exact Werner at $V_{\mathrm{SO}}=0$ ($D_{\mathrm{sing}}=0$) and **LU-equivalent to a Werner state** ($D_{\mathrm{LU}}<10^{-3}$) at all $V_{\mathrm{SO}}>0$, despite large $D_{\mathrm{sing}}\approx 0.27\text{--}0.35$. Band $\rho^{(1,1)}$ is genuinely non-Werner ($D_{\mathrm{LU}}=0.29\text{--}0.63$).
- **Q8 (Postselection probability $P_{11}$ & operational yields $Y_C, Y_E, F_{\mathrm{overall}}$):** $P_{11}$ peaks near half filling ($0.2564$ at $n=1.00$), creating a trade-off with $C^{(1,1)}$: Yield $Y_C = P_{11} C^{(1,1)}$ peaks at $0.0176$ ($n\approx 0.25$) and $0.0268$ ($n\approx 1.65$) rather than at $n\to 0$ ($Y_C=9.1\times 10^{-5}$ at $B_2$).
- **Q9 (Dependence on $n$, $V_{\mathrm{SO}}$, and $U$):** Low-$n$ BEC regime ($n\le 0.025$) shows $\Delta_0\propto\sqrt{n}$ and $C^B \to 1$; intermediate metallic corridor ($n\in[0.22,1.02]$ at $U=75$) retains normal-state Fermi-exchange $C^B$; high-$n$ dome ($n>1.02$) shows strong $\Delta_{\mathrm{SC}}$ enhancement. Along $U \in [10,160]$, $(n=7/9, V_{\mathrm{SO}}=1.2)$ exhibits smooth monotonic SC decay from $D_0=5.685$ ($U=10$) down to $0.225$ ($U=90$) and vanishes above $U\approx 93$.
- **Q10 (QPT & Lifshitz derivative markers + $(U=90, n=0.30)$ resolution):** Along $n$ ($U=75, V=0.5$, $[0.05,1.95]$), $\partial^2\Delta_0/\partial n^2$ and $\partial^2 C^B/\partial n^2$ peak sharply at the Lifshitz transition $n_L=0.071$ ($n\approx 0.080$ on grid) and $n_{c,2}\approx 1.02$ / $n_L=1.929$. At $(U=90, n=0.30)$, $V_{c,\mathrm{cont}}=1.0413$, $V_L=1.2538$, and curvature peaks occur at $V=1.25\text{--}1.28$.
- **Q11 (Spatial decay & range):** At dilute $B_2$ ($n=0.004$), $C^{(1,1)}_{\mathrm{spin}}>0$ extends across 16 lattice vectors up to $|\mathbf{r}|=5.385a$ (coherence length $\xi \gg a$); at high-density $B_1$ ($n=1.875$), $C^{(1,1)}_{\mathrm{spin}}$ is short-ranged ($0.6839$ at $(1,0)$, $0.1446$ at $(1,1)$, $0$ for $|\mathbf{r}|\ge 2a$).
- **Q12 (Noncanonical $\mathbf{r}=0.25a$ breakdown & Löwdin fix):** Raw Wick evaluation at $\mathbf{r}\notin\mathbb{Z}^2$ violates fermionic CARs, yielding unphysical $P_{11}>1$ ($x\le 0.25$), negative $P_{11}<0$ ($x=0.75,1.25,1.50$), negative eigenvalues ($\lambda_{\min}=-0.1147$ at $x=0.25$), and fake super-Tsirelson $S_{\mathrm{CHSH}}=4.1229$. Löwdin symmetric orthogonalization restores $P_{11}\in(0.01,0.03)$, $\lambda_{\min}\ge 0.049 > 0$, and $S_{\mathrm{CHSH}} \le 2.26$ for all $x$.
- **Q13 (Open-system 5-channel dynamics & DFS):** Common OU dephasing preserves $C^{(1,1)}_{\mathrm{spin}}$ indefinitely inside the $J_z=0$ DFS ($0.3823$ at $B_1$, $0.8139$ at $B_2$ at $t=80$), whereas independent dephasing, Markov AD, and depolarizing suffer monotonic decay / ESD. Lorentzian AD induces non-Markovian revivals ($B_1$ band $\mathbf{r}=(1,1)$ ESD at $t=4.5$, revival $0.00267$ at $t=11.5$; $B_2$ spin revival $0.269$ at $t=11.5$).
- **Q14 ($16\times 16$ many-body loss before vs. after postselection):** At $B_1$, on-site $P_{22}$ decay boosts $P_{11}(t)$ $10\times$ (up to $0.247$) while destroying $C_{\mathrm{MB}}^{(1,1)}(t)$ by $t=1$; at dilute $B_2$, $P_{11}(t)$ decays with $\eta(t)^2$ while surviving postselected pairs preserve $C_{\mathrm{MB}}^{(1,1)}(t) > 0.963$.
- **Q15 (Numerical convergence, TRIM, & gauge invariance):** All integer-$\mathbf{r}$ benchmarks converge to $<3\times 10^{-5}$ by $N_k=401$ vs. $N_k=801$, agree across odd/even/shifted TRIM grids to $\sim 10^{-5}$, and verify $G_0\dots G_{11}$ gauge invariance to $4.03\times 10^{-16}$ (covariant band) and $2.22\times 10^{-16}$ (physical spin).

---

## 4. Figure & File Inventory

- **Figures (`research/figs/`):**
  - `density_matrix_comparison_fig1_fock_and_benchmarks.{pdf,png}`
  - `density_matrix_comparison_fig2_density_phase_diagram.{pdf,png}`
  - `density_matrix_comparison_fig3_vso_u_and_qpt.{pdf,png}`
  - `density_matrix_comparison_fig4_spatial_and_convergence.{pdf,png}`
  - `density_matrix_comparison_fig5_open_systems.{pdf,png}`
- **Data (`research/data/` & `research/data/csv/`):**
  - `density_matrix_comparison_results.json`
  - `density_matrix_comparison_{benchmarks,n_scan,vso_scan,u_scan,r_profiles,open_systems,convergence}.csv`
- **Interactive Dashboard:** `research/reports/density_matrix_comparison_interactive.html`
- **Validation & QA Report:** `research/reports/density_matrix_validation_report.md`
