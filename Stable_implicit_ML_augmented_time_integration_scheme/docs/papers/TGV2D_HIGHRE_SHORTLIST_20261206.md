# 2-D high-Re / inviscid compressible TGV: shortlist

Date: 6 Dec 2026. Web-only literature search. No code, no cluster.

Tags: **[read]** = I read this in the paper's full text (PDF text extraction). **[snippet]** = seen only in a search snippet or abstract page. **[derived]** = my own algebra from the published formulas. **[unverified]** = from memory or not checked.

---

## 1. Criteria

The anchor must be:

1. **2-D**, doubly periodic (or reducible to it), and **compressible**: ideal gas with an energy equation preferred, so it matches a WENO5/HLLC finite-volume Euler/NS solver.
2. **High Re or inviscid** (μ = 0, or Re ≥ ~1e4).
3. Published with **reference values**: tables preferred, else figures with clearly defined quantities. An exact or analytic reference is best.
4. Feasible at 512² to 1024² on one GPU.
5. Heat conduction: optional. I record it where present.

**Physics fact that shapes the whole list [derived]:**
- The 2-D TGV, u = (sin x cos y, −cos x sin y) with p = P0 + ¼(cos 2x + cos 2y), is an exact steady solution of incompressible Euler.
- It is **not** an exact steady solution of ideal-gas compressible Euler with uniform ρ.
  - Momentum balances: ρ = 1 and u·∇u = −∇p.
  - Energy does not balance. With ∇·u = 0, the pressure equation gives ∂p/∂t = −u·∇p = −¼(cos 3x cos y − cos x cos 3y), which is not zero.
  - Identity used: cos 3x cos y − cos x cos 3y = 4 cos x cos y (sin²y − sin²x).
- Two consequences:
  - Run without a source term, the flow develops temperature/entropy and acoustic content of order Ma². It is not trivially steady.
  - Total kinetic energy is not exactly conserved: d/dt ∫½ρ|u|² = ∫p ∇·u ≠ 0 in general. The claim that "the inviscid TGV conserves KE in periodic domains" (Gassner, Winters & Kopriva 2016 [snippet]) holds only approximately, at low Ma.
- The papers that want an exact compressible TGV therefore add a manufactured energy (or pressure) source. With that source, the steady field is exact for all t.

---

## 2. Summary table

| # | Paper | 2-D? | EOS / equations | Re | Ma | Reference values | Fit to criteria |
|---|---|---|---|---|---|---|---|
| A | Dobrev, Kolev & Rieben 2012 (SISC) | yes | ideal gas, γ = 5/3, full Euler + energy source | inviscid | ≈ 0.77 at the max-speed points [derived] | exact steady solution for all t; L2 velocity error vs mesh (Fig 8.2, figure only) | **best exact ideal-gas inviscid anchor**; steady, so weak on time error |
| B | Vedral, Morgan, Kuzmin & Moore 2025 (arXiv) | yes | same problem as A, γ = 5/3 | inviscid | as A | exact; velocity fields at t = 0, 0.5, 0.75 (figures); grids 8² to 64² | re-use of A; confirms the source formula |
| C | Bermúdez, Busto, Dumbser et al. 2020 (JCP) | yes | ideal gas γ = 1.4, pressure-equation form of NS with heat flux | T1: inviscid; T2: μ = 0.1 | ≈ 1.7e-3 (p0 = 1e5) | **TABLE** of L2 errors (p, ρu) on 4 meshes | only tabulated ideal-gas inviscid 2-D TGV found; Ma far too low for an explicit WENO solver |
| D | Bernardelli, Gaburro & Dumbser 2026 (arXiv) | yes | weakly compressible **isothermal** (ρ = p/c0²), plus incompressible | inviscid | 1e-1 to 1e-5 | TABLE 3: ‖∇·u‖ vs c0 at tf = 0.25; Table 2: incompressible L2 errors | isothermal, not ideal gas; AP diagnostic only |
| E | Antuono & Marrone 2024 (Stud. Appl. Math.) | yes | weakly compressible **barotropic** (linearised EOS) | inviscid (exact at first order) and ν = 1e-3 | 0.1, 0.2, 0.3 | **analytic O(Ma²) correction** (acoustic-free initial data); pressure-error histories at (0.5, 0.5) (figures); one L1 table next to Fig 5 | only analytic compressible correction found; barotropic EOS, no energy equation |
| F | Dumbser, Peshkov, Romenski & Zanotti 2016 (JCP 314) | yes | ideal gas | μ = 1e-2 | low | analytic decay | **rejected by PI (low Re)** |
| G | Zhao, Protas & Shvydkoy 2024 (JFM 999 A64) | yes | **incompressible** Euler | inviscid | 0 | leading unstable eigenvalue λ ≈ 0.1424 ± 0.5875i; non-modal growth abscissa 1 | high-Re physics reference only; not compressible |
| — | 3-D only (excluded): Gassner–Winters–Kopriva 2016; Ranocha & Schütz 2024; Coppola et al. 2023; De Michele & Coppola 2023; Barsukow et al. 2017; KFVM-WENO 2024; A&A 2016 low-Mach table | no | ideal gas | inviscid / 1600 | 0.1 to 1.25 | KE, entropy, dissipation-rate histories | 3-D, so out of scope |

---

## 3. Candidates in detail

### A. Dobrev, Kolev & Rieben (2012): manufactured steady compressible TGV

- **Citation:** V. A. Dobrev, Tz. V. Kolev, R. N. Rieben, "High-order curvilinear finite element methods for Lagrangian hydrodynamics", SIAM J. Sci. Comput. 34(5), B606–B641 (2012). DOI 10.1137/120864672 [unverified DOI]. Read at https://computing.llnl.gov/sites/default/files/SISC-12.pdf (§8.1, p. B630) [read].
- **Setup [read]:**
  - Domain: unit box [0,1]², wall BCs v·n = 0.
  - ρ ≡ 1.
  - u = sin(πx) cos(πy), v = −cos(πx) sin(πy).
  - p = ¼(cos 2πx + cos 2πy) + 1.
  - Ideal gas, γ = 5/3, e = p/((γ−1)ρ).
  - Energy source: e_src = (3π/8)[cos 3πx cos πy − cos πx cos 3πy]. No body force.
  - Inviscid, no artificial viscosity. End time t = 0.75.
  - Lagrangian Q2-Q1 / P3-P2 / Q4-Q3 runs with RK2-avg / RK3-SSP / RK4 time stepping on 4 refined meshes. The mesh sizes are not stated in the text I extracted.
- **General-γ form [derived]:** e_src = π/(4(γ−1)) [cos 3πx cos πy − cos πx cos 3πy]. This gives 3π/8 at γ = 5/3. It matches B's formula.
- **Periodic form [derived]:**
  - The fields are 2-periodic, and v·n = 0 holds on every integer line, so [0,2]² doubly periodic is equivalent.
  - Rescaled to [0,2π]²: u = (sin x cos y, −cos x sin y), p = P0 + ¼(cos 2x + cos 2y). The total-energy source is S_E = ρ·de/dt = u·∇p/(γ−1) = (1/(4(γ−1)))(cos 3x cos y − cos x cos 3y).
  - The Mach number is set by P0. With P0 = 1 and γ = 5/3, Ma ≈ 0.77 at the max-speed points [derived].
- **Reference:** the exact solution, for all t. Published errors are L2 velocity error vs mesh size, Fig 8.2 (figure only; 2nd/3rd/4th order observed).
- **Regime:** inviscid, ideal gas, moderate Ma. No heat conduction.
- **Physical meaning:** a forced steady state. The only time content is the Lagrangian mesh motion, so in an Eulerian code it is a steady problem.

### B. Vedral, Morgan, Kuzmin & Moore (2025): same problem, newer source

- **Citation:** J. Vedral, N. Morgan, D. Kuzmin, J. Moore, "A structure-preserving Lagrangian discontinuous Galerkin method using flux and slope limiting", arXiv:2510.25395 (2025). https://arxiv.org/pdf/2510.25395 §8.1 [read].
- **Setup [read]:**
  - Ω = (0,1)², γ = 5/3, ρ0 = 1.
  - u0, p0 identical to A.
  - Energy source S_E with the prefactor π/(4(γ−1)). The extracted text is partly garbled; it is consistent with A [derived].
  - Grids 8², 16², 32², 64² (slab hex meshes).
  - Fields shown at t = 0, 0.5, 0.75 (Fig 2). Runs beyond t = 2 are reported stable.
  - Cites [12, 55, 62] for the problem; [63] for the source derivation.
- **Reference values:** figures only. No error table in §8.1.
- **Value:** independent confirmation of the setup and the source formula.

### C. Bermúdez, Busto, Dumbser, Ferrín, Saavedra & Vázquez-Cendón (2020): tabulated ideal-gas TGV

- **Citation:** A. Bermúdez, S. Busto, M. Dumbser, J. L. Ferrín, L. Saavedra, M. E. Vázquez-Cendón, "A staggered semi-implicit hybrid FV/FE projection method for weakly compressible flows", J. Comput. Phys. 421, 109743 (2020). arXiv:1802.10585, https://arxiv.org/pdf/1802.10585 §4.1 [read].
- **Setup [read]:**
  - Ω = [0,2π]², ρ = 1.
  - p = p0 + ¼(cos 2x + cos 2y) e^{−4μt}, u = sin x cos y e^{−2μt}, v = −cos x sin y e^{−2μt} + g t.
  - p0 = 1e5, γ = 1.4, Ma ≈ 1.7e-3.
  - Manufactured sources in the momentum and pressure equations. The pressure source contains the −u·∇p term from §1.
  - **T1:** g = 0, μ = 0 (inviscid steady). **T2:** g = −9.81, μ = 0.1.
  - Unstructured meshes M1–M4 (128 to 8192 triangles).
  - CFL_u = 0.5, i.e. CFL_c ≈ 294. This is semi-implicit and acoustics-implicit.
- **Reference values [read], TABLE 2:**
  - L2 errors in p and ρu, with convergence rates.
  - T1 LADER, p: 8.20e-2 / 4.49e-2 / 2.45e-2 / 1.29e-2.
  - The rest of Table 2 extracted with scrambled column alignment; I did not confirm which rows are T1 and which are T2.
- **Heat conduction:** the governing equations include q = −κ∇θ [read]. The κ value used in T2 is not found [unverified].
- **Limits:**
  - Ma ~ 1e-3 is impractical for an explicit compressible WENO/HLLC solver: the time step is set by the acoustic speed, about 600× smaller.
  - T2 is low-Re.
  - End time not located in the text [open check].

### D. Bernardelli, Gaburro & Dumbser (2026): isothermal weakly compressible TGV

- **Citation:** E. Bernardelli, E. Gaburro, M. Dumbser, "A structure-preserving semi-implicit finite volume scheme on vertex-staggered unstructured meshes", arXiv:2604.21906v2 (Nov 2026). https://arxiv.org/pdf/2604.21906 §4.1 [read].
- **Setup [read]:**
  - Ω = [0,2π]², CFL 0.9.
  - u = sin x cos y e^{−2νt}, v = −cos x sin y e^{−2νt}, p = P0 + ¼(cos 2x + cos 2y) e^{−4νt}.
  - Inviscid runs: ν = 0, tf = 0.25.
  - Compressible variant: ρ = p/c0² (isothermal barotropic), with c0 = 10 to 1e5, i.e. Ma ≈ 1e-1 to 1e-5.
  - Unstructured triangles, N = 100 and 200 per side.
- **Reference values [read]:**
  - Table 2: incompressible L2 errors, N = 20 to 100.
  - Table 3: L∞ discrete divergence vs c0, scaling as Ma². Example: second-order scheme, N = 100, c0 = 10 gives 3.83e-3.
  - KE history normalised by its initial value (Fig 2, figure).
- **Limits:** isothermal EOS, so not an energy-equation ideal gas. Short tf. The reference is a scheme property, not a flow quantity.

### E. Antuono & Marrone (2024): analytic weakly compressible correction

- **Citation:** M. Antuono, S. Marrone, "Weakly compressible approximation of the Taylor–Green vortex solution", Stud. Appl. Math. (2024) e12792. DOI 10.1111/sapm.12792. Open-access PDF at iris.cnr.it (record 20.500.14243/514488) [read].
- **Setup [read]:**
  - Barotropic NS with a linearised EOS, p = (ρ − 1)/ε, where ε = Ma² and Ma = U/c0 with U = max|u0|.
  - Perturbation expansion to O(ε).
  - Closed-form first-order potential, stream function, vorticity and pressure (eqs. 48–53, domain [0,1]²).
  - The **inviscid** first-order solution is exact (at that order).
- **Numerics [read]:**
  - Eulerian/ALE meshless SPH solver, periodic [0,1]², L/Δx = 200.
  - Inviscid runs at Ma = 0.1, 0.2, 0.3: pressure-error history at (0.5, 0.5), shown in Fig 2.
  - Viscous runs at ν = 1e-3 (Re = 1000): Fig 3.
  - Lagrangian SPH run at Ma = 0.1, L/Δx = 800: Fig 4.
  - Convergence of the L1 pressure error over T·c0 = 10, with a small table next to Fig 5.
  - Incompressible initial data produce acoustic "beating". The paper notes a finite-volume scheme sees the same (Kajzer & Pozorski 2024, JCP 498:112653 [snippet]).
- **Limits:** no energy equation (barotropic). Reference values are mostly figures.
- **Value:** the only published **analytic** model of the acoustic content of a compressible 2-D inviscid TGV at moderate Ma.

### F. Dumbser, Peshkov, Romenski & Zanotti (2016): rejected

- JCP 314; 2-D analytic viscous TGV at μ = 1e-2. Listed only for completeness; rejected by the PI as low-Re [not re-read].

### G. Zhao, Protas & Shvydkoy (2024): inviscid instability (incompressible)

- **Citation:** X. Zhao, B. Protas, R. Shvydkoy, "On the inviscid instability of the 2-D Taylor–Green vortex", J. Fluid Mech. 999, A64 (2024). DOI 10.1017/jfm.2024.946. Abstract page read [snippet-level: abstract only].
- **Content:**
  - 2-D incompressible Euler.
  - Leading unstable eigenvalue ≈ 0.1424 ± 0.5875i; the eigenfunction is singular at the hyperbolic stagnation points (≈ H^0.28).
  - Non-modal growth abscissa = 1.
- **Related:** Suman & Sengupta, arXiv:2505.18696 (2025), 2-D TGV DNS showing that round-off seeds the instability, with RK4 + Fourier pseudo-spectral [snippet].
- **Value:** the high-Re 2-D TGV is an **unstable equilibrium**. Any inviscid/high-Re run eventually leaves the TGV state through seeded instability. Truncation or round-off sets when that happens, which makes the departure time a scheme-dependent and noisy quantity.

### Checked and excluded (3-D only)

| Paper | What it uses |
|---|---|
| Gassner, Winters & Kopriva 2016, arXiv:1604.06618 | 3-D inviscid TGV, KE/entropy [snippet] |
| Ranocha & Schütz 2024, arXiv:2311.03883 §5.4 | 3-D inviscid, γ = 1.4 [read] |
| Coppola, Capuano, Pirozzoli & de Luca 2023, JCP (arXiv:2307.10918) | 3-D inviscid TGV, entropy history [read] |
| De Michele & Coppola 2023, arXiv:2210.01251 | 2-D tests use the isentropic vortex; TGV is 3-D, 32³ [read] |
| Coppola & Veldman ECCOMAS 2022 | 2-D Euler tests use the isentropic vortex only [read] |
| Barsukow et al. 2017, arXiv:1612.03910 | 3-D TGV at 128³ [read] |
| KFVM-WENO 2024, arXiv:2401.16543 | 3-D, Re = 1600 [read] |
| A&A 2016 aa27339-15 | low-Mach dissipation-peak table, Ma 1e-1 to 1e-6, peak t ≈ 8.17. The peak time indicates 3-D [snippet] |
| GKS 2025, arXiv:2508.08965 | 3-D, Ma = 0.1 and 1.25 [read] |

No 2-D compressible TGV at Re ≥ 1e4 with an ideal-gas energy equation and tabulated reference was found. That includes lattice Boltzmann work: what I found was low Re or near-incompressible.

---

## 4. Recommendation (ranked)

**Verdict: no paper fully qualifies.** I found no published 2-D, ideal-gas, high-Re or inviscid, unsteady TGV with tabulated reference values.

1. **Best exact anchor: Dobrev, Kolev & Rieben 2012 (A), with Vedral et al. 2025 (B) as a modern re-statement.**
   - Why: inviscid, ideal gas, full energy equation, exact for all t, moderate Ma ≈ 0.77. It is also easy to run doubly periodic on [0,2]² or [0,2π]².
   - Caveat: the flow is a forced steady state. In an Eulerian FV code the time-integration error on an exact steady state is small; what remains comes only from spatial truncation driving a transient.
   - Use: exact verification of the spatial operator and source handling, i.e. "the solver reproduces a published exact compressible solution".
   - Not suitable: as a stand-alone time-step-error benchmark.
   - Exact setup, periodic Eulerian version [derived from read formulas]:
     - Ω = [0,2]² periodic, ρ = 1, γ = 5/3.
     - u = sin πx cos πy, v = −cos πx sin πy, p = 1 + ¼(cos 2πx + cos 2πy).
     - Total-energy source S_E = (3π/8)(cos 3πx cos πy − cos πx cos 3πy). The general form is π/(4(γ−1)) × the same bracket.
     - Inviscid. tf = 0.75. Reference: exact fields at every t.
2. **Tabulated variant: Bermúdez et al. 2020 (C), T1.** The only 2-D ideal-gas inviscid TGV with an error **table** (γ = 1.4, p0 = 1e5). The Ma ≈ 1.7e-3 regime is unrealistic for explicit WENO5/HLLC. Usable only as a correctness spot-check at a tiny CFL.
3. **For acoustic and unsteady content: Antuono & Marrone 2024 (E).** It gives analytic acoustic-free initial data and shows the beating that incompressible initial data cause, at Ma 0.1 to 0.3. The EOS is barotropic, so an ideal-gas solver can be compared only approximately (isentropic linearisation, c0² = γp0/ρ0).
4. **Physics context: Zhao–Protas–Shvydkoy 2024 (G).** It frames any long inviscid run: the TGV is unstable (growth rate ≈ 0.14), so a departure or "crash" time is not a clean reference quantity.

**If the PI needs a true unsteady high-Re 2-D compressible anchor,** the closest honest options are:
- (a) Use A as the exact steady anchor, plus a self-generated unsteady reference by grid- and time-step refinement, labelled as such.
- (b) Switch families: the 2-D isentropic Euler vortex (exact, inviscid, unsteady advection, widely tabulated) or the double shear layer, which is not a TGV.

---

## 5. Open checks

1. Confirm the Dobrev 2012 DOI (10.1137/120864672) and read the mesh sizes and error values behind Fig 8.2 (figure only).
2. Bermúdez 2020: final time of T1/T2, the κ (heat conduction) value in T2, and a clean re-extraction of Table 2 to map rows to T1/T2.
3. Vedral 2025, ref [63]: the source-derivation paper. It may contain an Eulerian error table for the same problem.
4. Kajzer & Pozorski 2024, JCP 498:112653: a finite-volume weakly compressible 2-D TGV showing acoustic beating. Not read; it may contain an ideal-gas FV setup with figures.
5. Gassner–Winters–Kopriva 2016: verify the exact wording of the "KE conserved" claim against the pressure-dilatation identity d/dt ∫½ρ|u|² = ∫p∇·u.
6. Antuono & Marrone: check whether the table next to Fig 5 is complete (L1 pressure-error values) for a quantitative comparison.
