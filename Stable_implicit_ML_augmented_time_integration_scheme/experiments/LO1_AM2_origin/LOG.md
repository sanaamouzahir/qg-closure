# L-O1 — where the AM² order term comes from (laptop) — LOG

Spec: `spec/LO1_spec.md` (Version 1 — Sanaa 2026-10-14, pasted in session; never edited).
SPEC_INDEX: pointer line appended in a new section "Coordinator additions" at the end of `experiments/SPEC_INDEX.md`.
That file is untracked in git, so it is NOT in the L-O1 commits (only the study's own files are committed).

## 2026-10-14 14:55 EDT — code lane (Opus): build + checks

### What was built (code/)
| file | what |
|---|---|
| `lo1_common.py` | paths, M ladder 2/5/10/20, pair orders, the A M² + B M⁴ fit (relative least squares; absolute fit stored beside it), E31's converged-solve rule class (`e31_run.make_dconv_rule`, imported), CPU policy |
| `lo1_1d.py` | 1D driver: `python lo1_1d.py <state> <arm> <kfac>`, arms base / phi / smooth, κ factor 0.3 / 1 / 3 |
| `lo1_3d.py` | 3D driver: `python lo1_3d.py <16|32> <arm> <kfac>`, arms base / phi, κ factor 0.3 / 1 / 3 |
| `lo1_kink.py` | arm (c): kink instrument (1D and 3D) and the 1D smooth-dissipation switch |
| `lo1_checks.py` | unit and identity checks (`1d`, `3d`) |
| `lo1_table.py` | the one table → `report/LO1_table.md` |
| `lo1_queue.sh`, `queue_LO1.txt` | gated laptop queue (31 items: 2 checks, 20 × 1D, 8 × 3D, table) |

### What each arm does (one change each, against its own base)
- **Base, 1D.** E31 lane P's 1D harness (`p_hermite_1d.StepSet`, imported). It runs the pe_pfloor weights in the unmultiplied dense form u − Δt W₁N − Δt² W_d Ṅ = R uₙ + Δt Wₙ Nₙ + Δt W₋ N₋, with R = E⁻¹P and W = E⁻¹(EW) by dense solves. The rest is E27 Step27 / E18 StepA: exact heat L at uₙ, FD chord, FD slope ε 1e-7, κ′ 6c preconditioner applied as M⁻¹E(X), FGMRES(10), and τ_in from the library state.
- **Base, 3D.** L-A2's `run_step`, arm H (`a2_march.py`, imported). It uses the E29 Step29 production pieces: the E-multiplied Horner forms with pe_pfloor, the FD chord, GCRO(10) with kept space, τ_in 3e-3, the heat-only T-form preconditioner, and guarded E1 + stall2g with the band off.
- **Converged-solve rule (both bases).** E31 ruling 8, using `e31_run.make_dconv_rule`'s own class. A step is accepted when |d| ≤ 1e-12, or when it has stalled (|d| ≤ 1e-9 and |d| ≥ 0.5 |d_prev|). The pass cap is 50. In 1D an adapter feeds StepA's pass update norms into E31's class. A FAIL from the base rule is logged and never decides.
- **Oracle start.** u(t₀) and u(t₀+Δt) come from the reference. The march starts at j = 2. The first step uses the step-1 slope form: in 3D, Jf(u₁) by the production FD quotient; in 1D, StepA's own FD product.
- **(a) exact φ weights.**
  - 1D: `e27_step1d.exact_weight_mats` (augmented expm, block form) in the same unmultiplied form, with the same preconditioner and the same rule.
  - 3D: `e27_krylov.make_exact_forms` in the E-multiplied production structure (E applied by Horner), so only the weights change. Its estimate tolerance is bound to 1e-13, which gives a measured error ≤ 7.4e-13 against dense on random vectors (see the checks below).
- **(b) κ scaling.** The same developed state and the same Δt = M·h_RK3 of the base κ. Only κ's scale changes (1D: kap0 × factor; 3D: `LapState(..., kappa_scale = ks × factor)`). Each κ gets its own reference.
- **(c) kink instrument.** It is free: no f in 1D, and one diagnostic f per accepted state in 3D, outside every solve and not counted in n_f. It counts per step the faces whose HLLC branch or S* sign changed, and the faces where an upwind eigenvalue (u − c, u, u + c, from face averages of the cell values) changed sign, between uₙ and uₙ₊₁.
  - 1D: HLLC parts are compiled from the production `euler1dh.hllc` source with only the return line replaced. This rebuilds `hllc` bit for bit.
  - 3D: E31's `_install_hllc_capture` hook.
  - **1D smooth control:** the production HLLC written in its exact |S| form, F = ½(F_L+F_R) − ½(|S_L|(U*_L−U_L) + |S*|(U*_R−U*_L) + |S_R|(U_R−U*_R)), with every |λ| replaced by √(λ²+δ²), δ = 1e-3 c and c = (c_L+c_R)/2. It is used in the step, the reference and the one-step cell. The developed start always uses the base f.

### Declared choices (spec silent or laptop-bound)
1. **1D "heated-wave library"** = the E28 library as L-A5 uses it (`la_lib1d.build`): wave_rest_h30, wave_m03_h30, wave_rest_r5, wave_m03_r5. N = 128, κ = kap0 T³, linear-weight f.
2. **Windows (common end time).**
   - 1D: T_W = 160 h_RK3 after a 100 h_RK3 developed start (the E27 O2-10 / E31-P / E35-M9 convention).
   - 3D: T_W = 60 h_RK3 from the copy's developed state, chosen for the laptop budget. At M = 20 that is the oracle interval plus 2 steps.
3. **References.** 1D: classical RK4 (`a2_ladder.rk4_to`) at h/32, with self-error from h/16. 3D: classical RK4 on `ops._f` at h/16 (a 6-line local integrator, declared), with self-error from h/8. L-A2's RK3 h/4 was judged too coarse for M = 2 converged errors. A cell is flagged reference-limited if its error is < 10 × (self-error / 16).
4. **One-step error from exact history.** ts = t₀ + 20 h_RK3. Start from u(ts − Δt) and u(ts), take one step in the step-1 form, and compare with the reference at ts + Δt (as E31's ONE cells).
5. **Fit.** Relative least squares over M = 2, 5, 10, 20. The table reports A, B and max |fit/e − 1|; the absolute-residual fit is stored too.
6. **3D face counts** include JAX-Fluids' N+1 faces per line, so the periodic face is counted twice. This is noted under the table.

### Checks — all PASS (code-lane run 14:30–14:55 EDT; results/checks/checks_{1d,3d}.json, logs/checks_*_codelane.out)
| check | result |
|---|---|
| φ at x = 0, scalar: exact weights vs pe_pfloor EW(0)/E(0), P(0)/E(0) | max 1.1e-16 (≤ 1e-14) |
| φ at x = 0, 1D matrices (kap0 = 0 state) | 2.4e-17 |
| φ at x = 0, 3D forms with L = 0: Krylov vs production Horner | 2.3e-16 |
| 1D dense φ vs independent quadrature (graded composite Gauss–Legendre, expm at each node; wave_rest_r5, M = 20, κ×3) | 4.7e-15 (≤ 1e-12) |
| Krylov forms at tol 1e-13 vs dense, same X, random right sides | 7.4e-13 (≤ 1e-12). At tol 1e-12 the measured error was 1.1e-11, which is why 1e-13 is used. |
| 3D Krylov at tol 1e-13 vs 1e-14 (16³, M = 20, κ×3, m_max 36) | 4.8e-14 |
| HLLC parts rebuild `euler1dh.hllc` | bitwise |
| smooth form at δ = 0 vs `hllc` | 1.8e-16 / 1.6e-16 |
| smooth switch off: production object restored, f bitwise | yes. With δ = 1e-3c, f changes by 3e-12 relative and the flux by 4e-14 to 6e-14 relative on the library states (fact, recorded) |
| converged rule: 1D adapter vs E31 decisions on synthetic sequences; 3D live class DconvRule, DTOL 1e-12, STALL 1e-9, cap 50 | PASS |
| switches off = base, bitwise: 1D step via the L-O1 path (instrument on, kfac 1) vs bare StepSet | same sha256 |
| switches off = base, bitwise: 3D step via `lo1_3d.step` (φ on then off, HLLC hook installed) vs `a2_march.run_step` before any switch; f(u) bitwise with the hook | same sha256 |
| f-law on that 3D step: n_f = 2(n_p+1) + 2 n_K + 2 n_true | 114 = 114. Smoke runs: 2/2 per cell on base and φ. 1D: not applicable (StepA counters), recorded as such. |
| κ×1 = base object | yes |

Smoke runs, in the scratchpad (not results):
- 1D wave_rest_h30 base, full ladder: every step accepted by the converged clause, 4 min.
- 1D wave_m03_r5 base / φ / smooth at M = 10 and 20 ran.
- 3D 16³ base and φ at M = 20: 2 steps each, f-law 2/2, φ about 50 s/step.

### Lessons registry (~/.claude/lessons.yaml) — flags
- **L011 (provenance).** The production code is imported throughout: steps, weights, rule, Krylov, HLLC hook, and the HLLC parts compiled from the production source. Three pieces are not production artifacts, all declared: the 3D RK4 reference integrator, the face-average eigenvalue definition of the instrument, and the smooth control flux (a new f by design, built from the production parts).
- **L014 (comments are claims).** `e27_krylov`'s TOL is an a-posteriori estimate tolerance, not an accuracy bound: tol 1e-12 measured 1.1e-11. The 3D arm therefore binds 1e-13, which measured 7.4e-13. `a2_march.run_step` has its docstring after the first statements, so it is a no-op string. Harmless; read-only, not touched.
- **L001 / L009 / L010.** The population is stated: all cells and all fields, production norms. The metric code path is the production Norm. The self-error keys carry a `selferr_what` label.
- No other violation found in the task's code path.

### Runtime estimate (laptop, behind the gate)
| items | estimate |
|---|---|
| 1D | about 4–10 min each (20 items) |
| 3D 16³ base | about 15–30 min each |
| 3D 16³ φ | about 1 h |
| 3D 32³ base | about 1–2 h each |
| 3D 32³ φ | about 5–6 h (last item) |
| total | about 12–15 h of laptop time |

The queue waits while any other study's python runs (X1 was running at 14:55).

## 2026-10-14 15:00 EDT — LO1 READY a319ea08 + checks logged

Start command (from `experiments/LO1_AM2_origin`, detached, parent PID 1):

    (nohup bash code/lo1_queue.sh >> logs/queue.log 2>&1 &)

- The queue waits while another study's python runs, or while free RAM is below the item's estimate (min 1.5 GB). It never stops or kills anything.
- It skips items already done (`code/queue_LO1.done`). A failed `chk_*` stops it. Create `code/STOP_LO1` to stop it between items.
- Progress is in `logs/queue.log` and `logs/<tag>.out`. Results go to `results/1d`, `results/3d`, and the table to `report/LO1_table.md`; regenerate it at any time with `python code/lo1_table.py`.
- Not started by the code lane.

[LAUNCH] 2026-10-14 14:57 EDT: lo1_queue.sh started detached, PID 7971, PPID 1; code clean vs a319ea08; first state WAIT chk_1d (2 other python procs).

## 2026-10-14 15:45 EDT — ORDERS (Sanaa, 14 Oct) implemented: δ arms, switch counts first, stagnation gate

The ruling is recorded verbatim in `ORDERS.md`. The spec is untouched.

### New arms
- `lo1_1d.py` arms `smooth1e-2` and `smooth1e-1`: δ = 1e-2c and 1e-1c, one change each. `smooth` (δ = 1e-3c) stays as the null control.
- Each δ arm's reference is RK4 h/32 integrated with the same smoothed flux. The flux's δ is stored in the reference file and checked on every load. A reference made with one flux is refused under another, so it is never mixed or silently recomputed.
- `install_smooth(δ = 0)` is now the identity: it restores the production `hllc` object.

### Order and the gate (`lo1_switch1d.py`)
- **Survey item (runs first):** for every 1D state it walks the reference trajectory (base f, base κ, 160 h_RK3, sampled every h_RK3). It writes the per-step switch counts (HLLC branch / S* sign; upwind-eigenvalue sign) for M = 2/5/10/20 to `report/LO1_switch_counts_1d.md`. It also writes `results/gate1d.json`.
- **March item:** after the base ×1 cells, it adds the counts measured inside the marches to the same report.
- **Gate rule:** a library state with zero crossings of both kinds is replaced, for the δ arms only, by the first candidate that has crossings. Candidates: `uvar03/02/01_<family>`, which is the same heated wave on a ripple u = A c sin 2πx, giving two stagnation points; la_lib1d builds it with the replaced state's κ0.
- **Effect on the queue:** δ items of a replaced state exit with "GATE SKIP". Candidates run only if the gate chose them, and then only base ×1 and the three δ arms. Without `gate1d.json` no δ arm runs.
- **Code-lane smoke (scratchpad, same deterministic code):**
  - wave_m03_h30 and wave_m03_r5 have 0 crossings. wave_rest_h30 has 32 and wave_rest_r5 has 104.
  - The gate would choose wave_m03_h30 → uvar01_h30 (A = 0.1; uvar03_h30 and uvar02_h30 also have 0) and wave_m03_r5 → uvar03_r5.
  - FLAG for the coordinator: each chosen replacement has only 2 crossings in its window. That passes the ">0" rule but is a thin test.
  - The binding decision is the queue's survey item, which writes `results/gate1d.json`.

### Checks (code lane, logs/checks_1d_codelane2.out; the live queue's chk_1d at 15:32 also passed: logs/chk_1d.out)
| check | result |
|---|---|
| ref_delta0_bitwise: the δ-arm reference path at δ = 0 vs the kinked reference | bitwise equal, all 12 marks |
| ref_delta_smoothed: the δ = 1e-2c reference records δ 1e-2 | yes |
| … it differs from the kinked reference at T | 8.5e-11 relative |
| … the same file is refused under the kinked flux | yes |
| all earlier 1D checks | PASS |

- The 3D code changed only in how the reference file is read: it is now loaded fully and closed before any replace (on Windows an open npz blocked `os.replace`; found in the 1D checks). chk_3d stays in the queue.

### Live queue
- PID 7971 (PPID 1), seen alive at 15:44 and not touched. `queue_LO1.txt` was rewritten atomically. The runner re-reads the file before every item, and it already moved from chk_1d to switch1d_survey under the new order.
- No restart is needed and the queue script is unchanged.
- Leftover temp file from the failed replace: `results/ref1d/wave_rest_h30__base__k1.npz.tmp5268.npz`. Not deleted (deletion rule).

## 2026-10-14 15:47 EDT — LO1 READY-2 50b64e87 + checks logged

The start command is unchanged. The live queue (PID 7971) picks up the new items itself.
