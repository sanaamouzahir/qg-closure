# §G.3 audit: how N_{n−1} and Ṅ_n are formed (16 Oct 2026)

Read-only code audit. Sanaa's question (14:10): are N_{n−1} and Ṅ_n re-formed every step with the current L from the
stored f and Jf + f_t, or carried over from the previous step (stale L)?

**Answer: they are re-formed, in every runner that has produced results.** No runner stores N or Ṅ. Every runner
stores the states u and the values f(u) and Jf(u), and forms
N = f − L u and Ṅ = Jf + f_t − L f with the step's own L, every step. So a stale N_{n−1} cannot explain the strong
heater's first order or the blow-up at high contrast in the 3-D runs.

## 1. The spec with sections §A–§G

**Not found.** I searched for "§G", "G.3", "acoustic CFL" and "NOVELTY_POSITION" in:
- C:\Users\mouza\Downloads, top two levels (all .md/.txt files);
- new_bundle/ and new_bundle_v2/ (HEM_SCHEME_v1_1.md, HEM_SCHEME_v1_2.md, SUM_STABILITY_PROOF*.md);
- every .zip in Downloads, including bench1d_bundle_v2.zip, the novelty_calculations zips and sources_for_lane.zip
  (all .md/.txt/.tex members);
- CHEAPER_AND_NOVELTY.md, RHEM2_DEPLOY_SPEC.md and RHEM2_DEPLOY_SPEC (1).md (16 Oct 11:37);
- the repo's inputs/ folders (X4_hem_novelty/inputs, E7b results/inputs) and every .md/.txt file in the repo.

The only hit was "acoustic CFL" in bench1d/BENCH1D_PLAN.md inside the zip. That file has sections 1–13, not §A–§G.
No file has sections §A–§G. The spec Sanaa means has not reached the laptop. This audit therefore checks against her
order text and against `RHEM2_DEPLOY_SPEC (1).md` (sha256 ba3dda80…, rev. 21:10, "functional corrections").

## 2. What each runner does

### 2a. The locked-scheme runners (StepR family)

Runners: e31_run.py (deployed dfcedb81; local HEAD 035637f7), e31_run_x3.py (151f52a4), e31_run_x3v2.py, e31_run_x4e.py
(c1885da9), e31_run_x4e2.py, e31_run_x4g.py, e31_run_x4n.py. Also the non-RHEM entries of e31_run_x4r.py.
They all use the same step: E8 `Step8` → E10 `StepR` → E12 arm/S2 → E15/E16 wrappers (+ X4 token wrappers).

**What is stored between steps:** states and values only. The keys are `un2, fn2, un1, fn1, un, fn` (+ `Jfn` / `Jfn_emb`
= Jf at u_n, + item-5 `mem["q"]` = stored Jf quotients). No N and no Ṅ is ever stored.
- March shift: `hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u, "fn": fu}`
  - e31_run.py:2436, x3:2441, x3v2:2448, x4e:2445, x4e2:2451, x4g:2445, x4n:2454, x4r:2449
  - + `hist["Jfn_emb"] = q` under +embest/+hpred (x4r:2451).

**L is re-built every step.** A new step object is made every step (E15 e15_gpu.py:541, `st = cls(cx, hist, dt, …)`).
Its constructor builds `self.L = Lop(self.ops, self.un, "exact")` at u_n (E8 e8_step.py:188).

**N_n and N_{n−1}: re-formed with the current L.**
- E10 e10_reuse.py:376: `Nn, Nn1 = T("a_history", lambda: (fn - L(un), fn1 - L(un1)))`
- These feed the predictor (:377) and the right side `F = FM.F8(L, dt, un, Nn, Nn1)` (:385).

**Ṅ_n.** The locked scheme's right side has no Ṅ_n term: `F8 = P u_n + dt EW_n N_n + dt EW_{n−1} N_{n−1}`
(e8_formulas.py:28–30). Ṅ_n appears in three side uses, and each one is re-formed from stored Jf and f with the current L:
- item-5 pass-0 extrapolation: `Nd0 = (2 q_n − q_{n−1}) − L(2 f_n − f_{n−1})` (e10_reuse.py:358; inputs :434–437);
- the S2 estimator: `h["Jfn"] − L(h["fn"])` (e12_gpu.py:704–708);
- the +embest/+hpred history: `Ndn = h["Jfn_emb"] − L(h["fn"])` (x4s_switch.py:290–292).

**Ṅ(u_{n+1}) and N(u_{n+1}): formed fresh at every residual** from f(u) and the FD Jf(u):
`N, Nd = NNd(L, u, fu, Jfu)` = `(fu − L u, Jfu − L fu)` (e8_formulas.py:38–40; e8_step.py:224).

**f_t.** The locked runners never use f_t. The heater is frozen at the state time, so the residual is autonomous.

**+lpred (L at the predictor; X4lp, x4s_eform.py / x4s_eform_v2.py:345–381).** The +hpred predictor runs first at
L(u_n). Then the Lop point moves to u^P (`inner.un = uP`, cache cleared, :363–365), and `StepR.run` re-forms
N_n and N_{n−1} = f − L(u^P) u (e10_reuse.py:376). So these are re-formed too.

**Ramp / start steps and Δt changes.**
- The ramp sizes are h_r, h_r, 2h_r, …, dt/2 (ramp_sizes, x4r:296–303).
- Ramp step 0 uses the ts1 Taylor node `un1 = u0 − s f0, fn1 = f0 − s Jf0` (x4r:938). It is stored as u/f, so N is
  re-formed.
- Ramp steps k ≥ 1 use `hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu, "Jfn": q}` (x4r:2261; run:2248, x3:2253,
  x3v2:2260, x4e:2257, x4e2:2263, x4g:2257, x4n:2266). Because the sizes double, the node u0 always sits exactly one step
  back, so the spacing stays equal. This is asserted at x4r:2268.
- The switch to dt uses `hist = {"un1": u0, "fn1": f0, …}` (x4r:2312), again with equal spacing.
- At each size change, `size_change_reset` cuts the item-5 q history to one entry, so nothing is extrapolated across
  different Δt. L is rebuilt at every step regardless.
- Hermite/HEM-S start: the history slot holds `un1 = h f0, fn1 = h Jf0` (x4r:1073/1085). StepR then forms
  N_{n−1} = h(Jf0 − L f0) = h Ṅ0 exactly, whatever L is (docstring :1020–1023).

**Verdict (all StepR runners): RE-FORMED.** N_{n−1} = f_{n−1} − L_n u_{n−1}, and every Ṅ use = Jf − L_n f.

### 2b. The rHEM₂ round-1 runner (e31_run_x4r.py kind RHEM → x4_re31.py → x4_rhem2.py; job 26018473)

The deployed shas are checked equal to local: e31_run_x4r.py 21f0cf68, x4_re31.py 16eb352b, x4_rhem2.py d1ee3112.

- **Carried state:** `S = {u, um, f, fm, Jf, t, e_prev, crate}` (x4_rhem2.py:452 after a step, :481 after the start).
  This is exactly the spec §4 cache: f_n, f_{n−1}, (Jf + f_t)_n. No N or Ṅ is carried.
- **Steps 1–3 at L(u_n):** `self.setL(un)` (x4_rhem2.py:412), then
  `Nn, Nm, Ndn = fn - self.Lap(un), fm - self.Lap(um), Jfn - self.Lap(fn)` (:413). These are used only for the predictor.
- **Step 5, re-formed at L(u^P):** `self.setL(uP)` (:430), then the same line again (:431), and r is rebuilt (:432–433).
- **Residual:** `N = fu − L u`, `Nd = (Jf + f_t)(u) − L fu`, formed fresh at every evaluation (:254–257).
- **Estimate:** N(u_{n+1}) and Ṅ(u_{n+1}) use the step's L(u^P) (:437–440). Jf1 = J f + f_t is stored for the next
  step (:438, :452).
- **f_t:** goes through `prob.ft`. In 3-D, f_t = 0 (x4_re31.py:136–137; the heater is autonomous). The 1-D heater mirror
  uses the analytic f_t.
- **Start and Δt change:** the one-step start forms N0 and Ṅ0 at L(u0), then again at L(u^P) (:463–464, :470–471).
  On StepFail, dt is halved and the run restarts with the one-step start from the last accepted state (x4_re31.py:398–409).
  No history survives a Δt change.

**Verdict: RE-FORMED.** It matches spec §4 lines 2 and 5 to the letter.

## 3. Round 1 (26018473) against the production form Sanaa specifies

The runner implements `X4_hem_novelty/inputs/RHEM2_DEPLOY_SPEC.md` (sha256 38a7bc92…, 15 Oct 20:05). That version
predates rev. 21:10 (`Downloads/RHEM2_DEPLOY_SPEC (1).md`, ba3dda80…), which made functional corrections the production
loop. Neither version has the two-half-step start.

| feature | status | where |
|---|---|---|
| W-form (G = u − E⁻¹[…]) | **present** | x4_rhem2.py:7–9, 251–259 |
| one shared E⁻¹ action per weighted vector (Horner, then one partial-fraction action) | **present** | :193–199 (einv), :201–220 (weighted); predictor :418, residual :258, estimate :444; 1 action per Krylov vector :274 |
| L at the predictor (operator and multigrid rebuilt after the predictor) | **present** (on by default; +nopred is the ablation) | :430–433; L3D built at u^P, x4_re31.py:156–180 |
| functional corrections u ← u − G(u) with local contraction test ρ = (29/48)Δt‖(J−L)δ_P‖/‖δ_P‖ ≤ 0.5, Newton–GMRES fallback | **ABSENT** | newton() :332–401 takes a Newton–GMRES step at every correction (:345–346). ρ is never computed. rate_1 = min(1, crate) (:385), not max(min(1, crate), ρ) |
| stop rule rate·‖δ‖ ≤ θ·e_prev against the sharp embedded estimate (θ = 0.1, crate update) | **present** | :397, θ :64, crate :388–389; sharp estimate (one action) :440–445 (+embnd is the ablation) |
| inner heat-solve tolerance per spec §3 (not a fixed 1e-3) | **present, per RHEM2 spec §3(1)**: true relative residual ≤ 1e-10, with V-cycles counted | x4_re31.py:46 (SOLVE_TOL), :221; the +tcyc fallback arm :214–219. *If the §A–§G spec's §3 sets an adaptive tolerance, this cannot be checked (spec not found).* |
| predictor on the multigrid | **present**: the predictor's action goes through L3D(u_n).solve = GMRES with one X3 V-cycle per iteration, converged to 1e-10 | x4_rhem2.py:412, 418; x4_re31.py:193–227 |
| start = two half-steps (ramp K = 4 on the hot bump) | **ABSENT**: a one-step start at the full Δt, on the hot bump too, and also after a halving | x4_re31.py:371; x4_rhem2.py:456–482 |
| start solves by damped full Newton | **present**, but for the one-step start, not two half-steps. Tight Newton with the tangent re-formed at each iterate (Hessian on) and residual backtracking. The first two-step step is also tight | x4_rhem2.py:474 (tight = True), :345, :361–378; x4_re31.py:382 |

Two production features are missing, both from the order: functional corrections and the two-half-step start.
- Missing functional corrections changes the cost. Spec (1) §5 says the error is the same as full Newton.
- Missing the half-step start changes the start error. The queue's own note says the 1-D hot-spot mirror shows the
  one-step start 5–6× worse than exact history.

## 4. Recommendation

**Stop 26018473 and its successor 26084743 as not-production-form.**
- Their cost numbers (Newton–GMRES at every correction, about one action per Krylov vector) do not measure the production
  loop, which takes functional corrections with ρ ≤ 0.5.
- Their hot-bump errors carry the one-step-start penalty, not the two-half-step start Sanaa ordered.

Entries already finished stay usable as a full-Newton, one-step-start reference for accuracy only. Their history
formation is correct (§2b), so their errors are not contaminated by stale N.

The rebuild for round 1 should add exactly the two missing items:
1. functional corrections with the ρ test and the Newton–GMRES fallback;
2. the two-half-step start (ramp K = 4 on the hot bump) with damped full-Newton start solves.

Before the relaunch, the §A–§G spec must be placed in X4_hem_novelty/inputs/ so the build can be checked against it.
That matters most for its §3 tolerance rule and its §C.3/§F.

Not done by this audit: no job was cancelled, and no code or spec was edited.
