# Night campaign plan: NN2 + halves cheaper than ARK3 in 3-D (4 Nov 2026)

Spec: experiments/S5_3d/spec/BEAT_ARK3_NIGHT_20261104_spec.md v1. Research inputs (this folder): R1 (1-D vs 3-D), R2 (cheaper
E⁻¹), R3 (low-error crossover), R4 (fewer fallbacks). Decisions: LOG.md. Code: branch beat-ark3-night-20261104 off afd2d2dc.
Every ratio below written "ESTIMATE" is a projection from existing counts; the job replaces each with an exact pair.

## 1. What decides the race (from the R files)

- R1: 3-D has no step advantage. The acoustics are explicit in both schemes; Picard reaches q > 1 near 20·h_RK3 while
  ARK3 is stable to 30–40·h_RK3. Break-even is ≤ 13 E⁻¹ actions per kept step at 1e-9 (20–25·h_RK3). At 1e-7 we cannot
  win at any pass count.
- R3: at low error our cost already falls toward ARK3's: A1 is 1.15–1.3× ARK3 (ESTIMATE) at ε 4e-10–1e-9. It stalls
  because our observed order at small Δt is ≈ 2 (ARK3 ≈ 2.8–3). If order 4 held from Δt/h_RK3 5 to 2.5: 0.74–0.79×.
- R4: keeping the full step at large Δt loses accuracy where halves are cheap; the only arithmetic win zone is
  Δt/h_RK3 80–100 (acoustic CFL 3–5), where q = 2–5 and no accelerator in the record converges. Anderson's 19× error was
  a false stop (stop and rate on the accelerated update, not the residual).
- R2: no FFT solve (variable conductivity); f32 gains nothing; solver speed-ups that ARK3 also gets make the ratio worse.
  The one asymmetric lever: fuse the real + complex solve of each action into one lockstep Krylov loop (≈ −23 %,
  ESTIMATE; needs a timing gate). Fairness flag: our solves are warm-started (and inexact on passes); ARK3's are cold.
- Lead's additions (LOG D2–D3):
  - Production stops plus the bug fix (ff_B) are cheaper than A1 at the same ε on TGV. Against ARK3 at window 400
    (ESTIMATE): KH 1.11× at 4.0e-9 (Δt/h_RK3 5); TGV 1.14× at 2.3e-9 (Δt/h_RK3 10).
  - At small Δt the embedded estimate is 1 of 2.8–4.7 E⁻¹ actions per kept step (TGV N 160: 2.78 = 1.76 passes + 1).
  - The order-2 part is classical stiff ORDER REDUCTION of the rational weights: a Prothero–Robinson test with the
    exact rhem3 coefficients gives a formula order of 5.0 at λ = −1 and 3.0 at λ = −1e4. The one-step member drops to
    1.3–2 when stiff. The wrong-L (W-form) case behaves like the exact L. So the cause is not a bug, the lag, or the
    history. It needs new (uniformly accurate) weights: the E27 problem again. That is not a switch, and is out of
    tonight's scope.

## 2. Ranked levers (estimated gain, evidence, risk, GPU-h in this job)

| rank | lever | estimated effect on our cost at equal error (ESTIMATE) | evidence | risk | built tonight as | GPU-h |
|---|---|---|---|---|---|---|
| 1 | Order-2 cause (lever 5) | decisive: 1.2× → 0.74–0.79× if order 4 returned | R3 what-if; PR toy (D3): stiff order reduction | a fix = new weights (days) | DIAGNOSTICS only: 5 isolating arms + per-field / per-band error at T | 1.4 |
| 2 | Low error, production stops (lever 1) | KH 1.11×, TGV 1.14× today | LOG D2 (ff_B window 400 vs R3's ARK3 ladder) | none (measurement) | control bn_B + exact ARK3 pairs, windows 400 and 2000 | in 2–8 |
| 3 | Fused real + complex solve (lever 3, R2 FU) | −23 % of cost if pair ≤ 1.1× complex; gate ≤ 1.3× | R2 §3(d): the complex iteration costs 1.045× the real (latency-bound) | medium: new kernel path (vmap of the heat kernels), new priced key | rhem3 einv_pair + rhs/pair_solve.py; stage-0 probe gates the arm | 0.6 |
| 4 | Action-free estimate (lever 3, "fewer actions") | −12 to −24 % at Δt/h_RK3 10–2.5 (1 of 2.8–5.5 actions per kept step; E⁻¹ ≈ 67 % of cost); risk of a looser stop | ff_B step ledgers (LOG D2) | the stop tolerance grows with e_bound ≥ e_sharp: error may rise | rhem3 est_mode 'bound' | 0.3 |
| 5 | Solve tolerance 1e-10 outside the inexact rule | ≈ −5 % (≈ 1.5 of ≈ 11 iterations on the 1–2 cold solves per kept step) | 12 decades in 8.5 iterations (EINV_BREAKDOWN) | error floor at 1e-10 relative per solve (far below ε) | rhem3 solve_tol | 0.3 |
| 6 | Anderson with the residual stop + windowed rate (lever 2, R4 L2-1 + L2-3, declared bundle) | win only if ≥ 50 % of steps at N 20–25 (window 2000) converge in ≤ 10 passes: 0.55–0.9× KH, 0.68–1.05× TGV; R4 expects it to fail at q 2–5 | R4 §4–6 | medium | rhem3 pass_accel 'anderson' (port of 203d8e32 + R4's fix); plain Picard arm + its plain control | 0.6 |
| 7 | Early abort of stalled attempts (R4 L2-2) | TGV N 65 2.16 → 1.3, KH N 100 2.54 → 1.8: still > 1 | R4 §6 | low | NOT built (cannot cross 1 by R4's own projection) | 0 |
| 8 | Acoustics in L (structural, R1) | the 1-D step advantage, but only above acoustic CFL ≈ 3, where the error is ≥ 1e-3 for any implicit scheme (E29) | LOG D1 | high: no acoustic-implicit L for rhem3 exists; needs a 5-field non-symmetric shifted solve + preconditioner (E28/E29 factor) + a fully implicit ARK3 for fairness | NOT built; scoped for a later job (2–4 days of code + a pricing job) | 0 |
| 9 | Pieces levers (lever 4: the arm-P net of job 27794414, member-size pieces) | unknown; the pieces are ≈ 0 % of kept-step cost at Δt/h_RK3 ≤ 10 | — | — | NOT built (job 27794414 still running) | 0 |

## 3. Arms (window 400 unless stated; KH and TGV 64³; net 14ac168d; every rung recorded even when it breaks)

Control and single changes (each = the control + ONE declared change):
- **bn_B**: the control. Production stops + the piece-stop bug fix (= ff_B), rerun in this tree.
- **bn_est**: + the action-free estimate (est_mode 'bound').
- **bn_tol**: + 1e-10 for every solve outside the inexact rule (solve_tol).
- **bn_pair**: + the fused real + complex solve (einv_pair). Runs only if the stage-0 probe passes.
- Rungs for all four: N 160, 80, 40, 20, 16 (Δt/h_RK3 2.5, 5, 10, 20, 25; acoustic CFL ≈ 0.12–1.24).

Combined:
- **bn_win** = the control + the levers that the PRE-REGISTERED rule picks. The rule: lever L wins when
  s = (headline f-eq ratio to bn_B) × (ε ratio)^(1/2) < 0.97 on ≥ 2/3 of the 6 cells (N 40, 80, 160 × 2 cases), and
  every one of those cells completed. bn.py pick writes the result; nobody edits it by hand.
- **bn_all** = every lever, a declared bundle. If the probe fails it runs as bn_all_np (without the fused solve).

Window 2000:
- bn_B and bn_win at N 800 and 400 (Δt/h_RK3 2.5, 5).
- aa_ctl (plain Picard, the control's stops) and aa (+ Anderson bundle) at N 33, 25, 20 (Δt/h_RK3 60.6, 80, 100; CFL ≈ 3–5).

Order diagnostics (lever 5): window 400; tight stops and exact numerics (= ff_A2) + ONE change each; N 320, 160, 80
(Δt/h_RK3 1.25, 2.5, 5):
- **dg_A2**: the control.
- **dg_plain**: no net.
- **dg_Lfrz**: L frozen at the attempt's / piece's start (W-form, lagged L).
- **dg_rat**: the rational predictor (history / start construction).
- **dg_D**: the one-step member alone at h = Δt (N 800, 400, 200).
- Every row also records the error at T per field and per |k| band. Stiff order reduction predicts that the order-2
  error sits in the energy field's high-k bands.
- Not built: a no-heat / linear 3-D case (it needs a new case and a new reference). The linear evidence is the
  Prothero–Robinson toy (LOG D3, test_bn (5)). Job 27843588's arm A3 (exact-history start = A2) already excludes the
  start.

Imported (byte-identical copies, for exact pairs only): job 27843588's ff_A1 / ff_A2 / ff_B rows at both windows (R3's
list of 83 ARK3 runs plus the remaining window-2000 rungs), and job 27728303's stored ARK3 runs (the search cache).

ARK3 exact searches (hfa.search, integer N*, N* − 1 measured, monotonicity probe at N* − 2):
- window 400: cold rel l2 on every bn / imported arm; cold scheme norm on bn; WARM rel l2 + scheme on bn_win;
- window 2000: cold rel l2 on bn / aa / imported; cold scheme norm on bn_win / aa.
- "warm" = ARK3 with warm-started stage solves: the same warm rule as ours, same tolerance 1e-12. The inexact rule does
  not apply: ARK3 has no Picard passes.

## 4. Pre-registered acceptance (per (case, window, Δt) cell, never pooled)

A cell is ACCEPTED iff:
- (i) the run completed every step (status ok, finite, lands on T);
- (ii) an exact ARK3 pair exists in BOTH norms (relative l2 and the scheme norm): N* meets the error, and N* − 1 is
  measured and misses it (no interpolation);
- (iii) our headline f-eq, start ramp EXCLUDED, is below ARK3's f-eq at N* in both norms.

Rules for the report:
- The cold-ARK3 verdict is the spec's comparator. The warm-ARK3 verdict is printed beside it.
- The headline choice between them is Sanaa's open decision (below).
- Every row shows the start ramp f-eq in its own column, plus the total.
- The campaign goal (spec): ≥ 1 accepted cell at high q / acoustic CFL ≳ 1. Stated in advance: the projected wins
  (levers 2–5) sit at Δt/h_RK3 2.5–10 (acoustic CFL ≈ 0.12–0.5). At CFL ≳ 1 only the Anderson arm (window 2000,
  Δt/h_RK3 60–100) has a projected chance, and R4 expects it to fail. An accepted low-CFL cell will be reported as
  exactly that.

## 5. GPU-h (L40S, mit_preemptable, ONE job, --time 11:55, requeue + resume)

| stage | content | estimate |
|---|---|---|
| 0 | fused-solve probe (2 cases × 2 Δt × 5 repeats) | 0.2 h |
| 1, 7 | imports (copies) | < 0.05 h |
| 2 | 4 arms × 2 cases × 5 rungs (window 400) | 0.6 h |
| 3 | 5 diagnostic arms × 2 cases × 3 rungs | 1.4 h |
| 4 | bn_win + bn_all, window 400 | 0.4 h |
| 5 | ARK3 window 400 (≈ 100 targets cold, scheme, warm) + report | 2.0 h |
| 6 | window 2000: bn_B / bn_win at N 800, 400; aa_ctl / aa at N 33, 25, 20 | 1.1 h |
| 8–9 | ARK3 window 2000 (≈ 40 targets) + report | 2.5 h |
| total | | ≈ 8.3 h (≈ 8.3 GPU-h); the limit 11:55 leaves 3.6 h of margin; on pre-emption every stage resumes |

## 6. Open decisions for Sanaa

1. **Headline comparator:** cold ARK3 (as stored) or warm ARK3 (the same warm start as ours)? Both columns are produced.
2. **Price of the fused solve:** one lockstep iteration is priced at the job's MEASURED pair / complex iteration wall
   ratio × the table price of a complex iteration (job 27564772's table has no such key). Acceptable, or must a new
   unit-price job measure it?
3. **The order-2 fix:** new uniformly accurate weights for rhem3 (the E27 route) are the decisive lever (R3 what-if).
   Start that lane?
4. **Acoustics in L:** a later job (2–4 days)? Its E29 evidence says it pays only above acoustic CFL ≈ 3.
