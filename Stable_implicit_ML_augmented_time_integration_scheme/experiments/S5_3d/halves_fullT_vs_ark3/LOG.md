# halves_fullT_vs_ark3 — LOG

Spec: experiments/S5_3d/spec/HALVES_FULLT_VS_ARK3_spec.md (v1.4 window + cost rule; v1.3 equal-error rule).
Branch halves-fullt-vs-ark3-20261102 off cf983b31 (ARK3 comparator; 42aed9cf = ft3d is an ancestor, so ft3d is in the tree).

## 1. Design (2 Nov)
- code/hfa.py: thin driver. Stages `ref`, `arms`, `ark3`, each its own interpreter, one case per process.
  - arms: nnj.run_arm inside s5_run.cell, repeats 0 (each run executed ONCE, v1.4), with the ft3d wiring
    (warm start off) + rhem3 fallback_schedule 'halves' + substep_net 'on' (a) / 'off' (c). Ladder in whole N on the
    2000·h_RK3 window (KH N 100…20, TGV 80…20), stop at the first break.
  - per-step record (record only): every attempt of every step from rhem3 `_last_st['attempts']` (rejected ones
    included, every pass incl. the rejecting pass and its tested rate) + rhem3 piece_log (arrays dropped at once) +
    counter diff + ledger. Part C lacked the rejected attempts' passes; this records them.
  - break = status not ok, non-finite state, N_t != N, not on T, or a numerical exception (ValueError incl.
    LinAlgError, FloatingPointError, ArithmeticError: type, message, time and number of observed states). Any other
    exception = a code error row (.error.json), retried once, never called a break.
  - ref: the stored E31 h/4 files are extended (never rewritten): 4 h/4 RK3 steps from the stored c_last − 1 must
    reproduce the stored c_last file bit-exactly (else refused); then h/4 to 2000, saved on the 100·h grid; h/8 from
    the same state, the h/4 − h/8 difference in both norms at every grid point (own error of the extension).
  - ark3: equal Δt (N of every arm run) + the exact integer search per completed arm run: N* meets (err ≤ e_arm),
    N* − 1 misses (or breaks), both measured; probes guided by the measured slope (never a result); one extra probe at
    N* − 2 as the local monotonicity check; a contradiction among measured runs flags non-monotone.
- code/hfa_report.py: counts × the 27564772 L40S unit-price table (ft3d.cost_of / reclass / nn_specs → cost3d), per
  run and per step (attempt vs pieces); counts f, J·f, E⁻¹ actions, shifted solves, Krylov vectors, L forms /
  refreshes, net calls + MACs; q (a3c_metrics); tables per (case, Δt); PNG + CAPTIONS.md.
- Retrained follow-up: same tree, HFA_NET / HFA_NETSHA / HFA_ARMS=nn2_halves; rows go to runs/nn2_halves__w<sha8>/,
  references, plain arm and the ARK3 cache are reused; the ark3 stage then matches the new rows.
- Deviation noted: spec 3 RK3 — job 27564772's RK3 rows end at 400·h_RK3, not at this T, so none brackets (stated).

## 2. Tests (laptop CPU, u1venv; test_hfa.py; run via a junction %TEMP%/claude/hfaj, the worktree path is > 260 chars)
Run 1: (1) plan; (2) exact search on synthetic err(N); (3) ref: toy base, bit-exact last state, extension, h/8 own
error; a 1e-15-tampered base refused; (4) arms, both, forced rejections (test opts picard_rate 0.3, max_slow 0): every
formula step recorded, rejected attempts with their passes and the rejecting pass's tested rate, halves pieces chain to
Δt, no net in the plain arm, resume skips, a wrong sha refuses; (5) ARK3 equal Δt + 4 exact matches (N* meets, N* − 1
misses, both measured), the gate refuses; (6) report: every row priced (counts × unit prices), sum checks pass, csv / md
/ png + CAPTIONS.md, a NaN row ok; (7) sha gates. All passed. Every stage in a fresh interpreter, JAX_ENABLE_X64 unset.

## 3. Review (fresh-context Opus, diff vs spec v1.4)
2 blockers + 3 majors + 10 minors (docs/INCIDENT_LOG.md 2026-11-02). Fixed: tries count error rows only; break only when
raised inside integrators/ (else a code-error row); (a) ÷ (c) per NN2 arm_id; non-monotone bracket stops and is
recorded; c 0 file = u0 check; strict file regex; exception rows carry dt / N; options required; break step index +
message; E⁻¹ action rule labelled per method; plain words for weights on the canvas; restart cap 8. Verified, not
changed: the bit-exact check (job 27564772 ref8: own h/4 from u0 = stored file, rel l2 0.0, same rk3.make_rk3 path);
e31_run_x4r2_v3.py is sha-pinned by e31ctx at import (not re-gated here). Not changed: a code-error row ends the stage
with rc 1 and is retried only on a later requeue / resubmission (no in-process retry).
Run 2 (after the fixes): full suite (1)-(7), every stage in a fresh interpreter: all passed.
