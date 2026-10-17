# READY: v3, every step attempt recorded (2026-10-17, Opus code lane)

This answers the STOP in `report/ROUND1_PRODUCTION_VERDICT_20261017.md` §4: a failed step attempt left no record. Built and tested on the laptop CPU only. Nothing was queued, deployed or launched.

## What changed

- **No numerics change.** With the same inputs, the accepted-step trajectory is bit-identical to v2 (see the test below).
- **Every step attempt is recorded.** An attempt that fails becomes a record with status `failed_attempt`. It carries:
  - the step index j, the attempt number (`attempt` = restart count + 1, plus `attempt_at_j`), t, dt, and the target unit c;
  - whether the step was tight, and the loop: `corrections` (functional with the Newton fallback) or `newton(tight)`;
  - for each correction: the mode (`picard` / `newton` / `tight_newton`), ρ, |G| at its start, Krylov vectors and the final GMRES relative residual, and the backtracking outcome (`accepted_full` / `accepted_lam` / `converged_full_step` / `floor_accept` / `failed`, with the halving count);
  - n_switch, and `switch_at` (the correction where ρ > 0.5 sent the loop to Newton);
  - the failing correction (`fail_corr`). On the correction cap this is a `cap_reached` entry holding |G| after the last correction;
  - the predictor used and the guard decision with its numbers: the limit, |u^P − u_n|, its ratio to the limit, and whether u^P and the linear extrapolation were admissible;
  - the failure reason string (same text as v2);
  - the counters for the attempt (n_f, n_J, n_S, n_krylov, …) and its wall time, plus a summary of its shifted solves.
- **Failed starts.** When a start fails, its converged sub-steps are kept as `discarded_substep` records, in order, before the failing solve.
- **Accepted records** gain the same new fields and `status: accepted`. Every v2 key keeps its v2 value.
- **Totals.**
  - `totals`, `totals_start` and `per_step_regular` still count accepted records only, so they compare with v2.
  - New: `totals_failed_attempts` and `totals_all_attempts`.
  - New: `n_failed_attempts` and `n_discarded_substeps`.
  - Each halving entry lists the step files of its failed attempt.
- **c-rounding fix** (INCIDENT_LOG 2026-10-16):
  - c is an exact unit count built from integer step counts: M / 2^halvings per step, times the exact power-of-two ratio for start sub-steps.
  - It is stored as an int when integral, so the runner's `ref_path` test |c − round(c)| ≤ 1e-9 holds exactly.
  - It is asserted against the float time, with tolerance 1e-6·max(1, c).
  - Each record has `err_status`: scored / no_reference / not_integral / no_state. If a reference exists but was not scored, the code raises.
- **`final_err_label`** now tells "window end reached, no reference at this unit" apart from "window end not reached". This was flag (b) in the ceiling verdict §8.

## Files (sha256 of the committed LF bytes)

| file | role | sha256 |
|---|---|---|
| `scheme/code/x4_rhem2_v3.py` | step, copy of `x4_rhem2_v2.py`@11526ba5 + attempt records | f206955a… |
| `scheme/code/x4_re31_v3.py` | 3-D adapter, copy of `x4_re31_v2.py`@668a5960; entry kind **RHEMP3** | ecd0eb36… |
| `scheme/code/build_runner_x4r2_v3.py` | builds the runner from the committed `e31_run_x4r2.py`@4387a0d5 (13 changed lines) | 21c7b212… |
| `E31_lock_scheme/code/e31_run_x4r2_v3.py` | runner = `e31_run_x4r2.py` + kind RHEMP3 → `x4_re31_v3` (RHEM and RHEMP unchanged) | 4c8f919d… |
| `scheme/code/test_x4r2_v3_attempts.py` | tests (no jax) | 93d93b96… |

The v2 files and `e31_run_x4r2.py` are untouched. Jobs 26097951 and 26101337 imported them.

## Test result

`python -I test_x4r2_v3_attempts.py`: **6 / 6 PASS**, about 15 s on the laptop CPU, numpy and scipy only.

- **Bit identity, step core: YES.** `x4_rhem2_v2.march` was compared with `x4_rhem2_v3.march` on 11 cases, all on 1-D grids with M = 16 / 32:
  - heater, hot spot and Burgers;
  - the starts half2, ramp4 and ramp4ts;
  - natural halvings, the Newton fallback firing, a correction cap of 2 or 3, a GMRES cap of 3, and a failed_step.

  Final states are `np.array_equal`. Every accepted record matches on every v2 key except wall time. The v2 fail markers are unchanged. There is exactly one `failed_attempt` per StepFail.
- **Bit identity, 3-D adapter: YES.** `x4_re31_v2.run` was compared with `x4_re31_v3.run`, with the 1-D problem in place of Prob3D and a fake runner. That covers 3 runs: the H1_128-like half2 cell, and a ramp4 cell with natural and with forced halvings. Every saved state and every v2 error is bit-identical, and the halvings match.
- **c-rounding regression: PASS.**
  - Setup: H1_128 h and t0 as recovered from round 1, M = 450, 20 intervals.
  - v2 stores c = 8999.999999999 and loses the window-end error, with label "not reached".
  - v3 stores c = 9000 (int) and scores it from the identical state, with label "at the window end". That is the only error that changes.
- **Machine check: PASS.**
  - Static, by AST:
    - StepFail is constructed only in `RHEM2._fail`.
    - Every raise in `newton` / `corrections` goes through `_fail`.
    - Every correction call in `step` / `start` sits in a try whose StepFail handler calls `_attempt_record` and re-raises.
    - `start_rule` adds the discarded sub-steps, and `march` keeps `ex.records`.
    - The adapter's handler writes, keeps and logs the records.
    - No `round(` is used for c.
  - Runtime: a forced failure (correction cap 3, Burgers) yields a complete `failed_attempt` record. It shows the fallback firing inside a failing functional step: modes picard, picard, newton, cap_reached; switch_at [3]; ρ > 0.5; GMRES rel ≤ 1e-9. That is exactly the round-1 question.
- **Unrelated failure (not caused by this change):** `E31_lock_scheme/code/test_x4r2_rescore_v1.py::test_real_round1_entries` now fails. Its data glob `RHEM*__*` also picks up the round-1 production `RHEMP__*` entries fetched after it was written (125 dropped checkpoints, the round-1 verdict §5). Its 3 code tests pass. It is left untouched.

## What a re-run would need (not done; it waits for Sanaa's rulings)

1. **Rulings first.** These are each one change, from the round-1 verdict §9:
   - the hot-bump tight-step predictor (u_n guess on the tight step only);
   - the heater functional loop (`+newtonk`, or an observed-rate trigger for the fallback);
   - optionally, the tight-solve floor tolerance.

   v3 changes none of them: its numerics are v2's.
2. **Entry ids** use kind `RHEMP3|<case>|x<M>|<mode>[+opt]`. The options are the same as RHEMP. They write `RHEMP3__*` entries, so the round-1 `RHEMP__*` entries are neither skipped by `done()` nor overwritten.
3. **A chain script** for `e31_run_x4r2_v3.py`, written by hand like `e31_job_x4r2.slurm`. Its sha check covers `e31_run_x4r2_v3.py`, `x4_re31_v3.py` and `x4_rhem2_v3.py`. Deploy as bytes with sha stamps, through the usual payload route.
4. **Fetch and analysis tools** must read the new `fail_<j>_a<attempt>.json` step files. They must split `row.steps` on `status`: aggregate only `accepted`, and report `failed_attempt` / `discarded_substep` separately. The fetcher's `an_r1.py` split by "first step with modes" must not be reused.
5. **The identity smoke** (`SMOKE__TGVm_64__x10__n72`) is unchanged, because it is not an RHEMP3 entry. The GPU path of `x4_re31_v3.py` (jax Prob3D, multigrid solves) has run only through the shared v2 code. The first job should open with one short RHEMP3 cell, checked against its RHEMP twin bit for bit (for example `RHEMP3|HOT_64|x200|n4` against round 1's 1.6213e-4 at unit 800).
