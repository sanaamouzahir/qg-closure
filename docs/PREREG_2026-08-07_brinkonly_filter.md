# PRE-REGISTRATION — brink-only Hou-Li rolloff (`NR_HLBRINK_SGSONLY_20P`)

Registered 2026-08-07, **written and committed before the run produced any
frame**. Nothing running was cancelled.

## The experiment

`rho(k) = exp(-36 (k_idx/128)^36)` applied to the **Brinkman penalization
source term only**, before it enters the RHS — not the state, not the
Jacobian, not the sponge/BC patch, not the injected closure, not the fine
twin.

New env flag `NR_HOULI_BRINK_ONLY=1`, mutually exclusive with `NR_HOULI`
(asserted at startup). Implemented in `nr_common.CoarseRollout._source`, the
one place the coarse source is assembled, so every runner inherits it.

**Not an L007 exemption.** The Brinkman term still receives the coarse
dealias with the rest of the patch sum; the rolloff is an *additional*
smoothing applied first. Recorded in meta under `houli_brink_only.l007`.

**Patch index confirmed from code, not assumed.** `nr_common` asserts
`len(patch_list) == 3` and `patch_list[-1] is jacobian_pq`, and itself
installs the gmask Brinkman at `patch_list[1]`. So `patch_list = [bc(+sponge),
brinkman, jacobian_pq]` and index 1 is Brinkman by construction. Patches are
evaluated **in order on one state** (the BC patch mutates `st.uh/vh` before
Brinkman reads them — measured ~6% if reordered), which the implementation
preserves.

**Bit-identity when off.** The legacy branch is the literal original
expression `sum(f(op, st) for f in op.patch_list[:-1])`, unchanged, so every
pending job that picks up the new file is unaffected.

## Why this is the right instrument (512 study, FPC-const, t = 45.09)

| source term | full-frame r.m.s. |
|---|---|
| **Brinkman penalization** | **277.1** |
| U-advection | 5.77 |
| J32 | 4.40 |
| sponge | 3.19 |

The penalization dominates the RHS ~60×. Aliasing of `chi*u` (3.6% of the
RHS) moves the solution *more* than the L007 band-restoration (13.4%),
because aliasing folds penalization content **down** into the resolved band;
and `J32` is grid-invariant to 2.2e-15, so the Jacobian is not the source.
Rolling off that one term attacks the contamination without damping the
resolved dynamics the way a state filter does.

## The run

| | |
|---|---|
| job id | **19830626** (`hlbrink20`) |
| out | `NR_HLBRINK_SGSONLY_20P` |
| arm | `NR_SGS=sgsonly` (`Pi_jac` recomputed every step, live) |
| filter | `NR_HOULI_BRINK_ONLY=1`, `NR_HOULI=0` |
| member / IC | FPC-const / `fine_ic_t45p09.npz`, t_start 45.09 |
| horizon | 20 T_shed, dt 2.5e-4, T_shed 2.9724 |
| `NR_SNAP_EVERY` | 5000 (3.0 T_shed frame is automatic at step 35669) |
| `code_sha` | `payload_nr_perfect_run_29cb36d3721a4d00` |

Clean one-change A/B against **both** `NR_SGSONLY_20P` (no filter) and
`NR_HL_SGSONLY_20P` (state filter, job 19828745).

## PREDICTIONS — registered before any frame

**P1 (coordinator's, primary).** The brink-only filter cuts far-field
contamination **as well as or better than** the state filter, *without* the
state filter's wake penalty.
Reference numbers, state filter: far-field r.m.s. 0.0728 → 0.0440 at
3 T_shed and 0.0653 → 0.0310 at 5.47 T_shed; wake r.m.s. 3.568 → 3.650 and
saturating fraction 4.10% → 4.22%.
Predicted: far-field r.m.s. ≤ 0.0440 at 3 T_shed, **and** wake r.m.s.
≤ 3.568 (no penalty).
**Falsified if** far-field > 0.0440 at 3 T_shed, or wake r.m.s. > 3.60.

**P2 (coordinator's, the negative half).** It will **not** fix the slab. The
wake r.m.s. ratio against the twin stays in **1.77–1.81**, because the slab is
a low-k structure from the missing Brinkman **commutator**, not a grid-scale
artefact, and no rolloff at k ≈ 109+ touches it.
**Falsified if** wake r.m.s. ratio < 1.4.

**P3 (mine — the norm/correlation split must be reported, tri-objective
law).** On the like-for-like metrics (`metrics.metric_row`, metric_version 4,
rig valid mask) I predict the brink-only arm lands **between** the two
existing sgsonly arms on `rel` and **at or above both** on `corr`:

| arm | `rel` @3T | `corr` @3T |
|---|---|---|
| `NR_SGSONLY_20P` (no filter) | 1.5480 | 0.4932 |
| `NR_HL_SGSONLY` (state filter) | 1.5962 | 0.4796 |
| **brink-only (predicted)** | **1.50 – 1.60** | **≥ 0.49** |

Rationale: the state filter damps resolved dynamics and cost 0.0136 of
correlation for no `rel` gain; removing that damping should recover the
correlation while keeping whatever the far-field cleanup buys.
**Falsified if** `corr` @3T < 0.4796 (i.e. no better than the state filter) —
that would mean the penalization rolloff damages resolved dynamics as much as
a state filter does, and the "sharper instrument" premise fails.

**P4 (mine — a stated risk, not a prediction of failure).** The Brinkman term
is what enforces the no-slip body. Rolling off its top band could soften the
body edge and *change the wake it sheds*, which would show up as a **drift in
`corr` that grows with horizon**, distinct from a grid-scale cleanup. Watch
`corr` at 3 T vs 20 T: if the 3 T value is fine but the 20 T value falls below
`NR_SGSONLY_20P`'s 0.4795, the filter is buying short-horizon cleanliness at
the cost of long-horizon fidelity, and that should be reported rather than
averaged away.

## TARGETING VERIFIED — measured before the run started

Rather than wait for the queue, the rig was built twice on the **same stored
state** (FPC-const, t = 45.0900, frame 166, CPU, one `source()` call each) with
the flag off and on. This verifies the *instrument*, not the experiment.

| term | norm | status |
|---|---|---|
| bc + sponge patch | 2.274242e+00 | **UNTOUCHED** |
| Brinkman patch, RAW | 1.985169e+02 | — |
| Brinkman patch, ROLLED | 1.952671e+02 | ratio **0.983629** |
| Brinkman removed | 3.046314e+01 | **15.35% of the term** |
| J32 | 3.114928e+00 | **UNTOUCHED** |
| U-advection | 4.079998e+00 | **UNTOUCHED** |
| total source, flag OFF | 1.966660e+02 | — |
| total source, flag ON | 1.951503e+02 | Δ = 15.68 = **7.97% of the source** |

**Decisive check.** The difference between the two sources equals
`dealias(brinkman_rolled − brinkman_raw)` to a relative residual of
**2.700e-16**. So the rolloff moved the Brinkman channel and nothing else —
measured, not asserted.

Rolloff shape actually applied: rho = 1.000 at 0.50 Nyq, 0.99527 at 0.78,
0.90020 at 0.85, 0.023738 at 0.94, 1.53e-13 at 1.00.

**A measurement worth keeping.** The rolloff only bites above ~0.9 Nyquist,
yet it removes **15.35%** of the Brinkman term's norm. The penalization source
therefore carries ~15% of its energy in the top decade of the spectrum — which
is precisely the grid-scale content the 512 study identified as folding into
the resolved band. The instrument is aimed at a channel that demonstrably
exists.

*Norm convention:* these are spectral L2 norms of the rfft half-spectrum, not
the full-frame physical r.m.s. quoted by the 512 study (Brinkman 277.1). The
two are different reductions of the same field and should not be equated.

## Verification the log must show (startup, before step 1)

`[houli-brink] TARGETING CHECK at first source() call:` printing
`|bc+sponge|` (UNTOUCHED), `|brinkman_raw| -> |brinkman_rolled|` with their
ratio, `|J32|` (UNTOUCHED), `|U-adv|` (UNTOUCHED) — so the targeting is
verifiable from the log rather than trusted. Plus
`[houli-brink] guards PASSED` confirming the state filter is off and the
`NR_SGS` mode is compatible.

## Caveat carried from the audit

`sgs_brink` is **incompatible** with this flag and the run asserts on it: that
mode recomputes the coarse Brinkman patch separately for its split identity,
and with the source rolloff active the two legs would disagree.
