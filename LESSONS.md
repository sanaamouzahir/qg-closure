# LESSONS — readable digest of the executable registry

Canonical source: `~/.claude/lessons.yaml` (mirrored at
`~/.claude/projects/C--Users-mouza-Downloads-qg-closure/memory/lessons.yaml`).
This file is the human-readable mirror only — edit the YAML, regenerate this.
Registry schema: id / trigger / invariant / detection / enforcement /
provenance / occurrences. Retro rule: a lesson without detection AND
enforcement is not closed after its second occurrence.

L008–L017 extracted from the 2026-08-04 tandem/mask/rollout full audit
(`docs/AUDIT_2026-08-04_tandem.md`).

---

## L001 — population-mask

**Invariant.** Every spectrum, metric, or comparison is computed on an
explicitly stated pixel population; the training valid mask is the default,
and it applies to input and injected fields, not just losses.

**Incidents.** ORDER-T b(k) full-domain vs valid T_Z ratio (2026-08-01);
gpres spectra panel unmasked (2026-08-03); tandem raw arm injected unmasked
Pi (2026-08-03).

**Machine check.** semgrep on FFT calls without a mask product or
`@requires_mask`; `labguard.assert_population_labeled(meta)` before any
figure/table save.

## L002 — units-are-contract

**Invariant.** Fitted normalization constants define the units of whatever
inverts them; never re-apply a conversion without reading the fitted-constant
units, never recompute frozen profiles at eval.

**Incidents.** 2026-08-01 transfer-deficit false alarm (double D^2/U(t)^2
conversion).

**Machine check.** semgrep for predict-result multiplications by D/U
expressions outside the one audited site; docstring units tags +
`labguard.assert_units`.

## L003 — consistency-before-verdict

**Invariant.** Numbers must cohere with each other and one independent
diagnostic before any verdict ships; a contradiction among my own numbers is
a STOP-and-reconcile, never a reportable finding.

**Incidents.** 2026-08-01 claimed 0.5 deficit while coherence 0.97 and amp
1.0; 2026-08-04 audit N2 — the ring-commutator reduction factor compared two
incompatible grid conventions (mock linspace raster vs the solver's
cell-center ring) and the internal inconsistency shipped as a finding.

**Machine check.** Mandatory "consistency check:" line in every verdict
message, naming the independent diagnostic compared against.

## L004 — truth-is-target-by-reuse

**Invariant.** Model-vs-truth diagnostics consume the target from the
training pipeline's own code path; rebuilds only behind a debug flag with an
equality assertion.

**Incidents.** 2026-08-01 reconstruct-don't-re-audit order.

**Machine check.** semgrep for raw stored fields in `diag_*`/`eval_*` files
without a target-reuse tag; `diag_target_reuse_assert.py` before first
production run.

## L005 — band-sum-illconditioning

**Invariant.** Never interpret a ratio of band-sums whose truth denominator
crosses a sign change; decompose into pre-registered sign-coherent lobes
with per-member scatter first.

**Incidents.** fpc rest "0.67" and v3p "k<20 issue" artifacts (2026-08-02).

**Machine check.** Banded tables must report lobe boundaries + truth share +
member scatter or they don't ship.

## L006 — sigma-calibration-mandatory

**Invariant.** GP predictive sigma is structurally overestimated; post-hoc
calibration on held-out frames, on the deployment population, is a mandatory
final pipeline stage (lambda ladder, reliability diagrams).

**Incidents.** 2026-08-03 gpres cov68 ~0.97 both geometries (sigma ~3x too
wide).

**Machine check.** Eval warns when cov68/cov95 deviate >0.03 from nominal
without a `calibration.npz` next to the ckpt; `calibrate_sigma.py` after
every GP train.

## L007 — coarse-terms-dealias

**Invariant.** Everything evaluated on the coarse grid gets the coarse
dealias; filtered fine-side quantities G[operator(truth)] are never
dealiased again. Checked per script, never assumed — and the docstring must
state the placement fact AND how it was verified (a placement claim without
its evidence is not a justification).

**Incidents.** dlz-corr ruling 2026-07-30 (coarse J un-dealiased in pre-fix
builds, PI_DLZCORR era); Sanaa standing order 2026-08-03; audit M5
2026-08-04 — false justification comment in
`compute_pi_ff_gaussian_rebuild` (code right, stated "why" wrong; see L014).

**Machine check.** Dealias-placement docstring required per coarse-term
script; grep for jacobian/brinkman calls not wrapped in
`derivative.dealias`/`operator.source`.

## L008 — cross-boundary-asserts

**Invariant.** A provenance/wiring assert must compare independently-
produced artifacts: a recomputed value against the STORED artifact (or two
genuinely independent code paths). `f(x)==f(x)` is a tautology, not a guard
— it certifies a code path against itself and can never fail.

**Incidents.** Audit H2/N1 (2026-08-04): the chi-wiring assert was vacuous
G[x]==G[x]; it never loaded the stored `chi_obs_bar` it claimed to verify.

**Machine check.** Review gate traces both operands of every new
check-script assert to their producers; `check_lessons.py` flags
assert/allclose whose arguments derive from the same variable or call
chain, and wiring checks that never `np.load` the artifact they name.

## L009 — metric-single-source

**Invariant.** Each metric lives in ONE module imported by every consumer.
Any metric-definition change triggers, in the same commit: a repo-wide grep
for every other implementation/caller, a metric-version tag bump written
into outputs, and regeneration of any overlay mixing pre/post curves.

**Incidents.** Audit H1/M2 (2026-08-04): ad6c1b6 fixed the arm `_lp`
(M2 valid-zeroing) and missed the twin's copy in the same commit — twin
k100 channels non-comparable, pre/post k100 level shift.

**Machine check.** Pre-commit grep of the metric's name/body repo-wide;
unified `metrics.py`; overlay/digest tools refuse to mix rows with
differing `metric_version`.

## L010 — no-wrong-data-under-neutral-keys

**Invariant.** Data known to be invalid must never be stored or served
under an authoritative-looking key: rename with an explicit
`UNPHYSICAL_`/`debug_` tag at write time, or hard-fail when the valid
source is missing. A silent fallback to a known-wrong field is a booby trap
for every downstream reader.

**Incidents.** Audit M1 (2026-08-04): `truth_forces` (50–100x inflated
coarse-chi integral) served as a silent fallback under a neutral key when
`truth_fine_forces` was missing/empty.

**Machine check.** Grep loaders for get/or-default/try-except field
substitutions; `tandem_stats_figs` hard-fails on missing
`truth_fine_forces` (C1); retained known-wrong fields renamed
`UNPHYSICAL_*`.

## L011 — mocks-must-be-provenance-checked

**Invariant.** A test/gate baseline must BE the artifact production
actually uses — imported from the production code path, with parameters
read from the artifact's meta — never a re-implementation, never hardcoded
constants. A mock baseline makes the gate test the mock.

**Incidents.** Audit H2/N3 (2026-08-04): fabricated rasterizer (hard
threshold + 3x3 binomial blur) vs the solver's one-cell clamp ramp — the
"IDENTICAL" branch could never fire; alpha/delta_les/scale/radius
hardcoded. Also C3: Cd fallback U=2.0 hardcoded instead of measured U_inf.

**Machine check.** Flag diagnostic-local functions shadowing production
names and physics-parameter literals in diagnostics; params via
`meta[...]` with KeyError hard-fail; N3 rewritten to call the solver's
`sdf_raster`.

## L012 — api-signature-pin

**Invariant.** Code calling a cross-repo/external API (solver fork,
submodule) asserts at import time the exact signature it assumes
(`inspect.signature`) and/or version-pins the dependency. Positional calls
into an evolving API can mis-bind silently on upgrade — worse than a crash.

**Incidents.** Audit M3 (2026-08-04): `_state` 3-vs-4-arg skew — live ORCD
solver is the old 3-arg form (runs valid); the newer fork adds `flow`, so
tandem hard-crashes or mis-binds on solver upgrade.

**Machine check.** Import-time signature assert next to every private-API
binding (C3 guard); solver version recorded in run meta; grep for
positional calls into solver internals without a nearby assert.

## L013 — windowing-has-spectral-consequences

**Invariant.** Any mask/window applied before an FFT convolves the spectrum
and contaminates sparse bands. Every band metric states its windowing
convention explicitly, and leakage materiality is MEASURED against an
empty-band/none-arm control — never assumed material or immaterial.

**Incidents.** Audit M2-leakage review (2026-08-04): valid-zeroing before
FFT leaks into the dealias band; measured immaterial in practice (1e-19 vs
signal) via the none-arm decay control (1 → 2.8e-19 over 3 T_shed) — but
the convention statement stays mandatory.

**Machine check.** Band-metric writers record the windowing convention plus
a measured leakage-materiality number; no band verdict ships without a
control.

## L014 — comments-are-claims

**Invariant.** Comments are claims: a justification comment stating a false
fact is a defect even when the code is right — the wrong "why" is a future
bug seed (the next editor "fixes" correct code to match the false
rationale). Load-bearing justifications state the fact AND how it was
verified.

**Incidents.** Audit M5 (2026-08-04): `compute_pi_ff_gaussian_rebuild`
claimed production dealiased the fine leg; production dealiased neither leg
(the PI_DLZCORR era's whole reason). Code correct, comment false.

**Machine check.** Audit passes verify load-bearing "because" comments
against code/ledger like code; `check_lessons.py` flags
dealias/units/population justifications lacking a verification pointer.

## L015 — composite-one-population-balanced-terms

**Invariant.** A composite score needs ONE population across its legs and
balanced terms — each leg normalized to a common scale (e.g. relative to
its none-arm value) before summing. Mismatched scales make the smaller leg
numerically inert; the composite silently reduces to its biggest term. If
balance can't be established, report the legs separately.

**Incidents.** Audit H3 (2026-08-04): Ross composite was spectra-only all
along — the PDF leg sat 1–2 orders below the log-spectra leg (inert), and
bin clipping rewarded divergence. Sanaa C2 ruling: composite dropped, legs
reported separately.

**Machine check.** Print per-leg magnitudes at first evaluation; flag
max/min leg ratio > 10 without per-leg normalization; composites ship with
a per-leg breakdown table.

## L016 — reporting-integrity

**Invariant.** (a) Numeric guards use `np.isfinite`/`np.isnan` — `if x:`
passes NaN (truthy) and ships nan verdicts looking normal. (b) A value
labeled "final" is evaluated at the actual final state; a last-sampled row
is labeled "at step N", never "final".

**Incidents.** Audit C3 batch (2026-08-04): frac_096/frac_05 NaN-truthy
guard shipped nan fraction-of-intrinsic silently; final_corr taken at the
last sampled row (A/B finals at step 11800/11968, `metric_every`-1 before
the true end).

**Machine check.** Verdict writers assert `np.isfinite` on every reported
scalar before formatting; every "final" label cross-checked against
n_steps vs last-sample index.

## L017 — deployed-code-provenance

**Invariant.** Campaign code on an execution host is git-anchored or
stamped: local commit sha + byte-hash of every deployed file recorded with
the run. Code embedded in job-script heredocs bypasses lint/import/syntax
checks — payloads live in `.py` files invoked by the job script, never
inline.

**Incidents.** Audit M4 (2026-08-04): ORCD campaign code git-untracked
with HEAD 34 days stale — provenance stamps pointed at a tree without the
code (runs saved only by byte-match to the local worktree). Same cycle:
`ab_mask_cmp` f-string SyntaxError crash inside a heredoc payload (job
19598584), uncaught by any local check.

**Machine check.** Submit wrapper writes a provenance stamp (git HEAD sha +
sha256 of deployed `.py` files) into the run dir and refuses heredoc python
payloads; deployed-vs-stamped hash mismatch checked at session open.

## L018 — runtime-finite-guard

**Invariant.** Every long simulation checks finiteness at the (free)
scalar recorder and aborts near onset, dumping the last-clean + first
poisoned frames; postprocessing is gated on a post-sim NaN scan.

**Incidents.** 2026-08-04 no-reflection sweep: four members stepped NaN
for 16–75 time-units after death; videos of NaN fields rendered silently;
inlet_rms.txt was the accidental detector.

**Machine check.** torch.isfinite at the scalar recorder (fork port
queue); scan_nans launcher step gating rerender/build; monitor X1 ingests
the isfinite flag.
