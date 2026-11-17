# HERMES Part II data package (Phase B, PREPARED, NOT RUN)

Binding: `experiments/spec/HERMES_partII_data_spec_v2.md`, the rulings `HERMES_partII_rulings_20261117.md`
(P10 Pareto envelope; P5 one-step floor pre-check; Phase B order; nothing hard-coded), and the Phase A inventory
`partII_inventory_20261117/INVENTORY.md`.

**Timing (ruling 4).** Nothing here runs until the kappa0 conduction sweep and in-loop round 6 have finished and the
sweep has been rerun with the round-6 net. Until then the package is only prepared. No job is submitted by it: it
writes a SLURM script from a template (`render-slurm`) for Sanaa to read and submit.

## Layout

```
partII_data/
  run.py                      entry: python -B run.py <subcommand> --config C.yaml [--set k=v ...] [--dry-run]
  p2d/config.py               the ONE config (YAML/JSON, `extends:`), --set overrides, refusal on missing/ambiguous
  p2d/prov.py                 campaign folder, provenance.csv, LOG.md, resolved config + commit + input sha256
  p2d/schema.py               the 13 tables (Section 6 swappable: schema.override_file), %.10e / True/False / NA
  p2d/validate.py             the checker -> validate.txt (Section 4 checks derived from the spec text)
  p2d/numerics.py             S-measure (spec 2.1), Fourier shells (P6), update-history SVD (P7), Aitken / AA(m) (P9)
  p2d/envelope.py             P10 cost at equal error: Pareto lower envelope (ruling 1) + superseded bracket column
  p2d/pricing.py              wp_report.price_run on the configured V2 tables, net at its measured price
  p2d/wiring.py               production modules via the config; CONTRACT = what is called; wiring_check
  p2d/factory.py              shadow / Newton / half-step schemes from the production classes and options
  p2d/variants.py             P9 correction providers behind the production gate; R-std / R-acc; N2lin / noDt nets
  p2d/hooks.py                the in-process same-state hook (snapshot, shadow attempts, P4, P5, P6, P7, P16 states)
  p2d/solver_entry.py         one production run (wp_solver.main = nof / il_gen_nocap) + the hook (child process)
  p2d/retrain.py              N2lin / noDt through il_train2 (il_train3 preloaded), one in-process forward change
  p2d/learners.py             omegaML (GBT) and kNN, CPU fits on the NN2 records and split
  p2d/records.py              P13 record statistics, D3 on stored records (production record reader)
  p2d/cfb.py                  P14 c_fb measurement (fwd + bwd of NN2 on one record / one f, same GPU and process)
  p2d/converters.py           production run folders / reports -> tables (D1, D9, D10, D14; also every new run)
  p2d/jobs.py                 parallel GPU packing, caps from measured peaks (>= 1.8x), resume, named-child stop
  p2d/stages.py, p2d/cli.py   one subcommand per protocol / converter
  p2d/slurm.py + slurm/partII.slurm.tmpl   job script template (config-only values; nothing submitted)
  config/example_round5_wp16.yaml          the CURRENT state: round-5 champion, wp16 cases and ladders
  config/placeholder_round6_sweep.yaml     round-6 net + rerun sweep cases (extends the example; <FILL> = refused)
  tests/                      CPU tests (pytest), incl. converters on samples of the laptop records (read only)
```

Nothing in `p2d/` names a path, tree, job id, net, hash, case, dt ladder, price table, partition or resource: every
such value is a config key. `python -B run.py placeholders --config C` lists the keys still to fill.

## Stage map

Cost column = the Phase A estimates (INVENTORY.md section 3/5; f-eq on the V2 table, card-h of one L40S).

| Protocol / item | Subcommand | Inputs (config) | Outputs (tables) | Cost (EST, inventory) |
|---|---|---|---|---|
| converters D1, D9, D10 | `convert-wp16` | `converters.wp16.*`, case price tables | runs, steps, passes, equal_error | CPU, 0 GPU |
| D3 on records | `convert-records-ustar` | `records.ustar_roots`, `records.env` | parts/.../records_ustar.jsonl | CPU job, I/O bound |
| P13 / D12 | `p13` | `records.sets`, `records.q_in_keys` | record_stats | CPU 0.5-2 h (270 GB stream) |
| P14 / D13 | `p14` (+ `p14-cfb`) | `protocols.P14.*` | training_cost | CPU; c_fb < 0.1 card-h |
| P15 / D14 | `p15` | `protocols.P15.sources`, optional `score_checkpoints` | checkpoints | CPU; scoring 3.1e5 f-eq, 0.25-0.45 card-h |
| P5 pre-check (ruling 2) | `p5-precheck` | `protocols.P5.precheck`, `eps_min`, `cap` | selfcheck, P5_PRECHECK.json | one step (minutes) |
| P2 bit identity | `p2-selfcheck` | `protocols.P2.selfcheck` | selfcheck (+ the hooked-run peak in LOG) | 2 x 20 steps |
| D1-D6, D15 | `same-state` (= P1-P7 + P16 saving; aliases `p1`..`p7`, `p16-save`) | `protocols.P1..P7, P16`, variants | runs, steps, passes, attempts, shells, svd (after `collect`) | ~1.9e6 f-eq + Newton ~1.5e6 eq; 2.9-6.4 card-h |
| P16 / D15 | `p16` | saved states of `same-state` | divergence | CPU (~19 GB read) |
| P8 / D7 | `p8` | `protocols.P8.*`, the 128^3 reference record and V2 table | as same-state, grid_n 128 | 3-12 card-h |
| P9 fits | `p9-fit` | `records.*`, `protocols.P9.*` | models (+ sha) in LOG | CPU < 2 h |
| P9 retrains | `p9-retrain` | `retrain.*` (il_train2 env) | nets (+ p2_variant.json) | 7.2-46 card-h (recipe open) |
| P10 / D9 | `p10`, then `collect`, `assemble`, `p10-envelope` | `protocols.P10.*` | runs, equal_error | 3.1e6 f-eq, 2.2-4.5 card-h |
| P11 / D10 | `p11` (then `collect`) | `protocols.P11.*` (wp_cmp plan) | runs | 4.6e5 f-eq, 0.35-0.7 card-h |
| P12 / D11 | `p12` | `protocols.P12.nn1_net` (absent -> NN1_UNAVAILABLE.md) | nn1 | 0 now |
| bookkeeping | `collect`, `assemble`, `validate` | the campaign folder | the tables, validate.txt | CPU |
| checks | `wiring-check`, `placeholders`, `render-slurm` | config | stdout / script | none |

Phase B order (ruling 3): `convert-wp16`, `p13`, `p14`, `p15`, `convert-records-ustar` -> `p5-precheck` ->
`p2-selfcheck` -> `same-state` -> `p16` -> then `p9-fit`, `p9-retrain` (+ selection), the variant pass
(`p3 --set 'protocols.P2.variants=[...]'`), `p8`, `p10`, `p11`, `p12` -> `collect`, `assemble`, `p10-envelope`,
`assemble`, `validate`. Every stage is resumable (done markers) and has `--dry-run` (prints the task plan, writes
nothing).

## How the production code is used (wrapped, never edited, never re-implemented)

* **Runs**: `wp_solver.main` (= nof.py plain Picard / il_gen_nocap.py IL2 no-cap with the stamped zero-mean net,
  `--no-save --no-eps`, per-solve GMRES record) in a child process per run (`p2d.solver_entry`).
* **Same-state attempts (P2)**: `hooks.P2Hook`, an inner step wrapper + a pass hook chained after the production
  `PassRecorder`. Before each reference step it snapshots u_n + history (S), dt and the carried scheme state
  (`solver.carried_state`: warm-start store `_ws`, e_ref `_v3_eref`, ...; L is re-formed at u^P by the attempt
  itself, as in production). After the reference step, on S_diag steps, each variant makes ONE full attempt on a
  separate scheme instance (production class, production resolved options, its own ledger) whose fallback is
  replaced by a raiser (no retry, no fallback); `prob.solves` is swapped so the reference's per-solve record is
  untouched; the copy is discarded. Checks: the 20-step bit identity (`p2-selfcheck`) and, on every S_diag step,
  the HERM shadow must replay the reference attempt pass for pass (`replay_identical`, validator `shadow_ident`).
* **Options**: shadow options = the live scheme's resolved options + the production arm options
  (`nof_core.diag_arm_opts`) + config overrides, with the preset precedence respected (a preset switch is overridden
  through `preset_override`, never silently ignored). Before first use, a variant's resolved options are compared
  with a production run's `row.json` (`expect_scheme_options_json`): any difference refuses the variant.
* **P4**: `rhem3.fixed_point_full_nk` (Newton, full Jacobian by JVP, GMRES) on a separate net-free scheme
  (`protocols.P4.scheme_overrides`, e.g. `jf: exact`); half steps: the production one-step member
  (`member_only on`, `fallback_schedule halves`).
* **P5**: floor-only = `newton_tol` -> eps_min (via preset_override), no e_ref transferred (so no relative test and no
  relative pre-test), `rhem3.PASS_CAP` -> cap for the attempt only. Refused until `p5-precheck` found the floor
  reachable (or main sets `proceed_if_unreachable`, logged as a deviation).
* **P9 providers** act only where the scheme calls its pass net (`_nn2_corr`, inside `_v3_net` after every gate
  condition): Aitken / AA / omegaML replace the correction; kNN replaces the net object (the scheme's own features,
  scale and projection apply); alt2 / alt3 close the gate on the skipped gated passes (ledger and counters restored,
  then the production plain branch); N2lin / noDt are retrained nets with an instance-level forward change
  (activation identity / channel zeroed). R-acc = `_v3_decide` with q -> G7_QCAP at the first pass with c != 0.
* **Costs**: `wp_report.price_run` on the configured V2 tables, per-solve k when `solves_k` passed its check, kbar
  otherwise; net keys priced only by an explicit measured price (table or config); provider vector work charged under
  the table's own keys (dot / axpy / scale). Wall time is never a cost.
* **Retrains / selection**: `il_train2` (with `il_train3` preloaded) on the config's il_train2 environment;
  selection with `il2_select` unchanged, on runs laid out in its own folder convention.

## Tests (CPU only; `cd tests; python -m pytest -q`)

config resolution and refusals; schema writer; validator (each check passes on a coherent set and fails when its
identity is broken); Fourier shells (single mode, Parseval, lumping); SVD; Aitken / AA (exact secant, least-squares
gamma, cond drop); Pareto envelope (against the production wp_report6 and wp_report.interp); the hook on a fake
scheme with the REAL PassRecorder (bit identity with / without shadows, replay identity, and that the replay check
fails without the state transfer); providers / R-acc / schedule on a dummy scheme; learners; record statistics through
the production reader; static wiring of every production module; jobs (caps, resume); CLI dry run / refusals; P12;
SLURM rendering; converters on the real 16 Nov records (KH runs, steps, passes, comparator rows, equal_error matching
the production envelope file, round-5 / round-2 checkpoints) with the validator passing.

## Open questions (for main)

1. **Section 6 (table schemas) and Section 4 (checker) were not provided.** The tables in `p2d/schema.py` are derived
   from the spec text; swap them with `schema.override_file` when Section 6 arrives. The validator's checks are the
   identities the spec implies (listed in `p2d/validate.py`).
2. **G1-G4 labels**: the code's gate is rhem3/rhem4/rhem5 `_v3_net` (clean pass k >= 2, q_gate > pass_gate, plain-Phi
   floor and relative pre-tests, the il upper limit = no cap). The mapping to the paper's (G1)-(G4) is assumed.
3. **P10 when every run is below eps\***: the ruling's minimum gives the cheapest run's cost (`rule=pareto_point`,
   `all_runs_below_target=True`); wp_report6 called this "not reached". Which one?
4. **N2lin / noDt recipe**: warm from which parent, 20 epochs or the full chain (inventory D8). Config keys left open.
5. **P12 q1**: taken as the rate at pass 1 of the NN1-started attempt.
6. **P4 stop measure**: `fixed_point_full_nk` stops at |Phi(u) - u| <= tol (1 + |u|); the recorded `ustar_res_S` is
   rescaled to the spec's nu_n = 1 + |u^P|.
7. **P8**: needs a run_ltj2-style 128^3 reference record and a 128^3 V2 table; refused until configured.
8. **1-D (P10 "1-D and 3-D")**: 1-D runs live in another code base on mseas; they enter the envelope only as
   runs-schema CSVs (`protocols.P10.extra_runs_csv`).
9. **Hooked reference walls**: the production step wall of a hooked reference run includes the hook's work (record
   only; wall is never a cost).
