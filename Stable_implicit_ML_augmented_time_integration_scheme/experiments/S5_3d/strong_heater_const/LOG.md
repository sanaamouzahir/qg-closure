# strong_heater_const: decision log

Order (Sanaa, 8 Nov): "for the low q cases, let's also add the strong heater (with exactly the same changes and fixes we
did for the currently running strong heater), but with the constant density version."

## D1. 8 Nov: build (branch shc-lowq-20261108 off 36da3db4)

The case
- SHC_64 = the parent of SHV_64, lean_two_jobs/code/ljc.py H1_SETUP case_Q10_64.json, VERBATIM (ljc.shc_case = deepcopy):
  rho 1, u = v = w = 0, p = 0.6 (1e-3 + 0.999 (1/2)(1 - tanh(128 (r - 0.08)))), heater Q = 8.36 exp(-|x - 1/2|^2 / 0.005)
  (JAX-Fluids custom forcing, energy row), kappa 0.216 T^3, mu 1e-6, gamma 5/3, R 0.6, 64^3 periodic, limiters as in the file.
  So T = p / (rho R) runs from 1e-3 (background) to ~1 (core).
- Every rule is SHV_64's code path (ljc._setup_heater): start u0 = u(0), t0 = 0, start rule half2; h_RK3 = 0.9 x 2.51 /
  |lambda_max(J(u0))| (ctx16.make_ctx, heater State16 subclass); window W = round(T_PHYS / h_RK3) with T_PHYS = the old
  strong-heater window 3393 x 1.1148977326439335e-05 (the window follows the recomputed h); the TRIMMED rung table (fine
  dt = 16 x 1.4^k h_RK3 to the first acoustic CFL >= 0.5, union the coarse rungs, CFL > 1.5 dropped, N >= 3); the same
  heater buffer check; STOP (Refused) on a non-finite u(0) or rho, p <= 0 (ljc.check_start).
- Recorded in the setup record only for SHC_64 (ljc.ic_numbers, record only): background (corner cell (0,0,0)) and core
  (cell (32,32,32), next to 1/2) p, T, rho; min / max of p, T, rho, sound speed c = sqrt(gamma p / rho), kappa = 0.216 T^3,
  thermal diffusivity kappa / (rho c_v) (c_v = R / (gamma - 1) = 0.9); h_RK3 / the stored H1_64 h_rk3
  1.1148977326439335e-05.  Laptop numbers on the numpy IC: background p 6e-4, T 1e-3; core p 0.59999998, T 0.99999996;
  c 0.0316 .. 1.0.  CORRECTED (review of d4b45c8a): at u(0) the core is T = 1, heat-dominated, so the recomputed h_RK3 is
  expected ~1.9e-4 (~17x the stored H1_64 h, which came from a hotter state) and W ~ 200; the ladder then has ~5 rungs.
  (N 212 ... 4 in test_shc is the rung rule on a SYNTHETIC rate at the stored h, a rule test, not a prediction.)  The real
  h, W and rungs come from the setup record.

"Exactly the same changes and fixes" = the same code, not a copy
- ljc.py: additive (LABELS + "SHC_64", HEATERS, SRC / T_PHYS entries = SHV's, shc_case, WORDS / CASE_WORDS, ic_numbers,
  _setup_shv -> _setup_heater(label), build_case's SHV branch for both heaters, _heater_check(label=...), _interp case words).
  SHV_64's setup record is byte-identical (test_shc: the old ljc of 36da3db4 executed side by side on mocks, dry and not
  dry: same json, same key order).  LTJ_MANIFEST.sha256 updated for ljc.py.
- ltj.py, g1s.py, rhem3, hfa, foc, sfc, spos: NOT edited.  New thin driver code/shc.py wraps ltj in-process (as g1s does).
- In-process patches, at the import of shc.py, in every process of the job (shc.py is the command of every task):
  P1 ltj.JOBS['3'] = dict(cases ('SHC_64',), arms ('g10', 'g10s'), new True, ident {'SHC_64': 'H1_64'}).  ltj.wire / scope /
     resolve_auto / main need no other change (they look the job up in JOBS; tested in a fresh process).
  P2 foc.ARMS['lowq'] ('g10_plain',) -> ('g10_plain', 'g10s_plain'): foc.cmp's arm_rows (RK3 / RK4 / ARK4 searches) and
     foc_report read BOTH arms' rows.  ARK3 (hfa ark3) reads every arm folder filtered by --arm-prefix (any arm id starting
     with one of the comma-separated prefixes): the job passes "g10_,g10s_" (matches g10_plain__T<W> and g10s_plain__T<W>).
  P3 ltj.Monitor.dump = g1s._dump_fixed (installed by importing g1s.py; the first observed state non-finite no longer turns a
     blow-up into a code error).
  P4 (report only) foc_report.ARM_LABEL gains the two plain labels.
- Arms: hfa g10_plain (production g10; checked: plain, preset g10, rhem3 preset_switches without the unified stop) and
  g10s_plain (rhem3 preset g10s, 4db4917c lineage; g1s.check_arm: newton_tol = piece_floor = 1e-10, stop_unified on, no
  piece cap).  Plain Picard only, no net.  Both on the full ladder, rungs / window 'auto' = the setup record.
- Everything else comes through ltj unchanged: sfc smooth wave-speed flux (d = 0.1 x mean sound speed at the window start,
  frozen), spos sigma 0.5, ltj.install_flux_verified, the 48 h_RK3 warm-up, the RK3 reference h/4 (+ h/8, h/2) with
  build_reference_ckpt, record-only pre-science checks, the per-step probe + finiteness guard, the tree check, the
  memory-admission scheduler (ltj_sched.py, tries on rc markers), the in-job L40S price table (ljc.prices, exclusive task,
  price dt = the middle of the coarse ladder, unchanged rule).

Job layout (shc.py config; LTJ_JOB=3 and LTJ_CASE_ROOT in every task env)
- ident:H1_64 (record only, no dependents: the one-step production identity on the parent stored case, as job 1)
- setup:SHC_64 -> prices:SHC_64 (exclusive) ; setup:SHC_64 -> ref:SHC_64 (gate)
- ref -> arms:SHC_64:g10 and arms:SHC_64:g10s (in parallel, arms flag)
- cmp:SHC_64:rk3 / rk4 / ark3 / ark4, cold, both norms (rel_l2, scheme), deps: ref rc 0 + '~' both arms (finished, any rc).
  Exact equal-error search on every completed row of both arms, both norms; f-eq costs; the start is excluded (headline =
  total - start, foc_report).
- Report: ltj report under job 3 (sfc_report / foc_report: md/SMOOTH_FLUX_CMP.md, csv/foc_*.csv; md/LEAN_CHECKS.md) + the
  both-arms table md/SHC_BOTH_ARMS.md (shc_report.py: per arm x rung dt, dt/h_RK3, acoustic CFL, both errors, passes / q,
  fallbacks, full-step and piece stop kinds, e_ref_src census, min rho / min p / theta<1 census, guard BREAK; per arm row x
  norm x comparator N*, f-eq, ours / it; 'not recorded' when absent).
- Folders: OUT $MAIN/experiments/S5_3d/strong_heater_const/run_shc; pool /orcd/pool/005/sanaamz/S5_3d/strong_heater_const/
  {work,lastfield,monitor,dumps,cases,prices}/run_shc.  Dry runs only under .../strong_heater_const/dry/.
- shc.slurm: the #SBATCH of lean_two_jobs/ltj1.slurm (mit_preemptable, L40S, --exclude=node3006,node4207, -c 16, 128G,
  2-00:00:00, time-min 04:00:00, requeue, USR1@900, append), job name shc_3d.

Interpretations (each recorded here; flag any to Sanaa)
1. "constant density version" = the parent H1 case verbatim (no IC change at all), confirmed by the lane builder.
2. Background / core = corner cell / cell (N/2, N/2, N/2) of u(0) (record only).
3. The identity task is kept (ident:H1_64, record only), as for SHV in job 1.
4. The two arms run as two parallel tasks (one ladder each); comparators wait for both.
5. The dry run shrinks the window by rewriting the DRY case root's setup record (shc.py drywindow; refused unless SHC_DRY=1
   and the case root has a 'dry' path component; original window / rungs / table kept under dry_override).  No env override
   enters any job code path.
6. ltj.fluxcheck / ltj.refresume branch on the label SHV_64 vs TGC (an SHC_64 would take the TGC branch): shc.py has its own
   fluxcheck (ljc heater context of SHC_64 at u(0), then ltj.install_x(verify=True) = smooth flux + spos sigma 0.5 + probe);
   refresume is not replicated (the checkpoint mechanics are case-independent; the dry G ref writes checkpoints every 8 steps).
7. test_ljc.py's assertion `LABELS == ("SHV_64", "TGC_64")` fails by design now (LABELS gained SHC_64); test_ljc.py is not
   edited (outside this commit's scope); every other test_ljc check passes.
8. shc_dry.slurm runs on mit_preemptable (the brief), with -c 8 / 48G like ltj_dry, 1 day, requeue; every stage is idempotent
   (setup / ref / arms / comparator records are reused on a requeue).

## D1b. 8 Nov: fresh review of d4b45c8a (no CRITICAL), applied in one follow-up commit
- M1 (numerics risk, RECORD ONLY): over warm-up + window the heater raises the core T (~1.3-1.4 expected), kappa ~ T^3 grows
  2.2-2.9x; the reference's h/2 leg starts at lambda h/2 ~ 1.13 and may cross RK3's 2.51 -> GuardAbort -> ref rc 1 twice ->
  exit 11.  New command shc.py lamprobe (and dry stage L, right after D / E): from a REAL setup record (full window, own
  case root, never a drywindow record: refused), smooth flux + spos sigma 0.5 + probe as the ref installs them, the 48 h_RK3
  warm-up and RK3 h/4 over the window with the probe every step; lambda_max(J) of the smooth-flux f (ljc._power: 40
  iterations, seed 7001; prob.jvp) at u0, end of warm-up, mid-window and T; lambda / lambda(u0), lambda h/2, h/4, h/8 vs
  2.51; min rho, min p, core T max -> <root>/lamprobe_SHC_64.json.  No rule, h or flux changed.  Decision on its answer:
  the lane builder / Sanaa.
- Minors: test_ljc LABELS assertion accepts SHC_64 (test_ljc.py in the commit); shc.main catches ljc.Refused (rc 2);
  refresume / selftest / armsmoke refused by shc.py (ltj's SHV-vs-TGC branches would build a TGC context); arms refused
  unless --rungs auto and --window-h auto; shc_dry.slurm carries its own #SBATCH -o; SHC_MANIFEST adds shc.slurm,
  shc_dry.slurm, ltj_checks.py; checktable has an L section.

## D1c. 8 Nov: Sanaa's ruling -- h_RK3 FIXED to the stored H1_64 h (supersedes measuring h at u(0))
- Dry stage D measured at u(0): h_RK3 1.7367e-4 (15.58 x the stored H1_64 h), acoustic rate 64.0 per unit dt, smax 1.0;
  that h gives W = 218 and 6 rungs, and the heater heats the core so the u(0) h may leave RK3's stability region for the
  reference's h/2 leg over the window.
- Ruling: SHC_64's h_RK3 = ljc.H1_H = 1.1148977326439335e-05 exactly (lowq.CASES H1_64, measured on the hot state of the
  original strong heater).  W = 3393 h_RK3 (T_window = 3393 H1_H; the setup refuses unless window_rule gives exactly 3393).
- Code (ljc._setup_heater, SHC_64 only; SHV_64 / TGC_64 unchanged, SHV record byte-identical by test): h and lambda_max
  are still measured at u(0) and recorded (h_rk3_measured_u0 (+ repr), lambda_max_u0, ratio); then the context is pinned
  to H1_H (ljc._rebuild_ops, as build_case does), so h_rk3 = H1_H (repr round-trips), and the window, rungs and heat
  numbers use H1_H.  Record: h_rule 'fixed_stored_H1_64', rules.h_rk3 = the ruling's words.  ic_numbers keeps the u(0)
  measurement (h_rk3, h_rk3_over_stored_H1_64) and adds h_rk3_used = H1_H.  build_case (every process): the bit-for-bit
  pin to the record's h stays (sfc.apply_smooth compares h exactly); for SHC the record-only line compares the rebuilt
  u(0) h with the recorded h_rk3_measured_u0 ("fixed h: measured u(0) h X, pinned to the record h Y") instead of the
  misleading 'rebuilt h differs' warning.  lamprobe reports lambda h/2, h/4, h/8 with the record h (H1_H).
- Expected ladder (trimmed rule at the real acoustic rate 64.0): N 212 151 108 77 55 39 28 20 14 10 7 6 5 4 (14 rungs,
  ~736 steps per arm); the setup record holds the real one.
- Interpretation 1 of D1 and the D1 / D1b h expectations (h ~1.9e-4, W ~200, ~5 rungs) are superseded.

## D2. Tests (laptop)
- test_shc.py 86/86 after D1c (config tasks / deps / commands / LTJ_JOB 3, preflight + budget 0.95 refusal, patches, prefix rule,
  foc.arm_rows with both arms, Monitor.dump fix on a first non-finite state, refusals, ltj.wire('3') in a fresh process,
  ljc SHC rules / IC numbers / rung table on a synthetic rate / heater check, SHV record byte-identical to 36da3db4's,
  drywindow, the both-arms report, checktable verdicts).
- test_ltj.py 73/73.  test_ljc.py ALL OK (58 checks; the LABELS assertion updated in D1b, superseding interpretation 7).

## D3. Dry run (CPU) -- what each stage proves
- A scheduler sim (ltj_drytest, case-independent).  B shc_body.sh to the preflight (rc 0) and budget 0.95 refused (rc 4),
  config tasks printed.  D LJC_DRY setup of SHC_64 (real JAX-Fluids u(0), h_RK3, window, rung table, heater check, IC
  numbers).  E fluxcheck on the real f at u(0) (smooth flux + spos: f finite, min rho / p, theta<1 faces).  S g1s armsmoke on
  TGV16 (g10s pieces, stop kinds, e_ref sources; g10 control).  G a small REAL run of SHC_64 (real setup, drywindow 8 h_RK3,
  rungs 4, 3; CPU price table; real ref with checkpoints; both arms; RK3 / RK4 / ARK3 / ARK4 both norms; report).  H
  shc.py checktable: PRESENT / ABSENT / NOT EXERCISED for every recorded quantity, rc 1 on ABSENT.
- L (record only) lamprobe on a real full-window setup: lambda along warm-up + window vs RK3's bound (D1b).
- Coverage gaps (stated, not hidden): stage A is the generic ltj scheduler sim (no SHC task graph is run by it; B only
  preflights the SHC config); the identity and the GPU scheduler are never run on SHC before the job; in G the price
  table's dt is the middle coarse rung of the SHRUNK window (the job's comes from the real window).
- Not exercisable on CPU: the identity (an E31 context needs a GPU), the L40S check, the GPU scheduler run and USR1 requeue
  (the sim covers them), fallback pieces on SHC (S covers them on TGV16), a guard BREAK (test_shc / ltj selftest).
- Result: (to be filled by the lane builder: dry job id, summary lines)

## D4. Wall estimate
- PLACEHOLDER (lane builder).  Basis after D1c: reference 4 x 3393 = 13 572 RK3 steps at h/4 + 27 144 at h/8 + 6 786 at h/2
  + 192 warm-up (~4.8e4 RK3 steps, vs SHV's ~7.9e5); each arm ~736 steps over 14 rungs (vs SHV's ~12 300); the comparator
  searches (RK3 / RK4 near their stability limits over W = 3393, ARK3 / ARK4) dominate.
- The CPU dry stage L marches the full window (13 764 RK3 steps at 64^3 + 4 power iterations): hours on CPU.

## D5. Submit lines (lane builder fills in the sha and submits)
T=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme
- Dry run (CPU): mkdir -p /orcd/pool/005/sanaamz/S5_3d/strong_heater_const/dry && cd $T/experiments/S5_3d/strong_heater_const && sbatch -o /orcd/pool/005/sanaamz/S5_3d/strong_heater_const/dry/shc_dry.%j.log --export=ALL,S5_CODE_ROOT=$T shc_dry.slurm
- Job (GPU): R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/strong_heater_const/run_shc; mkdir -p $R/log && cd $T/experiments/S5_3d/strong_heater_const && sbatch -o $R/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T shc.slurm
- Submitted: (placeholder)
