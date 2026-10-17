"""VERSIONED COPY e31_run_x4r2_v3.py (X4R2 v3: every step attempt recorded, round-1 verdict STOP 2026-10-17;
built by X4_hem_novelty/scheme/code/build_runner_x4r2_v3.py): e31_run_x4r2.py (sha256 4387a0d5...) + the entry kind
RHEMP3 (x4_re31_v3.py -> x4_rhem2_v3.py, imported only for that kind).  Every other kind, RHEM and RHEMP
included, runs the e31_run_x4r2.py statements unchanged.  No chain script is built for it yet.

VERSIONED COPY e31_run_x4r2.py (X4R2 rHEM2(E3) W-form PRODUCTION FORM, E31 ruling 35; built by
X4_hem_novelty/scheme/code/build_runner_x4r2.py): e31_run_x4r.py (sha256 21f0cf68...) + the entry kind RHEMP
(x4_re31_v2.py -> x4_rhem2_v2.py, imported only for that kind).  Own name and own chain script
(e31_job_x4r2.slurm); every other kind, RHEM included, runs the e31_run_x4r.py statements unchanged.

VERSIONED COPY e31_run_x4r.py (X4R rHEM2(E3) W-form, built by X4_hem_novelty/scheme/code/build_runner_x4r.py):
e31_run_x4e.py at commit 51b78a9c (sha256 c1885da9...) + the entry kind RHEM (x4_re31.py, imported only for that kind).
Own name and own chain script (e31_job_x4r.slurm).

VERSIONED COPY e31_run_x4e.py (X4 E-form audit, built by X4_hem_novelty/scheme/code/build_runner_x4e.py):
e31_run_x3.py at commit 0ba042d5 (sha256 151f52a4...) + the tokens +wform / +lpred (x4s_eform.py, imported only when
present).  Own name and own chain script (e31_job_x4e.slurm): the chains on e31_run_x3.py never see it.

VERSIONED COPY e31_run_x3.py (X3 lane, built by X3_numerics_lane/code/item1_heatpc/build_runner_x3.py):
e31_run.py at commit 938d17b4 (sha256 035637f7...) + the +pslog token (X3_ARMS).  Deployed under its own name so live
chains reading e31_run.py never see a swapped runner; the X3 / X4 cells run it through e31_job_x3.slurm.
Differs from e31_run.py@938d17b4 ONLY in this header paragraph and the X3_ARMS line.

E31 Stage-0 runner (lane R; ORDERS "Shared infrastructure"): the locked scheme of spec section 2 (Table 1) on every
case of spec section 1, with the interim ramp start of section 4.2.  ONE runner for lanes R, S and K.

What it runs (all through the E27/E26/E15/E16/E12/E10/E8 code that ran the weekend cells, imported READ-ONLY):
  step      E(x)u_{n+1} - dt EW_{n+1} N(u_{n+1}) - dt^2 EW_d Ndot(u_{n+1}) = P(x)u_n + dt EW_n N_n + dt EW_{n-1} N_{n-1}
            weights pe_pfloor (E27 results/O1/sets/pe_pfloor.json, o1_gpu.install_set: production Horner form + Route-2
            heat factors, one factor per pole, complex pairs by partial fractions), 6c in TEMPERATURE form
            (o1_gate.heat_form_install, config code/gatecfg/config.json), tau_CG 1e-3, one exact-L Richardson / factor
  L, N      exact heat Jacobian at u_n incl. kappa'; N = f - L u; history re-formed with the current L (StepR); float64
  slope     FD, eps = 1e-7 (1 + |u|) / |f| (e8_step.EPS_C = 1e-7, asserted)
  start u0  SBDF2 predictor exact L, FGMRES 1e-3 (heaters, S, K); hot bump u0 = u_n (E16 arm ii)
  chord     H: frozen at u_n, items 1+3+5 (1 f / Krylov vector), tau_in 3e-2 (E26 arm g; hot bump E16 arm ii)
            S: frozen at u_n, item 1, tau_in 3e-3 (E26 arm gt);  K: rebuilt every pass (E12 arm b), item 1, tau_in 3e-3
  Krylov    GCRO(10) kept space, item 2 OFF, caps 10 passes / 100 inner (e8_paths.NEW, asserted)
  stop      E1 + guard |G_k| <= c |G0| (c = 1e-3 H, S; 1e-2 K) + fail-safe 1e-6 / floor, stall2g (floor only after two
            consecutive passes without a 10 % decrease; fail at once on |G_k| > 10 |G0| or non-finite), NO floor band
  recon     linear upwind-5 (E17 UPWIND5, d = 1/10, 6/10, 3/10) on H and S; WENO5-Z as coded (JAX-Fluids' stock lane f)
            on K
  start     the interim ramp (spec 4.2): sizes h_r, h_r, 2h_r, ..., dt/2, h_r = dt / 2^K, K = ceil(log2(M/8)) >= 1; the
            first ramp step takes the ts1 history at size h_r; later ramp steps take (u0, f0) as N_{n-1}; then the march
            at dt from t0 + dt (logic copied from E27 c1_gate.ramp_start, the weekend tsr cells).  Ramp f logged apart.
Asserts (every entry): deterministic XLA flag set BEFORE jax is imported; RK3 start forbidden (every RK3 builder of the
imported code raises); band OFF; Table-1 configuration per family; float64.  Per step: n_p, inner its per pass,
clauses, heat-CG its per M^-1, n_f by purpose, item 5 applied, wall (device-synced, compile excluded by an untimed
warm-up step per step size), the f-count law f = 2(n_p + 1) - delta + c_v n_K checked against the counters.

Entry ids  KIND|<case>|x<M>|<mode>     (M in step units: h_RK3, dt_cond on the hot bump; '7p5' = 7.5)
  OURS|c|xM|base     Table 1 production over the case's window (spec section 1)
  OURS|c|xM|ext      the same over the extended window (ceiling rungs)
  TIGHT|c|xM|base    tight solve at every step (incl. the ramp): |G| <= 1e-9 |G0|, cap 50 (E14 arm T engine, as the
                     weekend tight cells); the scheme error without the solve floor (S, K; Table B)
  ONE|c|xM|ts100     one-step error (spec 4.4 C3): history u(ts - dt), u(ts) and their f from the saved reference
                     states (J3), ts = t0 + 100 units, one step to ts + dt, error vs the reference state there
  SMOKE|c|xM|n<k>    Table 1 production over k intervals (ramp + k-1 steps); SMOKE|c|xM|tight<k>; SMOKE|c|xM|one
  IDCHK|c|xM|ts1n<k> RUNNER VALIDATION ONLY (not Table 1): the ts1 start of the weekend C1_pf_ts1 cells, k intervals
Mode options (suffixes, combinable): +weno5z (reconstruction arm, Amendment 1), +lim (limiter instruments, blast),
  +allst (state at every interval end; automatic on the hot bump), +oracle (Stage-1 comparator: exact history from
  the reference states at t0 and t0 + dt, ruling 5), +ts1 (Stage-1 candidate ts1: u_-1 = u0 - dt f0, f_-1 = f0 - dt Jf0),
  +herm2 (Stage-1 candidate, E31 2.4 5.0: two Hermite half-steps t0 -> t0 + dt/2 -> t0 + dt, ramp fallback; off by
  default, the default path unchanged).
Results: results/<lane>/entries/<id with | -> __>.json (lane = env E31_LANE, default R); per-step records in
results/<lane>/steps/<id>/; end / last-good states in /orcd/pool/005/sanaamz/E31/states/<lane>/<id>/u_<c>.npy.
References: results/refs.json {case: {"dir", "recon", "src"}} overrides the built-in registry (REFS_DEFAULT); an error is
computed only when the reference file exists AND its reconstruction equals the run's (no cross-f errors).
Queue: code/queue_<lane>.txt (one id per line, '#' comments; env E31_QUEUE overrides); --next skips recorded / claimed.
    python e31_run.py --selftest | --plan | --entries | --next | --remaining     (no jax: laptop / login node)
    python e31_run.py --entry ID                                                  (GPU job only)
"""
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

DETFLAG = "--xla_gpu_deterministic_ops=true"
JAX_BEFORE = "jax" in sys.modules
if DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
assert not JAX_BEFORE, "E31: jax was imported before the deterministic flag was set"

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
EXP = os.path.dirname(E31)
E27C = os.path.join(EXP, "E27_order4_recovery", "code")
LANE = os.environ.get("E31_LANE", "R")
assert LANE in ("R", "S", "K", "DH", "DS", "P"), LANE
RES = os.path.join(E31, "results")
LRES = os.path.join(RES, LANE)
ENT = os.path.join(LRES, "entries")
STEPS = os.path.join(LRES, "steps")
LOGS = os.path.join(E31, "logs")
POOL = "/orcd/pool/005/sanaamz/E31"
STATES = os.path.join(POOL, "states", LANE)
GATECFG = os.path.join(HERE, "gatecfg")
os.environ["GATE_RES"] = GATECFG                    # o1_gate.config() -> {"set": "pe_pfloor", "heat_form": "T"}
if E27C not in sys.path:
    sys.path.insert(0, E27C)
import o1_gate as OG  # noqa: E402  (pure python at import: o1_gpu -> e27_gpu -> e26_gpu -> e16/e15/e12)

O, Z, F, GB, A4, GD = OG.O, OG.Z, OG.F, OG.GB, OG.A4, OG.GD
assert not JAX_BEFORE and ("jax" not in sys.modules or DETFLAG in os.environ["XLA_FLAGS"].split())
SET = "pe_pfloor"
MAX_ATTEMPTS = 3

# ------------------------------------------------------------------------------------------------ cases (spec section 1)
# h: the step unit (h_RK3; dt_cond on the hot bump), asserted against the state files (Z.make_ctx) and the spec values.
E30DEF = {   # copied from E30 code/e30_gpu.py NEWCASES (read-only there); t0 / h asserted at context creation
    "B2_64": {"state": "B2", "grid": 64, "kind": "flow", "arm": "b", "fam": "B2", "family": "blast",
              "name": "shocked blast 64^3", "t0": 0.5020680670647895, "h": 0.004333687743690049},
    "BLOBcm_64": {"state": "BLOBcm", "grid": 64, "kind": "flow", "arm": "b", "fam": "BLOBcm", "family": "blast",
                  "name": "shocked cloud 64^3 (largest-Mach state)", "t0": 0.15003715857914204,
                  "h": 0.0001473334741341253},
    "KHr_64": {"state": "KHr", "grid": 64, "kind": "flow", "arm": "gt", "fam": "KHr", "family": "taylor_green",
               "name": "Kelvin-Helmholtz 64^3 (lowest-stiffness state)", "t0": 1.6003562338377446,
               "h": 0.0003834593551573516},
    "TGVm_64": {"state": "TGVm", "grid": 64, "kind": "flow", "arm": "gt", "fam": "TGVm", "family": "taylor_green",
                "name": "Taylor-Green P3 64^3 (largest-Mach state)", "t0": 0.3001465470681463,
                "h": 0.0002730562676330205},
    "SLABprm_64": {"state": "SLABprm", "grid": 64, "kind": "flow", "arm": "gt", "fam": "SLABprm",
                   "family": "taylor_green", "name": "slab with pressure 64^3", "t0": 0.7204285517947614,
                   "h": 0.001229579318116269},
    "KHm_64": {"state": "KHm", "grid": 64, "kind": "flow", "arm": "gt", "fam": "KHm", "family": "taylor_green",
               "name": "Kelvin-Helmholtz 64^3 (largest-Mach state)", "t0": 0.3000022232441948,
               "h": 0.00011266830175945046},
}
# E31 CDX (cloud spatial-resolution check, Sanaa 2026-10-14): the shocked cloud at 128^3 at BLOBcm_64's time, ONE change
# = the grid.  State BLOBcm64t_128 (code/CDX/cdx_state.py: P3 N128_t1.0 output data_0.1500170203.h5, built by E4's
# builder into the E31 pool by code/CDX/cdx_prep_state.py); same physics / numerics files as the 64^3 state (P3 lane
# BLOBc_k1); window 1762 h = BLOBcm_64's 400 h in physical time; h = the 128^3 state's own h_RK3 (heat_cp).
sys.path.insert(0, os.path.join(HERE, "CDX"))
import cdx_state as CDX  # noqa: E402  (pure python)
E31DEF128 = {
    "BLOBcm_128": {"state": CDX.STATE, "grid": CDX.GRID, "kind": "flow", "arm": "b", "fam": "BLOBcm", "family": "blast",
                   "name": "shocked cloud 128^3 at the 64^3 cloud time (CDX)", "t0": CDX.T0_128, "h": CDX.H_128},
}
for _c, _v in list(E30DEF.items()) + list(E31DEF128.items()):
    Z.CASES.setdefault(_c, dict(_v, K=400, ladder=[1, 2, 5, 10, 20, 50, 100], lock=[], cbase=[10], ref="own",
                                group="R"))
    GB.STATE_FAMILY.setdefault(_v["state"], _v["family"])
# E31 DXA (spatial-convergence checks, Sanaa 2026-10-14; code/DXA/dxa_state.py): ONE change per case = the grid.
# KHr_128 (E4 KHr at 128), B2_128 (E2 B2 at 128), H1_64 / Q1a_64 (coarse twins: no 256^3 run exists), HOT_128 (new
# bump state, same physical width, unit dt_cond_64 / 4).  Z.CASES entries by setdefault (no existing key changes).
sys.path.insert(0, os.path.join(HERE, "DXA"))
import dxa_state as DXA  # noqa: E402  (pure python)
DXA.register_cases(Z, GB)
Z.bind()

# family, window (units), extended window, ladder, spec h (3 significant digits, cross-check), smoke M, one-step ts
CASES31 = {
    "H1_128": dict(fam="H", K=9000, Kext=13500, ladder=[10, 20, 50, 90, 450, 1000, 1500, 2250, 3000], h_spec=2.80e-6,
                   name="strong heater 128^3"),
    "Q1a_128": dict(fam="H", K=2700, Kext=4050, ladder=[10, 20, 50, 90, 300, 400, 540, 675, 900], h_spec=2.31e-5,
                    name="weak heater 128^3"),
    "HOT_64": dict(fam="H", K=None, Kext=None, nint=31, ladder=[50, 100, 200, 500, 1000, 2000, 3000], h_spec=3.23e-8,
                   name="hot conduction bump 64^3 (unit dt_cond)"),
    "TGVL_128": dict(fam="S", K=400, Kext=1200, ladder=[2, 5, 10, 20, 40, 80, 120, 150, 200, 300], h_spec=1.02e-4,
                     name="Taylor-Green 128^3"),
    "TGVL_64": dict(fam="S", K=200, Kext=600, ladder=[2, 5, 10, 20, 40, 80, 120], h_spec=4.08e-4,
                    name="Taylor-Green 64^3"),
    "TGVm_64": dict(fam="S", K=400, Kext=1200, ladder=[1, 2, 5, 10, 20, 50, 100, 150, 200], h_spec=2.73e-4,
                    name="Taylor-Green P3 64^3, largest Mach"),
    "KHr_64": dict(fam="S", K=400, Kext=None, ladder=[1, 2, 5, 10, 20, 50, 75, 100], h_spec=3.83e-4,
                   name="Kelvin-Helmholtz 64^3, lowest stiffness"),
    "KHm_64": dict(fam="S", K=400, Kext=1200, ladder=[1, 2, 5, 10, 20, 50, 100, 150, 200], h_spec=1.13e-4,
                   name="Kelvin-Helmholtz 64^3, largest Mach"),
    "SLABprm_64": dict(fam="S", K=400, Kext=None, ladder=[1, 2, 3, 5, 10, 20, 50], h_spec=1.23e-3,
                       name="slab with pressure 64^3"),
    "BLOBcm_64": dict(fam="K", K=400, Kext=None, ladder=[1, 2, 5, 10, 20, 50, 75, 100], h_spec=1.47e-4,
                      name="shocked cloud 64^3, largest Mach"),
    "B2_64": dict(fam="K", K=400, Kext=None, ladder=[1, 2, 5, 10, 20], h_spec=4.33e-3, name="blast 64^3"),
    # CDX: not a spec section-1 case (a one-change grid check of the cloud); ladder = the CDX rungs; h_spec = the
    # 128^3 state's h_RK3 (3.35e-5, heat_cp), NOT the 64^3 1.47e-4
    "BLOBcm_128": dict(fam="K", K=CDX.K128, Kext=None, ladder=[1, 2, 5, 10, 62, 75], h_spec=3.35e-5,
                       name="shocked cloud 128^3 at the 64^3 cloud time (CDX grid check)"),
}
CASES31.update(DXA.cases31())                       # DXA grid checks (not spec section-1 cases; one change = grid)
ARM = {"H": "g", "S": "gt", "K": "b"}             # E26 arm g / gt, E12 arm b (hot bump: E16 arm ii, set below)
CV = {"H": 1, "S": 2, "K": 2}                       # f per Krylov vector (spec section 2 f-count law)
GUARD_C = {"H": 1e-3, "S": 1e-3, "K": 1e-2}
# Amendment 1 (Sanaa 2026-10-12): reconstruction is an ARM, not a family property.  Every case runs linear upwind-5
# (default); cloud, blast and both Kelvin-Helmholtz states also run every test with WENO5-Z (entry suffix '+weno5z').
RECON_ARMS = {"linear": "UPWIND5", "weno5z": "WENO5Z"}
WENO_CASES = ("BLOBcm_64", "B2_64", "KHr_64", "KHm_64", "SLABprm_64", "Q1a_128",   # + E36 1.1 (slab, weak heater)
              "BLOBcm_128") + DXA.WENO_ADD                                       # + CDX; + DXA B2_128, Q1a_64
HOT_CASES = ("HOT_64",) + DXA.HOT_CASES_ADD         # hot-bump cases (E16 arm ii path, interval count nint)
RUN = {"recon": "UPWIND5"}
TS_ONE = 100                                        # one-step cells: t_s = t0 + 100 units (spec 4.4 C3)
H_RAMP = 8.0                                        # spec 4.2: K = ceil(log2(M / 8)), K >= 1
TIGHT_REL, TIGHT_CAP = 1e-9, 50

P31 = "/orcd/pool/005/sanaamz/E31"
REFS_DEFAULT = {   # the E31 references (ORDERS J2; lanes DH / DS / K, LOG.md 2012-10-12): <dir>/<key>/h4_<c:06d>.npy,
    #                index c = multiple of the step unit from t0; results/refs.json overrides
    "H1_128": {"dir": P31 + "/ref", "key": "H1_128", "recon": "UPWIND5", "src": "lane DH REF (RK3 h/4, to 13500)"},
    "Q1a_128": {"dir": P31 + "/ref", "key": "Q1a_128", "recon": "UPWIND5", "src": "lane DH REF (RK3 h/4, to 4050)"},
    "HOT_64": {"dir": P31 + "/ref", "key": "HOT_64", "recon": "UPWIND5", "src": "lane DH REF (RK3 h/4)"},
    "TGVL_128": {"dir": P31 + "/DS/ref", "key": "TGV128", "recon": "UPWIND5", "src": "lane DS REF (to 1200)"},
    "TGVL_64": {"dir": P31 + "/DS/ref", "key": "TGV64", "recon": "UPWIND5", "src": "lane DS REF (to 600)"},
    "TGVm_64": {"dir": P31 + "/DS/ref", "key": "TGVm_64", "recon": "UPWIND5", "src": "lane DS REF (to 1200)"},
    "KHr_64": {"dir": P31 + "/DS/ref", "key": "KHr_64", "recon": "UPWIND5", "src": "lane DS REF (400)"},
    "KHm_64": {"dir": P31 + "/DS/ref", "key": "KHm_64", "recon": "UPWIND5", "src": "lane DS REF (to 1200)"},
    "SLABprm_64": {"dir": P31 + "/DS/ref", "key": "SLABprm_64", "recon": "UPWIND5", "src": "lane DS REF (400)"},
    "BLOBcm_64@WENO5Z": {"dir": P31 + "/K/ref", "key": "BLOBcm_64", "recon": "WENO5Z", "src": "lane K REF (WENO5-Z)"},
    "B2_64@WENO5Z": {"dir": P31 + "/K/ref", "key": "B2_64", "recon": "WENO5Z", "src": "lane K REF (WENO5-Z, 400)"},
    "BLOBcm_64": {"dir": P31 + "/K/ref", "key": "BLOBcm_64_lin", "recon": "UPWIND5", "src": "lane K REF (linear arm)"},
    "B2_64": {"dir": P31 + "/K/ref", "key": "B2_64_lin", "recon": "UPWIND5", "src": "lane K REF (linear arm)"},
    # CDX references (lane DS driver, cases BLOBcm_128 / BLOBcm_128_wz, refs_only: RK3 h/4 to 1762 h, every 20 h +
    # ladder points; h/8 with h/2 alongside)
    "BLOBcm_128": {"dir": P31 + "/DS/ref", "key": "BLOBcm_128", "recon": "UPWIND5",
                   "src": "lane DS driver REF BLOBcm_128 (CDX, linear, RK3 h/4, 0..1762)"},
    "BLOBcm_128@WENO5Z": {"dir": P31 + "/DS/ref", "key": "BLOBcm_128_wz", "recon": "WENO5Z",
                          "src": "lane DS driver REF BLOBcm_128_wz (CDX, WENO5-Z, RK3 h/4, 0..1762)"},
    # WENO5-Z arm of KHr / KHm (lane DS): folder to be posted in LOG.md -> refs.json or here
    # E36 1.1 WENO5-Z references of the slab and the weak heater (coordinator 2026-10-14; folders read from the entries
    # results/DS/entries/REF__SLABprm_64_wz.json and results/DH/entries/REF__Q1a_128_wz.json: ref_dir, recon WENO5Z,
    # t0 / h_RK3 equal to the runner's cases (slab 0.7204285517947614 / 0.001229579318116269, heater
    # 0.6000003901903609 / 2.3096753100284842e-05), status ok)
    "SLABprm_64@WENO5Z": {"dir": P31 + "/DS/ref", "key": "SLABprm_64_wz", "recon": "WENO5Z",
                          "src": "lane DS REF SLABprm_64_wz (WENO5-Z, RK3 h/4, 0..400)"},
    "Q1a_128@WENO5Z": {"dir": P31 + "/ref", "key": "Q1a_128_wz", "recon": "WENO5Z",
                       "src": "lane DH REF Q1a_128_wz (WENO5-Z, RK3 h/4, to 4050)"},
}
REFS_DEFAULT.update(DXA.REFS_ADD)                   # DXA references (lanes DS / DH drivers, E31DS_CASES / E31DH_CASES)
REFS_LEGACY = {   # SMOKE entries only (wiring of the error path): pre-E31 references, NOT valid for E31 tables (J2)
    "H1_128": {"dir": "/orcd/pool/005/sanaamz/E26/ref", "recon": "UPWIND5", "src": "E26 REF (9000 h window)"},
    "Q1a_128": {"dir": "/orcd/pool/005/sanaamz/E26/ref", "recon": "UPWIND5", "src": "E26 REF (2700 h window)"},
    "HOT_64": {"dir": "/orcd/pool/005/sanaamz/E26/ref", "recon": "UPWIND5", "src": "E26 REF (j*M, M in E26 ladder)"},
    "TGVL_64": {"dir": "/orcd/pool/005/sanaamz/E26/ref", "recon": "UPWIND5", "src": "E26 REF (200 h window)"},
    "TGVL_128": {"dir": "/orcd/pool/005/sanaamz/E17/ref", "recon": "UPWIND5", "src": "E17 REF4 (400 h, every 10 h)"},
    "TGVm_64": {"dir": "/orcd/pool/005/sanaamz/E30/ref", "recon": "UPWIND5", "src": "E30 REF (400 h)"},
    "KHr_64": {"dir": "/orcd/pool/005/sanaamz/E30/ref", "recon": "UPWIND5", "src": "E30 REF (400 h)"},
    "KHm_64": {"dir": "/orcd/pool/005/sanaamz/E30/ref", "recon": "UPWIND5", "src": "E30 REF (400 h)"},
    "SLABprm_64": {"dir": "/orcd/pool/005/sanaamz/E30/ref", "recon": "UPWIND5", "src": "E30 REF (not converged)"},
    "BLOBcm_64": {"dir": "/orcd/pool/005/sanaamz/E30/ref", "recon": "UPWIND5", "src": "E30 REF, LINEAR f (not K's f)"},
    "B2_64": {"dir": "/orcd/pool/005/sanaamz/E30/ref", "recon": "UPWIND5", "src": "E30 REF, LINEAR f (not K's f)"},
}


REFMODE = {"legacy": False}


def ref_key(case):
    return case if RUN["recon"] == "UPWIND5" else "%s@%s" % (case, RUN["recon"])


def refs():
    if REFMODE["legacy"]:
        return {k: dict(v, legacy=True) for k, v in REFS_LEGACY.items()}
    r = {k: dict(v) for k, v in REFS_DEFAULT.items()}
    p = os.path.join(RES, "refs.json")
    if os.path.exists(p):
        for k, v in json.load(open(p)).items():
            if not k.startswith("_"):
                r[k] = dict(v)
    return r


# ------------------------------------------------------------------------------------------------ ids, windows (no jax)
def mtok(M):
    return ("%g" % M).replace(".", "p")


def parse(eid):
    p = eid.split("|")
    assert len(p) == 4, eid
    kind, case, mx, mode = p
    mode = mode.split("+")[0]
    assert kind in ("OURS", "TIGHT", "ONE", "SMOKE", "IDCHK", "XDUMP", "XREPLAY", "RHEM", "RHEMP", "RHEMP3"), eid
    assert case in CASES31, eid
    assert mx.startswith("x"), eid
    M = float(mx[1:].replace("p", "."))
    if M == int(M):
        M = int(M)
    assert M > 0, eid
    return kind, case, M, mode


def n_intervals(case, M, kind, mode):
    """Intervals of length dt = M units in the march (the ramp fills interval 1)."""
    cs = CASES31[case]
    if kind in ("XDUMP", "XREPLAY"):
        return max(2, int(mode[1:]))
    if kind == "SMOKE":
        assert mode.startswith(("n", "tight")), ("no march in", kind, mode)
        k = int(mode[1:]) if mode.startswith("n") else int(mode[5:] or 3)
        return max(2, k)
    if kind == "IDCHK":
        return max(2, int(mode.split("n")[-1]))
    if case in HOT_CASES:
        return cs["nint"]                            # window 31 M dt_cond (spec section 1)
    Kw = cs["Kext"] if mode == "ext" else cs["K"]
    assert Kw is not None, ("no extended window for", case)
    return int(math.floor(Kw / M + 1e-9))


def window_units(case, M, kind, mode):
    return n_intervals(case, M, kind, mode) * M


def ramp_sizes(M, dt):
    """Spec 4.2 (code of E27 c1_gate.ramp_start): K = ceil(log2(M/8)), K >= 1; sizes h_r, h_r, 2h_r, ..., dt/2."""
    K = max(1, int(math.ceil(math.log2(max(M / H_RAMP, 1.0000001)))))
    hr = dt / 2.0 ** K
    sizes = [hr] + [hr * 2.0 ** k for k in range(K)]
    assert K >= 1 and abs(sum(sizes) - dt) <= 1e-12 * dt and abs(sizes[-1] - dt / 2.0) <= 1e-15 * dt, (sizes, dt)
    return K, sizes


def f_law(rec, fam, ramp=False):
    """Spec section 2: f_step = 2(n_p + 1) - delta + c_v n_K; delta = 1 iff the step used the extrapolated pass-0
    slope (item 5, H only).  Returns a dict with the prediction, the counter and the verdict."""
    npas = int(rec.get("passes") or 0)
    nK = sum(int(x or 0) for x in (rec.get("inner_its_per_pass") or []))
    i5 = bool(rec.get("item5_applied"))
    delta = 1 if i5 else 0
    pred = 2 * (npas + 1) - delta + CV[fam] * nK
    nf = rec.get("n_f")
    fbp = rec.get("f_by_purpose") or {}
    sfbp = sum(int(v or 0) for v in fbp.values()) if fbp else None
    out = {"n_p": npas, "n_K": nK, "delta": delta, "c_v": CV[fam], "pred": pred, "n_f": nf,
           "f_by_purpose_sum": sfbp, "ok": (nf is not None and int(nf) == pred)}
    if i5 and (fam != "H" or ramp):
        out["finding"] = "item 5 applied on a %s step" % ("ramp" if ramp else fam)
        out["ok"] = False
    if not out["ok"] and rec.get("failed"):
        out["exception"] = "failed step (stops early: %s)" % rec.get("stop_fired")
    return out


def deferred_of(rec):
    """Amendment 2: passes whose stall was deferred by stall2g (the 'o2_stall_deferred' flag of the per-pass E1 log).
    Also used in post-processing of entries written before the field existed."""
    if rec.get("deferred_passes") is not None:
        return int(rec["deferred_passes"])
    lg = rec.get("e1_log")
    if lg is None:
        return None
    return sum(1 for x in lg if x.get("o2_stall_deferred"))


def queue_file():
    return os.environ.get("E31_QUEUE") or os.path.join(HERE, "queue_%s.txt" % LANE)


def queue():
    p = queue_file()
    if not os.path.exists(p):
        return []
    # errors="replace": a non-UTF-8 byte in a comment (cp1252 dash, 2026-10-13) must not crash --next and end the chain;
    # a non-ASCII byte inside an id still fails loudly at the entry's own validation
    return [x.split("#")[0].strip() for x in open(p, encoding="utf-8", errors="replace") if x.split("#")[0].strip()]


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress_%s.log" % LANE), "a") as fh:
        fh.write("%s [%s] %s\n" % (_now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


OG.log = A4.log = Z.log = O.log = log


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def provenance():
    files = {"e31_run.py": os.path.abspath(__file__), "gatecfg/config.json": os.path.join(GATECFG, "config.json"),
             "o1_gate.py": os.path.join(E27C, "o1_gate.py"), "o1_gpu.py": os.path.join(E27C, "o1_gpu.py"),
             "c1_gate.py (logic copied)": os.path.join(E27C, "c1_gate.py"),
             "o2_cg.py (stall2g copied)": os.path.join(E27C, "o2_cg.py"),
             "e25_guard_band_copy.py": os.path.join(E27C, "e25_guard_band_copy.py"),
             "e26_gpu.py": os.path.join(A4.E26_CODE, "e26_gpu.py"),
             "e15_gpu.py": os.path.join(EXP, "E15_final_config_validation", "code", "e15_gpu.py"),
             "e16_gpu.py": os.path.join(EXP, "E16_positivity_and_heat_limit", "code", "e16_gpu.py"),
             "e12_gpu.py": os.path.join(EXP, "E12_cheap_variant_decisive", "code", "e12_gpu.py"),
             "e10_reuse.py": os.path.join(EXP, "E10_step_reuse", "code", "e10_reuse.py"),
             "e8_step.py": os.path.join(EXP, "E8_implicit_slope_first_march", "code", "e8_step.py"),
             "set:" + SET: os.path.join(O.SETS, SET + ".json")}
    return {k: (sha_file(p) if os.path.exists(p) else None) for k, p in files.items()}


def atomic_json(path, obj):
    Z.atomic_json(path, obj)


def write(eid, row):
    rec = {"entry_id": eid, "lane": LANE, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": os.environ.get("SLURMD_NODENAME"),
           "gpu": GPU.get("kind"), "finished_utc": _now(), "code_sha256": provenance(),
           "xla_flags": os.environ.get("XLA_FLAGS", ""), "refs_registry": refs().get(ref_key(parse(eid)[1])),
           "recon_arm": RUN["recon"]}
    atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def write_step(eid, tag, rec):
    atomic_json(os.path.join(STEPS, eid.replace("|", "__"), "%s.json" % tag), rec)


def attempts_bump(eid, d):
    p = os.path.join(LRES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    with open(p + ".tmp", "w") as fh:
        fh.write("%d\n" % n)
    os.replace(p + ".tmp", p)
    return n


def _claim_path(eid):
    return os.path.join(LRES, "claims", eid.replace("|", "__") + ".claim")


def claimed_by_other(eid):
    p = _claim_path(eid)
    if not os.path.exists(p):
        return False
    try:
        jid = open(p).read().split()[0]
    except Exception:
        return False
    if jid == os.environ.get("SLURM_JOB_ID"):
        return False
    import subprocess
    try:
        st = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%T"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return True
    return "RUNNING" in st


def claim(eid):
    p = _claim_path(eid)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if claimed_by_other(eid):
        return False
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        fh.write("%s %s %s\n" % (os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME"), _now()))
    os.replace(tmp, p)
    return True


def next_entry():
    for e in queue():
        if not done(e) and not claimed_by_other(e):
            return e
    return ""


GPU = {}


# ================================================================================================ jax part
def _forbidden(name):
    def f(*a, **k):
        raise AssertionError("E31: %s called -- the RK3 start is forbidden in E31 (spec section 0)" % name)
    return f


def forbid_rk3(cx):
    """Every RK3 entry point of the imported code raises from here on (the RK3 start is not used anywhere in E31)."""
    F.march15 = _forbidden("e15_gpu.march15 (RK3 start)")
    Z.G.march16 = _forbidden("e16_gpu.march16 (RK3 start)")
    Z.run_new = _forbidden("e26_gpu.run_new (RK3 start)")
    Z.X.build_rk3 = _forbidden("e12_gpu.build_rk3")
    cx.march_rk3 = _forbidden("Ctx.march_rk3")
    cx.rk3 = _forbidden("Ctx.rk3")
    return True


STALL = {}


def stall2g_install():
    """stall2g (Table 1 stop rule), logic copied VERBATIM from E27 code/c1_gate.py stall2g_install (= o2_cg.py
    make_stall2(guard=True)): the floor is registered only after TWO consecutive passes without a 10 % decrease of the
    true |G|; fail at once if |G_k| > 10 |G0| or non-finite.  Installed over the guarded E1 rule."""
    import math as _m
    base = F.E1Rule
    assert getattr(base, "_e25_guarded", False), "stall2g: install after the guarded rule"
    if getattr(base, "_c1_stall2g", False):
        return True
    if "FAIL_divergence_guard" not in Z.X.FAIL_KINDS:
        Z.X.FAIL_KINDS = tuple(Z.X.FAIL_KINDS) + ("FAIL_divergence_guard",)
        F.FAIL_KINDS = tuple(F.FAIL_KINDS) + ("FAIL_divergence_guard",)

    class Stall2Rule(base):
        _c1_stall2g = True

        def __init__(self, g0, st):
            super().__init__(g0, st)
            self._o2_run = 0
            self._o2_deferred = 0

        def update(self, g):
            if not _m.isfinite(g) or g > 10.0 * self.g0:
                acc, kind, thr = super().update(g)
                if self.log:
                    self.log[-1]["clause_base"] = kind
                    self.log[-1]["clause"] = "FAIL_divergence_guard"
                STALL["guard_fired"] = STALL.get("guard_fired", 0) + 1
                return True, "FAIL_divergence_guard", thr
            prev = self.hist[-1]
            defer = False
            if (self.floor is None and _m.isfinite(g) and _m.isfinite(prev) and g >= 0.9 * prev):
                self._o2_run += 1
                defer = self._o2_run < 2
            else:
                self._o2_run = 0
            if not defer:
                return super().update(g)
            self.hist.append(float("inf"))
            try:
                out = super().update(g)
            finally:
                del self.hist[-2]
            self._o2_deferred += 1
            STALL["deferred"] = STALL.get("deferred", 0) + 1
            if self.log:
                self.log[-1]["o2_stall_deferred"] = True
            return out
    Stall2Rule.__name__ = "Stall2Rule"
    F.E1Rule = Stall2Rule
    return True


CONV = {"on": False, "cap": 50}


def make_dconv_rule(base):
    """Converged-solve stop (ruling 8; E27 code/o2_gpu.py make_dconv_rule VERBATIM): accept when the Newton update has
    reached round-off, |d_k| <= 1e-12 (scheme norm), or has stalled (|d_k| <= 1e-9 and |d_k| >= 0.5 |d_{k-1}|);
    E1 / 1e-6 / floor clauses never decide (logged as clause_base).  Pass cap 50 (set in step_setup)."""
    class DconvRule(base):
        DTOL = 1e-12
        STALL = 1e-9                                   # kex: the Krylov tol 1e-10 floors |d| at ~1e-10 (smoke)

        def update(self, g):
            st0, kind0, thr = super().update(g)
            ds = self.st._e1_d
            ok = False
            if math.isfinite(g) and ds:
                dk = ds[-1]
                if dk <= self.DTOL:
                    ok = True
                elif len(ds) >= 2 and dk <= self.STALL and dk >= 0.5 * ds[-2]:
                    ok = True
            kind = "S0_dconv_diag" if ok else None
            rec = self.log[-1]
            rec["clause_base"] = kind0
            rec["clause"] = kind
            return ok, kind, thr
    DconvRule.__name__ = "DconvRule"
    return DconvRule


def install_conv():
    F.E1Rule = make_dconv_rule(F.E1Rule)
    F.CONVERGED = tuple(F.CONVERGED) + ("S0_dconv_diag",)
    CONV["on"] = True


def kc():
    """Lane K's helpers (code/K/k_comp.py, coordinator 2026-10-12): weno5z_switch() and recon_info_wz() -- imported,
    not re-implemented.  k_comp imports e26_gpu by name, so it shares this process's module object (asserted)."""
    d = os.path.join(HERE, "K")
    if d not in sys.path:
        sys.path.insert(0, d)
    import k_comp as KC
    assert KC.Z is Z, "k_comp holds another e26_gpu module"
    return KC


def make_ctx31(case):
    if RUN["recon"] == "UPWIND5":
        cx = Z.make_ctx(case)                         # E26: linear weights (LinState), h / t0 asserted, recon asserted
    else:
        KC = kc()
        KC.weno5z_switch()                            # JAX-Fluids' stock lane f (WENO5-Z), not E17's LinState
        cs = Z.CASES[case]
        cx = Z.WK.Ctx(cs["state"], cs["grid"])
        assert abs(cx.S.h_rk3 / cs["h"] - 1.0) <= 1e-12, ("h_RK3", case, cx.S.h_rk3, cs["h"])
        assert abs(cx.S.t - cs["t0"]) <= 1e-12 * max(1.0, abs(cs["t0"])), ("t0", case, cx.S.t, cs["t0"])
        assert cx.S.u.dtype == Z.jnp.float64
        assert case in WENO_CASES, ("WENO5-Z arm only on", WENO_CASES)
        cx.recon_info = KC.recon_info_wz(cx)         # WENO5Z live, eps 1e-30, limiters on, f(u0) = lane f
        Z.X.CX = cx
    live = cx.recon_info["flag"]["class"]
    assert live == RUN["recon"], ("live stencil differs from the entry's reconstruction arm", live, RUN["recon"])
    hs = CASES31[case]["h_spec"]
    assert abs(cx.S.h_rk3 / hs - 1.0) <= 6e-3, ("step unit vs spec section 1", case, cx.S.h_rk3, hs)
    return cx


def common31(cx, case):
    jnp = Z.jnp
    out = {"case": case, "name": CASES31[case]["name"], "family": CASES31[case]["fam"], "h_unit": cx.S.h_rk3,
           "t0": cx.S.t, "dx": [float(x) for x in cx.ops.sc.dx], "t_f_ms": cx.t_f, "unit": cx.unit,
           "recon": cx.recon_info["flag"], "recon_info": cx.recon_info,
           "x64": bool(Z.jax.config.read("jax_enable_x64")), "clipping": "none",
           "default_dtype": str(jnp.zeros(1).dtype)}
    return out


def table1_check(case, fam, conf, cfg, arm, cls_arm):
    items = tuple(conf["items"])
    chk = {"items": list(items), "tau_in": conf["tau_in"], "arm": arm, "class_arm": cls_arm,
           "cfg": {k: cfg.get(k) for k in ("pred", "tau_P", "tau_cg_pred", "tau_cg", "restart", "outer_cap",
                                           "inner_cap")},
           "guard_c": GB.GUARD["c"], "band_on": GB.BAND["on"], "eps_slope": float(Z.F.S8.EPS_C),
           "stall2g": bool(getattr(F.E1Rule, "_c1_stall2g", False))}
    want_items = (1, 3, 5) if fam == "H" else (1,)
    want_tau = 3e-2 if fam == "H" else 3e-3
    want_cls = "b" if fam == "K" else "a"
    assert items == want_items and 2 not in items, chk
    assert chk["tau_in"] == want_tau, chk
    if case not in HOT_CASES:
        assert cls_arm == want_cls, chk
    c = chk["cfg"]
    assert (c["pred"], c["tau_P"], c["tau_cg_pred"], c["tau_cg"], c["restart"], c["outer_cap"], c["inner_cap"]) == \
        ("exactL_pc", 1e-3, 1e-3, 1e-3, 10, 10, 100), chk
    assert chk["guard_c"] == GUARD_C[fam] and chk["band_on"] is False and chk["eps_slope"] == 1e-7, chk
    assert chk["stall2g"], chk
    assert GB.GUARD["theta_clause"] is False, GB.GUARD
    return chk


def step_setup(cx, case):
    fam = CASES31[case]["fam"]
    if case in HOT_CASES:
        arm = "i" if HPRED["psbdf2"] else "ii"         # X4 +psbdf2: the hot bump with the SBDF2 predictor (E16 arm i)
        conf = dict(Z.X.CONF["heater"])
        cls, cap = Z.G.make_e16_class(arm)
        cls_arm = "e16:ii"
    else:
        arm = ARM[fam]
        conf = F.arm_conf(case, arm)
        cls_arm = F.class_arm(arm)
        cls, cap = F.make_e15_class(case, cls_arm)
    cfg = Z.P.cfg(Z.P.NEW, tau_in=conf["tau_in"])
    vcfg = {"items": conf["items"], "rec": None}
    chk = table1_check(case, fam, conf, cfg, arm, cls_arm)
    if E36["on"]:                                     # E36 1: item 3 off with tangent products, item 5 off with the slope
        drop = ({3} if E36["xtan"] else set()) | ({5} if E36["xslope"] else set())
        conf = dict(conf, items=tuple(i for i in conf["items"] if i not in drop))
        vcfg = {"items": conf["items"], "rec": None}
        if case in HOT_CASES:
            Z.X.CONF["heater"] = dict(Z.X.CONF["heater"], items=conf["items"])
        cls = e36_cls(cls, cx)
        chk["e36"] = {"chord": "exact tangent x2 per vector" if E36["xtan"] else "FD",
                      "slope": "exact tangent" if E36["xslope"] else "FD", "items": list(conf["items"])}
    if FWR["on"]:                                     # WRES +fwr (outside E36Step: its f / run take precedence)
        assert E36["xtan"] and E36["xslope"], ("WRES +fwr needs the exact base (+e36)", E36)
        cls = fwr_cls(cls, cx)
        FWR["cap"] = cap
        chk["wres"] = {"arm": "fwr", "src": FWR["src"], "fix": FWR["fix"], "enabled": FWR["enabled"]}
    if SWENO["on"]:
        chk["wres"] = {"arm": "sweno", "k": SWENO["k"], "delta_w": SWENO["delta"]}
    if JVP["on"]:
        cls = jvp_cls(cls, cx)
        chk["products"] = "chord: exact forward-mode tangent (option +jvp, spec 4.6(b)); slope FD"
    if SLOPE["arm"]:
        cls = slope_cls(cls, SLOPE["arm"])
        chk["slope"] = "%s eps_rel %g (spec 4.6(a) arm %s)" % (SLOPE_ARMS[SLOPE["arm"]] + (SLOPE["arm"],))
    if X4X["p9"]:                                     # X4 +p9pc: M = Q o Mheat inside GCRO (flexible)
        cls = X4X["p9mod"].p9_cls(cls, F, cx, m=X4X["p9"])
        chk["p9"] = {"inner_m": X4X["p9"], "inner_tol": X4X["p9mod"].P9["tol"], "alpha": [X4X["p9mod"].ALPHA.real,
                                                                                         X4X["p9mod"].ALPHA.imag]}
    if EMB["on"]:                                     # X4 +embest: s2_eest -> h W_om(X) alpha (outermost subclass)
        cls = EMB["mod"].emb_cls(cls, cap, F.R.FM, EMB["ewom"], EMB["mode"], EMB["info"]["W_bound_sup_x_le_0"])
        chk["embest"] = EMB["info"]
    if CONV["on"]:                                    # ruling 8: converged-solve mode, the ONE change: stop + cap 50
        cfg = dict(cfg, outer_cap=CONV["cap"])
        assert F.E1Rule.__name__ == "DconvRule", F.E1Rule
        chk["solve"] = {"mode": "conv (dconv: |d| <= 1e-12, or stalled |d| <= 1e-9 and >= 0.5 |d_prev|)",
                        "outer_cap": CONV["cap"]}
    return dict(fam=fam, arm=arm, conf=conf, cls=cls, cap=cap, cfg=cfg, vcfg=vcfg, table1=chk)


# ---------------------------------------------------------------- references, norms, states
REFCACHE = {}


def ref_path(case, c):
    if c is None or abs(c - round(c)) > 1e-9:
        return None
    r = refs().get(ref_key(case)) or {}
    if r.get("recon") != RUN["recon"]:
        return None                                       # never an error against another f
    p = os.path.join(r["dir"], r.get("key", case), "h4_%06d.npy" % int(round(c)))
    return p if os.path.exists(p) else None


def load_ref(case, c, shape):
    p = ref_path(case, c)
    if p is None:
        return None
    a = Z.np.load(p)
    assert a.dtype == Z.np.float64 and a.shape == tuple(shape), (p, a.dtype, a.shape)
    return Z.jnp.asarray(a)


def err_at(case, c, u):
    uref = load_ref(case, c, u.shape)
    if uref is None:
        return None
    e = Z.S6.Norm(uref)(u - uref)
    del uref
    return float(e)


def save_state(eid, c, u, tag="u"):
    d = os.path.join(STATES, eid.replace("|", "__"))
    os.makedirs(d, exist_ok=True)
    a = Z.np.asarray(u)
    assert a.dtype == Z.np.float64
    p = os.path.join(d, "%s_%s.npy" % (tag, mtok(c)))
    tmp = p + ".tmp.%d.npy" % os.getpid()
    Z.np.save(tmp, a)
    os.replace(tmp, p)
    return p


def make_smax(cx):
    jnp = Z.jnp
    g = float(cx.gas[0])

    def smax(u):
        rho = u[0]
        v = u[1:4] / rho
        v2 = jnp.sum(v * v, axis=0)
        p = (g - 1.0) * (u[4] - 0.5 * rho * v2)
        c = jnp.sqrt(jnp.where(p > 0, g * p / rho, jnp.nan))
        return jnp.max(c + jnp.sqrt(v2))
    return Z.jax.jit(smax)


def mh_counters(cap):
    mh = cap.get("mh")
    if mh is None:
        return None
    return {k: int(getattr(mh, k, 0)) for k in ("n_real", "n_cplx", "real_its", "cplx_its", "n_Lx")}


HOOK = {"lim": None}
SAVE_ALL = {"on": False}      # '+allst' or the hot bump: state saved at EVERY interval end (rescore at any common time)


def install_lim_hook(cx):
    """Mode suffix '+lim' (lane K, blast): E27 o2_stall.install_instruments -- at every true residual (every Newton
    iterate incl. u^P) the positivity-limited faces newly limited / released vs the previous iterate and the HLLC code
    changes; per GCRO solve claimed vs true linear residual.  Diagnostic work is timed apart (t_diag, subtracted from
    the step wall); it calls a counted f of its own that is NOT in n_f.  The limiter itself is unchanged (o1_frozen
    mode 'off')."""
    import o1_frozen as FR
    import o2_stall as S2
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = Z.jnp
    fns = FR.install(cx.ops.RC, Z.L.make_counted)
    assert FR.FZ["mode"] == "off", FR.FZ
    S2.install_instruments(cx, fns)
    HOOK["lim"] = S2
    return {"selftest_frozen_off_vs_f": FR.selftest(fns, cx.ops._f, cx.S.u)}


def hook_reset():
    S2 = HOOK["lim"]
    if S2 is not None:
        S2.INS.update(iter=[], prev=None, last_change=None)
        S2.INS["pass"] = []


def hook_collect(rec):
    S2 = HOOK["lim"]
    if S2 is not None:
        rec["limiter_per_iterate"] = list(S2.INS["iter"])
        rec["gcro_claimed_vs_true"] = list(S2.INS["pass"])


def post_step(S, st, rec, fam, ramp=False):
    hook_collect(rec)
    if S["arm"] == "ii":
        Z.G.e16_fields(st, rec)
    hc = mh_counters(S["cap"])
    rec["heat_r2"] = hc
    nM = int(rec.get("n_Minv") or 0)
    rec["heat_cg_its_r2"] = (hc["real_its"] + hc["cplx_its"]) if hc else None
    rec["heat_cg_per_Minv"] = (rec["heat_cg_its_r2"] / nM) if (hc and nM) else None
    rec["f_law"] = f_law(rec, fam, ramp)
    if JVP["on"]:                                     # chord products exact: they leave n_f
        nj = int(getattr(st, "_e31_njvp", 0))
        lw = rec["f_law"]
        rec["n_jvp_exact"] = nj
        pred_f, pred_j = 2 * (lw["n_p"] + 1) - lw["delta"], lw["c_v"] * lw["n_K"]
        rec["f_law"] = dict(lw, mode="chord by exact tangent", pred=pred_f, pred_jvp=pred_j, n_jvp=nj,
                            ok=(rec.get("n_f") == pred_f and nj == pred_j))
    if SLOPE["arm"] and SLOPE_ARMS[SLOPE["arm"]][0] == "central":   # +1 f per true residual (n_p + 1 of them)
        lw = rec["f_law"]
        pred = lw["pred"] + (lw["n_p"] + 1)
        rec["f_law"] = dict(lw, mode="central slope (+1 f per true residual)", pred=pred,
                            ok=(rec.get("n_f") == pred))
    if E36["on"]:
        nt = int(getattr(st, "_e31_ntan", 0))
        lw = rec["f_law"]
        rec["n_tan"] = nt
        pred_f = (lw["n_p"] + 1) if E36["xslope"] else (2 * (lw["n_p"] + 1))
        pred_t = ((lw["n_p"] + 1) if E36["xslope"] else 0) + ((2 * lw["n_K"]) if E36["xtan"] else 0)
        rec["f_law"] = dict(lw, mode="E36 exact products", pred=pred_f, pred_tan=pred_t, n_tan=nt,
                            ok=(rec.get("n_f") == pred_f and nt == pred_t))
        if FWR["on"] and FWR["enabled"]:              # WRES +fwr: weight evaluation (+ the +fwr_fix pass) charged
            fr = getattr(st, "_fwr_rec", None)
            if fr is not None:
                rec["fwr"] = fr
                xf, xt_, xeq = fwr_law(rec, lw)
                rec["fwr_f_extra_eq"] = xeq
                rec["f_law"] = dict(rec["f_law"], mode="E36 exact products + WRES fwr", pred=pred_f + xf,
                                    pred_tan=pred_t + xt_, fwr_extra_f=xf, fwr_extra_tan=xt_,
                                    ok=(rec.get("n_f") == pred_f + xf and nt == pred_t + xt_))
        if INSTR["on"]:
            try:
                instr_collect(rec)
            except Exception as ex:                   # noqa: BLE001  fail-soft
                rec["instr"] = {"instrument_unavailable": "%s: %s" % (type(ex).__name__, str(ex)[:200])}
        rec["nonfinite_events"] = int(not rec.get("finite", True) or str(rec.get("stop_fired", "")).startswith("nonfinite"))
    if EMB["on"]:                                     # X4 +embest: estimator record (additive key)
        rec["embest"] = getattr(st, "emb_record", None)
    if X4X["p9"]:                                     # X4 +p9pc: inner solves / tangents counted apart (additive key)
        rec["p9"] = getattr(st, "p9_record", None)
    rec["deferred_passes"] = deferred_of(rec)
    return rec


DUMP = {"dir": None, "k": 0}
HKEYS = ("un2", "fn2", "un1", "fn1", "un", "fn", "Jfn")


def _sha_arr(a):
    return hashlib.sha256(Z.np.ascontiguousarray(Z.np.asarray(a)).tobytes()).hexdigest()


def run_one_step(S, cx, hist, dt, mem, e_hist, j, M):
    hook_reset()
    instr_reset()
    k = DUMP["k"]
    if DUMP["dir"]:                                       # XDUMP: every input of the step, before it runs
        arrs = {x: Z.np.asarray(hist[x]) for x in HKEYS if hist.get(x) is not None}
        for i, qv in enumerate((mem or {}).get("q") or []):
            arrs["q%d" % i] = Z.np.asarray(qv)
        Z.np.savez(os.path.join(DUMP["dir"], "in_%03d.npz" % k), **arrs)
        atomic_json(os.path.join(DUMP["dir"], "in_%03d.json" % k),
                    {"dt": dt, "j": j, "M": M, "e_hist": list(e_hist), "hist_keys": sorted(arrs)})
    out = F.run_step(S["cls"], S["cap"], cx, hist, dt, S["cfg"], S["vcfg"], mem, list(e_hist), j, M, S["arm"])
    if DUMP["dir"]:
        u, fu, q, info, mo, rec, st = out
        atomic_json(os.path.join(DUMP["dir"], "out_%03d.json" % k), step_fingerprint(u, fu, q, rec, mo, info))
    DUMP["k"] = k + 1
    return out


def step_fingerprint(u, fu, q, rec, mo, info):
    return {"G0": repr(rec.get("G0")), "G_norms_true": [repr(x) for x in rec.get("G_norms_true") or []],
            "passes": rec.get("passes"), "inner": rec.get("inner_its_per_pass"), "stop": rec.get("stop_fired"),
            "n_f": rec.get("n_f"), "item5": rec.get("item5_applied"), "e_raw_final": repr(rec.get("e_raw_final")),
            "u_sha": _sha_arr(u), "fu_sha": _sha_arr(fu), "q_sha": _sha_arr(q) if q is not None else None,
            "mem_q_sha": [_sha_arr(x) for x in (mo or {}).get("q") or []],
            "kept_at_start_per_pass": [o.get("kept_at_start") for o in (info or {}).get("outer") or []]}


def replay(cx, case, M, eid):
    """XREPLAY (step-size-reset audit, coordinator order 2026-10-12): in a FRESH process, re-run every step dumped by
    XDUMP|case|xM|<mode> from its saved inputs alone (hist arrays, item-5 quotients, e_hist, dt) with NO warm-up and
    no preceding step, and compare bitwise with the step as it ran inside the march (after ramp steps of other sizes
    and warm-ups).  Any Delta t-dependent state carried across a step-size change would make them differ."""
    S = step_setup(cx, case)
    src = os.path.join(STATES, eid.replace("XREPLAY", "XDUMP").replace("|", "__"), "dump")
    ks = sorted(int(f[3:6]) for f in os.listdir(src) if f.startswith("in_") and f.endswith(".json"))
    rows = []
    for k in ks:
        meta = json.load(open(os.path.join(src, "in_%03d.json" % k)))
        z = Z.np.load(os.path.join(src, "in_%03d.npz" % k))
        hist = {x: Z.jnp.asarray(z[x]) for x in HKEYS if x in z.files}
        qs = [Z.np.asarray(z[x]) for x in ("q0", "q1") if x in z.files]
        mem = {"q": qs} if qs else {}
        out = F.run_step(S["cls"], S["cap"], cx, hist, meta["dt"], S["cfg"], S["vcfg"], mem, list(meta["e_hist"]),
                         meta["j"], meta["M"], S["arm"])
        u, fu, q, info, mo, rec, st = out
        fp = step_fingerprint(u, fu, q, rec, mo, info)
        ref = json.load(open(os.path.join(src, "out_%03d.json" % k)))
        diff = sorted(x for x in fp if fp[x] != ref.get(x))
        rows.append({"k": k, "dt_over_unit": meta["dt"] / cx.S.h_rk3, "j": meta["j"], "identical": not diff,
                     "differs_in": diff, "replay": fp, "march": ref})
        log("XREPLAY %s step %d (dt %.4g u): %s" % (eid, k, meta["dt"] / cx.S.h_rk3, "IDENTICAL" if not diff else diff))
        del st, info
        gc.collect()
    return {"status": "ok", "M": M, "steps": rows, "all_identical": all(r["identical"] for r in rows),
            "what": "fresh-process replay of every dumped step from its inputs alone (no warm-up, no prior step)"}


def warm(S, cx, hist, dt, mem, e_hist=()):
    """Untimed warm-up step (compilation for this step size), discarded -- the weekend cells' convention."""
    t1 = time.perf_counter()
    w_ = S["cls"](cx, hist, dt, S["cfg"], S["vcfg"])
    w_.e_hist = list(e_hist)
    w_.run(dict(mem))
    del w_
    gc.collect()
    hook_reset()
    instr_reset()
    return time.perf_counter() - t1


def taylor_hist(cx, u0, s):
    """ts1 history at size s (c1_gate.taylor_hist, theta = 1): u_{-1} = u0 - s f0, f_{-1} = f0 - s Jf0 (2 f)."""
    S6 = Z.S6
    f0 = S6.sync(cx.ops._f(u0))
    E36["count_start"] = True
    try:
        Jf0 = S6.sync(cx.jf(u0, f0))
    finally:
        E36["count_start"] = False
    nrm = S6.Norm(u0)
    diag = {"norm_f0": nrm(f0), "norm_s_Jf0": nrm(s * Jf0)}
    nf = 1 if E36["xslope"] else 2                    # E36: J f0 by the tangent (counted in E36['start_tan'])
    return {"un1": u0 - s * f0, "fn1": f0 - s * Jf0, "un": u0, "fn": f0, "Jfn": Jf0}, nf, diag


KEEP_RAMP = ("j", "status", "stop_fired", "failed", "fail_reason", "passes", "inner_its_per_pass", "inner_cap_hits", "G0",
             "G_norms_true", "G_final_over_G0", "n_true_G", "n_f", "f_by_purpose", "item5_applied", "n_L", "n_Lk",
             "n_A", "n_Minv", "cg_its_heat", "cg_its_total", "n_pred_cg_its", "wall_s", "e1_log", "guard_refusals",
             "e_raw_final", "heat_r2", "heat_cg_its_r2", "heat_cg_per_Minv", "f_law", "finite", "e16",
             "deferred_passes", "n_tan", "instr", "nonfinite_events")


RESETS = []
RAMP_PREDICTOR = {"mode": "sbdf2"}     # v2.2 section 4.2a: implicit Euler on ramp steps -- switched by the coordinator's
#                                        status table (ORDERS.md); 'sbdf2' = the code that ran every cell so far


def size_change_reset(eid, where, h_old, h_new, q, items, unit):
    """Spec v2.2 section 4.2a: the ONE routine called at every change of step size (between ramp steps of different
    size; at the switch to dt).  Every step is a fresh step object, so the GCRO kept space, the E1 / stall2g / floor
    state, the e_est L-product cache and the heat-block factors are new by construction; this routine builds the
    carried state for the next size -- item-5 memory with ONE stored slope (no extrapolation across a size change),
    the e-floor history cleared (admitted by 4.2a) -- and writes one log line naming what it cleared."""
    mem = Z.X.init_mem(items, {"Jfn": q}) if q is not None else {}
    rec = {"where": where, "h_old_over_unit": h_old / unit if h_old else None, "h_new_over_unit": h_new / unit,
           "cleared": ["GCRO kept space (new step object)", "E1/stall2g/floor state (new rule)",
                       "e_est history L-cache (new step)", "heat-block factors (rebuilt at new dt)",
                       "e-floor history (cleared)", "item-5 slopes -> one stored (no extrapolation)"],
           "predictor_next": ("implicit Euler" if (RAMP_PREDICTOR["mode"] == "ie" and where.startswith("ramp"))
                              else "SBDF2 (u_{n-1} = the step's own history node)")}
    RESETS.append(rec)
    log("%s RESET %s: h %s -> %s units; cleared: %s; predictor: %s" % (
        eid, where, g6(rec["h_old_over_unit"]), g6(rec["h_new_over_unit"]), "; ".join(rec["cleared"]),
        rec["predictor_next"]))
    return mem, [], rec


RAMPSTEP = {"on": False, "n_ie": 0}


def install_ramp_predictor():
    """v2.2 section 4.2a: on ramp steps the Newton start is implicit Euler (I - hL)u^P = u_n + h N_n, solved by the
    SBDF2 predictor's own solver: e8_step.pred_exactL_pc with (u_{n-1}, N_{n-1}) := (u_n, N_n) and dt := 1.5 h solves
    (I - (2/3)(1.5h)L) u^P = (2/3)(2u_n - u_n/2 + 1.5h(2N_n - N_n)) = u_n + h N_n exactly.  Active only while a ramp
    step runs (RAMPSTEP['on']) and only when RAMP_PREDICTOR['mode'] == 'ie'."""
    S8m = F.R.S8
    if getattr(S8m.pred_exactL_pc, "_e31_ie", False):
        return
    orig = S8m.pred_exactL_pc

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        if (RAMPSTEP["on"] and RAMP_PREDICTOR["mode"] == "ie") or HERM["on"]:
            RAMPSTEP["n_ie"] += 1
            uP, info, b = orig(ops, un, un, Nn, Nn, 1.5 * dt, tau, tau_cg)
            info = dict(info, e31_predictor="implicit Euler (ramp step, v2.2 4.2a)")
            return uP, info, b
        return orig(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
    pred._e31_ie = True
    S8m.pred_exactL_pc = pred


# ------------------------------------------------------------------------------------------------ Stage-1 starters
PROVISIONAL = "provisional - Stage 0 not yet signed off"
HERM = {"on": False, "set": None, "coef": None, "conv": False}
# X4 scheme lane: +hems (HEM-S start), +embest/+embnd (estimator), +hpred/+psbdf2, +edeg3, +p9pc/+p9pc20;
# OFF by default; module X4_hem_novelty/scheme/code/x4s_switch.py imported only when a token is present.
HEMS = {"coef": None, "info": None, "mod": None}
EMB = {"on": False, "ewom": None, "info": None, "mod": None, "mode": None}
HPRED = {"on": False, "psbdf2": False, "info": None}
X4X = {"edeg3": None, "p9": None, "p9mod": None}   # X4 +edeg3 (set info) and +p9pc / +p9pc20 (inner iterations m)
P_HERM = os.path.join(HERE, "hermite")   # copies of lane P results/P/hermite/hermite_<set>.json (+ trailing LF only)


def hermite_coef(setname):
    """Lane P's Hermite step-1 numerators (results/P/hermite/hermite_<set>.json; spec 5.2, ruling 1) for the installed
    set; E and P must equal the set's (asserted)."""
    d = json.load(open(os.path.join(P_HERM, "hermite_%s.json" % setname)))
    w = json.load(open(os.path.join(O.SETS, setname + ".json")))
    assert d["E"] == w["E"] and d["P"] == w["P"], ("Hermite numerators built on another E / P", setname)
    return d


class hermite_weights:
    """Context: the step formula's numerators swapped to the Hermite one-step form,
        E u1 - dt EW1 N(u1) - dt^2 EWd Ndot(u1) = P u0 + dt EW0 N0 + dt^2 EWd0 Ndot0,
    through the production code path: W8.WNP1 <- EW1, W8.WD <- EWd, W8.WN <- EW0, W8.WNM1 <- EWd0, and the history slot
    N_{n-1} carries dt Ndot0 (hist un1 = dt f0, fn1 = dt Jf0, so StepR's N_{n-1} = fn1 - L un1 = dt (Jf0 - L f0) =
    dt Ndot0 exactly for any L; F8's dt EW_{n-1} N_{n-1} is then dt^2 EWd0 Ndot0).  The chord (A8 / item-3 A1) reads
    WNP1 / WD, so it is the Hermite step's own Jacobian.  Restored on exit."""

    def __init__(self, coef):
        self.c = coef

    def __enter__(self):
        W8 = F.R.W8
        self.old = {k: getattr(W8, k) for k in ("WNP1", "WN", "WNM1", "WD")}
        W8.WNP1 = tuple(float(x) for x in self.c["W1"])
        W8.WD = tuple(float(x) for x in self.c["Wd"])
        W8.WN = tuple(float(x) for x in self.c["W0"])
        W8.WNM1 = tuple(float(x) for x in self.c["Wd0"])
        HERM["on"] = True
        return self

    def __exit__(self, *a):
        W8 = F.R.W8
        for k, v in self.old.items():
            setattr(W8, k, v)
        HERM["on"] = False
        return False


def hermite_cls(base):
    """Step class for the Hermite step: e_est by the existing first-step fallback (spec 5.2), its N_{n-1} node being
    the ts1 (Taylor) value N0 - dt Ndot0 at t0 - dt (the history slot holds dt Ndot0, not a node value) -- the same
    estimator the ramp's first step uses (ruling 10)."""
    class HermiteStep(base):
        def s2_hist(self):
            if self._Nh is None:
                h, L = self.h, self.L
                n0 = L.n
                Nn = h["fn"] - L(h["un"])
                Ndn = h["Jfn"] - L(h["fn"])
                self._Nh = (Nn, Nn - self.dt * Ndn, None, Ndn)
                self.s2_extra_L = L.n - n0
            return self._Nh
    HermiteStep.__name__ = "HermiteStep_" + base.__name__
    return HermiteStep


def hermite_hist(cx, u0, h):
    S6 = Z.S6
    f0 = S6.sync(cx.ops._f(u0))
    E36["count_start"] = True
    try:
        Jf0 = S6.sync(cx.jf(u0, f0))
    finally:
        E36["count_start"] = False
    return {"un1": h * f0, "fn1": h * Jf0, "un": u0, "fn": f0, "Jfn": Jf0}, (1 if E36["xslope"] else 2)


def hermite_step(S, cx, u0, h, M, eid, tag, hist0=None, wctx=None):
    """One Hermite step from u0 over h (untimed warm-up first, as every step).  Returns (out, rec, nf, hist).
    hist0 = (f(u0), Jf(u0)) already in hand (two Hermite half-steps, +herm2: the accepted state's f and slope quotient
    of the first half-step, carried exactly as the march and the ramp carry them) -> no new f; default None = the
    unchanged path (f0 and J f0 computed here)."""
    if hist0 is None:
        hist, nf = hermite_hist(cx, u0, h)
    else:
        f0, Jf0 = hist0
        hist, nf = {"un1": h * f0, "fn1": h * Jf0, "un": u0, "fn": f0, "Jfn": Jf0}, 0
    mem = Z.X.init_mem(S["vcfg"]["items"], {"Jfn": hist["Jfn"]})
    SH = dict(S, cls=hermite_cls(S["cls"]))
    rule0 = F.E1Rule
    if HERM["conv"]:                                  # declared diagnostic arm: step 1 under the converged-solve rule
        SH["cfg"] = dict(S["cfg"], outer_cap=CONV["cap"])
        F.E1Rule = make_dconv_rule(rule0)
        if "S0_dconv_diag" not in F.CONVERGED:
            F.CONVERGED = tuple(F.CONVERGED) + ("S0_dconv_diag",)
    try:
        with (hermite_weights(HERM["coef"]) if wctx is None else wctx):   # wctx: X4 +hems weights (P too)
            warm(SH, cx, hist, h, mem)
            out = run_one_step(SH, cx, hist, h, mem, [], 1, M)
    finally:
        F.E1Rule = rule0
    u, fu, q, info, mo, rec, st = out
    post_step(S, st, rec, S["fam"], ramp=True)
    rec["finite"] = Z.F.finite(u) and info["status"] != "nonfinite"
    if not rec["finite"]:
        rec["failed"], rec["fail_reason"] = True, rec.get("fail_reason") or "non-finite iterate"
    rec["hermite"] = {"tag": tag, "size_over_unit": h / cx.S.h_rk3,
                      "predictor": "u0 = u_n (hot bump)" if S["arm"] == "ii" else "implicit Euler, exact L",
                      "e_est": "first-step fallback, Taylor node N0 - dt Ndot0",
                      "solve": "conv (dconv, cap 50; declared diagnostic arm)" if HERM["conv"] else "production",
                      "clause": rec.get("stop_fired"), "d_per_pass": rec.get("d_per_pass"),
                      "e_est_per_pass": [x.get("e_raw") for x in rec.get("e1_log") or []],
                      "shat_over_eest_per_pass": [(x.get("s_hat") / x["e_raw"]) if (x.get("s_hat") is not None and
                                                  x.get("e_raw") and math.isfinite(x.get("s_hat"))) else None
                                                  for x in rec.get("e1_log") or []]}
    write_step(eid, tag, {k: rec.get(k) for k in KEEP_RAMP + ("hermite", "d_per_pass")})
    log("%s HERMITE %s size %.4g u: %s passes=%s inner=%s n_f=%s fail=%s" % (
        eid, tag, h / cx.S.h_rk3, rec["stop_fired"], rec["passes"], rec["inner_its_per_pass"], rec["n_f"],
        rec["failed"]))
    return out, rec, nf, hist


def hermite_start(S, cx, case, u0, dt, M, eid):
    """Stage-1 candidate 'Hermite one-step form for step 1, ramp as fallback' (spec 5.2): step 1 at dt by the Hermite
    form; if it fails any clause, the first interval is redone as the ramp with its first ramp step by the Hermite form
    at size h_r (the firing is logged with its clause)."""
    Z.S6.sync(cx.start_hist(u0, u0)["Jfn"])
    out, rec, nf, hist = hermite_step(S, cx, u0, dt, M, eid, "hermite_dt")
    start = {"starter": "hermite (Stage-1 candidate)", "f_calls_rk3": 0, "f_calls_ts1_hist": 0,
             "f_hermite_hist": nf, "hermite_step": {k: rec.get(k) for k in KEEP_RAMP + ("hermite", "d_per_pass")},
             "ramp_steps": [],
             "fallback_fired": False}
    u, fu, q, info, mo, _r, st = out
    if not rec.get("failed"):
        start["f_start"] = nf + int(rec.get("n_f") or 0)
        start["wall_start_s"] = float(rec.get("wall_s") or 0.0)
        start["err"] = err_at(case, M, u)
        hist = {"un1": u0, "fn1": hist["fn"], "un": u, "fn": fu, "Jfn": q}
        return hist, mo, start, u
    start["fallback_fired"] = True
    start["fallback_clause"] = rec.get("stop_fired") or rec.get("fail_reason")
    log("%s HERMITE FALLBACK fired (%s): ramp with the first ramp step by the Hermite form" % (
        eid, start["fallback_clause"]))
    h2, m2, st2, u2 = ramp_start(S, cx, case, u0, dt, M, eid, hermite_first=True)
    st2.update(starter="hermite -> ramp fallback (Stage-1 candidate)", fallback_fired=True,
               fallback_clause=start["fallback_clause"], hermite_step=start["hermite_step"],
               f_hermite_failed_step=nf + int(rec.get("n_f") or 0))
    st2["f_start"] = int(st2.get("f_start") or 0) + st2["f_hermite_failed_step"]
    st2["wall_start_s"] = float(st2.get("wall_start_s") or 0.0) + float(rec.get("wall_s") or 0.0)
    return h2, m2, st2, u2


def herm2_start(S, cx, case, u0, dt, M, eid):
    """Stage-1 candidate 'two Hermite half-steps' (+herm2; E31 v2.4 section 5.0, Sanaa 14 Oct): the Hermite one-step
    form applied twice at dt/2, t0 -> t0 + dt/2 -> t0 + dt; then the two-step scheme continues at dt from t0 + dt with
    the history nodes t0 and t0 + dt (equally spaced by construction, as after the ramp).
      half-step a: hermite_step from u0 at h = dt/2 -- f0 and J f0 by hermite_hist (1 FD product, as +hermite);
      half-step b: hermite_step from u_a at h = dt/2 -- f(u_a) and the slope quotient q_a are the ones half-step a
                   returned for its accepted state (the true residual's own pair, carried exactly as the march and the
                   ramp carry them): the "one FD product at the start of each" is that product, no extra f.
    Each half-step: implicit-Euler predictor with exact L (hot bump: u0 = u_n), e_est by the first-step fallback, the
    production stop rule, post_step(ramp=True) with the f-count law (as +hermite).  The size change dt/2 -> dt goes
    through size_change_reset (spec 4.2a), like the ramp's switch to dt.  Fallback: if either half-step fails any
    clause, the first interval is redone as the ramp with its first ramp step by the Hermite form (identical to the
    +hermite fallback); the firing is logged with the half-step and its clause, and the failed half-steps' f are
    charged to the start."""
    Z.S6.sync(cx.start_hist(u0, u0)["Jfn"])           # warm-up of the history kernels (as +hermite), discarded
    h = 0.5 * dt
    keep = KEEP_RAMP + ("hermite", "d_per_pass")
    start = {"starter": "two Hermite half-steps (Stage-1 candidate, E31 2.4 5.0)", "f_calls_rk3": 0,
             "f_calls_ts1_hist": 0, "ramp_steps": [], "fallback_fired": False, "herm2_steps": [],
             "half_size_over_unit": h / cx.S.h_rk3}
    outa, reca, nfa, hista = hermite_step(S, cx, u0, h, M, eid, "herm2_a")
    start["f_hermite_hist"] = nfa
    start["herm2_steps"].append({k: reca.get(k) for k in keep})
    start["hermite_step"] = start["herm2_steps"][0]          # tables: step-1 passes / clause = the first half-step
    f_spent = nfa + int(reca.get("n_f") or 0)
    w_spent = float(reca.get("wall_s") or 0.0)
    failed_at = "a" if reca.get("failed") else None
    if failed_at is None:
        ua, fa, qa = outa[0], outa[1], outa[2]
        start["err_half"] = err_at(case, 0.5 * M, ua)        # None unless a reference state exists at t0 + dt/2
        outb, recb, nfb, _hb = hermite_step(S, cx, ua, h, M, eid, "herm2_b", hist0=(fa, qa))
        assert nfb == 0, nfb
        start["herm2_steps"].append({k: recb.get(k) for k in keep})
        f_spent += int(recb.get("n_f") or 0)
        w_spent += float(recb.get("wall_s") or 0.0)
        if recb.get("failed"):
            failed_at = "b"
            rec_fail = recb
        else:
            u, fu, q = outb[0], outb[1], outb[2]
            start["f_start"] = f_spent
            start["wall_start_s"] = w_spent
            start["err"] = err_at(case, M, u)
            hist = {"un1": u0, "fn1": hista["fn"], "un": u, "fn": fu, "Jfn": q}
            mem, _, rr = size_change_reset(eid, "switch to dt (after two Hermite half-steps)", h, dt, q,
                                           S["vcfg"]["items"], cx.S.h_rk3)
            start["resets"] = [rr]
            return hist, mem, start, u
    else:
        rec_fail = reca
    start["fallback_fired"] = True
    start["fallback_half_step"] = failed_at
    start["fallback_clause"] = rec_fail.get("stop_fired") or rec_fail.get("fail_reason")
    log("%s HERM2 FALLBACK fired at half-step %s (%s): ramp with the first ramp step by the Hermite form" % (
        eid, failed_at, start["fallback_clause"]))
    h2, m2, st2, u2 = ramp_start(S, cx, case, u0, dt, M, eid, hermite_first=True)
    st2.update(starter="two Hermite half-steps -> ramp fallback (Stage-1 candidate)", fallback_fired=True,
               fallback_half_step=failed_at, fallback_clause=start["fallback_clause"],
               herm2_steps=start["herm2_steps"], hermite_step=start["hermite_step"], f_herm2_failed=f_spent)
    st2["f_start"] = int(st2.get("f_start") or 0) + f_spent
    st2["wall_start_s"] = float(st2.get("wall_start_s") or 0.0) + w_spent
    return h2, m2, st2, u2


def hems_start(S, cx, case, u0, dt, M, eid):
    """X4 '+hems' (plan v2 Prop 6): ONE HEMS step from u0 at the full dt (hermite_step with the HEMS numerators,
    P swapped too; chord = the production operator with EW1 / EWd1; right side P u0 + dt EW0 N0 + dt^2 EWd0 Ndot0 via
    the history slot (dt f0, dt J f0); J f0 one exact tangent), then the two-step march at dt from t0 + dt with the
    history nodes t0, t0 + dt.  NO ramp and NO fallback: a failed HEMS step is a failed start."""
    Z.S6.sync(cx.start_hist(u0, u0)["Jfn"])           # warm-up of the history kernels (as +hermite), discarded
    wctx = HEMS["mod"].hems_weights_cls(sys.modules[__name__])(HEMS["coef"])
    out, rec, nf, hist = hermite_step(S, cx, u0, dt, M, eid, "hems_dt", wctx=wctx)
    hs = {k: rec.get(k) for k in KEEP_RAMP + ("hermite", "d_per_pass")}
    if EMB["on"]:
        hs["embest"] = rec.get("embest")
    start = {"starter": "HEM-S (one-step Hermite start, no ramp)", "f_calls_rk3": 0, "f_calls_ts1_hist": 0,
             "f_hermite_hist": nf, "hermite_step": hs, "ramp_steps": [], "fallback_fired": False,
             "hems": HEMS["info"]}
    u, fu, q, info, mo, _r, st = out
    start["f_start"] = nf + int(rec.get("n_f") or 0)
    start["wall_start_s"] = float(rec.get("wall_s") or 0.0)
    if rec.get("failed"):
        start["failed_hems"] = rec.get("stop_fired") or rec.get("fail_reason")
        log("%s HEMS START FAILED (%s): no fallback (failed_start)" % (eid, start["failed_hems"]))
        return None, None, start, None
    start["err"] = err_at(case, M, u)
    hist = {"un1": u0, "fn1": hist["fn"], "un": u, "fn": fu, "Jfn": q}
    return hist, mo, start, u


def ts2_start(S, cx, case, u0, dt, M, eid):
    """Stage-1 candidate ts2 (spec 5.2; logic of E27 c1_gate.ts2_redo): ts1 history, a trial first step (u1*, f1*,
    q1* = its FD quotient), DISCARDED; history corrected to N_{-1} = N0 - dt Ndot0 + (dt/2)(Ndot1* - Ndot0):
    u_{-1} = u0 - dt f0 + (dt/2)(f1* - f0), f_{-1} = f0 - dt Jf0 + (dt/2)(q1* - Jf0); step 1 redone (march j = 1).
    The trial step's f is part of the start."""
    X = Z.X
    Z.S6.sync(cx.start_hist(u0, u0)["Jfn"])
    hist, nf, td = taylor_hist(cx, u0, dt)
    mem = X.init_mem(S["vcfg"]["items"], hist)
    warm(S, cx, hist, dt, mem)
    u1, f1, q1, info, mo, rec, st = run_one_step(S, cx, hist, dt, dict(mem), [], 1, M)
    post_step(S, st, rec, S["fam"], ramp=True)
    start = {"starter": "ts2 (Stage-1 candidate)", "f_calls_rk3": 0, "f_calls_ts1_hist": nf, "taylor_diag": td,
             "trial_step": {k: rec.get(k) for k in KEEP_RAMP}, "ramp_steps": []}
    start["f_start"] = nf + int(rec.get("n_f") or 0)
    start["wall_start_s"] = float(rec.get("wall_s") or 0.0)
    if rec.get("failed") or not Z.F.finite(u1):
        start["failed_trial"] = rec.get("stop_fired") or rec.get("fail_reason")
        return None, None, start
    u0_, f0, Jf0 = hist["un"], hist["fn"], hist["Jfn"]
    h2 = {"un1": u0_ - dt * f0 + (0.5 * dt) * (f1 - f0), "fn1": f0 - dt * Jf0 + (0.5 * dt) * (q1 - Jf0),
          "un": u0_, "fn": f0, "Jfn": Jf0}
    return h2, X.init_mem(S["vcfg"]["items"], h2), start


JVP = {"on": False}


def jvp_cls(base, cx):
    """Option '+jvp' (spec v2.3 section 4.6(b), ruling 13): the CHORD products J v by the exact forward-mode tangent
    of the same f (e6_core Ops._jC = jax.jvp of the lane residual; for WENO5-Z its stable-tangent custom JVP) instead
    of [f(u_A + e v) - f(u_A)]/e, u_A = the chord point (u_n; the rebuilt point on arm b).  Kept space, stop rule, the
    FD slope of the true residual and everything else unchanged.  ONE switch, default off.  The exact products are
    counted in n_jvp_exact (not in n_f): n_f = 2(n_p + 1) - delta and n_jvp_exact = c_v n_K per step."""
    jC = cx.ops._jC

    class JvpStep(base):
        def jfd(self, v, cat, diag=False):
            if diag:
                return base.jfd(self, v, cat, diag)
            self._e31_njvp = getattr(self, "_e31_njvp", 0) + 1
            pt = self.Au if hasattr(type(self), "n_clear") else self.un        # arm b: the rebuilt chord point
            return jC(pt, v)
    JvpStep.__name__ = "JvpStep_" + base.__name__
    return JvpStep


def tangent_cost(cx, n=11):
    """Cost of one exact tangent product in f-equivalents: wall of ops._jC(u0, v) against ops._f(u0) on the same
    machine, interleaved, median of n (compilation excluded by one untimed call of each)."""
    S6 = Z.S6
    u0 = cx.S.u
    v = S6.sync(cx.ops._f(u0))
    S6.sync(cx.ops._jC(u0, v))
    tf, tj = [], []
    for _ in range(n):
        t1 = time.perf_counter()
        S6.sync(cx.ops._f(u0))
        tf.append(time.perf_counter() - t1)
        t1 = time.perf_counter()
        S6.sync(cx.ops._jC(u0, v))
        tj.append(time.perf_counter() - t1)
    tf.sort()
    tj.sort()
    return {"t_f_median_s": tf[n // 2], "t_jvp_median_s": tj[n // 2], "jvp_over_f": tj[n // 2] / tf[n // 2], "n": n}


# (a) slope arms (spec v2.3 section 4.6(a)): only the slope Ndot of the true residual changes
SLOPE = {"arm": None}
SLOPE_ARMS = {"eps8": ("one-sided", 1e-8), "eps9": ("one-sided", 1e-9), "c5": ("central", 1e-5),
              "c7": ("central", 1e-7)}


def slope_cls(base, arm):
    """One change against the base slope (one-sided, eps_rel 1e-7): the slope of the TRUE residual (every pass) by
    the arm's formula, e = eps_rel (1 + |u|) / |f(u)| as in production:
      one-sided  Jf = [f(u + e f) - f(u)] / e                    (eps8 / eps9: eps_rel 1e-8 / 1e-9)
      central    Jf = [f(u + e f) - f(u - e f)] / (2e)           (c5 / c7: eps_rel 1e-5 / 1e-7; +1 f per residual)
    The chord's FD products are unchanged."""
    kind, er = SLOPE_ARMS[arm]

    class SlopeStep(base):
        def Geval(self, u, F):
            fu = self.f(u)
            nfu = Z.F.f_(Z.F._n2(fu))
            e = er * (1.0 + Z.F.f_(Z.F._n2(u))) / nfu if nfu > 0 else 0.0
            if e > 0 and kind == "one-sided":
                Jfu = (self.f(u + e * fu) - fu) / e
            elif e > 0:
                Jfu = (self.f(u + e * fu) - self.f(u - e * fu)) / (2.0 * e)
            else:
                Jfu = Z.jnp.zeros_like(fu)
            N, Nd = self.FMm.NNd(self.L, u, fu, Jfu)
            lhs = self.FMm.Lhs8(self.L, self.dt, u, N, Nd)
            return F - lhs, {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e, "slope_arm": arm}
    SlopeStep.FMm = F.R.FM
    SlopeStep.__name__ = "SlopeStep_%s_%s" % (arm, base.__name__)
    return SlopeStep


def slope_fd_error(st, u, fu, arm):
    """The slope's own FD error at the accepted state: |Ndot_arm - Ndot_ref| / |Ndot_ref| in the step's (scheme)
    norm, Ndot_ref = the central product at eps_rel 1e-5 Richardson-extrapolated from (e, e/2) (O(e^2) -> O(e^4)).
    Diagnostic f (4 calls) through ops._f, excluded from every count."""
    f = st.ops._f
    nrm = st.norm
    nfu = Z.F.f_(Z.F._n2(fu))
    unl = Z.F.f_(Z.F._n2(u))

    def central(er):
        e = er * (1.0 + unl) / nfu
        return (f(u + e * fu) - f(u - e * fu)) / (2.0 * e)

    def onesided(er):
        e = er * (1.0 + unl) / nfu
        return (f(u + e * fu) - fu) / e
    c1, c2 = central(1e-5), central(0.5e-5)
    Jref = (4.0 * c2 - c1) / 3.0
    if arm is None:
        Jarm = onesided(float(Z.F.S8.EPS_C))
    else:
        kind, er = SLOPE_ARMS[arm]
        Jarm = onesided(er) if kind == "one-sided" else central(er)
    Lf = st.L(fu)
    Ndref = Jref - Lf
    return {"rel": float(nrm(Jarm - Jref) / nrm(Ndref)), "Ndot_ref_norm": float(nrm(Ndref)),
            "ref": "central 1e-5 Richardson (e, e/2)", "diag_f_calls": 4 + (1 if arm and SLOPE_ARMS[arm][0] == "central"
                                                                              else 1)}


# ------------------------------------------------------------------------------------------------ E36 (exact products)
E36 = {"xtan": False, "xslope": False, "on": False, "mech": False, "start_tan": 0, "unit": None}
E36_WENO = ("BLOBcm_64", "B2_64", "SLABprm_64", "Q1a_128",      # E36 1.1: WENO5-Z here, linear weights elsewhere
            "BLOBcm_128") + DXA.WENO_ADD                         # CDX: the cloud at 128^3; DXA: B2_128, Q1a_64


def e36_cls(base, cx):
    """E36 v1 section 1, two of the three switches (the third is the reconstruction arm '+weno5z'):
      xtan    the chord products J v by the forward-mode tangent of the same discrete f (ops._jC = jax.jvp of the
              lane residual; WENO5-Z: its stable-tangent custom JVP), applied TWICE per Krylov vector on every family
              (J v and J (J v) in A = E - dt EW_{n+1}(J - L_n) - dt^2 EW_d (J - L_n) J): item 3 off (set in
              step_setup), so StepR.Aparts takes both products; chord point u_n (H, S) or the rebuilt point (K)
      xslope  the slope Ndot = (J - L_n) f by ONE tangent application, J f = jvp(f, u; f(u)), no epsilon; item 5 off
    Tangent applications are counted (_e31_ntan); f is counted as before (n_f = n_p + 1 per step)."""
    jC = cx.ops._jC
    jCp = FW["jC"] if FW["on"] else jC                # 1b: chord products by the frozen tangent; slope stays exact
    if FWR["on"]:                                     # WRES +fwr: slope AND chord through the step's frozen weights
        jC = jCp = fwr_jC_dispatch(cx)                # (live exact tangent whenever no frozen weights are set)
    xt, xs = E36["xtan"], E36["xslope"]

    class E36Step(base):
        if xs:
            def Geval(self, u, F):
                fu = self.f(u)
                self._e31_ntan = getattr(self, "_e31_ntan", 0) + 1
                Jfu = jC(u, fu)
                N, Nd = self.FMm.NNd(self.L, u, fu, Jfu)
                lhs = self.FMm.Lhs8(self.L, self.dt, u, N, Nd)
                return F - lhs, {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": 0.0, "slope": "exact tangent"}
        if xt:
            def jfd(self, v, cat, diag=False):
                if diag:
                    return base.jfd(self, v, cat, diag)
                self._e31_ntan = getattr(self, "_e31_ntan", 0) + 1
                pt = self.Au if hasattr(type(self), "n_clear") else self.un
                return jCp(pt, v)
    E36Step.FMm = F.R.FM
    E36Step.__name__ = "E36Step_" + base.__name__
    return E36Step


def e36_unit(cx, n=11):
    """t_tan / t_f: one tangent application against one f, same machine, same round, interleaved, median of n."""
    return tangent_cost(cx, n)


def fd_equiv(rec, fam, ramp, first_regular):
    """E36 section 3: the family's Table-1 FD law on the run's own n_p, n_K: 2(n_p + 1) - delta + c_v n_K, c_v = 1 (H,
    item 3) / 2 (S, K), delta = 1 on H steps that would have had a stored slope (every regular step after the first;
    never on ramp steps)."""
    npas = int(rec.get("passes") or 0)
    nK = sum(int(x or 0) for x in (rec.get("inner_its_per_pass") or []))
    delta = 1 if (fam == "H" and not ramp and not first_regular) else 0
    return 2 * (npas + 1) - delta + CV[fam] * nK + int(rec.get("fwr_f_extra_eq") or 0)   # WRES +fwr extras (else 0)


# ---------------------------------------------------------------- E36 batch 1b: the frozen-weight tangent (ORDERS 17:50)
FW = {"on": False, "hllc": False, "active": False, "hllc_active": False, "jC": None}
FW_ARMS = ("fw", "fwh")


def fw_base_id(eid):
    """The batch-1 cell of a 1b id: the same id without '+fw' / '+fwh'."""
    p = eid.split("|")
    return "|".join(p[:3] + ["+".join(o for o in p[3].split("+") if o not in FW_ARMS)])


def fw_gate(eid):
    """Batch 1b runs on the FAILING rungs of batch 1 only: if the batch-1 cell (fw_base_id) is recorded and completed
    its window, the 1b cell is recorded as not_run (no run, no GPU).  A missing or failed batch-1 cell -> the 1b cell
    runs.  Returns the not_run row or None."""
    b = fw_base_id(eid)
    if not done(b):
        return None
    try:
        r = json.load(open(epath(b))).get("row") or {}
    except Exception:
        return None
    if r.get("status") == "ok" and r.get("completed"):
        return {"status": "not_run:base_rung_completed", "base_entry": b,
                "why": "E36 1b runs on the failing rungs of batch 1 only (ORDERS 17:50); the batch-1 cell completed"}
    return None


def tangent_cost_fn(cx, jfn, n=11):
    """tangent_cost for an arbitrary tangent function jfn(u, v) (the 1b frozen tangent): median of n, interleaved
    with f, one untimed call of each first."""
    S6 = Z.S6
    u0 = cx.S.u
    v = S6.sync(cx.ops._f(u0))
    S6.sync(jfn(u0, v))
    tf, tj = [], []
    for _ in range(n):
        t1 = time.perf_counter()
        S6.sync(cx.ops._f(u0))
        tf.append(time.perf_counter() - t1)
        t1 = time.perf_counter()
        S6.sync(jfn(u0, v))
        tj.append(time.perf_counter() - t1)
    tf.sort()
    tj.sort()
    return {"t_f_median_s": tf[n // 2], "t_jvp_median_s": tj[n // 2], "jvp_over_f": tj[n // 2] / tf[n // 2], "n": n}


def weno_weights(u0, u1, u2, u3, u4, dr, eps, delta=None):
    """WENO5-Z (Borges 2008, exponent 1) weights by the live instance's formula; also returns beta_0 - beta_2.
    delta (WRES +sweno only; None = the stock formula, unchanged): tau = sqrt((beta_0 - beta_2)^2 + delta^2) and
    eps -> delta (the smoothed weights of install_sweno)."""
    jnp = Z.jnp
    b0 = 13.0 / 12.0 * jnp.square(u0 - 2 * u1 + u2) + 0.25 * jnp.square(u0 - 4 * u1 + 3 * u2)
    b1 = 13.0 / 12.0 * jnp.square(u1 - 2 * u2 + u3) + 0.25 * jnp.square(u1 - u3)
    b2 = 13.0 / 12.0 * jnp.square(u2 - 2 * u3 + u4) + 0.25 * jnp.square(3 * u2 - 4 * u3 + u4)
    if delta is None:
        tau = jnp.abs(b0 - b2)
    else:
        tau = jnp.sqrt(jnp.square(b0 - b2) + delta * delta)
        eps = delta
    al = [dr[k] * (1.0 + tau / (bk + eps)) for k, bk in enumerate((b0, b1, b2))]
    S_ = al[0] + al[1] + al[2]
    return [a / S_ for a in al], b0 - b2


def install_fw(cx):
    """E36 batch 1b (ORDERS 17:50).  A SECOND tangent, used ONLY for the chord products J v of Newton (E36Step.jfd):
      +fw   the WENO5-Z nonlinear weights held fixed: d y = sum_k omega_k d p_k with omega = stop_gradient(omega(u)),
            i.e. the JVP of sum_k stop_gradient(omega_k) p_k (the weight derivatives ~ tau_5 / beta_k^(3/2) removed);
      +fwh  the same plus the HLLC wave selection frozen: stop_gradient on the signal speeds S_L, S_R and on the contact
            speed S* (they decide the branch: sign(S*), min(S_L, 0), max(S_R, 0); the branch indicators themselves
            carry no derivative, the speeds that select them do).
    The residual is UNCHANGED: f, the true residual G and the slope Ndot = (J - L_n) f keep the exact tangent
    (ops._f / ops._jC trace the instance methods with the freeze flags off, i.e. the original stable-tangent WENO and
    the stock HLLC).  Checked here, per cell, at u0: ops._f(u0) and ops._jC(u0, f0) bitwise equal to fresh jits taken
    BEFORE the wrappers were installed (assert -> the cell records an error, never runs a changed residual); the
    frozen tangent's relative difference from the exact one along f0 is recorded."""
    jax, jnp = Z.jax, Z.jnp
    RC = cx.ops.RC
    rs = RC.ss.convective_flux_solver.reconstruction_stencil
    assert type(rs).__name__ == "WENO5Z", ("1b frozen weights need the WENO5-Z stencil", type(rs).__name__)
    u0 = cx.S.u
    f_ref = jax.jit(RC.f)(u0)
    j_ref = jax.jit(lambda u, w: jax.jvp(RC.f, (u,), (w,))[1])(u0, f_ref)
    prev = rs.reconstruct_xi
    dr, cr, eps = rs._dr, rs._cr, rs.eps
    cache = {}

    def build(axis, j):
        S_ = rs.s_[j][axis]

        @jax.custom_jvp
        def rec(b):
            return prev(b, axis, j)

        @rec.defjvp
        def rec_jvp(primals, tangents):
            (b,), (db,) = primals, tangents
            y = rec(b)
            u = [b[s] for s in S_]
            d = [db[s] for s in S_]
            om, _ = weno_weights(*u, dr=dr, eps=eps)
            om = [jax.lax.stop_gradient(w) for w in om]
            dp = [cr[0][0] * d[0] + cr[0][1] * d[1] + cr[0][2] * d[2],
                  cr[1][0] * d[1] + cr[1][1] * d[2] + cr[1][2] * d[3],
                  cr[2][0] * d[2] + cr[2][1] * d[3] + cr[2][2] * d[4]]
            return y, om[0] * dp[0] + om[1] * dp[1] + om[2] * dp[2]
        return rec

    def new(buffer, axis, j, dx=None, **kw):
        if not FW["active"]:
            return prev(buffer, axis, j, dx=dx, **kw)
        k = (axis, j)
        if k not in cache:
            cache[k] = build(axis, j)
        return cache[k](buffer)
    new._e2_stable_tangent = getattr(prev, "_e2_stable_tangent", False)
    new._e36_frozen_weights = True
    rs.reconstruct_xi = new
    info = {"arm": "fwh" if FW["hllc"] else "fw", "weights": "stop_gradient (frozen) in the chord tangent",
            "stencil_class": type(rs).__name__, "prev_stable_tangent": bool(new._e2_stable_tangent)}
    if FW["hllc"]:
        rsol = RC.ss.convective_flux_solver.riemann_solver
        assert type(rsol).__name__ == "HLLC", ("1b +fwh needs the stock HLLC solver", type(rsol).__name__)
        ss0, sst0 = rsol.signal_speed, rsol.s_star
        import functools                              # wraps: inspect.signature still sees the stock S_L / S_R names

        @functools.wraps(ss0)
        def ss_w(*a, **k):
            out = ss0(*a, **k)
            return tuple(jax.lax.stop_gradient(x) for x in out) if FW["hllc_active"] else out

        @functools.wraps(sst0)
        def sst_w(*a, **k):
            out = sst0(*a, **k)
            return jax.lax.stop_gradient(out) if FW["hllc_active"] else out
        rsol.signal_speed, rsol.s_star = ss_w, sst_w
        info["hllc"] = "stop_gradient on S_L, S_R (signal_speed) and S* (s_star) in the chord tangent"
        info["riemann_solver"] = type(rsol).__name__

    def _jfw(u, w):
        FW["active"], FW["hllc_active"] = True, FW["hllc"]
        try:
            return jax.jvp(RC.f, (u,), (w,))[1]
        finally:
            FW["active"] = FW["hllc_active"] = False
    FW["jC"] = jax.jit(_jfw)
    S6 = Z.S6
    np_ = Z.np
    f_aft = S6.sync(cx.ops._f(u0))
    j_aft = S6.sync(cx.ops._jC(u0, f_ref))
    j_fw = S6.sync(FW["jC"](u0, f_ref))
    same_f = bool(np_.array_equal(np_.asarray(f_aft), np_.asarray(f_ref)))
    same_j = bool(np_.array_equal(np_.asarray(j_aft), np_.asarray(j_ref)))
    nr = float(jnp.sqrt(jnp.sum(j_ref * j_ref)))
    info.update({"f_u0_bitwise_unchanged": same_f, "exact_tangent_u0_bitwise_unchanged": same_j,
                 "rel_diff_frozen_vs_exact_tangent_along_f0": float(jnp.sqrt(jnp.sum((j_fw - j_ref) ** 2))) / nr,
                 "frozen_tangent_finite": bool(Z.F.finite(j_fw))})
    assert same_f and same_j, ("E36 1b: the residual or the exact tangent changed with the wrappers installed", info)
    del f_ref, j_ref, f_aft, j_aft, j_fw
    return info


# ---------------------------------------------------------------- WRES: WENO residual trials (Sanaa rulings R-a / R-b, 14 Oct)
# Two residual arms on the exact base (+weno5z+e36), one change each, off by default (nothing below is installed
# unless the id carries the token; an id without it runs the code above byte for byte).
#   +fwr_p / +fwr_n  frozen WENO5-Z weights in the RESIDUAL within a step: once per step the nonlinear weights are
#                    computed (one counted f evaluation, 'wcap') from the predictor state u^P (+fwr_p) or from u_n
#                    (+fwr_n) and held for every Newton pass of that step; f (true residual G), the exact slope
#                    Ndot = (J - L_n) f and the chord products J v all use the frozen weights, so within the step f is
#                    the linear combination sum_k W_k p_k(u) of the three candidate polynomials (smooth: the system
#                    Newton solves is differentiable), and the tangent is its exact JVP.  Recomputed at the next step.
#                    The step returns what its residual computed (f, J f at u_{n+1} with the frozen weights) as the
#                    next step's history, exactly as the base step returns its last residual's values.
#   +fwr_fix         = +fwr_p plus ONE final live-weight correction pass: Newton start = the frozen solution u*, one
#                    pass of the stock step with live weights (true residual, exact live slope and chord), pass cap 1;
#                    the step returns u, f, J f of that pass (live).  The step's acceptance is the frozen solve's; the
#                    correction pass can only fail it by a non-finite result.  Charged in full (f, tangents, wall).
#   +sweno<k>        smoothed WENO5-Z weights in BOTH residual and tangent, delta_w = 10^-k:
#                    tau_5 = sqrt((beta_0 - beta_2)^2 + delta_w^2) (the C-infinity "pseudo-Huber" regularisation of
#                    |x|) and eps = delta_w in alpha_k = d_k (1 + tau_5 / (beta_k + eps)) (a larger eps as in
#                    Jiang & Shu 1996, eps = 1e-6, instead of 1e-30); WENO5-Z form of Borges et al. 2008, exponent 1.
#                    The weights become C-infinity in u; the tangent is the plain JVP of the smoothed formula.  This
#                    changes f (the spatial discretisation): the change is measured at u0 per cell (row.e36.wres).
# Instruments (fail-soft): per step 'fwr' record: ||G_live(u_{n+1})|| / ||G0|| (live weights, live exact slope, the
# step's own F; diagnostic, timed apart, not charged), ||f_frozen - f_live|| / ||f_live|| at u_{n+1}, max |W_live -
# W_frozen| and the count of reconstruction outputs with a move > 0.1, the frozen weights' source; plus every E36
# instrument (live weight moves per pass, beta flips, HLLC changes, residual history).
FWR = {"on": False, "enabled": False, "src": None, "fix": False, "mode": None, "Wt": None, "i": 0, "capt": None,
       "W": None, "wcap": None, "f": None, "jC": None, "pred_override": None, "armed": False, "step": None,
       "cap": None, "n_calls": None}
FWR_ARMS = {"fwr_p": ("p", False), "fwr_n": ("n", False), "fwr_fix": ("p", True)}
SWENO = {"on": False, "delta": None, "k": None}


def sweno_k(tok):
    """'sweno<k>' -> k (delta_w = 10^-k), k = 1..12; else None."""
    if not tok.startswith("sweno"):
        return None
    s = tok[5:]
    if not s.isdigit() or not 1 <= int(s) <= 12:
        return None
    return int(s)


def wres_opts(opts):
    """The WRES tokens of an id: (fwr arm or None, sweno k or None).  Validates the combination rules."""
    fa = [o for o in opts if o in FWR_ARMS]
    sk = [sweno_k(o) for o in opts if sweno_k(o) is not None]
    assert len(fa) <= 1 and len(sk) <= 1 and not (fa and sk), ("WRES: one residual arm per cell", opts)
    return (fa[0] if fa else None), (sk[0] if sk else None)


def _wz_stock_weights(rs, u):
    """The WENO5-Z weights by the stock JAX-Fluids arithmetic, operation for operation (weno5_z.py reconstruct_xi):
    beta by rs.smoothness, tau_5 = |beta_0 - beta_2|, alpha_k = d_k (1 + tau_5 / (beta_k + eps)), omega_k = alpha_k *
    (1 / sum alpha)."""
    jnp = Z.jnp
    b0, b1, b2 = rs.smoothness(*u)
    t5 = jnp.abs(b0 - b2)
    a0 = rs._dr[0] * (1.0 + t5 / (b0 + rs.eps))
    a1 = rs._dr[1] * (1.0 + t5 / (b1 + rs.eps))
    a2 = rs._dr[2] * (1.0 + t5 / (b2 + rs.eps))
    one = 1.0 / (a0 + a1 + a2)
    return a0 * one, a1 * one, a2 * one


def install_fwr(cx):
    """WRES +fwr: wraps the live WENO5-Z reconstruct_xi (stable-tangent instance method) with a mode switch read at
    TRACE time: None -> the previous method unchanged (every jit traced so far or later without a mode is the stock
    f); 'cap' -> the previous method, and the weights of this call (stock arithmetic) are appended to a list;
    'frz' -> sum_k W_k p_k with W the next frozen array of the list (call order = trace order, asserted complete).
    Three fresh jits: wcap(u) -> (f(u), weights), f_frz(u, W), jC_frz(u, v, W) = jvp of f_frz in u.  Checked at u0:
    ops._f / ops._jC bitwise unchanged with the wrapper installed; f_frz(u0; W(u0)) vs f(u0) (difference recorded)."""
    jax, jnp, np_ = Z.jax, Z.jnp, Z.np
    RC = cx.ops.RC
    rs = RC.ss.convective_flux_solver.reconstruction_stencil
    assert type(rs).__name__ == "WENO5Z", ("WRES +fwr needs the WENO5-Z stencil", type(rs).__name__)
    u0 = cx.S.u
    f_ref = jax.jit(RC.f)(u0)
    j_ref = jax.jit(lambda u, w: jax.jvp(RC.f, (u,), (w,))[1])(u0, f_ref)
    prev = rs.reconstruct_xi

    def new(buffer, axis, j, dx=None, **kw):
        mode = FWR["mode"]
        if mode is None:
            return prev(buffer, axis, j, dx=dx, **kw)
        u = [buffer[s] for s in rs.s_[j][axis]]
        if mode == "cap":
            FWR["capt"].append(jnp.stack(_wz_stock_weights(rs, u)))
            return prev(buffer, axis, j, dx=dx, **kw)
        assert mode == "frz", mode
        i = FWR["i"]
        assert i < len(FWR["Wt"]), ("WRES +fwr: more reconstruction calls than frozen weight arrays", i)
        W = FWR["Wt"][i]
        FWR["i"] = i + 1
        p0, p1, p2 = rs.polynomials(*u)
        assert tuple(W.shape) == (3,) + tuple(p0.shape), ("WRES +fwr: frozen weights do not match the call", i,
                                                          W.shape, p0.shape)
        return W[0] * p0 + W[1] * p1 + W[2] * p2
    new._e2_stable_tangent = getattr(prev, "_e2_stable_tangent", False)
    new._e31_fwr = True
    rs.reconstruct_xi = new

    def _wcap(u):
        FWR.update(mode="cap", capt=[])
        try:
            out = RC.f(u)
            W = tuple(FWR["capt"])
        finally:
            FWR.update(mode=None, capt=None)
        return out, W

    def _frz(u, W):
        FWR.update(mode="frz", Wt=W, i=0)
        try:
            out = RC.f(u)
            assert FWR["i"] == len(W), ("WRES +fwr: frozen weight arrays left unused", FWR["i"], len(W))
        finally:
            FWR.update(mode=None, Wt=None, i=0)
        return out
    FWR["wcap"] = jax.jit(_wcap)
    FWR["f"] = jax.jit(_frz)
    FWR["jC"] = jax.jit(lambda u, v, W: jax.jvp(lambda x: _frz(x, W), (u,), (v,))[1])
    S6 = Z.S6
    f_aft = S6.sync(cx.ops._f(u0))
    j_aft = S6.sync(cx.ops._jC(u0, f_ref))
    fl, W0 = FWR["wcap"](u0)
    ff = S6.sync(FWR["f"](u0, W0))
    jf = S6.sync(FWR["jC"](u0, f_ref, W0))
    FWR["n_calls"] = len(W0)
    nr = float(jnp.sqrt(jnp.sum(f_ref * f_ref)))
    nj = float(jnp.sqrt(jnp.sum(j_ref * j_ref)))
    info = {"arm": "fwr", "weights": "WENO5-Z weights frozen in the residual, slope and chord within a step",
            "stencil_class": type(rs).__name__, "prev_stable_tangent": bool(new._e2_stable_tangent),
            "reconstruction_calls_per_f": len(W0), "weight_bytes": int(sum(int(np_.prod(w.shape)) * 8 for w in W0)),
            "f_u0_bitwise_unchanged": bool(np_.array_equal(np_.asarray(f_aft), np_.asarray(f_ref))),
            "exact_tangent_u0_bitwise_unchanged": bool(np_.array_equal(np_.asarray(j_aft), np_.asarray(j_ref))),
            "wcap_f_equals_f_bitwise": bool(np_.array_equal(np_.asarray(fl), np_.asarray(f_ref))),
            "f_frozen_at_own_weights_bitwise": bool(np_.array_equal(np_.asarray(ff), np_.asarray(f_ref))),
            "f_frozen_at_own_weights_rel": float(jnp.sqrt(jnp.sum((ff - f_ref) ** 2))) / nr,
            "frozen_tangent_vs_exact_rel_along_f0": float(jnp.sqrt(jnp.sum((jf - j_ref) ** 2))) / nj,
            "frozen_tangent_finite": bool(Z.F.finite(jf))}
    assert info["f_u0_bitwise_unchanged"] and info["exact_tangent_u0_bitwise_unchanged"], (
        "WRES +fwr: the live f or the exact tangent changed with the wrapper installed", info)
    assert info["f_frozen_at_own_weights_rel"] <= 1e-13, ("WRES +fwr: f_frz(u0; W(u0)) != f(u0)", info)
    del f_ref, j_ref, f_aft, j_aft, fl, W0, ff, jf
    return info


def fwr_jC_dispatch(cx):
    """The E36 step's tangent under +fwr: the frozen-weight tangent while the step's weights are set, else the live
    exact tangent (ops._jC)."""
    live = cx.ops._jC

    def jC(u, v):
        W = FWR["W"]
        return live(u, v) if W is None else FWR["jC"](u, v, W)
    return jC


def install_fwr_predictor():
    """+fwr_p / +fwr_fix: the weights are taken at u^P, right after the predictor returns (before the step's first
    f); +fwr_fix's correction pass starts Newton from the frozen solution (FWR['pred_override']).  Wraps the module
    function the step calls by name (e8_step.pred_exactL_pc), like install_ramp_predictor; transparent otherwise."""
    S8m = F.R.S8
    if getattr(S8m.pred_exactL_pc, "_e31_fwr", False):
        return
    orig = S8m.pred_exactL_pc

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        ov = FWR["pred_override"]
        if ov is not None:
            return ov, {"kind_detail": "WRES +fwr_fix correction pass: Newton start = the frozen-weight solution",
                        "fgmres_its": 0, "fgmres_status": "skipped", "n_A": 0, "pc_cg_its": [], "pc_cg_solves": 0,
                        "pc_cg_its_total": 0}, None
        out = orig(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
        st = FWR["step"]
        if FWR["armed"] and st is not None:
            FWR["armed"] = False
            st._fwr_set(out[0], "u^P")
        return out
    pred._e31_fwr = True
    S8m.pred_exactL_pc = pred


def _wmax_diff(Wa, Wb):
    jnp = Z.jnp
    mv = [jnp.max(jnp.abs(a - b), axis=0) for a, b in zip(Wa, Wb)]
    return float(max(float(jnp.max(m)) for m in mv)), int(sum(int(jnp.sum(m > 0.1)) for m in mv))


def fwr_cls(base, cx):
    """WRES +fwr step: f, slope and chord through the frozen weights of the step (see the block comment)."""
    S6 = Z.S6

    class FWRStep(base):
        def f(self, u):
            self.nf += 1
            W = FWR["W"]
            return self.ops._f(u) if W is None else FWR["f"](u, W)

        def geval_cat(self, u, F_):
            self._fwr_F = F_
            return super().geval_cat(u, F_)

        def _fwr_set(self, u, where):
            fl, W = FWR["wcap"](u)                     # counted: one f evaluation (+ the weights)
            S6.sync(fl)
            self.nf += 1
            self._fwr_rec["n_wcap"] += 1
            self._fwr_rec["weights_from"] = where
            self._fwr_W = W
            FWR["W"] = W
            del fl

        def run(self, mem=None):
            if not FWR["enabled"]:
                return super().run(mem)
            self._fwr_rec = {"src": FWR["src"], "fix": FWR["fix"], "n_wcap": 0, "weights_from": None}
            self._fwr_W = None
            FWR["W"], FWR["step"] = None, self
            try:
                if FWR["src"] == "n":
                    self._fwr_set(self.un, "u_n")
                else:
                    FWR["armed"] = True
                u, fu, q, info, mo = super().run(mem)
            finally:
                FWR["armed"] = False
            rec = self._fwr_rec
            rec["n_iter_frozen"] = len(INSTR["iter"]) if INSTR["on"] else None
            rec["G_frozen_final_over_G0"] = info.get("G_final_over_G0")
            fin = info.get("status") != "nonfinite" and bool(Z.F.finite(u))
            if FWR["fix"] and fin and info.get("stop_fired") not in Z.X.FAIL_KINDS:
                u, fu, q, info = self._fwr_fix(u, fu, q, info, mem)
            try:
                self._fwr_live_check(u, fu, info)
            except Exception as ex:                   # noqa: BLE001  fail-soft
                rec["live_check_unavailable"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
            FWR["W"], FWR["step"] = None, None
            self._fwr_W = None
            info["fwr"] = rec
            return u, fu, q, info, mo

        def _fwr_fix(self, u, fu, q, info, mem):
            """One live-weight pass of the stock step from the frozen solution (cap 1)."""
            rec = self._fwr_rec
            cap = FWR["cap"]
            mh1 = cap["mh"] if cap is not None else None
            e1_rule, e1_d = getattr(self, "_e1_rule", None), list(getattr(self, "_e1_d", []))
            c0 = self.c
            nf0, nt0 = self.nf, int(getattr(self, "_e31_ntan", 0))
            FWR["W"], FWR["pred_override"] = None, u
            self.c = dict(c0, outer_cap=1)
            try:
                u2, fu2, q2, info2, _mo2 = super().run(mem)
            finally:
                FWR["pred_override"] = None
                self.c = c0
                fix_e1 = getattr(self, "_e1_rule", None)
                self._e1_rule = e1_rule
                d2 = list(getattr(self, "_e1_d", []))[len(e1_d):]
                self._e1_d = e1_d
                mh2 = cap["mh"] if cap is not None else None
                if cap is not None:
                    cap["mh"] = mh1
            g0 = info.get("G0")
            gl = info2.get("G_norms_true") or []
            fx = {"passes": info2.get("m_outer"), "inner": info2.get("new_vectors_per_pass"),
                  "n_K": int(sum(int(x or 0) for x in (info2.get("new_vectors_per_pass") or []))),
                  "n_f": self.nf - nf0, "n_tan": int(getattr(self, "_e31_ntan", 0)) - nt0,
                  "status": info2.get("status"), "stop": info2.get("stop_fired"),
                  "G_live_start": info2.get("G0"), "G_live_end": gl[-1] if gl else None,
                  "G_live_start_over_G0": (info2.get("G0") / g0) if (g0 and info2.get("G0") is not None) else None,
                  "G_live_end_over_G0": (gl[-1] / g0) if (g0 and gl and gl[-1] is not None) else None,
                  "d": d2, "e1_log": getattr(fix_e1, "log", None) if fix_e1 is not None else None,
                  "n_Minv": int(info2.get("n_Minv") or 0) - int(info.get("n_Minv") or 0),
                  "cg_its_heat": info2.get("cg_its_heat"),
                  "heat_r2": mh_counters({"mh": mh2}) if mh2 is not None else None,
                  "t_step_s": info2.get("t_step_s"), "dist_u_star": info2.get("dist_uP")}
            rec["fix"] = fx
            info = dict(info)
            info["n_f"] = self.nf                      # every f of the step is charged (frozen + wcap + fix)
            info["f_by_purpose"] = dict(self.cat)
            if info2.get("status") == "nonfinite" or not bool(Z.F.finite(u2)):
                info["status"], info["stop_fired"] = "nonfinite", "nonfinite"
            return u2, fu2, q2, info

        def _fwr_live_check(self, u, fu, info):
            """||G_live(u)|| with live weights and the live exact slope against the step's own F (diagnostic: not
            counted, timed apart)."""
            rec = self._fwr_rec
            if info.get("status") == "nonfinite" or getattr(self, "_fwr_F", None) is None or not bool(Z.F.finite(u)):
                rec["G_live_over_G0"] = None
                return
            t1 = time.perf_counter()
            try:
                fl, Wl = FWR["wcap"](u)
                Jl = cx.ops._jC(u, fl)
                L = self.Ld
                FMm = F.R.FM
                N, Nd = FMm.NNd(L, u, fl, Jl)
                Gl = self._fwr_F - FMm.Lhs8(L, self.dt, u, N, Nd)
                gl = float(self.norm(Gl))
                g0 = info.get("G0")
                nfl = float(self.norm(fl))
                rec["G_live"] = gl
                rec["G_live_over_G0"] = (gl / g0) if g0 else None
                rec["f_returned_vs_live_rel"] = float(self.norm(fu - fl)) / nfl if nfl > 0 else None
                if self._fwr_W is not None:
                    rec["w_live_vs_frozen_max"], rec["w_live_vs_frozen_moves_gt_0p1"] = _wmax_diff(Wl, self._fwr_W)
                S6.sync(Gl)
                del fl, Wl, Jl, N, Nd, Gl
            finally:
                self.t_diag = getattr(self, "t_diag", 0.0) + time.perf_counter() - t1
    FWRStep.__name__ = "FWRStep_" + base.__name__
    return FWRStep


def fwr_law(rec, lw):
    """f / tangent law of a +fwr step on top of the E36 law (pred_f = n_p + 1, pred_tan = (n_p + 1) + 2 n_K):
    + n_wcap f (one weight evaluation per step), + the correction pass of +fwr_fix: 2 true residuals (u*, u**) = 2 f
    and 2 slopes + 2 n_K_fix chord tangents.  FD-equivalent extra (E36 section 3 law on the same counts): n_wcap +
    2 * 2 + c_v n_K_fix.  Returns (extra f, extra tangents, extra FD-equivalent f)."""
    fr = rec.get("fwr") or {}
    fx = fr.get("fix") or None
    nw = int(fr.get("n_wcap") or 0)
    pf, pt, eq = nw, 0, nw
    if fx is not None:
        nkf = int(fx.get("n_K") or 0)
        pf += 2
        pt += 2 + 2 * nkf
        eq += 4 + lw["c_v"] * nkf
    return pf, pt, eq


def fwr_cost(cx, n=11):
    """Per-cell unit costs of the +fwr kernels at u0 (median of n, interleaved, one untimed call of each first): f,
    wcap (f + weights), f_frz, the frozen tangent, the live exact tangent.  Recorded beside E36's tangent_cost (the
    E36 accounting keeps the live t_tan / t_f, as on every E36 cell)."""
    S6 = Z.S6
    u0 = cx.S.u
    v = S6.sync(cx.ops._f(u0))
    _, W = FWR["wcap"](u0)
    fns = {"f": lambda: cx.ops._f(u0), "wcap": lambda: FWR["wcap"](u0)[0], "f_frz": lambda: FWR["f"](u0, W),
           "jC_frz": lambda: FWR["jC"](u0, v, W), "jC_live": lambda: cx.ops._jC(u0, v)}
    for fn in fns.values():
        S6.sync(fn())
    T = {k: [] for k in fns}
    for _ in range(n):
        for k, fn in fns.items():
            t1 = time.perf_counter()
            S6.sync(fn())
            T[k].append(time.perf_counter() - t1)
    med = {k: sorted(x)[n // 2] for k, x in T.items()}
    out = {"median_s": med, "n": n}
    out.update({"%s_over_f" % k: med[k] / med["f"] for k in fns if k != "f"})
    del W, v
    return out


def install_sweno(cx, k):
    """WRES +sweno<k>: the smoothed WENO5-Z weights (block comment above), delta_w = 10^-k, in the live
    reconstruct_xi of the residual (no custom JVP: the tangent is the exact JVP of the smoothed formula).  Every jit
    traced before is cleared (jax.clear_caches) so ops._f / ops._jC retrace through the new method; checked: f(u0)
    after == a fresh jit of the residual, and the change against the stock f(u0) is recorded.  k = None installs
    the wrapper with the stock formula (identity check: must equal base bitwise)."""
    jax, jnp, np_ = Z.jax, Z.jnp, Z.np
    RC = cx.ops.RC
    rs = RC.ss.convective_flux_solver.reconstruction_stencil
    assert type(rs).__name__ == "WENO5Z", ("WRES +sweno needs the WENO5-Z stencil", type(rs).__name__)
    u0 = cx.S.u
    f_ref = jax.jit(RC.f)(u0)
    prev = rs.reconstruct_xi
    delta = None if k is None else 10.0 ** (-int(k))
    SWENO.update(on=True, delta=delta, k=k)

    def new(buffer, axis, j, dx=None, **kw):
        d = SWENO["delta"]
        if d is None:
            return prev(buffer, axis, j, dx=dx, **kw)
        u = [buffer[s] for s in rs.s_[j][axis]]
        b0, b1, b2 = rs.smoothness(*u)
        t5 = jnp.sqrt(jnp.square(b0 - b2) + d * d)
        a0 = rs._dr[0] * (1.0 + t5 / (b0 + d))
        a1 = rs._dr[1] * (1.0 + t5 / (b1 + d))
        a2 = rs._dr[2] * (1.0 + t5 / (b2 + d))
        one = 1.0 / (a0 + a1 + a2)
        p0, p1, p2 = rs.polynomials(*u)
        return a0 * one * p0 + a1 * one * p1 + a2 * one * p2
    new._e2_stable_tangent = False if delta is not None else getattr(prev, "_e2_stable_tangent", False)
    new._e31_sweno = delta
    rs.reconstruct_xi = new
    jax.clear_caches()
    S6 = Z.S6
    f_aft = S6.sync(cx.ops._f(u0))
    f_fresh = S6.sync(jax.jit(RC.f)(u0))
    j_aft = S6.sync(cx.ops._jC(u0, f_aft))
    nr = float(jnp.sqrt(jnp.sum(f_ref * f_ref)))
    nrm = S6.Norm(u0)
    info = {"arm": "sweno", "k": k, "delta_w": delta,
            "formula": "tau5 = sqrt((b0-b2)^2 + delta^2), alpha_k = d_k (1 + tau5/(b_k + delta)), omega = alpha/sum"
            if delta is not None else "stock (installed, off)",
            "ops_f_retraced_equals_fresh_jit_bitwise": bool(np_.array_equal(np_.asarray(f_aft), np_.asarray(f_fresh))),
            "f_u0_rel_change_vs_stock": float(jnp.sqrt(jnp.sum((f_aft - f_ref) ** 2))) / nr,
            "f_u0_change_scheme_norm": float(nrm(f_aft - f_ref)),
            "f_u0_change_times_h_rk3_scheme_norm": float(nrm(f_aft - f_ref)) * float(cx.S.h_rk3),
            "f_u0_bitwise_equal_stock": bool(np_.array_equal(np_.asarray(f_aft), np_.asarray(f_ref))),
            "tangent_finite": bool(Z.F.finite(j_aft))}
    assert info["ops_f_retraced_equals_fresh_jit_bitwise"], ("WRES +sweno: ops._f was not retraced", info)
    if delta is None:
        assert info["f_u0_bitwise_equal_stock"], ("WRES +sweno installed-off changed f", info)
    del f_ref, f_aft, f_fresh, j_aft
    return info


# ---------------------------------------------------------------- E36 instruments (every cell)
INSTR = {"on": False, "fns": None, "capw": None, "iter": [], "prev_masks": None, "prev_om": None, "prev_bs": None,
         "prev_hc": None, "t": 0.0}
CAPW = {"on": False, "list": [], "bs": [], "hc": [], "hc_err": None}


def _install_hllc_capture(cx):
    """HLLC selection hook (E36 1b instrument).  S_L, S_R, S* are found by the call's real structure: the s_star
    callable is unwrapped (inspect.unwrap follows functools.wraps of the 1b freeze wrappers) and every call is bound
    to ITS signature (inspect.Signature.bind); S_L / S_R are the bound arguments named S_L / S_R (stock
    compute_sstar(u_L, u_R, p_L, p_R, rho_L, rho_R, S_L, S_R)), else the last two positional arguments (the
    wave-speed estimates come last in every stock JAX-Fluids s_star).  Returns the info dict; raises only at install
    (caught by the caller -> 'instrument unavailable').  At trace time a capture problem is recorded, not raised."""
    import inspect
    jnp = Z.jnp
    rsol = cx.ops.RC.ss.convective_flux_solver.riemann_solver
    info = {"riemann_solver": type(rsol).__name__, "hllc_selection": False}
    sst0 = getattr(rsol, "s_star", None)
    if sst0 is None or not callable(sst0):
        info["hllc_unavailable"] = "instrument unavailable: %s has no s_star" % type(rsol).__name__
        return info
    sig = inspect.signature(inspect.unwrap(sst0))
    names = list(sig.parameters)
    info["s_star_params"] = names

    def speeds(a, k):
        try:
            ba = sig.bind(*a, **k).arguments
            if "S_L" in ba and "S_R" in ba:
                return ba["S_L"], ba["S_R"]
        except TypeError:
            pass
        pos = list(a)
        return (pos[-2], pos[-1]) if len(pos) >= 2 else (None, None)

    def sst_cap(*a, **k):
        out = sst0(*a, **k)
        if CAPW["on"]:
            sl, sr = speeds(a, k)
            if sl is None or getattr(sl, "shape", None) != getattr(out, "shape", None):
                CAPW["hc_err"] = "S_L / S_R not found in the s_star call"
            else:
                code = jnp.where(out > 0, jnp.where(sl >= 0, 0, 1), jnp.where(out < 0, jnp.where(sr <= 0, 3, 2), 4))
                CAPW["hc"].append(code.astype(jnp.int8))
        return out
    import functools
    rsol.s_star = functools.wraps(sst0)(sst_cap)
    info["hllc_selection"] = True
    return info


def install_instruments36(cx, hllc=False):
    """E36 section 2.3, per true residual (every Newton iterate): the positivity-limiter mask summary (faces limited,
    newly limited, released vs the previous iterate; E27 o1_frozen capture, limiter itself unchanged) and, on WENO5-Z
    cells, the number of reconstruction outputs whose WENO5-Z weights moved by max_k |d omega_k| > 0.1 between
    consecutive iterates (weights recomputed from the stencil's own inputs by the WENO5-Z formula of the live
    instance: beta_k, tau = |beta_0 - beta_2|, alpha_k = d_k (1 + tau/(beta_k + eps)), omega = alpha / sum alpha).
    Batch 1b additions (ORDERS 17:50; on every +e36 cell of the four WENO cases, base arm included, like for like):
    max and mean over reconstruction outputs of max_k |d omega_k| between iterates; the count of outputs whose
    sign(beta_0 - beta_2) changed; with hllc=True the count of faces whose HLLC branch changed (branch = 0 F_L
    (S_L >= 0), 1 F*_L, 2 F*_R, 3 F_R (S_R <= 0), 4 S* = 0) and the branch histogram.  The capture wrappers are
    transparent (flags off) in every traced f / tangent of the step.
    Diagnostic f calls are separate, timed apart (t_diag, excluded from the step wall), and not in n_f."""
    import o1_frozen as FR
    jax, jnp = Z.jax, Z.jnp
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = Z.jnp
    fns = FR.install(cx.ops.RC, Z.L.make_counted)
    INSTR["fns"] = fns
    rs = cx.ops.RC.ss.convective_flux_solver.reconstruction_stencil
    weno = type(rs).__name__ == "WENO5Z" or getattr(rs.reconstruct_xi, "_e2_stable_tangent", False)
    out_info = {"limiter_masks": True, "weno_weights": False, "hllc_selection": False}
    if weno:
        prev = rs.reconstruct_xi
        dr, eps = rs._dr, rs.eps

        def cap_new(buffer, axis, j, dx=None, **kw):
            y = prev(buffer, axis, j, dx=dx, **kw)
            if CAPW["on"]:
                us = [buffer[sl] for sl in rs.s_[j][axis]]
                om, bd = weno_weights(*us, dr=dr, eps=eps, delta=SWENO["delta"] if SWENO["on"] else None)
                CAPW["list"].append(jnp.stack(om))
                CAPW["bs"].append(jnp.sign(bd).astype(jnp.int8))
            return y
        cap_new._e2_stable_tangent = getattr(prev, "_e2_stable_tangent", False)
        cap_new._e36_frozen_weights = getattr(prev, "_e36_frozen_weights", False)
        rs.reconstruct_xi = cap_new
        out_info["weno_weights"] = True
    if hllc:                                          # FAIL-SOFT: a missing hook is recorded, never raised
        try:
            out_info.update(_install_hllc_capture(cx))
        except Exception as ex:                       # noqa: BLE001
            out_info["hllc_selection"] = False
            out_info["hllc_unavailable"] = "instrument unavailable: %s: %s" % (type(ex).__name__, str(ex)[:200])
    if out_info["weno_weights"] or out_info["hllc_selection"]:
        RC = cx.ops.RC

        def g(u):
            CAPW.update(on=True, list=[], bs=[], hc=[], hc_err=None)
            try:
                out = RC.f(u)
                res = (tuple(CAPW["list"]), tuple(CAPW["bs"]), tuple(CAPW["hc"]))
            finally:
                CAPW["on"] = False
            return out, res
        INSTR["capw"] = jax.jit(g)
    base_geval = F.R.StepR.geval_cat

    def geval_cat(self, u, Fv):
        out = base_geval(self, u, Fv)
        if INSTR["on"]:
            t1 = time.perf_counter()
            try:
                rec = {"k": len(INSTR["iter"])}
                _, cnt, masks = fns["cap"](u)
                rec["lim_count"] = [float(x) for x in jnp.asarray(cnt)]
                pm = INSTR["prev_masks"]
                if pm is not None:
                    new = rel = 0
                    for key, m in masks.items():
                        a = jnp.asarray(m).astype(jnp.int8)
                        b = jnp.asarray(pm[key]).astype(jnp.int8)
                        new += int(jnp.sum((a == 1) & (b == 0)))
                        rel += int(jnp.sum((a == 0) & (b == 1)))
                    rec["lim_new"], rec["lim_released"] = new, rel
                INSTR["prev_masks"] = masks
                if INSTR["capw"] is not None:
                  try:
                    _, (oms, bss, hcs) = INSTR["capw"](u)
                    po, pb, ph = INSTR["prev_om"], INSTR["prev_bs"], INSTR["prev_hc"]
                    if po is not None and oms:
                        mv = [jnp.max(jnp.abs(a - b), axis=0) for a, b in zip(oms, po)]
                        rec["weno_moves_gt_0p1"] = int(sum(int(jnp.sum(m > 0.1)) for m in mv))
                        rec["w_dmax"] = float(max(float(jnp.max(m)) for m in mv))
                        rec["w_dmean"] = float(sum(float(jnp.sum(m)) for m in mv) / max(1, sum(int(m.size) for m in mv)))
                    if pb is not None and bss:
                        rec["beta02_sign_flips"] = int(sum(int(jnp.sum(a != b)) for a, b in zip(bss, pb)))
                    if ph is not None and hcs:
                        rec["hllc_branch_changes"] = int(sum(int(jnp.sum(a != b)) for a, b in zip(hcs, ph)))
                    if hcs:
                        rec["hllc_branch_hist"] = [int(sum(int(jnp.sum(h == c)) for h in hcs)) for c in range(5)]
                    INSTR["prev_om"] = oms or None
                    INSTR["prev_bs"] = bss or None
                    INSTR["prev_hc"] = hcs or None
                    if CAPW.get("hc_err"):
                        rec["hllc_unavailable"] = "instrument unavailable: " + CAPW["hc_err"]
                  except Exception as ex:                 # noqa: BLE001  fail-soft: never raise inside a production cell
                    rec["instrument_unavailable"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
                INSTR["iter"].append(rec)
                self.t_diag = getattr(self, "t_diag", 0.0) + time.perf_counter() - t1
            except Exception as ex:               # noqa: BLE001  fail-soft: an instrument never fails a cell
                INSTR["iter"].append({"k": len(INSTR["iter"]), "instrument_unavailable": "%s: %s" % (
                    type(ex).__name__, str(ex)[:200])})
                self.t_diag = getattr(self, "t_diag", 0.0) + time.perf_counter() - t1
        return out
    F.R.StepR.geval_cat = geval_cat
    return out_info


def instr_reset():
    INSTR.update(iter=[], prev_masks=None, prev_om=None, prev_bs=None, prev_hc=None)


def instr_collect(rec):
    it = list(INSTR["iter"])
    rec["instr_per_iterate"] = it
    hw = INSTR["capw"] is not None and any("w_dmax" in x for x in it)
    hh = any("hllc_branch_hist" in x for x in it)
    g0 = rec.get("G0")
    gs = list(rec.get("G_norms_true") or [])
    rec["instr"] = {"iterates": len(it),
                    "lim_flips_total": sum(int(x.get("lim_new", 0)) + int(x.get("lim_released", 0)) for x in it),
                    "lim_flips_last": (int(it[-1].get("lim_new", 0)) + int(it[-1].get("lim_released", 0))) if it else None,
                    "weno_moves_total": sum(int(x.get("weno_moves_gt_0p1", 0)) for x in it)
                    if INSTR["capw"] is not None else None,
                    "weno_moves_last": int(it[-1].get("weno_moves_gt_0p1", 0)) if (it and INSTR["capw"] is not None)
                    else None,
                    "faces_limited_last": it[-1].get("lim_count") if it else None,
                    # batch 1b (ORDERS 17:50), per pass = iterate k against iterate k - 1, k >= 1
                    "lim_flips_per_pass": [int(x.get("lim_new", 0)) + int(x.get("lim_released", 0)) for x in it[1:]],
                    "weno_moves_per_pass": [x.get("weno_moves_gt_0p1") for x in it[1:]] if hw else None,
                    "w_dmax_per_pass": [x.get("w_dmax") for x in it[1:]] if hw else None,
                    "w_dmean_per_pass": [x.get("w_dmean") for x in it[1:]] if hw else None,
                    "beta02_sign_flips_per_pass": [x.get("beta02_sign_flips") for x in it[1:]] if hw else None,
                    "hllc_branch_changes_per_pass": [x.get("hllc_branch_changes") for x in it[1:]] if hh else None,
                    "pass_history_G": gs,
                    "pass_history_G_over_G0": [(x / g0) if (x is not None and g0) else None for x in gs],
                    "chord_tangent": ("frozen weights + HLLC selection" if FW["hllc"] else "frozen weights")
                    if FW["on"] else "exact"}


def e36_accounting(row, fam, unit):
    """E36 section 3, the four cost columns: true f; true tangents; true wall (+ t_tan / t_f); FD-equivalent f by the
    family's Table-1 law on the run's own n_p, n_K; FD-equivalent wall = W_true - n_tan t_tan + (f_eq - f_true) t_f."""
    st = row.get("start") or {}
    ss = row.get("steps") or []
    rs = st.get("ramp_steps") or []
    if row.get("kind") == "ONE" or row.get("step"):
        ss = [row["step"]] if row.get("step") else ss
    first_j = ss[0]["j"] if ss else None
    f_true = int(st.get("f_start") or 0) + sum(int(x.get("n_f") or 0) for x in ss)
    t_true = int(E36.get("start_tan") or 0) + sum(int(x.get("n_tan") or 0) for x in rs) + \
        sum(int(x.get("n_tan") or 0) for x in ss)
    f_true_ramp = sum(int(x.get("n_f") or 0) for x in rs)
    f_eq = (2 if st.get("f_calls_ts1_hist") else 0) + sum(fd_equiv(x, fam, True, False) for x in rs) + \
        sum(fd_equiv(x, fam, False, x.get("j") == first_j) for x in ss)
    w_true = float(st.get("wall_start_s") or 0.0) + sum(float(x.get("wall_s") or 0.0) for x in ss)
    tt, tf = (unit or {}).get("t_jvp_median_s"), (unit or {}).get("t_f_median_s")
    w_eq = (w_true - t_true * tt + (f_eq - f_true) * tf) if (tt is not None and tf is not None) else None
    out = {"true_f": f_true, "true_tangents": t_true, "true_wall_s": w_true,
           "t_tan_over_t_f": (unit or {}).get("jvp_over_f"), "fd_equiv_f": f_eq, "fd_equiv_wall_s": w_eq,
           "note": "f_true includes the ramp's f (in f_start); f_eq: ts1 history 2 f + the family law per ramp step "
                   "(delta 0) and per step (delta 1 on H after the first regular step)",
           "f_true_ramp": f_true_ramp}
    one = start_one_steps(st)
    if one:                                           # ADDITIVE (fields above unchanged): the one-step starters' own
        out["start_one_step_steps"] = {                # steps are not in ramp_steps, so true_tangents / fd_equiv_f
            "n_steps": len(one),                       # above omit them; these are their columns, to be added
            "true_f": sum(int(x.get("n_f") or 0) for x in one),
            "true_tangents": sum(int(x.get("n_tan") or 0) for x in one),
            "fd_equiv_f": sum(fd_equiv(x, fam, True, False) for x in one),
            "note": "Hermite / two-half-step / ts2-trial step records of the start (their f are in f_start); history "
                    "products (f0, J f0) not included"}
    return out


def start_one_steps(st):
    """The start's one-step records outside ramp_steps: +herm2 half-steps, +hermite step at dt, ts2's trial step."""
    if st.get("herm2_steps"):
        return list(st["herm2_steps"])
    return [x for x in (st.get("hermite_step"), st.get("trial_step")) if x]


def g6(x):
    return "%.6g" % x if isinstance(x, (int, float)) else str(x)


def ramp_start(S, cx, case, u0, dt, M, eid, hermite_first=False):
    """Spec 4.2 (logic of c1_gate.ramp_start): returns (hist, mem, start, u_end or None)."""
    S6, X = Z.S6, Z.X
    fam = S["fam"]
    K, sizes = ramp_sizes(M, dt)
    S6.sync(cx.start_hist(u0, u0)["Jfn"])            # warm-up of the history kernels (as the weekend cells), discarded
    t1 = time.perf_counter()
    hist, nf, td = taylor_hist(cx, u0, sizes[0])
    S6.sync(hist["Jfn"])
    w0 = time.perf_counter() - t1
    f0 = hist["fn"]
    start = {"starter": "ramp (spec 4.2)", "ramp_predictor": RAMP_PREDICTOR["mode"], "ramp_K": K, "ramp_sizes_over_unit": [x / cx.S.h_rk3 for x in sizes],
             "h_ramp": H_RAMP, "f_calls_ts1_hist": nf, "wall_ts1_hist_s": w0, "taylor_diag": td,
             "f_calls_rk3": 0, "ramp_steps": [], "ramp_warm_s": 0.0}
    mem = X.init_mem(S["vcfg"]["items"], hist)
    u = fu = q = None
    t_cum = 0.0
    for k, sk in enumerate(sizes):
        if k > 0:
            hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu, "Jfn": q}
            mem = X.init_mem(S["vcfg"]["items"], hist)
            if sk != sizes[k - 1]:
                mem, _, rr = size_change_reset(eid, "ramp step %d" % (k + 1), sizes[k - 1], sk, q,
                                               S["vcfg"]["items"], cx.S.h_rk3)
                start.setdefault("resets", []).append(rr)
        nodes = [t_cum - sk, t_cum] if k > 0 else [-sk, 0.0]       # history nodes of this step (ts1 node at k = 0)
        assert abs((nodes[1] - nodes[0]) - sk) <= 1e-12 * dt and (k == 0 or abs(nodes[0]) <= 1e-12 * dt), nodes
        if k == 0 and hermite_first:                     # Hermite fallback: first ramp step by the Hermite form
            (u, fu, q, info, mo, rec, st), _rr, nfh, _hh = hermite_step(S, cx, u0, sk, M, eid, "ramp_00_hermite")
            start["f_calls_ts1_hist"] = start["f_calls_ts1_hist"] + nfh   # ts1 history built before the loop + Hermite's
            rec = dict(rec)
        else:
            RAMPSTEP["on"] = True
            try:
                start["ramp_warm_s"] += warm(S, cx, hist, sk, mem)
                u, fu, q, info, mo, rec, st = run_one_step(S, cx, hist, sk, mem, [], 1, M)
            finally:
                RAMPSTEP["on"] = False
        S6.sync(u)
        post_step(S, st, rec, fam, ramp=True)
        rec["finite"] = Z.F.finite(u) and info["status"] != "nonfinite"
        if not rec["finite"]:
            rec["failed"], rec["fail_reason"] = True, rec.get("fail_reason") or "non-finite iterate"
        t_cum += sk
        rs = {kk: rec.get(kk) for kk in KEEP_RAMP}
        if FWR["on"]:                                    # WRES: additive keys, only on +fwr cells
            rs["fwr"], rs["fwr_f_extra_eq"] = rec.get("fwr"), rec.get("fwr_f_extra_eq")
        if EMB["on"]:                                    # X4 +embest: additive key
            rs["embest"] = rec.get("embest")
        rs["size_over_unit"] = sk / cx.S.h_rk3
        rs["hist_nodes_over_unit"] = [x / cx.S.h_rk3 for x in nodes]
        rs["e_est_formula"] = "step-1 fallback (nodes t_n+1 x2, t_n x2, t_n - h: uniform h)"
        rs["t_over_unit_end"] = t_cum / cx.S.h_rk3
        start["ramp_steps"].append(rs)
        write_step(eid, "ramp_%02d" % k, rs)
        log("%s ramp %d/%d size %.4g u: %s passes=%s inner=%s n_f=%s law=%s fail=%s" % (
            eid, k + 1, len(sizes), sk / cx.S.h_rk3, rec["stop_fired"], rec["passes"], rec["inner_its_per_pass"],
            rec["n_f"], rec["f_law"]["ok"], rec["failed"]))
        del st, info, mo
        gc.collect()
        if rec.get("failed"):
            start["failed_at_ramp_step"] = k + 1
            break
    start["f_calls_ramp_steps"] = sum(int(r.get("n_f") or 0) for r in start["ramp_steps"])
    start["f_start"] = start["f_calls_ts1_hist"] + start["f_calls_ramp_steps"]
    start["wall_ramp_steps_s"] = sum(float(r.get("wall_s") or 0.0) for r in start["ramp_steps"])
    start["wall_start_s"] = start["wall_ts1_hist_s"] + start["wall_ramp_steps_s"]
    if start.get("failed_at_ramp_step"):
        return None, None, start, None
    start["err"] = err_at(case, M, u)
    hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu, "Jfn": q}
    mem, _, rr = size_change_reset(eid, "switch to dt", sizes[-1], dt, q, S["vcfg"]["items"], cx.S.h_rk3)
    assert mem == {} or len(mem["q"]) == 1
    start.setdefault("resets", []).append(rr)
    return hist, mem, start, u


def ts1_start(S, cx, u0, dt):
    """IDCHK only (runner validation against the weekend C1_pf_ts1 cells; NOT Table 1): c1_gate.make_start."""
    S6, X = Z.S6, Z.X
    S6.sync(cx.start_hist(u0, u0)["Jfn"])
    t1 = time.perf_counter()
    hist, nf, td = taylor_hist(cx, u0, dt)
    S6.sync(hist["Jfn"])
    w = time.perf_counter() - t1
    start = {"starter": "ts1 (IDCHK diagnostic, not Table 1)", "f_calls_ts1_hist": nf, "wall_ts1_hist_s": w,
             "taylor_diag": td, "f_calls_rk3": 0, "f_start": nf, "wall_start_s": w, "ramp_steps": []}
    return hist, X.init_mem(S["vcfg"]["items"], hist), start


def oracle_start(S, cx, case, u0, M):
    """Stage-1 comparator (spec 5.2; ruling 5 of spec/E31_rulings.md): exact history from the saved reference states
    at t0 and t0 + dt: u(t0), u(t0 + dt), their f and the slope quotient at t0 + dt (zero cost: listed, not charged);
    the march continues at dt from t0 + dt (j = 2).  Returns (hist, mem, start, u1) or (None, None, start, None)."""
    S6, X = Z.S6, Z.X
    start = {"starter": "oracle (reference states at t0 and t0 + dt)", "f_calls_rk3": 0, "f_start": 0,
             "wall_start_s": 0.0, "ramp_steps": [], "f_calls_ts1_hist": 0}
    u1 = load_ref(case, M, u0.shape)
    p0 = ref_path(case, 0)
    if u1 is None:
        start["missing_ref_units"] = [M]
        return None, None, start, None
    if p0 is not None:                                     # the reference's own t0 state must be u0 (bitwise)
        a = Z.np.load(p0)
        start["ref_t0_equals_u0_bitwise"] = bool(a.tobytes() == Z.np.asarray(u0).tobytes())
        assert start["ref_t0_equals_u0_bitwise"], "reference state at t0 differs from the case's u0"
    t1 = time.perf_counter()
    f0 = S6.sync(cx.ops._f(u0))
    f1 = S6.sync(cx.ops._f(u1))
    q1 = S6.sync(cx.jf(u1, f1))
    start["oracle_setup"] = {"f_calls": 3, "wall_s": time.perf_counter() - t1,
                             "what": "f(u0), f(u(t0+dt)), Jf(u(t0+dt)): oracle, not charged"}
    start["err"] = 0.0
    hist = {"un1": u0, "fn1": f0, "un": u1, "fn": f1, "Jfn": q1}
    return hist, X.init_mem(S["vcfg"]["items"], {"Jfn": q1}), start, u1


def march(cx, case, M, nint, eid, mode, starter="ramp", save_c=()):
    S6 = Z.S6
    S = step_setup(cx, case)
    fam = S["fam"]
    h, u0 = cx.S.h_rk3, cx.S.u
    assert u0.dtype == Z.jnp.float64
    dt = M * h
    smax = make_smax(cx)
    dxm = min(float(x) for x in cx.ops.sc.dx)
    s0 = float(smax(u0))
    row = {"M": M, "dt": dt, "n_intervals": nint, "window_units": nint * M, "t_end": cx.S.t + nint * dt,
           "table1": S["table1"], "arm": S["arm"], "conf": {k: (list(v) if isinstance(v, tuple) else v)
                                                              for k, v in S["conf"].items()}, "cfg": S["cfg"],
           "acoustic_cfl_u0": s0 * dt / dxm, "smax_u0": s0}
    if starter == "ramp":
        hist, mem, start, u_r = ramp_start(S, cx, case, u0, dt, M, eid)
        j0 = 2
    elif starter == "oracle":
        hist, mem, start, u_r = oracle_start(S, cx, case, u0, M)
        j0 = 2
    elif starter == "hermite":
        hist, mem, start, u_r = hermite_start(S, cx, case, u0, dt, M, eid)
        j0 = 2
    elif starter == "herm2":
        hist, mem, start, u_r = herm2_start(S, cx, case, u0, dt, M, eid)
        j0 = 2
    elif starter == "hems":
        hist, mem, start, u_r = hems_start(S, cx, case, u0, dt, M, eid)
        j0 = 2
    elif starter == "ts2":
        hist, mem, start = ts2_start(S, cx, case, u0, dt, M, eid)
        u_r = None
        j0 = 1
    else:
        hist, mem, start = ts1_start(S, cx, u0, dt)
        u_r = None
        j0 = 1
    row["start"] = start
    steps, status = [], "ok"
    last_valid = {"j": 0, "c": 0, "t": cx.S.t, "err": 0.0, "what": "u0"}
    smax_max = s0
    if hist is None and starter == "oracle":
        status = "not_run:oracle_states_missing"
    elif hist is None:
        status = "failed_start"
        rs = start["ramp_steps"]
        if len(rs) > 1:
            last_valid = {"j": "ramp step %d" % (len(rs) - 1), "t_over_unit": rs[-2]["t_over_unit_end"], "err": None,
                          "what": "last accepted ramp step"}
    else:
        if u_r is not None:
            last_valid = {"j": 1, "c": M, "t": cx.S.t + dt, "err": start.get("err"), "what": "end of the start interval"}
            smax_max = max(smax_max, float(smax(u_r)))
        row["warmup_s"] = warm(S, cx, hist, dt, mem)
        e_hist = []
        for j in range(j0, nint + 1):
            nodes = [(j - 3) * M, (j - 2) * M, (j - 1) * M] if hist.get("un2") is not None else [(j - 2) * M, (j - 1) * M]
            u, fu, q, info, mo, rec, st = run_one_step(S, cx, hist, dt, mem, e_hist, j, M)
            post_step(S, st, rec, fam)
            rec["hist_nodes_over_unit"] = nodes                  # spacing M everywhere: e_est formula exact (4.2a (i))
            rec["e_est_formula"] = ("uniform 4-difference (nodes t_n+1 x2, t_n, t_n-1, t_n-2)" if len(nodes) == 3
                                    else "step-1 fallback (nodes t_n+1 x2, t_n x2, t_n-1)")
            fin = Z.F.finite(u) and info["status"] != "nonfinite"
            rec["finite"] = fin
            if not fin:
                rec["failed"], rec["fail_reason"] = True, rec.get("fail_reason") or "non-finite iterate"
            c = j * M
            if fin and not rec["failed"]:
                rec["phys"] = Z.F.phys3(u)
                sm = float(smax(u))
                rec["acoustic_cfl"] = sm * dt / dxm
                smax_max = max(smax_max, sm)
                rec["err"] = err_at(case, c, u)
                if j == nint or c in save_c or SAVE_ALL["on"]:
                    rec["state_saved"] = save_state(eid, c, u)
            write_step(eid, "step_%05d" % j, rec)
            steps.append(rec)
            log("%s j=%d %s passes=%d inner=%s n_f=%d law=%s G/G0=%.3g err=%s cg/M=%s wall=%.2fs fail=%s" % (
                eid, j, rec["stop_fired"], rec["passes"], rec["inner_its_per_pass"], rec["n_f"], rec["f_law"]["ok"],
                rec.get("G_final_over_G0") or float("nan"), rec.get("err"), rec.get("heat_cg_per_Minv"),
                rec["wall_s"], rec["failed"]))
            if rec["failed"]:
                status = "failed_step"
                if j - 1 >= 1:
                    last_valid["state_saved"] = save_state(eid, (j - 1) * M, hist["un"], "lastgood")
                break
            last_valid = {"j": j, "c": c, "t": cx.S.t + j * dt, "err": rec.get("err"), "what": "accepted step"}
            mem = mo
            if rec.get("e_raw_final") is not None and math.isfinite(rec["e_raw_final"]):
                e_hist = (e_hist + [float(rec["e_raw_final"])])[-3:]
            hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u, "fn": fu}
            if EMB["on"] or HPRED["on"]:                         # X4 +embest/+hpred: Ndot_n's J f_n = q (free)
                hist["Jfn_emb"] = q
            del st, q, info
            gc.collect()
    row["status"] = status
    row["steps"] = steps
    row["last_valid"] = last_valid
    row["acoustic_cfl_max"] = smax_max * dt / dxm
    return summarize(row, case, M, nint, j0, fam)


def summarize(row, case, M, nint, j0, fam):
    ss = row.get("steps") or []
    st = row.get("start") or {}
    rs = st.get("ramp_steps") or []
    nplan = nint - j0 + 1
    t = {"steps_planned": nplan, "steps_done": len(ss), "ramp_steps": len(rs),
         "f_start": int(st.get("f_start") or 0), "f_steps": sum(int(s.get("n_f") or 0) for s in ss),
         "wall_start_s": float(st.get("wall_start_s") or 0.0), "wall_steps_s": sum(float(s.get("wall_s") or 0.0)
                                                                                for s in ss),
         "passes": sum(int(s.get("passes") or 0) for s in ss),
         "inner_its": sum(sum(int(x or 0) for x in (s.get("inner_its_per_pass") or [])) for s in ss),
         "inner_cap_hits": sum(int(s.get("inner_cap_hits") or 0) for s in ss),
         "guard_refusals": sum(int(s.get("guard_refusals") or 0) for s in ss),
         "n_L_exact": sum(int(s.get("n_L") or 0) for s in ss), "n_L_frozen": sum(int(s.get("n_Lk") or 0) for s in ss),
         "heat_cg_its_r2": sum(int(s.get("heat_cg_its_r2") or 0) for s in ss),
         "n_Minv": sum(int(s.get("n_Minv") or 0) for s in ss)}
    t["deferred_passes"] = sum(deferred_of(s) or 0 for s in ss)
    t["deferred_passes_ramp"] = sum(deferred_of(s) or 0 for s in rs)
    t["deferred_per_step"] = [deferred_of(s) for s in ss]
    t["f_total"] = t["f_start"] + t["f_steps"]
    t["wall_total_s"] = t["wall_start_s"] + t["wall_steps_s"]
    t["heat_cg_per_Minv"] = t["heat_cg_its_r2"] / t["n_Minv"] if t["n_Minv"] else None
    assert t["f_total"] == t["f_start"] + t["f_steps"]
    cl = {}
    for s in ss:
        cl[s.get("stop_fired")] = cl.get(s.get("stop_fired"), 0) + 1
    t["clauses"] = cl
    t["clauses_ramp"] = {}
    for s in rs:
        t["clauses_ramp"][s.get("stop_fired")] = t["clauses_ramp"].get(s.get("stop_fired"), 0) + 1
    laws = [("ramp", i + 1, r.get("f_law") or {}) for i, r in enumerate(rs)] + [("step", s["j"], s["f_law"]) for s in ss]
    bad = [{"where": w, "j": j, **lw} for w, j, lw in laws if not lw.get("ok")]
    if st.get("herm2_steps"):                         # +herm2: the half-steps' f-count laws (additive key)
        hl = [(i, (x.get("f_law") or {})) for i, x in enumerate(st["herm2_steps"])]
        t["f_law_herm2_steps"] = {"checked": len(hl), "held": sum(1 for _, lw in hl if lw.get("ok")),
                                  "exceptions": [{"half_step": "ab"[i], **lw} for i, lw in hl if not lw.get("ok")],
                                  "f_start_check": (None if st.get("fallback_fired") else
                                                    t["f_start"] == int(st.get("f_hermite_hist") or 0)
                                                    + sum(int(x.get("n_f") or 0) for x in st["herm2_steps"]))}
    t["f_law"] = {"checked": len(laws), "held": len(laws) - len(bad), "exceptions": bad,
                  "f_start_check": (t["f_start"] == int(st.get("f_calls_ts1_hist") or 0)
                                    + sum(int(r.get("n_f") or 0) for r in rs))
                  if str(st.get("starter", "")).startswith("ramp") else None}
    row["errs"] = {}
    if st.get("err") is not None:
        row["errs"][str(mtok(M))] = st["err"]
    for s in ss:
        if s.get("err") is not None:
            row["errs"][str(mtok(s["j"] * M))] = s["err"]
    row["totals"] = t
    row["completed"] = (row.get("status") == "ok" and len(ss) == nplan and not any(s.get("failed") for s in ss))
    row["err_end"] = ss[-1].get("err") if (row["completed"] and ss) else None
    row["end_units"] = nint * M
    f = next((s for s in ss if s.get("failed")), None)
    row["failed_at_step"] = f["j"] if f else None
    row["fail_clause"] = (f.get("stop_fired") or f.get("fail_reason")) if f else (
        "ramp step %s: %s" % (st.get("failed_at_ramp_step"), rs[-1].get("stop_fired")) if st.get("failed_at_ramp_step")
        else None)
    row["item5_steps"] = [s["j"] for s in ss if s.get("item5_applied")]
    row["deferred_passes"] = t["deferred_passes"]
    return row


# ---------------------------------------------------------------- tight march (E14 arm T engine)
def tight_engine(cx, case):
    if F.E14_CODE not in sys.path:
        sys.path.append(F.E14_CODE)
    import e14_gpu as T14
    T14._imports()
    F.redirect()
    F.R.S8.S0Rule = F.rule_factory
    T14.ITEMS["cur"] = (1,)
    assert (T14.TIGHT_REL, T14.TIGHT_CAP) == (TIGHT_REL, TIGHT_CAP), (T14.TIGHT_REL, T14.TIGHT_CAP)
    return T14, T14.make_step_class()


def march_tight(cx, case, M, nint, eid):
    """Every step (ramp included) solved to |G| <= 1e-9 |G0| (cap 50; E14 TightRule: stops 'unreachable' after 8 passes
    without a 10 % gain of the best |G|, answer = smallest true |G|) -- o1_gate.run_tightmarch's engine with the ramp
    start instead of its RK3 start.  Walls include compilation (no warm-up): Table B uses errors only."""
    S6 = Z.S6
    fam = CASES31[case]["fam"]
    assert fam in ("S", "K"), "tight mode is for the S and K cases (spec 4.4 Table B)"
    conf = F.arm_conf(case, ARM[fam])
    cfg = Z.P.cfg(Z.P.NEW, tau_in=conf["tau_in"])
    T14, StepE14 = tight_engine(cx, case)
    h, u0 = cx.S.h_rk3, cx.S.u
    dt = M * h
    K, sizes = ramp_sizes(M, dt)
    hist, nf, td = taylor_hist(cx, u0, sizes[0])
    f0 = hist["fn"]
    row = {"M": M, "dt": dt, "n_intervals": nint, "window_units": nint * M, "ramp_K": K,
           "ramp_sizes_over_unit": [x / h for x in sizes], "tight": {"rel": T14.TIGHT_REL, "cap": T14.TIGHT_CAP,
                                                                  "stall": T14.TIGHT_STALL}, "tau_in": conf["tau_in"]}
    recs, status, u = [], "ok", None

    def one(hst, s, tag, j):
        t1 = time.perf_counter()
        T = StepE14(cx, hst, s, cfg, None).run_arm("T")
        r = {"tag": tag, "j": j, "size_over_unit": s / h, "stop": T.get("stop"), "best_pass": T.get("best_pass"),
             "reached_1e-9": T.get("reached_1e-9"), "G_final_true_over_G0": T.get("G_final_true_over_G0"),
             "cost": T.get("cost"), "wall_s": time.perf_counter() - t1}
        return T, r
    for k, sk in enumerate(sizes):
        if k > 0:
            hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu}
        T, r = one(hist, sk, "ramp_%02d" % k, 1)
        u, fu = T["u"], T["fu"]
        r["finite"] = bool(Z.F.finite(u))
        recs.append(r)
        write_step(eid, r["tag"], r)
        del T
        gc.collect()
        if not r["finite"]:
            status = "tight_nonfinite_ramp"
            break
    errs = {}
    if status == "ok":
        e = err_at(case, M, u)
        if e is not None:
            errs[mtok(M)] = e
        hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu}
        for j in range(2, nint + 1):
            T, r = one(hist, dt, "step_%05d" % j, j)
            ut = T["u"]
            r["finite"] = bool(Z.F.finite(ut))
            if r["finite"]:
                r["err"] = err_at(case, j * M, ut)
                if r["err"] is not None:
                    errs[mtok(j * M)] = r["err"]
                if j == nint:
                    r["state_saved"] = save_state(eid, j * M, ut)
            recs.append(r)
            write_step(eid, r["tag"], r)
            log("TIGHT %s j=%d %s best=%s G/G0=%.2e err=%s" % (eid, j, r["stop"], r["best_pass"],
                                                              r["G_final_true_over_G0"] or -1, r.get("err")))
            if not r["finite"]:
                status = "tight_nonfinite"
                break
            hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": ut,
                    "fn": T["fu"]}
            del T
            gc.collect()
    row.update(status=status, steps=recs, errs=errs, f_ts1_hist=nf, taylor_diag=td,
               completed=(status == "ok" and sum(1 for r in recs if r["tag"].startswith("step")) == nint - 1),
               n_not_reached=sum(1 for r in recs if not r.get("reached_1e-9")))
    row["err_end"] = errs.get(mtok(nint * M)) if row["completed"] else None
    row["deferred_passes"] = None          # tight mode: E14 TightRule, no stall2g (not applicable)
    return row


# ---------------------------------------------------------------- one-step error cell (spec 4.4 C3, J3)
def one_step(cx, case, M, eid, ts=TS_ONE):
    S6 = Z.S6
    S = step_setup(cx, case)
    h = cx.S.h_rk3
    dt = M * h
    need = [ts - M, ts, ts + M]
    row = {"M": M, "dt": dt, "t_s_units": ts, "table1": S["table1"], "needs_ref_units": need}

    def state(c):
        if abs(c) < 1e-12:
            return cx.S.u
        return load_ref(case, c, cx.S.u.shape)
    if need[0] < 0:
        row["status"] = "not_run:t_s - dt before t0"
        return row
    miss = [c for c in need if (abs(c) > 1e-12 and ref_path(case, c) is None)]
    if miss:
        row["status"] = "not_run:reference_states_missing"
        row["missing_units"] = miss
        return row
    un1, un = state(need[0]), state(need[1])
    t1 = time.perf_counter()
    fn1 = S6.sync(cx.ops._f(un1))
    fn = S6.sync(cx.ops._f(un))
    Jfn = S6.sync(cx.jf(un, fn))
    row["history_setup"] = {"f_calls": 3, "wall_s": time.perf_counter() - t1,
                            "what": "f(u(ts-dt)), f(u(ts)), Jf(u(ts)) from the saved reference states (oracle, zero "
                                    "start cost by J3; listed, not charged)"}
    hist = {"un1": un1, "fn1": fn1, "un": un, "fn": fn, "Jfn": Jfn}
    mem = Z.X.init_mem(S["vcfg"]["items"], {"Jfn": Jfn})
    row["warmup_s"] = warm(S, cx, hist, dt, mem)
    u, fu, q, info, mo, rec, st = run_one_step(S, cx, hist, dt, mem, [], 1, M)
    post_step(S, st, rec, S["fam"])
    rec["finite"] = Z.F.finite(u) and info["status"] != "nonfinite"
    if rec["finite"] and not rec["failed"]:
        rec["err_one_step"] = err_at(case, ts + M, u)
        rec["slope_fd_error"] = slope_fd_error(st, u, fu, SLOPE["arm"])
    row["step"] = rec
    row["err_one_step"] = rec.get("err_one_step")
    row["deferred_passes"] = rec.get("deferred_passes")
    row["status"] = "ok" if (rec["finite"] and not rec["failed"]) else "failed_step"
    row["completed"] = row["status"] == "ok"
    return row


# ---------------------------------------------------------------- entry
# E31 WINS (Sanaa rulings 19-26, 2026-10-14): the X1 cheap-win arms as entry options, composable (except the two E1
# factors), OFF by default; the default path never imports code/WINS/wins_arms.py.  +e1f03 / +e1f1: E1 acceptance
# factor 0.1 -> 0.3 / 1.0; +fftpc: FFT-preconditioned heat-factor COCG.  Implementation imported from X1
# code/x1_run.py install_variant (L011), installed after stall2g / ramp predictor / conv, before O.install_set.
WINS_ARMS = ("e1f03", "e1f1", "fftpc", "e1f001", "e1f0001")   # X3 item 4: + E1 factors 0.01 / 0.001
X3_ARMS = ("mgpc", "chebpc", "mgpcp", "pslog")   # X3 item 1 (X3_numerics_lane/code/item1_heatpc/x3_heatpc.py), OFF
# by default; +pslog = the production Jacobi arm with the per-step operator-count record only (X3 per-step logging)


def setup_process(case):
    fam = CASES31[case]["fam"]
    cs = Z.CASES[case]
    Z._imports(bool(cs.get("hot")))
    import jax
    assert DETFLAG in os.environ.get("XLA_FLAGS", "").split(), "deterministic flag lost"
    d0 = jax.devices()[0]
    if d0.platform != "gpu":
        return None
    GPU["kind"] = d0.device_kind
    import e6_state as ST
    ST.STATES.setdefault("SLABprm", {"source": "e4", "limiters": "on", "heater": False})
    CDX.register_e6(ST)                               # ('BLOBcm64t', 128) -> E31 pool; every other state unchanged
    DXA.register_e6(ST)                               # ('HOTCOND', 128) -> E31 pool; every other state unchanged
    DXA.patch_make_ctx(Z)                             # HOT_128 context (E26 sends every hot case to HOT_64)
    for k, v in (("RES", LRES), ("ENT", ENT), ("STEPS", os.path.join(LRES, "steps_e26")),
                 ("SLICES", os.path.join(LRES, "slices")), ("LOGS", LOGS), ("POOL", POOL),
                 ("REFDIR", os.path.join(POOL, "unused_refdir")), ("CKPT", os.path.join(POOL, "ckpt", LANE))):
        setattr(Z, k, v)
    Z.bind()
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, cs["fam"], band=False)
    assert GB.BAND["on"] is False, GB.BAND
    assert GB.GUARD["c"] == GUARD_C[fam] and GB.GUARD["theta_clause"] is False, GB.GUARD
    if cs.get("hot"):
        Z.X.CONF["heater"] = dict(Z.X.CONF["heater"], items=GD.e1_items("heater"), e10_variant="V135")
    return d0


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return 0
    kind, case, M, mode = parse(eid)
    if kind == "RHEM":                                # X4R rHEM2(E3) W-form: its own prelude + march (x4_re31)
        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))
        import x4_re31 as X4R
        return X4R.run_entry(sys.modules[__name__], eid)
    if kind == "RHEMP":                               # X4R2 rHEM2(E3) W-form, PRODUCTION FORM (ruling 35; x4_re31_v2)
        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))
        import x4_re31_v2 as X4R2
        return X4R2.run_entry(sys.modules[__name__], eid)
    if kind == "RHEMP3":                              # X4R2 v3: RHEMP numerics + every step attempt recorded (x4_re31_v3)
        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))
        import x4_re31_v3 as X4R3
        return X4R3.run_entry(sys.modules[__name__], eid)
    if kind == "TIGHT" or (kind == "SMOKE" and mode.startswith("tight")):
        write(eid, {"status": "not_run:superseded_by_conv",
                    "why": "ruling 8 (2026-10-12): the tight residual target 1e-9 |G0| is unreachable (FD-slope floor); "
                           "scheme-order cells use OURS|<case>|x<M>|base+conv (dconv rule, cap 50)"})
        return 0
    opts = eid.split("|")[3].split("+")[1:]
    wins = [o for o in opts if o in WINS_ARMS]           # WINS: split off before the option checks below
    if wins:
        sys.path.insert(0, os.path.join(HERE, "WINS"))
        import wins_arms as WINS
        wins, opts = WINS.split_opts(opts)            # canonical order; refuses +e1f03 with +e1f1
    x3 = [o for o in opts if o in X3_ARMS]           # X3 item 1: split off; module imported only when present
    if x3:
        sys.path.append(os.path.join(HERE, "..", "..", "X3_numerics_lane", "code", "item1_heatpc"))
        import x3_heatpc as X3
        x3, opts = X3.split_opts(opts, others=wins)   # +mgpc / +chebpc / +fftpc mutually exclusive
    REFMODE["legacy"] = kind in ("SMOKE", "IDCHK", "XDUMP", "XREPLAY")
    assert set(o for o in opts if sweno_k(o) is None) <= {
        "lim", "weno5z", "allst", "oracle", "ts1", "ts2", "hermite", "hermconv", "conv", "rampie", "perun", "jvp", "e36",
        "xtan", "xslope", "mech", "lin", "fw", "fwh", "herm2", "x3r", "hems", "embest", "embnd", "hpred", "psbdf2", "edeg3", "p9pc", "p9pc20", "wform", "lpred"} | set(SLOPE_ARMS) | set(FWR_ARMS), opts
    assert "lpred" not in opts or "hpred" in opts, ("+lpred = L at the Hermite predictor: needs +hpred", opts)
    E36["xtan"] = ("e36" in opts) or ("xtan" in opts)
    E36["xslope"] = ("e36" in opts) or ("xslope" in opts)
    E36["on"] = E36["xtan"] or E36["xslope"]
    E36["mech"] = "mech" in opts
    E36["lin"] = "lin" in opts                        # E36 1.3 confound arm: linear + exact products on slab / weak heater
    if E36["lin"]:                                    # ORDERS 17:50: also on the cloud and the blast (batch 1a-add)
        assert E36["on"] and "weno5z" not in opts and case in E36_WENO, ("E36 +lin arm", case, opts)
    elif E36["on"] and not E36["mech"]:               # E36 1.1: the reconstruction follows the case
        assert ("weno5z" in opts) == (case in E36_WENO), ("E36 reconstruction rule (section 1.1)", case, opts)
    assert not (E36["on"] and "jvp" in opts), opts
    FW["on"], FW["hllc"] = ("fw" in opts) or ("fwh" in opts), "fwh" in opts     # E36 batch 1b (ORDERS 17:50)
    if FW["on"]:
        assert E36["xtan"] and "weno5z" in opts and not ("fw" in opts and "fwh" in opts) and not E36["lin"],             ("E36 1b +fw / +fwh: needs the exact chord tangent (+e36 / +xtan) and +weno5z; one of the two", opts)
    fwa, swk = wres_opts(opts)                        # WRES residual arms (rulings R-a / R-b): one per cell
    FWR.update(on=fwa is not None, enabled=fwa is not None, src=FWR_ARMS[fwa][0] if fwa else None,
               fix=FWR_ARMS[fwa][1] if fwa else False, W=None, armed=False, step=None, pred_override=None)
    SWENO.update(on=False, delta=None, k=swk)
    if fwa is not None or swk is not None:
        assert E36["xtan"] and E36["xslope"] and "weno5z" in opts and not E36["lin"] and not FW["on"]             and "jvp" not in opts, ("WRES arms run on the exact base +weno5z+e36 only (not +lin / +fw / +fwh / +jvp)",
                                    opts)
    JVP["on"] = "jvp" in opts
    sl = [o for o in opts if o in SLOPE_ARMS]
    assert len(sl) <= 1, opts
    SLOPE["arm"] = sl[0] if sl else None
    assert "hermconv" not in opts or "hermite" in opts, opts
    HERM["conv"] = "hermconv" in opts
    if "rampie" in opts:                                  # v2.2 implicit-Euler ramp predictor for this entry
        RAMP_PREDICTOR["mode"] = "ie"
    st_opts = [o for o in ("oracle", "ts1", "ts2", "hermite", "herm2", "hems") if o in opts]
    assert len(st_opts) <= 1, opts                    # one change per cell
    starter = st_opts[0] if st_opts else "ramp"
    setname = "pe_run" if "perun" in opts else SET    # Stage 2: the weight denominator, one change
    if "x3r" in opts:                                 # X3 items 3+2b: constrained-Remez denominator, OFF by default
        sys.path.append(os.path.join(HERE, "..", "..", "X3_numerics_lane", "code", "item23_refit"))
        import x3r_switch as X3R
        setname = X3R.select(opts, setname, starter, sets_dir=O.SETS)
    EMB.update(on=False, ewom=None, info=None, mode=None)
    HPRED.update(on="hpred" in opts, psbdf2="psbdf2" in opts, info=None)
    assert not HPRED["psbdf2"] or case in HOT_CASES, ("+psbdf2 only on the hot bump (elsewhere SBDF2 is the default)",
                                                     case)
    if "x4s_switch" in sys.modules:                   # one entry per process in production; reset for safety
        sys.modules["x4s_switch"].HP["on"] = HPRED["on"]
    X4X.update(edeg3=None, p9=None, p9mod=None)
    if any(o in opts for o in ("hems", "embest", "embnd", "hpred", "psbdf2", "edeg3", "p9pc", "p9pc20")):      # X4 scheme lane switches: module imported only here
        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))
        import x4s_switch as X4S
        X4S.refuse(opts, kind, starter, setname)
        if "edeg3" in opts:                          # X4 +edeg3: the degree-3 denominator set (ONE change: the set)
            import x4s_deg3 as X4D
            setname = X4D.select(opts, setname, O.SETS)
            X4X["edeg3"] = dict(X4D.INFO)
        if "p9pc" in opts or "p9pc20" in opts:        # X4 P9: factored chord preconditioner (preconditioner only)
            import x4s_p9 as X4P
            X4X["p9"], X4X["p9mod"] = (20 if "p9pc20" in opts else 10), X4P
        HEMS["mod"] = EMB["mod"] = X4S
        if starter == "hems":
            HEMS["coef"], HEMS["info"] = X4S.load_hems(setname, O.SETS)
        if "embest" in opts or "embnd" in opts:      # rational form (+embest) or the free bound form (+embnd)
            EMB["ewom"], EMB["info"] = X4S.load_ewom(setname, O.SETS)
            EMB["mode"] = "rational" if "embest" in opts else "bound"
            EMB["info"] = dict(EMB["info"], mode=EMB["mode"])
            EMB["on"] = True
    if starter in ("hermite", "herm2"):              # +herm2: the same numerators, applied twice at dt/2
        HERM["coef"], HERM["set"] = hermite_coef(setname), setname
    SAVE_ALL["on"] = ("allst" in opts) or case in HOT_CASES
    RUN["recon"] = "WENO5Z" if "weno5z" in opts else "UPWIND5"
    if FW["on"]:                                      # batch 1b runs on the FAILING rungs of batch 1 only
        g = fw_gate(eid)
        if g is not None:
            write(eid, g)
            return 0
    if not claim(eid):
        print("== %s claimed by another live job" % eid)
        return 4
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return 0
    d0 = setup_process(case)
    if d0 is None:
        attempts_bump(eid, -1)
        print("== no GPU visible to JAX: nothing recorded", flush=True)
        return 3
    log("start %s (job %s, %s, %s) XLA_FLAGS=%r" % (eid, os.environ.get("SLURM_JOB_ID"),
                                                   os.environ.get("SLURM_JOB_PARTITION"), GPU["kind"],
                                                   os.environ.get("XLA_FLAGS")))
    try:
        cx = make_ctx31(case)
    except Exception as ex:
        import traceback
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                    "traceback": traceback.format_exc()[-3000:]})
        return 0
    O._capture()
    forbid_rk3(cx)
    fw_info = install_fw(cx) if FW["on"] else None    # before ANY tangent is traced (tangent_cost is the first)
    wres_info = None
    if fwa is not None or swk is not None:            # WRES: installed before any tangent is traced
        try:
            if fwa is not None:
                wres_info = install_fwr(cx)
                install_fwr_predictor()
                wres_info["arm_token"] = fwa
                wres_info["cost"] = fwr_cost(cx)
            else:
                wres_info = install_sweno(cx, swk)
                wres_info["arm_token"] = "sweno%d" % swk
        except Exception as ex:
            import traceback
            write(eid, {"status": "error:wres_install:%s" % type(ex).__name__, "error": str(ex)[:800],
                        "traceback": traceback.format_exc()[-3000:]})
            return 0
    tcost = tangent_cost(cx) if (JVP["on"] or E36["on"]) else None
    if fw_info is not None:
        fw_info["cost"] = tangent_cost_fn(cx, FW["jC"])
    E36["start_tan"] = 0
    if E36["on"]:
        E36["unit"] = tcost
        if E36["xslope"]:                             # start / history quotients J f by the tangent as well (no eps)
            def jf_tan(u, fu):                        # counted only inside the charged start (ts1 / Hermite)
                if E36.get("count_start"):
                    E36["start_tan"] += 1
                return cx.ops._jC(u, fu)
            cx.jf = jf_tan
        INSTR["on"] = True
        try:                                          # fail-soft: an instrument never fails a cell
            instr_info = install_instruments36(cx, hllc=(case in E36_WENO))
        except Exception as ex:                       # noqa: BLE001
            INSTR["on"] = False
            instr_info = {"instrument_unavailable": "%s: %s" % (type(ex).__name__, str(ex)[:300])}
    else:
        instr_info = None
    stall2g_install()
    install_ramp_predictor()
    if HPRED["on"]:                                   # X4 P10: outermost predictor wrapper (after the ramp predictor)
        HPRED["info"] = HEMS["mod"].install_hpred(sys.modules[__name__])
    if "conv" in opts:
        install_conv()
    wins_info = None
    if wins:                                          # WINS arms: before install_set (the X1 order)
        try:
            wins_info = WINS.install(sys.modules[__name__], wins)
        except Exception as ex:
            import traceback
            write(eid, {"status": "error:wins_install:%s" % type(ex).__name__, "error": str(ex)[:800],
                        "traceback": traceback.format_exc()[-3000:]})
            return 0
    x3_info = None
    if x3:                                            # X3 item 1: after WINS, before install_set (wraps make_mheat_r2)
        try:
            x3_info = X3.install(sys.modules[__name__], x3)
        except Exception as ex:
            import traceback
            write(eid, {"status": "error:x3_install:%s" % type(ex).__name__, "error": str(ex)[:800],
                        "traceback": traceback.format_exc()[-3000:]})
            return 0
    info = O.install_set(setname)
    x4e_info = None
    if "wform" in opts or "lpred" in opts:            # X4 E-form audit switches (x4s_eform.py), OFF by default
        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))
        import x4s_eform as X4E
        x4e_info = X4E.install(sys.modules[__name__], opts)
    hf = OG.heat_form_install()
    assert hf == "T", hf
    fam = CASES31[case]["fam"]
    hook = install_lim_hook(cx) if "lim" in opts else None
    t0 = time.perf_counter()
    nint = None if (kind == "ONE" or mode == "one") else n_intervals(case, M, kind, mode)
    save_c = set()
    if kind == "OURS" and mode == "ext" and CASES31[case]["K"]:
        nb = int(math.floor(CASES31[case]["K"] / M + 1e-9))
        save_c.add(nb * M)                                  # the base window end inside an extended run
    if kind == "OURS" or (kind == "SMOKE" and mode.startswith("n")):
        row = Z.guarded(march, cx, case, M, nint, eid, mode, starter, save_c)
    elif kind == "XDUMP":
        DUMP["dir"] = os.path.join(STATES, eid.replace("|", "__"), "dump")
        os.makedirs(DUMP["dir"], exist_ok=True)
        row = Z.guarded(march, cx, case, M, nint, eid, mode, starter, save_c)
        DUMP["dir"] = None
    elif kind == "XREPLAY":
        row = Z.guarded(replay, cx, case, M, eid)
    elif kind == "IDCHK":
        assert mode.startswith("ts1"), eid
        row = Z.guarded(march, cx, case, M, nint, eid, mode, "ts1", save_c)
    elif kind == "TIGHT" or (kind == "SMOKE" and mode.startswith("tight")):
        row = Z.guarded(march_tight, cx, case, M, nint, eid)
    elif kind == "ONE" or (kind == "SMOKE" and mode == "one"):
        row = Z.guarded(one_step, cx, case, M, eid)
    else:
        raise ValueError(eid)
    if row is None:
        attempts_bump(eid, -1)
        return 0
    row.update({k: v for k, v in common31(cx, case).items() if k not in row})
    row["kind"], row["mode"], row["entry_wall_s"] = kind, mode, time.perf_counter() - t0
    row["starter_opt"] = starter
    row["weight_set"] = setname
    if starter in ("oracle", "ts1", "ts2", "hermite", "herm2", "hems") or setname != SET:
        row["stage"] = "Stage 2" if setname != SET else "Stage 1"     # ruling 16: Stage 0 signed off, no provisional
    if JVP["on"]:
        row["products"] = "chord by the exact forward-mode tangent (spec 4.6(b)); slope FD"
        row["tangent_cost"] = tcost
    if E36["on"]:
        row["e36"] = {"switches": {"chord_tangent": E36["xtan"], "slope_tangent": E36["xslope"],
                                   "reconstruction": RUN["recon"]}, "mechanism_cell": E36["mech"],
                      "confound_arm_linear": E36["lin"],
                      "frozen_tangent": fw_info, "wres": wres_info,
                      "tangent_cost": tcost, "instruments": instr_info,
                      "accounting": e36_accounting(row, CASES31[case]["fam"], tcost)}
    if SLOPE["arm"] or kind == "ONE":
        row["slope_arm"] = SLOPE["arm"] or "base (one-sided 1e-7)"
    row["set_info"] = info
    row["heat_form"] = hf
    row["mheat_counts_process"] = O.mh_counts()
    row["guard"] = dict(GB.GUARD)
    row["band"] = {k: v for k, v in GB.BAND.items() if isinstance(v, (int, float, bool, str, type(None)))}
    row["stall2g_counts"] = dict(STALL)
    row["asserts"] = {"det_flag_set_before_jax_import": (not JAX_BEFORE) and DETFLAG in os.environ["XLA_FLAGS"],
                      "rk3_start_forbidden": True, "band_off": GB.BAND["on"] is False,
                      "start": (row.get("start") or {}).get("starter", "ramp" if kind in ("TIGHT", "SMOKE") else None),
                      "rk3_f_calls_in_start": (row.get("start") or {}).get("f_calls_rk3", 0)}
    assert row["asserts"]["rk3_f_calls_in_start"] == 0
    if wins_info is not None:
        row["wins"] = wins_info
    if x3_info is not None:
        row["x3"] = x3_info
    if x4e_info is not None:
        row["x4e"] = x4e_info
    if starter == "hems" or EMB["on"] or HPRED["on"] or HPRED["psbdf2"] or X4X["edeg3"] or X4X["p9"]:   # X4 (additive)
        row["x4s"] = {"hems": HEMS["info"] if starter == "hems" else None, "embest": EMB["info"],
                      "hpred": HPRED["info"], "psbdf2_hot": HPRED["psbdf2"], "edeg3": X4X["edeg3"],
                      "p9_inner_m": X4X["p9"]}
    row["recon_arm"] = RUN["recon"]
    row["live_stencil"] = cx.recon_info["flag"]
    row["hooks"] = {"lim": hook} if hook else {}
    write(eid, row)
    return 0


# ================================================================================================ laptop self-test
def herm2_machine_checks(FMl):
    """E31 v2.4 5.0 / 5.2 machine checks of +herm2 (two Hermite half-steps), jax-free, both denominators:
    (a) the numerators at x = 0 (W1 = W0 = 1/2, Wd = -1/12, Wd0 = 1/12) -- the half-steps use them unchanged;
    (b) exactness of the COMPOSITION through the production formulas (e8_formulas F8 / Lhs8 with the swapped numerators
        and the history slot h Ndot, exactly as hermite_weights installs them): u' = lam u + N(t) with u = t^J, J = 0..3,
        x = dt lam in {0, -1, -10, -100, -1000}; half-step a from the exact u(0), half-step b from the COMPUTED u_a with
        f_a = lam u_a + N(dt/2) and the slope J f_a = lam f_a + N'(dt/2) formed at u_a (the carried pair), to 1e-13;
    (c) one-interval amplification |g(z_L/2, z_N/2)|^2 <= 1 + 1e-12 on the spec 5.2 map z_L in {0} U -[1e-3, 2000],
        z_N on rays 90..180 deg, |z_N| in [0.01, 1000], with g(x, z) = [P + z W0 E + z (x + z) Wd0 E] /
        [E - z W1 E - z (x + z) Wd E] (one Hermite step on u' = (lam_L + lam_N) u, N = lam_N u, Ndot = lam_N u');
    (d) the local constant of the composition: 2 (1/2)^5 / 720 = 1/11520 against the regular step's 7/1440 (1/56)."""
    import numpy as _np
    W = FMl.W
    res = {}
    for setname in ("pe_pfloor", "pe_run"):
        cf = hermite_coef(setname)
        x0 = {k: float(cf[k][0]) for k in ("W1", "W0", "Wd", "Wd0")}
        assert abs(x0["W1"] - 0.5) < 1e-14 and abs(x0["W0"] - 0.5) < 1e-14 and abs(x0["Wd"] + 1 / 12) < 1e-14 \
            and abs(x0["Wd0"] - 1 / 12) < 1e-14, x0
        old = {k: getattr(W, k) for k in ("ECO", "PCO", "WNP1", "WN", "WNM1", "WD")}
        try:
            W.ECO, W.PCO = tuple(cf["E"]), tuple(cf["P"])
            W.WNP1, W.WD, W.WN, W.WNM1 = tuple(cf["W1"]), tuple(cf["Wd"]), tuple(cf["W0"]), tuple(cf["Wd0"])
            mx = 0.0
            for x in (0.0, -1.0, -10.0, -100.0, -1000.0):
                for J in range(4):
                    dt = 0.37
                    h = 0.5 * dt
                    lam = x / dt
                    L = (lambda v, lam=lam: lam * v)
                    u = lambda t, J=J: t ** J
                    du = lambda t, J=J: J * t ** (J - 1) if J else 0.0
                    d2u = lambda t, J=J: J * (J - 1) * t ** (J - 2) if J > 1 else 0.0
                    Nt = lambda t, lam=lam: du(t) - lam * u(t)              # the given forcing N(t)
                    dNt = lambda t, lam=lam: d2u(t) - lam * du(t)

                    def half(t0, un, lam=lam, L=L, Nt=Nt, dNt=dNt):
                        fn = lam * un + Nt(t0)                              # f at the step's start state
                        Jfn = lam * fn + dNt(t0)                            # its slope (d f / dt through un)
                        un1, fn1 = h * fn, h * Jfn                          # hermite_weights' history slot
                        Nn, Nn1 = fn - L(un), fn1 - L(un1)
                        F_ = FMl.F8(L, h, un, Nn, Nn1)
                        t1 = t0 + h
                        N1, Nd1 = Nt(t1), dNt(t1)                           # N(t) given: the step is affine in u1
                        c0 = FMl.Lhs8(L, h, 0.0, N1, Nd1)
                        e1 = FMl.Lhs8(L, h, 1.0, 0.0, 0.0)
                        return (F_ - c0) / e1
                    ua = half(0.0, u(0.0))
                    ub = half(h, ua)
                    mx = max(mx, abs(ub - u(dt)) / max(abs(u(dt)), 1.0), abs(ua - u(h)) / max(abs(u(h)), 1.0))
        finally:
            for k, v in old.items():
                setattr(W, k, v)
        assert mx <= 1e-13, (setname, mx)
        pe = lambda c, z: sum(float(a) * z ** i for i, a in enumerate(c))
        zl = _np.concatenate([[0.0], -_np.logspace(-3, _np.log10(2000.0), 81)])
        ang = _np.deg2rad(_np.linspace(90.0, 180.0, 19))
        rad = _np.logspace(-2, 3, 81)
        gmax, arg = 0.0, None
        for xl in zl:
            xh = 0.5 * xl
            Ex, Px = pe(cf["E"], xh), pe(cf["P"], xh)
            w1, w0, wd, wd0 = (pe(cf[k], xh) for k in ("W1", "W0", "Wd", "Wd0"))
            zn = 0.5 * (rad[:, None] * _np.exp(1j * ang[None, :]))
            g = (Px + zn * w0 + zn * (xh + zn) * wd0) / (Ex - zn * w1 - zn * (xh + zn) * wd)
            a = _np.abs(g) ** 2
            if a.max() > gmax:
                gmax = float(a.max())
                i = _np.unravel_index(int(_np.argmax(a)), a.shape)
                arg = {"z_L": float(xl), "|z_N|": float(rad[i[0]]), "deg": float(_np.rad2deg(ang[i[1]]))}
        assert gmax <= 1.0 + 1e-12, (setname, gmax, arg)
        res[setname] = {"x0_values": x0, "exact_cubic_composition_max_rel": mx,
                        "max_abs_g_squared_on_map": gmax, "at": arg}
    res["local_constant"] = {"two_half_steps": 2 * 0.5 ** 5 / 720.0, "regular_step": 7 / 1440.0,
                             "ratio": (2 * 0.5 ** 5 / 720.0) / (7 / 1440.0)}
    return res


def selftest():
    """Pure-python checks (no jax): ids / windows / ramp sizes; the f-count law on every weekend step record that
    the audit used (E27 C1_pf_tsr, C1_hb, C1_pf_ts1, GATE_TP, E30 OURS) as a check of f_law itself; stall2g vs
    c1_gate source (verbatim copy); Table 1 constants vs the spec."""
    out = {}
    # 1. ramp sizes against the weekend tsr cells (hot bump 200 / 500 / 1000 dt_cond)
    for M, want in ((200, [6.25, 6.25, 12.5, 25, 50, 100]), (500, None), (1000, None), (1, [0.5, 0.5]),
                    (8, [4, 4]), (9, [4.5, 4.5]), (17, [4.25, 4.25, 8.5]), (10, [5, 5])):
        K, s = ramp_sizes(M, float(M))
        assert K >= 1
        if want:
            assert all(abs(a - b) < 1e-12 for a, b in zip(s, want)) and len(s) == len(want), (M, s)
    E27R = os.path.join(EXP, "E27_order4_recovery", "results")
    for M in (200, 500, 1000):
        p = os.path.join(E27R, "C1_pf_tsr", "entries", "NEW__HOT_64__x%d__ii5g.json" % M)
        if os.path.exists(p):
            r = json.load(open(p))["row"]
            _, s = ramp_sizes(M, float(M))
            assert [round(x, 9) for x in s] == [round(x, 9) for x in r["start"]["ramp_sizes_over_unit"]], (M, s)
    out["ramp_sizes"] = "ok (incl. identical to C1_pf_tsr 200/500/1000)"
    # 2. windows
    assert n_intervals("H1_128", 3000, "OURS", "base") == 3 and n_intervals("H1_128", 2250, "OURS", "ext") == 6
    assert n_intervals("Q1a_128", 400, "OURS", "base") == 6 and n_intervals("HOT_64", 500, "OURS", "base") == 31
    assert n_intervals("TGVL_128", 200, "OURS", "ext") == 6 and n_intervals("B2_64", 5, "SMOKE", "n3") == 3
    assert n_intervals("TGVm_64", 10, "SMOKE", "tight3") == 3 and n_intervals("H1_128", 90, "IDCHK", "ts1n10") == 10
    assert parse("OURS|TGVL_128|x7p5|base")[2] == 7.5 and parse("ONE|HOT_64|x50|ts100")[2] == 50
    assert n_intervals("BLOBcm_128", 1, "OURS", "base") == 1762 and n_intervals("BLOBcm_128", 62, "OURS", "base") == 28
    assert Z.CASES["BLOBcm_128"]["t0"] == CDX.T0_128 and Z.CASES["BLOBcm_128"]["h"] == CDX.H_128
    assert n_intervals("KHr_128", 308, "OURS", "base") == 5 and n_intervals("H1_64", 653, "OURS", "ext") == 5
    assert n_intervals("HOT_128", 9800, "OURS", "base") == 31 and n_intervals("Q1a_64", 135, "OURS", "ext") == 7
    assert n_intervals("B2_128", 1, "OURS", "base") == 1715 and Z.CASES["HOT_128"]["h"] == Z.CASES["HOT_64"]["h"] / 4
    assert all(Z.CASES[c]["t0"] == DXA.RCASES[c]["t0"] and Z.CASES[c]["h"] == DXA.RCASES[c]["h"] for c in DXA.RCASES)
    assert "HOT_128" in HOT_CASES and "B2_128" in E36_WENO and "KHr_128" not in WENO_CASES
    out["windows"] = "ok"
    # 3. f-law on the weekend records (the function is the spec's; the records are the audit's)
    tally = {}
    for sub, fam_of in (("E27_order4_recovery/results/C1_pf_tsr/entries", lambda c: "H"),
                        ("E27_order4_recovery/results/C1_hb/entries", lambda c: "H"),
                        ("E27_order4_recovery/results/C1_pf_ts1/entries", lambda c: "H"),
                        ("E27_order4_recovery/results/GATE_TP/entries", lambda c: "H" if c in ("H1_128", "Q1a_128",
                                                                                               "HOT_64") else "S"),
                        ("E30_case_breadth/results/OURS/entries", lambda c: CASES31.get(c, {}).get("fam", "S"))):
        d = os.path.join(EXP, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"):
                continue
            r = json.load(open(os.path.join(d, fn)))["row"]
            case = r.get("case")
            if not case or not r.get("steps"):
                continue
            fam = fam_of(case)
            if fam == "K" or (sub.startswith("E30") and str(r.get("arm")) == "b"):
                fam = "K"
            for s in r["steps"]:
                if s.get("n_f") is None:
                    continue
                lw = f_law(s, fam)
                k = "held" if lw["ok"] else ("failed-step exception" if s.get("failed") else "VIOLATION")
                tally[k] = tally.get(k, 0) + 1
                if k == "VIOLATION":
                    tally.setdefault("violations", []).append((sub.split("/")[-2], fn, s.get("j"), lw))
            for s in (r.get("start") or {}).get("ramp_steps") or []:
                if s.get("n_f") is None:
                    continue
                s2 = dict(s, item5_applied=False)
                lw = f_law(s2, fam, ramp=True)
                tally["ramp_held" if lw["ok"] else "ramp_VIOLATION"] = tally.get(
                    "ramp_held" if lw["ok"] else "ramp_VIOLATION", 0) + 1
    out["f_law_weekend"] = {k: (v if k != "violations" else v[:5]) for k, v in tally.items()}
    assert not tally.get("VIOLATION") and not tally.get("ramp_VIOLATION"), out["f_law_weekend"]
    # 4. stall2g: the copy equals c1_gate's class body (verbatim, modulo the config read)
    import inspect
    src = open(os.path.join(E27C, "c1_gate.py")).read()
    a = src[src.index("    class Stall2Rule(base):"):src.index("    Stall2Rule.__name__")]
    b = inspect.getsource(stall2g_install)
    b = b[b.index("    class Stall2Rule(base):"):b.index("    Stall2Rule.__name__")]
    assert a == b, "stall2g copy differs from c1_gate.py"
    out["stall2g_copy"] = "verbatim"
    src = open(os.path.join(E27C, "o2_gpu.py")).read()
    a = src[src.index("    class DconvRule(base):"):src.index("    DconvRule.__name__")]
    b = inspect.getsource(make_dconv_rule)
    b = b[b.index("    class DconvRule(base):"):b.index("    DconvRule.__name__")]
    assert a == b, "dconv copy differs from o2_gpu.py"
    out["dconv_copy"] = "verbatim"
    # 4b. Stage-1 Hermite form through the PRODUCTION formulas (e8_formulas F8 / Lhs8, jax-free) with the swapped
    #     numerators and the history slot dt*Ndot0: exact on cubic solutions of u' = lam u + N(t) for every x = dt*lam
    E8C = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
    if E8C not in sys.path:
        sys.path.append(E8C)
    import e8_formulas as FMl
    W = FMl.W
    worst = {}
    for setname in ("pe_pfloor", "pe_run"):
        cf = hermite_coef(setname)
        old = {k: getattr(W, k) for k in ("ECO", "PCO", "WNP1", "WN", "WNM1", "WD")}
        try:
            W.ECO, W.PCO = tuple(cf["E"]), tuple(cf["P"])
            W.WNP1, W.WD, W.WN, W.WNM1 = tuple(cf["W1"]), tuple(cf["Wd"]), tuple(cf["W0"]), tuple(cf["Wd0"])
            mx = 0.0
            for x in (0.0, -1.0, -10.0, -100.0, -1000.0):
                for J in range(4):
                    dt = 0.37
                    lam = x / dt
                    L = (lambda v, lam=lam: lam * v)
                    u = lambda t, J=J: t ** J                       # exact solution
                    du = lambda t, J=J: J * t ** (J - 1) if J else 0.0
                    d2u = lambda t, J=J: J * (J - 1) * t ** (J - 2) if J > 1 else 0.0
                    f = lambda t: du(t)                           # f(u(t), t) along the solution
                    Jf = lambda t: d2u(t)                         # d f / d t along the solution = J f (exact slope)
                    u0, f0, Jf0 = u(0.0), f(0.0), Jf(0.0)
                    un1, fn1 = dt * f0, dt * Jf0                  # the history slot of hermite_weights
                    Nn, Nn1 = f0 - L(u0), fn1 - L(un1)
                    F_ = FMl.F8(L, dt, u0, Nn, Nn1)
                    N1, Nd1 = FMl.NNd(L, u(dt), f(dt), Jf(dt))  # N(t) given: the step is affine in u1
                    c0 = FMl.Lhs8(L, dt, 0.0, N1, Nd1)
                    e1 = FMl.Lhs8(L, dt, 1.0, 0.0, 0.0) - 0.0
                    u1 = (F_ - c0) / e1                           # the Hermite step's u1 (production formulas)
                    mx = max(mx, abs(u1 - u(dt)) / max(abs(u(dt)), 1.0))
            worst[setname] = mx
        finally:
            for k, v in old.items():
                setattr(W, k, v)
    assert all(v <= 1e-13 for v in worst.values()), worst
    out["hermite_exact_cubic_production_formulas"] = worst
    out["herm2_machine_checks"] = herm2_machine_checks(FMl)
    # 4c. ts2 history identity: N_{-1} = fn1 - L un1 = N0 - dt Ndot0 + (dt/2)(Ndot1* - Ndot0) for any linear L
    import numpy as _np
    rng = _np.random.default_rng(3)
    Lm = rng.standard_normal((6, 6))
    u0v, f0v, Jf0v, f1v, q1v = (rng.standard_normal(6) for _ in range(5))
    dtv = 0.3
    un1 = u0v - dtv * f0v + 0.5 * dtv * (f1v - f0v)
    fn1 = f0v - dtv * Jf0v + 0.5 * dtv * (q1v - Jf0v)
    lhs = fn1 - Lm @ un1
    N0v, Nd0v, Nd1v = f0v - Lm @ u0v, Jf0v - Lm @ f0v, q1v - Lm @ f1v
    rhs = N0v - dtv * Nd0v + 0.5 * dtv * (Nd1v - Nd0v)
    assert _np.max(_np.abs(lhs - rhs)) <= 1e-13 * _np.max(_np.abs(rhs)), "ts2 history identity"
    out["ts2_history_identity"] = float(_np.max(_np.abs(lhs - rhs)))
    # 4d. slope arms (spec 4.6(a)): the FD formulas of slope_cls / slope_fd_error on a smooth vector field
    #     f(u) = sin(u) + u^3 / 10 (exact J f known): one-sided error ~ e, central ~ e^2, Richardson ~ e^4
    uu = _np.linspace(0.1, 1.3, 50)
    fF = lambda x: _np.sin(x) + x ** 3 / 10.0
    Jf_exact = (_np.cos(uu) + 0.3 * uu ** 2) * fF(uu)
    fu_ = fF(uu)
    nrm_ = lambda x: float(_np.sqrt(_np.sum(x * x)))
    scale = (1.0 + nrm_(uu)) / nrm_(fu_)
    errs = {}
    for name, er in (("one-sided 1e-4", 1e-4), ("one-sided 1e-5", 1e-5)):
        e = er * scale
        errs[name] = nrm_((fF(uu + e * fu_) - fu_) / e - Jf_exact) / nrm_(Jf_exact)
    for name, er in (("central 1e-3", 1e-3), ("central 1e-4", 1e-4)):
        e = er * scale
        errs[name] = nrm_((fF(uu + e * fu_) - fF(uu - e * fu_)) / (2 * e) - Jf_exact) / nrm_(Jf_exact)
    e1 = 1e-2 * scale
    c1 = (fF(uu + e1 * fu_) - fF(uu - e1 * fu_)) / (2 * e1)
    c2 = (fF(uu + 0.5 * e1 * fu_) - fF(uu - 0.5 * e1 * fu_)) / e1
    errs["Richardson 1e-2"] = nrm_((4 * c2 - c1) / 3 - Jf_exact) / nrm_(Jf_exact)
    r1 = errs["one-sided 1e-4"] / errs["one-sided 1e-5"]
    r2 = errs["central 1e-3"] / errs["central 1e-4"]
    assert 8 < r1 < 12 and 80 < r2 < 120 and errs["Richardson 1e-2"] < errs["central 1e-3"], errs
    out["slope_formula_orders"] = {"one-sided ratio (x10 eps)": r1, "central ratio (x10 eps)": r2,
                                   "Richardson 1e-2 rel err": errs["Richardson 1e-2"]}
    # 4e. E36 FD-equivalent law (section 3) reproduces the RECORDED n_f of FD-variant runs (weekend tsr / ts1 cells
    #     and lane R's own Stage-0 cells): it is the Table-1 law with delta on H steps after the first regular step
    hit = miss = 0
    for sub, fam in (("E27_order4_recovery/results/C1_pf_tsr/entries", "H"), ("E27_order4_recovery/results/C1_hb/entries",
                                                                              "H"),
                     ("E31_lock_scheme/results/R/entries", None)):
        d = os.path.join(EXP, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json") or (fam is None and not fn.startswith("OURS__")) or "+" in fn:
                continue
            r = json.load(open(os.path.join(d, fn)))["row"]
            fm = fam or CASES31.get(r.get("case"), {}).get("fam")
            ss = r.get("steps") or []
            if not ss or not fm:
                continue
            j0 = ss[0]["j"]
            for x in ss:
                if x.get("failed") or x.get("n_f") is None:
                    continue
                ok = fd_equiv(x, fm, False, x["j"] == j0) == int(x["n_f"])
                hit, miss = hit + ok, miss + (not ok)
            for x in (r.get("start") or {}).get("ramp_steps") or []:
                if x.get("n_f") is not None and not x.get("failed"):
                    ok = fd_equiv(x, fm, True, False) == int(x["n_f"])
                    hit, miss = hit + ok, miss + (not ok)
    assert miss == 0 and hit > 1000, (hit, miss)
    out["e36_fd_equiv_law_on_fd_records"] = {"steps_reproduced": hit, "mismatches": miss}
    # 4f. E36 accounting arithmetic on a synthetic cell
    E36["start_tan"] = 1
    row_ = {"start": {"f_start": 1 + 7, "f_calls_ts1_hist": 1, "wall_start_s": 2.0,
                      "ramp_steps": [{"passes": 2, "inner_its_per_pass": [1, 1], "n_f": 3, "n_tan": 7}]},
            "steps": [{"j": 2, "passes": 2, "inner_its_per_pass": [2, 1], "n_f": 3, "n_tan": 9, "wall_s": 1.0},
                      {"j": 3, "passes": 1, "inner_its_per_pass": [2], "n_f": 2, "n_tan": 6, "wall_s": 0.5}]}
    acc = e36_accounting(row_, "H", {"t_jvp_median_s": 0.02, "t_f_median_s": 0.01, "jvp_over_f": 2.0})
    want_feq = 2 + (2 * 3 + 2) + (2 * 3 + 3) + (2 * 2 - 1 + 2)
    want_w = 3.5 - (1 + 7 + 9 + 6) * 0.02 + (want_feq - (8 + 3 + 2)) * 0.01
    assert acc["fd_equiv_f"] == want_feq and abs(acc["fd_equiv_wall_s"] - want_w) < 1e-12 and         acc["true_tangents"] == 23 and acc["true_f"] == 13, acc
    E36["start_tan"] = 0
    out["e36_accounting_arithmetic"] = "ok"
    # 4g. WRES tokens and laws (pure python)
    assert wres_opts(["weno5z", "e36", "fwr_p"]) == ("fwr_p", None)
    assert wres_opts(["weno5z", "e36", "sweno6"]) == (None, 6) and sweno_k("sweno") is None and \
        sweno_k("sweno13") is None and sweno_k("swenox") is None and sweno_k("fwr_p") is None
    for bad in (["fwr_p", "fwr_n"], ["fwr_p", "sweno6"], ["sweno6", "sweno4"]):
        try:
            wres_opts(bad)
            raise RuntimeError("accepted %r" % bad)
        except AssertionError:
            pass
    lw_ = {"c_v": 2}
    assert fwr_law({}, lw_) == (0, 0, 0)
    assert fwr_law({"fwr": {"n_wcap": 1}}, lw_) == (1, 0, 1)
    assert fwr_law({"fwr": {"n_wcap": 1, "fix": {"n_K": 3}}}, lw_) == (3, 8, 11)
    r_ = {"passes": 2, "inner_its_per_pass": [2, 1]}
    assert fd_equiv(r_, "K", False, False) == 2 * 3 + 2 * 3
    assert fd_equiv(dict(r_, fwr_f_extra_eq=11), "K", False, False) == 2 * 3 + 2 * 3 + 11
    out["wres_tokens_laws"] = "ok"
    # 5. spec constants
    assert GUARD_C == {"H": 1e-3, "S": 1e-3, "K": 1e-2} and CV == {"H": 1, "S": 2, "K": 2}
    assert json.load(open(os.path.join(GATECFG, "config.json")))["set"] == "pe_pfloor"
    assert os.path.exists(os.path.join(O.SETS, "pe_pfloor.json")), O.SETS
    for c, v in CASES31.items():
        if c in Z.CASES:
            assert abs(Z.CASES[c]["h"] / v["h_spec"] - 1.0) <= 6e-3, (c, Z.CASES[c]["h"], v["h_spec"])
    out["constants"] = "ok (h of every case within 0.6 % of spec section 1)"
    print(json.dumps(out, indent=1, default=str))
    return out


def plan():
    rows = []
    for c, v in CASES31.items():
        rows.append("%-11s %s K=%s ext=%s ladder=%s steps(base)=%s" % (
            c, v["fam"], v["K"], v["Kext"], v["ladder"],
            [n_intervals(c, M, "OURS", "base") - 1 for M in v["ladder"]]))
    print("\n".join(rows))


def main():
    a = sys.argv[1:]
    if "--selftest" in a:
        selftest()
    elif "--plan" in a:
        plan()
    elif "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in queue()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(0 if done(e) else 1 for e in queue()))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        if "--solve" in a:                                  # --solve conv: ruling 8, encoded in the id
            assert a[a.index("--solve") + 1] in ("prod", "conv")
            if a[a.index("--solve") + 1] == "conv" and "+conv" not in eid:
                eid += "+conv"
        if "--recon" in a:                                  # --recon {linear, weno5z}: the arm, encoded in the id
            r = a[a.index("--recon") + 1]
            assert r in RECON_ARMS, r
            if r == "weno5z" and "+weno5z" not in eid:
                eid += "+weno5z"
        parse(eid)
        sys.exit(run_entry(eid))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
