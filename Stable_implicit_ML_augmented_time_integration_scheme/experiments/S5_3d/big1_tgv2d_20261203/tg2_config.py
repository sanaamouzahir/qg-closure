"""tg2_config.py -- the config of the 2-D TGV march + record path (big training stage 1, sections 5 / 6.3 / 7):
lecoanet_kh2d/lk_config.json as committed (== lk_job.build_config(): the 2-D chain's copy of the 3-D twin's scheme keys,
bn_config_v2.json + khk + lkh; test_tg2 asserts the equality) with ONLY the keys of OVERLAY replaced:
  split, case_labels                 flow TG2: FIT kappa0 0.2 0.317 0.8 (order 5.1), SELECT 0.252 0.4 (order 5.2), no TEST
  ladders, eval_extra_rungs          TG2: the 3-D TGV census rungs 123 .. 220 + the eval rungs 260 520 (all in 'ladders':
                                     bn_census.rungs_of reads 'ladders' only; arm A's census held both)
  a_prime.case_roots                 per case the three roots lk_job.case_env(RUN, tid) gives, RUN written as @RUN@ (the
                                     job writes RUN/tg2_config_run.json = these bytes with @RUN@ replaced, sha recorded)
  selection.ladder / selection.case  the census rungs / '' (two SELECT cases: bn_select reads the census split, not this)
  pass_criteria_test.cases           [] (no TEST case here: KH is the 2-D test set, order 5.3)
  quotas.select.tail_netoff          204 = 17 x 4 classes x 3 FIT cases: bn_select.cell_quota divides the tail total by the
                                     number of FIT cases and classes, so 204 gives the 3-D per-case 17 (3-D: 400 / 6 / 4)
  tg2                                NEW block: the case definition, mode settings (smoke / full), caps, gates
Every other key is lk_config.json's, byte for byte (per top-level key, lk_job.config_text's json.dumps(indent=1); the
'split' and 'tg2' chunks get the mantissa dot, 1.0e-05 for 1e-05).  No jax, no numpy.
    python -B tg2_config.py write     writes tg2_config.json (LF) beside this file
    python -B tg2_config.py check     rc 0 iff tg2_config.json == text(build_config()) byte for byte"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
LK = os.path.join(S5, "lecoanet_kh2d")
for _d in (LK, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import lk_job as LJ  # noqa: E402  (no jax)
import tg2_phys as TP  # noqa: E402

CONFIG = os.path.join(HERE, "tg2_config.json")
LK_CONFIG = os.path.join(LK, "lk_config.json")
RUN_TOKEN = "@RUN@"
SCRATCH = "/orcd/scratch/orcd/010/sanaamz"
REFUSE_UNDER = ("/orcd/pool", SCRATCH + "/hermes_night_20261129", SCRATCH + "/v2_trainer", SCRATCH + "/lecoanet_kh2d",
                SCRATCH + "/inloop1", SCRATCH + "/hermlocked3d")
OVERLAY = ("split", "case_labels", "ladders", "eval_extra_rungs", "a_prime.case_roots", "selection.ladder",
           "selection.case", "pass_criteria_test.cases", "quotas.select.tail_netoff", "tg2")
MANTISSA_KEYS = ("split", "tg2")
_NUM = re.compile(r'^(\s*(?:"[^"]*": )?-?\d+)(e[-+]?\d+,?)$')
TAIL_PER_CELL = 17                           # the 3-D per-case tail quota (400 / 6 FIT cases / 4 classes, rounded)
N_ELIGIBLE = 4                               # M S L E (v2_stageb.derived_config adds E)
SMOKE = dict(kappa0=0.2, rungs=[123, 220], max_steps=12, size_cap_bytes=2.0e9, march_nproc=2, gen_nproc=2)
FULL = dict(size_cap_bytes=4.0e10, march_nproc=8, gen_nproc=5)
MF = dict(march=0.1, gen=0.15, build_note="lk_job.build_caps measures the build cap (1.8 x the spin-up smoke peak)")


def labels(grid=TP.N_GRID):
    return {repr(float(k)): TP.label(grid, k) for k in TP.KAPPAS}


def roots(run=RUN_TOKEN):
    return {k: v.replace(os.sep, "/") for k, v in LJ.P(run).items()}


def lk_config():
    """lecoanet_kh2d/lk_config.json as committed (== lk_job.build_config() in a process WITHOUT tg2_chain.apply(): the
    apply re-points lk_phys / lk_chain names that build_config's 'lkh' block reads, so the file is the base)"""
    return json.load(open(LK_CONFIG))


def build_config(run=RUN_TOKEN, grid=TP.N_GRID):
    c = lk_config()
    c["split"] = dict(FIT={TP.FLOW: [float(x) for x in TP.KAPPAS_TRAIN]},
                      SELECT={TP.FLOW: [float(x) for x in TP.KAPPAS_VAL]}, TEST={TP.FLOW: []},
                      select_tail_frac=c["split"]["select_tail_frac"])
    c["case_labels"] = {TP.FLOW: labels(grid)}
    c["ladders"] = {TP.FLOW: list(TP.CENSUS_RUNGS)}
    c["eval_extra_rungs"] = {TP.FLOW: []}
    p = roots(run)
    c["a_prime"]["case_roots"] = {lab: dict(path="lk", LTJ_CASE_ROOT=p["cases"], G10P_SRC_OUT=p["ref_out"],
                                            G10P_SRC_WORK=p["ref_work"]) for lab in labels(grid).values()}
    c["selection"]["ladder"] = list(TP.CENSUS_RUNGS)
    c["selection"]["case"] = ""
    c["pass_criteria_test"]["cases"] = []
    c["quotas"]["select"]["tail_netoff"] = TAIL_PER_CELL * N_ELIGIBLE * len(TP.KAPPAS_TRAIN)
    c["tg2"] = dict(
        _doc=("2-D Taylor-Green vortex march + record path (big training stage 1): plain HERM (the locked twin "
              "herm_lock6 = quintic lock6, exit rule ON, no net) at every census rung of every case = the census; "
              "section 7 selection by v2_stageb.select (bn_select); v2_stageb gen through tg2_chain.py entry; index "
              "-> arm A's raw records (BIG1_RECORD_FORMAT) + the appended columns.  Scheme keys = lk_config.json's "
              "(the 3-D twin's); only tg2_config.OVERLAY differs."),
        order="HERMES_overnight_20261129/TO_LANE_BIG_TRAINING_STAGE1_20261203.md sections 5, 6.3, 7",
        record_format="scratchpad BIG1_RECORD_FORMAT.md (arm A's raw store, v2_stageb gen) + d, attempt, level, pick, "
                      "part, n_f, label_res_over_e, ne, rec_sha256 appended",
        flow=TP.FLOW, grid=int(grid), kappas_train=[float(x) for x in TP.KAPPAS_TRAIN],
        kappas_val=[float(x) for x in TP.KAPPAS_VAL], labels=labels(grid), census_rungs=list(TP.CENSUS_RUNGS),
        t0=TP.T0, T_phys=TP.T_PHYS, window_rule="cs_case.FLOWS['TGV'] win x h_parent; W = round(T_phys / h_RK3)",
        law=TP.LAW, gas=dict(gamma=TP.GAMMA, R=TP.R, mu=TP.MU), ic=dict(TP.ic_strings(), V0=TP.V0, p0=TP.P0,
                                                                       rho0=TP.RHO0, Tbar=TP.TBAR, T_amp=TP.TAMP),
        slab=dict(shape="N x N x %d" % TP.NZ, dz_over_dx=TP.DZ_FAC), sources=TP.SOURCES,
        quota_rule=("section 7 asks for a per-dimension proposal: the 3-D per-CASE quotas unchanged (FIT M 150 / S 200 / "
                    "L 150 / E 150; SELECT tail 17 per class per FIT case = tail_netoff %d; SELECT case 100 per class "
                    "= select_case_netoff 400), realised counts per cell written, short cells flagged" %
                    (TAIL_PER_CELL * N_ELIGIBLE * len(TP.KAPPAS_TRAIN))),
        run_token=RUN_TOKEN, scratch_root=SCRATCH, refuse_run_under=list(REFUSE_UNDER),
        smoke=dict(SMOKE, _doc="one kappa0, two rungs, max_steps steps each, the whole chain (build -> march -> census "
                               "-> select -> size -> gen -> index -> records -> gates)"),
        full=FULL, mf=MF,
        gates=dict(identity_tol=1.0e-5, ne_tol=1.0e-8, z_uniform_tol=1.0e-12, rhow_tol=1.0e-12, z_rhow_gate=False,
                   z_rhow_doc=("MEASURED on the laptop (16^2 slab, dry window, real chain): after the RK3 spin-up the state "
                               "is z-uniform to 6.7e-16 with |rho w| 1.8e-17 (round-off); after HERM steps the stored "
                               "states deviate in z by ~1e-10 relative and |rho w| ~1e-11 .. 7e-10 against |rho u| 0.3 "
                               "(the solves' tolerance level), the updates d by ~6e-4 of their in-plane part.  So 'uniform "
                               "in z and rho w == 0 bitwise' (BIG1 reader) does not hold: measured and reported per record, "
                               "NOT gated (z_rhow_gate false) until the reader's rule is ruled"),
                   doc="identity |d_k| / floor (gen) vs census (v2_stageb's 1e-5); |e|_S from the stored arrays "
                       "(t2_core.nrm) vs the index ne (solver formula); every array finite (e_ref exempt: NaN = no "
                       "reference); z-uniformity max_z |a - a(z0)| / |a| <= z_uniform_tol per array and field; rho w: "
                       "max |a_3| / max(|a_1|, |a_2|) <= rhow_tol per array, and whether a_3 == 0 BITWISE is recorded "
                       "per array (not gated: the laptop 16^2 spin-up gives |rho w| 1.75e-17 and z deviations 6.7e-16, "
                       "lk_job DECLARED 5e-16 at 64 x 128: round-off, never bitwise zero)"),
        n_f=4, d=2)
    return c


def _chunk(k, v):
    t = LJ.config_text({k: v})[2:-2]
    if k in MANTISSA_KEYS:
        t = "\n".join(_NUM.sub(r"\1.0\2", ln) for ln in t.split("\n"))
    return t


def text(c):
    return "{\n" + ",\n".join(_chunk(k, v) for k, v in c.items()) + "\n}"


def run_text(run, committed_bytes):
    """the run config: the committed bytes with the RUN token replaced (nothing else)"""
    return committed_bytes.decode("utf-8").replace(RUN_TOKEN, run.replace(os.sep, "/"))


def load_cfg(p=CONFIG):
    return LJ.load_cfg(p)


def main(argv=None):
    cmd = (argv or sys.argv[1:] or ["check"])[0]
    t = text(build_config())
    if cmd == "write":
        with open(CONFIG, "w", newline="\n", encoding="utf-8") as fh:
            fh.write(t)
        print("tg2_config: wrote %s (sha256 %s)" % (CONFIG, LJ.sha(CONFIG)))
        return 0
    if cmd != "check":
        raise SystemExit("tg2_config: write | check")
    ok = os.path.isfile(CONFIG) and open(CONFIG, "rb").read() == t.encode("utf-8")
    print("tg2_config: %s %s build_config()" % (CONFIG, "==" if ok else "!="))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
