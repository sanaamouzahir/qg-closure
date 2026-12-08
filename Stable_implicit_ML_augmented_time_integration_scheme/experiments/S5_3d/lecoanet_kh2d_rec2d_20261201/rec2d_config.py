"""rec2d_config.py -- the config of the 2-D record path (TO_LANE_2D_008 section 3 row c): lk_job.build_config() (the dict
that is lecoanet_kh2d/lk_config.json, the 3-D twin's scheme settings unchanged) with ONLY the keys of OVERLAY replaced:
  split, case_labels, ladders, eval_extra_rungs   flow LKH, the three 256^2 conductions of sweep_256_1 (labels keyed by
                                                  repr(chi), as bn_census.cases_of reads them), ladder 160 .. 1810
  a_prime.case_roots                              per case the three roots lk_job.case_env(SWEEP, tid) gives (no
                                                  HL_PRICE_TABLE: in-run pricing off)
  selection.ladder / selection.case               t2_prep case -> v2_train.case_scheme marches 1 step at ladder[0] = 160
  pass_criteria_test.cases                        [] (no TEST case here)
  rec2d                                           NEW block: sweep root, smoke rule + expected picks, size cap, A-L1
Every other key is lk_config.json's, byte for byte (the text is written per top-level key by lk_job.config_text's own
json.dumps(indent=1); only the 'split' and 'rec2d' chunks get the mantissa dot, 2.0e-05 for 2e-05).  No jax, no numpy.
    python -B rec2d_config.py write     writes rec2d_config.json (LF) beside this file
    python -B rec2d_config.py check     rc 0 iff rec2d_config.json == text(build_config()) byte for byte"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
LK = os.path.join(S5, "lecoanet_kh2d")
if LK not in sys.path:
    sys.path.insert(1, LK)
import lk_job as LJ  # noqa: E402  (no jax: lk_phys + lk_chain + stdlib)
import lk_chain as LKC  # noqa: E402

CONFIG = os.path.join(HERE, "rec2d_config.json")
SWEEP = "/orcd/scratch/orcd/010/sanaamz/lecoanet_kh2d/sweep_256_1"
NIGHT = "/orcd/scratch/orcd/010/sanaamz/hermes_night_20261129"
V2TR = "/orcd/scratch/orcd/010/sanaamz/v2_trainer"
POOL = "/orcd/pool"
AL1 = NIGHT + "/j4a/cf/W/A-L1.npz"
AL1_SHA256 = "084780b8e37a4bc0386b611c4e9e3c2b6d49986b8a9efa5743834e4e6e43438f"
FLOW = LKC.FLOW
GRID = 256
CHIS = (2.0e-5, 1.0e-2, 4.0e-2)
LADDER = (160, 320, 640, 1280, 1810)
SMOKE_CASE = "LKHc2em5_256"
SIZE_CAP_BYTES = 8.0e9
OVERLAY = ("split", "case_labels", "ladders", "eval_extra_rungs", "a_prime.case_roots", "selection.ladder",
           "selection.case", "pass_criteria_test.cases", "rec2d")
MANTISSA_KEYS = ("split", "rec2d")       # the chunks whose bare-exponent numbers get a mantissa dot
_NUM = re.compile(r'^(\s*(?:"[^"]*": )?-?\d+)(e[-+]?\d+,?)$')


def labels():
    return {repr(float(c)): LKC.label(GRID, c) for c in CHIS}


def build_config(sweep_root=SWEEP):
    c = LJ.build_config()
    c["split"] = dict(FIT={FLOW: [float(x) for x in CHIS]}, SELECT={FLOW: []}, TEST={FLOW: []},
                      select_tail_frac=c["split"]["select_tail_frac"])
    c["case_labels"] = {FLOW: labels()}
    c["ladders"] = {FLOW: list(LADDER)}
    c["eval_extra_rungs"] = {FLOW: []}
    p = {k: v.replace(os.sep, "/") for k, v in LJ.P(sweep_root).items()}   # the roots lk_job.case_env(sweep_root,
    # tid) gives, as the Linux job forms them (review fix: written on Windows, os.path.join gave 'sweep_256_1\cases')
    c["a_prime"]["case_roots"] = {lab: dict(path="lk", LTJ_CASE_ROOT=p["cases"], G10P_SRC_OUT=p["ref_out"],
                                            G10P_SRC_WORK=p["ref_work"]) for lab in labels().values()}
    c["selection"]["ladder"] = list(LADDER)
    c["selection"]["case"] = ""
    c["pass_criteria_test"]["cases"] = []
    c["rec2d"] = dict(
        _doc=("The 2-D record path (TO_LANE_2D_008 section 3, 1 Dec 2026): stage-B records (v2_stageb gen) and Test 2's "
              "memmaps (j4_prep8 --which first + t2_prep case) of the stored Lecoanet slab runs, every GPU step a child "
              "of lk_chain.py entry.  The stored sweep folder is read only: the census csvs are COPIED into the new run "
              "folder and joined there.  Scheme settings = lk_config.json's (the 3-D twin); only the keys of "
              "rec2d_config.OVERLAY differ."),
        order="lecoanet_2d_vapor_sweep_plan_20261130/TO_LANE_2D_008_record_path_ruling_and_build.md section 3 (rows a-j)",
        sweep_root=sweep_root, arm=LJ.ARM, census_files=["solves.csv", "steps.csv", "bn_scalars.csv"],
        refuse_run_under=[sweep_root, NIGHT, V2TR, POOL],
        smoke=dict(_doc=("row e: one case; per (rung, class) the per_cell smallest step indices n with a candidate (the "
                         "first gate-open pass with |d_k| >= stage_c.min_d_over_floor floors, n >= "
                         "stage_b.drop_first_steps), ONE record per step (pick 'first'); at most max_steps steps; the "
                         "job STOPS if its picks differ from 'expected' (the laptop census)"),
                   case=SMOKE_CASE, cells=[[1280, "M"], [1280, "L"], [1280, "E"], [1810, "E"]], per_cell=3, max_steps=12,
                   pick="first", expected_k=2,
                   expected=[[1280, "M", [9, 22, 36]], [1280, "L", [5, 6, 7]], [1280, "E", [18, 40, 54]],
                             [1810, "E", [11, 15, 125]]]),
        size_cap_bytes=SIZE_CAP_BYTES,
        size_doc=("row h: bytes = steps x (9 E 8 + 3676) + records x (5 E 8 + 1232 + (E / 5)(19 x 4 + 5 x 8)), E = 5 x "
                  "N x 2N x 5 elements (lk_phys.shape_of); the npz overheads are the 3-D measured ones.  Above "
                  "size_cap_bytes nothing is written (rc 7)"),
        al1=AL1, al1_sha256=AL1_SHA256,
        al1_doc="J4a's 3-D fit, read only, applied by j4_cf.apply_direct through afg.Corrector (report row g 2)")
    return c


def _chunk(k, v):
    t = LJ.config_text({k: v})[2:-2]                     # the key's own lines of json.dumps(indent=1)
    if k in MANTISSA_KEYS:
        t = "\n".join(_NUM.sub(r"\1.0\2", ln) for ln in t.split("\n"))
    return t


def text(c):
    return "{\n" + ",\n".join(_chunk(k, v) for k, v in c.items()) + "\n}"


def load_cfg(p=CONFIG):
    return LJ.load_cfg(p)


def main(argv=None):
    cmd = (argv or sys.argv[1:] or ["check"])[0]
    t = text(build_config())
    if cmd == "write":
        with open(CONFIG, "w", newline="\n", encoding="utf-8") as fh:
            fh.write(t)
        print("rec2d_config: wrote %s (sha256 %s)" % (CONFIG, LJ.sha(CONFIG)))
        return 0
    if cmd != "check":
        raise SystemExit("rec2d_config: write | check")
    ok = os.path.isfile(CONFIG) and open(CONFIG, "rb").read() == t.encode("utf-8")
    print("rec2d_config: %s %s build_config()" % (CONFIG, "==" if ok else "!="))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
