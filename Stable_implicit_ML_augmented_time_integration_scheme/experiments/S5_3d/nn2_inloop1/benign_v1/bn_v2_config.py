"""bn_v2_config.py -- the HERMES 3-D training v2 config (20 Nov) = the v1 census config (bn_config.json, sha 5276c3c8,
UNTOUCHED) + Sanaa's patch (spec_v2/patch_v2.json = experiments/spec/HERMES_benign_bn_config_v2_patch_20261120.json,
sha 2eaa9a9c, byte copy) merged BY CODE into a NEW file bn_config_v2.json, plus the rulings of 20 Nov late evening
(HERM_LOCKED rulings item 16): twin.predictor = quintic_lock6, use_nn1 = false; plus the stage A' job block.
Merge rule (the patch's own _doc: "keys not listed here keep their v1 value"): dict into dict recursively, any other
value replaces; the patch's _doc is kept under _patch_doc (the v1 _doc stays).
    python -B bn_v2_config.py write      writes bn_config_v2.json beside this file
    python -B bn_v2_config.py check      exit 0 iff bn_config_v2.json == build() and both input shas are the pinned ones"""
import copy
import hashlib
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.join(CODE, "bn_config.json")
PATCH = os.path.join(CODE, "spec_v2", "patch_v2.json")
OUT = os.path.join(CODE, "bn_config_v2.json")
V1_SHA = "5276c3c8470dae4120f1e069d309ac028c401d1695e7598bd949c4a6836fb815"
PATCH_SHA = "2eaa9a9cdf9c0c35c851e03f10fc6f6e01cd3425b1fee8d5d6719c037e7528d2"
RULINGS_SHA = "11ed0e836040b9a6d527796791a9fb7aa35518580310110847131057ebe3f061"
SCR = "/orcd/scratch/orcd/010/sanaamz"

# the lock as sweep10 / campaign7 / item7 ran it (their CODE_SHA256_hl.txt, identical in all three)
LOCK_CODE_SHA256 = {
    "integrators/scheme/hermlocked.py": "ea3718141321b4cbba26a475d53e53a8abf5761654d3d39e208529a35cc01744",
    "integrators/scheme/hermlocked_rec.py": "d623dd93a13b3cbc83019eb6c43ba6c8e66e6550d4c223ba960fd8b273ad78a3",
    "integrators/scheme/rhem3.py": "929b91d57d75c7687cc45cbd11f36300fd7c8b6a25b847ea79520b4112afb048",
    "experiments/S5_3d/hermlocked/hl_driver.py": "8b168a050386fd0017e9d45a6d5a3b337d4e0d3951e935c40dbabbc0df6b136b",
    "experiments/S5_3d/hermlocked/hl_job.py": "cbcce8f87c3a7f0eb36cc8eb31a322ef0ab5378170badac20b9b3af226cd364d",
    "experiments/S5_3d/nn2_netonoff/code/nof.py": "7f55715458a34fc9ddbbdc00895f4f55ee3a7c73d04acde66c776028d01ed6d0",
    "experiments/S5_3d/nn2_netonoff/code/nof_core.py": "034e03eeeb31b328225be7ae352ebc8abedcd7aa7ac3270b38508e3d0dc9a8cc"}

KH_REF_LADDER = [6, 8, 10, 14, 20, 24, 28, 34, 40, 57, 70, 80, 90, 113, 160, 320, 640, 1280, 1810]   # sweep10's KH ladder


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def merge(a, b):
    """pure: b merged into a (dicts recursively, anything else replaced); a and b untouched"""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def a_prime_block():
    cs16 = SCR + "/inloop1/cs16/run_1"
    kh = SCR + "/inloop1/benign_v1/kh0101_1"
    ltj2 = SCR + "/inloop1/run_1/ladder/stage_pool"
    wp16 = SCR + "/inloop1/wp16/run_1"
    roots = {}
    for c in ("TGVk0p1_64", "TGVk0p2_64", "TGVk0p252_64", "TGVk0p317_64", "TGVk0p4_64", "TGVk0p8_64", "KHk0p0336_64"):
        roots[c] = dict(path="cs", LTJ_CASE_ROOT=cs16 + "/cases", G10P_SRC_OUT=cs16 + "/ref_out",
                        G10P_SRC_WORK=cs16 + "/ref_work", HL_PRICE_TABLE=cs16 + "/tables/%s__main.json" % c)
    roots["KHk0p0101_64"] = dict(path="cs", LTJ_CASE_ROOT=kh + "/cases", G10P_SRC_OUT=kh + "/ref_out",
                                 G10P_SRC_WORK=kh + "/ref_work", HL_PRICE_TABLE=None)
    for c in ("TGVL_64", "KHr_64"):
        roots[c] = dict(path="wp", LTJ_CASE_ROOT=None, G10P_SRC_OUT=ltj2 + "/run_ltj2_out",
                        G10P_SRC_WORK=ltj2 + "/run_ltj2_work", HL_PRICE_TABLE=wp16 + "/tables/%s__main.json" % c)
    return {
        "_doc": ("Stage A' (rulings v2 section 6): census rerun on the locked twin = plain HERM, hermLOCKED flag set lock6 "
                 "(exit rule B 19, start tol 3e-10, exact estimate recorded; QUINTIC predictor; ruling 6 of 19 Nov and item "
                 "16 of 20 Nov), at every census rung + the eval rungs of every case, scalars 19-25 recorded (bn_herm, "
                 "joined in-job), NaN guard; plus the KH kappa0 0.0101 locked HERM reference ladder (sweep10's KH ladder) "
                 "and its V2 price table (alone).  One job, bn_aprime.slurm; STOP for review after it."),
        "arm": "herm_lock6",
        "flagset": "lock6",
        "lock_code_sha256": LOCK_CODE_SHA256,
        "case_roots": roots,
        "kh0101_case": "KHk0p0101_64",
        "kh0101_ref_ladder": KH_REF_LADDER,
        "kh0101_table_run": kh,
        "smoke": {"max_steps": 3, "runs": [["KHk0p0336_64", 160], ["KHk0p0101_64", 160], ["TGVL_64", 130]],
                  "identity": ["KHk0p0336_64", 160]},
        "nproc_max": 9,
        "cap_factor": 1.8,
        "mf_table": 0.85,
        "mf_samples": 0.085,
        "stored_lock_runs": {
            "sweep10": SCR + "/hermlocked3d/sweep10/runs10/herm_lock6",
            "item7": SCR + "/hermlocked3d/item7_r2/runs8/herm_lock6",
            "campaign7": SCR + "/hermlocked3d/run_1/campaign7/herm_lock6"},
        "time": "06:00:00"}


def build():
    v1 = json.load(open(V1))
    patch = json.load(open(PATCH))
    p = dict(patch)
    pdoc = p.pop("_doc", None)
    c = merge(v1, p)
    c["_patch_doc"] = pdoc
    c["twin"]["predictor"] = "quintic_lock6"
    c["twin"]["flagset"] = "lock6"
    c["twin"]["predictor_ruling"] = ("HERM_LOCKED_rulings_20261118_evening.md item 16 (Sanaa, 20 Nov late evening): 3-D "
                                     "twin and every 3-D HERM reference = the quintic lock6 as sweep10 / campaign7 / item7 "
                                     "ran it; the patch's text 'predictor of the current sweep rerun' resolved to it")
    c["use_nn1"] = False
    c["use_nn1_ruling"] = "item 16: no NN1; u^0 comes from the predictor alone, in every arm (asserted by the job)"
    c["v2_sources"] = dict(v1_config="bn_config.json", v1_sha256=V1_SHA, patch="spec_v2/patch_v2.json",
                           patch_sha256=PATCH_SHA, patch_original="experiments/spec/HERMES_benign_bn_config_v2_patch_"
                           "20261120.json", rulings="spec_v2/rulings_v2.md", rulings_sha256=RULINGS_SHA,
                           merge_rule="dict into dict recursively, any other value replaces (bn_v2_config.merge)")
    c["a_prime"] = a_prime_block()
    return c


def inputs_ok():
    return (sha(V1) == V1_SHA and sha(PATCH) == PATCH_SHA
            and sha(os.path.join(CODE, "spec_v2", "rulings_v2.md")) == RULINGS_SHA)


def text(c):
    return json.dumps(c, indent=1)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "check"
    if not inputs_ok():
        print("bn_v2_config: REFUSED: an input sha differs (v1 %s, patch %s)" % (sha(V1)[:8], sha(PATCH)[:8]))
        return 2
    if cmd == "write":
        with open(OUT, "w", newline="\n") as fh:
            fh.write(text(build()))
        print("wrote %s sha256 %s" % (OUT, sha(OUT)))
        return 0
    ok = os.path.isfile(OUT) and open(OUT, newline="").read() == text(build())
    print("bn_v2_config check: %s (sha256 %s)" % ("OK" if ok else "DIFFERS", sha(OUT) if os.path.isfile(OUT) else None))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
