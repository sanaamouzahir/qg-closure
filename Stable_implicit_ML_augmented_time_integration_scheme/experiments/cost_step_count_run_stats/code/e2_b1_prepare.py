"""B1 rerun preparation (decision 2).  Pure python (no jax); runs inside e2_b1_rerun.slurm.

    python e2_b1_prepare.py --N 64

Copies the archived baseline run's code/ and setup/ (RUNS[("C3", N)]) into states/B1_<N>/{code,setup} (the
archive is only read), keeps the untouched case file as setup/pre_edit_case_C3_mu1em6_<N>.json, and changes ONLY
general.end_time -> 0.02 and general.save_dt -> 0.02 in the copied case JSON.  The edit is recorded in
setup/e2_rerun_edit.json.  Refuses to overwrite an existing rerun (tables/steps.csv present).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

from e2_paths import RUNS, STATES, state_dir


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True, choices=(64, 128))
    a = ap.parse_args()
    N = a.N
    t_end = float(STATES["B1"]["t_target"])
    src = RUNS[("C3", N)]
    sd = state_dir("B1", N)
    if os.path.exists(os.path.join(sd, "tables", "steps.csv")):
        print("== B1_%d rerun already present (tables/steps.csv); refusing to overwrite" % N)
        sys.exit(5)
    os.makedirs(sd, exist_ok=True)
    for sub in ("code", "setup"):
        dst = os.path.join(sd, sub)
        if os.path.exists(dst):
            shutil.rmtree(dst) if sub == "code" else None
        shutil.copytree(os.path.join(src, sub), dst, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    name = "case_C3_mu1em6_%d.json" % N
    cpath = os.path.join(sd, "setup", name)
    pre = os.path.join(sd, "setup", "pre_edit_" + name)
    shutil.copyfile(os.path.join(src, "setup", name), pre)
    case = json.load(open(pre))
    old = {"end_time": case["general"]["end_time"], "save_dt": case["general"]["save_dt"]}
    new = json.loads(json.dumps(case))
    new["general"]["end_time"] = t_end
    new["general"]["save_dt"] = t_end
    # the ONLY differences: general.end_time and general.save_dt
    diff = sorted(k for k in set(new) | set(case) if new.get(k) != case.get(k))
    gdiff = sorted(k for k in set(new["general"]) | set(case["general"])
                   if new["general"].get(k) != case["general"].get(k))
    assert diff == ["general"] and gdiff == ["end_time", "save_dt"], (diff, gdiff)
    with open(cpath, "w", newline="\n") as fh:
        json.dump(new, fh, indent=2)
        fh.write("\n")
    rec = {"source_run": src, "case_file": cpath, "pre_edit_copy": pre,
           "pre_edit_sha256": sha(pre), "source_sha256": sha(os.path.join(src, "setup", name)),
           "edited_sha256": sha(cpath), "changed": {"general.end_time": [old["end_time"], t_end],
                                                    "general.save_dt": [old["save_dt"], t_end]},
           "numerical_setup_sha256_src": sha(os.path.join(src, "setup", "numerical_setup.json")),
           "numerical_setup_sha256_copy": sha(os.path.join(sd, "setup", "numerical_setup.json")),
           "code_files": {f: sha(os.path.join(sd, "code", f)) for f in sorted(os.listdir(os.path.join(sd, "code")))
                          if os.path.isfile(os.path.join(sd, "code", f))},
           "note": "the copied run slurm (P2_C3_*_run*.slurm) is NOT used: its build_case.py --check compares the "
                   "case JSON with the generator and would refuse the edited end_time/save_dt; e2_b1_rerun.slurm "
                   "runs the copied run_pilot.py directly"}
    with open(os.path.join(sd, "setup", "e2_rerun_edit.json"), "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print("== B1_%d prepared: %s" % (N, json.dumps(rec["changed"])))


if __name__ == "__main__":
    main()
