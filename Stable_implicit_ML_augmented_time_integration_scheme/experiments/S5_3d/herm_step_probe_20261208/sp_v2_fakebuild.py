"""sp_v2_fakebuild.py -- LAPTOP TEST ONLY (test_sp_v2.py; refused inside Slurm by sp_v2_job): stands in for the build
children of sp_v2_job (sp_v2_chain setup, sp_v2_rho, cs_ltj ref) with their own arguments, writing the files the job
reads: setup.json (complete, start file), the rho json, the reference record (complete).  D model: rho = A x coef x
x 1.3 for 'rho' laws, so the first development misses its target by 30 % and the second hits it exactly for
'rho' laws; 'const' / 't3' hit on the first.  Pure python + numpy."""
import hashlib
import json
import os
import sys

import numpy as np


def opt(argv, k):
    return argv[argv.index(k) + 1] if k in argv else None


def reg_entry(lab):
    return json.load(open(os.environ["SP_V2_REG"]))[lab]


def main():
    argv = sys.argv[1:]
    mode = argv[0]
    if mode == "entry":
        script = os.path.basename(argv[1])
        argv = argv[2:]
        mode = "rho" if script == "sp_v2_rho.py" else ("ref" if script == "cs_ltj.py" else "?")
    lab = opt(argv, "--case")
    r = reg_entry(lab)
    if mode == "setup":
        root = opt(argv, "--root")
        d = os.path.join(root, lab)
        os.makedirs(os.path.join(d, "stock"), exist_ok=True)
        st = os.path.join(d, "stock", "h4_000000.npy")
        np.save(st, np.full((5, 4, 4, 1), float(r["coef"])))
        sha = hashlib.sha256(open(st, "rb").read()).hexdigest()
        json.dump(dict(complete=True, t0=1.2, h_rk3=1e-3, window=816, start=dict(path=st, sha256=sha),
                       stiffness_start=dict(lambda_diff=1.0)), open(os.path.join(d, "setup.json"), "w"))
        print("[cs_peak] setup:%s peak_bytes_in_use 123456789" % lab)
    elif mode == "rho":
        out = opt(argv, "--out")
        dt = float(opt(argv, "--dt-ref"))
        A = {"rho": 1.0, "const": 1.0, "t3": 1.0}[r["law"]]
        # target-hitting model: the guess table is exact for const / t3; rho's guess misses by 30 % on dev 1
        nd = sum(1 for v in json.load(open(os.environ["SP_V2_REG"])).values() if v["case"] == r["case"])
        miss = 1.3 if r["law"] == "rho" else 1.0      # nd: developments so far (recorded only)
        rho = A * float(r["coef"]) * miss * float(os.environ.get("SP_V2_FAKE_SCALE_%s" % r["case"], "1.0"))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(dict(case=lab, rho=rho, D=dt * rho, power=dict(converged=True), t0=1.2, h_rk3=1e-3, window=816,
                       start_sha256="fake", rho40_setup_record=1.0), open(out, "w"))
    elif mode == "ref":
        o = opt(argv, "--out")
        p = os.path.join(o, "json", "halves_fullT_vs_ark3_3d", "reference")
        os.makedirs(p, exist_ok=True)
        json.dump(dict(complete=True), open(os.path.join(p, lab + ".json"), "w"))
    else:
        raise SystemExit("fakebuild: %r" % argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
