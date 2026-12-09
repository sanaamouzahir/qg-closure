"""sp_tg_fakechild.py -- LAPTOP TEST ONLY (test_sp_tg.py; sp_tg_job refuses SP_TG_FAKE_CHILD inside Slurm): stands in
for the solver child with sp_tg_run's arguments.  Records = the REAL production records of the nearest census rung,
copied from the fetched census (SP_TG_FAKE_SRC = fetch_A0: aprime3d/<label>/N*/plain, tg2_A_train|tg2_B_val/
census_joined/<label>/N*/plain); end state = a deterministic small array whose distance to the fine limit falls as 1/N^2
(so the error phase has a known answer); rho(L_cond) = 100 kappa0 (orig / t3), 77 c (const), 55 c (rho)."""
import argparse
import glob
import json
import os
import re
import shutil
import sys

import numpy as np


def level_of(label):
    m = re.search(r"k(\d+)p(\d+)_", label)
    return float("%s.%s" % m.groups()) if m else 1.0


def src_dir(root, dim, label, N):
    label = label.replace("_256", "_64").replace("_128", "_64")
    if not re.search(r"k(\d+)p(\d+)_64$", label):                     # v2 labels: a census case of the same dim
        label = "TG2k0p8_64" if dim == 2 else "TGVk0p8_64"
    if dim == 3:
        base = os.path.join(root, "aprime3d", label)
    else:
        sub = "tg2_B_val" if "k0p4" in label or "k0p252" in label else "tg2_A_train"
        base = os.path.join(root, sub, "census_joined", label)
    have = sorted(int(os.path.basename(os.path.dirname(d))[1:]) for d in glob.glob(os.path.join(base, "N*", "plain")))
    best = min(have, key=lambda n: (abs(n - N), n))
    return os.path.join(base, "N%04d" % best, "plain"), best


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--case", "--out-root", "--config", "--law", "--tag", "--dump-ops"):
        ap.add_argument(k, default=None)
    ap.add_argument("--dim", type=int)
    ap.add_argument("--N", type=int)
    ap.add_argument("--coef", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--span", type=float, default=0.816)
    ap.add_argument("--no-rho", action="store_true")
    a = ap.parse_args(argv)
    d = os.path.join(a.out_root, "herm_lock6", a.case, "N%04d" % a.N, "plain" + ("_smoke" if a.max_steps else ""))
    os.makedirs(d, exist_ok=True)
    src, best = src_dir(os.environ["SP_TG_FAKE_SRC"], a.dim, a.case, a.N)
    for f in ("steps.csv", "solves.csv"):
        shutil.copyfile(os.path.join(src, f), os.path.join(d, f))
    k = level_of(a.case)
    rho = {"orig": 100.0 * k, "t3": 100.0 * k, "const": 77.0 * a.coef, "rho": 55.0 * a.coef}[a.law]
    dt = a.span / a.N
    rng = np.random.default_rng(5)
    base, pert = rng.standard_normal((5, 4, 4, 1)) + 3.0, rng.standard_normal((5, 4, 4, 1))
    u = base + pert / float(a.N) ** 2
    np.save(os.path.join(d, "end_state.npy"), u)
    np.save(os.path.join(d, "norm_w_end.npy"), np.full((5, 1, 1, 1), 0.5))
    if a.dump_ops:
        np.savez(a.dump_ops, u0=base, f=base * 2.0, jG=base * 3.0)
    peak = 1.5e9 if a.dim == 3 else 1.6e8
    meta = dict(case=a.tag, run_label=a.case, dim=a.dim, law=a.law, coefficient=a.coef, N=a.N, dt=dt, span=a.span,
                CFL=0.5 * dt * 64, D=dt * rho, rho_Lcond=rho, exit_rule="ON", budget=19, lock_ok=True, peak_bytes=peak,
                rc=0, status="ok", fake_source=src, fake_source_N=best,
                measures=dict(end_state=dict(path=os.path.join(d, "end_state.npy"), sha256="fake", t=1.2 + a.span,
                                             finite=True), rho_Lcond=dict(rho=rho, converged=True)))
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("[fakechild] %s N %d law %s coef %r <- %s" % (a.case, a.N, a.law, a.coef, src), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
