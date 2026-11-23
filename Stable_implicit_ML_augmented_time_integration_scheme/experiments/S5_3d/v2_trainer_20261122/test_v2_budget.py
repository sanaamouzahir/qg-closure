"""test_v2_budget.py -- the scratch byte-budget guard (job 30153455, Errno 122 mid-B_gen) on the REAL v2_budget, v2_stageb.gen
and v2_job.stat_ok / pack; the solver side of gen (twin run, capture, u*, scalars) is stubbed with small synthetic
arrays (test input only, no solver, no jax):
 (a) budget arithmetic: cap = bytes(RUN/data*) + (free - margin) GB; non-data folders not counted; free <= margin refused;
 (b) a requeue of the same job with the same figures keeps the cap; a new figure re-measures;
 (c) gen under a cap that fits 3 of 5 steps: exit 8, budget_stop at step 4, exactly 3 step files and 3 records written,
     no index part; stat_ok -> NOT done (rerun);
 (d) the rerun under a larger figure completes (exit 0, 5 steps, index part) and rewrites the same file names (no growth
     beyond the 5 steps' bytes);
 (e) a task starting with no room writes nothing (exit 8, no twin run);
 (f) a real quota OSError (EDQUOT) mid-task -> budget_stop, exit 8, not a target failure; main's stat write survives;
 (g) v2_job.pack refuses without V2_GEN_FREE_GB (rc 6, no budget file).
    python -B test_v2_budget.py"""
import argparse
import csv
import errno
import json
import os
import sys
import tempfile
import types

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_budget as VB  # noqa: E402
import v2_stageb as B  # noqa: E402
import v2_job as VJ  # noqa: E402
NF = [0]
NU = 1.0e-3
FL = 3.0e-10 * NU
CASE, RUNG = "TGVk0p1_64", 142
STEPS = [3, 5, 7, 9, 11]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def wcsv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup(run):
    sel = os.path.join(run, "sel")
    os.makedirs(sel)
    wcsv(os.path.join(sel, "selected_steps.csv"),
         [dict(case=CASE, flow="TGV", kappa0="0.1", rung=RUNG, n=n, **{"class": "S"}, split="FIT") for n in STEPS])
    wcsv(os.path.join(sel, "selected_passes_netoff.csv"),
         [dict(case=CASE, rung=RUNG, n=n, k=1, seed=n) for n in STEPS])
    cen = os.path.join(run, "census.csv")
    wcsv(cen, [dict(case=CASE, rung=RUNG, n=n, d_over_floor=json.dumps([10.0, 5.0]), passes=3, reject_pass="")
               for n in STEPS])
    return sel, cen


def stubs(raise_at=None, ran=None):
    """the solver side of gen (each a test stub with small arrays: S 3 x 80 kB, u 80 kB)"""
    rng = np.random.default_rng(0)
    box = dict(sch=object(), err=None, caps={})
    for n in STEPS:
        u = rng.standard_normal(10000)
        box["caps"][n] = dict(nu=NU, S=dict(u=rng.standard_normal(10000), f=rng.standard_normal(10000),
                                            fm=rng.standard_normal(10000), t=0.5), u_last=None, h=0.01, dt=0.01,
                              u0=u, e_ref=None, w=None,
                              keep={1: dict(u=u, d=rng.standard_normal(10000), d_prev=None, D_prev=None)},
                              passes=[dict(nd=10.0 * FL, nD=10.0 * FL, q=0.5), dict(nd=5.0 * FL, nD=5.0 * FL, q=0.5)])
    sys.modules["bn_aprime"] = types.SimpleNamespace(clean_parent_env=lambda: None, case_env=lambda c, k: {})
    sys.modules["nof_core"] = types.SimpleNamespace()
    sys.modules["v2_rec"] = types.SimpleNamespace(install=lambda K, f, pick=None: box)

    def run_twin(ns, cfg):
        if ran is not None:
            ran.append(ns.case)
        return 0
    sys.modules["bn_lock_run"] = types.SimpleNamespace(run=run_twin)
    sys.modules["v2_ops3d"] = types.SimpleNamespace(Ops3D=lambda s: None, TIGHT=1e-12)
    B.U.scheme_constants = lambda: None
    B.U.device_peak_bytes = lambda: None
    B.U.phi_forward = lambda ops, C, Sj, h, uk: (None, np.asarray(box["caps"][STEPS[0]]["keep"][1]["d"]), None)
    B.ops_dev = lambda a: None if a is None else np.asarray(a)
    B.class_v2 = lambda *a, **k: "S"
    B.scalars = lambda *a, **k: {}
    B.fd_map_residual = lambda *a, **k: 0.0
    B.label_ok = lambda ui: True
    calls = [0]

    def ustar(ops, C, sch, Sj, h, u0, cls, nu):
        calls[0] += 1
        if raise_at is not None and calls[0] == raise_at:
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        return np.asarray(u0), dict(res_over_nu=1e-13, method="picard", rule="picard")
    B.ustar = ustar
    return box


def files(data, sub):
    d = os.path.join(data, sub)
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def gen(run, sel, cen, data):
    return B.gen({}, sel, CASE, RUNG, data, os.path.join(data, "twin"), cen)


def main():
    B.START_NEED_BYTES = 1                               # the synthetic steps are ~0.8 MB, not 64^3
    # (a) / (b)
    run = tempfile.mkdtemp()
    os.makedirs(os.path.join(run, "data_r0", "steps"))
    os.makedirs(os.path.join(run, "jax_cache"))
    open(os.path.join(run, "data_r0", "steps", "x.npz"), "wb").write(b"0" * 1000)
    open(os.path.join(run, "jax_cache", "big"), "wb").write(b"0" * 5000)
    os.environ["SLURM_JOB_ID"] = "111"
    b = VB.set_budget(run, 2.0, 0.5)
    try:
        VB.set_budget(run, 0.5, 0.5)
        refused = False
    except ValueError:
        refused = True
    check("(a) cap = 1000 B + 1.5 GB (jax_cache not counted): %d; free <= margin refused %s"
          % (b["cap_bytes"], refused), b["base_bytes"] == 1000 and b["cap_bytes"] == int(1000 + 1.5e9) and refused)
    open(os.path.join(run, "data_r0", "steps", "y.npz"), "wb").write(b"0" * 3000)
    b2 = VB.set_budget(run, 2.0, 0.5)
    b3 = VB.set_budget(run, 3.0, 0.5)
    check("(b) requeue (same job, same figures) keeps the cap %s; a new figure re-measures (base %d)"
          % (b2["cap_bytes"] == b["cap_bytes"], b3["base_bytes"]),
          b2["cap_bytes"] == b["cap_bytes"] and b3["base_bytes"] == 4000 and b3["cap_bytes"] == int(4000 + 2.5e9))

    # (c) a cap that fits 3 of the 5 steps: each step writes ~0.64 MB (step file + record), the guard asks 0.8 MB
    #     (3 S arrays + 2 u + 5 u per record, 80 kB each): before step 3 2 x 0.64 + 0.8 = 2.08 <= 2.4, before step 4
    #     3 x 0.64 + 0.8 = 2.72 > 2.4
    run = tempfile.mkdtemp()
    sel, cen = setup(run)
    data = os.path.join(run, "data_r0")
    os.makedirs(data)
    os.environ["SLURM_JOB_ID"] = "222"
    stubs()
    VB.set_budget(run, (2.4e6 + 1e5) / 1e9, 1e5 / 1e9)
    code, st = gen(run, sel, cen, data)
    sd = os.path.join(data, "gen_stat")
    os.makedirs(sd, exist_ok=True)
    sp = os.path.join(sd, "%s_N%04d.json" % (CASE, RUNG))
    json.dump(st, open(sp, "w"), default=str)
    bs = st.get("budget_stop") or {}
    part = os.path.join(data, "index_parts", "%s_N%04d.csv" % (CASE, RUNG))
    check("(c) cap fits 3 of 5 steps: exit %s, stop at step %s, %d step files, %d records, index part %s, "
          "stat_ok %s, bytes %.2f MB <= cap %.2f MB"
          % (code, bs.get("at_step"), len(files(data, "steps")), len(files(data, "recs")), os.path.exists(part),
             VJ.stat_ok(sp), VB.run_bytes(run) / 1e6, bs.get("cap_bytes", 0) / 1e6),
          code == VB.RC_BUDGET and bs.get("at_step") == STEPS[3] and len(files(data, "steps")) == 3
          and len(files(data, "recs")) == 3 and not os.path.exists(part) and not VJ.stat_ok(sp)
          and VB.run_bytes(run) <= bs["cap_bytes"])
    b3 = VB.run_bytes(run)

    # (d) rerun under a larger figure (main's new confirmed free space)
    os.environ["SLURM_JOB_ID"] = "223"
    VB.set_budget(run, 1.0, 0.1)
    code, st = gen(run, sel, cen, data)
    json.dump(st, open(sp, "w"), default=str)
    b5 = VB.run_bytes(run)
    check("(d) rerun completes: exit %s, %d step files, %d records, index part %s, stat_ok %s, growth %.2f MB for 2 steps"
          % (code, len(files(data, "steps")), len(files(data, "recs")), os.path.exists(part), VJ.stat_ok(sp),
             (b5 - b3) / 1e6),
          code == 0 and len(files(data, "steps")) == 5 and len(files(data, "recs")) == 5 and os.path.exists(part)
          and VJ.stat_ok(sp) and b5 - b3 < 2 * 0.9e6)

    # (e) no room at start: nothing written, the twin is not run
    run = tempfile.mkdtemp()
    sel, cen = setup(run)
    data = os.path.join(run, "data_r0")
    os.makedirs(data)
    os.environ["SLURM_JOB_ID"] = "333"
    ran = []
    stubs(ran=ran)
    VB.set_budget(run, 2e-7, 1e-7)                      # 100 B of room
    B.START_NEED_BYTES = 1000
    code, st = gen(run, sel, cen, data)
    B.START_NEED_BYTES = 1
    check("(e) no room at start: exit %s, twin runs %d, files %d" % (code, len(ran), len(files(data, "steps"))),
          code == VB.RC_BUDGET and not ran and not files(data, "steps") and st.get("budget_stop"))

    # (f) a real quota OSError at the 2nd step (no budget file: the quota itself stops it)
    run = tempfile.mkdtemp()
    sel, cen = setup(run)
    data = os.path.join(run, "data_r0")
    os.makedirs(data)
    stubs(raise_at=2)
    code, st = gen(run, sel, cen, data)
    tf = [f for f in st.get("target_fail", []) if "quota" in str(f.get("why", "")).lower()]
    check("(f) EDQUOT at step 2: exit %s, budget_stop %s, %d step files, quota not counted as target failure %s"
          % (code, (st.get("budget_stop") or {}).get("why"), len(files(data, "steps")), not tf),
          code == VB.RC_BUDGET and "quota" in (st.get("budget_stop") or {}).get("why", "")
          and len(files(data, "steps")) == 1 and not tf)

    # (g) pack refuses without the free-space figure
    run = tempfile.mkdtemp()
    os.environ.pop("V2_GEN_FREE_GB", None)
    code = VJ.pack(argparse.Namespace(run=run), {}, os.path.join(run, "data_r0"))
    check("(g) pack without V2_GEN_FREE_GB: %s, no budget file %s"
          % (code, not os.path.exists(os.path.join(run, VB.BUDGET_FILE))),
          code == 6 and not os.path.exists(os.path.join(run, VB.BUDGET_FILE)))
    print("%d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
