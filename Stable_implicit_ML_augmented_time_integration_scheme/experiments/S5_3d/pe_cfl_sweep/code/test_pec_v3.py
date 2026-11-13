"""test_pec_v3.py -- laptop / ORCD-CPU tests of the 13 Nov additive fixes (no jax): pec_report_v3 on a g10p-format row
(rate key clean_rate, rejections only in the fallback reason), its all-blank q_map gate, and pec_body_v2's refusal of
a comma-split PEC_CASES (a stray KH / TGV variable)."""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pec as P  # noqa: E402
import pec_report_v3 as V3  # noqa: E402

R = []


def ok(name, cond):
    R.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def g10p_row(N, rates, rejected_steps, key="clean_rate"):
    steps = []
    for i, rs in enumerate(rates):
        if i in rejected_steps:
            steps.append(dict(i=i, t=0.01 * i, kind="three_step_substep_fallback", fell_back=True,
                              fallback_reason="StepFail: v3: the attempt was rejected (rate_gt1); no retry",
                              attempt_reason="StepFail: v3: the attempt was rejected (rate_gt1); no retry",
                              attempts=[dict(attempt="main", passes=[dict(k=0, d=1.0)] + [
                                  {"k": k + 1, "d": 0.1, key: q} for k, q in enumerate(rs)])],
                              pieces=[dict(npass=3, ok=True, d=[1.0, 0.3, 0.09], D=[1.0, 0.3, 0.09], rates=[0.3, 0.3],
                                           depth=1, h=0.005, t0=0.0)]))
        else:
            steps.append(dict(i=i, t=0.01 * i, kind="three_step", fell_back=False, fallback_reason=None,
                              attempts=[dict(attempt="main", passes=[dict(k=0, d=1.0)] + [
                                  {"k": k + 1, "d": 0.1, key: q, "test": "floor" if k == len(rs) - 1 else ""}
                                  for k, q in enumerate(rs)])], pieces=[]))
    return dict(case="PT5_64", N=N, arm_id="g10p_plain__T29000", arm="g10p_plain", dt=0.01, status="ok", completed=True,
                steps_detail=steps, counters=dict(n_reject_rate_gt1=0, n_reject_cap=0), lean_monitor={},
                err_T_rel_l2=1e-8, err_T_scheme_norm=2e-8)


def setup_tree(d, rows):
    import numpy as np  # noqa: F401
    dx = [1.0 / 64] * 3
    h = 3e-5
    W = P.round_half_up(0.816 / h)
    table = P.rung_rows(W * h, h, 90.0, 2.0, dx)
    rec = dict(label="PT5_64", case_family="TGV", row=5, kappa0=1.242, dx=dx, cfl_table=table,
               rungs=P.unique_ns(table), window=W, h_rk3=h, T_window=W * h, pi_start=P.pi_of(90.0, 2.0, dx),
               acfl_per_dt=90.0, kappa_max_cv_start=2.0, complete=True)
    os.makedirs(os.path.join(d, "cases", "PT5_64"), exist_ok=True)
    json.dump(rec, open(os.path.join(d, "cases", "PT5_64", "setup.json"), "w"))
    for i, r in enumerate(rows):
        r["N"] = table[i]["N"]
        p = os.path.join(d, "out", "json", "camp", "runs", r["arm_id"], "PT5_64_N%04d.json" % r["N"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(r, open(p, "w"))
    return rec


def main():
    d = tempfile.mkdtemp(prefix="pec_v3_")
    try:
        good = g10p_row(0, [[0.3, 0.2, 0.25]] * 6, set())
        bad = g10p_row(0, [[1.4, 1.6]] * 6, {0, 1, 2, 3, 4, 5})
        setup_tree(d, [good, bad])
        rc = V3.main(["--out", d + "/out", "--case-root", d + "/cases", "--price-root", d + "/prices"])
        cells = list(csv.DictReader(open(os.path.join(d, "out", "tables_v3", "cells_all_columns.csv"))))
        by = {int(c["N"]): c for c in cells}
        cg, cb = by[good["N"]], by[bad["N"]]
        ok("v3 rc 0, two cells, tables in tables_v3 (old tables untouched)", rc == 0 and len(cells) == 2
           and not os.path.exists(os.path.join(d, "out", "tables")))
        ok("q from clean_rate: q_map 0.25 (median of the attempt medians), pass-1 median 0.3 (%s, %s)" % (
            cg.get("q_map"), cg.get("q_pass1_median")), abs(float(cg["q_map"]) - 0.25) < 1e-12
           and abs(float(cg["q_pass1_median"]) - 0.3) < 1e-12)
        ok("clean cell: 0 rejections -> strict + rate 'HERM enough'", cg["rejections_rate_gt1"] == "0"
           and cg["verdict_strict"] == "HERM enough" and cg["verdict_rate"] == "HERM enough")
        ok("rejecting cell: 6 rate>1 rejections from the fallback reasons (stored counter %s) -> net needed" % (
            cb.get("counter_reject_rate_gt1_as_stored")), cb["rejections_rate_gt1"] == "6"
           and cb["counter_reject_rate_gt1_as_stored"] == "0" and cb["verdict_strict"] == "net needed"
           and float(cb["fallback_frac_v3"]) == 1.0)
        ok("pieces without a gate: q from the piece rates (median 0.3)", abs(float(cb["q_pieces_median"]) - 0.3) < 1e-12)
        # the gate: a row whose rate key nobody knows -> every q_map blank -> exit 3
        d2 = tempfile.mkdtemp(prefix="pec_v3b_")
        try:
            setup_tree(d2, [g10p_row(0, [[0.3, 0.2]] * 4, set(), key="unknown_rate_key")])
            import importlib
            importlib.reload(V3.PR)
            importlib.reload(V3)
            rc2 = V3.main(["--out", d2 + "/out", "--case-root", d2 + "/cases", "--price-root", d2 + "/prices"])
            ok("GATE: every q_map blank -> exit 3 (rc %s)" % rc2, rc2 == 3)
        finally:
            shutil.rmtree(d2, ignore_errors=True)
        # the comma split: pec_body_v2 refuses a stray KH / TGV variable before anything else
        bv = open(os.path.join(HERE, "pec_body_v2.sh")).read()
        ok("pec_body_v2: refuses a stray KH / TGV variable, then sources the unchanged pec_body.sh",
           'for v in KH TGV' in bv and "exit 4" in bv and "pec_body.sh" in bv)
        sh = shutil.which("bash")
        if sh:
            env = dict(os.environ, KH="", PEC_CASES="TGV", S5_CODE_ROOT=d + "/none")
            o = subprocess.run([sh, os.path.join(HERE, "pec_body_v2.sh")], capture_output=True, text=True, env=env)
            ok("pec_body_v2 run with KH set (the comma-split symptom): exit 4, nothing sourced (rc %s)" % o.returncode,
               o.returncode == 4 and "comma" in o.stdout)
        s2 = open(os.path.join(os.path.dirname(HERE), "pec2.slurm")).read()
        ok("pec2.slurm sources pec_body_v2.sh with the 12-node exclude", "pec_body_v2.sh" in s2 and "node3205" in s2)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    n = sum(1 for _, v in R if v)
    print("== test_pec_v3 %d/%d" % (n, len(R)), flush=True)
    return 0 if n == len(R) else 1


if __name__ == "__main__":
    sys.exit(main())
