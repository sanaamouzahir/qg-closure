"""j4_prep8.py -- J4a step 2 (TO_LANE_012 A4): the plan of the records of ONE case (TGVk0p8_64) that the existing
prepared folders do not hold, in Test 2's memmap layout, in a NEW folder, so that t2_prep.py's 'case' command
(unchanged, one GPU process) fills them exactly as it filled the other cases:
    --which first   sel pick 'first'  (Test 2's first gate-open records; only if run_2 does not hold the case)
    --which later   sel pick 'random' (the later iterations, as hn_prep.py planned them for J1)
hn_prep.py / t2_prep.py 'plan' cannot be called for it (hn_common seals the case; t2 plan takes every case), so the
plan is written here with their own row builder (t2_core.plan_rows).
A SIZE REPORT is printed and written (size_report.json) BEFORE any array is created; above --max-gb (20) nothing is
written: rc 7.  A missing record / step file (e.g. one that lived in the deleted data_r1 / data_r2) stops with its name.
    python j4_prep8.py --data D --sel S --run NEWRUN --case TGVk0p8_64 --which later [--max-gb 20] [--other-bytes n]"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402

sys.path.insert(0, os.path.join(JC.S5, "test2_net_first_gate_20261125"))
import t2_core as C  # noqa: E402

PICK = dict(first="first", later="random")
RC_SIZE = 7


def records(index_rows, sel_rows, case, which):
    pick = {(p["case"], str(int(p["rung"])), str(int(p["n"])), str(int(p["k"]))): p["pick"] for p in sel_rows}
    out = []
    for r in index_rows:
        if r["case"] != case:
            continue
        pk = pick.get((r["case"], str(int(r["rung"])), str(int(r["n"])), str(int(r["k"]))))
        if pk not in ("first", "random"):
            raise SystemExit("j4_prep8: record %s has no net-off pick" % r["rid"])
        if pk == PICK[which]:
            out.append(r)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--sel", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--case", default="TGVk0p8_64")
    p.add_argument("--which", required=True, choices=sorted(PICK))
    p.add_argument("--max-gb", type=float, default=20.0)
    p.add_argument("--other-bytes", type=float, default=0.0, help="bytes of the other new record folder of this job")
    a = p.parse_args(argv)
    if JC.is_sealed(a.case):
        raise SystemExit("j4_prep8: %s is sealed: never read" % a.case)
    if os.path.exists(os.path.join(a.run, "plan.json")):
        print("j4_prep8: plan exists already (%s)" % a.run, flush=True)
        return 0
    recs = records(C.read_csv(os.path.join(a.data, "record_index.csv")), C.read_csv(a.sel), a.case, a.which)
    if not recs:
        raise SystemExit("j4_prep8: %s/record_index.csv holds no '%s' record of %s: STOP" % (a.data, PICK[a.which], a.case))
    for r in recs:
        for f in (r["rec_file"], r["step_file"]):
            if not os.path.exists(os.path.join(a.data, f)):
                raise SystemExit("j4_prep8: %s needs %s, which is missing under %s (data_r1 / data_r2 are deleted): STOP"
                                 % (r["rid"], f, a.data))
    rows, cnt = C.plan_rows(recs)
    shp = tuple(np.shape(np.load(os.path.join(a.data, rows[0]["rec_file"]))["u"]))
    if len(shp) != 4 or shp[0] != 5:
        raise SystemExit("j4_prep8: u shape %s" % (shp,))
    cell = int(np.prod(shp[1:]))
    need = sum(cnt.values()) * cell * (19 * 4 + 5 * 8)
    os.makedirs(a.run, exist_ok=True)
    free = shutil.disk_usage(a.run).free
    rep = dict(case=a.case, which=a.which, records=len(rows), fit=cnt["fit"], held=cnt["held"], grid=list(shp[1:]),
               bytes=need, gb=need / 1e9, other_gb=a.other_bytes / 1e9, total_gb=(need + a.other_bytes) / 1e9,
               max_gb=a.max_gb, free_gb=free / 1e9, run=a.run, ok=(need + a.other_bytes) <= a.max_gb * 1e9)
    print("j4_prep8 SIZE REPORT (before writing): %s %s records %d (fit %d, held %d), %.2f GB (+ %.2f GB other = %.2f GB; "
          "limit %.0f GB; %.1f GB free)" % (a.case, a.which, len(rows), cnt["fit"], cnt["held"], need / 1e9,
                                            a.other_bytes / 1e9, rep["total_gb"], a.max_gb, free / 1e9), flush=True)
    with open(os.path.join(a.run, "size_report.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    if not rep["ok"]:
        print("j4_prep8: above %.0f GB: STOP, nothing written" % a.max_gb, flush=True)
        return RC_SIZE
    if free < 1.2 * need:
        raise SystemExit("j4_prep8: %.1f GB free < 1.2 x %.1f GB: STOP" % (free / 1e9, need / 1e9))
    for sp, n in cnt.items():
        for name, ch, dt in (("x19", 19, np.float32), ("t", 5, np.float64)):
            pth = os.path.join(a.run, "%s_%s.npy" % (name, sp))
            if os.path.exists(pth):
                raise SystemExit("j4_prep8: %s exists (never overwritten): STOP" % pth)
            np.lib.format.open_memmap(pth, mode="w+", dtype=dt, shape=(n, ch) + shp[1:]).flush()
    C.write_csv(os.path.join(a.run, "index.csv"), rows)
    with open(os.path.join(a.run, "plan.json"), "w") as fh:
        json.dump(dict(n=cnt, shape=list(shp), bytes=need, free_bytes=free, cases=[a.case], data=a.data, sel=a.sel,
                       records="sel pick '%s' of %s" % (PICK[a.which], a.case), split="held = step n % 5 == 0"), fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
