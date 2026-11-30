"""hn_prep.py -- HERMES night J1: the plan of the LATER-iteration records (sel pick 'random') of arm A, non-sealed cases,
in Test 2's memmap layout, so that t2_prep.py's 'case' command (unchanged, one GPU process per case) fills them:
x19_<split>.npy (n, 19, N, N, N) float32 and t_<split>.npy (n, 5, N, N, N) float64, split = Test 2's 'fit' / 'held'
(step n % 5), index.csv, plan.json.  The first gate-open records are Test 2's run_2 (read in place, never written).
A disk check first (free >= 1.2 x the bytes, else STOP).
    python hn_prep.py --data D --sel S --run LATER_RUN"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hn_common as H  # noqa: E402

sys.path.insert(0, os.path.join(H.S5, "test2_net_first_gate_20261125"))
import t2_core as C  # noqa: E402


def later_records(index_rows, sel_rows):
    pick = {(p["case"], str(int(p["rung"])), str(int(p["n"])), str(int(p["k"]))): p["pick"] for p in sel_rows}
    out = []
    for r in index_rows:
        if H.is_sealed(r["case"]):
            continue
        pk = pick.get((r["case"], str(int(r["rung"])), str(int(r["n"])), str(int(r["k"]))))
        if pk not in ("first", "random"):
            raise SystemExit("hn_prep: record %s has no net-off pick" % r["rid"])
        if pk == "random":
            out.append(r)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--sel", required=True)
    p.add_argument("--run", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.run, exist_ok=True)
    if os.path.exists(os.path.join(a.run, "plan.json")):
        print("hn_prep: plan exists already", flush=True)
        return 0
    rows, cnt = C.plan_rows(later_records(C.read_csv(os.path.join(a.data, "record_index.csv")), C.read_csv(a.sel)))
    z = np.load(os.path.join(a.data, rows[0]["rec_file"]))
    shp = tuple(np.shape(z["u"]))
    cell = int(np.prod(shp[1:]))
    need = sum(cnt.values()) * cell * (19 * 4 + 5 * 8)
    free = shutil.disk_usage(a.run).free
    if free < 1.2 * need:
        raise SystemExit("hn_prep: %.1f GB free < 1.2 x %.1f GB: STOP" % (free / 1e9, need / 1e9))
    for sp, n in cnt.items():
        for name, ch, dt in (("x19", 19, np.float32), ("t", 5, np.float64)):
            pth = os.path.join(a.run, "%s_%s.npy" % (name, sp))
            if os.path.exists(pth):
                raise SystemExit("hn_prep: %s exists (never overwritten): STOP" % pth)
            np.lib.format.open_memmap(pth, mode="w+", dtype=dt, shape=(n, ch) + shp[1:]).flush()
    C.write_csv(os.path.join(a.run, "index.csv"), rows)
    with open(os.path.join(a.run, "plan.json"), "w") as fh:
        json.dump(dict(n=cnt, shape=list(shp), bytes=need, free_bytes=free, cases=sorted({r["case"] for r in rows}),
                       data=a.data, sel=a.sel, records="sel pick 'random' (later iterations), sealed cases excluded",
                       split="held = step n % 5 == 0"), fh, indent=1)
    print("hn_prep: %d later records (fit %d, held %d), %.1f GB" % (len(rows), cnt["fit"], cnt["held"], need / 1e9),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
