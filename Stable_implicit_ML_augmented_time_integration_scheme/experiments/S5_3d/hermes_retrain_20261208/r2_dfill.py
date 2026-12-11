"""r2_dfill.py -- fill the D and acoustic-CFL columns of the retrain tables from the stored per-case values.
Display only: the r numbers are read unchanged from the eval CSVs; nothing is re-scored.

Per row (case, step count N):
  2-D / 3-D  D_window = dt_ref x rho(L_cond) at the record-window start (case level, dt_ref = SPAN / N_ref,
             N_ref = 123 x grid / 64);  D at N = D_window x N_ref / N;  CFL at N = cfl_N / N
             (cfl_N = acoustic CFL x N at the start state, max(c+|u|) dt / min dx).
  1-D        the case column shows rho; D at N = dt x rho (as stored per record); no CFL column value.
A value that no stored file holds is written "not recorded", never nan.
The numeric D column used by the aggregate table G stays the case-level D_window (as the gate and the run used).

usage: python r2_dfill.py RUN EVAL_DIRS(comma) OUT_EVAL_DIR OUT_TABLES_DIR VALUES.json"""
import json
import math
import os
import shutil
import sys

import r2_src as R
import r2_tables as T

NAMES = ["W_s0", "W_s1", "W_s2"]
CHAMP = "W_s2"


def g3(x):
    return "%.4g" % x


def grid_of(case):
    try:
        return int(case.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 64


def fill(rows, V):
    cases = V["cases"]
    for r in rows:
        c, d, N = r["case"], int(r["d"]), R.fnum(r["rung"])
        v = cases.get(c, {})
        if d == 1:
            rho = R.fnum(v.get("rho"))
            if math.isfinite(rho):
                r["D"] = repr(R.fnum(r["dt"]) * rho) if not math.isfinite(R.fnum(r["D"])) else r["D"]
                r["D_case_txt"] = "rho %s" % g3(rho)
                r["D_at_N_txt"] = g3(R.fnum(r["D"]))
            else:
                r["D_case_txt"] = r["D_at_N_txt"] = "not recorded"
            r["CFL_txt"] = "—"
            continue
        Dw = R.fnum(v.get("D_window", r["D"]))
        Nref = 123.0 * grid_of(c) / 64.0
        if math.isfinite(Dw):
            r["D"] = repr(Dw)
            r["D_case_txt"] = g3(Dw) + (" (estimate)" if v.get("D_kind") == "estimate" else "")
            r["D_at_N_txt"] = g3(Dw * Nref / N)
        else:
            r["D_case_txt"] = r["D_at_N_txt"] = "not recorded"
        cN = R.fnum(v.get("cfl_N"))
        r["CFL_txt"] = ("%.3f" % (cN / N)) if math.isfinite(cN) else "not recorded"
    return rows


def main(run, eval_dirs, out_eval, out_tables, values):
    V = json.load(open(values, encoding="utf-8"))
    os.makedirs(os.path.join(run, out_eval), exist_ok=True)
    for nm in ["zero", "baseline"] + NAMES:
        rows = []
        for ed in eval_dirs.split(","):
            p = os.path.join(run, ed, "%s.csv" % nm)
            if os.path.exists(p):
                rows += R.read_csv(p)
        rows = fill(rows, V)
        cols = list(rows[0].keys())
        for k in ("D_case_txt", "D_at_N_txt", "CFL_txt"):
            if k not in cols:
                cols.append(k)
        R.write_csv(os.path.join(run, out_eval, "%s.csv" % nm), rows, cols)
    od = os.path.join(run, out_tables)
    if os.path.exists(os.path.join(od, "TABLES.md")) and not os.path.exists(os.path.join(od, "TABLES_v1.md")):
        for f in os.listdir(od):
            b, e = os.path.splitext(f)
            shutil.copy2(os.path.join(od, f), os.path.join(od, "%s_v1%s" % (b, e)))
    notes = ["D and CFL columns (v2, %s): filled from the stored per-case values; r numbers unchanged from v1." % V.get("date", ""),
             "2-D/3-D: D_window = dt_ref x rho(L_cond) at the record-window start; D at N = D_window x N_ref / N "
             "(N_ref = 123 on 64^2, 246 on 128^2, 492 on 256^2); acoustic CFL at N = (CFL x N at the start state) / N.",
             "1-D: rho = max |eig| of L(u0); D at N = dt x rho. \"not recorded\" = no stored value exists.", "",
             "Sources: " + "; ".join("%s: %s" % kv for kv in V.get("sources", {}).items()), ""]
    T.write_all(run, NAMES, CHAMP, eval_dir=out_eval, out_dir=out_tables, notes=notes)


if __name__ == "__main__":
    main(*sys.argv[1:6])
