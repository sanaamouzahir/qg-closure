"""X3 per-step operator-count tables (Sanaa 2026-10-15: "record CG iterations and operator applications per step").

Reads the fetched E31 entries (results/R/entries for the runner cells, results/DH/entries for the split cells) that carry
the per-step record (rec['x3_perstep'] / rows[j]['x3_perstep'], schema in x3_heatpc.py) and writes, per (case, rung,
arm): mean and max over the regular steps (ramp steps listed apart) and the FULL per-step series of every count.
    python x3_perstep_table.py [--res <E31 results dir>] [--out <dir>]      -> <out>/perstep_tables.md + .json
Arms: mgpc / chebpc (X3 preconditioners), pslog (production Jacobi, logged).  No reduction over NaN: every count is an
integer (or an exact binary fraction) from the record; a missing record is reported as missing, never as 0.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(EXP, "E31_lock_scheme", "results")
ARMS = ("mgpc", "chebpc", "pslog")
RUNNER_KEYS = [("newton_passes", lambda p: p["newton_passes"]),
               ("outer_krylov_its", lambda p: p["outer_krylov_its"]),
               ("n_Minv", lambda p: p["n_Minv"]),
               ("heat_solves", lambda p: p["heat"]["n_solves"]),
               ("heat_cg_its", lambda p: p["heat"]["cg_its"]),
               ("heat_S_cg", lambda p: p["heat"]["S_cg"]),
               ("heat_pc_apps", lambda p: p["heat"]["pc_apps"]),
               ("heat_S_pc", lambda p: p["heat"]["S_pc"]),
               ("heat_pc_fine_eq", lambda p: p["heat"]["pc_fine_eq"]),
               ("heat_fine_eq_total", lambda p: p["heat"]["fine_eq_total"]),
               ("pred_cg_its", lambda p: p["pred"]["cg_its"]),
               ("pred_S_cg", lambda p: p["pred"]["S_cg"]),
               ("n_L_exact", lambda p: p["jvp"]["n_L_exact"]),
               ("n_tan", lambda p: p["jvp"]["n_tan_exact_tangent"])]
SPLIT_KEYS = [("n_substeps", lambda p: p["n_substeps"]),
              ("cg_solves", lambda p: p["step"]["n_solves"]),
              ("cg_its", lambda p: p["step"]["cg_its"]),
              ("S_cg", lambda p: p["step"]["S_cg"]),
              ("pc_apps", lambda p: p["step"]["pc_apps"]),
              ("S_pc", lambda p: p["step"]["S_pc"]),
              ("pc_fine_eq", lambda p: p["step"]["pc_fine_eq"]),
              ("fine_eq_total", lambda p: p["step"]["fine_eq_total"])]


def arm_of(eid):
    p = eid.split("|")
    toks = p[3].split("+") if len(p) > 3 else []
    a = [t for t in toks if t in ARMS]
    return a[0] if a else None


def stats(xs):
    """mean / max over the recorded values; None entries (count absent in that step, e.g. n_tan without +e36) are
    excluded and counted; no NaN can occur (integers)."""
    v = [x for x in xs if x is not None]
    return {"n": len(v), "n_missing": len(xs) - len(v), "mean": (sum(v) / len(v)) if v else None,
            "max": max(v) if v else None}        # lesson-ok: L016 (integer / exact-binary counts, None filtered)


def load(d):
    out = []
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json"):
            try:
                out.append(json.load(open(os.path.join(d, fn))))
            except Exception as ex:                  # noqa: BLE001
                print("unreadable %s: %s" % (fn, ex))
    return out


def runner_cell(e):
    row = e["row"]
    regs = [s.get("x3_perstep") for s in row.get("steps") or []]
    ramps = [s.get("x3_perstep") for s in (row.get("start") or {}).get("ramp_steps") or []]
    if not any(regs) and not any(ramps):
        return None
    c = {"id": e["entry_id"], "status": row.get("status"), "err_end": row.get("err_end"),
         "n_steps": len(regs), "n_steps_missing_record": sum(1 for p in regs if p is None), "series": {}, "stats": {},
         "ramp_series": {}}
    good = [p for p in regs if p]
    for k, f in RUNNER_KEYS:
        c["series"][k] = [f(p) for p in good]
        c["stats"][k] = stats(c["series"][k])
        c["ramp_series"][k] = [f(p) for p in ramps if p]
    c["series"]["j"] = [p["j"] for p in good]
    c["series"]["dt_over_h"] = [p["dt_over_h"] for p in good]
    c["per_solve_its"] = [[s["its"] for s in p["heat"]["solves"]] for p in good]
    c["consistency_all_true"] = all(all(v in (True, None) for v in p["consistency"].values() if isinstance(v, bool)
                                        or v is None) for p in good)
    return c


def split_cell(e):
    row = e["row"]
    regs = [r.get("x3_perstep") for r in row.get("rows") or [] if "raw" in r]
    if not any(regs):
        return None
    good = [p for p in regs if p]
    c = {"id": e["entry_id"], "status": row.get("status"), "n_steps": len(regs),
         "n_steps_missing_record": sum(1 for p in regs if p is None), "series": {}, "stats": {}}
    for k, f in SPLIT_KEYS:
        c["series"][k] = [f(p) for p in good]
        c["stats"][k] = stats(c["series"][k])
    c["per_substep_cg_its"] = [[s["cg_its"] for s in p["substeps"]] for p in good]
    c["consistency_all_true"] = all(p["consistency"]["solve_its_equal_runner"] for p in good)
    return c


def md_table(cells, keys, title):
    L = ["## " + title, "", "| case | rung | arm | status | steps | " + " | ".join(k for k, _ in keys) + " |",
         "|" + "---|" * (5 + len(keys))]
    for c in cells:
        p = c["id"].split("|")
        vals = []
        for k, _ in keys:
            s = c["stats"][k]
            vals.append("-" if s["mean"] is None else "%.4g / %s" % (s["mean"], s["max"]))
        L.append("| %s | %s | %s | %s | %d | %s |" % (p[1], p[2], arm_of(c["id"]), c["status"], c["n_steps"],
                                                     " | ".join(vals)))
    L += ["", "Cells: mean / max over the regular steps.  Full per-step series in perstep_tables.json.", ""]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=RES)
    ap.add_argument("--out", default=os.path.join(EXP, "X3_numerics_lane", "report", "perstep"))
    a = ap.parse_args()
    run = [runner_cell(e) for e in load(os.path.join(a.res, "R", "entries"))
           if arm_of(e.get("entry_id", "")) and not e["entry_id"].startswith("SPL")]
    spl = [split_cell(e) for e in load(os.path.join(a.res, "DH", "entries"))
           if e.get("entry_id", "").startswith("SPL|") and arm_of(e["entry_id"])]
    run = sorted([c for c in run if c], key=lambda c: c["id"])
    spl = sorted([c for c in spl if c], key=lambda c: c["id"])
    os.makedirs(a.out, exist_ok=True)
    json.dump({"runner": run, "split": spl}, open(os.path.join(a.out, "perstep_tables.json"), "w"), indent=1)
    L = ["# X3 per-step CG iterations and operator applications", "",
         "S = heat-operator (degree-1 factor, one Lk) applications; pc = preconditioner; fine_eq = fine-matvec "
         "equivalents (multigrid levels weighted 8^-l).  Formulas and their verification: x3_heatpc.py "
         "solve_counts and PERSTEP_LOGGING_OK.", ""]
    L += md_table(run, RUNNER_KEYS, "Runner cells (per step)")
    L += md_table(spl, SPLIT_KEYS, "Split comparator (per step; per-substep series in the json)")
    open(os.path.join(a.out, "perstep_tables.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("%d runner cells, %d split cells -> %s" % (len(run), len(spl), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
