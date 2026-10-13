"""X1: pair every variant cell with its laptop base cell (same case, M) and print / save the comparison.
Consistency checks per cell: f_total = f_start + f_steps; sum of step n_f = f_steps; f-law per step (variant's c_v);
completed cells carry a finite end error; ratios recomputed here from the stored totals.
Also: the laptop base vs the GPU Stage-0 cell of the same id (E31 results/S/entries/OURS__<case>__x<M>__base.json):
passes / inner / n_f per step must coincide (CPU vs GPU round-off only).  Output: results/compare.json + stdout."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
X1 = os.path.dirname(HERE)
E31 = os.path.join(os.path.dirname(X1), "E31_lock_scheme", "results")


def load(p):
    return json.load(open(p))["row"]


def summ(r):
    t = r["totals"]
    st = r.get("steps") or []
    return {"status": r.get("status"), "completed": r.get("completed"), "steps": t["steps_done"],
            "f_start": t["f_start"], "f_steps": t["f_steps"], "f_total": t["f_total"],
            "wall_total_s": t["wall_total_s"], "passes": t["passes"], "inner": t["inner_its"],
            "cg_per_Minv": t.get("heat_cg_per_Minv"), "n_Minv": t.get("n_Minv"), "heat_cg": t.get("heat_cg_its_r2"),
            "err_end": r.get("err_end"), "clauses": t.get("clauses"), "deferred": t.get("deferred_passes"),
            "f_law": "%d/%d" % (t["f_law"]["held"], t["f_law"]["checked"]),
            "consistency": r.get("consistency"), "dt": r.get("dt"), "M": r.get("M"),
            "acoustic_cfl_max": r.get("acoustic_cfl_max"), "h": r.get("h_unit"), "dx": (r.get("dx") or [None])[0],
            "window_units": r.get("window_units"), "fail": r.get("fail_clause"),
            "minv_s": sum(float(s.get("Minv_s") or 0) for s in st), "wall_steps_s": t["wall_steps_s"]}


def gpu_identity(case, M, rb):
    p = os.path.join(E31, "S", "entries", "OURS__%s__x%s__base.json" % (case, M))
    if not os.path.exists(p):
        return None
    g = load(p)
    a = [(s["passes"], s["inner_its_per_pass"], s["n_f"]) for s in (rb.get("steps") or [])]
    b = [(s["passes"], s["inner_its_per_pass"], s["n_f"]) for s in (g.get("steps") or [])]
    n = min(len(a), len(b))
    same = sum(1 for i in range(n) if a[i] == b[i])
    first = next((i for i in range(n) if a[i] != b[i]), None)
    return {"steps_compared": n, "identical_steps": same,
            "first_diff_step_j": (rb["steps"][first]["j"] if first is not None else None),
            "gpu_f_total": g["totals"]["f_total"], "laptop_f_total": rb["totals"]["f_total"]}


def main():
    ents = {}
    for p in glob.glob(os.path.join(X1, "results", "entries", "X1__*.json")):
        _, case, mt, var = os.path.basename(p)[:-5].split("__")
        ents[(case, mt, var)] = load(p)
    out = []
    for (case, mt, var), r in sorted(ents.items()):
        if var == "base":
            continue
        b = ents.get((case, mt, "base"))
        row = {"case": case, "M": mt[1:], "variant": var, "arm": summ(r), "base": summ(b) if b else None}
        if b:
            A, B = row["arm"], row["base"]
            row["ratio"] = {"f_total": A["f_total"] / B["f_total"], "wall_total": A["wall_total_s"] / B["wall_total_s"],
                            "err_end": (A["err_end"] / B["err_end"]) if (A["err_end"] and B["err_end"]) else None,
                            "heat_cg_total": (A["heat_cg"] / B["heat_cg"]) if (A["heat_cg"] and B["heat_cg"]) else None,
                            "minv_wall": (A["minv_s"] / B["minv_s"]) if B["minv_s"] else None}
        out.append(row)
    ids = {}
    for (case, mt, var), r in ents.items():
        if var == "base":
            ids["%s x%s" % (case, mt[1:])] = gpu_identity(case, mt[1:], r)
    json.dump({"pairs": out, "base_vs_gpu": ids, "base": {"%s x%s" % (c, m[1:]): summ(r) for (c, m, v), r in
                                                         ents.items() if v == "base"}},
              open(os.path.join(X1, "results", "compare.json"), "w"), indent=1)
    print("%-9s %4s %-7s | %-44s | %-44s | ratios f / wall / err" % ("case", "M", "arm", "base: f, wall, err, passes, inner, cg/M",
                                                               "arm: f, wall, err, passes, inner, cg/M"))
    for x in out:
        def s(d):
            if d is None:
                return "-"
            e = "%.4g" % d["err_end"] if d["err_end"] else str(d["status"])
            return "%5d %6.0fs %10s %3d %4d %5.1f" % (d["f_total"], d["wall_total_s"], e, d["passes"], d["inner"],
                                                    d["cg_per_Minv"] or 0)
        rt = x.get("ratio") or {}
        print("%-9s %4s %-7s | %-44s | %-44s | %s / %s / %s" % (
            x["case"], x["M"], x["variant"], s(x["base"]), s(x["arm"]),
            "%.3f" % rt["f_total"] if rt else "-", "%.3f" % rt["wall_total"] if rt else "-",
            "%.4f" % rt["err_end"] if rt.get("err_end") else "-"))
    print("base vs GPU Stage-0:", json.dumps(ids, indent=0))


if __name__ == "__main__":
    main()
