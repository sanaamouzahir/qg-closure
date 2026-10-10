"""E29 GPU tables from results/GPU/entries (fetched by fetch_e29.sh):
  (1) per cell: arm, M, dt, acoustic CFL, steps done / planned, error at the window end, raw f and wall s of the RK3 start
      interval / the scheme steps / the total, passes, inner iterations, stop clauses, inner-cap hits, partition, node;
  (2) comparators on the same window: RK3 at h_RK3 (and the corrected split where run);
  (3) cost at TARGET error (one row per target): the cheapest run of each method whose window-end error <= target,
      two columns for our scheme: start included / start excluded (C1 / coordinator rule 2026-10-10).
Usage: python p9_gpu_tables.py [CASE ...]  -> results/GPU/tables_<CASE>.md"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
ENT = os.path.join(E29, "results", "GPU", "entries")
TARGETS = (1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4)


def load(p):
    try:
        d = json.load(open(p))
        r = d["row"]
        r["_partition"], r["_node"] = d.get("partition"), d.get("node")
        return r
    except Exception:
        return None


def cell_rows(case, K, cflh):
    out = []
    for p in sorted(glob.glob(os.path.join(ENT, "E29__%s__x*.json" % case))):
        r = load(p)
        if r is None:
            continue
        b = os.path.basename(p)[:-5].split("__")
        M, arm = int(b[2][1:]), b[3]
        t = r.get("totals") or {}
        ss = r.get("steps") or []
        errs = {int(k): v for k, v in (r.get("errs") or {}).items()}
        f_steps = sum(int(s.get("n_f") or 0) for s in ss)
        w_steps = sum(float(s.get("wall_s") or 0.0) for s in ss)
        out.append({"arm": arm, "M": M, "dt": M * r.get("h_rk3", 0), "cfl": M * cflh, "status": r.get("status"),
                    "done": t.get("steps_done"), "planned": t.get("steps_planned"), "err": errs.get(K),
                    "f_start": t.get("f_raw_start"), "f_steps": f_steps, "f_total": t.get("f_raw_total"),
                    "w_start": t.get("wall_start_s"), "w_steps": w_steps, "w_total": t.get("wall_total_s"),
                    "passes": t.get("passes"), "inner": t.get("inner_its"), "caps": t.get("inner_cap_hits"),
                    "clauses": t.get("clauses"), "part": r.get("_partition"), "node": r.get("_node"),
                    "ac": r.get("ac_counts_per_step")})
    return sorted(out, key=lambda x: (x["M"], x["arm"]))


def fmt(x, f="%.3g"):
    return "-" if x is None else (f % x)


def main():
    cases = sys.argv[1:] or ["E29_TGV128", "E29_TGV128L"]
    for case in cases:
        prep = load(os.path.join(ENT, "PREP__%s.json" % case)) or {}
        cflh = prep.get("cfl_of_h") or 0.0
        rk3 = load(os.path.join(ENT, "RK3__%s.json" % case))
        K = None
        if rk3 and rk3.get("rows"):
            K = max(int(x["c"]) for x in rk3["rows"])
        K = K or {"E29_TGV128": 1200, "E29_TGV128L": 2400}.get(case)
        rows = cell_rows(case, K, cflh)
        md = ["# E29 GPU ladder: %s (window K = %d h_RK3, acoustic CFL of h_RK3 = %.4f)" % (case, K, cflh), "",
              "Error = production norm at the window end vs RK3 at h_RK3/4 (own reference). f = raw f-calls, wall = s.",
              "", "| M | CFL | arm | status | steps | error | f start / steps / total | wall start / steps / total | passes | inner | caps | clauses | partition / node |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in rows:
            md.append("| %d | %.2f | %s | %s | %s/%s | %s | %s / %s / %s | %s / %s / %s | %s | %s | %s | %s | %s / %s |" % (
                c["M"], c["cfl"], c["arm"], c["status"], c["done"], c["planned"], fmt(c["err"]),
                c["f_start"], c["f_steps"], c["f_total"], fmt(c["w_start"], "%.0f"), fmt(c["w_steps"], "%.0f"),
                fmt(c["w_total"], "%.0f"), c["passes"], c["inner"], c["caps"], c["clauses"], c["part"], c["node"]))
        comp = []
        if rk3 and rk3.get("rows"):
            last = [x for x in rk3["rows"] if int(x["c"]) == K][0]
            comp.append(("RK3 at h_RK3", last["err"], last["f_calls_cum"], last["wall_cum_s"]))
        for p in sorted(glob.glob(os.path.join(ENT, "SPLIT__%s__x*.json" % case))):
            r = load(p)
            if r and r.get("errs"):
                e = {int(k): v for k, v in r["errs"].items()}.get(K)
                t = r.get("totals") or {}
                comp.append(("split %s" % os.path.basename(p).split("__")[2], e, t.get("f_raw_total"), t.get("wall_total_s")))
        md += ["", "## Comparators on the same window", "", "| method | error at K | raw f | wall s |", "|---|---|---|---|"]
        for nm, e, f, w in comp:
            md.append("| %s | %s | %s | %s |" % (nm, fmt(e), f, fmt(w, "%.0f")))
        md += ["", "## Cost at target error (cheapest run with window-end error <= target; f / wall s)", "",
               "| target | RK3 at h | split | base (start incl.) | base (steps only) | ac k=2 (incl.) | ac k=2 (steps) | ack1 (incl.) | ack1 (steps) |",
               "|---|---|---|---|---|---|---|---|---|"]
        for tg in TARGETS:
            def best(cands, kf, kw):
                ok = [c for c in cands if c.get("err") is not None and c["err"] <= tg and c.get(kf) is not None]
                if not ok:
                    return "-"
                b = min(ok, key=lambda c: c[kf])
                return "%d / %.0f (M %s)" % (b[kf], b[kw] or 0, b.get("M", ""))
            rk = [{"err": e, "f": f, "w": w} for nm, e, f, w in comp if nm.startswith("RK3")]
            sp = [{"err": e, "f": f, "w": w} for nm, e, f, w in comp if nm.startswith("split")]
            cells = {a: [c for c in rows if c["arm"] == a and c["status"] == "ok"] for a in ("base", "ac", "ack1")}
            md.append("| %.0e | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                tg, best(rk, "f", "w"), best(sp, "f", "w"), best(cells["base"], "f_total", "w_total"),
                best(cells["base"], "f_steps", "w_steps"), best(cells["ac"], "f_total", "w_total"),
                best(cells["ac"], "f_steps", "w_steps"), best(cells["ack1"], "f_total", "w_total"),
                best(cells["ack1"], "f_steps", "w_steps")))
        os.makedirs(os.path.join(E29, "results", "GPU"), exist_ok=True)
        open(os.path.join(E29, "results", "GPU", "tables_%s.md" % case), "w", encoding="utf-8", newline="\n").write(
            "\n".join(md) + "\n")
        print("\n".join(md))


if __name__ == "__main__":
    main()
