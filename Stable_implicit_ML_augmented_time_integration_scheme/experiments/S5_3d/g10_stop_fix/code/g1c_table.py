"""g1c_table.py -- the table of the short GPU check of the floor issue (Sanaa 8 Nov; no jax).  Per case x rung, both norms:
(1) g10s error against the old-rule row, (2) g10s error / tight-control error, (3) which test stopped pieces and full steps
and the final F(q)|D| against the floor, (4) errors against dt (adjacent-pair order), (5) passes and cost against the old
rule, (6) rejects, fallbacks and halvings against the old rule.  Written to md/G10_FLOOR_CHECK.md + csv/g1c_rows.csv."""
import argparse
import csv
import math
import os
import statistics as ST

import g1s as G
import g1s_report as GR

TIGHT = (("tight12", "g10s_tight12_plain"), ("tight11", "g10s_tight11_plain"))
NORMS = (("rel l2", "e_rel"), ("scheme", "e_sch"))


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def g(x, f="%.3g"):
    return f % x if fin(x) else "-"


def ratio(a, b):
    return a / b if fin(a) and fin(b) and b != 0 else None


def rejects(s):
    return sum(v for k, v in (s or {}).get("piece_stops", {}).items() if str(k).startswith("reject"))


def fq_stats(s):
    v = [p["FqD_over_nu"] for p in (s or {}).get("pieces", []) if p.get("ok") and fin(p.get("FqD_over_nu"))]
    return (ST.median(v), max(v)) if v else (None, None)


def full_bounds(r):
    """median bound F(q)|D| of the accepted full steps' last pass (absolute: nu is not stored for full steps)"""
    v = []
    for s in (r or {}).get("steps_detail") or []:
        at = s.get("attempts") or []
        if at and not s.get("fell_back") and at[-1].get("passes"):
            b = at[-1]["passes"][-1].get("bound")
            if fin(b):
                v.append(b)
    return ST.median(v) if v else None


def e_src(r):
    c = {}
    for s in (r or {}).get("steps_detail") or []:
        for a in s.get("attempts") or []:
            k = str(a.get("e_ref_src"))
            c[k] = c.get(k, 0) + 1
    return c


def verdict(x):
    if x is None:
        return "no control"
    return "stop no longer sets the error" if x <= 1.3 else "stop still sets the error"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root-hq", required=True)
    ap.add_argument("--price-root-lq", required=True)
    a = ap.parse_args(argv)
    from integrators.scheme import rhem3 as R3
    root = G.jroot(a.out)
    new = GR.rows_of(root, G.ARM)
    new.update(GR.rows_of(G.n2sf_rows_root(), G.ARM))    # KH / TGV: the retrain's gen rows (the same arm)
    tight = {k: GR.rows_of(root, arm) for k, arm in TIGHT}
    md = ["# g10s floor check", "",
          "g10s: F(q)|D| <= 0.1 e_ref or <= 1e-10 (1+|u^P|). Old rule: the lean g10_plain row. Tight control: g10s with the relative "
          "test off and the floor at 1e-12 (tight12) or 1e-11 (tight11). A blank control entry = that control has no finished row "
          "(see status). Every number is per case x rung; nothing pooled.", ""]
    rows = []
    for c, d in G.CASES.items():
        ctl = GR.rows_of(os.path.join(G.snap_root(a.out, d["run"]), "json", G.CAMP), G.CONTROL_ARM)
        pr = a.price_root_hq if d["job"] == "2" else a.price_root_lq
        Ns = sorted({N for (cc, N) in new if cc == c} | {N for t in tight.values() for (cc, N) in t if cc == c}, reverse=True)
        md += ["## %s" % c, "", "| N | dt/h_RK3 | status new | status tight12 | status tight11 | norm | g10s | old rule | g10s/old | tight12 | "
               "g10s/tight12 | tight11 | g10s/tight11 | reading |", "|" + "---|" * 14]
        S = {}
        for N in Ns:
            x = GR.summary(new.get((c, N)), R3, pr)
            y = GR.summary(ctl.get((c, N)), R3, pr)
            t12 = GR.summary(tight["tight12"].get((c, N)), R3, pr)
            t11 = GR.summary(tight["tight11"].get((c, N)), R3, pr)
            S[N] = (x, y, t12, t11)
            for nm, ek in NORMS:
                e = (x or {}).get(ek)
                o, a12, a11 = (y or {}).get(ek), (t12 or {}).get(ek), (t11 or {}).get(ek)
                r12, r11 = ratio(e, a12), ratio(e, a11)
                best = r12 if r12 is not None else r11
                md.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    N, g((x or y or t12 or t11 or {}).get("dt_over_h"), "%.4g"), (x or {}).get("status", "-"), (t12 or {}).get("status", "-"),
                    (t11 or {}).get("status", "-"), nm, g(e), g(o), g(ratio(e, o), "%.3f"), g(a12), g(r12, "%.3f"), g(a11), g(r11, "%.3f"),
                    verdict(best)))
                rows.append(dict(case=c, N=N, norm=nm, g10s=e, old=o, tight12=a12, tight11=a11, ratio_old=ratio(e, o), ratio12=r12, ratio11=r11))
        md += ["", "Stops, passes, cost, rejects (g10s / old rule):", "",
               "| N | full-step stops | e_ref source (attempts) | piece stops | F(q)|D|/nu median, max (pieces) | full-step bound median | passes | "
               "cost ratio | wall s | fallbacks | piece rejects | halvings | leaves |", "|" + "---|" * 13]
        for N in Ns:
            x, y, _t12, _t11 = S[N]
            fm, fx = fq_stats(x)
            r = new.get((c, N))
            ro = ctl.get((c, N))
            md.append("| %d | %s | %s | %s / %s | %s, %s | %s / %s | %s / %s | %s | %s / %s | %s / %s | %s / %s | %s / %s | %s |" % (
                N, (x or {}).get("step_stops", "-"), e_src(r), (x or {}).get("piece_stops", "-"), (y or {}).get("piece_stops", "-"), g(fm), g(fx),
                g(full_bounds(r)), g(full_bounds(ro)), g((x or {}).get("n_pass")), g((y or {}).get("n_pass")),
                g(ratio((x or {}).get("cost_head"), (y or {}).get("cost_head")), "%.3f"), g((x or {}).get("wall"), "%.0f"), g((y or {}).get("wall"), "%.0f"),
                g((x or {}).get("nsubfb")), g((y or {}).get("nsubfb")), rejects(x), rejects(y), (x or {}).get("halvings", "-"), (y or {}).get("halvings", "-"),
                (x or {}).get("leaves", "-")))
        md += ["", "Errors against dt (adjacent-pair order, g10s):", "", "| N pair | rel l2 order | scheme order |", "|---|---|---|"]
        Nm = [N for N in Ns if S[N][0]]
        for i in range(len(Nm) - 1):
            n1, n2 = Nm[i], Nm[i + 1]
            def od(ek):
                e1, e2 = S[n1][0].get(ek), S[n2][0].get(ek)
                return g(math.log(e2 / e1) / math.log(float(n1) / n2), "%.2f") if fin(e1) and fin(e2) and e1 > 0 and e2 > 0 else "-"
            md.append("| %d / %d | %s | %s |" % (n1, n2, od("e_rel"), od("e_sch")))
        md.append("")
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    with open(os.path.join(a.out, "md", "G10_FLOOR_CHECK.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "csv", "g1c_rows.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["case"])
        w.writeheader()
        w.writerows(rows)
    print("checktable: %d rows -> md/G10_FLOOR_CHECK.md" % len(rows))
    return 0
