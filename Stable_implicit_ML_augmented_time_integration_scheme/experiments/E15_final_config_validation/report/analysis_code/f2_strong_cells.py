"""T2/T6 (FINAL): strong heater 128^3 per-cell step statistics, arms a, c and E12 arm a.
Population: every new-scheme step of each march (no filtering). Output: f2_strong_cells.out"""
from e15local import *
from collections import Counter
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
for M in (10, 20, 50, 90, 450, 1000):
    for lab, eid, base in (("a", "NEW|H1_128|x%d|a" % M, RES), ("c", "NEW|H1_128|x%d|c" % M, RES), ("E12a", "NEW|H1_128|x%d|a" % M, E12RES)):
        r = row(eid, base)
        if r is None:
            continue
        st = r["steps"]
        gg = [s["G_final_over_G0"] for s in st]
        ga = [gabs(s) for s in st]
        g0 = [s["G0"] for s in st]
        ps = [s["passes"] for s in st]
        dl = [s["d_per_pass"][-1] for s in st if s.get("d_per_pass")]
        cl = Counter(s["stop_fired"] for s in st)
        errs = [(s["j"], s["err"]) for s in st if s.get("err") is not None]
        fsum = sum(s["fcount"] for s in st)
        P("M=%d arm=%s steps=%d clauses=%s passes min/med/max=%d/%g/%d" % (M, lab, len(st), dict(cl), min(ps), med(ps), max(ps)))
        P("   G/G0 acc min/med/max = %s / %s / %s ; abs G acc med %s sum %s ; G0 med %s ; last d med %s sum %s" % (
            fmt(min(gg)), fmt(med(gg)), fmt(max(gg)), fmt(med(ga)), fmt(sum(ga)), fmt(med(g0)), fmt(med(dl) if dl else None), fmt(sum(dl) if dl else None)))
        P("   err at T_end %s (j=%d) ; fcount sum steps %.1f ; err first checkpoints %s" % (fmt(errs[-1][1]), errs[-1][0], fsum, [(j, fmt(e)) for j, e in errs[:4]]))
        # E1 steps: accepted G/G0
        e1 = [s["G_final_over_G0"] for s in st if s["stop_fired"] == "E1"]
        if e1:
            P("   E1-accepted steps: %d, G/G0 min/med/max %s/%s/%s" % (len(e1), fmt(min(e1)), fmt(med(e1)), fmt(max(e1))))
open("f2_strong_cells.out", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
