"""E31 lane K: spec v2.2 §4.3(b) ramp-cell re-check of every K Stage-0 production cell, read from the step logs (no rerun).
(a) e_est (accepted e_raw of each step) on the first four steps at Δt against the following four: a jump by more than a
    factor 10 between consecutive steps flags the uniform-spacing formula;
(b) the first step at Δt against the second: mean inner iterations per pass more than 2× higher, or ‖G1‖/‖G0‖ more than
    10× worse, flags the kept space.
Cells with fewer than two Δt steps are listed with what they have.  Markdown to stdout.
    python k_recheck.py
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ENT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "K", "entries")


def g(x):
    return "%.3g" % x if isinstance(x, (int, float)) else "—"


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(ENT, "OURS__*__base*.json"))):
        eid = os.path.basename(p)[:-5].replace("__", "|")
        opts = eid.split("|")[3].split("+")[1:]
        if any(o not in ("weno5z",) for o in opts):        # Stage-0 production cells only (no +conv, +lim, starters)
            continue
        r = json.load(open(p))["row"]
        steps = [s for s in r.get("steps", []) if not s.get("failed")]
        e = [s.get("e_raw_final") for s in steps[:8]]
        flags, jumps = [], []
        for i in range(1, len(e)):
            if e[i] and e[i - 1]:
                q = max(e[i] / e[i - 1], e[i - 1] / e[i])
                jumps.append(q)
                if q > 10:
                    flags.append("e_est jump %.1f× between Δt steps %d and %d" % (q, steps[i - 1]["j"], steps[i]["j"]))
        s2 = None
        if len(steps) >= 2:
            a, b = steps[0], steps[1]

            def inner(s):
                ip = s.get("inner_its_per_pass") or []
                return sum(ip) / len(ip) if ip else None

            def g1(s):
                G = s.get("G_norms_true") or []
                return G[1] / s["G0"] if len(G) > 1 and s.get("G0") else None
            ia, ib, ga, gb = inner(a), inner(b), g1(a), g1(b)
            s2 = (ia, ib, ga, gb)
            if ia and ib and ia > 2 * ib:
                flags.append("first Δt step inner/pass %.2g vs %.2g" % (ia, ib))
            if ga and gb and ga > 10 * gb:
                flags.append("first Δt step ‖G1‖/‖G0‖ %.2g vs %.2g" % (ga, gb))
        rows.append((eid, r.get("recon_arm"), r.get("status"), len(steps), max(jumps) if jumps else None, s2, flags))
    print("| cell | arm | status | accepted Δt steps | max consecutive e_est ratio (first 8 Δt steps) | first vs second Δt step: "
          "inner/pass; ‖G1‖/‖G0‖ | flags |\n|---|---|---|---|---|---|---|")
    for eid, arm, st, n, mj, s2, fl in rows:
        print("| %s | %s | %s | %d | %s | %s | %s |" % (eid, arm, st, n, g(mj),
                                                    "%s vs %s; %s vs %s" % tuple(g(x) for x in s2) if s2 else "fewer than 2 Δt steps",
                                                    "; ".join(fl) or "none"))
    nf = sum(1 for x in rows if x[6])
    print("\n%d cells read, %d flagged." % (len(rows), nf))


if __name__ == "__main__":
    main()
