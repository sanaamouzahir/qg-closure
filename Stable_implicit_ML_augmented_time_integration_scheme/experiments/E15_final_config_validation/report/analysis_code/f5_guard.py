"""T5 (FINAL): ruling proposal input. Per cell: max accepted ||G||/||G0|| (all steps; E1-accepted steps), and for the guard
'E1 may accept only if ||G_k|| <= c ||G0||', c in {1e-3, 1e-2, 1}: how many E1-accepted steps would be refused and an
estimate of the extra pass cost. Extra passes per refused step n = ceil(log(c/g)/log q), q = the step's own last true
contraction (StepR diagnostic contraction_per_pass), clipped to [1e-3, 0.9]; q >= 0.9 -> 'stall' (the floor rule would then
decide). f per extra pass = cell median of (f-count/passes) (an over-estimate: it includes the per-step overhead).
Population: every step of each named cell. Output: f5_guard.out"""
import math, os, glob
from e15local import *
CAS = {"Q1a_128": "weak heater 128³", "H1_128": "strong heater 128³", "B2_128": "shocked blast 128³",
       "B2_64": "shocked blast 64³", "TGVr_128": "Taylor–Green 128³"}
ARM = {"a": "item 2 on (adopted)", "c": "item 2 off (arm c)", "b": "blast, chord every pass (adopted)"}
CS = (1e-3, 1e-2, 1.0)
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
P("| case | Δt | arm | run | steps | E1 steps | max ‖G‖/‖G0‖ all steps | max on E1 steps | refused at c=1e-3: steps, extra passes (stall), extra f (% of march) | c=1e-2 | c=1 |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
def cellrows():
    for p in sorted(glob.glob(os.path.join(RES, "entries", "NEW__*.json"))) + sorted(glob.glob(os.path.join(RES, "entries", "LOCK__*.json"))):
        eid = os.path.basename(p)[:-5].replace("__", "|")
        parts = eid.split("|")
        kind, case, M = parts[0], parts[1], int(parts[2][1:])
        arm = parts[3] if len(parts) > 3 else ("b" if case.startswith("B2") else "a")
        r = row(eid)
        if kind == "NEW":
            st = r["steps"]
        else:
            st = [s["final_config"] for s in r["steps"]]
        yield case, M, arm, kind, st
rows = list(cellrows())
order = {"Q1a_128": 0, "H1_128": 1, "B2_128": 2, "B2_64": 3, "TGVr_128": 4}
rows.sort(key=lambda t: (order[t[0]], t[3] != "NEW", t[2], t[1]))
for case, M, arm, kind, st in rows:
    g = [s["G_final_over_G0"] for s in st]
    e1 = [s for s in st if s["stop_fired"] == "E1"]
    ftot = sum(s["fcount"] for s in st)
    fpp = med([s["fcount"] / s["passes"] for s in st])
    cells = []
    for c in CS:
        ref = [s for s in e1 if s["G_final_over_G0"] > c]
        npass, nst = 0, 0
        for s in ref:
            q = (s.get("contraction_per_pass") or [0.5])[-1]
            q = min(max(q, 1e-3), 0.9)
            if q >= 0.9:
                nst += 1
                npass += 1
            else:
                npass += max(1, math.ceil(math.log(c / s["G_final_over_G0"]) / math.log(q)))
        cells.append("%d, +%d%s, +%.0f f (%.1f %%)" % (len(ref), npass, (" (%d stall)" % nst) if nst else "", npass * fpp, 100 * npass * fpp / ftot) if ref else "0")
    P("| %s | %d h | %s | %s | %d | %d | %s | %s | %s | %s | %s |" % (CAS[case], M, (ARM[arm] if case != "TGVr_128" else "flow: item 1, chord at u_n (adopted)"), "Run A" if kind == "NEW" else "Run D (10 lockstep)",
      len(st), len(e1), fmt(max(g)), fmt(max(s["G_final_over_G0"] for s in e1)) if e1 else "–", *cells))
open("f5_guard.out", "w", encoding="utf-8").write("\n".join(out) + "\n")
import sys
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(out))
# blast steps accepted above 1e-3 ||G0|| (where E12's ruled rule failed): j and ||G||/||G0||
for case in ("B2_128", "B2_64"):
    for M in (1, 2):
        st = row("NEW|%s|x%d|b" % (case, M))["steps"]
        print(case, M, [(s["j"], "%.3g" % s["G_final_over_G0"], s["passes"]) for s in st if s["G_final_over_G0"] > 1e-3])
