"""L-O1 arm (c), ORDERS (Sanaa 14 Oct): the switch counts per step for every 1D state, tabulated BEFORE the delta arms are
read, and the stagnation-point gate.

  python lo1_switch1d.py survey   every 1D state (the four library states + the two replacements): the base f, base kappa,
                                  developed start, RK4 h/32 along the 160 h_RK3 window (the same trajectory the
                                  reference follows); the lo1_kink instrument at every h_RK3; per-step counts for steps
                                  of M = 2, 5, 10, 20 (and the h_RK3 sampling); writes results/switch1d_survey.json,
                                  results/gate1d.json and report/LO1_switch_counts_1d.md
  python lo1_switch1d.py march    adds the per-step counts measured inside the base x1 marches (results/1d/*__base__k1)
                                  to the same report (run after those cells)
Counts per step (lo1_kink.counts between the states at the two ends of the step): faces with HLLC-branch or S*-sign
change; faces with an upwind-eigenvalue (u - c, u, u + c) sign change.
Gate: a library state whose window has ZERO crossings of either kind at h_RK3 sampling (hence at every M: a net sign
change over a step implies one over some h_RK3 sub-interval) is REPLACED for the delta arms by the first of
lo1_1d.CANDIDATES[state] whose window has crossings (the same heated wave on a velocity ripple u = A c sin(2 pi x), A = 0.3,
0.2, 0.1: two stagnation points; la_lib1d 'uvar<A>_*', kap0 of the replaced state's family).  No candidate with crossings
-> flagged, exit 4 (the queue records the failure; nothing silently used).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lo1_common as C  # noqa: E402
import lo1_1d as D  # noqa: E402

KK, EH, A2 = D.KK, D.EH, D.A2
SURVEY = os.path.join(C.RES, "switch1d_survey.json")
REPORT = (os.path.join(C.RES, "LO1_switch_counts_1d.md") if os.environ.get("LO1_RES")
          else os.path.join(C.LO1, "report", "LO1_switch_counts_1d.md"))
LIBRARY = ("wave_rest_h30", "wave_m03_h30", "wave_rest_r5", "wave_m03_r5")


def survey():
    D.set_classes()
    assert not KK.SMOOTH["on"]
    out = {"doc": __doc__, "states": {}, "code_shas": C.code_shas()}
    for name in D.STATES:
        st = D.state(name)
        udev = D.developed(name, st)
        h = st["h_rk3"]
        P = D.fP(st, st["kap0"])
        codes = [KK.faces1d(EH, udev)]
        u = udev.copy()
        for _ in range(int(D.T_W)):
            u, _ = A2.rk4_to(u.copy(), h, h / 32, P)
            codes.append(KK.faces1d(EH, u))
        rec = {"desc": st["desc"], "faces": int(codes[0][0].size), "per_M": {}}
        for M in (1,) + C.MS:
            steps = [KK.counts(codes[j], codes[j + M]) for j in range(0, int(D.T_W), M)]
            rec["per_M"][str(M)] = {k: [s[k] for s in steps] for k in ("hllc_or_sstar", "eig_sign", "hllc_branch",
                                                                      "sstar_sign")}
        t1 = rec["per_M"]["1"]
        rec["total_h_sampling"] = {"hllc_or_sstar": int(sum(t1["hllc_or_sstar"])), "eig_sign": int(sum(t1["eig_sign"]))}
        rec["zero_crossings"] = rec["total_h_sampling"]["hllc_or_sstar"] == 0 and rec["total_h_sampling"]["eig_sign"] == 0
        out["states"][name] = rec
        print(name, "crossings (h sampling):", rec["total_h_sampling"], "ZERO" if rec["zero_crossings"] else "", flush=True)
    replaced = [s for s in LIBRARY if out["states"][s]["zero_crossings"]]
    choice, missing = {}, []
    for s_ in replaced:
        ok = [c for c in D.CANDIDATES[s_] if not out["states"][c]["zero_crossings"]]
        if ok:
            choice[s_] = ok[0]
        else:
            missing.append(s_)
    gate = {"criterion": "zero HLLC-branch/S*-sign AND zero upwind-eigenvalue sign changes over the 160 h_RK3 window at "
                         "h_RK3 sampling (base f, base kappa, reference trajectory)",
            "replaced": replaced, "replacement": choice, "no_candidate_with_crossings": missing,
            "candidates": {s_: list(D.CANDIDATES[s_]) for s_ in replaced},
            "totals": {s: out["states"][s]["total_h_sampling"] for s in out["states"]}}
    C.atomic_json(SURVEY, out)
    C.atomic_json(D.GATE, gate)
    write_report()
    print("GATE replaced:", replaced, "replacement:", choice, "missing:", missing, flush=True)
    return 0 if not missing else 4


def _row(name, M, src, per):
    a, b = per["hllc_or_sstar"], per["eig_sign"]
    seq = lambda v: " ".join(str(x) for x in v)  # noqa: E731
    return "| %s | %s | %s | %d | %d / %d | %.2f / %.2f | %d / %d | %s | %s |" % (
        name, M, src, len(a), sum(a), sum(b), float(np.mean(a)) if a else 0, float(np.mean(b)) if b else 0,
        max(a) if a else 0, max(b) if b else 0, seq(a), seq(b))


def write_report():
    lines = ["# L-O1 — arm (c) switch counts per step, every 1D state (ORDERS, Sanaa 14 Oct)", "",
             "Per step: faces with an HLLC-branch or S*-sign change (A) and faces with an upwind-eigenvalue sign change "
             "(B) between the two ends of the step; 128 faces. 'reference' = along the RK4 h/32 reference trajectory "
             "(base f, base κ, developed start, 160 h_RK3); 'march' = inside the base ×1 converged march (oracle start, "
             "steps j = 2…). Generated by `code/lo1_switch1d.py`.", ""]
    if os.path.exists(D.GATE):
        g = json.load(open(D.GATE))
        tot = g.get("totals", {})
        lines += ["**Gate:** states with zero crossings in the window: %s. Replacements (first candidate with crossings): "
                  "%s. No candidate with crossings: %s. Window totals A/B at h_RK3 sampling: %s."
                  % (", ".join(g["replaced"]) or "none",
                     ", ".join("%s → %s" % kv for kv in g["replacement"].items()) or "none",
                     ", ".join(g["no_candidate_with_crossings"]) or "none",
                     "; ".join("%s %d/%d" % (k, v["hllc_or_sstar"], v["eig_sign"]) for k, v in tot.items())), ""]
    hdr = ["| state | M | source | steps | total A / B | mean per step A / B | max A / B | A per step | B per step |",
           "|---|---|---|---|---|---|---|---|---|"]
    lines += hdr
    if os.path.exists(SURVEY):
        sv = json.load(open(SURVEY))
        for name, rec in sv["states"].items():
            for M in C.MS:
                lines.append(_row(name, M, "reference", rec["per_M"][str(M)]))
            t = rec["total_h_sampling"]
            lines.append("| %s | 1 (h_RK3) | reference | %d | %d / %d | | | | |" % (name, int(D.T_W), t["hllc_or_sstar"],
                                                                                    t["eig_sign"]))
    for p in sorted(glob.glob(os.path.join(C.RES, "1d", "*__base__k1.json"))):
        d = json.load(open(p))
        for M in C.MS:
            c = (d.get("cells") or {}).get(str(M))
            if not c or not c.get("kinks"):
                continue
            per = {k: c["kinks"][k]["per_step"] for k in ("hllc_or_sstar", "eig_sign")}
            lines.append(_row(d["state"], M, "march", per))
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", REPORT, flush=True)


def main():
    mode = sys.argv[1]
    if mode == "survey":
        return survey()
    write_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
