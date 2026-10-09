"""E7 post-hoc tables from the STORED run records only (pure python, no jax, no rerun): report/E7_posthoc.md (+ .json).
    python e7_posthoc.py
Coordinator adjustments (2026-10-05):
 1. control settings vs the earlier run, key by key (cfg of the stored entries) + the shared weight table (e6_weights sha);
    a run-to-run yardstick = the earlier code's own repeat of the same cell and configuration (E6 T1 vs E6 T3).
 2. tight run: per step the round-off floor of norm(G).  STALL TEST (stated): pass i is stalled when
    norm(G_i) > 0.5 norm(G_{i-1}) (less than a factor-2 reduction); a step has stalled when its last three passes are all
    stalled.  floor = min norm(G) over the passes from the first pass of that final stalled run onward.  Alternative
    target max(1e-8 norm(G0), 10 floor): the first pass reaching it; the accepted state differs from the state at that
    pass by at most sum of the later corrections norm(delta_i) (triangle inequality; intermediate step errors were not
    stored, so the error at that pass is bounded, not measured).
 3. per step: norm(u^P - u_{n+1}) (the predictor error against the accepted step, stored as dist_uP) and the absolute
    norm(G0) (stored as G_norms[0]), next to the reference run's same quantities.
All norms are the spec-2.9 norm with the scales of u_n (the E6 tables' norm)."""
import hashlib
import json
import math
import os

import e7_paths as P

RUNS = {rid: P.run_entry(rid, lab, ov) for rid, lab, ov in P.RUNS}
E6_REPEAT = os.path.join(P.E6_ENTRIES, "T3__Q1a_128__x20__base__n10.json")


def fmt(x, f="%.3e"):
    if x is None:
        return "-"
    if isinstance(x, bool) or isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return str(x) if not math.isfinite(x) else f % x
    return str(x)


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def steps_of(d):
    return {s["step"]: s for s in (d or {}).get("row", {}).get("steps", [])}


def stall(G):
    """G = [norm(G0), norm(G1), ...].  Returns (stalled, first index of the final stalled run, floor)."""
    if len(G) < 4:
        return False, None, None
    st = [G[i] > 0.5 * G[i - 1] for i in range(1, len(G))]
    if not all(st[-3:]):
        return False, None, None
    j = len(st)
    while j > 0 and st[j - 1]:
        j -= 1
    first = j                         # G index where the stalled run starts (its predecessor G[first] is included)
    return True, first, min(G[first:])


def alt_target(G, deltas, floor):
    tgt = max(1e-8 * G[0], 10.0 * floor) if floor is not None else 1e-8 * G[0]
    k = next((i for i in range(1, len(G)) if G[i] <= tgt), None)
    bound = sum(deltas[k:]) if k is not None else None   # deltas[i-1] = norm(delta_i) produced pass i
    return tgt, k, bound


def main():
    L = ["# E7 post-hoc tables (from the stored records; no rerun)", "", __doc__.split("\n", 2)[2].replace("\n", "  \n"), ""]
    out = {}
    e6 = load(P.REF_ENTRIES["C0"])
    e6r = load(E6_REPEAT)
    j9 = load(P.REF_ENTRIES["T"])
    # ---- 1. settings
    L += ["## 1. Control settings vs the earlier run (stored cfg, key by key)", ""]
    e6cfg = (e6 or {}).get("row", {}).get("cfg", {})
    L.append("Earlier run E6 T1|Q1a_128|x20 cfg: `%s` (E6 code: predictor AB2 and top-rung weight dt^5 (EW_4)(dt L) N4 "
             "inside G = -E u + ... are hard-wired, i.e. the bounded rational weight (EW_4)(x)/E(x)).  E7 maps them to "
             "pred='ab2', w4='poly' (the unchanged E6 code path)." % json.dumps(e6cfg))
    try:
        wsha = hashlib.sha256(open(os.path.join(P.HERE, "e6_weights.py"), "rb").read()).hexdigest()
        jsha = hashlib.sha256(open(os.path.join(P.HERE, "e6_weights.json"), "rb").read()).hexdigest()
        L.append("Weight table: e6_weights.py sha %s, e6_weights.json sha %s (E6 PROVENANCE: da5c2d39..., 631524c3...)."
                 % (wsha[:16], jsha[:16]))
    except Exception as ex:
        L.append("weight sha unreadable: %s" % ex)
    L += ["", "| setting | earlier run (E6 T1) | strict control C0 | heat-only control C |", "|---|---|---|---|"]
    dC0, dC = load(P.entry_path(RUNS["C0"]["entry_id"])), load(P.entry_path(RUNS["C"]["entry_id"]))
    c0 = (dC0 or {}).get("row", {}).get("cfg", {})
    cc = (dC or {}).get("row", {}).get("cfg", {})
    for k in ("pred", "w4", "L", "prec", "stop", "eta", "tau_in", "tau_cg", "inner_cap", "restart", "outer_cap", "eps_slope"):
        ev = e6cfg.get(k, {"pred": "ab2 (hard-wired)", "w4": "(EW_4)/E (hard-wired)"}.get(k))
        L.append("| %s | %s | %s | %s |" % (k, ev, c0.get(k), cc.get(k)))
    mism = [k for k in e6cfg if e6cfg[k] != c0.get(k)]
    L += ["", "Strict control C0 vs earlier run, keys that differ: %s." % (mism or "none"), ""]
    # ---- 3 + controls table
    s6, s6r = steps_of(e6), steps_of(e6r)
    for rid, ref, refname in (("C0", s6, "E6 T1"), ("C", s6, "E6 T1"), ("T", steps_of(j9), "E6b J9a heat-only"),
                              ("X", steps_of(j9), "E6b J9a heat-only")):
        d = load(P.entry_path(RUNS[rid]["entry_id"]))
        st = steps_of(d)
        L += ["## Run %s -- %s" % (rid, RUNS[rid]["label"]), "",
              "Status %s.  Reference = %s.%s" % ((d or {}).get("row", {}).get("status"), refname,
                                                 "  Run-to-run yardstick = E6 T3 (the earlier code's own repeat of the "
                                                 "same cell and configuration)." if rid in ("C0", "C") else ""), "",
              "| step | step error | ref step error | %snorm(uP - u_{n+1}) | ref norm(uP - u_{n+1}) | norm(G0) abs | "
              "ref norm(G0) | passes | ref passes | e_est | ref e_est |" % ("E6 T3 step error | " if rid in ("C0", "C") else ""),
              "|---|---|---|%s---|---|---|---|---|---|---|---|" % ("---|" if rid in ("C0", "C") else "")]
        rows = []
        for k in sorted(st):
            s, r = st[k], ref.get(k) or {}
            g0 = (s.get("G_norms") or [None])[0]
            rg0 = (r.get("G_norms") or [None])[0]
            extra = ("%s | " % fmt((s6r.get(k) or {}).get("step_err"))) if rid in ("C0", "C") else ""
            L.append("| %d | %s | %s | %s%s | %s | %s | %s | %s | %s | %s | %s |" % (
                k, fmt(s.get("step_err")), fmt(r.get("step_err")), extra, fmt(s.get("dist_uP")), fmt(r.get("dist_uP")),
                fmt(g0), fmt(rg0), s.get("m_outer"), r.get("m_outer"), fmt(s.get("e_est")), fmt(r.get("e_est"))))
            rows.append({"step": k, "step_err": s.get("step_err"), "ref_step_err": r.get("step_err"),
                         "dist_uP": s.get("dist_uP"), "ref_dist_uP": r.get("dist_uP"), "G0": g0, "ref_G0": rg0,
                         "m_outer": s.get("m_outer"), "e_est": s.get("e_est")})
        L.append("")
        if rid == "T":
            L += ["Tight run, per step: stall test and floor (section 2 of the header).", "",
                  "| step | status | passes | norm(G0) | final norm(G)/norm(G0) | stalled | floor (abs) | floor/norm(G0) | "
                  "1e-8 norm(G0) | alt target max(1e-8 G0, 10 floor) | alt target reached at pass | bound on change "
                  "of accepted state if stopped there | step error | norm(G) per pass |", "|---|---|---|---|---|---|---|"
                  "---|---|---|---|---|---|---|"]
            for k in sorted(st):
                s = st[k]
                G = [float(x) for x in (s.get("G_norms") or []) if x is not None]
                if not G:
                    continue
                stl, first, floor = stall(G) if all(math.isfinite(x) for x in G) else (False, None, None)
                tgt, kk, bound = alt_target(G, s.get("delta_norms") or [], floor)
                L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    k, s.get("status"), s.get("m_outer"), fmt(G[0]), fmt(G[-1] / G[0] if G[0] > 0 else None), stl,
                    fmt(floor), fmt(floor / G[0] if (floor is not None and G[0] > 0) else None), fmt(1e-8 * G[0]),
                    fmt(tgt), kk, fmt(bound), fmt(s.get("step_err")), " ".join("%.2e" % x for x in G)))
                rows[k - 1].update({"stalled": stl, "floor": floor, "alt_target": tgt, "alt_pass": kk,
                                    "alt_change_bound": bound, "G_norms": G})
            L.append("")
        out[rid] = rows
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    for path, txt in ((os.path.join(P.REPORT_DIR, "E7_posthoc.md"), "\n".join(L) + "\n"),
                      (os.path.join(P.REPORT_DIR, "E7_posthoc.json"), json.dumps(out, indent=1, default=str))):
        tmp = path + ".tmp.%d" % os.getpid()
        with open(tmp, "w") as fh:
            fh.write(txt)
        os.replace(tmp, path)
    print("\n".join(L))


if __name__ == "__main__":
    main()
