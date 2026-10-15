"""E31 pre-Stage-1 verdicts per case -> results/preS1_verdicts.json (overnight orders 2026-10-14, pipeline step 1).

Fills, per case, from FETCHED results only (laptop copies of results/R/entries + rescore, results/R/cdx, results/R/dxa,
report/wins_tables.md):
  convergence  pending | pass | resolution-limited | not_scheduled   (+ numbers, reason)
  wins         pending | lock <arm>[+<arm>] | none                   (global lock, the case's own arm verdicts beside)
  weno         n/a | pending | approved arm X | rejected             (the four WENO cases only)
  stage1_ready (bool) for the linear new-base Stage-1 queue; stage1_ready_weno for the slab's WENO5-Z queue.
Metrics are NOT re-implemented (L009 / L011): cells come from code/e31_tables.py collect() (in-run errors merged with
rescored ones; its contradiction list is a STOP); the wins lock comes from code/WINS/wins_tables.py (regenerated here,
its 'Lock verdict' table parsed); dx differences come from the CDX / DXA diagnostics' json (scheme norm = the norm of
every E31 error, e31_rescore.norm_err).  Missing inputs give 'pending', never a pass (L026).

DECLARED CRITERIA (Opus night lead, 2026-10-14; Sanaa may change any threshold):
  convergence (orders 1a): documented = the dx json is complete (every row ok) and the restriction identity holds
    (<= 1e-10).  resolves = the max over the window's rows of the dx difference in the scheme norm <= RES_TOL (1e-2).
    dominates = that dx difference > our scheme's error at the coarse ceiling rung.  ceiling_changed = any designed
    (coarse, fine) rung pair of the DXALL / CDX queues differs in completion.  PASS = documented, resolves and not
    (dominates and ceiling_changed).  resolution-limited = documented and (not resolves, or dominates and
    ceiling_changed).  pending otherwise (incl. a missing pair cell when it could decide).  Cases where the case IS the
    fine grid of a 64/128 pair (no 256^3 run): pass if the 64^3 grid already resolves, else resolution-limited with the
    note that only the 64^3 difference is known.  not_scheduled = the orders schedule no check for the case
    (Taylor-Green P3, slab, Kelvin-Helmholtz largest Mach): non-blocking, stated as a limitation.
  wins (orders 1b): the WINS table's lock verdict (win on every case).  Both E1 factors lockable -> the one with the
    lower geometric-mean FD-equivalent wall ratio.  Two locked arms (an E1 factor and +fftpc) are listed together; the
    runner admits one WINS arm per cell today, so their combination needs the WINS lane's code + an identity check.
  weno (orders 1c): per WRES arm and case, over that case's rungs in code/queue_R_wres.txt (the previously failing
    WENO5-Z rungs): every rung completes AND, at every unit where both the arm and the live WENO5-Z base cell have an
    error vs the WENO5-Z reference, err_arm <= 1.10 err_base.  approved arm = the passing arm with the lowest summed
    FD-equivalent wall.  rejected = every arm decided and none passes.  The completed WENO5-Z rungs were NOT re-run
    under the arms (the WRES queue has failing rungs only): stated with every approval.
  stage1_ready: case in the trimmed Stage 1 (spec 2.4 5.0) and convergence in {pass, resolution-limited,
    not_scheduled} and wins decided (lock / none) and no contradiction STOP.  A resolution-limited case runs with the
    limitation stated (the start is compared with the oracle on the same grid).  The slab's linear queue does not wait
    for the WENO fix (ruling 26); stage1_ready_weno additionally needs weno approved.
    python stage1/preS1_judge.py [--no-wins-regen]      (from code/; pure python, no jax)
"""
import datetime
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "WINS"))
import e31_tables as ET  # noqa: E402  (imports e31_run: pure python at import)

R = ET.R
OUT = os.path.join(E31, "results", "preS1_verdicts.json")
CDX_JSON = os.path.join(E31, "results", "R", "cdx", "dx_diff.json")
DXA_DIR = os.path.join(E31, "results", "R", "dxa")
WINS_MD = os.path.join(E31, "report", "wins_tables.md")
WINS_CELLS = os.path.join(E31, "report", "wins_cells.json")
WRES_Q = os.path.join(CODE, "queue_R_wres.txt")
RES_TOL, IDENT_TOL, ERR_TOL = 1e-2, 1e-10, 1.10
STAGE1 = {"TGVm_64": "accuracy", "HOT_64": "accuracy", "SLABprm_64": "accuracy", "TGVL_128": "cost",
          "KHm_64": "cost"}
WENO4 = ("BLOBcm_64", "B2_64", "SLABprm_64", "Q1a_128")
LINEAR_ARM = "linear upwind-5"

# The convergence item of each case (orders 1a), with the designed (coarse, fine) rung pairs of code/queue_R_dxall.txt
# and code/queue_R_cloud_dx.txt (labels: same M in each grid's own units, or the same physical dt) and the coarse
# ceiling cell whose error the dx difference is set against.  Every id is checked against the queue files / entries.
CONV = {
    "BLOBcm_64": dict(src="cdx", json=CDX_JSON, role="coarse", ceiling="OURS|BLOBcm_64|x62|base+e36+lin",
                      pairs=[("OURS|BLOBcm_64|x62|base+e36+lin", "OURS|BLOBcm_128|x62|base+e36+lin", "same M"),
                             ("OURS|BLOBcm_64|x75|base+e36+lin", "OURS|BLOBcm_128|x75|base+e36+lin", "same M")]),
    "KHr_64": dict(src="dxa", key="KHr", role="coarse", ceiling="OURS|KHr_64|x75|base+e36",
                   pairs=[("OURS|KHr_64|x75|base+e36", "OURS|KHr_128|x75|base+e36", "same M"),
                          ("OURS|KHr_64|x100|base+e36", "OURS|KHr_128|x100|base+e36", "same M"),
                          ("OURS|KHr_64|x75|base+e36", "OURS|KHr_128|x308|base+e36", "same dt")]),
    "B2_64": dict(src="dxa", key="B2", role="coarse", ceiling=None,
                  pairs=[("OURS|B2_64|x1|base+e36+lin", "OURS|B2_128|x1|base+e36+lin", "same M"),
                         ("OURS|B2_64|x1|base+e36+lin", "OURS|B2_128|x4|base+e36+lin", "same dt")]),
    "H1_128": dict(src="dxa", key="H1", role="fine", ceiling="OURS|H1_64|x653|ext+e36",
                   pairs=[("OURS|H1_64|x653|ext+e36", "OURS|H1_128|x2600|ext+e36", "same dt"),
                          ("OURS|H1_64|x754|ext+e36", "OURS|H1_128|x3000|ext+e36", "same dt")]),
    "Q1a_128": dict(src="dxa", key="Q1a", role="fine", ceiling="OURS|Q1a_64|x100|ext+e36+lin",
                    pairs=[("OURS|Q1a_64|x100|ext+e36+lin", "OURS|Q1a_128|x400|ext+e36+lin", "same dt"),
                           ("OURS|Q1a_64|x135|ext+e36+lin", "OURS|Q1a_128|x540|ext+e36+lin", "same dt")]),
    "HOT_64": dict(src="dxa", key="HOT", role="coarse", ceiling="OURS|HOT_64|x2000|base+e36",
                   pairs=[("OURS|HOT_64|x2450|base+e36", "OURS|HOT_128|x9800|base+e36", "same dt"),
                          ("OURS|HOT_64|x3000|base+e36", "OURS|HOT_128|x12000|base+e36", "same dt"),
                          ("OURS|HOT_64|x2450|base+e36", "OURS|HOT_128|x2450|base+e36", "same M")]),
    "TGVL_64": dict(src="dxa", key="TGVL", role="coarse", ceiling="OURS|TGVL_64|x98|ext+e36", pairs=[]),
    "TGVL_128": dict(src="dxa", key="TGVL", role="fine", ceiling="OURS|TGVL_64|x98|ext+e36", pairs=[]),
}
NOT_SCHEDULED = {"TGVm_64": "Taylor-Green P3: no grid check in the overnight orders (DXALL covers the TGVL window)",
                 "SLABprm_64": "slab: no grid check in the overnight orders",
                 "KHm_64": "Kelvin-Helmholtz largest Mach: no grid check in the overnight orders (DXALL checks KHr)"}


def fnum(x):
    """A finite float or None (L016: never a truthiness test on a float)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def g(x):
    x = fnum(x)
    return "%.3g" % x if x is not None else "-"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None


def queue_ids(path):
    return [x.strip() for x in open(path, encoding="ascii").read().split("\n") if x.strip() and not x.startswith("#")]


def end_err(c):
    """(error, unit) at the case's window end T (e31_tables.window_T) if recorded, else at the largest recorded unit."""
    if c is None:
        return None, None
    errs = {k: fnum(v) for k, v in (c.get("errs") or {}).items() if fnum(v) is not None and fnum(k) is not None}
    if not errs:
        return None, None
    T = ET.window_T(c["case"])
    if T in errs and c["case"] not in R.HOT_CASES:
        return errs[T], T
    u = max(errs, key=float)  # lesson-ok: L016 keys and values passed fnum (finite) above
    return errs[u], u


# ------------------------------------------------------------------------------------------------ convergence
def dx_rows(spec):
    """(documented, rows of the linear arm, info) from the CDX / DXA json."""
    p = spec["json"] if spec["src"] == "cdx" else os.path.join(DXA_DIR, "dx_diff_%s.json" % spec["key"])
    if not os.path.exists(p):
        return False, [], {"file": os.path.relpath(p, E31), "why": "dx-difference json not fetched yet"}
    d = json.load(open(p))
    arm = (d.get("arms") or {}).get(LINEAR_ARM) or {}
    rows = [r for r in arm.get("rows") or [] if r.get("status") == "ok"]
    n_all = len(arm.get("rows") or [])
    ident = fnum(d.get("identity_max"))
    complete = bool(rows) and len(rows) == n_all and (d.get("complete", True) is True)
    info = {"file": os.path.relpath(p, E31), "sha256": sha(p), "rows_ok": len(rows), "rows": n_all,
            "identity_max": ident, "job": d.get("job"), "finished": d.get("finished")}
    other = {a: v for a, v in (d.get("arms") or {}).items() if a != LINEAR_ARM}
    if other:
        info["other_arms"] = {a: ("%d rows ok" % sum(1 for r in v.get("rows") or [] if r.get("status") == "ok"))
                              if isinstance(v, dict) and "rows" in v else str(v.get("status") if isinstance(v, dict)
                                                                              else v) for a, v in other.items()}
    documented = complete and ident is not None and ident <= IDENT_TOL
    if not documented:
        info["why"] = "incomplete (%d / %d rows ok) or identity %s > %g" % (len(rows), n_all, g(ident), IDENT_TOL)
    return documented, rows, info


def row_metrics(rows):
    out = []
    for r in rows:
        src = r.get("interp") or r.get("nearest") or {}
        sn = fnum(src.get("scheme_norm"))
        pv = src.get("rel_l2_per_var") or {}
        vmax = max([fnum(v) for v in pv.values() if fnum(v) is not None], default=None)   # L022: typed values only
        out.append({"c": r.get("c_fine", r.get("c128")), "t": fnum(r.get("t")), "scheme_norm": sn,
                    "max_rel_l2_var": vmax, "used": r.get("used") or ("interp" if r.get("interp") else "nearest")})
    return out


def judge_convergence(case, cells, qfine):
    if case in NOT_SCHEDULED:
        return {"status": "not_scheduled", "reason": NOT_SCHEDULED[case] + "; non-blocking, stated as a limitation."}
    spec = CONV[case]
    for co, fi, _ in spec["pairs"]:                   # the NEW-grid side of each pair must be a queued DXALL / CDX id
        new = co if spec["role"] == "fine" else fi
        assert new in qfine, ("pair id not in the DXALL / CDX queues", new)
    documented, rows, info = dx_rows(spec)
    out = {"item": "%s %s" % (spec["src"].upper(), spec.get("key", "cloud 128^3")), "inputs": info}
    pairs = []
    for co, fi, lab in spec["pairs"]:
        a, b = cells.get(co), cells.get(fi)
        pairs.append({"coarse": co, "fine": fi, "label": lab, "coarse_status": a and a["status"],
                      "fine_status": b and b["status"]})
    out["pairs"] = pairs
    missing = [p for p in pairs if p["coarse_status"] is None or p["fine_status"] is None]
    changed = [p for p in pairs if p not in missing and (p["coarse_status"] == "ok") != (p["fine_status"] == "ok")]
    ceil = cells.get(spec["ceiling"]) if spec["ceiling"] else None
    e_c, u_c = end_err(ceil)
    out["ceiling_cell"] = {"id": spec["ceiling"], "status": ceil and ceil["status"], "err": e_c, "unit": u_c}
    if not documented:
        out.update(status="pending", reason="dx difference not documented yet: %s." % info.get("why"))
        if case == "BLOBcm_64":
            out["reason"] += (" Preview only (state check, t0, not the window): CDX prep R(u_128) vs u_64 scheme norm "
                              "0.0058, rel L2 rho_v 0.245 / rho_w 0.244 (LOG 21:03).")
        return out
    m = row_metrics(rows)
    sn = [x["scheme_norm"] for x in m if x["scheme_norm"] is not None]
    dmax = max(sn) if sn else None  # lesson-ok: L016 values passed fnum (finite); non-finite rows stop below
    vmax = max([x["max_rel_l2_var"] for x in m if x["max_rel_l2_var"] is not None], default=None)
    out["dx"] = {"scheme_norm_max_over_window": dmax, "max_rel_l2_per_var_over_window": vmax, "rows": m}
    nonfin = []                                       # L016: fnum drops non-finite values -- never silently
    for r in rows:
        src = r.get("interp") or r.get("nearest") or {}
        vals = [("scheme_norm", src.get("scheme_norm"))] + list((src.get("rel_l2_per_var") or {}).items())
        nonfin += ["c %s %s %r" % (r.get("c_fine", r.get("c128")), k, v) for k, v in vals
                   if ET.isnum(v) and fnum(v) is None]
    if nonfin:
        print("L016 NON-FINITE dx metric (%s): %s" % (case, "; ".join(nonfin)), file=sys.stderr)
        out.update(status="pending", reason="L016 STOP: non-finite dx metric(s) in the dx json: %s" % "; ".join(nonfin))
        return out
    if dmax is None:
        out.update(status="pending", reason="dx json has no scheme-norm values")
        return out
    resolves = dmax <= RES_TOL
    dominates = (dmax > e_c) if e_c is not None else None
    out.update(resolves=resolves, dominates=dominates, ceiling_changed=[p["label"] + ": " + p["fine"] for p in changed])
    nums = "dx scheme norm max %s (tol %g), per-variable rel L2 max %s; ceiling cell %s err %s at %s" % (
        g(dmax), RES_TOL, g(vmax), spec["ceiling"], g(e_c), u_c)
    if not resolves:
        st = "resolution-limited"
        why = "the coarse grid does not resolve the window (%s)" % nums
    elif changed and dominates is not False:
        st = "resolution-limited"
        why = "dx difference dominates our error and the grid changes the ceiling (%s; changed: %s)" % (
            nums, "; ".join(out["ceiling_changed"]))
    elif missing and dominates is not False:
        out.update(status="pending", reason="resolves (%s) but pair cells missing: %s" % (
            nums, ", ".join(p["fine"] if p["fine_status"] is None else p["coarse"] for p in missing)))
        return out
    else:
        st = "pass"
        why = "documented and resolved (%s)%s" % (nums, "; ceiling unchanged" if spec["pairs"] else
                                                   "; restriction diff only (no scheme cells by design)")
    if spec["role"] == "fine":
        why += (". The case is the FINE grid of a 64/128 pair (no 256^3): " +
                ("64^3 already resolves, so 128^3 does." if st == "pass" else
                 "only the 64^3 difference is known; 128^3 self-convergence is not measurable here."))
    out.update(status=st, reason=why)
    return out


# ------------------------------------------------------------------------------------------------ wins
def judge_wins(regen):
    info = {"table": os.path.relpath(WINS_MD, E31)}
    if regen:
        try:
            import wins_tables as WT
            WT.main()
        except Exception as ex:                       # the generator failing is reported, never a pass (L026)
            info["regen_error"] = "%s: %s" % (type(ex).__name__, ex)
    if not os.path.exists(WINS_MD):
        return {"status": "pending", "locked": [], "per_case": {}, "reason": "wins table missing", **info}
    L = open(WINS_MD, encoding="utf-8").read().split("\n")
    try:
        i = L.index("## Lock verdict (win on every case = lockable)")
    except ValueError:
        return {"status": "pending", "locked": [], "per_case": {}, "reason": "lock table not found", **info}
    hdr = [x.strip() for x in L[i + 2].strip("|").split("|")]
    assert hdr[0] == "arm" and hdr[-1] == "lockable", hdr
    arms, per_case = {}, {}
    for line in L[i + 4:]:
        if not line.startswith("|"):
            break
        v = [x.strip() for x in line.strip("|").split("|")]
        arms[v[0]] = v[-1]
        for c, x in zip(hdr[1:-1], v[1:-1]):
            per_case.setdefault(c, {})[v[0]] = x
    info["sha256"] = sha(WINS_MD)
    info["arm_lock"] = arms
    if any(x == "PENDING" for x in arms.values()):
        return {"status": "pending", "locked": [], "per_case": per_case,
                "reason": "WINS cells not all recorded (lock verdicts: %s)" % arms, **info}
    lock = [a for a, x in arms.items() if x == "LOCKABLE"]
    e1 = [a for a in lock if a.startswith("e1f")]
    if len(e1) > 1:
        cells = json.load(open(WINS_CELLS)) if os.path.exists(WINS_CELLS) else []
        byid = {c["id"]: c for c in cells}

        def gm(a):
            r = [fnum(c.get("w_eq")) / fnum(byid[c["id"][:-len(a) - 1]].get("w_eq"))
                 for c in cells if c.get("arm") == a and c["id"][:-len(a) - 1] in byid
                 and fnum(c.get("w_eq")) and fnum(byid[c["id"][:-len(a) - 1]].get("w_eq"))]
            return math.exp(sum(math.log(x) for x in r) / len(r)) if r else float("inf")
        keep = min(e1, key=gm)
        info["e1_tiebreak"] = {a: gm(a) for a in e1}
        lock = [a for a in lock if not a.startswith("e1f") or a == keep]
    st = ("lock " + "+".join(lock)) if lock else "none"
    reason = ("lockable on every case: %s" % ", ".join(lock)) if lock else "no arm wins on every case (%s)" % arms
    if len(lock) > 1:
        reason += "; combination untested (runner admits one WINS arm per cell): WINS lane code + identity first"
    return {"status": st, "locked": lock, "per_case": per_case, "reason": reason, **info}


# ------------------------------------------------------------------------------------------------ WENO
def wres_plan():
    plan = {}
    for eid in queue_ids(WRES_Q):
        if not eid.startswith("OURS|"):
            continue
        p = eid.split("|")
        opts = p[3].split("+")[1:]
        arm = [o for o in opts if o in R.FWR_ARMS or R.sweno_k(o) is not None]
        assert len(arm) == 1, eid
        base = "|".join(p[:3] + ["+".join([p[3].split("+")[0]] + [o for o in opts if o != arm[0]])])
        plan.setdefault(p[1], {}).setdefault(arm[0], []).append((eid, base))
    return plan


def judge_weno(case, cells, plan):
    if case not in WENO4:
        return {"status": "n/a", "reason": "linear upwind-5 case (ruling 13 / 26)"}
    out = {"wres_queue": os.path.relpath(WRES_Q, E31), "wres_queue_sha256": sha(WRES_Q)}
    fw = [c for c in cells.values() if c["case"] == case and c.get("wres_arm") in ("fw", "fwh")
          and not str(c["status"]).startswith("not_run")]
    out["evidence_1b_frozen_tangent"] = "%d of %d +fw/+fwh cells on failing WENO5-Z rungs complete" % (
        sum(1 for c in fw if c["status"] == "ok"), len(fw))
    wz = sorted([c for c in cells.values() if c["case"] == case and c.get("recon") == "WENO5Z" and c.get("e36")  # lesson-ok: L016 key is M, a queued ladder multiplier (config), not a metric
                 and not c.get("wres_arm") and c.get("start") == "ramp" and c["method"] == "ours"],
                key=lambda c: float(c["M"]))
    out["live_weno5z_ladder"] = [{"M": c["M"], "mode": c["mode"], "status": c["status"], "err": end_err(c)[0],
                                  "unit": end_err(c)[1]} for c in wz]
    arms = {}
    for arm, rr in sorted(plan.get(case, {}).items()):
        res = {"rungs": []}
        for eid, bid in rr:
            a, b = cells.get(eid), cells.get(bid)
            row = {"id": eid, "status": a and a["status"], "base_status": b and b["status"]}
            if a is not None and b is not None:
                ea = {k: fnum(v) for k, v in a["errs"].items() if fnum(v) is not None}
                eb = {k: fnum(v) for k, v in b["errs"].items() if fnum(v) is not None and fnum(v) > 0}
                common = sorted(set(ea) & set(eb), key=float)
                row["ratio_max_common_units"] = max([ea[u] / eb[u] for u in common], default=None)
                row["common_units"] = common
                acc = a.get("e36acc") or {}
                row["fd_eq_wall_s"] = fnum(acc.get("fd_equiv_wall_s"))
            res["rungs"].append(row)
        if any(r["status"] is None for r in res["rungs"]):
            res["verdict"] = "pending"
        elif any(r["status"] != "ok" for r in res["rungs"]):
            res["verdict"] = "fail (a previously failing rung still fails: %s)" % ", ".join(
                r["id"] for r in res["rungs"] if r["status"] != "ok")
        elif any(r.get("ratio_max_common_units") is None for r in res["rungs"]):
            res["verdict"] = "pending (completes; no common error unit with the live WENO5-Z cell: Opus read needed)"
        elif all(r["ratio_max_common_units"] <= ERR_TOL for r in res["rungs"]):
            res["verdict"] = "pass"
        else:
            res["verdict"] = "fail (error ratio vs live WENO5-Z > %.2f)" % ERR_TOL
        arms[arm] = res
    out["arms"] = arms
    if not arms:
        out.update(status="pending", reason="no WRES rungs queued for this case")
        return out
    ok = [a for a, r in arms.items() if r["verdict"] == "pass"]
    if ok:
        def wsum(a):
            return sum(r.get("fd_eq_wall_s") or float("inf") for r in arms[a]["rungs"])
        best = min(ok, key=wsum)
        out.update(status="approved arm %s" % best, approved_arm=best,
                   reason="%s completes every previously failing rung (%s) and stays within %.2fx of live WENO5-Z at "
                          "common units; cheapest passing arm by summed FD-eq wall (passing: %s). Completed WENO5-Z "
                          "rungs were not re-run under the arm." % (
                              best, ", ".join(r["id"].split("|")[2] for r in arms[best]["rungs"]), ERR_TOL,
                              ", ".join(ok)))
    elif any(r["verdict"].startswith("pending") for r in arms.values()):
        n = sum(1 for r in arms.values() for x in r["rungs"] if x["status"] is not None)
        out.update(status="pending", reason="WRES cells recorded: %d of %d; %s" % (
            n, sum(len(r["rungs"]) for r in arms.values()), out["evidence_1b_frozen_tangent"]))
    else:
        out.update(status="rejected", reason="every WRES arm decided, none passes: %s" % "; ".join(
            "%s %s" % (a, r["verdict"]) for a, r in arms.items()))
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv):
    ours, comp, refused = ET.collect()
    cells = {}
    for c in ours:
        cells[c["eid"]] = c
    qfine = set(queue_ids(os.path.join(CODE, "queue_R_dxall.txt")) + queue_ids(os.path.join(CODE, "queue_R_cloud_dx.txt")))
    W = judge_wins("--no-wins-regen" not in argv)
    plan = wres_plan()
    cases = list(dict.fromkeys(list(W.get("per_case") or {}) + list(STAGE1) + list(CONV) + list(WENO4)))
    cases = [c for c in R.CASES31 if c in cases]
    V = {}
    for case in cases:
        cv = judge_convergence(case, cells, qfine)
        wv = judge_weno(case, cells, plan)
        pc = (W.get("per_case") or {}).get(case)
        wins = {"status": W["status"], "reason": W["reason"], "this_case_arm_verdicts": pc}
        decided = not W["status"].startswith("pending")
        conv_ok = cv["status"] in ("pass", "resolution-limited", "not_scheduled")
        ready = case in STAGE1 and conv_ok and decided and not ET.CONTRA
        why = []
        if case not in STAGE1:
            why.append("not in the trimmed Stage 1 (spec 2.4 5.0)")
        if not conv_ok:
            why.append("convergence %s" % cv["status"])
        if not decided:
            why.append("wins pending")
        if ET.CONTRA:
            why.append("e31_tables contradiction STOP")
        v = {"stage1_block": STAGE1.get(case), "convergence": cv, "wins": wins, "weno": wv,
             "stage1_ready": bool(ready),
             "stage1_reason": "ready: launch code/stage1/queue_S1_%s.txt%s" % (
                 case, " (resolution-limited: limitation stated)" if cv["status"] == "resolution-limited" else "")
             if ready else "; ".join(why)}
        if case == "SLABprm_64":
            v["stage1_ready_weno"] = bool(ready and str(wv["status"]).startswith("approved"))
        if case in STAGE1:
            v["stage1_queue"] = "code/stage1/queue_S1_%s.txt" % case
            v["launch"] = "sbatch -J e31_S1_%s --export=ALL,E31_LANE=R,E31_QUEUE=stage1/queue_S1_%s.txt e31_job.slurm" % (
                case, case)
        V[case] = v
    out = {"what": "E31 pre-Stage-1 verdicts per case (overnight orders 2026-10-14); generated by "
                   "code/stage1/preS1_judge.py from fetched results only",
           "generated": datetime.datetime.now().isoformat(timespec="seconds"),
           "judge_sha256": sha(os.path.abspath(__file__)),
           "criteria": {"RES_TOL_scheme_norm": RES_TOL, "IDENT_TOL": IDENT_TOL, "WENO_ERR_TOL": ERR_TOL,
                        "text": "see the module docstring of code/stage1/preS1_judge.py (declared by the Opus night "
                                "lead; Sanaa may change any threshold)"},
           "global": {"locked_wins": W["locked"], "wins": {k: v for k, v in W.items() if k != "per_case"},
                      "contradictions_STOP": list(ET.CONTRA), "cells_read": len(cells), "refused_cells": len(refused)},
           "cases": V}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="\n", encoding="ascii") as fh:
        json.dump(out, fh, indent=1, default=str, ensure_ascii=True)
        fh.write("\n")
    print("wrote %s  (%d cases, %d cells read, contradictions %d)" % (os.path.relpath(OUT, E31), len(V), len(cells),
                                                                      len(ET.CONTRA)))
    print("wins: %s -- %s" % (W["status"], W["reason"]))
    for case, v in V.items():
        print("%-11s conv %-18s weno %-22s stage1_ready %s%s" % (
            case, v["convergence"]["status"], v["weno"]["status"], v["stage1_ready"],
            ("  weno-ready %s" % v["stage1_ready_weno"]) if "stage1_ready_weno" in v else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
