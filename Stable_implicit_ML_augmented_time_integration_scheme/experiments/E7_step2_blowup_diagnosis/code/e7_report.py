"""E7 per-step report (pure python, no jax): report/E7_per_step.md + report/E7_per_step.json.
Called by the driver after every group and by the chain at job end; manual:  python e7_report.py
Sources: finished entries (results/entries) and, for a run still in flight or killed, the per-step files
(results/steps/<entry>/step_NN.json).  Reference columns come from the READ-ONLY stored entries named in
e7_paths.REF_ENTRIES (E6 T1 for the controls, the blown-up E6b J9a heat-only run for T and X).
Every number is printed through fmt(), which prints non-finite values as 'nan'/'inf' explicitly (L016)."""
import glob
import json
import math
import os
from datetime import datetime, timezone

import e7_paths as P


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fmt(x, f="%.3e"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)):
        if not math.isfinite(float(x)):
            return str(float(x))
        return f % x if isinstance(x, float) else str(x)
    return str(x)


def ph(d, key):
    if not d:
        return "-"
    if d.get("finite") is False:
        nf = d.get("first_nonfinite") or {}
        return "NONFINITE f%s %s" % (nf.get("field"), nf.get("cell"))
    v, c = d.get("min_" + key), d.get("argmin_" + key)
    return "%s @%s" % (fmt(v), c)


def nf_str(nf):
    if not nf:
        return "-"
    return "%s: field %s cell %s (n=%s)" % (nf.get("phase"), nf.get("field"), nf.get("cell"), nf.get("n_nonfinite"))


def load_steps(eid):
    ent = P.load_entry(eid)
    if ent is not None and isinstance(ent.get("row", {}).get("steps"), list):
        return "entry", ent["row"].get("status"), ent["row"]["steps"]
    out = []
    for f in sorted(glob.glob(os.path.join(P.steps_dir(eid), "step_*.json"))):
        try:
            out.append(json.load(open(f))["rec"])
        except Exception:
            pass
    st = None if ent is None else ent.get("row", {}).get("status")
    return ("steps-files" if out else "none"), st, out


def load_ref(path):
    if path and "|" in path and not os.path.isabs(path):          # an E7 entry id (B50 -> the 10-step exact-L run)
        path = P.entry_path(path)
    try:
        r = json.load(open(path))["row"]
        return {s["step"]: s for s in r["steps"]}, r.get("status"), r.get("cfg")
    except Exception as ex:
        return {}, "unreadable: %s" % str(ex)[:100], None


def run_section(rid, label, e):
    eid = e["entry_id"]
    src, status, steps = load_steps(eid)
    ref, rst, rcfg = load_ref(e["ref_entry"]) if e.get("ref_entry") else ({}, None, None)
    L = ["## %s -- %s" % (rid, label), "",
         "Entry `%s`; source: %s; run status: %s; steps recorded: %d." % (eid, src, fmt(status), len(steps)),
         "Reference: `%s` (status %s, cfg %s)." % (os.path.basename(e.get("ref_entry") or "-"), rst, rcfg), "",
         "| step | status | stop fired | passes (cap) | cap binds | step error | ref step error | ratio | e_est | "
         "ref e_est | predictor rel. error norm(uP-uref)/norm(uref) | min rho u^P | min p u^P | min T u^P | min p last u^k | first non-finite |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    js = []
    for s in steps:
        k = s["step"]
        e7 = s.get("E7") or {}
        rs = ref.get(k) or {}
        err, rerr = s.get("step_err"), rs.get("step_err")
        ratio = (err / rerr) if (isinstance(err, float) and isinstance(rerr, float) and rerr > 0) else None
        passes = e7.get("passes") or []
        last_uk = passes[-1].get("u_k") if passes else None
        nf = e7.get("first_nonfinite_any_stage") or s.get("first_nonfinite")
        L.append("| %d | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            k, s.get("status"), s.get("stop_fired"), s.get("m_outer"), fmt(e7.get("outer_cap")), fmt(e7.get("cap_bound")),
            fmt(err), fmt(rerr), fmt(ratio, "%.2f"), fmt(s.get("e_est")), fmt(rs.get("e_est")),
            fmt(e7.get("uP_rel_err_vs_ref")), ph(e7.get("u_P"), "rho"), ph(e7.get("u_P"), "p"), ph(e7.get("u_P"), "T"),
            ph(last_uk, "p"), nf_str(nf)))
        js.append({"step": k, "status": s.get("status"), "step_err": err, "ref_step_err": rerr, "ratio": ratio,
                   "e_est": s.get("e_est"), "E7": e7, "ref_fgmres_its": rs.get("fgmres_its"),
                   "ref_m_outer": rs.get("m_outer"), "fgmres_its": s.get("fgmres_its")})
    L += ["", "Per outer pass (every step):", "",
          "| step | pass | norm(G)/norm(G0) | e_est | threshold | FGMRES its | CG its (total / mean per factor) | min rho u^k | "
          "min p u^k | min T u^k | ref FGMRES its (same step) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in steps:
        k = s["step"]
        e7 = s.get("E7") or {}
        rs = ref.get(k) or {}
        for p_ in e7.get("passes") or []:
            L.append("| %d | %d | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s |" % (
                k, p_["k"], fmt(p_.get("G_over_G0")), fmt(p_.get("e_est")), fmt(p_.get("threshold")),
                fmt(p_.get("fgmres_its")), fmt(p_.get("cg_its_total")), fmt(p_.get("cg_its_mean_per_factor"), "%.1f"),
                ph(p_.get("u_k"), "rho"), ph(p_.get("u_k"), "p"), ph(p_.get("u_k"), "T"), rs.get("fgmres_its")))
        pr = e7.get("pred") or {}
        if pr:
            L.append("| %d | predictor | %s |  |  |  |  |  |  |  |  |" % (k, json.dumps(pr, default=str)[:300]))
    return L + [""], {"run": rid, "label": label, "entry_id": eid, "status": status, "source": src, "steps": js}


def write(job=None, group=None, event=None):
    L = ["# E7 step-2 blow-up diagnosis: per-step tables", "",
         "Updated %s (job %s; %s %s).  Cell: heater (Q1a, t ~ 0.6) 128^3, dt = 20 dt_RK3, 10 steps." % (
             _now(), job, event or "", group or ""),
         "Step error = |u_{n+1} - u_ref(t_{n+1})| in the spec-2.9 norm (field-scaled RMS with the scales of u_n), "
         "u_ref = RK3 at dt_RK3 from the same state (the E6 tables' norm and reference).", ""]
    allj = []
    allg = P.groups(grid=64, nsteps=2) if os.environ.get("E7_SMOKE") == "1" else P.groups()
    for g, _, ents in allg:                       # all four runs, whatever E7_GROUP this chain carries
        for e in ents:
            sec, j = run_section(e["run"], e["label"], e)
            L += sec
            allj.append(j)
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    out = os.path.join(P.REPORT_DIR, "E7_per_step%s.md" % ("_" + P.RESULTS_SUB if P.RESULTS_SUB else ""))
    for path, txt in ((out, "\n".join(L) + "\n"), (out[:-3] + ".json", json.dumps(allj, indent=1, default=str))):
        tmp = path + ".tmp.%d" % os.getpid()
        with open(tmp, "w") as fh:
            fh.write(txt)
        os.replace(tmp, path)
    return out


if __name__ == "__main__":
    print(write(job=os.environ.get("SLURM_JOB_ID"), event="manual"))
