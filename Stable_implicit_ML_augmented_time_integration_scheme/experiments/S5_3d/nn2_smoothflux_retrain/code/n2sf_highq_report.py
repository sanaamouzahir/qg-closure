"""n2sf_highq_report.py -- RECORD-ONLY report (stdlib only): do the new nets let LARGER steps or pieces converge, so that order shows
at high q?  Reads (read only) the arm rows of plain g10s, net OUT and net IN and the equal-error searches; writes
<out>/md_highq/HIGHQ_REPORT.md and one csv per table.  Per case x rung x arm, never pooled.
    python -B n2sf_highq_report.py [--out RUN_N2SF] [--runs-dir DIR] [--plain-dir DIR] [--models DIR]
  --out        run_n2sf (default: $N2SF_OUT); the eval rows are <out>/json/halves_fullT_vs_ark3_3d/runs/<aid>/
  --runs-dir   the runs/ folder of the net arms and of the searches' json root (default <out>/json/<camp>/runs)
  --plain-dir  the folder of the plain g10s rows (default: <runs-dir>/g10s_plain if it exists, else gen/out's runs/g10s_plain)
  --models     the models folder (default $N2SF_POOL/models): maps a net arm id to OUT / IN by its weights sha
Keys (hfa rows): steps_detail[].kind ('three_step' = accepted full-dt step, 'three_step_substep_fallback' = fallback),
.fell_back, .attempts[].passes[] (k, rate_tested, q_D), .pieces[] (h, depth, ok, rates); err_T_rel_l2, err_T_scheme_norm, dt, N.
Searches: cmpmatch/<scheme>__<norm>/<aid>/<case>_N<N>.json (RK3, RK4, ARK4) and match[_scheme]/<aid>/... (ARK3): N_star, N_arm,
err_N_star, verdict.  These records carry NO cost ratio: the table gives the step-count ratio N*/N_arm and any '*ratio*' key a
record has; the priced cost ratios are sfc_report's (md/SMOOTH_FLUX_CMP.md, locked L40S prices)."""
import argparse
import csv
import glob
import json
import math
import os
import re
import statistics as St
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
while SI in sys.path:                                  # the stamped tree first (no tree module is imported here)
    sys.path.remove(SI)
sys.path.insert(0, SI)
sys.path.insert(1, CODE)
import n2sf_names as NM  # noqa: E402

CAMP = "halves_fullT_vs_ark3_3d"
SIZES = (2, 4, 8, 16)
COMPS = (("rk3", "cmpmatch/rk3__{n}"), ("rk4", "cmpmatch/rk4__{n}"), ("ark3", "{m}"), ("ark4", "cmpmatch/ark4__{n}"))


def _j(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def fin(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def med(v):
    v = [float(x) for x in v if fin(x)]
    return St.median(v) if v else None


def g(x, f="%.3g"):
    return "-" if not fin(x) else f % float(x)


# ------------------------------------------------------------------------------------------------ per row
def steps_of(r):
    """(accepted full-dt steps, fallback steps, failed, total) by steps_detail[].kind / fell_back / failed"""
    st = r.get("steps_detail") or []
    acc = sum(1 for s in st if s.get("kind") == "three_step" and not s.get("fell_back") and not s.get("failed"))
    fb = sum(1 for s in st if s.get("fell_back") or s.get("kind") == "three_step_substep_fallback")
    fail = sum(1 for s in st if s.get("failed"))
    return acc, fb, fail, len(st)


def piece_hist(r):
    """{(size, depth): count} of ACCEPTED pieces (pieces[].ok); size = round(dt / h) (2 = dt/2, ...); depth = pieces[].depth"""
    out = {}
    for s in r.get("steps_detail") or []:
        dt = float(s.get("dt") or r.get("dt") or 0)
        for p in s.get("pieces") or []:
            if not p.get("ok") or not fin(p.get("h")) or not dt:
                continue
            k = (int(round(dt / float(p["h"]))), p.get("depth"))
            out[k] = out.get(k, 0) + 1
    return out


def rates_of(r):
    """full attempts: k = 1 rate (rate_tested, else q_D: hfa_report's convention) and all k >= 1; pieces: rates[0] (pass 1) and all"""
    a1, aa, p1, pa = [], [], [], []
    for s in r.get("steps_detail") or []:
        for at in s.get("attempts") or []:
            for p in at.get("passes") or []:
                k = int(p.get("k") or 0)
                q = p.get("rate_tested", p.get("q_D"))
                if k >= 1 and fin(q):
                    aa.append(float(q))
                    if k == 1:
                        a1.append(float(q))
        for p in s.get("pieces") or []:
            rr = [float(x) for x in (p.get("rates") or []) if fin(x)]
            if rr:
                p1.append(rr[0])
                pa.extend(rr)
    return dict(att_first=med(a1), att_med=med(aa), n_att1=len(a1), piece_first=med(p1), piece_med=med(pa), n_piece=len(p1))


def orders(pts):
    """pts [(dt, e)] -> (least-squares slope of log e on log dt, [(dt1, dt2, p)] adjacent pairs, p = log(e1/e2)/log(dt1/dt2))"""
    pts = sorted((float(d), float(e)) for d, e in pts if fin(d) and fin(e) and float(e) > 0 and float(d) > 0)
    pairs = [(a[0], b[0], math.log(a[1] / b[1]) / math.log(a[0] / b[0])) for a, b in zip(pts, pts[1:]) if a[0] != b[0]]
    if len(pts) < 2:
        return None, pairs
    x = [math.log(d) for d, _ in pts]
    y = [math.log(e) for _, e in pts]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxx = sum((a - mx) ** 2 for a in x)
    return (sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx if sxx > 0 else None), pairs


# ------------------------------------------------------------------------------------------------ inputs
def arm_label(aid, shas):
    if aid.startswith(NM.ARM_PLAIN):
        return "plain"
    m = re.match(re.escape(NM.ARM_NET) + r"__w([0-9a-f]{8})", aid)
    if m:
        return "net %s" % shas.get(m.group(1), m.group(1))
    return None


def load(runs_dir, plain_dir, shas):
    rows = []
    dirs = [d for d in glob.glob(os.path.join(runs_dir, NM.ARM_NET + "__w*"))]
    for d, fixed in [(plain_dir, "plain")] + [(d, None) for d in dirs]:
        for p in sorted(glob.glob(os.path.join(d, "*_N*.json"))):
            if p.endswith((".error.json", ".attempts.json")):
                continue
            r = _j(p)
            if not r:
                continue
            aid = r.get("arm_id") or os.path.basename(d)
            lab = fixed or arm_label(aid, shas)
            if lab:
                rows.append(dict(r=r, arm=lab, aid=aid, case=r.get("case"), N=int(r.get("N") or 0), path=p))
    return rows


def model_shas(models):
    out = {}
    for w, name in (("OUT", "n2sf_out_picard"), ("IN", "n2sf_in_picard_loop1")):
        m = _j(os.path.join(models or "", name, "manifest.json")) or {}
        if m.get("weights_sha256"):
            out[m["weights_sha256"][:8]] = w
    return out


def search(jroot, aid, case, N, scheme, norm):
    if scheme == "ark3":
        f = "match" if norm == "rel_l2" else "match_scheme"
        p = os.path.join(jroot, f, aid, "%s_N%04d.json" % (case, N))
    else:
        p = os.path.join(jroot, "cmpmatch", "%s__%s" % (scheme, norm), aid, "%s_N%04d.json" % (case, N))
    return _j(p), p


# ------------------------------------------------------------------------------------------------ report
def write(out, runs_dir=None, plain_dir=None, models=None):
    jroot = os.path.join(out, "json", CAMP)
    runs_dir = runs_dir or os.path.join(jroot, "runs")
    if not plain_dir:
        cand = os.path.join(runs_dir, NM.ARM_PLAIN)
        plain_dir = cand if os.path.isdir(cand) else os.path.join(out, "gen", "out", "json", CAMP, "runs", NM.ARM_PLAIN)
    jroot = os.path.dirname(runs_dir)
    shas = model_shas(models)
    rows = load(runs_dir, plain_dir, shas)
    order_k = {"plain": 0}
    key = lambda x: (x["case"], -x["N"], order_k.get(x["arm"], 1), x["arm"])     # noqa: E731
    rows.sort(key=key)
    md = os.path.join(out, "md_highq")
    os.makedirs(md, exist_ok=True)
    T = {}
    T["1_steps"] = [dict(case=x["case"], N=x["N"], dt_over_h=x["r"].get("dt_over_h_rk3"), arm=x["arm"],
                         **dict(zip(("accepted_full", "fallback", "failed", "steps"), steps_of(x["r"])))) for x in rows]
    T["2_pieces"] = []
    for x in rows:
        h = piece_hist(x["r"])
        d = dict(case=x["case"], N=x["N"], arm=x["arm"])
        for s in SIZES:
            d["dt/%d" % s] = sum(v for (sz, _dp), v in h.items() if sz == s)
        d["other sizes"] = sum(v for (sz, _dp), v in h.items() if sz not in SIZES)
        d["by depth"] = " ".join("d%s:%d" % (dp, sum(v for (_s, dd), v in h.items() if dd == dp)) for dp in sorted(set(dd for _s, dd in h),
                                                                                                                    key=str))
        T["2_pieces"].append(d)
    T["3_rates"] = [dict(case=x["case"], N=x["N"], arm=x["arm"], **rates_of(x["r"])) for x in rows]
    T["4_error"] = [dict(case=x["case"], N=x["N"], arm=x["arm"], dt=x["r"].get("dt"), completed=x["r"].get("completed"),
                         err_rel_l2=x["r"].get("err_T_rel_l2"), err_scheme=x["r"].get("err_T_scheme_norm")) for x in rows]
    T["4b_orders"] = []
    for c in sorted(set(x["case"] for x in rows)):
        for a in sorted(set(x["arm"] for x in rows if x["case"] == c), key=lambda s: (order_k.get(s, 1), s)):
            rr = [x["r"] for x in rows if x["case"] == c and x["arm"] == a and x["r"].get("completed")]
            for norm, k in (("rel_l2", "err_T_rel_l2"), ("scheme", "err_T_scheme_norm")):
                ls, pr = orders([(r.get("dt"), r.get(k)) for r in rr])
                T["4b_orders"].append(dict(case=c, arm=a, norm=norm, rungs=len(rr), least_squares=ls,
                                           adjacent=" ".join("%.4g/%.4g:%s" % (d1, d2, g(p, "%.2f")) for d1, d2, p in pr)))
    T["5_equal_error"] = []
    for x in rows:
        for sc, _t in COMPS:
            for norm in ("rel_l2", "scheme"):
                m, _p = search(jroot, x["aid"], x["case"], x["N"], sc, norm)
                if m is None:
                    continue
                ns = m.get("N_star")
                rk = {k: v for k, v in m.items() if "ratio" in k}
                T["5_equal_error"].append(dict(case=x["case"], N=x["N"], arm=x["arm"], comparator=sc, norm=norm,
                                               N_star=ns if ns is not None else "not found", N_arm=m.get("N_arm", x["N"]),
                                               steps_ratio=(float(ns) / float(m.get("N_arm") or x["N"])) if ns else None,
                                               err_N_star=m.get("err_N_star"), ratio_keys=json.dumps(rk) if rk else "-",
                                               verdict=str(m.get("verdict", ""))[:70]))
    for name, tab in T.items():
        with open(os.path.join(md, "%s.csv" % name), "w", newline="") as fh:
            if tab:
                w = csv.DictWriter(fh, fieldnames=list(tab[0]))
                w.writeheader()
                w.writerows(tab)
    L = ["# High q: do the new nets let larger steps or pieces converge?", "",
         "Record only. Per case x rung x arm (plain, net OUT, net IN); nothing pooled. Plain rows: the g10s plain ladder of Part 2's "
         "stop-fix run (%s). Net rows: %s. Arm ids: %s." % (plain_dir, runs_dir, sorted(set((x["arm"], x["aid"]) for x in rows))), "",
         "**In-sample caveat.** These ladders march the same cases, start states, windows and rungs that produced the training data; "
         "only the last time third was held out. The error at T is at the end of that held-out third.", "",
         "Columns:",
         "- 1: accepted full-dt steps = steps_detail kind 'three_step' (not fell_back, not failed); fallback = fell_back or kind "
         "'three_step_substep_fallback'.",
         "- 2: accepted pieces (pieces[].ok) by size dt/h_piece = 2, 4, 8, 16 (dt/2 ...) and by halving depth (pieces[].depth).",
         "- 3: first-pass rate: full attempts k = 1 rate_tested (else q_D), pieces rates[0]; medians; 'med' = median over all passes "
         "k >= 1.",
         "- 4: error at T in both norms; order = least-squares slope of log e on log dt over completed rungs, and adjacent pairs "
         "p = log(e1/e2)/log(dt1/dt2).",
         "- 5: equal-error search per comparator and norm: N* (None -> 'not found'), steps ratio N*/N_arm. The search records hold "
         "no cost ratio; priced ratios are in md/SMOOTH_FLUX_CMP.md.", ""]
    for name, tab in T.items():
        L += ["## %s" % name, ""]
        if not tab:
            L += ["(no rows)", ""]
            continue
        cols = list(tab[0])
        L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for d in tab:
            L.append("| " + " | ".join(g(v) if isinstance(v, float) else str(v) for v in d.values()) + " |")
        L.append("")
    p = os.path.join(md, "HIGHQ_REPORT.md")
    with open(p, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("[highq] %s: %d arm rows; tables %s" % (p, len(rows), {k: len(v) for k, v in T.items()}), flush=True)
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.environ.get("N2SF_OUT"))
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--plain-dir", default=None)
    ap.add_argument("--models", default=os.path.join(os.environ["N2SF_POOL"], "models") if os.environ.get("N2SF_POOL") else None)
    a = ap.parse_args(argv)
    if not a.out:
        print("--out (or N2SF_OUT) is required", file=sys.stderr)
        return 2
    write(a.out, a.runs_dir, a.plain_dir, a.models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
