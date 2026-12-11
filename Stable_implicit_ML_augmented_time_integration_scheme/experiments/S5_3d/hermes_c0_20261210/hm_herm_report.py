"""hm_herm_report.py -- the HERM 2-D campaign report, one row per case x rung, built ONLY from the runs' own hl_records
tables + pa_run segment logs (coordinator / Sanaa 11 Dec).  Laptop or CPU-job analysis of fetched files; no solver.

Input layout (a fetched copy of a campaign RUN; several --root allowed, later roots add cases):
  ROOT/runs/<case>/rung<r>/seg_XX/{start.json, steps.jsonl, hl_records/{steps.csv, passes.csv, ledger_by_step.json,
  runs.csv}}, ROOT/runs/<case>/rung<r>/meta.json, ROOT/smoke/<case>/verify.json (D per rung), ROOT/report/errors_2d.json
Definitions (RECONCILE_HERM_C0.md, one definition for HERM and HERMES):
  steps       full steps after the start (accepted + fallen back), DEDUP: a segment's rows whose step ends after the next
              segment's restart time t0 were computed twice (requeue) and are dropped
  passes      every pass of a step after the start: accepted full attempt + rejected full attempts + pieces
              (steps.csv passes + passes_pieces)
  fallback    a step whose full attempt was rejected (reason rate or exit_rule) and was redone as dt/2 pieces
  rate        q = |d_k| / |d_(k-1)| of the full-attempt passes (passes.csv q, kind full, k >= 1); share_gt_0.4 = the
              share of those passes with q > 0.4 (HERMES gate lower bound); share_gate = q in (0.4, 2.5] and k >= 2
  f           f + f_fd ledger calls of the step (ledger_by_step.json; the start excluded)
  wall        steps.jsonl wall_s per step (plain measured; the GPU was SHARED with other tasks: not alone timings)
  error       pa_run errors(): rel L2 over the 5 flow channels (rho, rho u, rho v, rho w, E), plain Euclidean norm,
              against the case's RK3 reference at h_ref/2 (ref_h2); floor = (8/7) |u_h - u_h2| / |u_h2|; only the times
              pa_run computed (T_EARLY = 4 and t_end); others = not computed
  D           dt x rho(L_heat) at u(0) (smoke/<case>/verify.json D_per_rung)
Usage: python hm_herm_report.py --root DIR [--root DIR ...] --out-md FILE --out-csv FILE"""
import argparse
import csv
import glob
import json
import math
import os


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def jl(p):
    out = []
    if os.path.isfile(p):
        with open(p) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def f_all(led):
    return sum(int(n) for op, n in (led or {}).items()
               if op in ("f", "f_fd") or op.endswith("|f") or op.endswith("|f_fd"))


def task_rows(td):
    """per-step dicts (dedup flag set) and per-pass q lists of one task folder"""
    segs = sorted(glob.glob(os.path.join(td, "seg_*")))
    starts = [rjson(os.path.join(s, "start.json"), {}) for s in segs]
    steps, qs, nseg_missing = [], [], []
    for i, s in enumerate(segs):
        hd = os.path.join(s, "hl_records")
        sp = os.path.join(hd, "steps.csv")
        if not os.path.isfile(sp):
            nseg_missing.append(os.path.basename(s))
            continue
        with open(sp) as fh:
            st = list(csv.DictReader(fh))
        L = rjson(os.path.join(hd, "ledger_by_step.json"), {}) or {}
        ls = L.get("steps") or {}
        js = [r for r in jl(os.path.join(s, "steps.jsonl")) if not str(r.get("kind") or "").startswith("start")]
        t_next = float(starts[i + 1]["t0"]) if i + 1 < len(segs) and "t0" in starts[i + 1] else None
        sup = set()
        for j, x in enumerate(st):
            t = float(x["t"])
            led = ls.get(str(j))
            led = json.loads(led) if isinstance(led, str) else led
            superseded = t_next is not None and t > t_next + 1e-9
            if superseded:
                sup.add(int(x["step"]))
            steps.append(dict(seg=i, step=int(x["step"]), t=t, outcome=x["outcome"],
                              passes=int(x["passes"] or 0) + int(x["passes_pieces"] or 0),
                              passes_attempt=int(x["passes"] or 0), passes_pieces=int(x["passes_pieces"] or 0),
                              reject_reason=x["reject_reason"], reject_pass=x["reject_pass"],
                              depth=(None if x["deepest_level"] == "" else int(x["deepest_level"])),
                              f=(None if led is None else f_all(led)),
                              wall=(js[j].get("wall_s") if j < len(js) else None), superseded=superseded,
                              resumed_seg=bool(starts[i].get("resumed")), t0_seg=starts[i].get("t0")))
        pp = os.path.join(hd, "passes.csv")
        if os.path.isfile(pp):
            with open(pp) as fh:
                for x in csv.DictReader(fh):
                    if x["kind"] != "full" or x["q"] in ("", None) or int(x["step"]) in sup:
                        continue
                    qs.append((int(x["k"]), float(x["q"])))
    return steps, qs, nseg_missing


def row_of(case, r, td, meta, D, errs):
    steps, qs, miss = task_rows(td)
    keep = [x for x in steps if not x["superseded"]]
    n = len(keep)
    ps = [x["passes"] for x in keep]
    fb = [x for x in keep if x["outcome"] == "fallback"]
    depths = [x["depth"] for x in fb if x["depth"] is not None]
    q = [v for _, v in qs]
    fs = [x["f"] for x in keep if x["f"] is not None]
    ws = [x["wall"] for x in keep if x["wall"] is not None]
    row = dict(case=case, rung=r, cfl_acoustic=meta.get("cfl"), dt=meta.get("dt"), D=D, t_end_meta=meta.get("t_end"),
               t_reached=(max([x["t"] for x in keep]) if keep else None), steps=n,
               steps_superseded_dropped=len(steps) - n, segments=len(glob.glob(os.path.join(td, "seg_*"))),
               segments_without_hl_records=";".join(miss),
               passes_per_step_mean=(sum(ps) / n if n else None), passes_per_step_median=pct(ps, 0.5),
               passes_per_step_p90=pct(ps, 0.9), passes_per_step_max=(max(ps) if ps else None),
               share_le3=(sum(1 for p in ps if p <= 3) / n if n else None),
               share_4_6=(sum(1 for p in ps if 4 <= p <= 6) / n if n else None),
               share_7_10=(sum(1 for p in ps if 7 <= p <= 10) / n if n else None),
               share_gt10=(sum(1 for p in ps if p > 10) / n if n else None),
               fallback_pct=(100.0 * len(fb) / n if n else None),
               fallback_rate_reject=sum(1 for x in fb if x["reject_reason"] == "rate"),
               fallback_exit_rule=sum(1 for x in fb if x["reject_reason"] == "exit_rule"),
               piece_depth_max=(max(depths) if depths else None),
               piece_depth_hist=json.dumps({str(d): depths.count(d) for d in sorted(set(depths))}),
               rejected_attempt_passes=sum(x["passes_attempt"] for x in fb),
               piece_passes=sum(x["passes_pieces"] for x in keep),
               exit_rule_hits=sum(1 for x in keep if x["reject_reason"] == "exit_rule"),
               rate_passes=len(q), rate_median=pct(q, 0.5), rate_p90=pct(q, 0.9),
               rate_share_gt_0p4=(sum(1 for v in q if v > 0.4) / len(q) if q else None),
               rate_share_gate=(sum(1 for k, v in qs if 0.4 < v <= 2.5 and k >= 2) / len(qs) if qs else None),
               f_per_step=(sum(fs) / len(fs) if fs else None), f_total=sum(fs),
               wall_per_step_s=(sum(ws) / len(ws) if ws else None), wall_flag="shared GPU (not alone)",
               exit_rule="ON")
    for t in (2.0, 4.0, 6.0, 8.0):
        e = errs.get((case, t, r))
        row["err_t%g" % t] = e
        row["floor_t%g" % t] = errs.get((case, t, "ref_floor"))
    return row, steps


def jumps(rows, steps_by):
    """adjacent-rung jumps in fallback % or passes/step (>= 3x or >= 5 points), with the time / start / resume evidence"""
    out = []
    by = {}
    for x in rows:
        by.setdefault(x["case"], []).append(x)
    for case, rs in by.items():
        rs = sorted(rs, key=lambda x: x["rung"])
        for a, b in zip(rs, rs[1:]):
            fa, fb_ = a["fallback_pct"] or 0.0, b["fallback_pct"] or 0.0
            pa, pb = a["passes_per_step_mean"] or 0.0, b["passes_per_step_mean"] or 0.0
            big_f = abs(fb_ - fa) >= 5.0 or (min(fa, fb_) > 0 and max(fa, fb_) / min(fa, fb_) >= 3 and abs(fb_ - fa) >= 1)
            big_p = pa and pb and max(pa, pb) / min(pa, pb) >= 1.5
            if not (big_f or big_p):
                continue
            ev = {}
            for x in (a, b):
                st = [s for s in steps_by[(case, x["rung"])] if not s["superseded"]]
                tmax = max(s["t"] for s in st) if st else 0.0
                bins = [0.0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8.0001]
                win = []
                for lo, hi in zip(bins, bins[1:]):
                    w = [s for s in st if lo <= s["t"] < hi]
                    if w:
                        win.append("t %g-%g: %.1f %%" % (lo, min(hi, 8), 100.0 * sum(1 for s in w if s["outcome"] == "fallback") / len(w)))
                # start window = first 50 steps of the run; resume windows = first 50 steps of every resumed segment
                first = [s for s in st if s["seg"] == 0][:50]
                res = []
                for sg in sorted({s["seg"] for s in st if s["resumed_seg"]}):
                    res += [s for s in st if s["seg"] == sg][:50]
                rest = [s for s in st if s not in first and s not in res]
                share = lambda w: (100.0 * sum(1 for s in w if s["outcome"] == "fallback") / len(w)) if w else None
                rr = {}
                for s in st:
                    if s["outcome"] == "fallback":
                        rr[s["reject_reason"]] = rr.get(s["reject_reason"], 0) + 1
                ev[x["rung"]] = dict(cfl=x["cfl_acoustic"], fallback_pct=x["fallback_pct"], passes=x["passes_per_step_mean"],
                                     by_time=win, start_window_pct=share(first), resume_windows_pct=share(res),
                                     rest_pct=share(rest), reject_reasons=rr, t_reached=tmax)
            out.append(dict(case=case, rungs=(a["rung"], b["rung"]), evidence=ev))
    return out


def fmt(v, f="%.3g"):
    if v is None or v == "":
        return "–"
    if isinstance(v, float):
        return f % v
    return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-csv", required=True)
    a = ap.parse_args(argv)
    rows, steps_by = [], {}
    for root in a.root:
        errs = {}
        for e in rjson(os.path.join(root, "report", "errors_2d.json"), []) or []:
            if "rel_l2" in e:
                errs[(e["case"], float(e["t"]), e["rung"])] = e["rel_l2"]
        for cd in sorted(glob.glob(os.path.join(root, "runs", "*"))):
            case = os.path.basename(cd)
            ver = rjson(os.path.join(root, "smoke", case, "verify.json"), {}) or {}
            for td in sorted(glob.glob(os.path.join(cd, "rung*"))):
                r = int(os.path.basename(td)[4:])
                if not glob.glob(os.path.join(td, "seg_*", "hl_records", "steps.csv")):
                    continue
                meta = rjson(os.path.join(td, "meta.json"), {}) or {}
                Dr = (ver.get("D_per_rung") or [None] * 4)[r]
                row, st = row_of(case, r, td, meta, Dr, errs)
                rows = [x for x in rows if not (x["case"] == case and x["rung"] == r)] + [row]
                steps_by[(case, r)] = st
    rows.sort(key=lambda x: (x["case"], x["rung"]))
    keys = list(rows[0].keys()) if rows else []
    with open(a.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, lineterminator="\n")
        w.writeheader()
        for x in rows:
            w.writerow(x)
    J = jumps(rows, steps_by)
    L = []
    L.append("# HERM 2-D campaign: per case and rung (built from hl_records only)\n")
    L.append("Locked HERM, exit rule ON. Every column follows one definition (RECONCILE_HERM_C0.md):\n")
    L.append("- **Steps:** full steps after the start. Rows that a requeue computed twice are dropped.")
    L.append("- **Passes:** every pass of a step: the accepted attempt, rejected attempts and dt/2 pieces.")
    L.append("- **f:** f + f_fd calls per step, the start excluded.")
    L.append("- **Rate:** q = |d_k|/|d_(k-1)| of full-attempt passes. The share above 0.4 is where the HERMES gate's lower bound is met; 'gate' also requires q ≤ 2.5 and k ≥ 2.")
    L.append("- **Wall:** measured per step, plain, on a GPU SHARED with other tasks, so these are not alone timings.")
    L.append("- **D:** dt × ρ(L_heat) at u(0).")
    L.append("- **Error:** relative L2 over the 5 flow channels, plain Euclidean norm, against the case's RK3 reference at h_ref/2 (ref_h2). The floor is (8/7)|u_h − u_h2|/|u_h2|. pa_run computed only t = 4 and t = 8; t = 2 and t = 6 were not computed ('–').\n")
    L.append("All columns, including the floors and the piece-depth histograms, are in the csv beside this file.\n")
    L.append("## Step, pass and fallback table\n")
    L.append("| case | rung | CFL (acoustic) | dt | D | steps | passes/step mean / median / p90 / max | share ≤3 / 4–6 / 7–10 / >10 | fallback % (rate / exit) | max piece depth | rejected-attempt passes | exit-rule hits |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        L.append("| %s | %d | %s | %s | %s | %d | %s / %s / %s / %s | %s / %s / %s / %s | %s (%d / %d) | %s | %d | %d |" % (
            x["case"], x["rung"], fmt(x["cfl_acoustic"]), fmt(x["dt"], "%.3e"), fmt(x["D"], "%.3g"), x["steps"],
            fmt(x["passes_per_step_mean"], "%.2f"), fmt(x["passes_per_step_median"], "%.0f"),
            fmt(x["passes_per_step_p90"], "%.0f"), fmt(x["passes_per_step_max"]),
            fmt(x["share_le3"], "%.2f"), fmt(x["share_4_6"], "%.2f"), fmt(x["share_7_10"], "%.2f"),
            fmt(x["share_gt10"], "%.3f"), fmt(x["fallback_pct"], "%.2f"), x["fallback_rate_reject"],
            x["fallback_exit_rule"], fmt(x["piece_depth_max"]), x["rejected_attempt_passes"], x["exit_rule_hits"]))
    L.append("\n## Rate, cost, wall and error table\n")
    L.append("| case | rung | rate median / p90 | share q > 0.4 / gate | f+f_fd per step | wall per step, s (shared GPU) | error t = 2 / 4 / 6 / 8 | floor t = 4 / 8 | t reached |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        L.append("| %s | %d | %s / %s | %s / %s | %s | %s | %s / %s / %s / %s | %s / %s | %s |" % (
            x["case"], x["rung"], fmt(x["rate_median"], "%.3f"), fmt(x["rate_p90"], "%.3f"),
            fmt(x["rate_share_gt_0p4"], "%.3f"), fmt(x["rate_share_gate"], "%.3f"), fmt(x["f_per_step"], "%.2f"),
            fmt(x["wall_per_step_s"], "%.2f"), fmt(x["err_t2"]), fmt(x["err_t4"]), fmt(x["err_t6"]),
            fmt(x["err_t8"]), fmt(x["floor_t4"]), fmt(x["floor_t8"]), fmt(x["t_reached"], "%.2f")))
    L.append("\n## Jumps between adjacent rungs (fallback % or passes/step)\n")
    L.append("A jump here means a fallback change of at least 5 percentage points, or at least 3× with at least 1 point, or a passes/step ratio of at least 1.5. The evidence per rung is:\n")
    L.append("- the fallback share in time windows;")
    L.append("- the first 50 steps of the run (start);")
    L.append("- the first 50 steps of every resumed segment (resume);")
    L.append("- all remaining steps;")
    L.append("- the reject reasons.\n")
    if not J:
        L.append("None.\n")
    for j in J:
        L.append("### %s: rung %d → rung %d\n" % (j["case"], j["rungs"][0], j["rungs"][1]))
        for r, ev in j["evidence"].items():
            L.append("Rung %d (CFL %s): fallback %s %%, passes/step %s. Start window %s %%, resume windows %s %%, rest %s %%. Reject reasons %s." % (
                r, fmt(ev["cfl"]), fmt(ev["fallback_pct"], "%.2f"), fmt(ev["passes"], "%.2f"),
                fmt(ev["start_window_pct"], "%.1f"), fmt(ev["resume_windows_pct"], "%.1f"), fmt(ev["rest_pct"], "%.2f"),
                json.dumps(ev["reject_reasons"])))
            L.append("")
            L.append("By time: " + "; ".join(ev["by_time"]) + ".\n")
    with open(a.out_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(json.dumps(J, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
