"""sp_pc_stats.py -- section-3 statistics of ONE pa_run HERM run from its production records (pa_run.child_herm ->
hermlocked_rec + hl_tables: seg_*/hl_records/{steps,passes,pieces,runs}.csv + ledger_by_step.json, and pa_run's own
seg_*/steps.jsonl).  Read-only, pure python + numpy.  Output keys are sp_stats.stats_bn's (same meaning) so the lead's
tables are uniform; sp_stats is imported, not edited.

Segments: a requeued run has seg_00, seg_01, ...; each is one process (fresh recorder, fresh ramp1d start from the rolling
checkpoint).  Steps of segment j after the start time of segment j+1 were redone there: they are dropped (counted in
'steps_superseded').  Statistics skip the first sp_stats.SKIP (10) counted steps of EVERY segment (spec section 4: after
any start or restart); the 'all_' columns keep them.

Conventions: pass k from 0; a solve stopping on pass k used k + 1 passes (hl 'passes' = len(attempt passes)).
"Full-step passes" = passes of the accepted full-step attempt over steps accepted as full steps.
Rejections: full attempts by hl reject_reason (rate -> rate_gt1, exit_rule -> exit_rule, else other) + rejected pieces
(their reason string via sp_stats._reason_class).  "update at rejection / tau": full attempts only, d_stop / tau_nu of the
step row (pieces' own threshold is not in the hl CSVs).  Rate: q of full-attempt passes k >= 1 (passes.csv).
First update / tau: d0_norm / tau_nu over full attempts.  f: per-step ledger f (sum of '<component>|f').

Identity checks (record-internal and across the two writers):
  attempts_eq_acc_plus_rej   full attempts (passes.csv kind full, k = 0) == accepted full steps + rejected attempts
                             (passes.csv full decision 'reject:*'); and runs.csv full_steps_accepted == accepted rows
  f_ledger_eq_stepsjsonl     per-step ledger f == pa_run steps.jsonl n_f of the same step (t equal), start included
  f_pass_eq_attempt_passes   sum ledger 'pass|f' == passes_accepted_full + passes_rejected_attempts (runs.csv)
  f_est_eq_accepted          sum ledger 'est|f' == full steps accepted (one estimate f per accepted step)
  passes_rows_eq_steps       per step: passes.csv full rows == steps.csv passes; piece rows == passes_pieces
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import sp_stats as SS  # noqa: E402

TOL_T = 1e-9


def _rd(p):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _rj(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def _i(x, d=0):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return d


def segment(seg):
    """one segment -> (list of per-step dicts in order, checks dict, info dict)"""
    hd = os.path.join(seg, "hl_records")
    st = _rd(os.path.join(hd, "steps.csv"))
    pa = _rd(os.path.join(hd, "passes.csv"))
    pc = _rd(os.path.join(hd, "pieces.csv"))
    ru = _rd(os.path.join(hd, "runs.csv"))[0]
    led = _rj(os.path.join(hd, "ledger_by_step.json"), {})
    js = [json.loads(l) for l in open(os.path.join(seg, "steps.jsonl")) if l.strip()]
    js_start = [r for r in js if str(r.get("kind", "")).startswith("start")]
    js_cnt = [r for r in js if not str(r.get("kind", "")).startswith("start")]
    full_rows, piece_rows = {}, {}
    for r in pa:
        if r["kind"] == "full":
            full_rows.setdefault(_i(r["step"]), []).append(r)
        elif r["kind"] == "piece":
            piece_rows.setdefault(_i(r["step"]), []).append(r)
    pcs = {}
    for r in pc:
        pcs.setdefault(_i(r["step"]), []).append(r)
    ck = dict(f_ledger_eq_stepsjsonl_bad=0, passes_rows_eq_steps_bad=0, t_match_bad=0)
    steps = []
    for j, s in enumerate(st):
        i = _i(s["step"])
        lg = json.loads(led.get("steps", {}).get(str(i), "{}"))
        nf = sum(v for k, v in lg.items() if k.split("|", 1)[-1] == "f")
        jr = js_cnt[j] if j < len(js_cnt) else {}
        if jr.get("n_f") is None or int(jr["n_f"]) != nf:
            ck["f_ledger_eq_stepsjsonl_bad"] += 1
        if s.get("t") not in ("", None) and jr.get("t") is not None and abs(float(s["t"]) - float(jr["t"])) > TOL_T:
            ck["t_match_bad"] += 1
        fr = full_rows.get(i, [])
        if len(fr) != _i(s["passes"]) or len(piece_rows.get(i, [])) != _i(s["passes_pieces"]):
            ck["passes_rows_eq_steps_bad"] += 1
        tau = SS._f(s.get("tau_nu"))
        steps.append(dict(
            t=SS._f(s.get("t")), outcome=s["outcome"], passes=_i(s["passes"]), passes_pieces=_i(s["passes_pieces"]),
            reject_reason=s.get("reject_reason") or "", d0=SS._f(s.get("d0_norm")), d_stop=SS._f(s.get("d_stop")),
            tau=tau, q=[SS._f(r["q"]) for r in fr if _i(r["k"]) >= 1 and SS._f(r["q"]) is not None],
            pieces=[dict(depth=_i(p["depth"]), passes=_i(p["passes"]), ok=(p["outcome"] == "accepted"),
                         reason=p.get("reason") or "") for p in pcs.get(i, [])],
            n_f=nf, pass_f=lg.get("pass|f", 0), est_f=lg.get("est|f", 0), wall=SS._f(jr.get("wall_s"))))
    k0 = [r for r in pa if r["kind"] == "full" and _i(r["k"]) == 0]
    rej = [r for r in pa if r["kind"] == "full" and r["decision"].startswith("reject")]
    acc = [s for s in st if s["outcome"] == "full"]
    ck["attempts_eq_acc_plus_rej"] = (len(k0) == len(acc) + len(rej)) and _i(ru["full_steps_accepted"]) == len(acc)
    ck["f_pass_eq_attempt_passes"] = (sum(s["pass_f"] for s in steps) ==
                                      _i(ru["passes_accepted_full"]) + _i(ru["passes_rejected_attempts"]))
    ck["f_est_eq_accepted"] = sum(s["est_f"] for s in steps) == len(acc)
    sl = json.loads(led.get("start", "{}") or "{}")
    ck["f_start_ledger_eq_stepsjsonl"] = (sum(v for k, v in sl.items() if k.endswith("|f")) ==
                                          sum(int(r.get("n_f") or 0) for r in js_start))
    ck["n_steps_hl_eq_stepsjsonl"] = len(st) == len(js_cnt)
    info = dict(start=_rj(os.path.join(seg, "start.json"), {}), end=_rj(os.path.join(seg, "end.json"), {}),
                hl_checks=_rj(os.path.join(hd, "checks.json"), {}), status=ru.get("status"))
    return steps, ck, info


def _block(steps):
    r = {}
    ns = len(steps)
    fb = [s for s in steps if s["outcome"] == "fallback"]
    full = [s for s in steps if s["outcome"] == "full"]
    r["n_steps"] = ns
    r["n_full"] = len(full)
    r["n_fallback"] = len(fb)
    r["n_failed_steps"] = ns - len(fb) - len(full)
    r["share_fallback"] = len(fb) / ns if ns else None
    fp = [s["passes"] for s in full]
    r.update({"fullpass_" + k: v for k, v in SS._summ(fp).items()})
    tot = sum(s["passes"] + s["passes_pieces"] for s in steps)
    r["passes_all_total"] = tot
    r["passes_per_step_incl_pieces_mean"] = tot / ns if ns else None
    for kk in (4, 5, 6):
        sel = [p for p in fp if p >= kk]
        r["share_full_ge%d" % kk] = len(sel) / len(fp) if fp else None
        r["share_allpasses_in_full_ge%d" % kk] = sum(sel) / tot if tot else None
    r["attempts_full"] = ns - r["n_failed_steps"]            # one full attempt per step under the lock
    r["attempts_full_accepted"] = len(full)
    r["attempts_full_rejected"] = len(fb)
    pcs = [p for s in steps for p in s["pieces"]]
    r["pieces"] = len(pcs)
    r["pieces_rejected"] = sum(1 for p in pcs if not p["ok"])
    dh = {}
    for p in pcs:
        dh[p["depth"]] = dh.get(p["depth"], 0) + 1
    r["pieces_by_depth"] = json.dumps(dict(sorted(dh.items())))
    pp = [p["passes"] for p in pcs]
    r["piece_passes_mean"] = float(np.mean(pp)) if pp else None
    r["piece_passes_max"] = int(max(pp)) if pp else None
    rc = dict(rate_gt1=0, exit_rule=0, other=0)
    rr = []
    for s in fb:
        k = {"rate": "rate_gt1", "exit_rule": "exit_rule"}.get(s["reject_reason"], "other")
        rc[k] += 1
        if s["d_stop"] is not None and s["tau"]:
            rr.append(s["d_stop"] / s["tau"])
    for p in pcs:
        if not p["ok"]:
            rc[SS._reason_class(p["reason"])] += 1
    r["rej_rate_gt1"], r["rej_exit_rule"], r["rej_other"] = rc["rate_gt1"], rc["exit_rule"], rc["other"]
    r["rej_update_over_tau_median"] = float(np.median(rr)) if rr else None
    q = [v for s in steps for v in s["q"]]
    r["rate_full_median"] = float(np.median(q)) if q else None
    r["rate_full_p90"] = SS._pct(q, 90)
    d0 = [s["d0"] / s["tau"] for s in steps if s["d0"] is not None and s["tau"]]
    r["first_update_over_tau_median"] = float(np.median(d0)) if d0 else None
    r["n_f"] = sum(s["n_f"] for s in steps)
    r["wall_steps_s"] = sum(s["wall"] or 0.0 for s in steps)
    r["passes_attempts_sum"] = sum(s["passes"] for s in steps)
    r["passes_pieces_sum"] = sum(s["passes_pieces"] for s in steps)
    return r


def stats_hl(run_dir, skip=SS.SKIP):
    """section-3 row of one pa_run HERM run (all its segments) + identity checks"""
    segs = sorted(glob.glob(os.path.join(run_dir, "seg_*")))
    segs = [s for s in segs if os.path.isfile(os.path.join(s, "hl_records", "steps.csv"))]
    if not segs:
        return dict(schema="pa_hl", status="no records", checks_ok=False, checks="{}")
    parts, checks, infos = [], {}, []
    for s in segs:
        st, ck, info = segment(s)
        parts.append(st)
        infos.append(info)
        for k, v in ck.items():
            checks.setdefault(k, [] if isinstance(v, bool) else 0)
            if isinstance(v, bool):
                checks[k].append(v)
            else:
                checks[k] += v
    sup = 0
    kept_main, kept_all = [], []
    for j, st in enumerate(parts):
        if j + 1 < len(parts):
            tn = float(infos[j + 1]["start"].get("t0", float("inf")))
            keep = [s for s in st if s["t"] is not None and s["t"] <= tn + TOL_T]
            sup += len(st) - len(keep)
            st = keep
        kept_all += st
        kept_main += st[skip:]
    out = dict(schema="pa_hl", segments=len(segs), steps_superseded=sup, n_counted_all=len(kept_all))
    out.update(_block(kept_main))
    allb = _block(kept_all)
    for k in ("n_steps", "share_fallback", "fullpass_mean", "fullpass_median", "fullpass_max", "n_f",
              "passes_per_step_incl_pieces_mean"):
        out["all_" + k] = allb[k]
    chk = {k: (all(v) if isinstance(v, list) else v) for k, v in checks.items()}
    out["checks"] = json.dumps(chk, sort_keys=True)
    out["checks_ok"] = bool(all(v if isinstance(v, bool) else v == 0 for v in chk.values()))
    last = infos[-1]
    out["status"] = (last["end"] or {}).get("status") or last.get("status")
    out["peak_bytes"] = max([int((i["end"] or {}).get("peak_bytes") or 0) for i in infos] or [0]) or None
    out["wall_run_s"] = sum(float((i["end"] or {}).get("wall_s") or 0.0) for i in infos)
    out["exit_rule_live"] = all(((i["start"] or {}).get("live") or {}).get("flags", {}).get("exit_rule") is True
                                and ((i["start"] or {}).get("live") or {}).get("budget") == 19 for i in infos)
    return out


if __name__ == "__main__":
    print(json.dumps(stats_hl(sys.argv[1]), indent=1, default=str))
