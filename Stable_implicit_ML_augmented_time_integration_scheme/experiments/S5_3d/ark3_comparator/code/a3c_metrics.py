"""a3c_metrics.py -- the ONE module that computes the part C step / piece / pass metrics of the ARK3 comparator job (L009:
every table, csv and plot of a3c_report.py takes them from here).  No jax; reads the item json of a3c.py halves.

Definitions (Sanaa 1 Nov, the part C record list):
  q_k        = |D_k| / |D_(k-1)| (the applied update's secant; = the plain secant on a pass without the net)
  q_plain_k  = |d_k| / |d_(k-1)| (the plain Picard secant)
  gate       = the g7 gate secant q_Phi of the pass (pieces of the net arms, passes k >= 1)
  stats      = n, mean, median, max, fraction > 1 of a series (finite entries only, L016)
  true contraction = e_(k+1) / e_k vs the piece's Newton root (arm D only)."""
import math

import numpy as np


def fin(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def stats(v):
    v = [float(x) for x in (v or []) if fin(x)]
    if not v:
        return dict(n=0, mean=None, median=None, max=None, frac_gt1=None)
    return dict(n=len(v), mean=float(np.mean(v)), median=float(np.median(v)), max=float(max(v)),
                frac_gt1=sum(1 for x in v if x > 1.0) / len(v))


def secants(norms):
    """|x_k| / |x_(k-1)|, k >= 1 (None where undefined)"""
    out = []
    for k in range(1, len(norms or [])):
        a, b = norms[k - 1], norms[k]
        out.append(float(b) / float(a) if (fin(a) and fin(b) and float(a) > 0) else None)
    return out


def piece_metrics(pc):
    """one piece: its pass series and summaries"""
    q = secants(pc.get("D"))
    qp = secants(pc.get("d"))
    gate = [g[1] for g in (pc.get("gate") or [])]
    tc = ((pc.get("diag") or {}).get("true_contraction")) or []
    return dict(q=q, q_plain=qp, gate=gate, q_stats=stats(q), q_plain_stats=stats(qp), gate_stats=stats(gate),
                true_contraction_stats=stats(tc), c_over_d=[x for x in (pc.get("c_over_d") or [])],
                c_over_d_stats=stats(pc.get("c_over_d")))


def piece_list(pcs, ok_only=True):
    """the piece sequence of a step as fractions of dt in time order (converged pieces only by default)"""
    return [round(float(p["h_over_dt"]), 9) for p in sorted(pcs or [], key=lambda p: (p["t0"], -p["h"]))
            if (p.get("ok") or not ok_only)]


def step_metrics(it):
    """one (cell, arm, step) item: fallback, pieces, passes, q, rules, net, non-finite events"""
    c = it.get("completed") or {}
    det = c.get("detail") or {}
    pcs = c.get("pieces") or []
    cnt = det.get("counters") or {}
    att = det.get("attempts") or []
    att_passes = det.get("attempt_passes") or []
    q_att = [x for ps in att_passes for x in [p.get("q_D") for p in ps if int(p.get("k") or 0) >= 1]]
    if not q_att and det.get("attempt_rates"):
        q_att = list(det["attempt_rates"])
    q_att_plain = secants(det.get("attempt_du"))
    pm = [piece_metrics(p) for p in pcs]
    q_pieces = [x for m in pm for x in m["q"]]
    rej = [p for p in pcs if not p.get("ok")]
    rules = {}
    for p in rej:
        rules[p.get("rule")] = rules.get(p.get("rule"), 0) + 1
    att_reason = det.get("attempt_reason") or det.get("fallback_reason")
    return dict(
        kind=c.get("kind"), fell_back=c.get("step_kind") == "three_step_substep_fallback",
        attempt_reason=att_reason, attempt_npass=det.get("attempt_npass"),
        attempt_reject_rule=attempt_rule(att_reason), attempts=len(att) or (1 if det.get("attempt_npass") else 0),
        attempt_rejected_at_pass=(det.get("attempt_npass") if c.get("step_kind") == "three_step_substep_fallback"
                                  else None),
        attempt_last_rate=(det["attempt_rates"][-1] if det.get("attempt_rates") else None),
        n_halvings=len(rej), depth_max=max([int(p.get("depth", 0)) for p in pcs], default=0),
        pieces=piece_list(pcs), pieces_all=piece_list(pcs, ok_only=False), n_pieces=len(pcs), n_pieces_failed=len(rej),
        piece_rules=rules, passes_attempt=det.get("attempt_npass") or c.get("npass"),
        passes_pieces=sum(int(p.get("npass", 0)) for p in pcs),
        caps_hit=sum(1 for p in pcs if p.get("rule") == "cap"), L_refresh_pieces=sum(int(p.get("n_refresh", 0)) for p in pcs),
        L_refresh_step=cnt.get("n_Lrefresh_sub"), net_calls_pieces=sum(int(p.get("n_net", 0)) for p in pcs),
        nonfinite_net=sum(int(p.get("n_nonfinite", 0)) for p in pcs),
        q_attempt=stats(q_att), q_attempt_plain=stats(q_att_plain), q_pieces=stats(q_pieces),
        counters={k: cnt.get(k) for k in ("n_reject_rate_gt1", "n_reject_slow", "n_reject_cap", "n_reject_diverged",
                                          "n_reject_nonfinite_rate", "n_retry", "n_subfb", "n_starthalve")})


def attempt_rule(reason):
    """the named rule that rejected the full-step g7 attempt, from its reason text (record only)"""
    r = str(reason or "").lower()
    if not r:
        return None
    for key, name in (("rate", "g7 rate rule (rate > 1 at once / slow passes > 0.98)"), ("cap", "60-pass cap"),
                      ("contract", "corrections did not contract"), ("non-finite", "non-finite"),
                      ("nonfinite", "non-finite"), ("inadmissible", "inadmissible / blown up"),
                      ("blown", "inadmissible / blown up"), ("predfallback", "predictor failure")):
        if key in r:
            return name
    return "other: " + r[:60]


def q_map(items):
    """the cell's q_map for one arm (the cost lane's rule, c3d.q_map_of: median over the formula attempts of the median
    secant |d_k| / |d_(k-1)|, k >= 1) from the recorded attempt |d| series"""
    meds = []
    for it in items:
        q = [x for x in secants(((it.get("completed") or {}).get("detail") or {}).get("attempt_du")) if fin(x)]
        if q:
            meds.append(float(np.median(q)))
    return float(np.median(meds)) if meds else None
