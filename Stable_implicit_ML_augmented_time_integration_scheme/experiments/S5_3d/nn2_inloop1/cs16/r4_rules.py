"""r4_rules.py -- the two scheme-rule changes of the rules4 job (Sanaa 18 Nov), installed per scheme INSTANCE
(rhem3 / rhem4 / rhem5 unchanged; instance attributes wrap the bound methods, as cs_eref does).  No jax at import.

FIX (iii), HERMES (install_rate_fix): on a PLAIN pass (no net call: gate closed, cap closed, cross pass) that FOLLOWS
a NET pass, the reject test (from k >= 2: rate > 1 -> reject 'rate_gt1') reads q_d = |d_k| / |d_(k-1)| (the plain
updates; rhem3 records it as q_d) instead of |d_k| / |D_(k-1)| (the net-shrunk denominator).  Everything else of the
decision is rhem3._v3_decide's: the floor on |D_k| = |d_k| first, the full-step theta stop F(q) |D_k| <= theta e_ref
with q = the scheme's own rate.  Full steps AND pieces (with piece_floor_reads 'D' every piece pass goes through
_v3_decide).  mode 'off': installed, decisions unchanged (rhem3's), the would-be changes counted (record only).

EXIT RULE, HERM full steps (install_exit_rule): at each full-step pass k >= 2 (0-based), AFTER rhem3's tests (floor,
rate > 1, theta) returned no decision:
    target = max(floor nu, theta e_ref (1 - q_k) / q_k  if e_ref exists)
    passes_needed = ceil( ln(|d_k| / target) / ln(1 / q_k) )
    k + passes_needed > BUDGET  ->  reject 'pass_budget' (the step falls back as usual: dt/2 + dt/2)
q_k = the rate rhem3's test read (|d_k| / |d_(k-1)|); q_k >= 1 -> passes_needed = inf; q_k <= 0 -> 1.  Pieces are NOT
covered (assumption, stated in the report).  act False: installed, never rejects, the would-be rejects at the budget recorded.
Records (instance): sch.v3cnt r4_* counters (row v3_counters) and sch.r4_log (one row per event; r4_events.csv)."""
import math

EV_COLS = ("ev", "member", "k", "nd", "nu", "q", "q_d", "floor_nu", "e_ref", "target", "passes_needed", "budget",
           "orig", "new", "acted")


def passes_needed(nd, q, target):
    """pure: ceil(ln(nd / target) / ln(1 / q)); q >= 1 -> inf; q <= 0 -> 1; nd <= target -> 0"""
    nd, q, target = float(nd), float(q), float(target)
    if not (math.isfinite(nd) and math.isfinite(q) and math.isfinite(target)) or target <= 0.0:
        return math.inf
    if nd <= target:
        return 0
    if q >= 1.0:
        return math.inf
    if q <= 0.0:
        return 1
    return int(math.ceil(math.log(nd / target) / math.log(1.0 / q)))


def exit_target(floor_nu, e_ref, q, theta):
    """pure: max(floor nu, theta e_ref (1 - q) / q) when e_ref exists (and 0 < q < 1), else floor nu"""
    t = float(floor_nu)
    if e_ref is not None and q is not None and 0.0 < float(q) < 1.0:
        t = max(t, float(theta) * float(e_ref) * (1.0 - float(q)) / float(q))
    return t


def exit_decide(res, it, nd, nu, q, floor, e_ref, theta, budget):
    """pure: rhem3's result `res` -> (result, info).  Acts only on 'no decision' at k >= 2 with a rate"""
    if res != (None, None) or it < 2 or q is None:
        return res, None
    fl = float(floor) * float(nu)
    tg = exit_target(fl, e_ref, q, theta)
    pn = passes_needed(nd, q, tg)
    info = dict(k=int(it), nd=float(nd), nu=float(nu), q=float(q), floor_nu=fl, e_ref=e_ref, target=tg,
                passes_needed=(None if pn == math.inf else int(pn)), budget=budget)
    hit = budget is not None and (it + pn) > int(budget)
    info["acted"] = bool(hit)
    return (("reject", "pass_budget") if hit else res), info


def rate_fix_decide(it, nd, nu, q, q_d, floor, e_ref, theta, fac):
    """pure: rhem3._v3_decide with the reject reading q_d (a plain pass right after a net pass)"""
    if nd <= float(floor) * nu:
        return "stop", "floor"
    if it >= 2:
        if q_d is not None and q_d > 1.0:
            return "reject", "rate_gt1"
        if q is not None and e_ref is not None and fac(q) * nd <= theta * float(e_ref):
            return "stop", "theta"
    return None, None


def _log(sch, row):
    sch.r4_log.append({k: row.get(k) for k in EV_COLS})


def install_rate_fix(sch, mode="on"):
    """FIX (iii) on one HERMES scheme instance (mode 'on' | 'off' = inert, record only)"""
    from integrators.scheme import rhem3 as R3
    assert mode in ("on", "off"), mode
    if getattr(sch, "r4_rate_installed", False):
        return sch
    for k in ("r4_rate_plain_after_net", "r4_rate_changed", "r4_rate_avoided_reject", "r4_rate_new_reject"):
        sch.v3cnt[k] = 0
    sch.r4_log = getattr(sch, "r4_log", [])
    theta = float(sch.theta)
    vnet0, dv3 = sch._v3_net, sch._v3_decide
    ctx = {"c": None}

    def _v3_net(it, d, nd, u, un, h, nv, fresh, piece, slog=None, pre_thr=None, pre_floor=None):
        prev_net = bool(nv.get("prev_net"))
        ndp = nv.get("r4_nd_prev")
        out = vnet0(it, d, nd, u, un, h, nv, fresh, piece, slog=slog, pre_thr=pre_thr, pre_floor=pre_floor)
        info = out[2]
        plain = not info.get("net_on") and not info.get("phi_pre")
        qd = (float(nd) / ndp) if (ndp is not None and ndp > 0) else None
        ctx["c"] = dict(it=int(it), on=bool(prev_net and plain), q_d=qd, member="piece" if piece else "full")
        nv["r4_nd_prev"] = float(nd)                    # the plain |d_k| (= rhem3's ndd_prev of the next pass)
        return out

    def _v3_decide(it, nd, nu, q, floor, e_ref=None):
        c, ctx["c"] = ctx["c"], None
        res = dv3(it, nd, nu, q, floor, e_ref)
        if c is None or c["it"] != int(it) or not c["on"]:
            return res
        sch.v3cnt["r4_rate_plain_after_net"] += 1
        new = rate_fix_decide(it, nd, nu, q, c["q_d"], floor, e_ref, theta, R3.fac_g7)
        if new != res:
            sch.v3cnt["r4_rate_changed"] += 1
            if res[0] == "reject" and new[0] != "reject":
                sch.v3cnt["r4_rate_avoided_reject"] += 1
            if new[0] == "reject" and res[0] != "reject":
                sch.v3cnt["r4_rate_new_reject"] += 1
            _log(sch, dict(ev="rate_fix", member=c["member"], k=int(it), nd=float(nd), nu=float(nu), q=q, q_d=c["q_d"],
                           floor_nu=float(floor) * nu, e_ref=e_ref, orig="%s:%s" % res, new="%s:%s" % new,
                           acted=mode == "on"))
        return new if mode == "on" else res

    sch._v3_net = _v3_net
    sch._v3_decide = _v3_decide
    sch.r4_rate_installed = True
    sch.r4_rate_mode = mode
    return sch


def install_exit_rule(sch, budget, act=True):
    """the EXIT RULE on one HERM scheme instance, full steps only.  act False = inert: rhem3's decisions unchanged, the
    rejects the rule WOULD make at `budget` recorded (record only)"""
    if getattr(sch, "r4_exit_installed", False):
        return sch
    budget = int(budget)
    for k in ("r4_exit_tests", "r4_pass_budget", "r4_would_reject"):
        sch.v3cnt[k] = 0
    sch.r4_log = getattr(sch, "r4_log", [])
    theta = float(sch.theta)
    pv3, dv3 = sch._passes_v3, sch._v3_decide
    ctx = {"full": False}

    def _passes_v3(*a, **k):
        keep, ctx["full"] = ctx["full"], True
        try:
            return pv3(*a, **k)
        finally:
            ctx["full"] = keep

    def _v3_decide(it, nd, nu, q, floor, e_ref=None):
        res = dv3(it, nd, nu, q, floor, e_ref)
        if not ctx["full"]:
            return res
        new, info = exit_decide(res, it, nd, nu, q, floor, e_ref, theta, budget)
        if info is None:
            return res
        sch.v3cnt["r4_exit_tests"] += 1
        if info["acted"]:
            sch.v3cnt["r4_would_reject"] += 1
            sch.v3cnt["r4_pass_budget"] += int(bool(act))
            _log(sch, dict(info, ev="pass_budget" if act else "would_reject", member="full", orig="%s:%s" % res,
                           new="%s:%s" % new, acted=bool(act)))
        return new if act else res

    sch._passes_v3 = _passes_v3
    sch._v3_decide = _v3_decide
    sch.r4_exit_installed = True
    sch.r4_exit_budget = budget
    sch.r4_exit_act = bool(act)
    return sch


def write_events(path, schemes):
    import csv
    rows = [r for s in schemes for r in getattr(s, "r4_log", [])]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, EV_COLS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)
