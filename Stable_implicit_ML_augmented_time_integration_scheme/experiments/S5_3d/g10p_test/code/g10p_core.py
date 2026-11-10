"""g10p_core.py -- the backend-free core of the stop-rule v3 TEST (spec experiments/S5_3d/spec/G10_STOP_FIX_v3_TEST_spec.md).
No jax import here: the same functions run on the numpy toy (laptop tests) and on the 3-D case (g10p.py on ORCD).

  run_stretch   N consecutive full-dt steps of ONE scheme object from an exact three-level history (u_(n-2), u_(n-1),
                u_n): every attempt pass, every fallback piece (with its passes), per-step ledger / counters / wall, the
                accepted leaves captured by rhem3's record-only stop_hook (start state, h, the L point of the stopping
                pass, accepted state, nu), the error of every step end against the common reference
  truth_leaves  reference (a): every accepted leaf re-solved from ITS OWN production start state, same h, same map, L
                FROZEN at the stop's L point, by plain Picard to |D|/nu <= TIGHT_TOL or a stall; leftover = |u_acc - u_tight|
  tight_tree    the SAME tree of leaves re-solved tightly along its own (tight) trajectory, L at each production stop's L
                point; the end error against the common reference = truncation; production - tight = the stop rule's part
The single-step sample of the spec = step 1 of the stretch (Sanaa 9 Nov: not run separately)."""
import math
import time

TIGHT_TOL = 1e-12          # tight solve target |D_k| / nu
TIGHT_CAP = 80             # tight solve pass cap
STALL_PASSES = 4           # a stall: no new minimum of |D_k| / nu (by > 0.1 %) in this many consecutive passes
P2_FACTOR = 3.0            # P2: leftover <= 3 x the claim (floor: 3 x 3e-10 nu; relative full step: 3 x theta e_ref)
PIECE_ARRAYS = ("u_start", "u_end", "iterates", "parent_uP")


def clean(x):
    """JSON scalars / lists / dicts only (arrays dropped)"""
    if isinstance(x, (bool, int, str)) or x is None:
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    if hasattr(x, "shape") and getattr(x, "ndim", 1) == 0:      # numpy / jax 0-d scalar -> float
        try:
            return clean(float(x))
        except (TypeError, ValueError):
            return str(x)
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if not (hasattr(v, "shape") and getattr(v, "ndim", 1) > 0)}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x if not (hasattr(v, "shape") and getattr(v, "ndim", 1) > 0)]
    try:
        v = float(x)
        return v if math.isfinite(v) else str(v)
    except (TypeError, ValueError):
        return str(x)


def ckeys(d):
    return {"%s|%s" % ck: int(n) for ck, n in sorted(d.items())}


def old_piece_refresh_flags(d, n_ok_stop, max_refresh=3, refresh_rate=0.2):
    """g10 / g10s pieces (rhem3._onestep_1d_solve, L_refresh 'iterate'): whether L was refreshed right BEFORE pass k,
    reconstructed from the |D_k| series by the code's own rule (refresh after pass 0 and after every pass whose rate >
    0.2, at most 3 refreshes; nothing after the stopping pass).  Record only."""
    flags, r, prev = [], 0, False
    for k in range(len(d)):
        flags.append(prev)
        if n_ok_stop is not None and k == n_ok_stop - 1:
            break
        rate = (d[k] / d[k - 1]) if (k > 0 and d[k - 1]) else 1.0
        want = r < max_refresh and (k == 0 or rate > refresh_rate)
        if want:
            r += 1
        prev = want
    return flags


def pass_rows_full(att, nu, rule):
    """one full-step attempt -> per-pass rows: k, L refreshed before the pass, |D_k|/nu, raw rate, clean rate (or None),
    the test that fired (floor / theta / reject reason / refresh / None)"""
    out, prev = [], None
    for e in att.get("passes") or []:
        k = int(e.get("k") or 0)
        D = e.get("D", e.get("d"))
        if rule == "v3":
            out.append(dict(k=k, refreshed_before=bool(e.get("refreshed_before")), D_over_nu=e.get("D_over_nu"),
                            raw_rate=e.get("raw_rate"), clean_rate=e.get("clean_rate"), test=e.get("test")))
        else:                    # g7 full step: L re-formed at the iterate before every pass k >= 1 -> no clean rate
            raw = (float(D) / prev) if (prev and D is not None) else None
            out.append(dict(k=k, refreshed_before=k >= 1, D_over_nu=(float(D) / nu if (D is not None and nu) else None),
                            raw_rate=raw, clean_rate=None, test=e.get("stop") or e.get("reject")))
        prev = float(D) if D is not None else None
    return out


def pass_rows_piece(pc, rule):
    if rule == "v3":
        return [dict(k=e.get("k"), refreshed_before=e.get("refreshed_before"), D_over_nu=e.get("D_over_nu"),
                     raw_rate=e.get("raw_rate"), clean_rate=e.get("clean_rate"), test=e.get("test"))
                for e in pc.get("v3_passes") or []]
    d = [float(x) for x in pc.get("D") or pc.get("d") or []]
    nu = pc.get("nu")
    ok = bool(pc.get("ok"))
    flags = old_piece_refresh_flags(d, len(d) if ok else None)
    out = []
    for k, x in enumerate(d):
        raw = (x / d[k - 1]) if (k > 0 and d[k - 1]) else None
        clean_ = raw if (k > 0 and not flags[k]) else None
        test = None
        if k == len(d) - 1:
            test = pc.get("stop_kind") if ok else ("reject:" + str(pc.get("rule")))
        elif k + 1 < len(flags) and flags[k + 1]:
            test = "refresh"
        out.append(dict(k=k, refreshed_before=flags[k], D_over_nu=(x / nu if nu else None), raw_rate=raw,
                        clean_rate=clean_, test=test))
    return out


def tight_solve(Gf, u, nu, norm, finite, tol=TIGHT_TOL, cap=TIGHT_CAP):
    """plain Picard u <- u - G(u) on a FIXED map until |D|/nu <= tol or a stall (no new minimum by > 0.1 % in
    STALL_PASSES passes) or the cap.  Returns (u, info)"""
    series, best, since, status = [], float("inf"), 0, "cap"
    for _k in range(cap):
        d = -1.0 * Gf(u)
        nd = float(norm(d)) / nu
        series.append(nd)
        if not math.isfinite(nd):
            status = "nonfinite"
            break
        u = u + d
        if not finite(u):
            status = "nonfinite"
            break
        if nd <= tol:
            status = "converged"
            break
        if nd < best * 0.999:
            best, since = nd, 0
        else:
            since += 1
            if since >= STALL_PASSES:
                status = "stalled"
                break
    mn = min(series) if series else None
    return u, dict(status=status, n=len(series), series=series, final=series[-1] if series else None, min=mn,
                   stall_level=(mn if status in ("stalled", "cap") else None),
                   limited=bool(status != "converged"))


class Hook:
    """rhem3 stop_hook: keeps every accepted leaf on the HOST (arrays copied out), tagged with the macro step index"""

    def __init__(self, host):
        self.host, self.events, self.step = host, [], 0

    def __call__(self, ev):
        h = self.host
        e = dict(kind=ev["kind"], step=self.step, h=float(ev["h"]), nu=(float(ev["nu"]) if ev.get("nu") is not None else None),
                 u=h(ev["u"]), Lpt=(h(ev["Lpt"]) if ev.get("Lpt") is not None else None),
                 npass=ev.get("npass"))
        if ev["kind"] == "piece":
            e.update(u0=h(ev["u0"]), t0=float(ev["t0"]), depth=int(ev.get("depth") or 0), stop_kind=ev.get("stop_kind"))
        else:
            S = ev["S"]
            e.update(S={k: (h(S[k]) if k in ("u", "um", "uq", "f", "fm", "fq", "Jf") else S[k]) for k in
                        ("u", "um", "uq", "f", "fm", "fq", "Jf", "t")},
                     t0=float(S["t"]), stop_kind=(ev.get("stop") or {}).get("kind"), depth=None,
                     e_ref=ev.get("e_ref"))
        self.events.append(e)


def run_stretch(sch, hist, t_q, dt, nsteps, ref_at, norms, host, block=lambda u: None, rule="g7", StepFail=Exception,
                on_step=None):
    """hist = (u_q, u_m, u_n) at t_q, t_q + dt, t_q + 2 dt (exact reference levels); ref_at(k) = the reference state at
    the end of step k (k = 1..nsteps) or None; norms(u, u_ref) -> {'rel_l2', 'scheme_norm'}.  Returns the record."""
    p = sch.p
    hook = Hook(host)
    sch.stop_hook = hook
    sch.piece_log = []
    S, _ = sch.exact_history(hist[0], hist[1], hist[2], t_q, dt)
    led0, cnt0 = sch.led.snapshot(), sch.cnt.snap()
    v3_0 = dict(getattr(sch, "v3cnt", {}) or {})
    steps, wall_tot = [], 0.0
    status = "ok"
    u_end = None
    for i in range(nsteps):
        hook.step = i
        l0, c0 = sch.led.snapshot(), sch.cnt.snap()
        n_pl = len(sch.piece_log)
        sch._last_st = None
        t1 = time.perf_counter()
        fail = None
        try:
            S2, rec = sch.step(S, dt)
            block(S2["u"])
        except StepFail as ex:          # the halves at depth 4 failed: the run ends here (recorded)
            fail, S2, rec = "%s: %s" % (type(ex).__name__, str(ex)[:300]), None, {}
        w = time.perf_counter() - t1
        wall_tot += w
        st = getattr(sch, "_last_st", None) or {}
        atts = st.get("attempts") or []
        # the raw problem's norm: never charged to the production ledger (review 9 Nov)
        nu_att = (1.0 + float(sch.prob_raw.norm(st["uP"]))) if st.get("uP") is not None else None
        pcs = []
        for pc in sch.piece_log[n_pl:]:
            for k in PIECE_ARRAYS:
                pc.pop(k, None)
            pcs.append(dict(clean(pc), pass_rows=pass_rows_piece(pc, "v3" if pc.get("stop_rule") == "v3" else "old")))
        del sch.piece_log[:]
        row = dict(i=i, t_from=float(S["t"]), t=float(S["t"]) + float(dt), dt=float(dt), failed=fail,
                   fell_back=bool(rec.get("substep_fallback")), skipped=bool(st.get("skipped")),
                   fallback_reason=rec.get("fallback_reason"), npass=rec.get("npass"), stop=rec.get("stop"),
                   e_est=rec.get("e_est"), attempt_rule=rule,
                   attempts=[dict(attempt=a.get("attempt"), reason=a.get("reason"), e_ref=a.get("e_ref"),
                                  e_ref_src=a.get("e_ref_src"), e_prev=a.get("e_prev"), thr=a.get("thr"),
                                  pass_rows=pass_rows_full(a, nu_att, "v3" if a.get("rule") == "v3" else "g7"))
                             for a in atts],
                   nu_attempt=nu_att, pieces=pcs, ledger=ckeys(sch.led.diff(l0)), counters=clean(sch.cnt.diff(c0)),
                   wall_s=w)
        if fail is None:
            u_end = S2["u"]
            ur = ref_at(i + 1)
            row["err"] = norms(u_end, ur) if ur is not None else None
            S = S2
        steps.append(row)
        if on_step is not None:
            on_step(row)
        if fail is not None:
            status = "failed at step %d" % (i + 1)
            break
    led = ckeys(sch.led.diff(led0))
    v3 = {k: int(v) - int(v3_0.get(k, 0)) for k, v in (getattr(sch, "v3cnt", {}) or {}).items()}
    out = dict(status=status, nsteps_done=sum(1 for s in steps if not s["failed"]), steps=steps,
               err_end=(steps[-1].get("err") if steps and not steps[-1]["failed"] else None),
               ledger=led, counters=clean(sch.cnt.diff(cnt0)), v3_counts=v3, wall_s=wall_tot,
               n_leaves=len(hook.events), floor_knobs=clean(sch.floor_knobs))
    sch.stop_hook = None
    return out, hook.events, u_end


def _ops(tsch, ev, u_start_dev, S_dev, dev):
    """(G(u) of the leaf's map with L frozen at the stop's L point, note)"""
    Lpt = dev(ev["Lpt"]) if ev.get("Lpt") is not None else None
    note = None
    if ev["kind"] == "piece":
        setup, G, _uP = tsch._onestep_ops(u_start_dev, ev["t0"], ev["h"])
        if Lpt is None:
            Lpt, note = u_start_dev, "no L point recorded: L at the piece start"
        setup(Lpt)
        return G, note
    setup, G2 = tsch.hist_ops(S_dev, ev["h"])
    if Lpt is None:
        Lpt, note = dev(ev["u"]), "no L point recorded: L at the accepted state"
    d = setup(Lpt)
    return (lambda u: G2(u, d)[0]), note


def _devS(S, dev):
    return {k: (dev(v) if k != "t" else v) for k, v in S.items()}


def truth_leaves(tsch, events, dev, norm, finite, theta=0.1, floor=None, floor_full=None):
    """reference (a) per accepted leaf; P2 bound per leaf (floor stop: 3 floor nu; relative full-step stop: 3 theta e_ref)"""
    rows = []
    for j, ev in enumerate(events):
        t1 = time.perf_counter()
        S_dev = _devS(ev["S"], dev) if ev["kind"] == "full" else None
        u0_dev = dev(ev["u0"]) if ev["kind"] == "piece" else None
        G, note = _ops(tsch, ev, u0_dev, S_dev, dev)
        ua = dev(ev["u"])
        ut, info = tight_solve(G, ua, ev["nu"], norm, finite)
        lo = float(norm(ua - ut))
        bound = None
        fl = floor_full if (ev["kind"] == "full" and floor_full is not None) else floor
        if ev.get("stop_kind") == "floor" and fl is not None:
            bound = P2_FACTOR * float(fl) * ev["nu"]
        elif ev.get("stop_kind") == "theta" and ev.get("e_ref") is not None:
            bound = P2_FACTOR * float(theta) * float(ev["e_ref"])
        rows.append(dict(j=j, kind=ev["kind"], step=ev["step"], t0=ev["t0"], h=ev["h"], depth=ev.get("depth"),
                         npass=ev.get("npass"), stop_kind=ev.get("stop_kind"), nu=ev["nu"], leftover=lo,
                         leftover_over_nu=lo / ev["nu"], bound=bound,
                         p2_ok=(None if bound is None else bool(lo <= bound)),
                         tight=dict((k, v) for k, v in info.items() if k != "series"), tight_series=info["series"],
                         truth_resolves=bool(info["min"] is not None and info["min"] * ev["nu"] < lo / 3.0),
                         note=note, wall_s=time.perf_counter() - t1))
    return rows


def tight_tree(tsch, hist, t_q, dt, steps, events, dev, norm, finite, ref_at, norms, host):
    """the SAME leaf tree, every leaf solved tightly along the tight trajectory (L at each production stop's L point)"""
    S, _ = tsch.exact_history(dev(hist[0]), dev(hist[1]), dev(hist[2]), t_q, dt)
    out, status = [], "ok"
    for i, st in enumerate(steps):
        if st["failed"]:
            status = "stopped at the failed production step %d" % (i + 1)
            break
        evs = [e for e in events if e["step"] == i]
        t1 = time.perf_counter()
        infos = []
        if not st["fell_back"]:
            if len(evs) != 1 or evs[0]["kind"] != "full":
                status = "tree mismatch at step %d (full step, %d leaves)" % (i + 1, len(evs))
                break
            G, note = _ops(tsch, evs[0], None, S, dev)
            u, inf_ = tight_solve(G, dev(evs[0]["u"]), evs[0]["nu"], norm, finite)
            infos.append(dict(kind="full", h=dt, status=inf_["status"], n=inf_["n"], min=inf_["min"], note=note))
        else:
            u, t = S["u"], float(S["t"])
            hs = 0.0
            for ev in evs:
                if ev["kind"] != "piece" or abs(ev["t0"] - t) > 1e-9 * max(1.0, abs(t)):
                    status = "tree mismatch at step %d (leaf t0 %s, expected %s)" % (i + 1, ev["t0"], t)
                    break
                G, note = _ops(tsch, ev, u, None, dev)
                u, inf_ = tight_solve(G, dev(ev["u"]), ev["nu"], norm, finite)
                infos.append(dict(kind="piece", h=ev["h"], depth=ev["depth"], status=inf_["status"], n=inf_["n"],
                                  min=inf_["min"], note=note))
                t += ev["h"]
                hs += ev["h"]
            if status != "ok":
                break
            if abs(hs - dt) > 1e-9 * dt:
                status = "tree mismatch at step %d (leaves sum %s, dt %s)" % (i + 1, hs, dt)
                break
        t1n = float(S["t"]) + dt
        f1 = tsch.f(u, t1n)
        Jf1 = tsch.jvp(u, f1, t1n) + tsch.ft(u, t1n)
        S = {"u": u, "um": S["u"], "uq": S["um"], "f": f1, "fm": S["f"], "fq": S["fm"], "Jf": Jf1, "t": t1n,
             "e_prev": None, "crate": 1.0, "crate_p": 1.0}
        ur = ref_at(i + 1)
        out.append(dict(i=i, leaves=infos, err=(norms(u, ur) if ur is not None else None), wall_s=time.perf_counter() - t1))
    return dict(status=status, steps=out, err_end=(out[-1]["err"] if out else None),
                complete=bool(status == "ok" and len(out) == len(steps)))
