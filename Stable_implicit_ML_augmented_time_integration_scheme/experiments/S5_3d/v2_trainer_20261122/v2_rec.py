"""v2_rec.py -- record only: the first full-step attempt of chosen steps of a locked-twin (or HERMES) march, captured
through the scheme's own pass_hook (chained AFTER nof_core's PassRecorder, as bn_herm does) and an outer sch.step
wrapper (the step's history S and dt).  Nothing numerical changes: device references only during the attempt; host
copies are made at the attempt's end, only for the wanted steps and only the passes `pick` asks for.

    BOX = install(K, want, pick=None, keep_all=False)   K = nof_core (wraps K.install, as bn_herm.install)
      want(step) -> bool       which steps to capture (step = nof's PassRecorder current row 'step' = rec.step_i, as the census reads it)
      pick(att) -> [k, ...]    which passes keep (u_k, d_(k-1), D_(k-1)); None = none; keep_all: every pass (smoke)
    BOX['caps'][step] = dict(S (host), dt, h, u0, nu, e_ref, w, attempt, passes=[{k, nd, nD, q, q_d, act, test, net_on,
                             q_gate}], keep={k: dict(u, d, D, d_prev, D_prev, c)}, u_last, outcome, reason)
"""
import math

import numpy as np

HIST = ("u", "um", "uq", "f", "fm", "fq", "Jf")


def _host(a):
    return None if a is None else np.asarray(a, dtype=np.complex128 if np.iscomplexobj(a) else np.float64)


def step_of(rec):
    """the step index the census uses: nof_core.PassRecorder's current solve row 'step' (= rec.step_i, set by nof's step
    wrapper before the step runs).  NOT rec._last_row: that row exists only between a solve's end and the next event
    (smoke 30104879 captured nothing through it)"""
    cur = getattr(rec, "cur", None)
    if isinstance(cur, dict) and cur.get("step") is not None:
        return int(cur["step"])
    si = getattr(rec, "step_i", None)
    return None if si is None else int(si)


def install(K, want, pick=None, keep_all=False, keep_device=False):
    BOX = dict(sch=None, caps={}, err=[], att=None, cur=None, n_step_calls=0)
    inst0 = K.install

    def finish(s, att, ok, reason, u_end):
        step = att.get("step")
        if step is None or step in BOX["caps"] or not want(step):
            return
        P = att["passes"]
        ks = [p["k"] for p in P] if keep_all else (pick(att) if pick is not None else [])
        keep = {}
        for k in ks:
            if not 0 <= k < len(P):
                continue
            j = att["dev"][k]
            pj = att["dev"][k - 1] if k >= 1 else None
            cv = keep_device and (lambda a: a) or _host
            keep[k] = dict(u=cv(j["u"]), d=cv(j["d"]), D=cv(j["D"]), c=cv(j.get("c")),
                           d_prev=None if pj is None else cv(pj["d"]), D_prev=None if pj is None else cv(pj["D"]))
        cur = att["cur"]
        cv = keep_device and (lambda a: a) or _host
        S = {k: cv(cur["S"][k]) for k in HIST}
        S["t"] = float(cur["S"]["t"])
        last = att["dev"][-1] if att["dev"] else None
        BOX["caps"][step] = dict(S=S, dt=float(cur["dt"]), h=att["h"], u0=cv(att["u0"]), nu=att["nu"],
                                 e_ref=att["e_ref"], w=_host(getattr(s.prob_raw, "w", None)), attempt=att["attempt"],
                                 passes=[{k: v for k, v in p.items()} for p in P], keep=keep,
                                 u_last=None if last is None else cv(last["u"] + last["D"]),
                                 outcome="accepted" if ok else "rejected", reason=reason, n_step_call=cur["n"])

    def handle(s, rec, ev):
        e = ev.get("ev")
        if ev.get("kind") != "full":
            return
        if e == "begin":
            if BOX["cur"] is not None and BOX["cur"].get("full_seen"):
                BOX["att"] = None                         # a later full attempt of the same step: not captured
                return
            if BOX["cur"] is not None:
                BOX["cur"]["full_seen"] = True
            h = float(ev["h"])
            er = getattr(s, "_v3_eref", {}).get(h)
            BOX["att"] = dict(cur=BOX["cur"], h=h, u0=ev["u0"], nu=float(ev["nu"]), e_ref=er,
                              attempt=ev.get("attempt"), passes=[], dev=[], step=None)
            return
        att = BOX["att"]
        if att is None:
            return
        if e == "pass":
            if att["step"] is None:
                att["step"] = step_of(rec)
            D = ev.get("D")
            D = ev["d"] if D is None else D
            att["dev"].append(dict(u=ev["u"], d=ev["d"], D=D, c=ev.get("c")))
            att["passes"].append(dict(k=int(ev["k"]), nd=float(ev.get("nd_d", ev["nd"])), nD=float(ev.get("nD", ev["nd"])),
                                      nds=float(ev["nd"]), q=ev.get("q"), q_d=ev.get("q_d"), q_gate=ev.get("q_gate"),
                                      act=ev.get("act"), test=ev.get("test"), net_on=bool(ev.get("net_on", False))))
            return
        if e == "end":
            BOX["att"] = None
            finish(s, att, bool(ev.get("ok")), ev.get("reason"), ev.get("u"))

    def install_(sch, rec, *a, **kw):
        out = inst0(sch, rec, *a, **kw)
        s = out if out is not None else sch
        r0 = s.pass_hook

        def hook(ev):
            if r0 is not None:
                r0(ev)
            try:
                handle(s, rec, ev)
            except Exception as ex:                      # noqa: BLE001  record only: never breaks the run
                if len(BOX["err"]) < 20:
                    BOX["err"].append("%s: %s" % (type(ex).__name__, str(ex)[:300]))
        s.pass_hook = hook
        step0 = s.step

        def step(S, dt, tight=False):
            BOX["n_step_calls"] += 1
            BOX["cur"] = dict(S=S, dt=float(dt), n=BOX["n_step_calls"], full_seen=False)
            return step0(S, dt, tight=tight)
        s.step = step
        BOX["sch"] = s
        return out
    K.install = install_
    return BOX


# ------------------------------------------------------------------------------------------------ pass picks (v1 8)
def gate_open_plain(p, gate):
    """net-off record candidate (v1 8): a gate-open pass with q_Phi = the plain rate (k >= G1, G3 < q <= G4)"""
    q = p.get("q")
    return (p["k"] >= int(gate["G1_k_min"]) and q is not None and math.isfinite(float(q))
            and float(gate["G3_q_lower"]) < float(q) <= float(gate["G4_q_upper"]))


def pick_netoff(att, gate, floor_nu, min_over_floor, rng, max_per_step=2):
    """first gate-open pass + one random among the others; none with |d_k| < min_over_floor floors"""
    c = [p["k"] for p in att["passes"] if gate_open_plain(p, gate) and p["nd"] >= min_over_floor * floor_nu]
    if not c:
        return []
    out = [c[0]]
    rest = c[1:]
    if rest and max_per_step > 1:
        out.append(int(rest[int(rng.integers(len(rest)))]))
    return out


def pick_inloop(att, floor_nu, min_over_floor, rng, max_per_step=3):
    """v1 8 in-loop: net passes; first, last before the end, one random in between; none below min_over_floor floors"""
    c = [p["k"] for p in att["passes"] if p.get("net_on") and p["nd"] >= min_over_floor * floor_nu]
    if not c:
        return []
    out = [c[0]]
    if len(c) >= 2:
        out.append(c[-1])
    mid = c[1:-1]
    if mid and max_per_step > 2:
        out.append(int(mid[int(rng.integers(len(mid)))]))
    return sorted(set(out))
