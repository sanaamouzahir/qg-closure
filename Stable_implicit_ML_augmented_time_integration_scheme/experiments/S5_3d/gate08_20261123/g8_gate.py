"""g8_gate.py -- the 23 Nov gate replay of the CURRENT net (no training): the lower gate limit of the HERMES pass net
moved, and (optionally) the net switched off for the rest of the step after one harmful net pass.  Installed BESIDE the
production code on ONE scheme instance (no edit of rhem3.py / rhem4.py / rhem5.py / hermlocked.py): an instance attribute
replaces sch._v3_net -- the ONE place where the scheme decides a net call (rhem3.py _v3_net: full-step attempts and
fallback pieces) -- and calls the class's own _v3_net with the option pass_gate set for that call only.  Nothing else
of the scheme is touched: the q of the gate (the g7 gate secant q_gate), the clean-pass rule (k >= 2), the plain-Phi
pre-tests, what the stop / floor / reject read, the exit rule, the pieces, the ledger are the production ones.

Why the option is set per call and restored: the live scheme's o['pass_gate'] stays the delivered 0.2 between calls, so
every production check of the HERMES arm (il_gen._arm_checks 'pass_gate == 0.2', nof's preset / options checks, the
lock's checks) sees the delivered arm; the recorder's gate_open column therefore keeps meaning "the DELIVERED gate
(q > 0.2) is open" and (gate_open and not net_on and no pre-test) counts the calls this variant suppressed.

Variants ('kind:value'):
  gate:G       the net is called only when min(1, q_gate) > G (G = 0.2: the delivered gate = the CONTROL, which must
               reproduce the delivered HERMES rows bit for bit; G = 0.8: the reviewer's gate).  Full steps and pieces.
  gateoff:G    gate:G PLUS: after ONE harmful net pass the net is off for the rest of that step (the remaining passes
               of the full-step attempt and every fallback piece of the step).  Re-armed at the entry of every
               macro step (sch.step: a step that skips its full-step attempt -- skip_after_fallback, rhem3 _step_1d --
               is a new step too).
  herm / ''    nothing installed.

Harmful pass (the existing rho_hat measurement, t1_records.py t1b, same formula): after a net pass k (applied
D_k = d_k + c_k) the next plain update is |d_(k+1)|; a plain pass would have given about q_gate,k |d_k|.
    rho_hat_k = |d_(k+1)| / (q_gate,k |d_k|)          harmful  <=>  rho_hat_k > 1
It is known one pass later (at pass k + 1, before that pass's own net decision), from two scalars the loop already
holds: no vector work, nothing charged.  A net pass that stopped the attempt has no d_(k+1) (censored: not judged).

Counters (sch.g8_cnt) and the harmful-pass log (sch.g8_log) are record only.
"""
import math

KINDS = ("gate", "gateoff")
DELIVERED_GATE = 0.2             # rhem3 option pass_gate of the delivered HERMES arm (il_gen._arm_checks asserts it)
OFF = math.inf                   # min(1, q) > inf is never true: the gate-closed branch of the production _v3_net


def parse(variant):
    """'gate:0.8' -> ('gate', 0.8); 'gateoff:0.8' -> ('gateoff', 0.8); 'herm' / '' / None -> (None, None)"""
    if variant in (None, "", "herm", "none"):
        return None, None
    k, _, v = str(variant).partition(":")
    if k not in KINDS:
        raise ValueError("unknown gate variant %r (kinds %s)" % (variant, KINDS))
    g = float(v)
    if not (math.isfinite(g) and 0.0 <= g < 1.0):
        raise ValueError("gate limit must be in [0, 1) (min(1, q) > G): got %r" % (v,))
    return k, g


def tag(variant):
    k, g = parse(variant)
    return "herm" if k is None else ("%s_%g" % (k, g)).replace(".", "p")


def rho_hat(nd_next, q_gate, nd):
    """the t1b estimator: |d_(k+1)| / (q_gate,k |d_k|); None when it is not defined"""
    try:
        nd_next, q_gate, nd = float(nd_next), float(q_gate), float(nd)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(nd_next) and math.isfinite(q_gate) and math.isfinite(nd)) or q_gate <= 0.0 or nd <= 0.0:
        return None
    return nd_next / (q_gate * nd)


def install(sch, variant):
    """install the variant on ONE scheme instance (before hermlocked.install, as eq_passes.install).  Returns sch;
    records sch.g8 (the variant), sch.g8_cnt (counters), sch.g8_log (harmful passes)"""
    kind, gate = parse(variant)
    sch.g8 = dict(variant=variant, kind=kind, gate=gate)
    if kind is None:
        return sch
    if getattr(sch, "pass_net", None) is None:
        raise TypeError("gate variant %s needs the HERMES arm (a pass net)" % variant)
    if not getattr(sch, "_v3", False):
        raise ValueError("gate variants need stop_v3 (preset g10p)")
    if getattr(sch, "g8_installed", False):
        raise RuntimeError("gate variant already installed on this scheme")
    delivered = float(sch.o["pass_gate"])
    if delivered != DELIVERED_GATE:
        raise ValueError("the delivered HERMES gate is %g (live option pass_gate = %r)" % (DELIVERED_GATE, delivered))
    latch = kind == "gateoff"
    base = sch._v3_net                                   # the class's own (rhem5 -> rhem4 -> rhem3), bound
    st = dict(off=False)
    cnt = sch.g8_cnt = dict(passes_seen=0, steps_seen=0, calls_full=0, calls_piece=0, delivered_gate_open=0,
                            closed_by_limit=0, closed_by_latch=0, judged=0, harmful=0, censored=0, steps_latched=0)
    log = sch.g8_log = []
    sch.g8.update(delivered_gate=delivered, latch=latch,
                  harmful="rho_hat = |d_(k+1)| / (q_gate,k |d_k|) > 1 (t1_records.t1b)",
                  scope="full-step attempts and fallback pieces; the latch lasts to the end of the step")

    def _v3_net(it, d, nd, u, un, h, nv, fresh, piece, slog=None, pre_thr=None, pre_floor=None):
        cnt["passes_seen"] += 1
        prev = nv.get("g8_prev")                         # (|d_(k-1)|, q_gate,(k-1)) when pass k-1 of THIS solve was a
        if prev is not None:                             # net pass; nv is the per-solve state dict of the loop
            r = rho_hat(nd, prev[1], prev[0])
            if r is not None:
                cnt["judged"] += 1
                if r > 1.0:
                    cnt["harmful"] += 1
                    log.append(dict(member="piece" if piece else "full", k=int(it) - 1, q_gate=float(prev[1]),
                                    rho_hat=float(r), h=float(h), latched=bool(latch and not st["off"])))
                    if latch and not st["off"]:
                        st["off"] = True
                        cnt["steps_latched"] += 1
        keep = sch.o["pass_gate"]
        sch.o["pass_gate"] = OFF if st["off"] else gate
        try:
            out = base(it, d, nd, u, un, h, nv, fresh, piece, slog=slog, pre_thr=pre_thr, pre_floor=pre_floor)
        finally:
            sch.o["pass_gate"] = keep
        info = out[2]
        qg, on = info.get("q_gate"), bool(info.get("net_on"))
        if on:
            cnt["calls_piece" if piece else "calls_full"] += 1
        # record only: the delivered gate would have been open here (clean pass, finite, min(1, q) > 0.2)
        dopen = (not info.get("cross_l")) and qg is not None and math.isfinite(qg) and math.isfinite(float(nd)) and \
            min(1.0, qg) > delivered
        if dopen:
            cnt["delivered_gate_open"] += 1
            if not on and not info.get("phi_pre") and not info.get("g1_gate_hi") and not info.get("nonfinite_net"):
                if st["off"] and min(1.0, qg) > gate:
                    cnt["closed_by_latch"] += 1
                elif not min(1.0, qg) > gate:
                    cnt["closed_by_limit"] += 1
        nv["g8_prev"] = (float(nd), float(qg)) if (on and qg is not None) else None   # nv: never recorded
        return out

    step0 = sch.step                                     # the macro step entry (march3 calls sch.step)

    def step(S, dt, tight=False):
        cnt["steps_seen"] += 1
        st["off"] = False                                # a new step: the latch is re-armed
        return step0(S, dt, tight=tight)

    sch._v3_net = _v3_net
    sch.step = step
    sch.g8_installed = True
    return sch


def finish(sch):
    """the record of one run (JSON-able): the variant, the counters, the harmful passes (first 2000)"""
    cnt = dict(getattr(sch, "g8_cnt", None) or {})
    log = list(getattr(sch, "g8_log", None) or [])
    return dict(g8=getattr(sch, "g8", None), g8_cnt=cnt, n_harmful_logged=len(log), harmful_first=log[:2000],
                pass_gate_live=(getattr(sch, "o", None) or {}).get("pass_gate"))


def patch_nof_core(K, variant):
    """wrap nof_core.build_scheme_class BEFORE hermlocked.patch_nof_core (as eq_passes.patch_nof_core): every scheme
    gets the variant first, the lock second"""
    b0 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3m, *a, **kw):
        return install(b0(orig, cls, R3m, *a, **kw), variant)
    K.build_scheme_class = build_scheme_class
    return K
