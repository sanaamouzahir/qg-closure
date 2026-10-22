"""ml3d/schemeopts.py -- the scheme settings of every ML-lane run (data generation, the arms, the in-loop evaluation):
Sanaa's ruling (4) of 2026-10-22, refined: the data lane AND the arms mirror the 1-D data lane EXACTLY --
RHEM3(..., rules='1d') with the march start 'ramp1d' (Agent A implements both in integrators/scheme):
  * rational predictor, first step = the embedded estimate at the predictor, L at every iterate with the slow-rate L refresh
    (at most 3), NO Newton anywhere;
  * non-contraction -> the 1-D substep fallback (the macro step redone as one-step substeps h/16 .. h/2, no records for
    that step, nsubfb counted, e_prev reset) -- no halving, the run keeps its rung;
  * the ramp start with three levels (start_skip 1); picard_rate 0.9, stop 'exact', theta 0.1, pass_tight 1e-12.
Until rhem3 offers rules='1d', the closest available setting is used and LABELLED (newton_mode / rules_mode in every
meta.json and row): newton='off' if offered, else fallback='measured' + newton_switch=False.  The counters the 1-D mode is
judged by -- nsubfb, nLrefresh, nswitch (must be 0) -- are copied into every meta.json / row by counters_1d()."""

STOP_BOUND, PICARD_RATE, THETA = 'exact', 0.9, 0.1


def rhem3_options():
    from integrators.scheme import rhem3
    return dict(getattr(rhem3, 'OPTIONS', {}))


def base_opts():
    """(opts dict for RHEM3, start rule for march3 or None = the case's own, mode label)"""
    O = rhem3_options()
    o = dict(stop_bound=STOP_BOUND, picard_rate=PICARD_RATE)
    if 'theta' in O:
        o['theta'] = THETA
    if 'rules' in O:
        o['rules'] = '1d'
        return o, 'ramp1d', "rules='1d' + start 'ramp1d' (the 1-D data lane, native)"
    o['L_at'] = 'iterate'
    if 'newton' in O:
        o['newton'] = 'off'
        return o, None, "EMULATED: newton='off', L_at iterate (rhem3 has no rules='1d' yet)"
    o.update(fallback='measured', newton_switch=False)
    return o, None, "EMULATED: fallback=measured + newton_switch=False, L_at iterate (rhem3 has no rules='1d' / newton option yet)"


def counters_1d(cnt):
    """the counters of the 1-D mode from a Counters dict: substep fallbacks, L refreshes, Newton switches (must be 0)"""
    out = {}
    for k, v in (cnt or {}).items():
        kl = k.lower()
        if 'subfb' in kl or 'lrefresh' in kl or 'switch' in kl:
            out[k] = v
    return out
