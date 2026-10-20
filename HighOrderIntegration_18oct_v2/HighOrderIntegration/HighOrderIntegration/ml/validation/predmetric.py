"""ml/validation/predmetric.py — the adopted predictor metric (Sanaa R16, 19 Oct night), shared by evaluate.py (records of
a split) and aposteriori.py (records of a simulation):

    q = ||u_pred - u_1|| / (TOL_FACTOR * e_prev),   TOL_FACTOR = 0.1,

u_1 = the accepted corrected state of the step, e_prev = the error estimate the corrector's stop rule uses on that step
(rhem3.py) = the e_sharp written by the PREVIOUS accepted step of the same run. q is the PREDICTOR ERROR IN STOP-TOLERANCE
UNITS (an accuracy measure; R19, 19 Oct night: it is NOT a pass count: the scheme always applies at least one correction,
and its stop rate * ||du|| <= theta e_prev or ||du|| <= 1e-9 (1 + ||u_P||) carries the contraction rate, so q < 1 is ~1/rate
stricter than saving a pass). Reported per cell: median, p95, fraction of records with q < 1, and the max split into
start-up records and later records.

ONE-PASS FRACTION (R19; the quantity that decides whether a second correction is needed), from the record-only stop fields
rhem3 writes since R19 (rate0 = the rate used at the first correction, npass, nd1, e_prev_used, theta):
    tol_pass = max(theta * e_prev_used / min(1, rate0), 1e-9 (1 + ||u_P||)),   one-pass  <=>  ||u_pred - u_1|| / tol_pass <= 1
(exact identity for the run's own predictor on npass = 1 records, up to the factor (1 +- rate) between ||Phi(u_P) - u_P|| and
||u_P - u_1||). Records without these fields (every training / validation record generated before R19) give NO one-pass
value: onepass_n_missing counts them and onepass_frac is nan with the note 'stop fields missing' (L010: never a silent
fallback under the same name).

Population rules (counted, never silent):
  * start-up record = raw record index k < START_CUT in its run (records are written only for accepted constant steps
    after the ramp; the ramp builds the levels dt, 2 dt, 3 dt, so records k = 0, 1, 2 extrapolate from a history that
    still holds a ramp-built level; k >= 3 has a history of scheme steps only);
  * no e_prev: the first record of a run, and any record whose predecessor in the run is not the previous constant step
    (a gap left by a substep fallback, which also resets e_prev in the scheme) -> no q, counted as n_no_eprev;
  * near-0/0: the reference predictor's own error ||u_ref - u_1|| < max(ABS_FLOOR_REL * ||u_1||, tol_eff), tol_eff =
    max(TOL_FACTOR * e_prev, STOP_FLOOR * (1 + ||u_1||)) (the stop's absolute floor; aligned with lane 1b's tolerance loss,
    R19) -> excluded, counted as n_excl_00 (there every predictor is 'exact' and a comparison means nothing);
  * the start-up cut START_CUT = 3 is the one lane 1b uses too (R19: records whose history still holds a ramp level).
The metric is computed with TOL_FACTOR = 0.1 as ruled, for every scheme (SANAA-5 runs with theta = E1 = 0.2: q < 1 is then
a stricter accuracy level than the run's own stop; see the ONE-PASS FRACTION above for the pass count)."""
import math, numpy as np

TOL_FACTOR = 0.1
START_CUT = 3
ABS_FLOOR_REL = 1e-10
STOP_FLOOR = 1e-9          # rhem3 corrections(): nd <= newton_tol (1e-9) * (1 + ||u_P||)
STOP_FIELDS = ('rate0', 'npass', 'nd1', 'e_prev_used', 'theta')
FIELDS = ('n', 'med', 'p95', 'frac_lt1', 'max_start', 'max_later', 'n_start', 'n_later', 'n_no_eprev', 'n_excl_00')
ONEPASS_FIELDS = ('onepass_frac', 'onepass_n', 'onepass_n_missing', 'onepass_note')

def _run_of(r):
    return r.get('_folder', r.get('label', ''))

def linked(p, r):
    """True when record p is the previous constant step of record r (t_p + h_p == t_r, h_p == h_r): the ONE predecessor rule
    (annotate; ML-1c's regime e_prev channel uses it too)"""
    t, h = float(r['t']), float(r['h'])
    return p is not None and abs(float(p['t']) + float(p['h']) - t) <= 1e-9 * max(1.0, abs(t)) and abs(float(p['h']) - h) <= 1e-12 * max(1.0, h)

def annotate(recs):
    """in place, in the stored (step) order of each run: r['_k'] = raw record index in its run, r['_eprev'] = e_sharp of
    the previous record when that record is the previous constant step (t_prev + h_prev == t), else nan. Call BEFORE any
    record is dropped (clean), so k and the predecessor are the scheme's own. Returns recs."""
    last = {}
    for r in recs:
        run = _run_of(r); p = last.get(run)
        r['_k'] = 0 if p is None else p['_k'] + 1
        ok = linked(p, r)
        es = float(p['e_sharp']) if ok else math.nan
        r['_eprev'] = es if (math.isfinite(es) and es > 0) else math.nan
        last[run] = r
    return recs

def tol(r):
    """the corrector tolerance of the record's step, TOL_FACTOR * e_prev (nan without e_prev)"""
    return TOL_FACTOR * float(r.get('_eprev', math.nan))

def degenerate(d_rat, u1_norm, t):
    """near-0/0: the reference predictor's error below max(ABS_FLOOR_REL ||u_1||, tol_eff), tol_eff = max(t, STOP_FLOOR (1 +
    ||u_1||)); t nan -> tol_eff is the stop floor alone (R19 alignment with lane 1b)"""
    tol_eff = STOP_FLOOR * (1.0 + u1_norm)
    if math.isfinite(t): tol_eff = max(tol_eff, t)
    return d_rat < max(ABS_FLOOR_REL * u1_norm, tol_eff)

def record_q(r, err_pred, d_rat):
    """(status, q, k): status 'ok' | 'no_eprev' | 'excl_00'. err_pred = ||u_pred - u_1||, d_rat = ||u_rat - u_1|| (None:
    unknown, no 0/0 test)."""
    t = tol(r); k = int(r.get('_k', 0)); u1n = float(np.linalg.norm(r['u1']))
    if d_rat is not None and degenerate(d_rat, u1n, t): return 'excl_00', math.nan, k
    if not math.isfinite(t): return 'no_eprev', math.nan, k
    return 'ok', float(err_pred) / t, k

def summarize(items):
    """items: iterable of (status, q, k) -> dict over FIELDS (nan where empty)"""
    items = list(items); q = [v for s, v, _ in items if s == 'ok' and math.isfinite(v)]
    qs = [v for s, v, k in items if s == 'ok' and math.isfinite(v) and k < START_CUT]
    ql = [v for s, v, k in items if s == 'ok' and math.isfinite(v) and k >= START_CUT]
    nan = math.nan
    return dict(n=len(q), med=float(np.median(q)) if q else nan, p95=float(np.percentile(q, 95)) if q else nan,
                frac_lt1=float(np.mean(np.asarray(q) < 1.0)) if q else nan, max_start=max(qs) if qs else nan, max_later=max(ql) if ql else nan,
                n_start=len(qs), n_later=len(ql), n_no_eprev=sum(s == 'no_eprev' for s, _, _ in items), n_excl_00=sum(s == 'excl_00' for s, _, _ in items))

def tol_pass(r):
    """the rate-aware one-pass tolerance of a record (nan when its stop fields are missing or the step was not stopped by
    the rate test)"""
    if any(k not in r for k in STOP_FIELDS): return math.nan
    rate0, ep, th = float(r['rate0']), float(r['e_prev_used']), float(r['theta'])
    if not (math.isfinite(rate0) and math.isfinite(ep) and rate0 > 0): return math.nan
    return max(th * ep / min(1.0, rate0), STOP_FLOOR * (1.0 + float(np.linalg.norm(r['uP']))))

def onepass(recs_err):
    """recs_err: iterable of (record, ||u_pred - u_1||) -> {onepass_frac, onepass_n, onepass_n_missing, onepass_note}"""
    ok, missing, unusable = [], 0, 0
    for r, e in recs_err:
        if any(k not in r for k in STOP_FIELDS): missing += 1; continue
        t = tol_pass(r)
        if not math.isfinite(t): unusable += 1; continue
        ok.append(float(e) / t <= 1.0)
    note = ('stop fields missing (records generated before R19)' if missing and not ok else
            (f'{missing} record(s) without stop fields' if missing else '')) + (f'; {unusable} step(s) not stopped by the rate test' if unusable else '')
    return dict(onepass_frac=float(np.mean(ok)) if ok else math.nan, onepass_n=len(ok), onepass_n_missing=missing, onepass_note=note.strip('; '))

def columns(prefix, summary):
    """{prefix_field: value} for a CSV row"""
    return {f'{prefix}_{k}': summary[k] for k in FIELDS}
