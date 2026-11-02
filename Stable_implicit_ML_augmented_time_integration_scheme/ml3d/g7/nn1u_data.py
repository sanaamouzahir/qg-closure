"""ml3d/g7/nn1u_data.py -- the cell selection and the data lanes of the 3-D NN1 that predicts the starting iterate u0 itself
(Sanaa 30 Oct; plan experiments/S5_3d/spec/NN1_3d_u0_direct_PLAN.md section 9 + the rulings of 30 Oct recorded there in
section 10; builder ml3d/nn1u.py; scheme ml3d/g7/nn1u_scheme.py).

CELL SELECTION (ruled 30 Oct; fixed from MEASURED Job 1 data before any NN1 number is seen; no new runs).  Unit = (case,
  Delta-t rung) of the g7 case plan (data.labels).  From Job 1's base lane, <job1>/n2_v3_3d_base/<split>/<case>/<rung>/:
  q   : the fraction of the run's formula steps (three_step + three_step_substep_fallback in steps.json.gz) that had an
        attempt rejected for rate > 1 (ruled kinds: rate > 1, non-finite rate, learned-start rate fallback): a pass reject
        'rate_gt1' / 'rate_nonfinite' / 'rate_fallback_to_rational' in rec['g7']['attempts'], or a sub-step fallback whose
        attempt_reason names (rate_gt1 / rate_nonfinite / (_PredFallback) (the first-step rate test, rhem3.py:1476), or
        whose last attempt's pass rates (k >= 1) hold a value > 1 or a non-finite one.  q-selected iff that fraction >= 0.10.  (The stored q_geo never exceeds 1: the rejected
        attempt's rate is not in it.)
  CFL : the DESIGN rung value (families.CFL_RUNGS, families.py:68; the middle rung counts as 1.0): KH / TGV / SLABp
        rung_value > 1 (the 1.4 rung); HOT the acoustic CFL dt max(|v| + c) / min dx at t = 0 (meta rung.acoustic_cfl,
        families.py:291) > 1.01 (the 1.4 cap active; the middle rung's 1.0024 counts as 1.0).
  modes: 'q_or_cfl' (default, Sanaa 30 Oct: q > 1 OR CFL > 1), 'q_and_cfl', 'q', 'cfl', 'all'.
  FAMILY FILTER (Sanaa 30 Oct, final: the slab is removed from the 3-D lane; ruling (i)): --exclude-families SLABp is the
  DEFAULT ('none' = every family; ml3d/g7/famfilter.py).  The excluded families' cells are still LISTED (their q / CFL
  numbers kept, family_excluded = true) but never selected; the selection records the filter (family_filter) and the
  rule is v2 (a v1 selection file, written without the filter, is refused by load_selection).
LANES (sets under <root>): 'base' nn1u_3d_base (rhem3.RHEM3 rules 'g7', NO nets, the Job 1 scheme); 'loop' nn1u_3d_loop1
  (RHEM3U with N1_out, first-step override per --first-step); 'val' nn1u_3d_valonline (RHEM3U with N1_in, val split only).
  One run per selected (case, rung), the whole run from t = 0 with the ramp start.
RECORD CANDIDATES: every STORED macro step (families n_dt) whose history has e_prev (pred 'nn1' runs there), PLUS (ruled 30
  Oct) the steps right after a sub-step fallback (e_prev reset; the Delta-t-spaced history and u* exist) tagged
  after_fallback = 1.  The history is spooled in float64 during the march; after it, NN1_PER_RUN = 12 are drawn, stratified
  by time thirds (data.draw_thirds, default_rng([0, crc32(lane/case/rung)])); per drawn step, with the run's own scheme:
  u_R, u_Q = rational_predictor(S, h) (record only: the yardstick and the 'R' inputs), kappa(u_n), speed(u_n), u* =
  data.ustar_of (full-Jacobian NK to 1e-12 from u_R only; no root -> no target key, counted).  In-loop lanes also store the
  fed u0 and the start the scheme used, and solve u* ALSO from u0 (the basin check, plan 2.8): rel_basin = |u*_R - u*_0|_w
  / (1 + |u*_R|_w), > BASIN_TOL counted as "learned start in another basin".
Files per run <root>/<set>/<split>/<case>/<rung>/: meta.json; n1u_<j>.npz (float64 uR uQ uq um un fq fm fn kappa speed
  [ustar] [w] [u0_fed start_used ustar_u0] + _scalars); n1u_cand.json.gz; steps.json.gz (the scheme's records, arrays
  stripped; the in-loop lanes' rec['nn1u'] flags included).
  python -B -m ml3d.g7.nn1u_data select --job1-root DIR --mode q_or_cfl --out SEL.json
  python -B -m ml3d.g7.nn1u_data generate --lane L --split S --case C --root DIR --select SEL.json [--net DIR --arm A]
         [--first-step 1|0]
  python -B -m ml3d.g7.nn1u_data check|report --lane L --split S --root DIR --select SEL.json [--out F.json]"""
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d.g7 import data as D  # noqa: E402  (sets and asserts S5_SOLVE_TOL = 1e-12 before the problem module)
from ml3d.g7 import nn1u_scheme as US  # noqa: E402
from ml3d import nn1u as N1U  # noqa: E402

SETS = {'base': 'nn1u_3d_base', 'loop': 'nn1u_3d_loop1', 'val': 'nn1u_3d_valonline'}
SEED = 0
NN1_PER_RUN = 12
DRAW_RULE = 'nn1u_v1_30oct'
SELECT_RULE = 'nn1u_select_v2_30oct_famfilter'   # v2: + the family filter (v1 = no filter)
SELECT_MODES = ('q_or_cfl', 'q_and_cfl', 'q', 'cfl', 'all')
Q_FRAC = 0.10
HOT_CFL_TOL = 1.01
BASIN_TOL = 1e-8
ARRAYS = ('uR', 'uQ', 'uq', 'um', 'un', 'fq', 'fm', 'fn', 'kappa', 'speed', 'ustar', 'w', 'u0_fed', 'start_used', 'ustar_u0')
HIST_KEYS = D.HIST_KEYS
REJ_PASS = ('rate_gt1', 'rate_nonfinite', 'rate_fallback_to_rational')        # the ruled kinds (30 Oct), exact
REJ_FB = ('(rate_gt1', 'rate_gt1 at pass', '(_PredFallback)', '(rate_nonfinite', 'rate_nonfinite at pass')


def sdir(root, lane, split):
    return os.path.join(root, SETS[lane], split)


def _sha_file(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def code_hash():
    files = [os.path.join(SI, 'integrators', 'scheme', p) for p in ('rhem3.py', 'rhem2.py', 'march3.py')] + \
            [os.path.join(HERE, p) for p in ('data.py', 'nn1u_data.py', 'nn1u_scheme.py', 'families.py')] + \
            [os.path.join(SI, 'ml3d', p) for p in ('nn1u.py', 'nn12.py', 'features3d.py', 'fields3d.py', 'models3d.py')]
    h = hashlib.sha256()
    for f in files:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ cell selection
def _rate_reject(r):
    """True when the step had an attempt rejected for rate > 1 (module doc)"""
    if r.get('kind') == 'three_step_substep_fallback':
        # the last attempt's reason names its reject kind (rhem3.py:1476-1478, :1516-1517); its completed passes' rates
        # (attempt_rates, pass 0 = the carried placeholder) also show a rate > 1 that a later reject (e.g. slow_cap of
        # the retry) would hide from the reason text
        if any(k in str(r.get('attempt_reason')) for k in REJ_FB):
            return True
        rr = [x for x in (r.get('attempt_rates') or [])[1:] if x is not None]
        return any((not math.isfinite(float(x))) or float(x) > 1.0 for x in rr)
    return any((p or {}).get('reject') in REJ_PASS for a in ((r.get('g7') or {}).get('attempts') or [])
               for p in ((a or {}).get('passes') or []))


def cell_stats(run_dir):
    """one Job 1 run: dict(case, rung, split, dt, cfl, rung_value, family, n_steps, n_rate_reject, f_rate_reject)"""
    m = D._rjson(os.path.join(run_dir, 'meta.json'))
    sp_ = os.path.join(run_dir, 'steps.json.gz')
    if not os.path.exists(sp_):                          # the test fixtures hold the same file uncompressed (LF-only tree)
        sp_ = os.path.join(run_dir, 'steps.json')
    st = [r for r in D._rjson(sp_)
          if isinstance(r, dict) and r.get('kind') in ('three_step', 'three_step_substep_fallback')]
    nrej = sum(1 for r in st if _rate_reject(r))
    R = m.get('rung') or {}
    return dict(case=m['case'], rung=R.get('rung'), split=m.get('split'), family=m.get('family'), dt=float(m['dt']),
                acoustic_cfl=R.get('acoustic_cfl'), rung_value=R.get('rung_value'), n_steps=len(st), n_rate_reject=nrej,
                f_rate_reject=(nrej / len(st)) if st else float('nan'), finished=m.get('finished'))


def cfl_gt1(c):
    if c.get('family') == 'HOT' or str(c.get('case', '')).startswith('HOT'):
        v = c.get('acoustic_cfl')
        return v is not None and float(v) > HOT_CFL_TOL
    rv = c.get('rung_value')
    if isinstance(rv, (list, tuple)):
        rv = rv[-1]
    return rv is not None and float(rv) > 1.0


def q_gt1(c):
    f = c.get('f_rate_reject')
    return f is not None and math.isfinite(float(f)) and float(f) >= Q_FRAC


def selected(c, mode):
    q, k = q_gt1(c), cfl_gt1(c)
    return {'q_or_cfl': q or k, 'q_and_cfl': q and k, 'q': q, 'cfl': k, 'all': True}[mode]


def select(job1_root, mode='q_or_cfl', splits=('train', 'val'), exclude_families=None):
    """the selection dict (written once, before any NN1 number; a later call must reproduce it); exclude_families:
    famfilter.parse input (None = the default, SLABp out)"""
    from ml3d.g7 import famfilter as FF
    if mode not in SELECT_MODES:
        raise SystemExit('--mode %r: one of %s' % (mode, SELECT_MODES))
    excl = FF.parse(exclude_families)
    cells = []
    for sp in splits:
        for case, lab, _ in D.labels(sp):
            dd = os.path.join(job1_root, 'n2_v3_3d_base', sp, case, lab)
            if not os.path.exists(os.path.join(dd, 'meta.json')):
                raise SystemExit('REFUSED: Job 1 run %s has no meta.json (the selection reads measured data only)' % dd)
            c = cell_stats(dd)
            c.update(split=sp, case=case, rung=lab, q_sel=bool(q_gt1(c)), cfl_sel=bool(cfl_gt1(c)))
            c['family_excluded'] = not FF.keep(c, excl)
            c['selected'] = bool(selected(c, mode)) and not c['family_excluded']
            cells.append(c)
    sel = [c for c in cells if c['selected']]
    return dict(rule=SELECT_RULE, mode=mode, q_rule='fraction of steps with a rate > 1 rejection >= %g' % Q_FRAC,
                cfl_rule='design rung value > 1 (HOT: acoustic CFL > %g)' % HOT_CFL_TOL, job1_root=job1_root,
                cells=cells, n_selected=len(sel), selected=['%s/%s/%s' % (c['split'], c['case'], c['rung']) for c in sel],
                family_filter=FF.stamp(excl), n_selected_without_filter=sum(1 for c in cells if selected(c, mode)),
                n_selected_by_family={f: sum(1 for c in sel if c['family'] == f) for f in FF.KNOWN})


def load_selection(path):
    s = D._rjson(path)
    if s.get('rule') != SELECT_RULE:
        raise SystemExit('REFUSED: %s is selection rule %r, not %r' % (path, s.get('rule'), SELECT_RULE))
    if not isinstance(s.get('family_filter'), dict) or 'exclude' not in s['family_filter']:
        raise SystemExit('REFUSED: %s has no family_filter stamp' % path)
    return s


def excluded_families(sel):
    """the families a selection excludes (its family_filter stamp; load_selection refuses a file without one)"""
    return tuple(sorted((sel.get('family_filter') or {}).get('exclude') or ()))


def family_filter(sel):
    return sel.get('family_filter')


def selected_cells(sel, split):
    """[(case, rung)] of the split's selected cells; every stage reads its cells here.  A selected cell of an excluded
    family (a hand-edited / inconsistent selection file) is REFUSED, never passed on"""
    from ml3d.g7 import famfilter as FF
    ex = excluded_families(sel)
    out = []
    for c in sel['cells']:
        if c['split'] == split and c['selected']:
            if c.get('family_excluded') or FF.family_of(c) in ex:
                raise SystemExit('REFUSED: the selection names %s/%s/%s (family %s) as selected, but its filter '
                                 'excludes %s' % (c['split'], c['case'], c['rung'], c.get('family'), list(ex)))
            out.append((c['case'], c['rung']))
    return out


# ------------------------------------------------------------------------------------------------ nets
def load_net(d, want_stage=None):
    """(net, info): a complete u0-direct NN1 model whose manifest names the sha256 of its weights (L026)"""
    from ml3d import models3d as M3
    if not os.path.exists(os.path.join(d, 'manifest.json')):
        raise SystemExit('REFUSED: %s: no manifest' % d)
    m = M3.load_manifest(d)
    sha = _sha_file(os.path.join(d, M3.WEIGHTS))
    if m.get('complete') is not True or m.get('weights_sha256') != sha:
        raise SystemExit('REFUSED: %s is not a complete model with a matching weights_sha256' % d)
    if m.get('nn1u_version') != N1U.VERSION or m.get('nn1u_arm') not in N1U.ARMS or not m.get('consts'):
        raise SystemExit('REFUSED: %s is not a u0-direct NN1 (%s %s) with a normaliser' % (d, m.get('nn1u_version'),
                                                                                            m.get('nn1u_arm')))
    if want_stage is not None and m.get('nn1u_stage') != want_stage:
        raise SystemExit('REFUSED: %s is stage %r, this lane needs %r' % (d, m.get('nn1u_stage'), want_stage))
    if m.get('nn1u_stage') == 'loop' and (m.get('selection') or {}).get('selected_weights_sha256') != sha:
        raise SystemExit('REFUSED: %s is not the SELECTED in-loop model of its stage' % d)
    return M3.load_net(d), dict(dir=d, name=m.get('name'), weights_sha256=sha, arm=m['nn1u_arm'], stage=m.get('nn1u_stage'))


# ------------------------------------------------------------------------------------------------ one run
def _q_geo(srec):
    rr = srec.get('rates') if srec.get('kind') == 'three_step' else srec.get('attempt_rates')
    v = [float(x) for x in (rr or []) if x is not None and math.isfinite(float(x)) and float(x) > 0.0]
    return float(math.exp(sum(math.log(x) for x in v) / len(v))) if v else None


def generate_run(root, lane, split, case, label, rung, net_dir=None, first_step=True, ctx=None, verbose=True,
                 family_filter=None):
    """one (case, rung) run of a lane -> NN1 records (resumable: a finished run is skipped)"""
    if lane not in SETS:
        raise SystemExit('--lane %r: one of %s' % (lane, sorted(SETS)))
    if (lane == 'base') != (net_dir is None):
        raise SystemExit('REFUSED: lane %s %s a net' % (lane, 'takes no' if lane == 'base' else 'needs'))
    if lane == 'val' and split != 'val':
        raise SystemExit('REFUSED: the online validation lane runs the val split only')
    d = os.path.join(sdir(root, lane, split), case, label)
    mp = os.path.join(d, 'meta.json')
    key = '%s/%s/%s' % (lane, case, label)
    net, info = (None, None) if net_dir is None else load_net(net_dir, want_stage={'loop': 'oof', 'val': 'loop'}[lane])
    fs = bool(first_step) if lane != 'base' else None
    if os.path.exists(mp):
        m = D._rjson(mp)
        if m.get('draw_rule') != DRAW_RULE or m.get('lane') != lane:
            raise RuntimeError('%s: drawn by lane %r rule %r (move the old root aside)' % (d, m.get('lane'), m.get('draw_rule')))
        if (m.get('net') or {}).get('weights_sha256') != (info or {}).get('weights_sha256') or m.get('first_step') != fs:
            raise RuntimeError('%s: made with another net / first-step switch (move it aside)' % d)
        if m.get('finished') is not None:
            return m
    if os.path.isdir(d):                                 # an interrupted run (no meta): this run's own files only
        shutil.rmtree(d)
    os.makedirs(d)
    C = ctx if ctx is not None else D.make_case(case, root)
    prob, fields, u0, t0 = C['prob'], C['fields'], C['u0'], C['t0']
    R = C['plan']['rungs'][int(rung)]
    Nt, n_dt, dt = int(R['Nt']), int(R['n_dt']), float(R['dt'])
    T = t0 + Nt * dt
    T_end = t0 + float(C['plan']['T_end'])
    sch = US.make_scheme(prob, fields, lane, net=net, arm=(info or {}).get('arm'), first_step=bool(fs))
    spool = os.path.join(d, 'spool')
    os.makedirs(spool)
    xp = sch.p.xp
    from integrators.scheme import march3 as M3
    box = dict(S=None, meas=None, i=0, fb=False)
    cand = []

    def on_start(S, recs):
        box['S'], box['meas'], box['fb'] = S, bool(sch._crate_measured), False

    def on_step(S, srec, u_prev):
        Sh, keep = box['S'], box['i'] % n_dt == 0
        box['i'] += 1
        ep = Sh.get('e_prev') is not None
        if keep and (ep or box['fb']):
            pos = len(cand)
            arrs = {k: np.asarray(Sh[k], dtype=np.float64) for k in HIST_KEYS if k != 't'}
            arrs.update(t=np.float64(Sh['t']), h=np.float64(dt), u_next=np.asarray(S['u'], dtype=np.float64))
            if lane != 'base' and sch.last_u0 is not None:
                arrs.update(u0_fed=np.asarray(sch.last_u0, np.float64), start_used=np.asarray(sch.last_start, np.float64))
            D._savez(os.path.join(spool, 'c_%07d.npz' % pos), **arrs)
            fl = srec.get('nn1u') or {}
            cand.append(dict(pos=pos, t_step=float(Sh['t']), h=dt, crate_p=float(Sh.get('crate_p', 1.0)),
                             crate_measured=int(box['meas']), formula_ok=int(srec.get('kind') == 'three_step'),
                             npass=srec.get('npass'), q_geo=_q_geo(srec), predictor=srec.get('predictor'),
                             after_fallback=int(not ep), third=D.third_of(float(Sh['t']), t0, T_end),
                             nn1u={k: v for k, v in fl.items() if not isinstance(v, (list, dict))}))
        box['S'], box['meas'] = S, bool(sch._crate_measured)
        box['fb'] = srec.get('kind') == 'three_step_substep_fallback'

    err, res = '', {'records': []}
    t1 = time.time()
    try:
        res = M3.march(sch, u0, t0, dt, T, start='ramp1d', on_start=on_start, on_step=on_step)
        ok = res['status'] == 'ok' and bool(prob.xp.all(prob.xp.isfinite(res['u'])))
        if not ok:
            err = str(res.get('fail_reason') or res['status'])[:200]
    except Exception as e:                               # noqa: BLE001  (as data.generate_run: any exception fails the run)
        ok, err = False, ('%s: %s' % (type(e).__name__, e))[:200]
    wall_run = time.time() - t1
    counters = dict(sch.cnt.d)
    sel, stats = [], dict(drawn=0, with_target=0, no_root=0, target_error=0, after_fallback=0, candidates_after_fallback=0,
                          crate_unmeasured=0, formula_fallback=0, basin_other=0, basin_no_root=0,
                          candidates_per_third=[0] * D.N_THIRDS, per_third=[0] * D.N_THIRDS, vs_accepted_max=0.0)
    for c in cand:
        stats['candidates_per_third'][c['third']] += 1
        stats['candidates_after_fallback'] += c['after_fallback']
    t2 = time.time()
    try:
        if ok and cand:
            rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
            idx = D.draw_thirds(rng, np.zeros(len(cand), dtype=int), [c['t_step'] for c in cand], t0, T_end,
                                per_run=NN1_PER_RUN, kmax=0)
            cache = {}
            for j, i in enumerate(idx):
                c = cand[int(i)]
                with np.load(os.path.join(spool, 'c_%07d.npz' % c['pos'])) as zz:
                    z = {k: np.array(zz[k]) for k in zz.files}
                S = {k: xp.asarray(z[k]) for k in HIST_KEYS if k != 't'}
                S['t'] = float(z['t'])
                h = float(z['h'])
                uR, uQ = sch.rational_predictor(S, h)
                un = S['u']
                arrs = dict(uR=np.asarray(uR, np.float64), uQ=np.asarray(uQ, np.float64), uq=z['uq'], um=z['um'],
                            un=z['u'], fq=z['fq'], fm=z['fm'], fn=z['f'],
                            kappa=np.asarray(sch.kappa(un), np.float64), speed=np.asarray(sch.speed(un), np.float64))
                if fields.w is not None:
                    arrs['w'] = np.asarray(fields.w, np.float64)
                ctx3 = {k: z[k] for k in HIST_KEYS if k != 't'}
                ctx3.update(t=float(z['t']), h=h, kind='three', u_pred=arrs['uR'], u_next=z['u_next'])
                try:
                    ust, inf_ = D.ustar_of(sch, ctx3, cache, c['pos'])
                except D.NUMERIC_ERRORS as e:
                    ust, inf_ = None, dict(converged=False, error='%s: %s' % (type(e).__name__, str(e)[:160]))
                    stats['target_error'] += 1
                sc = dict(c, k=0, kind='three', dx=[float(x) for x in fields.dx], gamma=float(fields.g), lane=lane,
                          split=split, case=case, label=label, rung=int(rung), parent_dt=dt,
                          has_target=int(ust is not None), nk_its=inf_.get('its'), nk_res=inf_.get('res'),
                          nk_vs_accepted=inf_.get('vs_accepted'), nk_error=inf_.get('error'))
                w_ = None if fields.w is None else xp.asarray(fields.w)
                from ml3d import nn12 as N12
                if ust is not None:
                    arrs['ustar'] = np.asarray(ust, np.float64)
                    sc['uR_err'] = float(N12.wnorm(xp.asarray(arrs['uR']) - xp.asarray(ust), w_, xp))
                    stats['with_target'] += 1
                    va = inf_.get('vs_accepted')
                    if va is not None and math.isfinite(float(va)):
                        stats['vs_accepted_max'] = max(stats['vs_accepted_max'], float(va))
                else:
                    stats['no_root'] += 1
                if 'u0_fed' in z:                        # in-loop: the fed u0 and the basin check (plan 2.8)
                    arrs['u0_fed'], arrs['start_used'] = z['u0_fed'], z['start_used']
                    c0 = dict(ctx3, u_pred=z['u0_fed'])
                    try:
                        u0s, i0 = D.ustar_of(sch, c0, cache, ('u0', c['pos']))
                    except D.NUMERIC_ERRORS as e:
                        u0s, i0 = None, dict(converged=False, error='%s: %s' % (type(e).__name__, str(e)[:160]))
                    sc.update(u0_has_root=int(u0s is not None), u0_nk_its=i0.get('its'), u0_nk_error=i0.get('error'))
                    if u0s is not None:
                        arrs['ustar_u0'] = np.asarray(u0s, np.float64)
                    if u0s is not None and ust is not None:
                        rb = float(N12.wnorm(xp.asarray(u0s) - xp.asarray(ust), w_, xp)) / (
                            1.0 + float(N12.wnorm(xp.asarray(ust), w_, xp)))
                        sc['rel_basin'] = rb
                        sc['basin_other'] = int(not (rb <= BASIN_TOL))
                        stats['basin_other'] += sc['basin_other']
                    else:
                        stats['basin_no_root'] += 1
                arrs['_scalars'] = np.array(json.dumps(sc, default=D._jd))
                D._savez(os.path.join(d, 'n1u_%d.npz' % j), **arrs)
                sel.append(int(i))
                stats['drawn'] += 1
                stats['per_third'][c['third']] += 1
                stats['after_fallback'] += c['after_fallback']
                stats['crate_unmeasured'] += int(not c['crate_measured'])
                stats['formula_fallback'] += int(not c['formula_ok'])
    except D.NUMERIC_ERRORS as e:                        # a numerical failure outside the per-record guard: the run fails
        ok, err = False, ('targets: %s: %s' % (type(e).__name__, e))[:200]
        for j in range(len(sel) + 1):
            fj = os.path.join(d, 'n1u_%d.npz' % j)
            if os.path.exists(fj):
                os.remove(fj)
        sel = []
        stats.update(drawn=0, with_target=0, no_root=0, failed_in_targets=1)
    D._wjson(os.path.join(d, 'n1u_cand.json.gz'), cand, gz=True)
    D._wjson(os.path.join(d, 'steps.json.gz'), D._strip(res.get('records', [])), gz=True)
    shutil.rmtree(spool, ignore_errors=True)
    meta = dict(label=label, key=key, split=split, case=case, lane=lane, set=SETS[lane], family=C['family'],
                params=C['params'], rung=R, Nt=Nt, dt=dt, n_dt=n_dt, t0=t0, T=T, T_end=T_end, tau=C['plan']['tau'],
                h_rk3=C['h_rk3'], rules='g7', opts={k: sch.o[k] for k in sorted(sch.o) if k != 'inloop_record'},
                finished=bool(ok), fail=err, net=info, first_step=fs, draw_rule=DRAW_RULE, seed=SEED, family_filter=family_filter,
                nn1_per_run=NN1_PER_RUN, n_candidates=len(cand), selected=sel, n_selected=len(sel), stats=stats,
                n1u_tot=getattr(sch, 'n1u_tot', None), counters=counters, wall=wall_run, wall_targets=time.time() - t2,
                code_hash=code_hash(), info=C['info'], solve_tol=os.environ.get('S5_SOLVE_TOL'),
                nk=dict(tol=D.NK_TOL, maxit=D.NK_MAXIT, gmres_max=D.NEWTON_GMRES_MAX), basin_tol=BASIN_TOL)
    D._wjson(mp, meta)
    if verbose:
        print('  %s %s %s: dt %.4g, %d steps (stored every %d): %d candidates (%d after a fallback), %d drawn (thirds %s), '
              '%d with target, %d no root%s%s (%.0fs + %.0fs)' % (
                  lane, split, key, dt, Nt, n_dt, len(cand), stats['candidates_after_fallback'], len(sel),
                  stats['per_third'], stats['with_target'], stats['no_root'],
                  '' if lane == 'base' else '; n1u %s' % meta['n1u_tot'], '' if ok else ' (FAILED: %s)' % err,
                  wall_run, meta['wall_targets']), flush=True)
    return meta


def generate(root, lane, split, case, select_path, net_dir=None, first_step=True):
    """every SELECTED rung of one case of the split (one context per process)"""
    sel = load_selection(select_path)
    todo = [(c, l, n) for c, l, n in D.labels(split) if c == case and (c, l) in selected_cells(sel, split)]
    if not todo:
        print('  %s %s %s: no selected cell (skipped)' % (lane, split, case), flush=True)
        return
    ctx = None
    for c, l, n in todo:
        mp = os.path.join(sdir(root, lane, split), c, l, 'meta.json')
        if ctx is None and not (os.path.exists(mp) and D._rjson(mp).get('finished') is not None):
            ctx = D.make_case(case, root)
        generate_run(root, lane, split, c, l, n, net_dir, first_step, ctx=ctx, family_filter=family_filter(sel))


# ------------------------------------------------------------------------------------------------ loaders
def runs(root, lane, split, cells=None):
    """(case, label, dir, meta) in the sorted (case, rung) order; cells = [(case, rung)] restricts"""
    base = sdir(root, lane, split)
    if not os.path.isdir(base):
        return
    for case in sorted(x for x in os.listdir(base) if os.path.isdir(os.path.join(base, x))):
        for lab in sorted(os.listdir(os.path.join(base, case))):
            if cells is not None and (case, lab) not in cells:
                continue
            dd = os.path.join(base, case, lab)
            mp = os.path.join(dd, 'meta.json')
            if os.path.exists(mp):
                yield case, lab, dd, D._rjson(mp)


def read_rec(f):
    with np.load(f, allow_pickle=False) as z:
        r = {k: np.array(z[k]) for k in z.keys() if k != '_scalars'}
        sc = json.loads(str(z['_scalars']))
    r.update(sc)
    return r


def iter_records(root, lanes, split, cells=None):
    for lane in lanes:
        for case, lab, dd, m in runs(root, lane, split, cells) or []:
            if m.get('draw_rule') != DRAW_RULE or m.get('lane') != lane:
                raise ValueError('%s: lane %r rule %r' % (dd, m.get('lane'), m.get('draw_rule')))
            for j in range(int(m.get('n_selected', 0))):
                r = read_rec(os.path.join(dd, 'n1u_%d.npz' % j))
                r.update(case=case, label=lab, split=split, lane=lane, run_dt=m['dt'], family=m.get('family'), j=j)
                yield r


def builder_args(r):
    """the arguments of nn1u.raw / channels from a record, in the scheme's order (RHEM3U._nn1_start)"""
    return (r['uR'], r['uQ'], r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h']), r['kappa'], r['speed'],
            tuple(float(x) for x in r['dx']), r.get('w'), float(r['crate_p']))


# ------------------------------------------------------------------------------------------------ gate and report
def check(root, lane, split, select_path):
    """the stage gate: every SELECTED run of the split present with this lane / rule; drawn files readable with finite
    arrays; a target key only with has_target 1 (L010); every selected cell drawn records counted (cells with few
    candidates are kept and reported, ruled 30 Oct); at least one record with a target in the split"""
    sel = load_selection(select_path)
    want = selected_cells(sel, split)
    rep = dict(lane=lane, split=split, set=SETS[lane], runs=0, finished=0, failed=0, records=0, with_target=0,
               after_fallback=0, problems=[], per_cell={}, family_filter=family_filter(sel), runs_per_family={})
    ex = excluded_families(sel)
    for case, lab, dd, m in runs(root, lane, split) or []:   # EVERY run of the set: none of an excluded family may exist
        fam = m.get('family') or D._family_of(case)
        rep['runs_per_family'][fam] = rep['runs_per_family'].get(fam, 0) + 1
        if fam in ex:
            rep['problems'].append('%s: a run of the excluded family %s exists in the set' % (dd, fam))
    seen = []
    for case, lab, dd, m in runs(root, lane, split, want) or []:
        seen.append((case, lab))
        rep['runs'] += 1
        if m.get('draw_rule') != DRAW_RULE or m.get('lane') != lane:
            rep['problems'].append('%s: lane %r rule %r' % (dd, m.get('lane'), m.get('draw_rule')))
            continue
        rep['finished' if m.get('finished') else 'failed'] += 1
        if not m.get('finished'):
            rep.setdefault('failed_runs', []).append('%s/%s: %s' % (case, lab, m.get('fail')))
        pc = rep['per_cell'].setdefault('%s/%s' % (case, lab), dict(candidates=m.get('n_candidates'), drawn=0, with_target=0,
                                                                    after_fallback=0))
        for j in range(int(m.get('n_selected', 0))):
            f = os.path.join(dd, 'n1u_%d.npz' % j)
            try:
                r = read_rec(f)
            except Exception as e:                       # noqa: BLE001
                rep['problems'].append('%s: unreadable (%s)' % (f, e))
                continue
            rep['records'] += 1
            pc['drawn'] += 1
            for a in ARRAYS:
                if a in r and not np.all(np.isfinite(r[a])):
                    rep['problems'].append('%s: non-finite %s' % (f, a))
            if ('ustar' in r) != bool(r.get('has_target')):
                rep['problems'].append('%s: ustar key %s but has_target %s (L010)' % (f, 'ustar' in r, r.get('has_target')))
            rep['with_target'] += int('ustar' in r)
            pc['with_target'] += int('ustar' in r)
            rep['after_fallback'] += int(r.get('after_fallback', 0))
            pc['after_fallback'] += int(r.get('after_fallback', 0))
    missing = ['%s/%s' % c for c in want if c not in seen]
    if missing:
        rep['problems'].append('runs missing: %s' % missing)
    if rep['with_target'] == 0:
        rep['problems'].append('no record with a target in split %s' % split)
    return not rep['problems'], rep


def report(root, lane, split, select_path=None):
    cells = None if select_path is None else selected_cells(load_selection(select_path), split)
    rows = []
    for case, lab, dd, m in runs(root, lane, split, cells) or []:
        st = m.get('stats') or {}
        rows.append(dict(case=case, rung=lab, dt=m.get('dt'), Nt=m.get('Nt'), n_dt=m.get('n_dt'), finished=m.get('finished'),
                         fail=m.get('fail'), candidates=m.get('n_candidates'),
                         candidates_after_fallback=st.get('candidates_after_fallback'), drawn=st.get('drawn'),
                         drawn_after_fallback=st.get('after_fallback'), with_target=st.get('with_target'),
                         no_root=st.get('no_root'), per_third=st.get('per_third'), basin_other=st.get('basin_other'),
                         basin_no_root=st.get('basin_no_root'), n1u_tot=m.get('n1u_tot'),
                         n_subfb=(m.get('counters') or {}).get('n_subfb'), wall=m.get('wall'),
                         wall_targets=m.get('wall_targets')))
    return rows


def _cli(a):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('select', 'generate', 'check', 'report', 'cases'))
    ap.add_argument('--lane', default='base', choices=sorted(SETS))
    ap.add_argument('--split')
    ap.add_argument('--case')
    ap.add_argument('--root')
    ap.add_argument('--select')
    ap.add_argument('--job1-root')
    ap.add_argument('--mode', default='q_or_cfl', choices=SELECT_MODES)
    ap.add_argument('--net')
    ap.add_argument('--first-step', type=int, default=1, choices=(0, 1))
    ap.add_argument('--exclude-families', default=None, help='select only: default SLABp (30 Oct); none = every family')
    ap.add_argument('--out')
    x = ap.parse_args(a)
    if x.cmd == 'select':
        s = select(x.job1_root, x.mode, exclude_families=x.exclude_families)
        if x.out and os.path.exists(x.out):              # fixed before any NN1 number: a rerun must reproduce it exactly
            old = D._rjson(x.out)
            if old.get('rule') != s['rule'] or old.get('mode') != s['mode'] or old.get('selected') != s['selected'] or \
                    (old.get('family_filter') or {}).get('exclude') != s['family_filter']['exclude']:
                raise SystemExit('REFUSED: %s exists with another selection (mode %s, %d cells); move it aside' % (
                    x.out, old.get('mode'), len(old.get('selected') or [])))
            print('selection %s: unchanged (%d cells)' % (x.out, s['n_selected']))
            return 0
        if x.out:
            D._wjson(x.out, s)
        print('selection mode %s, family filter exclude %s: %d of %d cells (%d without the filter); selected per family %s' % (
            s['mode'], s['family_filter']['exclude'] or 'none', s['n_selected'], len(s['cells']),
            s['n_selected_without_filter'], s['n_selected_by_family']))
        for c in s['cells']:
            print('  %-5s %-36s %s dt %.4g cfl %.3f rate>1 %3.0f%% q %d cfl %d -> %s' % (
                c['split'], c['case'], c['rung'], c['dt'], float(c['acoustic_cfl'] or float('nan')),
                100 * c['f_rate_reject'], c['q_sel'], c['cfl_sel'],
                'SELECTED' if c['selected'] else ('- (family excluded)' if c['family_excluded'] else '-')))
        return 0
    if x.cmd == 'cases':                                 # the cases of a split with >= 1 selected cell (stages loop)
        sel = load_selection(x.select)
        print(' '.join(sorted(set(c for c, _ in selected_cells(sel, x.split)))))
        return 0
    if x.cmd == 'generate':
        os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
        generate(x.root, x.lane, x.split, x.case, x.select, x.net, bool(x.first_step))
        return 0
    if x.cmd == 'report':
        rows = report(x.root, x.lane, x.split, x.select)
        if x.out:
            D._wjson(x.out, rows)
        print(json.dumps(rows, indent=1, default=D._jd))
        return 0
    ok, rep = check(x.root, x.lane, x.split, x.select)
    print(json.dumps(rep, indent=1, default=D._jd))
    if x.out:
        D._wjson(x.out, dict(rep, ok=ok))
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
