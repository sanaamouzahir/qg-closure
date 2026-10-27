"""ml3d/g7/data.py -- THE data lane of the 3-D g7 port: port of the 1-D v3 data lane (HOI ml/
Step1_NoML_Step2_NNcorrection_Step3_NNest/data.py at a6643741 = dae72da6 = e26e4d3e (byte-identical), generate_setting
lines 76-106, load_passes lines 131-146, _runs lines 119-129), spec experiments/S5_3d/spec/NN2_3d_g7port_spec.md v4 (1c
overrides everything else) and LOG.md sections 10, 13, 14.

The generating run: the three-step scheme from the case's initial condition at t = 0 to its end time (the WHOLE
simulation), constant dt, ramp start ('ramp1d' = the 1-D start='ramp'), recorded under a data rule (--data-rule):
  g7     (rule A, DEFAULT, spec v4 1c)  rules 'g7' (the adopted scheme: gate q_Phi > 0.2, Phi-first, stop on D_k,
         rate > 1 / slow-pass / pass-cap rejections, retry, sub-steps).  The recorded iterates are the production iterates
         (out-of-loop and in-loop rounds); the targets are computed tightly and SEPARATELY after the run, so the target
         solves never change the recorded trajectory.
  tight  (rule B, v3, OFF SWITCH kept for a later ablation)  rules '1d' + pass_tight: every pass loop to the tight stop
         |delta_k| <= 1e-12 (1 + |u_0|), u_0 = the attempt's start (the exact-bound stop is not applied in this mode).
With `net` the same run has that N_2 in the pass loop and writes the '<split>_loop' records.

Records (spec v4 1c, APPROVED: divergent states kept).  The candidates of a run are every pass k <= kmax of
  * every attempt of a three-step formula step at the ORIGINAL dt -- the accepted attempt AND every rejected / superseded
    attempt up to its reject (rho > 1, the 4th slow pass, the 60-pass cap, a learned-start rate fallback, a non-finite
    iterate), pass 0 included -- and the attempts of a step that is then redone by sub-steps;
  * every pass of every one-step-member solve of the ramp start and of a sub-step fallback (h/16, h/16, h/8, h/4, h/2 and
    the start's half steps), at ITS OWN dt, flagged as a sub-step (kind 'one');
on a STORED step (every n_dt-th macro step; the ramp is always stored).  Each record carries its flags: kind (three |
one), sub_kind (ramp | fallback), attempt (main | rational_fallback | retry), accepted (1 = the accepted attempt of an
accepted formula step / an accepted one-step solve), step_fallback, reason (the reject reason), placeholder (pass 0 before
any measured contraction rate: the v3 q >= 0.999 value filter is REPLACED by this flag), rho, q_Phi (q_phi, uncapped q_unc),
q_D, q_exact = |u_k + d_k - u*| / |u_k - u*| and e_k = |u_k - u*| (after u* is known), Lfresh, net_on, and the g7 pass-log
fields (D, c, bound, stop, reject, rate_tested, slow).
Targets (both in every record): u* = the root of the record's own step equation (the three-step equation at the macro dt
with L re-formed at u: rhem3.fixed_point_full_nk, exact full Jacobian; or the one-step equation at the sub-step's dt:
rhem3.onestep_full_nk, full Jacobian by central differences) by Newton-Krylov to 1e-12, started from the PREDICTOR (the
step's first attempt start / the one-step guess), then -- only if that start finds no root -- from the accepted state
(ustar_start says which); under the tight rule the accepted state of an accepted attempt IS u*.  x_N = (I - Phi'(u_k))^-1
d_k with the same full Jacobian (records with L not formed at u_k have no x_N: flagged).  Picard target u* - u_k - d_k,
Newton target x_N - d_k; the trainer picks one by --variant.  No root => no target: the record is kept with
has_target 0 and NO target key (L010); counted per case x dt.
The draw: PER_RUN = 18 per run, stratified by thirds of [0, T_end] (PER_RUN / 3 each, shortfall redistributed), each third
by the 1-D rule (numpy default_rng, ONE generator walked over the runs in sorted (case, label) order, rng.choice without
replacement, sorted); the generator state chained run to run in <set>/<split>/_chain.json, '_loop' continuing from the
base split's final state.
Saved per run (<root>/<set>/<split>/<point>/<rung>/): meta.json; r_<i>.npz (drawn records, float64: u, un, dup, dup_prev,
kappa [, ustar, xN] + scalars); ctx/ (the step equation of every drawn record: the three-step history + predictor +
accepted state, or the one-step start + guess + accepted state); candidates.json.gz (the scalars of EVERY candidate, drawn
or not: the pass trace incl. rejected attempts and sub-steps, q over time); steps.json.gz (the scheme's per-step records:
attempt logs, error estimates, solver residuals / iterations, timing).
Sets: <root>/n2_v3_3d_base/{train,val} (Job 1: both targets) and <root>/n2_v3_3d_<variant>_loop1/{train,val} (Job 2).
Shifted solves: S5_SOLVE_TOL is set to 1e-12 here (before the 3-D problem module is imported) and asserted.
  python -B -m ml3d.g7.data generate --split train --case <point> --root DIR [--data-rule g7|tight] [--variant V --net DIR]
  python -B -m ml3d.g7.data check   --split S --root DIR [--variant V] [--data-rule R]   (the stage gate; exit 0 = complete)
  python -B -m ml3d.g7.data report  --split S --root DIR [--variant V] --out F.json      (per case x dt counts)
  python -B -m ml3d.g7.data fdcheck --split S --root DIR [--variant V] --out F.json      (full-Newton operator vs FD)
  python -B -m ml3d.g7.data labels  --split S --root DIR
Run from the SI root.  Never on a login node (jax)."""
import gzip
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)
os.environ['S5_SOLVE_TOL'] = '1e-12'      # round 3, item 4: every shifted solve of the data lane at 1e-12 (asserted below)

TIGHT = 1e-12                       # 1-D data.py:76 tight=1e-12
PER_RUN, KMAX, SEED = 18, 6, 0      # kmax 6, seed 0: the 1-D CLI; per_run 18 = 6 per time third (RULED, memory budget)
N_THIRDS = 3
DATA_RULES = ('g7', 'tight')
DEFAULT_RULE = 'g7'                 # spec v4 1c (rule A); 'tight' = off switch for a later ablation
KEEP_REJECTED = True                # spec v4 1c (APPROVED): rejected / divergent attempts and sub-steps are records
KEEP_CONTEXT = True                 # the step equation of every drawn record is saved (targets re-computable, FD checks)
NK_TOL, NK_MAXIT = 1e-12, 12        # the independent u*: full-Jacobian Newton-Krylov to 1e-12
NEWTON_JACOBIAN = os.environ.get('G7_NEWTON_JACOBIAN', 'full')   # 'full' (ruling 3, default) | 'frozen' (switch, off)
NEWTON_RTOL = 1e-12
NEWTON_GMRES_MAX = 400
D_RECOMPUTE_TOL = 1e-10
NEWTON_MAX_UNCONVERGED = 0.1
NK_MAX_FAILED_ACCEPTED = 0.05       # data gate: accepted-attempt records without a root above this share -> STOP
VARIANTS = ('picard', 'newton')
RUNGS = ('r0', 'r1', 'r2')
TEST_CASES = ('KHr_64', 'TGVL_64', 'H1_64', 'Q1a_64')            # held out of every split
_WIR = json.loads(os.environ.get('G7_WIRING', '{}'))            # laptop wiring / the CPU smoke's split (never in Job 1/2)
_SMK = json.loads(os.environ.get('G7_SMOKE', '{}'))             # CPU smoke caps only: max_steps (families), per_run,
#                                                                 probe (scalars only, every step), max_wall_s


class _WallStop(Exception):
    """CPU smoke only: the wall budget of a probe run is spent (the run stops cleanly; meta truncated_at)"""
ARRAYS = ('u', 'un', 'dup', 'dup_prev', 'kappa', 'ustar', 'xN')
TARGET_KEYS = ('ustar', 'xN')
HIST_KEYS = ('u', 'um', 'uq', 'f', 'fm', 'fq', 'Jf', 't')        # the three-step history (rhem3 step state)
ENT_KEYS = ('q_phi', 'q_phi_uncapped', 'q_D', 'D', 'c', 'bound', 'stop', 'reject', 'rate_tested', 'slow', 'd')
ROW_SCALARS = ('k', 'rate', 'q_unc', 'rho', 'Lfresh', 'placeholder', 'q_in', 'net_on', 'refreshed')


def split_points(split):
    """{point: (rung labels)} of a base split"""
    if 'splits' in _WIR:
        return {c: tuple(v) for c, v in _WIR['splits'][split].items()}
    from ml3d.g7 import families as Fm
    return {pid: RUNGS for pid, _, _ in Fm.points(split)}


def base_split(split):
    return split[:-5] if split.endswith('_loop') else split


_VAR = [os.environ.get('G7_VARIANT', 'picard')]


def set_variant(v):
    if v not in VARIANTS:
        raise ValueError(v)
    _VAR[0] = v


def record_set(split, variant=None):
    """the base records are variant-free (both targets, Job 1); the in-loop records are per variant (its own net)"""
    if split.endswith('_loop'):
        return 'n2_v3_3d_%s_loop1' % (variant or _VAR[0])
    return 'n2_v3_3d_base'


def sdir(root, split):
    return os.path.join(root, record_set(split), base_split(split))


def labels(split):
    """[(point, rung label, rung index)] of a split in the 1-D load order: sorted points, then sorted labels"""
    out = []
    P = split_points(base_split(split))
    for case in sorted(P):
        for lab in P[case]:
            out.append((case, lab, int(lab[1:])))
    return sorted(out, key=lambda x: (x[0], x[1]))


def code_hash():
    files = [os.path.join(SI, 'integrators', 'scheme', p) for p in ('rhem3.py', 'rhem2.py', 'march3.py')] + \
            [os.path.join(HERE, p) for p in ('data.py', 'features.py', 'models.py', 'train.py', 'families.py')]
    h = hashlib.sha256()
    for f in files:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 16 else '<array %s>' % (o.shape,)
    if hasattr(o, 'shape') and hasattr(o, 'dtype'):
        return '<array %s>' % (tuple(o.shape),)
    return str(o)


def _wjson(p, obj, gz=False):
    tmp = p + '.tmp'
    if gz:
        with gzip.open(tmp, 'wt') as fh:
            json.dump(obj, fh, default=_jd)
    else:
        with open(tmp, 'w') as fh:
            json.dump(obj, fh, indent=1, default=_jd)
    os.replace(tmp, p)


def _rjson(p):
    if p.endswith('.gz'):
        with gzip.open(p, 'rt') as fh:
            return json.load(fh)
    with open(p) as fh:
        return json.load(fh)


def _savez(path_, /, **arrs):
    np.savez(path_ + ".tmp.npz", **arrs)
    os.replace(path_ + ".tmp.npz", path_)


def _scalars(d):
    """the JSON-able scalars of a dict (arrays dropped)"""
    out = {}
    for k, v in d.items():
        if v is None or isinstance(v, (str, bool, int, float)):
            out[k] = v
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        elif np.ndim(v) == 0 and hasattr(v, 'dtype'):
            out[k] = float(v)
        elif isinstance(v, (list, tuple)) and len(v) <= 8 and all(isinstance(x, (int, float)) for x in v):
            out[k] = list(v)
    return out


# ------------------------------------------------------------------------------------------------ the draw
def chain_path(root, split):
    return os.path.join(sdir(root, split), '_chain.json')


def chain_load(root, split, seed=SEED):
    """the split's generator chain {'done', 'state'}; a '_loop' split starts from its base split's FINAL state"""
    p = chain_path(root, split)
    if os.path.exists(p):
        return _rjson(p)
    if split.endswith('_loop'):
        b = chain_load(root, base_split(split), seed)
        want = ['%s/%s' % (c, l) for c, l, _ in labels(base_split(split))]
        if b['done'] != want:
            raise RuntimeError('chain %s: the base split %s is not complete (%d of %d runs drawn); the loop chain continues '
                               'from its final state' % (split, base_split(split), len(b['done']), len(want)))
        return {'done': [], 'state': b['state'], 'from': base_split(split)}
    return {'done': [], 'state': np.random.default_rng(seed).bit_generator.state, 'from': 'seed %d' % seed}


def draw(rng, k_all, per_run=PER_RUN, kmax=KMAX):
    """1-D data.py:140-142 verbatim on the k column of one run: idx = rows with k <= kmax; at most per_run, seeded"""
    idx = np.arange(len(k_all)) if kmax is None else np.nonzero(np.asarray(k_all) <= kmax)[0]
    if per_run is not None and len(idx) > per_run:
        idx = np.sort(rng.choice(idx, per_run, replace=False))
    return idx


def third_of(t, t0, T):
    return min(N_THIRDS - 1, max(0, int(N_THIRDS * (float(t) - t0) / max(T - t0, 1e-300))))


def draw_thirds(rng, k_all, t_all, t0, T, per_run=PER_RUN, kmax=KMAX):
    """the per-run draw stratified by time thirds: candidates = rows with k <= kmax; third j gets per_run // 3 rows by the
    1-D rule (rng.choice without replacement), thirds in time order; the shortfall of thirds with fewer candidates is then
    drawn by the same rule from the remaining candidates of all thirds; returns the sorted row positions"""
    k_all, t_all = np.asarray(k_all), np.asarray(t_all)
    idx = np.nonzero(k_all <= kmax)[0]
    if len(idx) <= per_run:
        return idx
    th = np.array([third_of(t, t0, T) for t in t_all[idx]])
    quota = per_run // N_THIRDS
    sel = []
    for j in range(N_THIRDS):
        cj = idx[th == j]
        sel += list(cj if len(cj) <= quota else rng.choice(cj, quota, replace=False))
    left = np.setdiff1d(idx, np.asarray(sel, dtype=int))
    need = per_run - len(sel)
    if need > 0 and len(left):
        sel += list(left if len(left) <= need else rng.choice(left, need, replace=False))
    return np.sort(np.asarray(sel, dtype=int))


# ------------------------------------------------------------------------------------------------ the recorder
class Recorder:
    """the scheme's data sink (record only: the numerics never read it).  Three-step passes: the g7 loop's
    begin(attempt, u0) / row / end(accepted, reason), or the tight rule's record_passes list (append, del rec[n0:]) and
    rejected(rows, reason).  One-step passes: sub_begin(kind, u0, t0, h, uP) / sub_row / sub_end(accepted, reason, u).
    Rows wait (device arrays) until the macro step is confirmed (on_step; the ramp at on_start); on a STORED step every
    k <= kmax row goes to disk in float64 with its step equation (ctx file); on another step they are only counted."""

    def __init__(self, d, gamma, rule, kmax=KMAX, probe=False):
        self.d, self.gamma, self.rule, self.kmax, self.probe = d, float(gamma), rule, kmax, bool(probe)
        os.makedirs(d, exist_ok=True)
        self._reset_step()
        self.k_all, self.t_all, self.files = [], [], []
        self.cand = []                   # the scalars of every candidate (stored steps)
        self.n_stored = self.n_skipped = 0
        self.n_rows_total = 0
        self.n_ctx = 0

    def _reset_step(self):
        self.acc, self.rej, self.att = [], [], []
        self.u_pred = None
        self.subs = []                   # finished one-step solves of this step: dict(kind, u0, t0, h, uP, u_acc, rows)
        self.sub = None
        self.attempt = None

    # -- record_passes list protocol (tight rule)
    def __len__(self):
        return len(self.acc)

    def append(self, rec):
        self.acc.append(dict(rec, accepted=1, reason='', attempt='1d'))

    def __delitem__(self, sl):
        if not isinstance(sl, slice) or sl.stop is not None or sl.step is not None:
            raise TypeError('Recorder supports del rec[n0:] only')
        del self.acc[(sl.start or 0):]

    def rejected(self, rows, reason):
        if not KEEP_REJECTED:
            return
        for r in rows:
            if 'u' in r and 'dup' in r:
                self.rej.append(dict(r, accepted=0, reason=str(reason)[:80], attempt='1d'))

    # -- the g7 loop
    def begin(self, attempt, u0=None):
        if self.att and KEEP_REJECTED:           # the previous attempt ended by an exception, without end()
            self.rej += [dict(r, attempt=self.attempt, accepted=0, reason='attempt cut (exception)') for r in self.att]
        self.att = []
        self.attempt = attempt
        if self.u_pred is None and u0 is not None:
            self.u_pred = u0                     # the step's predictor: the start of its first attempt

    def row(self, r):
        self.att.append(r)

    def end(self, accepted, reason):
        rows = [dict(r, attempt=self.attempt) for r in self.att]
        if accepted:
            self.acc += [dict(r, accepted=1, reason='') for r in rows]
        elif KEEP_REJECTED:
            self.rej += [dict(r, accepted=0, reason=str(reason)[:80]) for r in rows]
        self.att = []

    # -- the one-step member
    def sub_begin(self, kind, u0, t0, h, uP):
        self.sub = dict(kind=kind, u0=u0, t0=float(t0), h=float(h), uP=uP, rows=[])

    def sub_row(self, r):
        if self.sub is not None:
            self.sub['rows'].append(r)

    def sub_end(self, accepted, reason, u):
        if self.sub is None:
            return
        s = self.sub
        self.sub = None
        s.update(accepted=int(bool(accepted)), reason='' if accepted else str(reason)[:80], u_acc=u)
        if accepted or KEEP_REJECTED:
            self.subs.append(s)

    # -- confirmation
    def confirm_start(self, S):
        """the ramp start (on_start): its one-step solves are always stored"""
        subs = self.subs
        self._reset_step()
        self._store([], None, subs, True, S, None, None, False)

    def confirm(self, S_hist, S_new, formula_ok, keep, h):
        """the macro step just taken (history S_hist -> state S_new); formula_ok False = redone by sub-steps (its formula
        attempts are then all rejected: step_fallback 1)"""
        rows = [dict(r, step_fallback=0) for r in self.acc] if formula_ok else \
            [dict(r, accepted=0, reason='step redone by sub-steps', step_fallback=1) for r in self.acc]
        rows = rows + [dict(r, step_fallback=int(not formula_ok)) for r in self.rej]
        if KEEP_REJECTED:
            rows += [dict(r, attempt=self.attempt, accepted=0, reason='attempt cut', step_fallback=int(not formula_ok))
                     for r in self.att]
        subs, u_pred = self.subs, self.u_pred
        self._reset_step()
        self._store(rows, S_hist, subs, keep, S_new, u_pred, h, formula_ok)

    def _ctx_file(self, arrs):
        f = os.path.join(self.d, 'ctx_%07d.npz' % self.n_ctx)
        self.n_ctx += 1
        _savez(f, **arrs)
        return os.path.basename(f)

    def _row_out(self, r, extra, t_step, ctx, keep):
        if self.kmax is not None and int(r['k']) > self.kmax:
            return
        sc = {key: float(r[key]) for key in ROW_SCALARS if r.get(key) is not None and np.ndim(r.get(key)) == 0}
        ent = r.get('ent') or {}
        sc.update({key: (ent[key] if isinstance(ent[key], str) else float(ent[key])) for key in ENT_KEYS if key in ent
                   and ent[key] is not None})
        sc.update(dx=[float(x) for x in r['dx']] if r.get('dx') is not None else None, gamma=self.gamma,
                  t_step=float(t_step), accepted=int(r.get('accepted', 0)), reason=r.get('reason', ''),
                  attempt=r.get('attempt', ''), step_fallback=int(r.get('step_fallback', 0)), **extra)
        sc['divergent'] = int(_divergent(sc))
        self.n_rows_total += 1
        if not keep:
            return
        pos = len(self.k_all)
        sc.update(pos=pos, ctx_file=ctx)
        self.k_all.append(int(r['k']))
        self.t_all.append(float(t_step))
        self.cand.append(sc)
        if self.probe:                                       # smoke probe: the scalars only (q over time)
            return
        out = {key: np.asarray(r[key], dtype=np.float64) for key in ('u', 'dup', 'dup_prev', 'kappa')
               if r.get(key) is not None}
        out['_scalars'] = np.array(json.dumps(sc))
        f = os.path.join(self.d, 'row_%07d.npz' % pos)
        _savez(f, **out)
        self.files.append((pos, f))

    def _store(self, rows, S_hist, subs, keep, S_new, u_pred, h, formula_ok):
        if keep:
            self.n_stored += 1
        else:
            self.n_skipped += 1
        ctx = None
        if keep and rows and not self.probe:
            arrs = {kk: np.asarray(S_hist[kk], dtype=np.float64) for kk in HIST_KEYS}
            arrs['u_next'] = np.asarray(S_new['u'], dtype=np.float64)
            arrs['u_pred'] = np.asarray(u_pred if u_pred is not None else S_new['u'], dtype=np.float64)
            arrs['h'] = np.float64(h)
            arrs['formula_ok'] = np.float64(1.0 if formula_ok else 0.0)
            arrs['kind'] = np.array('three')
            ctx = self._ctx_file(arrs)
        for r in rows:
            self._row_out(r, dict(kind='three', sub_kind='', h=float(h)), S_hist['t'], ctx, keep)
        for s in subs:
            sctx = None
            if keep and s['rows'] and not self.probe:
                arrs = dict(u0=np.asarray(s['u0'], dtype=np.float64), t0=np.float64(s['t0']), h=np.float64(s['h']),
                            uP=np.asarray(s['uP'], dtype=np.float64), kind=np.array('one'),
                            accepted=np.float64(s['accepted']))
                if s['u_acc'] is not None:
                    arrs['u_acc'] = np.asarray(s['u_acc'], dtype=np.float64)
                sctx = self._ctx_file(arrs)
            for r in s['rows']:
                self._row_out(dict(r, accepted=s['accepted'], reason=s['reason'], attempt='one-step',
                                   step_fallback=int(s['kind'] == 'fallback')),
                              dict(kind='one', sub_kind=s['kind'], h=s['h']), s['t0'], sctx, keep)


def arrs_un(c):
    """u_n of a ctx: the history u (three-step) or the start u0 (one-step)"""
    return c['u'] if c['kind'] == 'three' else c['u0']


def _divergent(r):
    rho, q = float(r.get('rho', np.nan) or np.nan), float(r.get('q_unc', np.nan) or np.nan)
    return bool((np.isfinite(rho) and rho > 1.0) or (np.isfinite(q) and q > 1.0))


def read_row(f):
    with np.load(f, allow_pickle=False) as z:
        r = {k: np.array(z[k]) for k in z.keys() if k != '_scalars'}
        sc = json.loads(str(z['_scalars']))
    r.update(sc)
    r['dup_prev'] = None if int(r['k']) == 0 else r.get('dup_prev')      # 1-D data.py:144
    return r


CTX_DERIVED = ('f', 'fm', 'fq', 'Jf')    # not in the SAVED ctx (disk): f at the three levels and Jf + f_t, re-made by full_ctx


def load_ctx(f):
    with np.load(f) as z:
        c = {k: np.array(z[k]) for k in z.keys()}
    c['kind'] = str(c['kind'])
    return c


def full_ctx(sch, c):
    """a saved three-step ctx with its derived history re-made from u, um, uq (f(u, t), f(um, t - h), f(uq, t - 2h),
    Jf = J f + f_t at u: the scheme's own step-state definitions); a ctx that holds them is returned as it is"""
    if c['kind'] != 'three' or all(k in c for k in CTX_DERIVED):
        return c
    xp = sch.p.xp
    t, h = float(c['t']), float(c['h'])
    u, um, uq = xp.asarray(c['u']), xp.asarray(c['um']), xp.asarray(c['uq'])
    f = sch.f(u, t)
    out = dict(c, f=np.asarray(f), fm=np.asarray(sch.f(um, t - h)), fq=np.asarray(sch.f(uq, t - 2 * h)),
               Jf=np.asarray(sch.jvp(u, f, t) + sch.ft(u, t)))
    return out


# ------------------------------------------------------------------------------------------------ the case context
def make_case(case, root):
    """the start of one point's runs: dict(prob, fields, u0, t0 = 0, h_rk3, dx, family, params, plan, info): the case
    context at 64^3 from its initial condition (families.build_context), the run plan (tau, T_end, per rung dt / Nt /
    n_dt).  'toy*' points: the laptop toy (G7_WIRING only)."""
    if case.startswith('toy'):
        from ml3d.toy3d import ToyProb3D
        tw = _WIR.get('toy', {})
        P = ToyProb3D(N=int(tw.get('N', 8)), kappa0=float(tw.get('kappa0', 0.05)))
        h = float(P.h_explicit())
        T = float(tw.get('cend_h', 6)) * h
        rungs = []
        for r, m in enumerate(tw.get('M', (1.0, 1.5, 2.0))):
            Nt = max(4, int(round(T / (m * h))))
            rungs.append(dict(rung='r%d' % r, rung_value=m, dt=T / Nt, Nt=Nt, n_dt=int(tw.get('n_dt', 1)), M_rk3=T / Nt / h))
        return dict(prob=P, fields=P.fields(), u0=P.u0, t0=0.0, h_rk3=h, dx=P.dx, family='toy', params={},
                    plan=dict(tau=T, T_end=T, t0=0.0, rungs=rungs), info=dict(case='toy', source='ml3d/toy3d.py'))
    from ml3d.g7 import families as Fm
    from integrators.rhs import jaxfluids_heat as JH
    assert JH.SOLVE_TOL == 1e-12, ('S5_SOLVE_TOL must be 1e-12 in the data lane', JH.SOLVE_TOL)
    fam, params = Fm.find_point(case)
    cx, prob, fields = Fm.build_context(case, os.path.join(root, '_setup', case))
    u = cx.S.u
    plan = Fm.run_plan(fam, params, fields, u, float(cx.S.h_rk3), fields.dx)
    info = dict(cx.info, family=fam, params=params, numbers=plan['numbers'], case_json=os.path.join(root, '_setup', case),
                hess_mode=getattr(prob, 'hess_mode', None), hess_err=getattr(prob, 'hess_err', None),
                solve_tol=JH.SOLVE_TOL, smoke=Fm.SMOKE or None)
    return dict(prob=prob, fields=fields, u0=u, t0=0.0, h_rk3=float(cx.S.h_rk3), dx=fields.dx, family=fam, params=params,
                plan=plan, info=info)


def scheme(prob, fields, net, rec, rule):
    """the data-lane scheme of one data rule: 'g7' = rules 'g7' (default); 'tight' = rules '1d' + pass_tight (v3)"""
    from integrators.scheme import rhem3 as R3
    if rule == 'tight':
        sch = R3.RHEM3(prob, fields=fields, pass_net=net, record_passes=rec, pass_tight=TIGHT, rules='1d')
    elif rule == 'g7':
        sch = R3.RHEM3(prob, fields=fields, pass_net=net, rules='g7')
    else:
        raise ValueError('--data-rule %r: g7 or tight' % rule)
    sch.data_recorder = rec
    return sch


def _hist(xp, c):
    S = {k: xp.asarray(c[k]) for k in HIST_KEYS if k != 't'}
    S['t'] = float(c['t'])
    return S


def ustar_of(sch, c, cache, key):
    """the root u* of a context's step equation by full-Jacobian NK to NK_TOL from the predictor, then (only if no root
    from there) from the accepted state; cached per context.  Returns (u* or None, info)"""
    if key in cache:
        return cache[key]
    xp = sch.p.xp
    keep = sch.gmres_max
    sch.gmres_max = NEWTON_GMRES_MAX
    tried = []
    try:
        if c['kind'] == 'three':
            S = _hist(xp, c)
            starts = [('predictor', c['u_pred']), ('accepted', c['u_next'])]
            solve = lambda u_s: sch.fixed_point_full_nk(S, float(c['h']), xp.asarray(u_s), tol=NK_TOL, maxit=NK_MAXIT)
        else:
            starts = [('predictor', c['uP'])] + ([('accepted', c['u_acc'])] if 'u_acc' in c else [])
            solve = lambda u_s: sch.onestep_full_nk(xp.asarray(c['u0']), float(c['t0']), float(c['h']), xp.asarray(u_s),
                                                    tol=NK_TOL, maxit=NK_MAXIT)
        out = (None, {'converged': False})
        for name, u_s in starts:
            u, info = solve(u_s)
            info = dict(_scalars(info), start=name, gmres=info.get('gmres'))
            tried.append(info)
            if info.get('converged'):
                out = (np.asarray(u, dtype=np.float64), info)
                break
        if out[0] is None:
            out = (None, dict(converged=False, tried=tried))
        else:
            out[1]['tried'] = len(tried)
            ref = c['u_next'] if c['kind'] == 'three' else c.get('u_acc')
            if ref is not None:                                # the check: the root vs the scheme's accepted state
                out[1]['vs_accepted'] = float(sch.p.norm(xp.asarray(out[0]) - xp.asarray(ref))) / (
                    1.0 + float(sch.p.norm(xp.asarray(ref))))
    finally:
        sch.gmres_max = keep
    cache[key] = out
    return out


def newton_target(sch, c, r):
    """x_N = (I - Phi'(u_k))^-1 d_k at the recorded iterate with the full Jacobian of the record's own step equation
    (GMRES at NEWTON_RTOL); the recomputed d must equal the recorded dup (L008).  A pass whose L was not formed at its own
    iterate (Lfresh 0) has no Newton increment: flagged, no xN."""
    xp = sch.p.xp
    if int(r.get('Lfresh', 1)) == 0:
        return {}, dict(newton_ok=0.0, newton_L_not_at_iterate=1.0, d_recompute_rel=0.0, newton_rel=float('nan'))
    u = xp.asarray(r['u'])
    keep = sch.gmres_max
    sch.gmres_max = NEWTON_GMRES_MAX
    try:
        if c['kind'] == 'one':
            x, d, gi = sch.onestep_newton_increment(xp.asarray(c['u0']), float(c['t0']), float(c['h']), u,
                                                    rtol=NEWTON_RTOL)
            jac = 'central differences'
        elif NEWTON_JACOBIAN == 'full':
            x, d, gi = sch.newton_increment_full(_hist(xp, c), float(c['h']), u, rtol=NEWTON_RTOL)
            jac = 'full'
        elif NEWTON_JACOBIAN == 'frozen':
            x, d, gi = sch.newton_increment(_hist(xp, c), float(c['h']), u, rtol=NEWTON_RTOL)
            jac = 'frozen'
        else:
            raise ValueError('G7_NEWTON_JACOBIAN=%r: full or frozen' % NEWTON_JACOBIAN)
    finally:
        sch.gmres_max = keep
    dd = float(sch.p.norm(d - xp.asarray(r['dup']))) / max(float(sch.p.norm(xp.asarray(r['dup']))), 1e-300)
    ok = float(gi.get('rel', 1.0)) <= NEWTON_RTOL and bool(xp.all(xp.isfinite(x)))
    return ({'xN': np.asarray(x, dtype=np.float64)} if ok else {}), dict(
        newton_rel=float(gi.get('rel', np.nan)), newton_its=int(gi.get('its', -1)), newton_ok=float(ok),
        newton_L_not_at_iterate=0.0, d_recompute_rel=dd, newton_jacobian=jac)


def _strip(rec):
    """a scheme step record without arrays (steps.json.gz)"""
    if isinstance(rec, dict):
        return {k: _strip(v) for k, v in rec.items() if not (hasattr(v, 'shape') and np.size(v) > 16)}
    if isinstance(rec, (list, tuple)):
        return [_strip(v) for v in rec]
    return rec


def generate_run(root, split, case, label, rung, variant='picard', net_dir=None, rule=DEFAULT_RULE, ctx=None,
                 verbose=True):
    """one (case, rung) run -> its candidates, draw, targets and files (resumable: a drawn run is skipped)"""
    d = os.path.join(sdir(root, split), case, label)
    mp = os.path.join(d, 'meta.json')
    key = '%s/%s' % (case, label)
    ch = chain_load(root, split)
    if os.path.exists(mp) and _rjson(mp).get('finished') is not None and key in ch['done']:
        return _rjson(mp)
    order = ['%s/%s' % (c, l) for c, l, _ in labels(split)]
    nxt = order[len(ch['done'])] if len(ch['done']) < len(order) else None
    if nxt != key:
        raise RuntimeError('chain %s: the next run in the 1-D load order is %s, not %s' % (split, nxt, key))
    if os.path.isdir(d):                                 # a run interrupted before its draw: this run's own files only
        shutil.rmtree(d)
    os.makedirs(d)
    net, net_meta = None, None
    if net_dir is not None:
        from ml3d.g7 import models as Mo
        m = Mo.load_manifest(net_dir)
        if m.get('complete') is not True:
            raise RuntimeError('%s: the loop net is not a complete trained model' % net_dir)
        net = Mo.load_net(net_dir)
        with open(os.path.join(net_dir, 'weights.pkl'), 'rb') as fh:
            net_meta = dict(dir=net_dir, name=m.get('name'), weights_sha256=hashlib.sha256(fh.read()).hexdigest(),
                            variant=m.get('variant'), data_rule=m.get('data', {}).get('data_rule'))
        if m.get('variant') != variant:
            raise RuntimeError('loop net %s is variant %r, the run is %r' % (net_dir, m.get('variant'), variant))
    C = ctx if ctx is not None else make_case(case, root)
    prob, fields, u0, t0 = C['prob'], C['fields'], C['u0'], C['t0']
    R = C['plan']['rungs'][int(rung)]
    Nt, n_dt = int(R['Nt']), int(R['n_dt'])
    dt = float(R['dt'])
    T = t0 + Nt * dt
    T_end = t0 + float(C['plan']['T_end'])
    probe = bool(_SMK.get('probe'))                      # CPU smoke probe: every step, scalars only, no targets
    per_run = int(_SMK.get('per_run', PER_RUN))          # CPU smoke only: fewer drawn records (recorded in meta)
    if probe:
        n_dt = 1
    rec = Recorder(os.path.join(d, 'spool'), fields.g, rule, probe=probe)
    sch = scheme(prob, fields, net, rec, rule)
    from integrators.scheme import march3 as M3
    Sbox = [None]
    istep = [0]
    max_wall = float(_SMK.get('max_wall_s', 0) or 0)
    t1 = time.time()

    def on_start(S, recs):
        rec.confirm_start(S)
        Sbox[0] = S

    def on_step(S, srec, u_prev):
        formula_ok = srec.get('kind') == 'three_step'
        rec.confirm(Sbox[0], S, formula_ok, istep[0] % n_dt == 0, dt)
        istep[0] += 1
        Sbox[0] = S
        if max_wall and time.time() - t1 > max_wall:     # CPU smoke only: stop cleanly at the wall budget
            raise _WallStop()

    err = ''
    truncated = None
    res = {'records': []}
    try:
        res = M3.march(sch, u0, t0, dt, T, start='ramp1d', on_start=on_start, on_step=on_step)
        ok = res['status'] == 'ok' and bool(prob.xp.all(prob.xp.isfinite(res['u'])))
        if not ok:
            err = str(res.get('fail_reason') or res['status'])[:200]
    except _WallStop:
        ok, truncated = True, float(Sbox[0]['t'])
    except Exception as e:                               # noqa: BLE001  (1-D data.py:89-90: any exception fails the run)
        ok, err = False, ('%s: %s' % (type(e).__name__, e))[:200]
    wall_run = time.time() - t1
    counters = dict(sch.cnt.d)                           # the run's counters, before the target solves
    rng = np.random.default_rng()
    rng.bit_generator.state = ch['state']
    state_before = ch['state']
    sel = []
    stats = dict(drawn=0, with_target=0, no_root=0, no_root_accepted=0, no_root_divergent=0, divergent=0, rejected=0,
                 substep=0, placeholder=0, newton_missing=0, per_third=[0] * N_THIRDS,
                 candidates_per_third=[0] * N_THIRDS, nk_its=[], vs_accepted_max=0.0)
    t2 = time.time()
    for t in rec.t_all:
        stats['candidates_per_third'][third_of(t, t0, T_end)] += 1
    if ok and rec.k_all and not probe:
        idx = draw_thirds(rng, rec.k_all, rec.t_all, t0, T_end, per_run=per_run)
        pos2f = dict(rec.files)
        cache = {}
        os.makedirs(os.path.join(d, 'ctx'), exist_ok=True)
        xp = sch.p.xp
        for j, i in enumerate(idx):
            src = pos2f[int(i)]
            r = read_row(src)
            cf = os.path.join(rec.d, r['ctx_file'])
            c = load_ctx(cf)
            if KEEP_CONTEXT and not os.path.exists(os.path.join(d, 'ctx', r['ctx_file'])):
                _savez(os.path.join(d, 'ctx', r['ctx_file']), **{k: v for k, v in c.items() if k not in CTX_DERIVED})
            if rule == 'tight' and r['kind'] == 'three' and r['accepted'] and not r['step_fallback']:
                ust, info = c['u_next'], dict(converged=True, start='tight accepted state', its=0)
            else:
                ust, info = ustar_of(sch, c, cache, r['ctx_file'])
            with np.load(src, allow_pickle=False) as z:
                arrs = {k: np.array(z[k]) for k in z.keys()}
            sc = json.loads(str(arrs['_scalars']))
            ax = tuple(range(1, np.ndim(r['dup'])))
            sc.update(sd_field=np.max(np.abs(r['dup']), axis=ax).tolist(),
                      su_field=np.max(np.abs(r['u'] - arrs_un(c)), axis=ax).tolist())
            sc.update(third=third_of(sc['t_step'], t0, T_end), ustar_start=info.get('start'), nk_res=info.get('res'),
                      nk_its=info.get('its'), nk_vs_accepted=info.get('vs_accepted'), has_target=int(ust is not None))
            arrs['un'] = c['u'] if c['kind'] == 'three' else c['u0']
            if ust is not None:
                arrs['ustar'] = np.asarray(ust, dtype=np.float64)
                e = float(sch.p.norm(xp.asarray(r['u']) - xp.asarray(ust)))
                sc.update(e_k=e, q_exact=float(sch.p.norm(xp.asarray(r['u']) + xp.asarray(r['dup']) - xp.asarray(ust)))
                          / max(e, 1e-300))
                xa, nsc = newton_target(sch, c, r)
                arrs.update(xa)
                sc.update(nsc)
                stats['newton_missing'] += int('xN' not in xa)
                stats['with_target'] += 1
                if info.get('its') is not None:
                    stats['nk_its'].append(int(info['its']))
                if info.get('vs_accepted') is not None:
                    va_ = float(info['vs_accepted'])
                    stats['vs_accepted_max'] = va_ if not np.isfinite(va_) else float(np.nanmax([stats['vs_accepted_max'], va_]))
            else:                                            # no root => no target key (L010); counted
                stats['no_root'] += 1
                stats['no_root_accepted'] += int(sc['accepted'])
                stats['no_root_divergent'] += int(sc['divergent'])
                sc['nk_tried'] = info.get('tried')
            arrs['_scalars'] = np.array(json.dumps(sc, default=_jd))
            _savez(os.path.join(d, 'r_%d.npz' % j), **arrs)
            sel.append(int(i))
            stats['drawn'] += 1
            stats['per_third'][sc['third']] += 1
            stats['divergent'] += sc['divergent']
            stats['rejected'] += int(not sc['accepted'])
            stats['substep'] += int(sc['kind'] == 'one')
            stats['placeholder'] += int(sc.get('placeholder', 0))
    _wjson(os.path.join(d, 'candidates.json.gz'), rec.cand, gz=True)
    _wjson(os.path.join(d, 'steps.json.gz'), _strip(res.get('records', [])), gz=True)
    shutil.rmtree(rec.d, ignore_errors=True)
    cand = rec.cand
    meta = dict(label=label, key=key, split=split, case=case, family=C['family'], params=C['params'], rung=R, Nt=Nt, dt=dt,
                n_dt=n_dt, t0=t0, T=T, T_end=T_end, tau=C['plan']['tau'], h_rk3=C['h_rk3'], variant=variant if net_dir
                else None, data_rule=rule, keep_rejected=KEEP_REJECTED, n_stored_steps=rec.n_stored,
                n_skipped_steps=rec.n_skipped, rules={'tight': '1d', 'g7': 'g7'}[rule],
                opts={k: sch.o[k] for k in sorted(sch.o) if k != 'inloop_record'},
                pass_tight=TIGHT if rule == 'tight' else None, finished=bool(ok), fail=err,
                n_rows_total=rec.n_rows_total, n_candidates=len(rec.k_all),
                candidates_by_kind=dict(three_accepted=sum(1 for x in cand if x['kind'] == 'three' and x['accepted']),
                                        three_rejected=sum(1 for x in cand if x['kind'] == 'three' and not x['accepted']),
                                        one_ramp=sum(1 for x in cand if x['kind'] == 'one' and x['sub_kind'] == 'ramp'),
                                        one_fallback=sum(1 for x in cand if x['kind'] == 'one' and
                                                         x['sub_kind'] == 'fallback'),
                                        divergent=sum(x['divergent'] for x in cand)),
                selected_rows=sel, n_selected=len(sel), stats=stats, per_run=per_run, kmax=KMAX, seed=SEED,
                probe=probe, truncated_at=truncated, smoke=_SMK or None,
                chain_state_before=state_before, chain_state_after=rng.bit_generator.state, counters=counters,
                wall=wall_run, wall_targets=time.time() - t2, code_hash=code_hash(), loop_net=net_meta, info=C['info'],
                solve_tol=os.environ.get('S5_SOLVE_TOL'),
                nk=dict(tol=NK_TOL, maxit=NK_MAXIT, gmres_max=NEWTON_GMRES_MAX),
                newton=dict(rtol=NEWTON_RTOL, gmres_max=NEWTON_GMRES_MAX, jacobian=NEWTON_JACOBIAN))
    _wjson(mp, meta)
    ch['done'] = ch['done'] + [key]
    ch['state'] = rng.bit_generator.state
    os.makedirs(sdir(root, split), exist_ok=True)
    _wjson(chain_path(root, split), ch)
    if verbose:
        print('  %s %s [%s]: dt %.4g, %d steps to T %.4g, %d stored (every %d): %d candidates %s, %d drawn (thirds %s), '
              '%d with target, %d no root (%d accepted), %d sub-step fallbacks%s (%.0fs + %.0fs targets)' % (
                  split, key, rule, dt, Nt, T, rec.n_stored, n_dt, len(rec.k_all), meta['candidates_by_kind'], len(sel),
                  stats['per_third'], stats['with_target'], stats['no_root'], stats['no_root_accepted'],
                  int(counters.get('n_subfb', 0)), '' if ok else ' (FAILED: %s)' % err, wall_run, meta['wall_targets']),
              flush=True)
    return meta


def generate(root, split, case, variant='picard', net_dir=None, rule=DEFAULT_RULE):
    """every rung of one case of the split, in the 1-D load order (one case per process: one context per process)"""
    set_variant(variant)
    if rule not in DATA_RULES:
        raise SystemExit('--data-rule %r: one of %s' % (rule, DATA_RULES))
    if split.endswith('_loop') and net_dir is None:
        raise SystemExit('REFUSED: %s needs --net (the trained out-of-loop net of this variant)' % split)
    if not split.endswith('_loop') and net_dir is not None:
        raise SystemExit('REFUSED: --net writes the <split>_loop records; pass --split %s_loop' % split)
    todo = [(c, l, n) for c, l, n in labels(split) if c == case]
    if not todo:
        raise SystemExit('case %s is not in split %s' % (case, split))
    ctx = None
    for c, l, n in todo:
        if ctx is None:
            mp = os.path.join(sdir(root, split), c, l, 'meta.json')
            if not (os.path.exists(mp) and '%s/%s' % (c, l) in chain_load(root, split)['done']):
                ctx = make_case(case, root)
        generate_run(root, split, c, l, n, variant, net_dir, rule, ctx=ctx)


# ------------------------------------------------------------------------------------------------ loaders
def runs(root, split, cases=None):
    """(case, label, dir, meta) in the 1-D order (sorted points, sorted labels; any run with meta)"""
    base = sdir(root, split)
    if not os.path.isdir(base):
        return
    for case in sorted(x for x in os.listdir(base) if os.path.isdir(os.path.join(base, x))):
        if cases and case not in cases:
            continue
        for lab in sorted(os.listdir(os.path.join(base, case))):
            dd = os.path.join(base, case, lab)
            mp = os.path.join(dd, 'meta.json')
            if not os.path.exists(mp):
                continue
            yield case, lab, dd, _rjson(mp)


def iter_passes(splits_csv, root, cases=None, per_run=PER_RUN, kmax=KMAX, seed=SEED):
    """the drawn records of the splits (comma-separated), one dict at a time from disk, in the 1-D order (runs in order,
    rows in sorted index order); the trainer streams them (memory: only its float32 channels are held).  The draw was made
    at generation with (per_run, kmax, seed); a load with other values is refused; one load = one data rule"""
    rules = set()
    for sp in splits_csv.split(','):
        sp = sp.strip()
        for case, lab, dd, m in runs(root, sp, cases) or []:
            if (m.get('per_run'), m.get('kmax'), m.get('seed')) != (per_run, kmax, seed):
                raise ValueError('%s: drawn with per_run/kmax/seed %s, asked %s' % (dd, (m.get('per_run'), m.get('kmax'),
                                                                                         m.get('seed')), (per_run, kmax, seed)))
            rules.add(m.get('data_rule'))
            if len(rules) > 1:
                raise ValueError('records of more than one data rule in one load: %s' % sorted(map(str, rules)))
            for j in range(int(m.get('n_selected', 0))):
                r = read_row(os.path.join(dd, 'r_%d.npz' % j))
                r.update(case=case, label=lab, N=int(np.shape(r['u'])[-1]), split=sp, Nt=m['Nt'], dt=m['dt'],
                         family=m.get('family'), data_rule=m.get('data_rule'))
                yield r


def load_passes(splits_csv, root, cases=None, per_run=PER_RUN, kmax=KMAX, seed=SEED):
    """iter_passes as a list (tests, small loads)"""
    return list(iter_passes(splits_csv, root, cases, per_run, kmax, seed))


def check(root, split, variant=None, rule=None):
    """the stage gate of one split: every run drawn in order under the job's data rule, every drawn record readable with
    finite arrays, targets only where a root was found, every design point with target records, accepted-attempt records
    with a root, the Newton gates (convergence, d recomputed = recorded dup)"""
    if variant is not None:
        set_variant(variant)
    rep = dict(split=split, record_set=record_set(split), runs=0, finished=0, failed=0, records=0, with_target=0,
               no_root=0, no_root_accepted=0, accepted=0, newton_unconverged=0, newton_unconverged_one=0,
               newton_L_not_at_iterate=0, problems=[])
    per_point = {c: 0 for c, _, _ in labels(split)}
    want = ['%s/%s' % (c, l) for c, l, _ in labels(split)]
    p = chain_path(root, split)
    ch = _rjson(p) if os.path.exists(p) else {'done': []}
    if ch['done'] != want:
        rep['problems'].append('chain %d of %d runs, order %s' % (len(ch['done']), len(want),
                                                                   'ok' if want[:len(ch['done'])] == ch['done'] else 'WRONG'))
    for case, lab, dd, m in runs(root, split) or []:
        rep['runs'] += 1
        rep['finished' if m.get('finished') else 'failed'] += 1
        if rule is not None and m.get('data_rule') != rule:
            rep['problems'].append('%s: data rule %r, the job is %r' % (dd, m.get('data_rule'), rule))
        if split.endswith('_loop') and (m.get('loop_net') or {}).get('variant') != _VAR[0]:
            rep['problems'].append('%s: loop net variant %r' % (dd, (m.get('loop_net') or {}).get('variant')))
        for j in range(int(m.get('n_selected', 0))):
            f = os.path.join(dd, 'r_%d.npz' % j)
            try:
                r = read_row(f)
                bad = [k for k in ARRAYS if r.get(k) is not None and not np.all(np.isfinite(r[k]))]
                rep['records'] += 1
                rep['accepted'] += int(r['accepted'])
                if r.get('has_target'):
                    if 'ustar' not in r:
                        bad.append('has_target but no ustar')
                    rep['with_target'] += 1
                    per_point[case] = per_point.get(case, 0) + 1
                    if float(r.get('newton_L_not_at_iterate', 0.0)) == 1.0:
                        rep['newton_L_not_at_iterate'] += 1
                    elif float(r.get('newton_ok', 0.0)) != 1.0:
                        rep['newton_unconverged' if r.get('kind') == 'three' else 'newton_unconverged_one'] += 1
                    elif not float(r.get('d_recompute_rel', np.inf)) <= D_RECOMPUTE_TOL:
                        bad.append('d recompute %s > %g' % (r.get('d_recompute_rel'), D_RECOMPUTE_TOL))
                else:
                    if any(k in r for k in TARGET_KEYS):
                        bad.append('a target key without a root (L010)')
                    rep['no_root'] += 1
                    rep['no_root_accepted'] += int(r['accepted'])
                if bad:
                    rep['problems'].append('%s: %s' % (f, bad))
            except Exception as e:                       # noqa: BLE001
                rep['problems'].append('%s: %s' % (f, e))
    if rep['runs'] != len(want):
        rep['problems'].append('%d run folders, %d expected' % (rep['runs'], len(want)))
    if rep['with_target'] == 0:
        rep['problems'].append('no record with a target')
    empty = sorted(c for c, n in per_point.items() if n == 0)
    if empty:
        rep['problems'].append('points with no target record: %s' % empty)
    rep['records_per_point'] = per_point
    if rep['accepted'] and rep['no_root_accepted'] > NK_MAX_FAILED_ACCEPTED * rep['accepted']:
        rep['problems'].append('u* (full-Jacobian NK to %g) not found for %d of %d accepted-attempt records (> %g)' % (
            NK_TOL, rep['no_root_accepted'], rep['accepted'], NK_MAX_FAILED_ACCEPTED))
    if rep['with_target'] and (rep['newton_unconverged'] > NEWTON_MAX_UNCONVERGED * rep['with_target']):
        rep['problems'].append('Newton increment not at %g on %d of %d target records (> %g): STOP, no looser tolerance' % (
            NEWTON_RTOL, rep['newton_unconverged'], rep['with_target'], NEWTON_MAX_UNCONVERGED))
    return not rep['problems'], rep


def _field_min(dd, m, key):
    """the per-field minimum over a run's drawn records of a per-field scale (F3: near-zero fields)"""
    v = []
    for j in range(int(m.get('n_selected', 0) or 0)):
        try:
            with np.load(os.path.join(dd, 'r_%d.npz' % j), allow_pickle=False) as z:
                x = json.loads(str(z['_scalars'])).get(key)
            if x is not None:
                v.append(x)
        except Exception:                                # noqa: BLE001
            pass
    return np.min(np.array(v, dtype=float), axis=0).tolist() if v else None


def report(root, split, variant=None):
    """per case x dt: candidates by kind, drawn, with / without target (accepted, divergent), divergent (rho > 1 or
    q_Phi > 1), rejected, sub-steps, per-third candidates and draws, q over time (per third: median q_unc / q_exact)"""
    if variant is not None:
        set_variant(variant)
    rows = []
    for case, lab, dd, m in runs(root, split) or []:
        st = m.get('stats') or {}
        qt, qd, nrej, ndiv = [[], [], []], [[], [], []], [0, 0, 0], [0, 0, 0]
        cp = os.path.join(dd, 'candidates.json.gz')
        if os.path.exists(cp):
            for x in _rjson(cp):
                if x.get('kind') != 'three':
                    continue
                j3 = third_of(x['t_step'], m['t0'], m['T_end'])
                q = x.get('q_unc')
                if q is not None and np.isfinite(q) and int(x.get('k', 0)) > 0:
                    qt[j3].append(q)
                q = x.get('q_D')
                if q is not None and np.isfinite(q) and int(x.get('k', 0)) > 0:
                    qd[j3].append(q)
                nrej[j3] += int(not x.get('accepted'))
                ndiv[j3] += int(x.get('divergent', 0))
        rows.append(dict(case=case, rung=lab, dt=m.get('dt'), Nt=m.get('Nt'), n_dt=m.get('n_dt'), T_end=m.get('T_end'),
                         tau=m.get('tau'), finished=m.get('finished'), candidates=m.get('n_candidates'),
                         candidates_by_kind=m.get('candidates_by_kind'), drawn=m.get('n_selected'),
                         with_target=st.get('with_target'), no_root=st.get('no_root'),
                         no_root_accepted=st.get('no_root_accepted'), no_root_divergent=st.get('no_root_divergent'),
                         divergent_drawn=st.get('divergent'), rejected_drawn=st.get('rejected'),
                         substep_drawn=st.get('substep'), placeholder_drawn=st.get('placeholder'),
                         newton_missing=st.get('newton_missing'), nk_vs_accepted_max=st.get('vs_accepted_max'),
                         candidates_per_third=st.get('candidates_per_third'), drawn_per_third=st.get('per_third'),
                         q_unc_median_per_third=[float(np.median(v)) if v else None for v in qt],
                         q_unc_p90_per_third=[float(np.percentile(v, 90)) if v else None for v in qt],
                         q_D_median_per_third=[float(np.median(v)) if v else None for v in qd],
                         rejected_candidates_per_third=nrej, divergent_candidates_per_third=ndiv,
                         probe=m.get('probe'), truncated_at=m.get('truncated_at'),
                         sd_field_min=_field_min(dd, m, 'sd_field'), su_field_min=_field_min(dd, m, 'su_field'),
                         sub_step_fallbacks=(m.get('counters') or {}).get('n_subfb'), wall=m.get('wall'),
                         wall_targets=m.get('wall_targets')))
    return rows


def fdcheck(root, split, variant=None, rule=DEFAULT_RULE, case=None, n_rec=2):
    """the full-Newton operator on REAL records (spec item 5): for the first n_rec three-step records of the split (from
    their saved ctx), A(v) of rhem3.pass_map_full against the central difference of G(u) = u - Phi_{L(u)}(u) (L re-formed
    at every point) at three FD steps, and the frozen-L operator's error (should be visibly larger)"""
    if variant is not None:
        set_variant(variant)
    out = []
    C = None
    for c, lab, dd, m in runs(root, split) or []:
        if case and c != case:
            continue
        for j in range(int(m.get('n_selected', 0))):
            r = read_row(os.path.join(dd, 'r_%d.npz' % j))
            if r['kind'] != 'three':
                continue
            if C is None or C['_case'] != c:
                C = make_case(c, root)
                C['_case'] = c
                sch = scheme(C['prob'], C['fields'], None, None, rule)
                xp = sch.p.xp
            cx = full_ctx(sch, load_ctx(os.path.join(dd, 'ctx', r['ctx_file'])))
            S = _hist(xp, cx)
            u = xp.asarray(r['u'])
            h = float(cx['h'])
            Phi, d, A = sch.pass_map_full(S, h, u)
            setup, G = sch.hist_ops(S, h)
            v = xp.asarray(np.random.default_rng(1).standard_normal(np.shape(r['u'])))
            nu, nv = float(sch.p.norm(u)), float(sch.p.norm(v))
            Af = np.asarray(A(v))
            Az = np.asarray(A(v, dl=False))
            o = dict(case=c, rung=lab, record=j, t_step=r['t_step'], k=r['k'], accepted=r['accepted'], rows=[])
            for rel_eps in (1e-3, 1e-4, 1e-5):
                eps = rel_eps * (1.0 + nu) / nv
                gp, _ = G(u + eps * v, setup(u + eps * v))
                gm, _ = G(u - eps * v, setup(u - eps * v))
                fd = (np.asarray(gp) - np.asarray(gm)) / (2 * eps)
                den = float(np.max(np.abs(fd)))
                o['rows'].append(dict(eps_rel=rel_eps, full_vs_fd=float(np.max(np.abs(Af - fd)) / den),
                                      frozen_vs_fd=float(np.max(np.abs(Az - fd)) / den)))
            fu = np.array([x['full_vs_fd'] for x in o['rows']])
            fz = np.array([x['frozen_vs_fd'] for x in o['rows']])
            o['ok'] = bool(np.all(np.isfinite(fu)) and np.all(np.isfinite(fz)) and fu.min() <= 1e-6 and fu.min() < 0.1 * fz.min())
            out.append(o)
            if len(out) >= n_rec:
                return dict(records=out, ok=all(x['ok'] for x in out))
    if not out:
        raise SystemExit('fdcheck: no three-step record in %s' % split)
    return dict(records=out, ok=all(x['ok'] for x in out))


def _cli(a):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('generate', 'check', 'labels', 'report', 'fdcheck'))
    ap.add_argument('--split', required=True)
    ap.add_argument('--case')
    ap.add_argument('--root', required=True)
    ap.add_argument('--variant', default='picard', choices=VARIANTS)
    ap.add_argument('--data-rule', choices=DATA_RULES, default=DEFAULT_RULE)
    ap.add_argument('--net')
    ap.add_argument('--report')
    ap.add_argument('--out')
    x = ap.parse_args(a)
    set_variant(x.variant)
    if x.cmd == 'labels':
        print(' '.join(sorted({c for c, _, _ in labels(x.split)})))
        return 0
    if x.cmd == 'generate':
        os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
        generate(x.root, x.split, x.case, x.variant, x.net, x.data_rule)
        return 0
    if x.cmd == 'report':
        rows = report(x.root, x.split, x.variant)
        if x.out:
            _wjson(x.out, rows)
        print(json.dumps(rows, indent=1, default=_jd))
        return 0
    if x.cmd == 'fdcheck':
        out = fdcheck(x.root, x.split, x.variant, x.data_rule, x.case)
        if x.out:
            _wjson(x.out, out)
        print(json.dumps(out, indent=1, default=_jd))
        return 0 if out['ok'] else 2
    ok, rep = check(x.root, x.split, x.variant, x.data_rule)
    print(json.dumps(rep, indent=1, default=_jd))
    if x.report:
        _wjson(x.report, dict(rep, ok=ok))
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
