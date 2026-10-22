"""ml3d/stepslog.py -- THE per-step log of the 3-D runs (plan PLAN_3D_SAVE_TREE.md section 2.1): one JSON line per accepted
step, every step, cheap scalars only.  Shared by the data lane (ml3d/v3/data.py -> <run>/steps_log.jsonl) and the stability
probe (experiments/S5_3d probe -> json/steps_M<M>.jsonl); no JAX at import.

  stats = StepStats(prob, fields, u0, t0, dt)          once per run (conservation totals at t0)
  stats.begin()                                        right after the start (and after a failed step): resets the wall
                                                       clock and drops the start's solve records
  row = stats.row(S, rec, prec, step_index, ...)       after each accepted step (march3 on_step), BEFORE any other work
  stats.write(fh, row)                                 one JSON line (NaN / inf -> null), flushed

COLUMNS (fixed order; a field the caller cannot provide is null):
  t, dt, step_index                    where the step is
  npass, q, q_med, band                passes; the rate the scheme reports for every pass (pass 0 carries no measured ratio);
                                       q_med = the median over passes 1.. (the measured ratios); its 1-D band
                                       ([0,.01) [.01,.1) [.1,.4) [.4,1]); null when the step has fewer than 2 passes
  e_est, e_bound                       the embedded estimate and its bound
  nsubfb, nLrefresh, Lrefresh_at       sub-step fallbacks and L refreshes of the step; (pass k, rate) of every refresh
  n_floor_bad, n_floor_pass_bad        the floor flags of the step's passes (data lane; the caller passes them)
  substep_fallback                     the step was redone as 1-D sub-steps (no records)
  wall_s                               step wall, GPU-synced (block_until_ready on the state), lane work excluded
  n_solves, gmres_its, gmres_its_max, solve_kind, res_true_max
                                       per shifted solve: GMRES iterations (= V-cycles, one per iteration: the preconditioner),
                                       r / c, and the largest true relative residual of the step's solves (Prob3D.solves)
  min_rho, min_p, min_E                admissibility margins over the grid
  acfl                                 acoustic CFL at the step's state: max(|v| + c) dt / min dx
  drift_mass, drift_mom, drift_E       conservation since t0: (sum - sum_0) / |sum_0| for mass and energy; momentum (3) as
                                       (sum - sum_0) / sum_0(rho) (a velocity-like drift: the initial momentum may be 0)
  pred_err                             |u_P - u*| (the scheme norm), when the caller has u_P
  stop_margin                          theta e_prev / bound at the accepting pass (> 1: the stop was loose by that factor)
Cheap logs only (Sanaa 2026-10-22): no reference file is read and no reference error computed; no e_est-vs-true-error, no
residual history, no per-pass |G|."""
import json
import math
import time

import numpy as np

BANDS = ((0.0, 1e-2), (1e-2, 1e-1), (1e-1, 0.4), (0.4, 1.0))           # == ml3d/v3/train.BANDS (the 1-D band table)
COLUMNS = ('t', 'dt', 'step_index', 'npass', 'q', 'q_med', 'band', 'e_est', 'e_bound', 'nsubfb', 'nLrefresh',
           'Lrefresh_at', 'n_floor_bad', 'n_floor_pass_bad', 'substep_fallback', 'wall_s', 'n_solves', 'gmres_its',
           'gmres_its_max', 'solve_kind', 'res_true_max', 'min_rho', 'min_p', 'min_E', 'acfl', 'drift_mass', 'drift_mom',
           'drift_E', 'pred_err', 'stop_margin')


def band_of(q):
    """band index of a rate (None when not finite: a sub-step fallback step has no passes)"""
    if q is None or not np.isfinite(q):
        return None
    for b, (lo, hi) in enumerate(BANDS):
        if lo <= q < hi:
            return b
    return len(BANDS) - 1 if q >= BANDS[-1][1] else 0


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _sync(u):
    try:
        import jax
        jax.block_until_ready(u)
    except Exception:                                     # noqa: BLE001  numpy state
        pass


class StepStats:
    def __init__(self, prob=None, fields=None, u0=None, t0=0.0, dt=None, gamma=None, dx=None, smax=None):
        """prob: Prob3D (norm, take() = the shifted solves since the last call) or None; fields: ml3d.fields3d.Fields
        (gamma, dx, speed) -- or give gamma (float(cx.gas[0])), dx (cx.ops.sc.dx) and smax(u) (s5_run.Case.smax) directly;
        u0: the initial conservative state (5, N, N, N)"""
        self.prob, self.fields, self.dt = prob, fields, dt
        self.gamma = float(gamma) if gamma is not None else (float(fields.g) if fields is not None else None)
        self.dx = [float(x) for x in (dx if dx is not None else (fields.dx if fields is not None else []))] or None
        self.smax = smax if smax is not None else (
            (lambda u: float(np.asarray(fields.speed(u)).max())) if fields is not None else None)
        self.sum0 = self._sums(u0) if u0 is not None else None
        self.t_last = time.perf_counter()

    @staticmethod
    def _sums(u):
        a = np.asarray(u, dtype=np.float64)
        return a.reshape(a.shape[0], -1).sum(axis=1)

    def begin(self):
        if self.prob is not None and hasattr(self.prob, 'take'):
            self.prob.take()
        self.t_last = time.perf_counter()

    def end_of_lane_work(self):
        """call after the caller's own per-step work (writing records): the next step's wall starts here"""
        self.t_last = time.perf_counter()

    def row(self, S, rec, prec=(), step_index=None, uP=None, n_floor_bad=None, n_floor_pass_bad=None, theta=None,
            solves=None):
        """solves: the step's shifted-solve list (prob.take() by the caller); None = take it here from prob.  Keys the
        scheme's step record carries (Lrefresh_at, stop_margin, pred_err with RHEM3(step_diag=True)) are used as they are;
        otherwise they are formed here from prec / uP"""
        u = S['u']
        _sync(u)
        wall = time.perf_counter() - self.t_last
        rec = rec or {}
        qs = [(_f(x) if x is not None else None) for x in (rec.get('rates') or [])]
        fq = [x for x in qs[1:] if x is not None]          # pass 0 has no measured rate (no previous increment)
        q_med = float(np.median(fq)) if fq else None
        lref = rec.get('Lrefresh_at')
        if lref is None:
            lref = [(int(p.get('k', -1)), _f(p.get('rate'))) for p in (prec or []) if p.get('refreshed')]
        lref = [[int(k), _f(r)] for k, r in lref]
        if solves is None:
            solves = self.prob.take() if (self.prob is not None and hasattr(self.prob, 'take')) else []
        its = [int(s.get('vcycles', 0)) for s in solves]
        res = [_f(s.get('rel_true')) for s in solves]
        res = [x for x in res if x is not None]
        out = dict(t=_f(S.get('t', rec.get('t'))), dt=_f(rec.get('dt', self.dt)), step_index=step_index,
                   npass=int(rec.get('npass') or 0), q=qs, q_med=q_med, band=band_of(q_med),
                   e_est=_f(rec.get('e_est')), e_bound=_f(rec.get('e_bound')),
                   nsubfb=int(rec.get('n_subfb', 0) or 0), nLrefresh=int(rec.get('n_Lrefresh', 0) or 0), Lrefresh_at=lref,
                   n_floor_bad=n_floor_bad, n_floor_pass_bad=n_floor_pass_bad,
                   substep_fallback=bool(rec.get('substep_fallback', False)), wall_s=wall,
                   n_solves=len(solves), gmres_its=its, gmres_its_max=max(its) if its else None,
                   solve_kind=''.join(str(s.get('g', '?')) for s in solves), res_true_max=max(res) if res else None)
        out.update(self.state_stats(u))
        if rec.get('pred_err') is not None:
            out['pred_err'] = _f(rec['pred_err'])
        else:
            out['pred_err'] = _f(self.prob.norm(uP - u)) if (uP is not None and self.prob is not None) else None
        if 'stop_margin' in rec:
            out['stop_margin'] = _f(rec['stop_margin'])
        else:
            th = theta if theta is not None else rec.get('theta')
            ep = rec.get('e_prev_used')
            bd = rec.get('pass_bounds') or [p.get('bound') for p in (prec or []) if p.get('bound') is not None]
            out['stop_margin'] = _f(th * ep / bd[-1]) if (th is not None and ep is not None and bd and _f(bd[-1])) else None
        return {k: out.get(k) for k in COLUMNS}

    def state_stats(self, u):
        """admissibility margins, acoustic CFL, conservation drift: 3 minima, 1 maximum, 5 sums over the grid"""
        out = dict(min_rho=None, min_p=None, min_E=None, acfl=None, drift_mass=None, drift_mom=None, drift_E=None)
        a = np.asarray(u, dtype=np.float64)
        if a.ndim != 4 or a.shape[0] != 5:
            return out
        rho, E = a[0], a[4]
        out['min_rho'], out['min_E'] = float(rho.min()), float(E.min())
        if self.gamma is not None:
            v2 = (a[1] ** 2 + a[2] ** 2 + a[3] ** 2) / (rho * rho)
            p = (self.gamma - 1.0) * (E - 0.5 * rho * v2)
            out['min_p'] = float(p.min())
        if self.smax is not None and self.dt is not None and self.dx:
            out['acfl'] = float(self.smax(u)) * float(self.dt) / min(self.dx)
        if self.sum0 is not None:
            s = self._sums(a)
            s0 = self.sum0
            out['drift_mass'] = _f((s[0] - s0[0]) / abs(s0[0])) if s0[0] else None
            out['drift_mom'] = [_f((s[k] - s0[k]) / abs(s0[0])) for k in (1, 2, 3)] if s0[0] else None
            out['drift_E'] = _f((s[4] - s0[4]) / abs(s0[4])) if s0[4] else None
        return out

    @staticmethod
    def write(fh, row):
        fh.write(json.dumps(_clean(row)) + '\n')
        fh.flush()


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    return o
