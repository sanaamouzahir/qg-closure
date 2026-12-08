"""ht1d_diag.py -- DIAGNOSIS of the 1-D HERMES excess error (coordinator order, 7 Dec late).  Additive, laptop-size, record only
for the run being diagnosed (the locked HERM and the HERMES arms are built exactly as ht1d_run builds them).

    python -B ht1d_diag.py --out DIR --case F8_buckley_leverett_T5__M256 --native 4 --arms HERM N2C N2W [--replace]

Per solve of the run (every accepted full step and every fallback piece), at the moment it returns:
  u*       = a tight solve of the SAME step from the SAME start (a private plain-HERM scheme, no corrector):
             full step: the scheme's own corrections() in its data-lane mode (pass_tight 1e-13: Picard with L at the iterate
             until |d| <= 1e-13 (1 + |u|); exit rule off) from the same history / predictor;
             piece: the one-step member's own solve with the piece tolerance 1e-13 from the same piece start state.
  iter_err = |u_exit - u*| (2-norm), the true iteration error left at exit; the stop quantity the scheme read at exit
             (full: bound = F(q) |D_k| vs theta e_ref, |d_k|, |D_k|; piece: min(1, q) |d_k| vs tol nu, where |d_k| is the PLAIN
             residual even when the exit pass applied d_k + c_k); fired on the exit pass; |c| of the exit pass.
  global error e_n = |u_n - u_ref(t_n)| at every accepted macro step (Radau reference, dense output).
--replace: every solve returns u* instead of u_exit (the causal check: the excess error must vanish when the exits are exact).
Consistency: sum of iteration errors (identity propagation) vs |u_N(normal) - u_N(replace)|."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ht1d_cases as HC  # noqa: E402
import ht1d_run as RN  # noqa: E402
import ht1d_scheme as S  # noqa: E402

TIGHT = 1e-13


def private_scheme(eq):
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    from HighOrderIntegration.benchmark import protocols as PR
    p = H.RHEM3HermLocked(eq, flags=dict(H.FLAGS_LOCKED, exit_rule=False, piece_tol=False, budget=19), backend=PR.BACKEND)
    p.opts['pass_tight'] = TIGHT
    p.opts['record_passes'] = []
    p.opts['start_tol'] = TIGHT
    return p


def tight_full(eq, hist, t, h, e_prev, crate_p, dt):
    p = private_scheme(eq)
    p.hist = [(tt, np.array(uu, copy=True)) for tt, uu in hist]
    p.e_prev, p.crate_p, p.dt = e_prev, crate_p, dt
    p.opts['record_passes'] = []
    return p._step_core(t, h)


def tight_piece(eq, u0, t0, h, prev, dt):
    p = private_scheme(eq)
    p.dt = dt
    p._in_fb = True
    for tol in (TIGHT, 1e-12, 1e-11):
        p.opts['start_tol'] = tol
        try:
            return p._one_step_solve(np.array(u0, copy=True), t0, h, prev=prev), 'picard %g' % tol
        except RuntimeError:
            continue
    p.opts['start_solver'], p.opts['newton_tol'] = 'newton', TIGHT     # plain Picard does not contract on this piece: Newton
    try:
        return p._one_step_solve(np.array(u0, copy=True), t0, h, prev=prev), 'newton %g' % TIGHT
    except Exception as e:
        return None, 'FAILED %s: %s' % (type(e).__name__, str(e)[:60])


def diag_run(case, N, arm, replace=False, piece_stop='D'):
    from HighOrderIntegration.benchmark import protocols as PR
    from HighOrderIntegration.benchmark import refcache as RC
    D, _H, R = HC.hl_modules()
    import hermes_core as CO
    eq, refp = CO.case_eq(case)
    sol = eq._cache[RC.KEY(eq)]
    s, flags, fire = S.build_scheme(eq, arm, layout=case['layout'], piece_stop=piece_stop)
    rec = R.HLRecorder('diag').attach(s)
    plog = S.PassLog('diag', arm).attach(s, rec)
    T = float(eq.T); dt = T / int(N)
    solves = []
    sc0, os0 = s._step_core, s._one_step_solve

    def step_core(t, h):
        hist = [(tt, np.array(uu, copy=True)) for tt, uu in s.hist]
        e_prev, crate_p = s.e_prev, s.crate_p
        n0 = len(plog.rows)
        u = sc0(t, h)                       # raises -> the fallback (no record of the rejected attempt here)
        us = tight_full(eq, hist, t, h, e_prev, crate_p, dt)
        rows = [r for r in plog.rows[n0:] if r['level'] == 'full']
        last = rows[-1] if rows else {}
        solves.append(dict(kind='full', t=float(t + h), h=float(h), iter_err=float(np.linalg.norm(u - us)), unorm=float(np.linalg.norm(us)),
                           passes=len(rows), fires=sum(r['fired'] for r in rows), fired_at_exit=int(last.get('fired', 0)),
                           k_exit=last.get('k'), nd_exit=last.get('nd'), nD_exit=last.get('nD'), q_exit=last.get('q'), bound=last.get('bound'),
                           theta_eref=last.get('theta_eref'), nc_exit=last.get('nc'), fire_ks=[(r['k'], r['q_gate']) for r in rows if r['fired']]))
        return us if replace else u

    def one_step_solve(u0, t0, h, prev=None):
        n0 = len(plog.rows)
        u0c = np.array(u0, copy=True)
        u = os0(u0, t0, h, prev=prev)
        if not s._in_fb:
            return u
        us, tol = tight_piece(eq, u0c, t0, h, prev, dt)
        rows = [r for r in plog.rows[n0:] if r['level'] == 'piece']
        last = rows[-1] if rows else {}
        solves.append(dict(kind='piece', t=float(t0 + h), h=float(h), depth=int(round(math.log2(0.5 * dt / float(h)))), iter_err=(float(np.linalg.norm(u - us)) if us is not None else math.nan),
                           unorm=float(np.linalg.norm(u)), tight_tol=tol, passes=len(rows), fires=sum(r['fired'] for r in rows),
                           fired_at_exit=int(last.get('fired', 0)), k_exit=last.get('k'), nd_exit=last.get('nd'), nD_exit=last.get('nD'),
                           q_exit=last.get('q'), nc_exit=last.get('nc'),
                           stop_value=(min(1.0, float(last['q'])) * float(last['nd']) if last else math.nan),
                           fire_ks=[(r['k'], r['q_gate']) for r in rows if r['fired']]))
        return us if (replace and us is not None) else u

    s._step_core, s._one_step_solve = step_core, one_step_solve
    traj = []
    st0 = s.step

    def step(t, h):
        u = st0(t, h)
        if u is not None:
            ref = np.asarray(sol.sol(t + h), float)
            traj.append(dict(t=float(t + h), err=float(np.linalg.norm(u - ref)), refn=float(np.linalg.norm(ref)), fell=0))
        return u
    s.step = step
    t0 = time.time()
    u = s.advance(eq.u0(), dt, T, start=PR.START)
    ref = np.asarray(sol.sol(T), float)
    return dict(arm=arm, replace=replace, N=N, wall=time.time() - t0, err_T=float(np.linalg.norm(u - ref) / np.linalg.norm(ref)),
                uT=u, solves=solves, traj=traj, fallbacks=int(s.c.nsubfb), passes=int(s.c.nnewton))


def summarise(d):
    sv = d['solves']
    full = [x for x in sv if x['kind'] == 'full']; pcs = [x for x in sv if x['kind'] == 'piece']
    ie = lambda L: [x['iter_err'] for x in L if math.isfinite(x['iter_err'])]      # noqa: E731
    fe = [x for x in sv if x['fired_at_exit']]
    nfe = [x for x in sv if not x['fired_at_exit']]
    return dict(arm=d['arm'], replace=d['replace'], err_T=d['err_T'], fallbacks=d['fallbacks'], passes=d['passes'], n_full=len(full),
                n_piece=len(pcs), piece_depths=dict(__import__('collections').Counter(x.get('depth') for x in pcs)),
                tight_how=dict(__import__('collections').Counter(str(x.get('tight_tol')).split(' ')[0] for x in pcs)), fires_full=sum(x['fires'] for x in full), fires_piece=sum(x['fires'] for x in pcs),
                iter_sum_full=sum(ie(full)), iter_sum_piece=sum(ie(pcs)), iter_max=max(ie(sv) or [0.0]),
                exit_fired=len(fe), iter_mean_exit_fired=(float(np.mean(ie(fe))) if ie(fe) else math.nan),
                iter_mean_exit_plain=(float(np.mean(ie(nfe))) if ie(nfe) else math.nan),
                stop_value_mean_exit_fired=(float(np.mean([x['stop_value'] for x in fe if x['kind'] == 'piece'])) if [x for x in fe if x['kind'] == 'piece'] else math.nan),
                nc_mean_exit_fired=(float(np.mean([x['nc_exit'] for x in fe])) if fe else math.nan))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--case', required=True)
    ap.add_argument('--native', type=int, required=True)
    ap.add_argument('--arms', nargs='*', default=['HERM', 'N2C', 'N2W'])
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    os.environ['HOI_REF_DIR'] = os.path.join(a.out, 'references'); os.makedirs(os.environ['HOI_REF_DIR'], exist_ok=True)
    c = {x['case_id']: x for x in HC.all_cases()}[a.case]
    from HighOrderIntegration.benchmark import refcache as RC
    _D, H, _R = HC.hl_modules()
    RC.build(H.make_eq(c))
    N = HC.n_at(c, a.native)
    out = {}
    for arm in a.arms:
        for rep in (False, True):
            d = diag_run(c, N, arm, replace=rep)
            out[(arm, rep)] = d
            sm = summarise(d)
            print('SUMMARY', json.dumps(sm), flush=True)
            with open(os.path.join(a.out, 'diag_%s_%s_%s.json' % (a.case, arm, 'replace' if rep else 'normal')), 'w') as fh:
                json.dump(dict(summary=sm, solves=d['solves'], traj=d['traj']), fh, indent=0, default=float)
        dn, dr = out[(arm, False)], out[(arm, True)]
        ref = np.linalg.norm(dn['uT'])
        print('CONSIST', json.dumps(dict(arm=arm, err_T_normal=dn['err_T'], err_T_replace=dr['err_T'],
                                         diff_normal_vs_replace_rel=float(np.linalg.norm(dn['uT'] - dr['uT']) / ref),
                                         sum_iter_err_rel=sum(x['iter_err'] for x in dn['solves'] if math.isfinite(x['iter_err'])) / ref)), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
