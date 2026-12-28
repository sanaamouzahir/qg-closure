"""s8_identity.py -- the identity check of the NEW HERM(3,1) required before any production run (Sanaa 28 Dec):
with the switch ON, (1) a run with no fallback is bit-identical to the locked version; (2) a run with fallbacks is identical up to
the first piece that the new test rejects.  Also: the switch OFF is bit-identical to the locked version on every run.
Locked = hermlocked.RHEM3HermLocked built by ml/hermlocked_1d/hl_driver.build_scheme(eq, 'on', piece_tol, budget 19) (the final
job's HERM); new = s8_herm31new.build_scheme(eq, piece_tol, 19, piece_exit). Real 1-D cases of the final job at M = 256, light runs,
one at a time:
  F1_n1 (T_f 1.5, piece tol 1e-7) N = 80                      -- no fallback in the final job
  F3_sindecay_n0 (T_f 5, piece tol 3e-10) N = 240               -- no fallback
  F3_sindecay_n0 N = 160, 60, 20                                -- fallbacks (final job: 44 / 57 / 17 fallbacks; dt u_max^2/kappa0 =
                                                                   2.27 / 6.05 / 18.2, the theory sweep's fallback range is >= 2.4)
Per run, every accepted macro step is logged (t, h, state bytes, n_f, passes, fallbacks) through an instance-level wrapper of
step() (record only).  Identity = equal final state bytes, equal Counters (all FIELDS), equal ledger counts, equal step logs.
With rejections: the first differing step log entry must be the macro step that contains the first rejected piece, and every
earlier entry (state bytes and counters) must be equal.
  python -s s8_identity.py OUT_DIR"""
import os, sys, json, math, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import s8_verify as V

CASES = (('F1_n1', 1.5, False, (80,)), ('F3_sindecay_n0', 5.0, True, (240, 160, 60, 20)))
M = 256


def make_eq(key, T):
    V._pkgpaths(); import hermes_cases as HC
    row = [r for r in HC.PART1 if r[0] == key][0]
    return HC.make_eq(dict(case_id=f'{key}__M{M}', key=key, family=row[2], kw=dict(row[3], M=M, T=T), M=M))


def _wrap(s, log):
    orig = s.step
    def step(t, h):
        u = orig(t, h)
        c = s.c
        log.append((float(t), float(h), None if u is None else np.array(u, copy=True).tobytes(), int(c.nf), int(c.nnewton), int(c.nsubfb),
                    int(c.nstarthalve)))
        return u
    s.step = step


def run(kind, eq, N, piece_tol):
    from HighOrderIntegration.benchmark import protocols as PR
    import hl_driver as D, s8_herm31new as S
    if kind == 'locked': s, fl = D.build_scheme(eq, 'on', piece_tol=piece_tol, budget=19)
    else: s, fl = S.build_scheme(eq, piece_tol=piece_tol, budget=19, piece_exit=(kind == 'new_on'))
    log = []; _wrap(s, log); t0 = time.perf_counter(); fail = ''
    try: u = s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
    except Exception as e: u = None; fail = f'{type(e).__name__}: {str(e)[:120]}'
    return dict(s=s, u=u, log=log, wall=time.perf_counter() - t0, fail=fail, flags=fl)


def _cnt(s):
    from HighOrderIntegration.integrators.base import Counters
    return {k: getattr(s.c, k) for k in Counters.FIELDS}


def compare(a, b):
    """(identical?, first differing step index or None, details)"""
    la, lb = a['log'], b['log']
    first = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), None)
    if first is None and len(la) != len(lb): first = min(len(la), len(lb))
    same_u = (a['u'] is None and b['u'] is None) or (a['u'] is not None and b['u'] is not None and a['u'].tobytes() == b['u'].tobytes())
    same = same_u and first is None and _cnt(a['s']) == _cnt(b['s']) and a['s'].c.led.counts == b['s'].c.led.counts
    return same, first


def check(key, T, ptol, N, eq=None):
    """one identity check (locked vs new switch off vs new switch on) -> row dict with 'verdict' and 'verdict_switch_off'"""
    eq = make_eq(key, T) if eq is None else eq
    L = run('locked', eq, N, ptol); Off = run('new_off', eq, N, ptol); On = run('new_on', eq, N, ptol)
    off_same, off_first = compare(L, Off); on_same, on_first = compare(L, On)
    s = On['s']; nrej = s.n_piece_exit_rejects; ntest = s.n_piece_exit_tests
    first_rej = s.piece_exit_log[0] if s.piece_exit_log else None
    if nrej == 0: verdict = 'PASS (bit-identical)' if on_same else 'FAIL (no rejection, but not identical)'
    else:
        # the first differing logged step must contain the first rejected piece; all earlier steps identical
        i = on_first
        if i is None: verdict = 'FAIL (rejections, yet identical logs: rejection not on the path?)'
        else:
            st = L['log'][i] if i < len(L['log']) else On['log'][i]
            t_m, h_m = st[0], st[1]; tp = first_rej['t0']
            ok = (t_m - 1e-12 <= tp < t_m + h_m + 1e-12) and all(L['log'][j] == On['log'][j] for j in range(i))
            verdict = ('PASS (identical up to the macro step of the first rejected piece)' if ok else
                       f'FAIL (first difference at step {i}, t {t_m}, first rejected piece at t0 {tp})')
    rl = L['s']
    return dict(case=key, M=M, T=T, N=N, dt=T / N, piece_tol=('3e-10' if ptol else '1e-7'),
                locked_fallbacks=int(rl.c.nsubfb), locked_steps=int(rl.c.nsteps), locked_fail=L['fail'],
                switch_off_identical=off_same, switch_on_identical=on_same, first_differing_step=on_first,
                n_steps_logged=len(L['log']), piece_exit_tests=ntest, piece_exit_rejects=nrej,
                first_rejected_piece=first_rej, new_on_fallbacks=int(s.c.nsubfb), new_on_fail=On['fail'],
                new_on_halvings=int(s.c.nstarthalve), locked_halvings=int(rl.c.nstarthalve),
                max_depth_fallback_locked=getattr(rl, 'max_depth_fallback', None),
                max_depth_fallback_new=getattr(s, 'max_depth_fallback', None),
                wall_locked_s=L['wall'], wall_new_on_s=On['wall'],
                final_state_rel_diff_on_vs_locked=(float(np.linalg.norm(On['u'] - L['u']) / np.linalg.norm(L['u']))
                                                   if (On['u'] is not None and L['u'] is not None) else None),
                verdict=verdict, verdict_switch_off=('PASS (bit-identical)' if off_same else 'FAIL'))


def main(out):
    os.makedirs(out, exist_ok=True); rows = []
    for key, T, ptol, Ns in CASES:
        eq = make_eq(key, T)
        for N in Ns:
            row = check(key, T, ptol, N, eq=eq)
            rows.append(row); print(json.dumps(row, default=str), flush=True)
    with open(os.path.join(out, 'identity_herm31new.json'), 'w') as fh: json.dump(rows, fh, indent=1, default=str)
    return rows


if __name__ == '__main__':
    main(sys.argv[1])
