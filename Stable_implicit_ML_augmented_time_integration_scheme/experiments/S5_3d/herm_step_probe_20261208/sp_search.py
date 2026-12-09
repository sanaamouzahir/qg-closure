"""The probe's search rule (spec section 4), ONE implementation for every case and dimension.

A case is driven through the steps count N over a fixed span (dt = span / N). The rule's x1.1 / /1.1
moves are taken as N_next = round(N / 1.1) (up) and round(N * 1.1) (down) so every run has an integer
number of steps over the span; the actual dt ratio is recorded per row (declared deviation, <= 4 %).

    run(N) -> dict with at least: status ('ok' / 'failed'), share_fallback, fullpass_mean
              (sp_stats rows, statistics after the 10-step skip)

Rule:
 1. run the starting ladder (callers may run these in parallel, then call decide()).
 2. up: while the run at the largest dt has share_fallback <= 1/2 and status ok, run N = round(N_min / 1.1);
    at most 4 runs up. If the starting largest dt already has > 1/2 falling back (or failed): 0 runs up.
 3. down: only if the smallest dt has mean > 6: run N = round(N_max * 1.1) until mean < 5; at most 3.
 4. window: every dt with mean >= 5 and share_fallback <= 1/2 (and status ok).
 5. ladder: 7 dt evenly spaced (in dt) over [dt_min, dt_max] of the window; a window of one dt -> flagged.
"""
import math

UP_MAX, DOWN_MAX = 4, 3


def _bad(r):
    return r is None or r.get('status') not in ('ok', None) or (r.get('share_fallback') is not None
                                                               and r['share_fallback'] > 0.5)


def next_up(results):
    """results: {N: row}. Returns the next N to run up, or None. Counts runs made by this rule (tag 'up')."""
    n_up = sum(1 for r in results.values() if r.get('_leg') == 'up')
    if n_up >= UP_MAX:
        return None
    Nmin = min(results)
    if _bad(results[Nmin]):
        return None
    N = int(round(Nmin / 1.1))
    if N >= Nmin:
        N = Nmin - 1
    return N if N >= 1 else None


def next_down(results):
    n_dn = sum(1 for r in results.values() if r.get('_leg') == 'down')
    Nmax = max(results)
    r = results[Nmax]
    m = r.get('fullpass_mean')
    if n_dn == 0:
        if m is None or m <= 6:
            return None
    else:
        if m is None or m < 5 or n_dn >= DOWN_MAX:
            return None
    N = int(round(Nmax * 1.1))
    return N if N > Nmax else Nmax + 1


def window(results):
    return sorted(N for N, r in results.items() if r.get('status') in ('ok', None)
                  and r.get('fullpass_mean') is not None and r['fullpass_mean'] >= 5
                  and r.get('share_fallback') is not None and r['share_fallback'] <= 0.5)


def ladder7(win_N, span):
    """7 dt evenly spaced over the window, reported as dt and as the nearest integer N over the span."""
    if not win_N:
        return dict(flag='no window', dt=[], N=[])
    dts = [span / N for N in win_N]
    a, b = min(dts), max(dts)
    if len(win_N) == 1:
        return dict(flag='window is a single dt', dt=[a], N=[win_N[0]])
    dt = [a + (b - a) * i / 6.0 for i in range(7)]
    return dict(flag='', dt=dt, N=[span / x for x in dt], N_int=[int(round(span / x)) for x in dt])


def drive(run, start_N, span, log=print):
    """Sequential driver: start ladder (run is called per N), then up, then down. Returns (results, window, ladder).
    run(N, leg) must return the sp_stats row dict (+status)."""
    res = {}
    for N in sorted(start_N):
        r = run(N, 'start')
        r['_leg'] = 'start'
        res[N] = r
    while True:
        N = next_up(res)
        if N is None or N in res:
            break
        r = run(N, 'up')
        r['_leg'] = 'up'
        res[N] = r
        log('up N=%d fb=%s mean=%s status=%s' % (N, r.get('share_fallback'), r.get('fullpass_mean'), r.get('status')))
    while True:
        N = next_down(res)
        if N is None or N in res:
            break
        r = run(N, 'down')
        r['_leg'] = 'down'
        res[N] = r
        log('down N=%d mean=%s' % (N, r.get('fullpass_mean')))
    w = window(res)
    return res, w, ladder7(w, span)


def _selftest():
    # synthetic monotone case: fallback grows as N shrinks; mean passes grows as N shrinks
    def mk(N):
        return dict(status='ok', share_fallback=max(0.0, min(1.0, (150 - N) / 30.0)), fullpass_mean=1200.0 / N)
    res, w, lad = drive(lambda N, leg: mk(N), [160, 180, 200], 0.816, log=lambda s: None)
    assert min(res) < 160 and all(r['_leg'] in ('start', 'up', 'down') for r in res.values())
    assert sum(r['_leg'] == 'up' for r in res.values()) <= UP_MAX
    assert all(1200.0 / N >= 5 for N in w)
    # down leg: smallest dt mean > 6 at N=180 -> runs down until < 5 or 3 runs
    res2, _, _ = drive(lambda N, leg: dict(status='ok', share_fallback=0.0, fullpass_mean=1500.0 / N), [100, 180],
                       1.0, log=lambda s: None)
    assert sum(r['_leg'] == 'down' for r in res2.values()) == 3
    # start already > 1/2 fallback: no up
    res3, _, _ = drive(lambda N, leg: dict(status='ok', share_fallback=1.0 if N < 130 else 0.0, fullpass_mean=5.5),
                       [123, 150], 0.816, log=lambda s: None)
    assert sum(r['_leg'] == 'up' for r in res3.values()) == 0
    assert len(lad['dt']) == 7
    return 'ok'


if __name__ == '__main__':
    print(_selftest())


# ------------------------------------------------------------------------------------------------------------------
# TRAINING_DATA_SPEC (8 Dec, replaces PROBE_SPEC where they differ), section 3b / 3c rules.
#   3b (present 2-D TG 0.2 / 0.317): from N = 123 go UP by x1.1 until EVERY step falls back, or HERM fails;
#      at most 6 runs. Every probed step joins the ladder (present ladder unchanged).
#   3c (new cases): start from the matched kappa0 T^3 case's ladder; go UP by x1.1 until every step falls back;
#      go DOWN by x1.1 until the mean is about 6 passes (first run with mean <= 6); result 7..10 step sizes.
UP3B_MAX = 6
UP3C_MAX = 8
DOWN3C_MAX = 8


def _fb(r):
    # share falling back after the 10-step skip; when no step is left after the skip (N <= 13 in 1-D),
    # the all-steps share is used (declared)
    v = r.get('share_fallback')
    return r.get('all_share_fallback') if v is None else v


def _mean(r):
    v = r.get('fullpass_mean')
    if v is None and not r.get('n_steps'):
        return r.get('all_fullpass_mean')
    return v


FINE_FB_MAX = 0.5


def fine_end(r):
    """the fine end of a v1 3c / v2 4b ladder: mean passes per full step about 6 (<= 6) on a step where at most half of
    the steps fall back.  Population of the mean: the passes of the accepted full-step attempt, over the counted steps
    ACCEPTED AS FULL STEPS after the 10-step skip (sp_stats fullpass_mean; the all-steps value when none is left); steps
    that fall back are not in it, which is why the mean is not monotone in N where fallback is common.  Fix 8 Dec (job 32324652): a coarse step where most steps fall back has a low full-step mean
    from its few accepted steps (3-D N 123: 70-82 %% fall back, mean 3-5), which ended the downward search at once"""
    m = _mean(r)
    fb = _fb(r)
    return r.get('status') in ('ok', None) and m is not None and m <= 6.0 and fb is not None and fb <= FINE_FB_MAX


def all_fall_back(r):
    return r is None or r.get('status') not in ('ok', None) or (_fb(r) is not None and _fb(r) >= 1.0)


def drive_up_to_full_fallback(run, start_N, span, up_max=UP3B_MAX, log=print, start_results=None):
    """3b: run(N, leg) on the start N (unless given in start_results), then up until every step falls back."""
    res = dict(start_results or {})
    for N in sorted(start_N):
        if N not in res:
            r = run(N, 'start')
            r['_leg'] = 'start'
            res[N] = r
    n = 0
    while n < up_max:
        Nmin = min(res)
        if all_fall_back(res[Nmin]):
            break
        N = int(round(Nmin / 1.1))
        N = min(N, Nmin - 1)
        if N < 1:
            break
        r = run(N, 'up')
        r['_leg'] = 'up'
        res[N] = r
        n += 1
        log('up N=%d fb=%s mean=%s status=%s' % (N, r.get('share_fallback'), r.get('fullpass_mean'), r.get('status')))
    return res


def drive_new_case(run, start_N, span, log=print):
    """3c: start ladder, then up until every step falls back, then down until mean <= 6."""
    res = drive_up_to_full_fallback(run, start_N, span, up_max=UP3C_MAX, log=log)
    n = 0
    while n < DOWN3C_MAX:
        Nmax = max(res)
        if fine_end(res[Nmax]):
            break
        if res[Nmax].get('status') not in ('ok', None):
            break
        N = max(int(round(Nmax * 1.1)), Nmax + 1)
        r = run(N, 'down')
        r['_leg'] = 'down'
        res[N] = r
        n += 1
        log('down N=%d mean=%s fb=%s' % (N, _mean(r), r.get('share_fallback')))
    return res


def ladder_3c(results, span, nmin=7, nmax=10):
    """Proposed ladder: probed N from the first with mean <= ~6 (finest kept) up to the first N where every step
    falls back (coarsest kept). Thinned evenly in dt to at most nmax; fewer than nmin -> flagged (fill-in N
    proposed evenly in dt between probed ones)."""
    Ns = sorted(results)
    ok = [N for N in Ns if results[N].get('status') in ('ok', None)]
    fine = [N for N in ok if fine_end(results[N])]
    N_hi = min(fine) if fine else max(ok)          # finest kept: first (coarsest) N reaching mean <= 6
    full = [N for N in Ns if all_fall_back(results[N])]
    N_lo = max(full) if full else min(Ns)          # coarsest kept: finest N where all steps fall back
    sel = [N for N in Ns if N_lo <= N <= N_hi]
    flag = []
    if not full:
        flag.append('full fallback not reached')
    if not fine:
        flag.append('mean <= 6 not reached')
    if len(sel) > nmax:
        dts = sorted(span / N for N in sel)
        tgt = [dts[0] + (dts[-1] - dts[0]) * i / (nmax - 1) for i in range(nmax)]
        pick = []
        for t in tgt:
            N = min(sel, key=lambda n: abs(span / n - t))
            if N not in pick:
                pick.append(N)
        sel = sorted(pick)
    if len(sel) < nmin:
        flag.append('only %d probed steps in range; fill-in steps proposed' % len(sel))
        dts = [span / N for N in sel]
        if len(dts) >= 2:
            a, b = min(dts), max(dts)
            fill = [int(round(span / (a + (b - a) * i / (nmin - 1)))) for i in range(nmin)]
            sel_fill = sorted(set(fill) - set(sel))
        else:
            sel_fill = []
        return dict(N=sorted(sel), fill_in_N=sel_fill, flag='; '.join(flag))
    return dict(N=sorted(sel), fill_in_N=[], flag='; '.join(flag))


def _selftest_3():
    mk = lambda N, leg: dict(status='ok', share_fallback=max(0.0, min(1.0, (150 - N) / 30.0)), fullpass_mean=1200.0 / N)
    r = drive_up_to_full_fallback(mk, [123], 0.816, log=lambda s: None)
    assert all_fall_back(r[min(r)]) or sum(x['_leg'] == 'up' for x in r.values()) == UP3B_MAX
    r2 = drive_new_case(mk, [130, 150, 170], 0.816, log=lambda s: None)
    assert (r2[max(r2)]['fullpass_mean'] <= 6.0) and all_fall_back(r2[min(r2)])
    lad = ladder_3c(r2, 0.816)
    assert 1 <= len(lad['N']) <= 10
    # 3-D shape: high fallback and a low mean at the coarse start must not end the downward search
    def mk3(N, leg):
        fb = max(0.0, min(1.0, (160 - N) / 40.0))
        return dict(status='ok', share_fallback=fb, fullpass_mean=(3.0 + 0.0 * N) if fb > 0.5 else 1300.0 / N)
    r3 = drive_new_case(mk3, [123], 0.816, log=lambda s: None)
    assert max(r3) > 160 and fine_end(r3[max(r3)]), sorted(r3)
    # empty skipped statistics: the all-steps share decides
    assert all_fall_back(dict(status='ok', share_fallback=None, all_share_fallback=1.0))
    assert not all_fall_back(dict(status='ok', share_fallback=None, all_share_fallback=0.5))
    return 'ok3'


if __name__ == '__main__':
    print(_selftest_3())
