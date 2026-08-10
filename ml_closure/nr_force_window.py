"""nr_force_window.py -- THE window every C_D/C_L summary statistic uses.

This module exists because the rule was written twice and the two copies
disagreed.  `nr_force_extract.py` intersected the LES and SMAG records;
`analysis/force_traces/ft_cdcl.py` intersected all the coarse arms.  The
LES-CNN leg's forces.csv starts one shedding period after the penalised
arms, so the extractor's ratios put an LES-CNN mean over that leg's own
shorter record against a DNS mean over a longer one -- two populations, and
wrong by up to 2.9% (cape LES-CNN/DNS 1.042 against the correct 1.056,
submarine 1.052 against 1.084).  One rule, one implementation, one import.

It is numpy-only ON PURPOSE: the figure module must be able to import it
without pulling in the extractor's solver dependencies.

TWO REQUIREMENTS, both measured rather than assumed.

(1) ONE POPULATION (L001).  The window is the INTERSECTION over EVERY leg
that will carry a number, LES-CNN and DNS included.  A mean over the full
DNS record set against a mean over an arm's rollout window compares two
different populations.

(2) NO RESTART TRANSIENT.  A penalised coarse arm restarts from the FILTERED
TRUTH, whose body region still carries un-damped velocity -- the specg
filter smears wake flow across the obstacle boundary -- so its Brinkman body
integral starts high and relaxes as the penalty and the flow clear the body.
MEASURED at the first recorded sample after the restart-IC frame (which the
extractor already drops at 72-123x the median), LES/DNS is

    5.8x  FPC-const      3.4x  FPC-telS-A       2.1x  FPCape-const
   15.1x  FPSub-3900     3.4x  FPCape-short    16.6x  FPSub-6000

against SETTLED ratios of 1.59, 1.28, 1.29, 1.46, 1.64, 1.61.  The decay is
NOT the penalty timescale: it runs 400-60000 eta (eta ~ 1e-4), i.e.
0.03-0.75 T_shed, so it is the body clearing on an eddy time, not the
penalty relaxing.  The transient is real, it is DRAWN in full, and it is
kept out of the MEANS by a stated rule -- no statistic may include a sample
within 1 T_shed of a penalised arm's restart.  That allowance is the
campaign's own t0_stats figure, the same one the axis limits already use,
and it is applied exactly as the restart-IC frame's exclusion was.

WHAT THE RULE COSTS.  On the four members carrying an LES-CNN leg it costs
1-2 samples per leg and moves no ratio by more than 0.03%, because that
leg's late start had already advanced the window a full shedding period past
the restart.  On the two OOD members, which have no such leg and whose
window therefore began AT the restart, it is what removes the contamination:
cape_short LES/DNS 1.641 -> 1.623, SMAG/DNS 1.610 -> 1.590.

The DNS leg has no equivalent problem inside any window.  It carries an
impulsive-start transient at its OWN t=0 (first sample 1.9e3 to 1.1e5 times
its settled median, decayed to O(1) within 40-160 eta), but that is the fine
run starting from rest and it sits 5-19 shedding periods before the earliest
statistics window: it contributes zero samples to any mean.
"""
import json
from pathlib import Path

import numpy as np

LEG_ORDER = ('DNS', 'LES', 'SMAG', 'LES-CNN')

# The legs that RESTART from the filtered truth with a penalised body, and
# so carry the relaxation transient documented above.
PENALISED_RESTART = ('LES', 'SMAG')

# Settling allowance, in shedding periods, applied to those legs.
SETTLE_PERIODS = 1.0

WINDOW_RULE = (
    'intersection of EVERY leg (LES-CNN and DNS included), then advanced to '
    'at least %g T_shed past each penalised arm restart (LES, SMAG) to clear '
    'the measured body-clearing transient' % SETTLE_PERIODS)


def settle_window(data, t_shed, toks=LEG_ORDER):
    """(t0, t1) of the common statistics window.  See the module docstring.

    `data` maps '<TOK>_t' to that leg's time vector.
    """
    present = [t for t in toks
               if f'{t}_t' in data and len(np.asarray(data[f'{t}_t'])) > 1]
    if not present:
        return -np.inf, np.inf
    w0 = max(float(np.asarray(data[f'{t}_t'])[0]) for t in present)
    w1 = min(float(np.asarray(data[f'{t}_t'])[-1]) for t in present)
    if t_shed:
        for t in PENALISED_RESTART:
            if t in present:
                w0 = max(w0, float(np.asarray(data[f'{t}_t'])[0])
                         + SETTLE_PERIODS * float(t_shed))
    return w0, w1


# ---------------------------------------------------------------------------
# POST-SETTLEMENT WINDOW (Sanaa, 2026-08-10): the same statistics, with the
# wash-out excluded by a criterion MEASURED PER MEMBER instead of the flat
# 1 T_shed allowance above.
#
# It lives HERE, beside the rule it refines, for the reason this module
# exists at all: two consumers, one definition (L009).  `settle_window` is
# untouched -- the published full-record numbers keep the window they were
# computed on -- and `settled_window` returns a window that is never EARLIER
# than it, so the standing exclusion (no statistic within 1 T_shed of a
# penalised restart) survives as a floor rather than being replaced.
#
# THE INSTRUMENT.  Consecutive non-overlapping ONE-SHEDDING-PERIOD block
# means of C_D from a leg's own record start.  One period is the right block
# because it removes the shedding oscillation exactly, and it is the same
# block the jackknife already uses, so the criterion and its error bar are
# on one scale.  The leg's settled asymptote A is the mean of the blocks in
# the second half of its own record.
#
# THE TEST is ONE-SIDED.  A restart from the filtered truth leaves EXTRA
# fluid momentum inside the body, so the wash-out is an over-shoot: measured
# leading-block excess +27% to +39% on the four legs that show one, and no
# leg anywhere shows a leading DEFICIT that then decays.  A two-sided test
# would trim ordinary chaotic wander off the front of every window.
#
# THE TOLERANCE is 10% and it is not a free parameter: the one-period block
# jackknife puts the sampling error of these C_D ratios at 2.3-6.2% (10% on
# FPC-telS-A), so 10% is about twice the error bar on the very numbers the
# window is being cut for.  A tighter tolerance would trim on differences
# this campaign cannot measure.  Only the LEADING UNBROKEN RUN of offending
# blocks is dropped: a block that exceeds the band after the record has once
# come inside it is chaotic wander, not wash-out, and re-cutting there would
# be selecting the window on the statistic.
#
# WHICH LEGS ARE TESTED, and the reason is measured rather than assumed
# (L014).  DNS, LES and SMAG: LES and SMAG restart penalised from the
# filtered truth, and the DNS leg starts impulsively from rest at its own
# t = 0, which matters only for the two OOD members whose arms restart 0.6
# and 1.6 T_shed into the DNS record.  The LES-CNN leg is TESTED BY THE SAME
# RULE and shows no leading excess: its first block sits at 1.00, 0.98, 1.00
# of DNS on the three constant-inflow members carrying it.  On FPC-telS-A its
# first block is high, and that is an INFLOW-SWITCH IMPULSE, not a wash-out --
# the DNS leg spikes to |C_D| ~ 1.4e3 inside the same block.  Those impulses
# are physics of that member and are kept, so LES-CNN is excluded from the
# cut and its verdict is recorded instead of acted on.
SETTLE_TOL = 0.10
WASHOUT_LEGS = ('DNS', 'LES', 'SMAG')

SETTLED_WINDOW_RULE = (
    'the window of settle_window (intersection of every leg, advanced '
    '%g T_shed past each penalised restart), advanced further to the end of '
    'the leading unbroken run of one-T_shed C_D block means exceeding that '
    "leg's own settled asymptote by more than %g%%, over legs %s; one-sided "
    '(the wash-out is an over-shoot); LES-CNN tested and not cut (no leading '
    'excess -- see module docstring)'
    % (SETTLE_PERIODS, 100 * SETTLE_TOL, '/'.join(WASHOUT_LEGS)))


def period_blocks(t, y, t_shed, t_from=None):
    """(start times, block means) of consecutive non-overlapping T_shed blocks.

    A block is kept only if it holds more than 3 samples, so a leg recorded at
    the field cadence cannot contribute a one-sample "mean".
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    x = float(t[0] if t_from is None else t_from)
    starts, means = [], []
    while x + t_shed <= t[-1]:
        m = (t >= x) & (t < x + t_shed)
        if m.sum() > 3:
            starts.append(x)
            means.append(float(y[m].mean()))
        x += t_shed
    return np.asarray(starts, float), np.asarray(means, float)


def leg_washout_end(t, Cd, t_shed, tol=SETTLE_TOL):
    """When this leg's start transient has washed out.  See the block above.

    Returns the settlement TIME plus every number the verdict rests on, so a
    reader can re-derive it: the asymptote, the block scatter, the leading
    block excesses, and how many blocks were dropped.
    """
    t = np.asarray(t, float)
    out = {'tol': tol, 't_start': float(t[0]), 't_settle': float(t[0]),
           'n_blocks_dropped': 0}
    if not t_shed:
        out['why'] = 'no T_shed'
        return out
    starts, mu = period_blocks(t, Cd, t_shed)
    if mu.size < 4:
        out['why'] = 'fewer than 4 whole shedding periods -- not tested'
        return out
    late = mu[mu.size // 2:]
    A = float(late.mean())
    out['A_late'] = A
    out['block_sigma_late'] = float(late.std(ddof=1))
    out['n_blocks'] = int(mu.size)
    if A == 0:
        out['why'] = 'zero asymptote'
        return out
    exc = mu / A - 1.0
    out['lead_block_excess'] = [float(v) for v in exc[:4]]
    n = 0
    while n < exc.size and exc[n] > tol:
        n += 1
    if n >= exc.size // 2:            # never let the test eat the record
        out['why'] = 'leading run reached half the record -- not cut'
        return out
    out['n_blocks_dropped'] = int(n)
    out['t_settle'] = float(starts[0] + n * t_shed)
    return out


def settled_window(data, t_shed, toks=LEG_ORDER, tol=SETTLE_TOL):
    """(t0, t1, detail) of the POST-SETTLEMENT statistics window.

    Never earlier than `settle_window`: the standing 1 T_shed exclusion is a
    floor, and on the members where it already covers the wash-out this
    returns exactly the published window, which is the finding rather than a
    no-op.
    """
    w0, w1 = settle_window(data, t_shed, toks)
    detail = {'from_settle_window': [w0, w1], 'rule': SETTLED_WINDOW_RULE,
              'legs': {}}
    for tok in toks:
        if f'{tok}_t' not in data or f'{tok}_Cd' not in data:
            continue
        d = leg_washout_end(data[f'{tok}_t'], data[f'{tok}_Cd'], t_shed, tol)
        d['cuts_the_window'] = tok in WASHOUT_LEGS
        detail['legs'][tok] = d
        if tok in WASHOUT_LEGS:
            w0 = max(w0, d['t_settle'])
    detail['t_settle'] = w0
    detail['periods_dropped_vs_published'] = (
        (w0 - detail['from_settle_window'][0]) / t_shed) if t_shed else None
    return w0, w1, detail


def leg_stats(t, Cd, Cl, w0, w1):
    """Per-leg record extent, contribution to the window, and the means.

    Reports BOTH extents on purpose: a reader must be able to see that the
    drawn curve spans more than the number does.
    """
    t = np.asarray(t, float)
    m = (t >= w0) & (t <= w1)
    out = {'record_extent': [float(t[0]), float(t[-1])],
           'n_record': int(t.size),
           'n_in_window': int(m.sum()),
           'n_trimmed_to_window': int(t.size - m.sum())}
    if m.sum() < 2:
        out['why_no_stats'] = 'no overlap with window'
        return out
    cd, cl = np.asarray(Cd, float)[m], np.asarray(Cl, float)[m]
    out.update(Cd_mean=float(cd.mean()), Cd_rms_fluct=float(cd.std()),
               Cl_mean=float(cl.mean()), Cl_rms_fluct=float(cl.std()))
    return out


def finalize_window_stats(rec, data, t_shed):
    """Set rec['common_window'] and every leg's window statistics."""
    w0, w1 = settle_window(data, t_shed)
    rec['common_window'] = [w0, w1]
    rec['common_window_periods'] = ((w1 - w0) / t_shed) if t_shed else None
    rec['common_window_rule'] = WINDOW_RULE
    rec['population'] = ('every scalar below is on the COMMON WINDOW '
                         '[%.4f, %.4f] -- see common_window_rule; the legs '
                         'record different spans and each is restricted to '
                         'it' % (w0, w1))
    for tok in rec.get('legs', {}):
        if f'{tok}_Cd' not in data:
            continue
        rec['legs'][tok].update(leg_stats(data[f'{tok}_t'], data[f'{tok}_Cd'],
                                          data[f'{tok}_Cl'], w0, w1))
    return w0, w1


def finalize_ratios(rec):
    """Every C_D ratio, formed ONLY between legs that are the same object -- a
    drag from each arm's own Brinkman.  A blocked leg's ratio is evidence for
    the block and lives on that leg's record with the note attached; it is
    kept OUT of these dicts, where a bare number could be quoted as though
    the two legs measured the same thing (which is precisely how "the coarse
    arm is 128x the DNS" came to be believed).

    Numerator and denominator both come from finalize_window_stats, so every
    ratio is by construction a ratio of two means over the SAME window.
    """
    def _ok(tok, r):
        return ('Cd_mean' in r
                and r.get('same_object_as_penalised_arms', True) is not False)

    legs = rec.get('legs', {})
    if 'Cd_mean' in legs.get('DNS', {}):
        b = legs['DNS']['Cd_mean']
        if b:
            rec['Cd_mean_over_DNS'] = {t: r['Cd_mean'] / b
                                       for t, r in legs.items() if _ok(t, r)}
    if 'Cd_mean' in legs.get('LES', {}):
        b = legs['LES']['Cd_mean']
        if b:
            rec['Cd_mean_over_coarse_houli_LES'] = {
                t: r['Cd_mean'] / b for t, r in legs.items() if _ok(t, r)}
    rec['ratios_excluded'] = {t: r.get('comparability_note')
                              for t, r in legs.items() if not _ok(t, r)}
    return rec


def block_jackknife_ratio_se(data, tok, ref, w0, w1, t_shed):
    """Sampling error of a C_D mean ratio, leaving out one shedding period.

    The traces are chaotic and the windows are 7-25 periods long, so a ratio
    quoted to three digits is quoting noise.  This is what says so.
    """
    if not t_shed or w1 <= w0:
        return None
    nb = int((w1 - w0) // t_shed)
    if nb < 3:
        return None
    vals = []
    for k in range(nb):
        e0, e1 = w0 + k * t_shed, w0 + (k + 1) * t_shed
        mus = []
        for tk in (tok, ref):
            t = np.asarray(data[f'{tk}_t'], float)
            m = (t >= w0) & (t <= w1) & ~((t >= e0) & (t < e1))
            if m.sum() < 2:
                return None
            mus.append(np.asarray(data[f'{tk}_Cd'], float)[m].mean())
        vals.append(mus[0] / mus[1])
    v = np.asarray(vals, float)
    return float(np.sqrt((nb - 1) / nb * np.sum((v - v.mean()) ** 2)))


def refinalize_stage(stage, verbose=True):
    """Recompute the window block of already-staged cdcl_<member>.json.

    The staged .npz holds exactly the arrays the extractor computed its
    scalars from, so this reruns the SAME code path over the SAME data --
    it does not re-derive any coefficient.
    """
    stage = Path(stage)
    changed = {}
    for jp in sorted(stage.glob('cdcl_*.json')):
        rec = json.loads(jp.read_text())
        z = np.load(stage / (jp.stem + '.npz'), allow_pickle=True)
        data = {k: np.asarray(z[k]) for k in z.files}
        before = dict(rec.get('Cd_mean_over_DNS', {}))
        finalize_window_stats(rec, data, rec.get('T_shed'))
        finalize_ratios(rec)
        after = dict(rec.get('Cd_mean_over_DNS', {}))
        w0, w1 = rec['common_window']
        for tok in rec.get('legs', {}):
            if f'{tok}_Cd' in data and tok != 'DNS' and 'DNS_Cd' in data:
                se = block_jackknife_ratio_se(data, tok, 'DNS', w0, w1,
                                              rec.get('T_shed'))
                if se is not None:
                    rec['legs'][tok]['Cd_over_DNS_jackknife_se'] = se
        jp.write_text(json.dumps(rec, indent=1, default=float))
        changed[rec['member']] = {t: (before.get(t), after.get(t))
                                  for t in after}
        if verbose:
            print('%-22s window=[%.4f, %.4f]' % (rec['member'], w0, w1))
            for t, (b, a) in changed[rec['member']].items():
                if t == 'DNS':
                    continue
                d = (100 * (a / b - 1)) if b else float('nan')
                print('    %-8s Cd/DNS %s -> %.4f  (%+.2f%%)'
                      % (t, ('%.4f' % b) if b else '   n/a', a, d))
    return changed


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--refinalize-stage', required=True,
                    help='directory holding cdcl_<member>.{npz,json}')
    refinalize_stage(ap.parse_args().refinalize_stage)
