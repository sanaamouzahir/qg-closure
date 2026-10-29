#!/usr/bin/env python3
"""steps_table.py -- per (split, case, rung) table of Job 1's solver behaviour, READ ONLY on the records.

Reads, per run directory <root>/<split>/<case>/<rung>/: meta.json, steps.json.gz, candidates.json.gz.  Never opens an
r_*.npz / s_*.npz record (the drawn records' scalars are the candidates' rows at meta['selected_rows']: the record's
_scalars are written from that same row, data.py generate_run).

Formats (worktree g7pj; the writers are unchanged since Job 1's code 48ad6384):
  steps.json.gz       data.py generate_run: _wjson(steps.json.gz, _strip(res['records'])) -- EVERY step of the run, arrays
                      over 16 elements dropped.  Kinds: 'start_ramp1d' (rhem3 start_ramp1d), 'three_step' (rhem3
                      _step_body: rec['g7']['attempts'][i]['passes'] = one dict per pass, appended BEFORE any test,
                      `ent = {"k": it}; log.append(ent)`, up to PASS_CAP = 60 passes), 'three_step_substep_fallback'
                      (rhem3 _step_1d: NO g7 attempt log; only the LAST attempt's completed passes as attempt_npass /
                      attempt_rates / attempt_du), and run-failure dicts (march3: {"fail": ...}).
  candidates.json.gz  data.py Recorder._row_out: one dict per pass k <= kmax (= 6) of every attempt on STORED steps only
                      (every n_dt-th step), drawn or not.
  meta.json           dt, Nt, n_dt, t0, T, T_end, kmax, selected_rows (positions into the candidates = the drawn r_j), ...

Strict q notation (Sanaa): qphi_k = |d_k| / |d_{k-1}| (uncapped) and q_k = |D_k| / |D_{k-1}|, both SECANTS, k >= 1, from the
stored norms 'd' and 'D' of passes k and k-1 of the same attempt.  The stored loop values (q_phi_uncapped = |d_k| /
|D_{k-1}|, q_D = |D_k| / |D_{k-1}|) are compared with them (consistency column); with no net in the loop (Job 1) D = d.

Run by steps_table.slurm.  --dry-run lists what would be read and writes nothing.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter

import numpy as np

N_THIRDS = 3
KMAX_DEFAULT = 6                     # data.py KMAX (the run's meta['kmax'] is used when present)
PASS_CAP = 60                        # integrators/scheme/rhem3.py PASS_CAP (text only)
BANDS = (('<0.01', 0.0, 0.01), ('0.01-0.1', 0.01, 0.1), ('0.1-0.4', 0.1, 0.4), ('0.4-1', 0.4, 1.0),
         ('>=1', 1.0, math.inf))
BAND_KEYS = [b[0] for b in BANDS] + ['k0', 'no_value']
EXPECT_RUNGS = ('r0', 'r1', 'r2')
FILES = ('meta.json', 'steps.json.gz', 'candidates.json.gz')


class NoFinite(ValueError):
    """a reduction over a population with no finite entry (L016: never a silent NaN)"""


# ------------------------------------------------------------------------------------------------ small helpers
def rjson(p):
    if p.endswith('.gz'):
        with gzip.open(p, 'rt') as fh:
            return json.load(fh)
    with open(p) as fh:
        return json.load(fh)


def third_of(t, t0, T):
    """ml3d/g7/data.py third_of, verbatim (the test asserts equality with the real function)"""
    return min(N_THIRDS - 1, max(0, int(N_THIRDS * (float(t) - t0) / max(T - t0, 1e-300))))


def fnum(x):
    """a stored number as float, or None (absent / non-numeric); NaN stays NaN"""
    if x is None or isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x)


def ratio(a, b):
    """a / b for stored norms; NaN when either is absent / non-finite or b <= 0 (counted 'no_value' downstream)"""
    a, b = fnum(a), fnum(b)
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)) or not (b > 0.0):
        return math.nan
    return a / b


def finite_arr(vals):
    a = np.asarray([v for v in vals if v is not None], dtype=np.float64)
    return a[np.isfinite(a)]


def fstats(vals):
    """min / median / p90 / max / fractions over the FINITE entries; raises NoFinite when there are none"""
    vals = list(vals)
    a = finite_arr(vals)
    if a.size == 0:
        raise NoFinite('no finite entry among %d' % len(vals))
    return dict(n=int(a.size), n_nonfinite=int(len(vals) - a.size), min=float(np.min(a)), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)), max=float(np.max(a)), frac_ge1=float(np.mean(a >= 1.0)),
                frac_ge01=float(np.mean(a >= 0.1)))


def stats_or_empty(vals):
    """fstats, or an explicit empty record (n = 0 and the reason) when the population has no finite entry"""
    vals = list(vals)
    try:
        return fstats(vals)
    except NoFinite as e:
        return dict(n=0, n_nonfinite=len(vals), min=None, median=None, p90=None, max=None, frac_ge1=None,
                    frac_ge01=None, empty=str(e))


def band_of(q, k):
    if int(k) == 0:
        return 'k0'
    if q is None or not math.isfinite(q):
        return 'no_value'
    for name, lo, hi in BANDS:
        if lo <= q < hi:
            return name
    return 'no_value'                                    # a negative ratio cannot occur for norms; kept explicit


def bands(pairs):
    c = Counter(band_of(q, k) for q, k in pairs)
    return {b: int(c.get(b, 0)) for b in BAND_KEYS}


def rel_diff(a, b):
    """|a - b| / max(|a|, |b|) for two finite values, else None"""
    a, b = fnum(a), fnum(b)
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return None
    m = max(abs(a), abs(b))
    return 0.0 if m == 0.0 else abs(a - b) / m


def max_finite(vals):
    a = finite_arr(vals)
    return float(np.max(a)) if a.size else None


def norm_reason(s):
    """a fallback reason without its numbers; the innermost reject kind when the message names one"""
    s = str(s or '')
    m = re.search(r'\(([A-Za-z_][A-Za-z0-9_]*) at pass', s)
    if m:
        return m.group(1)
    m = re.search(r'first step: .*\(([A-Za-z_][A-Za-z0-9_]*)\)', s)      # rhem3 _solve_g7 first-step message
    if m:
        return 'first step: ' + m.group(1)
    return re.sub(r'(?<![A-Za-z0-9_])[-+]?\d[\d.eE+-]*', '#', s)[:120]


def hist_int(vals):
    c = Counter(int(v) for v in vals)
    return {str(k): int(c[k]) for k in sorted(c)}


def clean(o):
    """JSON-safe (NaN / inf -> None)"""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return clean(o.item())
    return o


# ------------------------------------------------------------------------------------------------ steps trace
def attempt_passes(passes):
    """per pass k >= 1 of one attempt: (k, qphi strict, q strict, stored q_phi_uncapped, stored q_D, D formed)"""
    out = []
    for j in range(1, len(passes)):
        e, ep = passes[j], passes[j - 1]
        k = int(e.get('k', j))
        qphi = ratio(e.get('d'), ep.get('d'))
        has_D = e.get('D') is not None
        q = ratio(e.get('D'), ep.get('D')) if has_D else math.nan
        out.append(dict(k=k, qphi=qphi, q=q, qphi_st=fnum(e.get('q_phi_uncapped')), q_st=fnum(e.get('q_D')), D=has_D))
    return out


def attempt_divergent(passes, reason):
    """an attempt is divergent iff a finite secant qphi_k or q_k exceeds 1, or a pass norm d / D is non-finite, or it was
    rejected as diverged / rate_nonfinite (the scheme's own non-finite rejections)"""
    if reason in ('diverged', 'rate_nonfinite'):
        return True
    for e in passes:
        for key in ('d', 'D'):
            v = fnum(e.get(key))
            if v is not None and not math.isfinite(v):
                return True
    for p in attempt_passes(passes):
        if (math.isfinite(p['qphi']) and p['qphi'] > 1.0) or (math.isfinite(p['q']) and p['q'] > 1.0):
            return True
    return False


FB_DIVERGENT = ('rate_gt1', 'diverged', 'rate_nonfinite')


def fallback_divergent(reason, qk):
    """the last attempt of a sub-step-fallback step is divergent iff its reason names a divergence (rate > 1, a non-finite
    or blown-up state) or a completed pass q_k > 1 / non-finite.  attempt_rates hold only passes that SURVIVED their rate
    test (rhem3 hist), so the rejecting pass is never there: the reason is the primary test."""
    r = str(reason or '')
    if norm_reason(r) in FB_DIVERGENT or 'non-finite' in r or 'nonfinite' in r or 'blown up' in r:
        return True
    return any((math.isfinite(v) and v > 1.0) or not math.isfinite(v) for v in qk)


def read_steps(steps, t0, T_end, kmax, n_dt):
    """the steps-trace part of one run's table.  Stored steps by the writer's own rule (data.py generate_run on_step:
    rec.confirm(..., istep % n_dt == 0, ...)): the i-th formula step (0-based, ramp excluded) is stored iff i % n_dt == 0;
    n_dt None (no meta) -> stored unknown (counted, the stored-step columns stay empty)"""
    kinds = Counter()
    anom = Counter()
    att_acc_np, att_rej_np = [], []                     # passes per attempt (three_step steps: the full pass log)
    att_per_step = []                                    # attempts per step (formula steps of both kinds)
    reasons = Counter()                                  # rejected attempts of three_step steps
    fb_reasons = Counter()                               # sub-step fallback steps: the last attempt's reason
    n_acc = n_rej = n_div = 0
    n_fb_att = n_fb_att_unlogged = n_fb_div_last = 0
    fb_last_np, fb_last_q, fb_substeps, fb_halvings = [], [], [], []
    ramp_substeps = 0
    q3 = {'qphi': [[] for _ in range(N_THIRDS)], 'q': [[] for _ in range(N_THIRDS)]}
    q3_acc = {'qphi': [], 'q': []}
    q3_rej = {'qphi': [], 'q': []}
    n_q_not_formed = 0
    k_gt = 0
    k_max_seen = None
    att_gt = 0
    formula = []                                         # (t_from, kind, stored) of every formula step, in order
    first_pass_keys = None                               # the keys of the first three_step pass dict (format proof)
    dphi, dq = [], []
    stored_trace_k_le = 0                                # passes k <= kmax of three_step steps that are stored
    stored_trace_gt = []                                 # (qphi, q, k) of passes k > kmax on stored three_step steps
    all_gt = []                                          # same, every three_step step
    steps_three = 0
    for rec in steps:
        if not isinstance(rec, dict):
            kinds['<not a dict>'] += 1
            continue
        kind = rec.get('kind')
        if kind is None:
            kind = 'run_fail_info' if 'fail' in rec else '<no kind>'
        kinds[kind] += 1
        if kind == 'start_ramp1d':
            ramp_substeps += int(rec.get('n_rampsteps', 0) or 0)
            continue
        if kind in ('three_step', 'three_step_substep_fallback'):
            stored = (len(formula) % int(n_dt) == 0) if n_dt else None
            formula.append((float(rec['t_from']), kind, stored))
        if kind == 'three_step':
            steps_three += 1
            g7 = rec.get('g7')
            atts = g7.get('attempts') if isinstance(g7, dict) else None
            if not isinstance(atts, list) or not atts:
                anom['three_step_without_g7_attempt_log'] += 1
                continue
            if first_pass_keys is None and (atts[0].get('passes') or []):
                first_pass_keys = sorted(atts[0]['passes'][0].keys())
            j3 = third_of(rec['t_from'], t0, T_end) if t0 is not None else None
            att_per_step.append(len(atts))
            n_acc_step = 0
            for a in atts:
                passes = a.get('passes') or []
                if not passes:
                    anom['attempt_with_no_pass'] += 1
                last = passes[-1] if passes else {}
                accepted = last.get('reject') is None and last.get('stop') is not None
                for j, e in enumerate(passes):
                    if int(e.get('k', -1)) != j:
                        anom['pass_index_not_consecutive'] += 1
                        break
                kk = [int(e.get('k', j)) for j, e in enumerate(passes)]
                if kk:
                    k_max_seen = max(kk) if k_max_seen is None else max(k_max_seen, max(kk))
                k_gt += sum(1 for k in kk if k > kmax)
                att_gt += int(len(passes) > kmax + 1)
                if stored:
                    stored_trace_k_le += sum(1 for k in kk if k <= kmax)
                pp = attempt_passes(passes)
                reason = None
                if accepted:
                    n_acc += 1
                    n_acc_step += 1
                    att_acc_np.append(len(passes))
                else:
                    n_rej += 1
                    att_rej_np.append(len(passes))
                    reason = a.get('reason') or last.get('reject') or 'exception (no reason logged)'
                    reasons[str(reason)] += 1
                if attempt_divergent(passes, reason):
                    n_div += 1
                for p in pp:
                    n_q_not_formed += int(not p['D'])
                    for key in ('qphi', 'q'):
                        if key == 'q' and not p['D']:       # q_k never formed (rate-rejected pass): counted
                            continue                         # in q_not_formed, never a NaN in the population
                        if j3 is not None:
                            q3[key][j3].append(p[key])
                        (q3_acc if accepted else q3_rej)[key].append(p[key])
                    dphi.append(rel_diff(p['qphi'], p['qphi_st']))
                    dq.append(rel_diff(p['q'], p['q_st']))
                    if p['k'] > kmax:
                        all_gt.append(p)
                        if stored:
                            stored_trace_gt.append(p)
            if n_acc_step != 1:
                anom['three_step_with_%d_accepted_attempts' % n_acc_step] += 1
            continue
        if kind == 'three_step_substep_fallback':
            first = bool(rec.get('attempt_first'))
            n_att = 1 if first else 1 + int(rec.get('n_retry', 0) or 0) + int(rec.get('n_predfb', 0) or 0)
            att_per_step.append(n_att)
            n_fb_att += n_att
            n_fb_att_unlogged += n_att - 1
            n_rej += n_att
            fb_reasons[norm_reason(rec.get('attempt_reason') or rec.get('fallback_reason'))] += 1
            npass = rec.get('attempt_npass')
            if npass is not None:                        # completed passes only (a pass rejected by its rate test is
                fb_last_np.append(int(npass))            # not in this count): never mixed into k_max_seen
            rates = [fnum(r) for r in (rec.get('attempt_rates') or [])]
            qk = [r if r is not None else math.nan for r in rates[1:]]
            fb_last_q += qk
            n_fb_div_last += int(fallback_divergent(rec.get('attempt_reason') or rec.get('fallback_reason'), qk))
            fb_substeps.append(int(rec.get('n_rampsteps', 0) or 0))
            fb_halvings.append(int(rec.get('n_starthalve', 0) or 0))
            continue
    return dict(
        kinds=dict(kinds), anomalies=dict(anom), steps_three=steps_three,
        n_fallback=kinds.get('three_step_substep_fallback', 0), n_ramp=kinds.get('start_ramp1d', 0),
        ramp_substeps=ramp_substeps,
        attempts=dict(total=n_acc + n_rej, accepted=n_acc, rejected=n_rej, divergent_three_step=n_div,
                      fallback_attempts=n_fb_att, fallback_attempts_not_logged=n_fb_att_unlogged,
                      fallback_last_attempt_divergent=n_fb_div_last,
                      per_step_hist=hist_int(att_per_step),
                      per_step_mean=(float(np.mean(att_per_step)) if att_per_step else None),
                      per_step_max=(int(max(att_per_step)) if att_per_step else None)),
        reject_reasons=dict(reasons), fallback_reasons=dict(fb_reasons),
        passes_accepted=stats_or_empty(att_acc_np), passes_rejected=stats_or_empty(att_rej_np),
        passes_hist_accepted=hist_int(att_acc_np), passes_hist_rejected=hist_int(att_rej_np),
        fallback_last_attempt_completed_passes=stats_or_empty(fb_last_np),
        fallback_last_attempt_over_kmax_plus1_passes=int(sum(1 for v in fb_last_np if v > kmax + 1)),
        fallback_last_attempt_q=stats_or_empty(fb_last_q),
        fallback_substeps_total=int(sum(fb_substeps)), fallback_halvings_total=int(sum(fb_halvings)),
        passes_k_gt_kmax=k_gt, attempts_over_kmax_plus1_passes=att_gt, k_max_seen=k_max_seen,
        q_per_third={key: [stats_or_empty(q3[key][j]) for j in range(N_THIRDS)] for key in ('qphi', 'q')},
        q_all={key: stats_or_empty(sum(q3[key], [])) for key in ('qphi', 'q')},
        q_accepted={key: stats_or_empty(q3_acc[key]) for key in ('qphi', 'q')},
        q_rejected={key: stats_or_empty(q3_rej[key]) for key in ('qphi', 'q')},
        q_not_formed=n_q_not_formed,
        consistency=dict(max_rel_qphi_strict_vs_stored=max_finite(dphi), max_rel_q_strict_vs_stored=max_finite(dq),
                         n_compared_qphi=sum(1 for v in dphi if v is not None),
                         n_compared_q=sum(1 for v in dq if v is not None)),
        stored_trace_k_le_kmax=(stored_trace_k_le if n_dt else None),
        bands_k_gt_kmax_stored=(dict(qphi=bands([(p['qphi'], p['k']) for p in stored_trace_gt]),
                                     q=bands([(p['q'], p['k']) for p in stored_trace_gt if p['D']])) if n_dt else None),
        formula_steps=formula, first_pass_keys=first_pass_keys,
        bands_k_gt_kmax_all=dict(qphi=bands([(p['qphi'], p['k']) for p in all_gt]),
                                 q=bands([(p['q'], p['k']) for p in all_gt if p['D']])))


# ------------------------------------------------------------------------------------------------ candidates
def cand_secants(cand):
    """per candidate row i: (qphi strict, q strict, paired) -- k >= 1 rows pair with row i - 1 of the same attempt
    (Recorder writes an attempt's rows contiguously, k = 0, 1, ...); an unpaired k >= 1 row gets NaN (counted)"""
    out = []
    for i, x in enumerate(cand):
        k = int(x.get('k', 0))
        if k == 0:
            out.append((math.nan, math.nan, True))
            continue
        pv = cand[i - 1] if i > 0 else None
        same = pv is not None and all(pv.get(f) == x.get(f) for f in ('kind', 'sub_kind', 't_step', 'attempt',
                                                                       'step_fallback')) and int(pv.get('k', -9)) == k - 1
        if not same:
            out.append((math.nan, math.nan, False))
            continue
        if x.get('kind') == 'three':
            out.append((ratio(x.get('d'), pv.get('d')), ratio(x.get('D'), pv.get('D')) if x.get('D') is not None
                        else math.nan, True))
        else:                                            # one-step rows carry no d / D: their own secant |du_k| / |du_k-1|
            v = fnum(x.get('q_unc'))
            out.append((v if v is not None else math.nan, math.nan, True))
    return out


def read_cands(cand, meta, kmax, t0=None, T_end=None):
    sec = cand_secants(cand)
    three = [i for i, x in enumerate(cand) if x.get('kind') == 'three']
    # q by time third over the candidates (stored steps, k <= kmax, all attempts), split by step_fallback: on a step
    # redone by sub-steps the candidates are the ONLY per-pass record of its formula attempts (main and retry)
    qc = {sf: {'qphi': [[] for _ in range(N_THIRDS)], 'q': [[] for _ in range(N_THIRDS)]} for sf in (0, 1)}
    if t0 is not None:
        for i in three:
            x = cand[i]
            if int(x.get('k', 0)) == 0 or not sec[i][2]:
                continue
            sf, j3 = int(x.get('step_fallback', 0)) and 1, third_of(x['t_step'], t0, T_end)
            qc[sf]['qphi'][j3].append(sec[i][0])
            if x.get('D') is not None:
                qc[sf]['q'][j3].append(sec[i][1])
    q_cand = None if t0 is None else {
        ('formula_steps' if sf == 0 else 'fallback_steps'): {key: [stats_or_empty(qc[sf][key][j]) for j in range(N_THIRDS)]
                                                             for key in ('qphi', 'q')} for sf in (0, 1)}
    one = [i for i, x in enumerate(cand) if x.get('kind') == 'one']
    anom = Counter()
    anom['unpaired_k_ge1_rows'] = sum(1 for i in range(len(cand)) if not sec[i][2])
    anom['rows_k_gt_kmax'] = sum(1 for x in cand if int(x.get('k', 0)) > kmax)
    dphi = [rel_diff(sec[i][0], x.get('q_unc')) for i, x in ((i, cand[i]) for i in three) if int(x.get('k', 0)) > 0]
    dq = [rel_diff(sec[i][1], x.get('q_D')) for i, x in ((i, cand[i]) for i in three) if int(x.get('k', 0)) > 0]
    sel = list((meta or {}).get('selected_rows') or [])
    drawn = []
    for pos in sel:
        if not (isinstance(pos, int) and 0 <= pos < len(cand)):
            anom['selected_row_out_of_range'] += 1
            continue
        if cand[pos].get('pos') is not None and int(cand[pos]['pos']) != pos:
            anom['selected_row_pos_mismatch'] += 1
        drawn.append(pos)
    drawn_three = [i for i in drawn if cand[i].get('kind') == 'three']
    anom['drawn_not_three_step'] = len(drawn) - len(drawn_three)

    def bb(idx, j):
        return bands([(sec[i][j], int(cand[i].get('k', 0))) for i in idx])
    bc = dict(qphi=bb(three, 0), q=bb(three, 1))
    bd = dict(qphi=bb(drawn_three, 0), q=bb(drawn_three, 1))
    left = {key: {b: bc[key][b] - bd[key][b] for b in BAND_KEYS} for key in ('qphi', 'q')}
    t_three = set(float(cand[i]['t_step']) for i in three)
    t_three_formula = set(float(cand[i]['t_step']) for i in three if int(cand[i].get('step_fallback', 0)) == 0)
    n_three_formula_rows = sum(1 for i in three if int(cand[i].get('step_fallback', 0)) == 0)
    return dict(n=len(cand), n_three=len(three), n_one=len(one), n_drawn=len(sel), n_drawn_three=len(drawn_three),
                three_accepted=sum(1 for i in three if int(cand[i].get('accepted', 0))),
                three_rejected=sum(1 for i in three if not int(cand[i].get('accepted', 0))),
                three_step_fallback_rows=sum(1 for i in three if int(cand[i].get('step_fallback', 0))),
                k_max=(max(int(x.get('k', 0)) for x in cand) if cand else None), q_per_third=q_cand,
                bands_candidates=bc, bands_drawn=bd, bands_left_out=left,
                bands_one_step_qphi=bands([(sec[i][0], int(cand[i].get('k', 0))) for i in one]),
                consistency=dict(max_rel_qphi_strict_vs_q_unc=max_finite(dphi), max_rel_q_strict_vs_q_D=max_finite(dq),
                                 n_compared_qphi=sum(1 for v in dphi if v is not None),
                                 n_compared_q=sum(1 for v in dq if v is not None)),
                anomalies={k: int(v) for k, v in anom.items() if v}, stored_t=t_three,
                stored_t_formula=t_three_formula, n_three_formula_rows=n_three_formula_rows)


# ------------------------------------------------------------------------------------------------ one run
def read_run(dd, split, case, rung):
    row = dict(split=split, case=case, rung=rung, dir=dd, status='ok', errors=[])
    have = {f: os.path.isfile(os.path.join(dd, f)) for f in FILES}
    row['files'] = have
    meta = steps = cand = None
    for f in FILES:
        if not have[f]:
            row['errors'].append('missing %s' % f)
            continue
        try:
            obj = rjson(os.path.join(dd, f))
        except Exception as e:                           # noqa: BLE001  (a corrupt file: recorded, never silent)
            row['errors'].append('unreadable %s: %s: %s' % (f, type(e).__name__, str(e)[:160]))
            continue
        if f == 'meta.json':
            meta = obj
        elif f == 'steps.json.gz':
            steps = obj
        else:
            cand = obj
    if steps is not None and not isinstance(steps, list):
        row['errors'].append('steps.json.gz is not a list')
        steps = None
    if cand is not None and not isinstance(cand, list):
        row['errors'].append('candidates.json.gz is not a list')
        cand = None
    m = meta or {}
    row.update(dt=fnum(m.get('dt')), Nt=m.get('Nt'), n_dt=m.get('n_dt'), t0=fnum(m.get('t0')), T=fnum(m.get('T')),
               T_end=fnum(m.get('T_end')), finished=m.get('finished'), fail=m.get('fail'),
               n_stored_steps=m.get('n_stored_steps'), n_skipped_steps=m.get('n_skipped_steps'),
               kmax=int(m.get('kmax', KMAX_DEFAULT) if m.get('kmax') is not None else KMAX_DEFAULT),
               n_subfb_counter=(m.get('counters') or {}).get('n_subfb'))
    kmax = row['kmax']
    t0, T_end = row['t0'], row['T_end']
    if t0 is None or T_end is None:
        t0 = T_end = None
        row['errors'].append('no t0 / T_end (meta missing): no per-third split')
    C = read_cands(cand, meta, kmax, t0, T_end) if cand is not None else None
    n_dt = int(row['n_dt']) if row.get('n_dt') else None
    S = read_steps(steps, t0, T_end, kmax, n_dt) if steps is not None else None
    checks = {}
    if S is not None and row['Nt'] is not None:
        n_formula = S['steps_three'] + S['n_fallback']
        checks['formula_steps'] = n_formula
        if row.get('finished') is True:                  # a failed run stops early and counts one more n_subfb than
            checks['formula_steps_plus_3_ramp_levels_eq_Nt'] = bool(n_formula + 3 == int(row['Nt']))   # its records
            if row['n_subfb_counter'] is not None:
                checks['fallback_steps_eq_counter_n_subfb'] = bool(S['n_fallback'] == int(row['n_subfb_counter']))
        if row['n_stored_steps'] is not None and row['n_skipped_steps'] is not None:
            checks['stored_plus_skipped_eq_formula_plus_start'] = bool(
                int(row['n_stored_steps']) + int(row['n_skipped_steps']) == n_formula + 1)
    if S is not None and C is not None and n_dt:
        # stored steps by the WRITER's rule (i % n_dt == 0) vs the steps the candidates show (not circular): every
        # candidate three-step t is a rule-stored formula step, and every rule-stored step has candidate rows
        rule_t = set(t for t, _, st in S['formula_steps'] if st)
        checks['candidate_steps_subset_of_rule_stored'] = bool(C['stored_t'] <= rule_t)
        checks['rule_stored_steps_without_candidate_rows'] = len(rule_t - C['stored_t'])
        # the steps trace and the candidates agree on the rule-stored three_step steps: passes k <= kmax == rows
        checks['stored_three_step_passes_k_le_kmax_trace'] = S['stored_trace_k_le_kmax']
        checks['stored_three_step_rows_candidates'] = C['n_three_formula_rows']
        checks['trace_eq_candidates_on_stored_steps'] = bool(S['stored_trace_k_le_kmax'] == C['n_three_formula_rows'])
    if S is not None:
        S = dict(S, n_formula_rule_stored=(sum(1 for _, _, st in S['formula_steps'] if st) if n_dt else None))
        S.pop('formula_steps')
    row['checks'] = checks
    row['steps'] = S
    if C is not None:
        C = {k: v for k, v in C.items() if k not in ('stored_t', 'stored_t_formula')}
    row['cands'] = C
    if row['errors']:
        row['status'] = 'partial' if (S is not None or C is not None) else 'unread'
    bad = [k for k, v in checks.items() if v is False]
    if bad:
        row['status'] = row['status'] + '+check_mismatch'
        row['check_mismatch'] = bad
    return row


# ------------------------------------------------------------------------------------------------ enumeration
def enumerate_runs(root, splits, expect_rungs):
    runs, missing = [], []
    for sp in splits:
        sd = os.path.join(root, sp)
        if not os.path.isdir(sd):
            missing.append(dict(split=sp, what='split dir missing', path=sd))
            continue
        for case in sorted(x for x in os.listdir(sd) if os.path.isdir(os.path.join(sd, x)) and not x.startswith('_')):
            cd = os.path.join(sd, case)
            rungs = sorted(x for x in os.listdir(cd) if os.path.isdir(os.path.join(cd, x)))
            for r in expect_rungs:
                if r not in rungs:
                    missing.append(dict(split=sp, case=case, rung=r, what='rung dir missing', path=os.path.join(cd, r)))
            for r in rungs:
                runs.append((sp, case, r, os.path.join(cd, r)))
    return runs, missing


# ------------------------------------------------------------------------------------------------ outputs
def fmt(x, nd=3):
    if x is None:
        return '-'
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            return '-'
        return ('%.' + str(nd) + 'g') % x
    return str(x)


def csv_row(r):
    S, C = r.get('steps') or {}, r.get('cands') or {}
    A = S.get('attempts') or {}
    o = dict(split=r['split'], case=r['case'], rung=r['rung'], dt=r.get('dt'), Nt=r.get('Nt'), n_dt=r.get('n_dt'),
             finished=r.get('finished'), status=r['status'], errors='; '.join(r.get('errors') or []),
             steps_three_step=S.get('steps_three'), steps_substep_fallback=S.get('n_fallback'),
             steps_start_ramp=S.get('n_ramp'), ramp_substeps=S.get('ramp_substeps'),
             fallback_substeps=S.get('fallback_substeps_total'), fallback_halvings=S.get('fallback_halvings_total'),
             attempts_total=A.get('total'), attempts_accepted=A.get('accepted'), attempts_rejected=A.get('rejected'),
             attempts_divergent_three_step=A.get('divergent_three_step'),
             fallback_attempts_not_logged=A.get('fallback_attempts_not_logged'),
             fallback_attempts=A.get('fallback_attempts'),
             fallback_last_attempt_divergent=A.get('fallback_last_attempt_divergent'),
             formula_steps_rule_stored=S.get('n_formula_rule_stored'),
             attempts_per_step_mean=A.get('per_step_mean'), attempts_per_step_max=A.get('per_step_max'),
             attempts_per_step_hist=json.dumps(A.get('per_step_hist')),
             reject_reasons=json.dumps(S.get('reject_reasons')), fallback_reasons=json.dumps(S.get('fallback_reasons')),
             passes_k_gt_kmax=S.get('passes_k_gt_kmax'), k_max_seen_steps=S.get('k_max_seen'),
             k_max_candidates=C.get('k_max'))
    for lab in ('accepted', 'rejected'):
        st = S.get('passes_' + lab) or {}
        for s in ('n', 'min', 'median', 'p90', 'max'):
            o['passes_%s_%s' % (lab, s)] = st.get(s)
    for key in ('qphi', 'q'):
        for j in range(N_THIRDS):
            st = ((S.get('q_per_third') or {}).get(key) or [{}] * N_THIRDS)[j]
            for s in ('n', 'median', 'p90', 'frac_ge1', 'frac_ge01'):
                o['%s_third%d_%s' % (key, j, s)] = st.get(s)
        st = (S.get('q_all') or {}).get(key) or {}
        for s in ('n', 'n_nonfinite', 'median', 'p90', 'max', 'frac_ge1', 'frac_ge01'):
            o['%s_all_%s' % (key, s)] = st.get(s)
    o['q_not_formed_rejected_pass'] = S.get('q_not_formed')
    fl = S.get('fallback_last_attempt_q') or {}
    o['fallback_last_q_n'], o['fallback_last_q_median'], o['fallback_last_q_frac_ge1'] = (
        fl.get('n'), fl.get('median'), fl.get('frac_ge1'))
    fp = S.get('fallback_last_attempt_completed_passes') or {}
    o['fallback_last_completed_passes_median'], o['fallback_last_completed_passes_max'] = fp.get('median'), fp.get('max')
    o['fallback_last_attempts_over_7_completed_passes'] = S.get('fallback_last_attempt_over_kmax_plus1_passes')
    for key in ('qphi', 'q'):
        for what, src in (('cand', 'bands_candidates'), ('drawn', 'bands_drawn'), ('leftout', 'bands_left_out')):
            b = (C.get(src) or {}).get(key) or {}
            for bk in BAND_KEYS:
                o['%s_%s_%s' % (key, what, bk)] = b.get(bk)
    o['n_candidates'], o['n_candidates_three'], o['n_drawn'] = C.get('n'), C.get('n_three'), C.get('n_drawn')
    for grp, gl in (('formula_steps', 'cand3'), ('fallback_steps', 'candfb')):
        for key in ('qphi', 'q'):
            for j in range(N_THIRDS):
                st = (((C.get('q_per_third') or {}).get(grp) or {}).get(key) or [{}] * N_THIRDS)[j]
                for s in ('n', 'median', 'p90', 'frac_ge1'):
                    o['%s_%s_third%d_%s' % (gl, key, j, s)] = st.get(s)
    for key in ('qphi', 'q'):
        b = (S.get('bands_k_gt_kmax_stored') or {}).get(key) or {}
        for bk in BAND_KEYS[:5]:
            o['%s_kgt6_stored_%s' % (key, bk)] = b.get(bk)
    cs, cc = S.get('consistency') or {}, C.get('consistency') or {}
    o['cons_steps_qphi_vs_stored'] = cs.get('max_rel_qphi_strict_vs_stored')
    o['cons_steps_q_vs_stored'] = cs.get('max_rel_q_strict_vs_stored')
    o['cons_cand_qphi_vs_q_unc'] = cc.get('max_rel_qphi_strict_vs_q_unc')
    o['cons_cand_q_vs_q_D'] = cc.get('max_rel_q_strict_vs_q_D')
    o['checks'] = json.dumps(r.get('checks'))
    o['anomalies'] = json.dumps(dict((S.get('anomalies') or {}), **(C.get('anomalies') or {})))
    return o


def pooled(rows):
    """per split: count sums only (footnote; the table above is the result)"""
    out = {}
    for sp in sorted(set(r['split'] for r in rows)):
        P = dict(runs=0, steps_three_step=0, steps_substep_fallback=0, steps_start_ramp=0, attempts_total=0,
                 attempts_rejected=0, passes_k_gt_kmax=0, k_max_seen=-1,
                 bands={key: {w: {b: 0 for b in BAND_KEYS} for w in ('cand', 'drawn', 'leftout', 'kgt6_stored')}
                        for key in ('qphi', 'q')})
        for r in rows:
            if r['split'] != sp:
                continue
            P['runs'] += 1
            S, C = r.get('steps') or {}, r.get('cands') or {}
            P['steps_three_step'] += S.get('steps_three') or 0
            P['steps_substep_fallback'] += S.get('n_fallback') or 0
            P['steps_start_ramp'] += S.get('n_ramp') or 0
            P['attempts_total'] += (S.get('attempts') or {}).get('total') or 0
            P['attempts_rejected'] += (S.get('attempts') or {}).get('rejected') or 0
            P['passes_k_gt_kmax'] += S.get('passes_k_gt_kmax') or 0
            if S.get('k_max_seen') is not None:
                P['k_max_seen'] = max(P['k_max_seen'], int(S['k_max_seen']))
            for key in ('qphi', 'q'):
                for w, src, base in (('cand', 'bands_candidates', C), ('drawn', 'bands_drawn', C),
                                     ('leftout', 'bands_left_out', C), ('kgt6_stored', 'bands_k_gt_kmax_stored', S)):
                    b = (base.get(src) or {}).get(key) or {}
                    for bk in BAND_KEYS:
                        P['bands'][key][w][bk] += int(b.get(bk) or 0)
        out[sp] = P
    return out


CODE_NOTE = (
    "From the code (worktree g7pj, unchanged since Job 1's code in these lines): the corrections loop of a formula "
    "attempt (integrators/scheme/rhem3.py, _passes_g7) appends one dict per pass to the attempt's pass list "
    "(`ent = {\"k\": it}; log.append(ent)`) before any test, for up to PASS_CAP = %d passes; the step record keeps "
    "the list (rec[\"g7\"] = {\"attempts\": ...}); data.py generate_run writes every step record to steps.json.gz, "
    "dropping only arrays of more than 16 elements (_strip). The cut k <= kmax = 6 applies only to the candidates and "
    "the drawn records (Recorder._row_out returns early for k > kmax). So passes beyond 6 ARE logged in steps.json.gz "
    "with their d, D and q values for every step whose formula step was accepted (kind three_step). A step redone by "
    "sub-steps (kind three_step_substep_fallback) has no pass list in steps.json.gz: only its LAST attempt's completed "
    "passes, as attempt_npass (count), attempt_du (‖D_k‖) and attempt_rates (q_k, pass 0 = the carried rate), all k up "
    "to the cap; the pass that failed its rate test is not among them (rhem3 _step_1d keeps the attempt's hist, which a "
    "pass enters only after surviving the test). On STORED fallback steps every formula attempt (main and retry, k ≤ 6, "
    "including the rejecting pass) is also in candidates.json.gz with step_fallback = 1 (Table 3b)." % PASS_CAP)


def qcells(qpt):
    """the six 'median / p90 / frac >= 1 / frac >= 0.1 (n)' cells of a {qphi, q: [third stats]} block"""
    cells = []
    for key in ('qphi', 'q'):
        for j in range(N_THIRDS):
            st = ((qpt or {}).get(key) or [{}] * N_THIRDS)[j]
            cells.append('-' if not st.get('n') else '%s / %s / %s / %s (%d)' % (
                fmt(st.get('median')), fmt(st.get('p90')), fmt(st.get('frac_ge1'), 2), fmt(st.get('frac_ge01'), 2),
                st['n']))
    return cells


def write_md(path, rows, missing, P, meta_info):
    L = []
    L.append('# Job 1 solver behaviour per case and step size')
    L.append('')
    L.append('Source: %s (read only). Written %s by steps_table.py (sha256 %s).' % (
        meta_info['root'], meta_info['time'], meta_info['code_sha256'][:16]))
    L.append('Files read per run: meta.json, steps.json.gz, candidates.json.gz. No .npz record was opened; the drawn '
             "records' numbers are their candidate rows (meta selected_rows). The sub-step records (s_*.npz, meta "
             "selected_rows_sub, reporting only, never trained on) are not part of this table.")
    fk = next((r['steps'].get('first_pass_keys') for r in rows if r.get('steps') and r['steps'].get('first_pass_keys')),
              None)
    L.append('Format proof: the keys of the first three-step pass record read: %s.' % (', '.join(fk) if fk else
                                                                                       'none (no three-step step read)'))
    L.append('')
    L.append('## Notation')
    L.append('- qφ_k = ‖d_k‖ / ‖d_{k−1}‖ (uncapped) and q_k = ‖D_k‖ / ‖D_{k−1}‖, both secants, k ≥ 1, computed here from '
             'the stored norms d and D of passes k and k−1 of the same attempt. Pass 0 has no secant.')
    L.append('- Job 1 ran with no net in the loop, so D_k = d_k and qφ_k = q_k on every pass that formed D_k. A pass '
             'rejected by its rate test never forms D_k; it has qφ_k but no q_k.')
    L.append('- Time thirds: third j holds the steps whose start time t_n lies in [t0 + j(T_end − t0)/3, t0 + '
             '(j+1)(T_end − t0)/3), the convention of the data draw.')
    L.append('- Divergent attempt: some finite secant qφ_k or q_k above 1, a non-finite pass norm, or a rejection as '
             'diverged / rate_nonfinite.')
    L.append('- Bands: q < 0.01, 0.01 ≤ q < 0.1, 0.1 ≤ q < 0.4, 0.4 ≤ q < 1, q ≥ 1; "k0" = pass 0; "no value" = no '
             'finite secant.')
    L.append('')
    L.append('## Are passes beyond 6 logged?')
    L.append(CODE_NOTE)
    kmx = [r['steps']['k_max_seen'] for r in rows if r.get('steps') and r['steps'].get('k_max_seen') is not None]
    ngt = sum((r.get('steps') or {}).get('passes_k_gt_kmax') or 0 for r in rows)
    nrun = sum(1 for r in rows if r.get('steps'))
    ncm = [r['cands']['k_max'] for r in rows if r.get('cands') and r['cands'].get('k_max') is not None]
    L.append('')
    L.append('From the data: %d runs had a readable steps trace. The largest pass index seen there is k = %s; '
             '%d passes have k > 6 (column "passes k>6"). The largest k among the candidates is %s.' % (
                 nrun, (max(kmx) if kmx else '-'), ngt, (max(ncm) if ncm else '-')))
    nfb = sum((r.get('steps') or {}).get('fallback_last_attempt_over_kmax_plus1_passes') or 0 for r in rows)
    L.append('On sub-step-fallback steps: %d last attempts completed more than 7 passes (attempt_npass > 7); their q_k '
             'are in attempt_rates.' % nfb)
    L.append('')
    L.append('## Table 1. Steps, attempts, passes (one row per run)')
    L.append('Steps: formula steps accepted as three-step / redone by sub-steps / start ramp records. Attempts on '
             'three-step steps: accepted / rejected / divergent (full pass log). Attempts on sub-step-fallback steps: '
             'all rejected; total / divergent last attempts (from the last attempt\'s reason and rates). Passes per '
             'attempt on three-step steps: median, 90th percentile and max, accepted | rejected; fallback: the last '
             'attempt\'s completed passes, median / max.')
    L.append('')
    L.append('| split | case | rung | dt | Nt | three-step | sub-step fallback | ramp | three-step attempts acc / rej / div '
             '| fallback attempts total / div last | passes acc med / p90 / max | passes rej med / p90 / max | '
             'fallback last completed med / max | passes k>6 | status |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        S = r.get('steps') or {}
        A = S.get('attempts') or {}
        pa, pr = S.get('passes_accepted') or {}, S.get('passes_rejected') or {}
        pf = S.get('fallback_last_attempt_completed_passes') or {}
        rej3 = None if A.get('rejected') is None else A['rejected'] - (A.get('fallback_attempts') or 0)
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s / %s / %s | %s / %s | %s / %s / %s | %s / %s / %s | '
                 '%s / %s | %s | %s |' % (
                     r['split'], r['case'], r['rung'], fmt(r.get('dt'), 4), fmt(r.get('Nt')), fmt(S.get('steps_three')),
                     fmt(S.get('n_fallback')), fmt(S.get('n_ramp')), fmt(A.get('accepted')), fmt(rej3),
                     fmt(A.get('divergent_three_step')), fmt(A.get('fallback_attempts')),
                     fmt(A.get('fallback_last_attempt_divergent')), fmt(pa.get('median')), fmt(pa.get('p90')),
                     fmt(pa.get('max')), fmt(pr.get('median')), fmt(pr.get('p90')), fmt(pr.get('max')),
                     fmt(pf.get('median')), fmt(pf.get('max')), fmt(S.get('passes_k_gt_kmax')), r['status']))
    L.append('')
    L.append('Fallback attempts: only the last attempt of a sub-step-fallback step is in steps.json.gz; the earlier ones '
             'are counted from the step counters as 1 + retries + predictor fallbacks (an upper bound: a setup failure '
             'before the main attempt\'s first pass counts one too many), and as 1 when the step had no lagged '
             'estimate (the first step and every step right after a fallback, rhem3 _step_1d returns e_prev = None).')
    L.append('')
    L.append('## Table 2. Reject reasons (one row per run)')
    L.append('| split | case | rung | rejected attempts on three-step steps (reason: count) | sub-step fallback steps '
             '(last attempt reason: count) |')
    L.append('|---|---|---|---|---|')
    for r in rows:
        S = r.get('steps') or {}
        rr = ', '.join('%s: %d' % kv for kv in sorted((S.get('reject_reasons') or {}).items())) or '-'
        fr = ', '.join('%s: %d' % kv for kv in sorted((S.get('fallback_reasons') or {}).items())) or '-'
        L.append('| %s | %s | %s | %s | %s |' % (r['split'], r['case'], r['rung'], rr, fr))
    L.append('')
    L.append('## Table 3. q per pass by time third (three-step steps, all attempts, all k ≥ 1)')
    L.append('Each cell: median / 90th percentile / fraction ≥ 1 / fraction ≥ 0.1 (n passes). qφ first, then q.')
    L.append('')
    L.append('| split | case | rung | qφ third 1 | qφ third 2 | qφ third 3 | q third 1 | q third 2 | q third 3 |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        L.append('| %s | %s | %s | %s |' % (r['split'], r['case'], r['rung'], ' | '.join(
            qcells((r.get('steps') or {}).get('q_per_third')))))
    L.append('A pass rejected by its rate test has no q_k (never formed); those are counted apart, not in n.')
    L.append('')
    L.append('## Table 3b. q per pass by time third from the candidates (stored steps only, k ≤ 6, k ≥ 1)')
    L.append('First row of each run: stored three-step steps; second row: stored steps redone by sub-steps (their '
             'main and retry attempts, the only per-pass record of them). Same cell format.')
    L.append('')
    L.append('| split | case | rung | steps | qφ third 1 | qφ third 2 | qφ third 3 | q third 1 | q third 2 | q third 3 |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        qc = (r.get('cands') or {}).get('q_per_third') or {}
        for lab, key in (('three-step', 'formula_steps'), ('sub-step fallback', 'fallback_steps')):
            L.append('| %s | %s | %s | %s | %s |' % (r['split'], r['case'], r['rung'], lab, ' | '.join(
                qcells(qc.get(key)))))
    L.append('')
    L.append('## Table 4. Candidates (k ≤ 6, stored steps) vs the drawn records, by band of qφ')
    L.append('Three-step candidates only (the drawn records are three-step only). Each cell: candidates / drawn / '
             'left out.')
    L.append('')
    L.append('| split | case | rung | n_dt | k0 | <0.01 | 0.01-0.1 | 0.1-0.4 | 0.4-1 | ≥1 | no value |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    order = ['k0', '<0.01', '0.01-0.1', '0.1-0.4', '0.4-1', '>=1', 'no_value']
    for key, title in (('qphi', None), ('q', 'q_k')):
        if title:
            L.append('')
            L.append('Same, by band of q_k:')
            L.append('')
            L.append('| split | case | rung | n_dt | k0 | <0.01 | 0.01-0.1 | 0.1-0.4 | 0.4-1 | ≥1 | no value |')
            L.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            C = r.get('cands') or {}
            bc, bd, bl = [((C.get(s) or {}).get(key) or {}) for s in ('bands_candidates', 'bands_drawn',
                                                                      'bands_left_out')]
            L.append('| %s | %s | %s | %s | %s |' % (r['split'], r['case'], r['rung'], fmt(r.get('n_dt')), ' | '.join(
                '%s / %s / %s' % (fmt(bc.get(b)), fmt(bd.get(b)), fmt(bl.get(b))) for b in order)))
    L.append('')
    L.append('## Table 5. Passes beyond 6 on stored three-step steps, by band (never candidates: the k ≤ 6 cut)')
    L.append('| split | case | rung | qφ: <0.01 / 0.01-0.1 / 0.1-0.4 / 0.4-1 / ≥1 | q: same |')
    L.append('|---|---|---|---|---|')
    for r in rows:
        S = r.get('steps') or {}
        b = S.get('bands_k_gt_kmax_stored') or {}
        L.append('| %s | %s | %s | %s | %s |' % (r['split'], r['case'], r['rung'], ' / '.join(
            fmt((b.get('qphi') or {}).get(x)) for x in order[1:6]), ' / '.join(
            fmt((b.get('q') or {}).get(x)) for x in order[1:6])))
    L.append('')
    L.append('## Checks')
    L.append('- formula steps + 3 ramp levels = Nt; stored + skipped steps = formula steps + 1; sub-step fallback '
             'steps = the run counter n_subfb; on stored three-step steps, the trace passes with k ≤ 6 = the '
             'three-step candidate rows of those steps.')
    L.append('- strict secants vs the values the loop stored (max relative difference; with no net they should be '
             'equal up to rounding).')
    bad = [r for r in rows if 'check_mismatch' in r['status'] or r['status'] != 'ok']
    L.append('- runs not fully ok: %d of %d.' % (len(bad), len(rows)))
    for r in bad:
        L.append('  - %s/%s/%s: %s; errors: %s; mismatched: %s' % (r['split'], r['case'], r['rung'], r['status'],
                                                                   '; '.join(r.get('errors') or []) or '-',
                                                                   ', '.join(r.get('check_mismatch') or []) or '-'))
    cmax = [v for r in rows for v in (((r.get('steps') or {}).get('consistency') or {}).get(
        'max_rel_qphi_strict_vs_stored'), ((r.get('steps') or {}).get('consistency') or {}).get(
        'max_rel_q_strict_vs_stored'), ((r.get('cands') or {}).get('consistency') or {}).get(
        'max_rel_qphi_strict_vs_q_unc'), ((r.get('cands') or {}).get('consistency') or {}).get(
        'max_rel_q_strict_vs_q_D'))]
    mc = max_finite(cmax)
    L.append('- largest strict-vs-stored relative difference over all runs: %s.' % fmt(mc))
    anoms = [(r, dict(((r.get('steps') or {}).get('anomalies') or {}), **((r.get('cands') or {}).get('anomalies') or {})))
             for r in rows]
    anoms = [(r, a) for r, a in anoms if a]
    L.append('- runs with format anomalies: %d.' % len(anoms))
    for r, a in anoms:
        L.append('  - %s/%s/%s: %s' % (r['split'], r['case'], r['rung'], json.dumps(a)))
    L.append('- missing directories: %d.' % len(missing))
    for x in missing:
        L.append('  - %s' % json.dumps(x))
    L.append('')
    L.append('## Footnote: per-split sums (counts only; the tables above are the result)')
    for sp, p in P.items():
        L.append('- %s: %d runs; steps three-step %d, sub-step fallback %d, ramp %d; attempts %d (%d rejected); passes '
                 'k>6 %d (largest k %d).' % (sp, p['runs'], p['steps_three_step'], p['steps_substep_fallback'],
                                             p['steps_start_ramp'], p['attempts_total'], p['attempts_rejected'],
                                             p['passes_k_gt_kmax'], p['k_max_seen']))
        for key in ('qphi', 'q'):
            b = p['bands'][key]
            L.append('  - %s bands, candidates / drawn / left out: %s' % (key, ', '.join(
                '%s %d / %d / %d' % (x, b['cand'][x], b['drawn'][x], b['leftout'][x]) for x in order)))
            L.append('  - %s bands of passes k>6 on stored steps: %s' % (key, ', '.join(
                '%s %d' % (x, b['kgt6_stored'][x]) for x in order[1:6])))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')


def sha256_of(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        h.update(fh.read())
    return h.hexdigest()


def inside(child, parent):
    c, p = os.path.realpath(child), os.path.realpath(parent)
    try:
        return os.path.commonpath([c, p]) == p
    except ValueError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True, help='the record set root, e.g. .../records/n2_v3_3d_base')
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--out', required=True, help='output directory (must not be inside the records)')
    ap.add_argument('--records-top', default=None, help='the records tree the output must stay out of (default: '
                    'the parent of --root)')
    ap.add_argument('--expect-rungs', default=','.join(EXPECT_RUNGS))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    splits = [s for s in a.splits.split(',') if s]
    rungs = [s for s in a.expect_rungs.split(',') if s]
    top = a.records_top or os.path.dirname(os.path.abspath(a.root))
    if inside(a.out, top) or inside(a.out, a.root):
        print('== STOP: the output %s lies inside the records tree %s (read only)' % (a.out, top))
        return 2
    if not os.path.isdir(a.root):
        print('== STOP: no records root %s' % a.root)
        return 3
    runs, missing = enumerate_runs(a.root, splits, rungs)
    print('== %d run directories under %s (splits %s); %d expected directories missing' % (
        len(runs), a.root, splits, len(missing)))
    for x in missing:
        print('== MISSING %s' % json.dumps(x))
    if a.dry_run:
        nf = Counter()
        tot = 0
        for sp, case, r, dd in runs:
            parts = []
            for f in FILES:
                p = os.path.join(dd, f)
                if os.path.isfile(p):
                    s = os.path.getsize(p)
                    tot += s
                    parts.append('%s %d B' % (f, s))
                else:
                    nf[f] += 1
                    parts.append('%s MISSING' % f)
            print('== would read %s/%s/%s: %s' % (sp, case, r, ', '.join(parts)))
        print('== dry run: %d runs, %d bytes to read, missing files %s; would write steps_table.csv, '
              'steps_table.json, STEPS_TABLE.md into %s (nothing written)' % (len(runs), tot, dict(nf), a.out))
        return 0
    if os.path.isdir(a.out) and os.listdir(a.out):
        print('== STOP: %s exists and is not empty (never overwritten)' % a.out)
        return 2
    os.makedirs(a.out, exist_ok=True)
    t1 = time.time()
    rows = []
    shown_keys = False
    for sp, case, r, dd in runs:
        try:
            row = read_run(dd, sp, case, r)
        except Exception as e:                           # noqa: BLE001  (one bad run never stops the table; recorded)
            row = dict(split=sp, case=case, rung=r, dir=dd, status='error', errors=['%s: %s' % (type(e).__name__,
                                                                                               str(e)[:200])],
                       steps=None, cands=None, checks={})
        rows.append(row)
        S = row.get('steps') or {}
        print('== %s/%s/%s: %s  three-step %s  fallback %s  passes k>6 %s  k max %s%s' % (
            sp, case, r, row['status'], S.get('steps_three'), S.get('n_fallback'), S.get('passes_k_gt_kmax'),
            S.get('k_max_seen'), ('  errors: ' + '; '.join(row['errors'])) if row.get('errors') else ''), flush=True)
        if S.get('first_pass_keys') and not shown_keys:
            print('== format proof: first three-step pass record keys %s' % S['first_pass_keys'], flush=True)
            shown_keys = True
    P = pooled(rows)
    info = dict(root=os.path.abspath(a.root), splits=splits, time=time.strftime('%Y-%m-%d %H:%M:%S'),
                code=os.path.abspath(__file__), code_sha256=sha256_of(os.path.abspath(__file__)),
                n_runs=len(rows), wall_s=time.time() - t1, kmax_default=KMAX_DEFAULT, pass_cap=PASS_CAP,
                bands=[b[0] for b in BANDS], code_note=CODE_NOTE)
    pc, pj, pm = (os.path.join(a.out, f) for f in ('steps_table.csv', 'steps_table.json', 'STEPS_TABLE.md'))
    crow = [csv_row(r) for r in rows]
    keys = list(crow[0].keys()) if crow else ['split', 'case', 'rung']
    with open(pc, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for o in crow:
            w.writerow({k: ('' if v is None else v) for k, v in clean(o).items()})
    with open(pj, 'w', encoding='utf-8') as fh:
        json.dump(clean(dict(info=info, runs=rows, missing=missing, pooled_footnote=P)), fh, indent=1)
    write_md(pm, rows, missing, P, info)
    nbad = sum(1 for r in rows if r['status'] != 'ok')
    print('== wrote %s' % pc)
    print('== wrote %s' % pj)
    print('== wrote %s' % pm)
    print('== %d runs, %d not fully ok, %d missing directories, %.1f s' % (len(rows), nbad, len(missing),
                                                                         time.time() - t1))
    return 0 if rows else 3


if __name__ == '__main__':
    sys.exit(main())
