"""ml3d/g7/n2p.py -- NN2 piece data (halves) + arm P (+ arm B if 27703749 skipped it) + coverage, ONE job.
Spec (binding): experiments/S5_3d/spec/NN2_PIECE_DATA_ARMP_spec.md v1 (2 Nov 2026); the plan it implements:
experiments/S5_3d/nn2_retrain_3d/PLAN_better_arms_and_piece_data_20261102.md.  Decisions / deviations:
experiments/S5_3d/nn2_piecedata_3d/LOG.md.  Everything numerical is REUSED (L004 / L009 / L011): the data lane
(data.generate_run with its n2p piece_rule: the recorder, the piece draw, the record-only polish, the failed-piece
Newton root, the audit), the trainer's record filter / target / fit (train.n2_record, train.fit), the retrain's pool
loader, start nets, step-0 assert and validation tables (n2rt.load_pool / arm_net / step0_assert / validate), the halves
costing (n2rt_halves.py on part C's path).

Data (spec 1), in the loop only (66884ca4 in the full-step attempt AND in every piece, gate q > 0.2), halves fallback:
  trainph_loop / valph_loop   the retrain's points and rungs (KH dU0.9333, dU1.067 r3-r5 and TGV V00.325, V00.375 r3-r4
                              train; KH dU0.88 r3-r5 and TGV V00.38 r3-r4 held out): 15 runs, piece records only
  covx_loop                   coverage: the less heat-stiff KH point COV_NEW_POINT at r4 (CFL 1.5); KH CFL 0.98 (r6) on the
                              two KH train points; TGV CFL 0.88 (r5) / 1.41 (r6) on the two TGV train points: 7 runs,
                              three-step records (the retrain's in-loop q-quota draw, Newton targets) + piece records
Piece records (data.PIECE rule below): pieces with P >= 3 passes, passes 1 <= k <= P - 1, <= 2 per piece, <= 36 per run;
targets: converged piece -> record-only polish (plain Picard on its equation until the error estimate drops 100x, cap
40); failed piece -> its Newton root (<= 0.5 GPU-h ledger); audit (held-out runs): a real Newton root on <= 4 polished
pieces per run (<= 20), r <= AUDIT_R on >= AUDIT_SHARE of the audited records, else arm P (and B+P) STOP.
Training (spec 2): P = arm A's pool (27703749: old + new train) + piece + coverage records; B (only if 27703749's gate
skipped it) = A's pool with the 12 extra inputs; BP = B's inputs + P's records.  Warm start 66884ca4, step-0 equality
asserted, the recipe of arm A, early stopping on the old val records only.  Validation = diagnostic (paired vs 66884ca4,
bootstrap over whole attempts, a cell counts with >= 20 records from >= 5 attempts).

  python -B -m ml3d.g7.n2p plan                                              (no jax)
  python -B -m ml3d.g7.n2p cases --split S                                   (no jax)
  python -B -m ml3d.g7.n2p done --split S --case C --root NEW                (no jax; exit 0 = drawn)
  python -B -m ml3d.g7.n2p generate --split S --case C --root NEW --warm DIR (GPU)
  python -B -m ml3d.g7.n2p check --split S --root NEW --report F             (no jax)
  python -B -m ml3d.g7.n2p audit --root NEW --out F.json                     (no jax; exit 3 = STOP arm P)
  python -B -m ml3d.g7.n2p counts --root NEW --out F.json                    (no jax)
  python -B -m ml3d.g7.n2p arms --rt-out RTOUT --audit F.json                (no jax: the arms this job trains)
  python -B -m ml3d.g7.n2p train --old OLD --rt-root RT --rt-out RTOUT --root NEW --models M --warm DIR --out OUT
                                 --audit F.json
  python -B -m ml3d.g7.n2p costarms --models M                               (no jax: the halves arms to cost)"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

SPEC = 'experiments/S5_3d/spec/NN2_PIECE_DATA_ARMP_spec.md v1'
PIECE_RULE = dict(version='n2p_v1_2nov', pmin=3, per_piece=2, per_run=36,
                  polish=dict(drop=1e-2, rate_ok=0.9, rate_fail=0.98, cap=40, abs_tol=1e-12),
                  failed_newton_budget_s=0.5 * 3600.0, audit_pieces=0)
AUDIT_PER_RUN = 4                        # Newton roots on <= 4 polished pieces per held-out run (5 runs: <= 20 pieces)
AUDIT_R, AUDIT_SHARE, AUDIT_MIN = 0.02, 0.9, 10   # pass iff r <= 0.02 on >= 90 % of >= 10 audited records
PASS_GATE = 0.2                          # the net is called iff min(1, gate secant) > 0.2 (rhem3 pass_gate default)
DIAG_MIN_RECORDS, DIAG_MIN_ATTEMPTS = 20, 5
DIAG_KMAX = 3
BOOT_N, BOOT_SEED = 2000, 0
COV_NEW_POINT = 'KH_dU1.2_a0.025_k0.0004668'     # the KH LHS point with the lowest kappa0 near the KHr Mach (dU 1)
COV_CFL = {'KH': (0.98,), 'TGV': (0.88, 1.41)}    # appended after n2rt.CFL_EXT: KH r6 = 0.98; TGV r5 = 0.88, r6 = 1.41
ARMS = ('P', 'B', 'BP')
ARM_WORDS = {'P': "arm A's pool + the halves piece records + the coverage records (inputs, loss and size of arm A)",
             'B': "arm A's pool with the 12 extra inputs (as 27703749's arm B would have been; trained here because "
                  "27703749's gate skipped it)",
             'BP': "arm B's inputs + arm P's records (the piece and coverage records)"}
HALVES_ARM = {'P': 'rtP_halves_subnet', 'B': 'rtB_halves_subnet', 'BP': 'rtBP_halves_subnet'}


def _n2rt():
    from ml3d.g7 import n2rt as N
    return N


def splits():
    N = _n2rt()
    sp = {'trainph': dict(N.SPLITS['trainx']), 'valph': dict(N.SPLITS['valx'])}
    cov = {COV_NEW_POINT: ('r4',)}
    for p in N.TRAIN_POINTS:
        cov[p] = ('r6',) if p.startswith('KH_') else ('r5', 'r6')
    sp['covx'] = cov
    return sp


LOOP_SPLITS = ('trainph_loop', 'valph_loop', 'covx_loop')
PIECE_ONLY = ('trainph', 'valph')


def register():
    """the job's splits and rungs in the data lane's registries (the retrain's own first, then this job's on top)"""
    from ml3d.g7 import data as D
    N = _n2rt()
    D.EXTRA_SPLITS.update(N.SPLITS)
    D.EXTRA_SPLITS.update(splits())
    D.EXTRA_CFL.update({f: tuple(N.CFL_EXT[f]) + tuple(COV_CFL[f]) for f in COV_CFL})
    D.set_variant('picard')
    return D


def say(msg):
    print('[n2p %s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def _wjson(p, obj):
    N = _n2rt()
    N._wjson(p, obj)


def rule_of(split):
    from ml3d.g7 import data as D
    r = json.loads(json.dumps(PIECE_RULE))
    if D.base_split(split) == 'valph':
        r['audit_pieces'] = AUDIT_PER_RUN
    return r


# ------------------------------------------------------------------------------------------------ data
def _seed_chain(D, root, split):
    """an in-loop-only split has no base split to continue the generator from: its chain starts from SEED (written once,
    'from' says so); a split with a chain on disk is never touched"""
    p = D.chain_path(root, split)
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        D._wjson(p, {'done': [], 'state': np.random.default_rng(D.SEED).bit_generator.state,
                     'from': 'n2p: in-loop-only split, no base split; seed %d' % D.SEED})


def generate(split, case, root, warm, want_sha=None):
    """one case of a job split, every rung, in the loop (66884ca4 in the attempt and in every piece, halves)"""
    N = _n2rt()
    want_sha = want_sha or N.WARM_SHA
    if split not in LOOP_SPLITS:
        raise SystemExit('REFUSED: split %s (in-loop splits only: %s)' % (split, ', '.join(LOOP_SPLITS)))
    ok, why = N.verify_warm(warm, want_sha)
    if not ok:
        raise SystemExit('STOP: the loop net %s: %s' % (warm, why))
    D = register()
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
    _seed_chain(D, root, split)
    opts = dict(fallback_schedule='halves', substep_net='on')
    if D.base_split(split) in PIECE_ONLY:
        D.generate(root, split, case, 'picard', warm, 'g7', train_draw='thirds', kmax=N.KMAX_NEW, sub_per_run=0,
                   rec_extras=True, scheme_opts=opts, per_run=0, piece_rule=rule_of(split))
    else:
        D.generate(root, split, case, 'picard', warm, 'g7', train_draw='qquota', kmax=N.KMAX_NEW, sub_per_run=0,
                   rec_extras=True, scheme_opts=opts, piece_rule=rule_of(split))


def case_done(split, case, root):
    D = register()
    ch = D.chain_path(root, split)
    done = set(D._rjson(ch)['done']) if os.path.exists(ch) else set()
    rr = [(c, l) for c, l, _ in D.labels(split) if c == case]
    if not rr:
        raise SystemExit('case %s is not in split %s' % (case, split))
    for c, l in rr:
        mp = os.path.join(D.sdir(root, split), c, l, 'meta.json')
        if not (os.path.exists(mp) and D._rjson(mp).get('finished') is not None and '%s/%s' % (c, l) in done):
            return False
    return True


def iter_piece_records(root, split):
    """the drawn n2p piece records (p_<j>.npz) of a split, labelled as data.iter_passes labels a record"""
    D = register()
    for case, lab, dd, m in D.runs(root, split) or []:
        if m.get('piece_rule') is None:
            raise ValueError('%s: not an n2p piece run (no piece_rule in its meta)' % dd)
        for j in range(int(m.get('n_selected_piece', 0) or 0)):
            r = D.read_row(os.path.join(dd, 'p_%d.npz' % j))
            r.update(case=case, label=lab, N=int(np.shape(r['u'])[-1]), split=split, Nt=m['Nt'], dt=m['dt'],
                     family=m.get('family'), data_rule=m.get('data_rule'), pos=j)
            yield r


def check(split, root, want_sha=None):
    """the stage gate of one job split: every run drawn in order, the n2p piece rule, halves + substep_net 'on' + the
    loop net 66884ca4, norm weights; every piece record an eligible fallback piece pass (<= per_piece per piece, <=
    per_run per run), finite arrays, q_in and D_(k-1) stored, a target key iff a target (polish / newton; L010);
    covx_loop also through the data lane's own check (three-step records, Newton gates) + the retrain's extras"""
    N = _n2rt()
    want_sha = want_sha or N.WARM_SHA
    D = register()
    rep = dict(split=split, runs=0, finished=0, failed=0, records=0, with_target=0, by_target_kind={}, no_target=0,
               no_target_reasons={}, audit_records=0, per_cell={}, problems=[])
    if D.base_split(split) == 'covx':
        ok3, r3 = D.check(root, split, 'picard', 'g7', train_draw='qquota')
        rep['three_step'] = {k: v for k, v in r3.items() if k != 'problems'}
        rep['problems'] += list(r3['problems'])
    else:
        want = ['%s/%s' % (c, l) for c, l, _ in D.labels(split)]
        ch = D._rjson(D.chain_path(root, split)) if os.path.exists(D.chain_path(root, split)) else {'done': []}
        if ch['done'] != want:
            rep['problems'].append('chain %d of %d runs' % (len(ch['done']), len(want)))
    want_rule = rule_of(split)
    n_want = len(D.labels(split))
    for case, lab, dd, m in D.runs(root, split) or []:
        rep['runs'] += 1
        rep['finished' if m.get('finished') else 'failed'] += 1
        if not m.get('finished'):
            rep.setdefault('failed_runs', []).append('%s/%s: %s' % (case, lab, m.get('fail')))
            print('  n2p check %s: RUN FAILED %s/%s (%s) -- recorded, its records are absent' % (
                split, case, lab, m.get('fail')), flush=True)
        so = m.get('scheme_opts') or {}
        if so.get('fallback_schedule') != 'halves' or so.get('substep_net') != 'on':
            rep['problems'].append('%s: scheme options %r' % (dd, so))
        if (m.get('loop_net') or {}).get('weights_sha256') != want_sha:
            rep['problems'].append('%s: loop net %r' % (dd, (m.get('loop_net') or {}).get('weights_sha256')))
        if json.loads(json.dumps(m.get('piece_rule'))) != want_rule:
            rep['problems'].append('%s: piece rule %r' % (dd, m.get('piece_rule')))
        if int(m.get('kmax', -1)) != N.KMAX_NEW or not (m.get('n2rt') or {}).get('rec_extras'):
            rep['problems'].append('%s: kmax %r / record extras %r' % (dd, m.get('kmax'), m.get('n2rt')))
        if not os.path.isfile(os.path.join(dd, 'norm_w.npy')):
            rep['problems'].append('%s: no norm_w.npy' % dd)
        if D.base_split(split) in PIECE_ONLY and int(m.get('n_selected', 0) or 0):
            rep['problems'].append('%s: %d three-step records in a piece-only split' % (dd, m.get('n_selected')))
        if D.base_split(split) == 'covx':                # the retrain's extras on the three-step records
            for j in range(int(m.get('n_selected', 0) or 0)):
                with np.load(os.path.join(dd, 'r_%d.npz' % j), allow_pickle=False) as z:
                    k = int(json.loads(str(z['_scalars']))['k'])
                    if k > 0 and 'D_prev' not in z.files:
                        rep['problems'].append('%s r_%d: k %d without D_prev' % (dd, j, k))
        if int(m.get('n_selected_piece', 0) or 0) > int(want_rule['per_run']):
            rep['problems'].append('%s: %d piece records > %d' % (dd, m['n_selected_piece'], want_rule['per_run']))
    per_piece = {}
    for r in iter_piece_records(root, split):
        f = '%s/%s p_%d' % (r['case'], r['label'], r['pos'])
        rep['records'] += 1
        bad = [k for k in D.ARRAYS if r.get(k) is not None and not np.all(np.isfinite(r[k]))]
        if not D.piece_eligible(r, want_rule):
            bad.append('not an eligible piece pass (kind %r, sub_kind %r, k %r, P %r)' % (
                r.get('kind'), r.get('sub_kind'), r.get('k'), r.get('piece_npass')))
        if r.get('q_in') is None:
            bad.append('no q_in')
        if int(r['k']) > 0 and r.get('D_prev') is None:
            bad.append('no D_prev')
        kk = (r['case'], r['label'], int(r['piece_seq']))
        per_piece[kk] = per_piece.get(kk, 0) + 1
        cell = '%s/%s h/dt=%g' % (r['case'], r['label'], round(float(r['piece_h_over_dt']), 6))
        c = rep['per_cell'].setdefault(cell, dict(records=0, with_target=0, polish=0, newton=0, no_target=0))
        c['records'] += 1
        if r.get('has_target'):
            if 'ustar' not in r or r.get('target_kind') not in ('polish', 'newton'):
                bad.append('has_target without ustar / a target kind (%r)' % r.get('target_kind'))
            rep['with_target'] += 1
            c['with_target'] += 1
            c[r.get('target_kind')] = c.get(r.get('target_kind'), 0) + 1
            rep['by_target_kind'][r.get('target_kind')] = rep['by_target_kind'].get(r.get('target_kind'), 0) + 1
        else:
            if any(k in r for k in D.TARGET_KEYS):
                bad.append('a target key without a target (L010)')
            rep['no_target'] += 1
            c['no_target'] += 1
            why = r.get('no_target_reason') or r.get('polish_reason') or r.get('target_error') or 'unknown'
            why = str(why).split(' ')[0]
            rep['no_target_reasons'][why] = rep['no_target_reasons'].get(why, 0) + 1
        rep['audit_records'] += int(r.get('audit_r') is not None)
        if bad:
            rep['problems'].append('%s: %s' % (f, bad))
    over = [k for k, v in per_piece.items() if v > int(want_rule['per_piece'])]
    if over:
        rep['problems'].append('pieces with > %d records: %s' % (want_rule['per_piece'], over[:3]))
    if rep['runs'] != n_want:
        rep['problems'].append('%d run folders, %d expected' % (rep['runs'], n_want))
    if rep['with_target'] == 0:
        rep['problems'].append('no piece record with a target')
    return not rep['problems'], rep


def audit(root, out=None):
    """the pre-registered independent check of the polish proxy (spec 1, decision (d)): on the held-out piece records
    with a Newton audit root, r = |u_pol - u*| / |u* - u_k - d_k|; PASS iff >= AUDIT_MIN audited records and r <= AUDIT_R
    on >= AUDIT_SHARE of them (an audited record whose Newton root did not converge counts as a failure: L026).  The
    consistency line (L003): the measured root gap vs the polish's own estimate of its remaining error."""
    recs = []
    for r in iter_piece_records(root, 'valph_loop'):
        if not int(r.get('audit', 0) or 0):
            continue
        recs.append(dict(case=r['case'], label=r['label'], seq=int(r['piece_seq']), k=int(r['k']),
                         h_over_dt=float(r['piece_h_over_dt']), converged=int(r.get('audit_newton_converged', 0)),
                         r=(float(r['audit_r']) if r.get('audit_r') is not None else None),
                         gap=r.get('audit_root_gap'), target_size=r.get('audit_target_size'),
                         polish_est=r.get('polish_est'), polish_rate_last=r.get('polish_rate_last'),
                         polish_passes=r.get('polish_passes')))
    ok_ = [x for x in recs if x['r'] is not None and math.isfinite(x['r']) and x['r'] <= AUDIT_R]
    n = len(recs)
    share = (len(ok_) / n) if n else float('nan')
    cells = {}
    for x in recs:
        c = cells.setdefault('%s/%s h/dt=%g' % (x['case'], x['label'], round(x['h_over_dt'], 6)), dict(n=0, ok=0, r=[]))
        c['n'] += 1
        c['ok'] += int(x in ok_)
        if x['r'] is not None and math.isfinite(x['r']):
            c['r'].append(x['r'])
    for c in cells.values():
        c['r_median'] = float(np.median(c['r'])) if c['r'] else None
        c['r_max'] = float(np.max(c['r'])) if c['r'] else None
        del c['r']
    # consistency (L003): the measured gap |u_pol - u*| vs the polish's estimate of u_pol's error (rho x est at its stop)
    cons = [x['gap'] / (x['polish_rate_last'] * x['polish_est']) for x in recs
            if x['gap'] is not None and x['polish_est'] and x['polish_rate_last'] and
            math.isfinite(x['polish_est']) and x['polish_est'] > 0 and x['polish_rate_last'] > 0]
    passed = bool(n >= AUDIT_MIN and np.isfinite(share) and share >= AUDIT_SHARE)
    rep = dict(spec=SPEC, rule='PASS iff >= %d audited records and r <= %g on >= %g of them (r = |u_pol - u*| / |u* - '
               'u_k - d_k|, scheme norm; an unconverged Newton root counts as a failure)' % (AUDIT_MIN, AUDIT_R, AUDIT_SHARE),
               n_audited=n, n_ok=len(ok_), share=share, n_newton_unconverged=sum(1 for x in recs if not x['converged']),
               pieces=len({(x['case'], x['label'], x['seq']) for x in recs}), cells=cells,
               consistency=dict(what='measured root gap / (polish rate x polish error estimate at its stop), median '
                                     '(~1 = the polish estimate is right; the independent diagnostic of the audit)',
                                n=len(cons), median=(float(np.median(cons)) if cons else None)),
               verdict='PASS' if passed else 'STOP arm P', ok=passed, records=recs,
               # the plan's stricter form (PLAN 2c: '>= 90 % in EVERY audited cell'), RECORDED for the supervisor, not the
               # gate (the spec's rule over the audited records is binding; review 2 Nov flagged the difference)
               plan_rule_every_cell=dict(rule='r <= %g on >= %g of the records of every audited cell' % (
                   AUDIT_R, AUDIT_SHARE), would_pass=bool(cells) and all(
                   c['ok'] >= AUDIT_SHARE * c['n'] for c in cells.values())))
    if out:
        _wjson(out, rep)
        md = ['# Audit of the polish proxy (pre-registered)', '', rep['rule'], '',
              'Audited records %d (pieces %d), r <= %g: %d (share %s), Newton unconverged %d. Consistency: %s = %s (n %d).'
              % (n, rep['pieces'], AUDIT_R, len(ok_), ('%.3f' % share) if np.isfinite(share) else 'n/a',
                 rep['n_newton_unconverged'], rep['consistency']['what'], rep['consistency']['median'], len(cons)), '',
              '| cell | audited | r <= %g | r median | r max |' % AUDIT_R, '|---|---|---|---|---|']
        md += ['| %s | %d | %d | %s | %s |' % (k, v['n'], v['ok'], v['r_median'], v['r_max']) for k, v in sorted(cells.items())]
        md += ['', 'Verdict: **%s**' % rep['verdict']]
        with open(out[:-5] + '.md' if out.endswith('.json') else out + '.md', 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(md) + '\n')
    return rep


def counts(root, out=None):
    """drawn records per (split, case, rung, dt, kind, pass band, piece size, target kind)"""
    N = _n2rt()
    D = register()
    rows = {}
    for sp in LOOP_SPLITS:
        for case, lab, dd, m in D.runs(root, sp) or []:
            files = [('three', 'r_%d.npz' % j) for j in range(int(m.get('n_selected', 0) or 0))] + \
                    [('piece', 'p_%d.npz' % j) for j in range(int(m.get('n_selected_piece', 0) or 0))]
            for kind, fn in files:
                with np.load(os.path.join(dd, fn), allow_pickle=False) as z:
                    sc = json.loads(str(z['_scalars']))
                size = '-' if kind == 'three' else '%g' % round(float(sc['h']) / float(sc['parent_dt']), 6)
                key = (sp, case, lab, float(m['dt']), kind, N.pass_band(sc['k']), size,
                       str(sc.get('target_kind') or ('newton_three' if sc.get('has_target') else 'none')))
                c = rows.setdefault(key, dict(drawn=0, with_target=0, accepted=0))
                c['drawn'] += 1
                c['with_target'] += int(bool(sc.get('has_target')))
                c['accepted'] += int(sc.get('accepted', 0) or 0)
    tab = [dict(split=k[0], case=k[1], rung=k[2], dt=k[3], kind=k[4], pass_band=k[5], h_over_dt=k[6], target=k[7], **v)
           for k, v in sorted(rows.items())]
    if out:
        _wjson(out, dict(spec=SPEC, rows=tab))
        md = ['# Job records per (split, case, rung, dt, kind, pass band, piece size, target)', '',
              '| split | case | rung | dt | kind | pass band | h/dt | target | drawn | with target | accepted |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        md += ['| %s | %s | %s | %.4g | %s | %s | %s | %s | %d | %d | %d |' % (
            r['split'], r['case'], r['rung'], r['dt'], r['kind'], r['pass_band'], r['h_over_dt'], r['target'],
            r['drawn'], r['with_target'], r['accepted']) for r in tab]
        with open(out[:-5] + '.md' if out.endswith('.json') else out + '.md', 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(md) + '\n')
    return tab


# ------------------------------------------------------------------------------------------------ the arms
def b_skipped(rt_out):
    """True iff job 27703749's pre-registered gate after A skipped arm B (gate_after_A.json ok False); a missing gate
    file is a STOP (never a default: L026)"""
    gp = os.path.join(rt_out, 'train', 'gate_after_A.json')
    if not os.path.isfile(gp):
        raise SystemExit('STOP: %s missing (27703749 has not decided arm B)' % gp)
    g = json.load(open(gp))
    if not isinstance(g.get('ok'), bool):
        raise SystemExit('STOP: %s ok = %r' % (gp, g.get('ok')))
    return not g['ok']


def audit_ok(audit_json):
    if not os.path.isfile(audit_json):
        raise SystemExit('STOP: the audit %s is missing (run the audit stage first)' % audit_json)
    a = json.load(open(audit_json))
    if not isinstance(a.get('ok'), bool):
        raise SystemExit('STOP: %s ok = %r' % (audit_json, a.get('ok')))
    return a['ok']


def arms_of(rt_out, audit_json):
    """(arms to train, notes): P and BP need the audit PASS; B and BP only if 27703749 skipped B (spec 2)"""
    skip_b, aok = b_skipped(rt_out), audit_ok(audit_json)
    arms, notes = [], []
    if aok:
        arms.append('P')
    else:
        notes.append('arm P: STOP (the polish audit did not pass)')
    if skip_b:
        arms.append('B')
        if aok:
            arms.append('BP')
        else:
            notes.append('arm BP: STOP (the polish audit did not pass)')
    else:
        notes.append('arm B: trained by 27703749 (its gate passed): reused there, not retrained; BP not trained')
    return arms, notes


def _src_of(new_root):
    """the job's groups: piece records (p_<j>.npz) and the coverage split's three-step records (data.iter_passes)"""
    from ml3d.g7 import data as D

    def f(root, sp, km, lab):
        if root != new_root:
            return None
        if lab in ('piece train', 'piece val', 'cov piece train'):
            return iter_piece_records(root, sp), True
        if lab == 'cov train':
            return D.iter_passes(sp, root, None, D.PER_RUN, km, D.SEED), False
        return None
    return f


def groups_of(old_root, rt_root, new_root):
    N = _n2rt()
    return ([(old_root, s, N.KMAX_OLD, 'old train') for s in N.OLD_TRAIN] +
            [(rt_root, s, N.KMAX_NEW, 'new train') for s in N.NEW_TRAIN] +
            [(old_root, s, N.KMAX_OLD, 'old val') for s in N.OLD_VAL] +
            [(rt_root, s, N.KMAX_NEW, 'new val') for s in N.NEW_VAL] +
            [(new_root, 'trainph_loop', N.KMAX_NEW, 'piece train'), (new_root, 'covx_loop', N.KMAX_NEW, 'cov train'),
             (new_root, 'covx_loop', N.KMAX_NEW, 'cov piece train'), (new_root, 'valph_loop', N.KMAX_NEW, 'piece val')])


A_GROUPS = ('old train', 'new train', 'old val', 'new val')


def check_base_pool(P, rt_out, aux):
    """L008: arm A's pool as loaded here (old + new train / val) against the stored pool.json of 27703749's train stage
    (record counts per group, the aux constants of the extra inputs); a mismatch is a STOP"""
    pj = os.path.join(rt_out, 'train', 'pool.json')
    if not os.path.isfile(pj):
        raise SystemExit('STOP: %s missing (27703749 train stage not done)' % pj)
    st = json.load(open(pj))
    here = {g: sum(1 for r in P.rows if r['group'] == g) for g in A_GROUPS}
    there = {g: int((st.get('n_by_group') or {}).get(g, -1)) for g in A_GROUPS}
    probs = []
    if here != there:
        probs.append('records per group %s here, %s in %s' % (here, there, pj))
    sa = st.get('aux_consts')
    if not sa or not (np.allclose(sa[0], aux[0], rtol=1e-12, atol=0) and np.allclose(sa[1], aux[1], rtol=1e-12, atol=0)):
        probs.append('aux constants %s here, %s in %s' % ([list(aux[0]), list(aux[1])], sa, pj))
    if probs:
        raise SystemExit('STOP: arm A pool mismatch: %s' % '; '.join(probs))
    return dict(pool_json=pj, n_by_group=here, aux_consts_equal=True)


def train(arms, old_root, rt_root, rt_out, new_root, models, warm, out, epochs=None, log=sys.stdout, stop_after=None,
          want_sha=None, base_check=True):
    """load once (arm A's pool + the job's records), then per arm: start net, step-0 assert, fit (resumable), save,
    validate (old + new val; the held-out pieces apart), HOT check, the paired diagnostic.  A complete arm is skipped."""
    N = _n2rt()
    from ml3d.g7 import features as F, models as Mo, train as T
    want_sha = want_sha or N.WARM_SHA
    epochs = N.EPOCHS if epochs is None else int(epochs)
    ok, why = N.verify_warm(warm, want_sha)
    if not ok:
        raise SystemExit('STOP: warm start %s: %s' % (warm, why))
    register()
    os.makedirs(out, exist_ok=True)
    parent = Mo.load_net(warm)
    consts = (np.asarray(parent.meta['consts'][0], np.float64), np.asarray(parent.meta['consts'][1], np.float64))
    groups = groups_of(old_root, rt_root, new_root)
    P = N.load_pool(groups, consts, keep_full=True, log=log, src_of=_src_of(new_root))
    gi = lambda *gs: [i for i, r in enumerate(P.rows) if r['group'] in gs]     # noqa: E731
    itr_a, itr_new = gi('old train', 'new train'), gi('piece train', 'cov train', 'cov piece train')
    iva, iva_piece, iva_es = gi('old val', 'new val'), gi('piece val'), gi('old val')
    if not itr_a or not iva or not iva_es:
        raise SystemExit('STOP: empty base train (%d) / validation (%d) / early-stopping (%d) set' % (
            len(itr_a), len(iva), len(iva_es)))
    if any(a in arms for a in ('P', 'BP')) and not itr_new:
        raise SystemExit('STOP: arm P / BP without a single piece or coverage record')
    Ns = sorted({P.rows[i]['N'] for i in itr_a + itr_new + iva})
    if len(Ns) != 1:
        raise SystemExit('STOP: records of several grid sizes %s' % Ns)
    NG = Ns[0]
    aux = N.aux_stats(P, itr_a)                         # B's standardisation = arm A's population (= 27703749's)
    base = check_base_pool(P, rt_out, aux) if base_check else dict(skipped=True)
    N.set_aux(P, aux)
    pool_info = dict(spec=SPEC, n_train_A=len(itr_a), n_train_new=len(itr_new), n_val=len(iva), n_val_piece=len(iva_piece),
                     n_val_early_stopping=len(iva_es), dropped=P.drop, family_filter=P.fcount, base_pool_check=base,
                     groups=[dict(root=g[0], split=g[1], kmax=g[2], label=g[3]) for g in groups],
                     n_by_group={g[3]: sum(1 for r in P.rows if r['group'] == g[3]) for g in groups},
                     aux_consts=[aux[0].tolist(), aux[1].tolist()])
    _wjson(os.path.join(out, 'pool.json'), pool_info)
    say('pool: %d arm-A train + %d new train, %d val + %d piece val' % (len(itr_a), len(itr_new), len(iva),
                                                                        len(iva_piece)))
    reps = {}
    vp = os.path.join(out, 'validation', 'parent_66884ca4')
    reps['parent'] = json.load(open(vp + '.json')) if os.path.exists(vp + '.json') else \
        N.validate(P, iva, parent, 23, 'previous in-loop net 66884ca4 (no slab)', vp, log, weights_sha256=want_sha)
    if iva_piece:
        pp = os.path.join(out, 'validation_pieces', 'parent_66884ca4')
        reps['pieces_parent'] = json.load(open(pp + '.json')) if os.path.exists(pp + '.json') else \
            N.validate(P, iva_piece, parent, 23, 'held-out halves pieces: 66884ca4', pp, log, weights_sha256=want_sha)
    b0 = (iva_piece[:N.STEP0_BATCH // 2] + iva)[:N.STEP0_BATCH]
    for arm in arms:
        if arm not in ARMS:
            raise SystemExit('unknown arm %s' % arm)
        d = os.path.join(models, N.ARM_NAME[arm])
        cin = 23 if arm == 'P' else 23 + F.NX
        itr_arm = itr_a + (itr_new if arm in ('P', 'BP') else [])
        if os.path.exists(os.path.join(d, 'manifest.json')) and Mo.load_manifest(d).get('complete') is True:
            if N.sha256_file(os.path.join(d, 'weights.pkl')) != Mo.load_manifest(d).get('weights_sha256'):
                raise SystemExit('STOP: %s weights do not match their manifest' % d)
            net = Mo.load_net(d)
            say('arm %s: complete model exists (%s)' % (arm, d))
        else:
            _, net = N.arm_net(arm, warm)
            d0, n0 = N.step0_assert(parent, net, [P.X[i][:23] for i in b0], [P.X[i][:cin] for i in b0])
            dtr = N.train_forward_gap(parent, net, [P.X[i][:23] for i in b0], [P.X[i][:cin] for i in b0])
            msg = ('step-0 equality assert arm %s: %d records (%d held-out piece records), max |difference| = %r (exact, '
                   'the run-time inference path); training forward (%d channels) max |difference| %.3g' % (
                       arm, n0, len([i for i in b0 if i in set(iva_piece)]), d0, cin, dtr))
            say(msg)
            _wjson(os.path.join(out, 'step0_assert_arm_%s.json' % arm), dict(arm=arm, n=n0, max_abs_difference=d0,
                                                                            train_forward_max_abs_difference=dtr,
                                                                            ok=True, text=msg))
            w = N.weights([P.rows[i] for i in itr_arm], arm)
            wv = N.weights([P.rows[i] for i in iva_es], arm)
            wm = float(w.mean())
            G = {NG: (np.stack([P.X[i][:cin] for i in itr_arm]), np.stack([P.Y[i] for i in itr_arm]),
                      (w / wm).astype(np.float32))}
            Gv = {NG: (np.stack([P.X[i][:cin] for i in iva_es]), np.stack([P.Y[i] for i in iva_es]),
                       (wv / wm).astype(np.float32))}
            pv0 = T.net_val_loss(net, Gv)
            zero = T.zero_net_loss(Gv)
            os.makedirs(os.path.join(d, 'state'), exist_ok=True)
            lr = T.LR / T.WARM_LR_DIV
            say('arm %s: training %d records (%d channels), %d epochs, lr %.3g; epoch-0 val %.4e (zero net %.4e)' % (
                arm, len(itr_arm), cin, epochs, lr, pv0, zero))
            r = T.fit(net, G, Gv, epochs, lr=lr, seed=0, log=log, state_path=os.path.join(d, 'state', 'fit_state.pkl'),
                      stop_after=stop_after, parent_sha=want_sha, init_kind='n2p_%s' % arm,
                      family_exclude=(N.EXCLUDE,))
            del G, Gv
            if r is None:
                return None
            best, ep, hist = r
            meta = dict(kind='N2', arch=parent.meta['arch'], cin=cin, cout=5, variant='picard',
                        features_version=F.FEATURES_VERSION if arm == 'P' else F.FEATURES_VERSION_X,
                        channels=F.N2_CHANNELS if arm == 'P' else F.N2X_CHANNELS,
                        consts=[consts[0].tolist(), consts[1].tolist()],
                        aux_consts=(None if arm == 'P' else [aux[0].tolist(), aux[1].tolist()]),
                        target='(u*-u^(k)-dup)/s, s = max(q,1e-3) max|dup| per field; piece records: u* = the polished '
                               'root (converged piece) or the Newton root (failed piece)',
                        loss='mse weighted by min(1, max(q,1e-2))', arm=arm, arm_words=ARM_WORDS[arm], spec=SPEC,
                        warm_start=dict(parent=warm, weights_sha256=want_sha, consts='parent', epoch0_val=pv0),
                        data=dict(pool_info, loop=True, n_train=len(itr_arm),
                                  new_records=(len(itr_new) if arm in ('P', 'BP') else 0),
                                  piece_rule=PIECE_RULE, early_stopping='old val + val_loop only',
                                  n_val_early_stopping=len(iva_es)),
                        recipe=dict(lr=lr, epochs=epochs, step_size=max(epochs // 3, 1), gamma=T.GAMMA, batch=32,
                                    patience=40, weight_decay=1e-6, rule="arm A's recipe (in-loop warm lr LR / 3)"),
                        epochs=epochs, best_epoch=ep, best_val=best, zero_net_val=zero, history=hist, seed=0,
                        precision='float32 params / forward (lax.Precision.HIGHEST), float64 features',
                        date=time.strftime('%Y-%m-%d %H:%M'), complete=True)
            Mo.save_net(d, net, meta)
            net = Mo.load_net(d)
            say('arm %s: best val %.4e (epoch %d) vs epoch-0 %.4e; saved %s' % (arm, best, ep, pv0, d))
        wsha = Mo.load_manifest(d)['weights_sha256']
        va_path = os.path.join(out, 'validation', 'arm_%s' % arm)
        old_ = json.load(open(va_path + '.json')) if os.path.exists(va_path + '.json') else None
        reps[arm] = old_ if (old_ is not None and old_.get('weights_sha256') == wsha) else \
            N.validate(P, iva, net, cin, 'arm %s: %s' % (arm, ARM_WORDS[arm]), va_path, log, weights_sha256=wsha)
        N.hot_check(reps['parent'], reps[arm], os.path.join(out, 'hot_check_arm_%s.json' % arm))
        if iva_piece:
            pa = os.path.join(out, 'validation_pieces', 'arm_%s' % arm)
            old_ = json.load(open(pa + '.json')) if os.path.exists(pa + '.json') else None
            reps['pieces_' + arm] = old_ if (old_ is not None and old_.get('weights_sha256') == wsha) else \
                N.validate(P, iva_piece, net, cin, 'held-out halves pieces: arm %s' % arm, pa, log, weights_sha256=wsha)
        dg = dict(arm=arm, weights_sha256=wsha, parent_sha256=want_sha, spec=SPEC,
                  new_val=diag(P, iva, reps['parent'], reps[arm], held_out_only=True),
                  pieces=(diag(P, iva_piece, reps['pieces_parent'], reps['pieces_' + arm]) if iva_piece else None))
        _wjson(os.path.join(out, 'diagnostic_arm_%s.json' % arm), dg)
        diag_md(dg, os.path.join(out, 'diagnostic_arm_%s.md' % arm))
    try:
        diag_plots(out, P, iva + iva_piece, reps, arms)
    except Exception as e:                           # noqa: BLE001  a figure never stops the job (the tables stand alone)
        say('plots skipped (%s: %s)' % (type(e).__name__, e))
    return reps


# ------------------------------------------------------------------------------------------------ the diagnostic
def net_called_proxy(row):
    """the counterfactual 'net called' rule: pieces k >= 1 and min(1, q_in) > PASS_GATE (q_in at k >= 1 = the gate
    secant, capped after a net pass: rhem3 g7_q_in); three-step passes q_phi (the stored min(1, gate secant)) > PASS_GATE.
    A missing / non-finite secant = not in the population"""
    if row['kind'] == 'one':
        q = row.get('q')
        return int(row['k']) >= 1 and q is not None and math.isfinite(q) and min(1.0, q) > PASS_GATE
    q = row.get('q_phi')
    return q is not None and math.isfinite(float(q)) and float(q) > PASS_GATE


def net_called(row):
    """the population 'passes where the net is called' (spec 2): an IN-LOOP record (66884ca4 in its loop) -> its own
    recorded net_on flag (review 2 Nov, L003: the record, not a proxy); an out-of-loop record -> the counterfactual rule
    (net_called_proxy: would the net be called there)"""
    if row.get('loop'):
        return int(row.get('net_on', 0) or 0) == 1
    return net_called_proxy(row)


def attempt_id(row):
    if row['kind'] == 'one':
        return (row['split'], row['case'], row['label'], 'piece', row.get('piece_seq'), row.get('t_step'), row['h'])
    return (row['split'], row['case'], row['label'], 'attempt', row.get('t_step'), row.get('attempt'))


def _ev(res, tot):
    st = float(np.sum(tot))
    return 1.0 - float(np.sum(res)) / st if st > 0 else float('nan')


def diag(P, idx, rep_parent, rep_arm, n_boot=BOOT_N, seed=BOOT_SEED, held_out_only=False):
    """paired a-priori diagnostic of one arm vs 66884ca4 on the records idx (the validation's own per-record numbers:
    rep_*['records'] aligned with idx): per cell ((case, dt) for full steps; + the piece size for pieces) and population
    ('k<=3': net-called passes k <= DIAG_KMAX; 'all k, accepting cell': net-called passes of cells whose attempts are
    mostly accepted): EV of each net, dEV = EV_arm - EV_parent, mean true contraction rho of each and d rho, with 90 %
    cluster-bootstrap intervals over whole attempts; decidable iff >= DIAG_MIN_RECORDS records from >= DIAG_MIN_ATTEMPTS
    attempts with finite numbers (else listed 'undecidable', never counted).  NaN-safe (finite entries only).
    Cells carry the split (review 2 Nov: in- and out-of-loop records reported apart).  held_out_only: only the records of
    the held-out (case, rung) cells (the old val records are the early-stopping set: never in the diagnostic)."""
    rp, ra = rep_parent['records'], rep_arm['records']
    if len(rp) != len(idx) or len(ra) != len(idx):
        raise ValueError('diag: %d / %d validation records for %d indices' % (len(rp), len(ra), len(idx)))
    for x, y, i in zip(rp, ra, idx):                     # the pairing (same record, same order)
        r = P.rows[i]
        if (x['case'], x['label'], x['k']) != (r['case'], r['label'], r['k']) or (y['case'], y['label'], y['k']) != (
                r['case'], r['label'], r['k']):
            raise ValueError('diag: records not paired at %s' % ((r['case'], r['label'], r['k']),))
    rows = []
    n_out = n_not_held = 0
    agree = dict(n=0, same=0)                            # L003: the proxy vs the recorded net_on on the in-loop records
    for x, y, i in zip(rp, ra, idx):
        r = P.rows[i]
        if held_out_only and not r.get('held_out'):
            n_not_held += 1
            continue
        if r.get('loop'):
            agree['n'] += 1
            agree['same'] += int(net_called_proxy(r) == (int(r.get('net_on', 0) or 0) == 1))
        if not net_called(r):
            n_out += 1
            continue
        cell = (r['split'], r['case'], r['dt']) + ((round(r['h'] / float(r['parent_dt']), 6),) if r['kind'] == 'one'
                                                    else ())
        rows.append(dict(cell=cell, kind=r['kind'], k=int(r['k']), att=attempt_id(r), accepted=int(r['accepted']),
                         res_p=x['res'], res_a=y['res'], tot=x['tot'], rho_p=x.get('rho_net'), rho_a=y.get('rho_net')))
    by = {}
    for r in rows:
        by.setdefault(r['cell'], []).append(r)
    rng = np.random.default_rng(seed)
    out = []
    for cell in sorted(by, key=str):
        rs = by[cell]
        atts = {}
        for r in rs:
            atts.setdefault(r['att'], []).append(r['accepted'])
        accepting = bool(np.mean([max(v) for v in atts.values()]) >= 0.5)
        for pop, sel in (('k<=%d' % DIAG_KMAX, [r for r in rs if r['k'] <= DIAG_KMAX]),
                         ('all k, accepting cell', rs if accepting else [])):
            fin = [r for r in sel if all(math.isfinite(float(r[k])) for k in ('res_p', 'res_a', 'tot'))]
            na = len({r['att'] for r in fin})
            row = dict(cell=list(cell), population=pop, n=len(sel), n_finite=len(fin), n_attempts=na,
                       accepting_cell=accepting,     # review 2 Nov (L016): decided on the FINITE records only
                       decidable=bool(len(fin) >= DIAG_MIN_RECORDS and na >= DIAG_MIN_ATTEMPTS))
            if fin:
                rp_ = np.array([r['res_p'] for r in fin])
                ra_ = np.array([r['res_a'] for r in fin])
                tt = np.array([r['tot'] for r in fin])
                row.update(EV_parent=_ev(rp_, tt), EV_arm=_ev(ra_, tt))
                row['dEV'] = row['EV_arm'] - row['EV_parent']
                for r in fin:
                    r['has_rho'] = bool(r['rho_p'] is not None and r['rho_a'] is not None and
                                        math.isfinite(r['rho_p']) and math.isfinite(r['rho_a']))
                rr = [r for r in fin if r['has_rho']]
                row.update(n_rho=len(rr), rho_parent=float(np.mean([r['rho_p'] for r in rr])) if rr else None,
                           rho_arm=float(np.mean([r['rho_a'] for r in rr])) if rr else None)
                row['drho'] = (row['rho_arm'] - row['rho_parent']) if rr else None
                groups = {}
                for r in fin:
                    groups.setdefault(r['att'], []).append(r)
                G = list(groups.values())
                if len(G) >= 2:
                    dev, drh = [], []
                    for _ in range(int(n_boot)):
                        pick = [G[j] for j in rng.integers(0, len(G), len(G))]
                        flat = [r for g in pick for r in g]
                        t_ = np.array([r['tot'] for r in flat])
                        e_ = _ev(np.array([r['res_a'] for r in flat]), t_) - _ev(np.array([r['res_p'] for r in flat]), t_)
                        if math.isfinite(e_):
                            dev.append(e_)
                        f2 = [r for r in flat if r['has_rho']]
                        if f2:
                            drh.append(float(np.mean([r['rho_a'] - r['rho_p'] for r in f2])))
                    row['dEV_ci90'] = [float(np.percentile(dev, 5)), float(np.percentile(dev, 95))] if dev else None
                    row['drho_ci90'] = [float(np.percentile(drh, 5)), float(np.percentile(drh, 95))] if drh else None
            out.append(row)
    return dict(rule='net-called passes (pieces: k >= 1 and min(1, q_in) > %g; full steps: q_phi > %g); populations k <= '
                     '%d and all k in accepting cells (>= half of the cell\'s attempts accepted); paired vs 66884ca4; 90 %% '
                     'cluster bootstrap over whole attempts (%d resamples, seed %d); decidable iff >= %d records from >= '
                     '%d attempts; in-loop records: their recorded net_on' % (
                         PASS_GATE, PASS_GATE, DIAG_KMAX, n_boot, seed, DIAG_MIN_RECORDS, DIAG_MIN_ATTEMPTS),
                n_records=len(idx), n_not_held_out=n_not_held, n_net_called=len(rows), n_not_net_called=n_out,
                proxy_vs_net_on=agree, cells=out,
                n_decidable=sum(1 for r in out if r['decidable']))


def _g(x, f='%.3f'):
    return 'n/a' if x is None or not isinstance(x, (int, float)) or not math.isfinite(x) else f % x


def diag_md(dg, path):
    L = ['# Paired a-priori diagnostic: arm %s vs 66884ca4 (diagnostic only, no gate)' % dg['arm'], '']
    for nm, words in (('new_val', 'held-out full-step records (27703749: valx, valx_loop; the held-out cells only)'),
                      ('pieces', 'held-out halves piece records (valph_loop)')):
        t = dg.get(nm)
        if not t:
            continue
        L += ['## %s' % words, '', t['rule'] + '. Net-called %d of %d records; decidable cells %d.' % (
            t['n_net_called'], t['n_records'], t['n_decidable']), '',
              '| cell | population | n | attempts | decidable | EV 66884ca4 | EV arm | dEV | dEV 90 % | rho 66884ca4 | rho '
              'arm | d rho | d rho 90 % |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for r in t['cells']:
            ci = r.get('dEV_ci90')
            cr = r.get('drho_ci90')
            L.append('| %s | %s | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                ' '.join(str(c) for c in r['cell']), r['population'], r['n'], r['n_attempts'],
                'yes' if r['decidable'] else 'undecidable', _g(r.get('EV_parent')), _g(r.get('EV_arm')),
                _g(r.get('dEV')), ('[%s, %s]' % (_g(ci[0]), _g(ci[1]))) if ci else 'n/a', _g(r.get('rho_parent')),
                _g(r.get('rho_arm')), _g(r.get('drho')), ('[%s, %s]' % (_g(cr[0]), _g(cr[1]))) if cr else 'n/a'))
        L.append('')
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(L) + '\n')


def diag_plots(out, P, idx, reps, arms):
    """per held-out cell: EV vs pass k per net (66884ca4 and each arm), net-called passes; PNG only, no annotations,
    captions in CAPTIONS.md"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pd = os.path.join(out, 'png')
    os.makedirs(pd, exist_ok=True)
    caps = ['# Captions', '']
    cols = {'parent': '#555555', 'P': '#0072B2', 'B': '#E69F00', 'BP': '#009E73'}
    labs = {'parent': 'previous in-loop net', 'P': 'arm P (piece + coverage records)', 'B': 'arm B (new inputs)',
            'BP': 'arm B inputs + piece records'}
    sets = (('new', 'validation', ''), ('pieces', 'validation_pieces', 'pieces_'))
    for tag, _sub, pre in sets:
        base = reps.get(pre + 'parent' if pre else 'parent')
        if base is None:
            continue
        cells = sorted({(r['case'], r['dt']) for r in base['records'] if (r['held_out'] or pre)})
        for case, dt in cells:
            fig, ax = plt.subplots(figsize=(6, 4))
            for key in ['parent'] + list(arms):
                rep = reps.get(pre + key)
                if rep is None:
                    continue
                by = {}
                for r in rep['records']:
                    if r['case'] == case and r['dt'] == dt and (r['held_out'] or pre):
                        by.setdefault(r['k'], []).append(r)
                ks = sorted(by)
                ev = [_ev(np.array([x['res'] for x in by[k]]), np.array([x['tot'] for x in by[k]])) for k in ks]
                ax.plot(ks, ev, '-o', color=cols.get(key, '#000000'), lw=2, ms=6, label=labs.get(key, key))
            ax.set_xlabel('pass $k$')
            ax.set_ylabel('explained variance of the pass target')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fam = case.split('_')[0]
            ax.set_title(r'%s point %s, $\Delta t$ = %.3g%s' % (fam, case.split('_', 1)[-1], dt,
                                                                 ', halves pieces' if pre else ''))
            fig.tight_layout()
            fn = 'heldout_%s_%s_dt%.4g.png' % (tag, case, dt)
            fig.savefig(os.path.join(pd, fn), dpi=120)
            plt.close(fig)
            caps += ['## %s' % fn, '', 'Held-out %s, point %s, dt %.4g: explained variance of the pass-correction target '
                     'per pass k (all records of the cell), one line per net. Numbers: validation%s/*.md and '
                     'diagnostic_arm_*.md.' % ('halves piece records' if pre else 'full-step records', case, dt,
                                               '_pieces' if pre else ''), '']
    with open(os.path.join(pd, 'CAPTIONS.md'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(caps) + '\n')


# ------------------------------------------------------------------------------------------------ provenance
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _load_manifest(pth, mroot):
    want = {}
    with open(pth, encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                h_, rel_ = line.split(None, 1)
                want[os.path.normcase(os.path.realpath(os.path.join(mroot, rel_.strip().lstrip('*'))))] = h_
    return want


def provenance(stage, out_dir=None):
    """the runtime module record (as the full-run job): every loaded repository module (path, sha256, inside the stamped
    tree or not) -> <N2P_PROV_OUT>/<stage>.json.  With N2P_MAIN_ROOT + N2P_MAINCHAIN / N2P_MAINALL (the job): a listed
    module with another sha256 than the gated one is REFUSED (exit 4); an outside-tree module not listed is recorded and
    WARNED (N2P_MAINALL_STRICT=1: refused).  Returns the record."""
    out_dir = out_dir or os.environ.get('N2P_PROV_OUT')
    root = os.path.normcase(os.path.realpath(SI))
    mods = []
    for nm, m in sorted(list(sys.modules.items())):
        f = getattr(m, '__file__', None)
        if not f or not f.endswith('.py'):
            continue
        lf = os.path.normcase(os.path.realpath(f)).replace('\\', '/')
        if not any(x in lf for x in ('/integrators/', '/experiments/', '/ml3d/')) or 'site-packages' in lf:
            continue
        rf = os.path.normcase(os.path.realpath(f))
        inside = rf.startswith(root + os.sep) or os.path.normcase(os.path.abspath(f)).startswith(
            os.path.normcase(os.path.abspath(SI)) + os.sep)          # a junction / symlinked tree (laptop tests)
        mods.append(dict(module=nm, path=f, sha256=sha256_file(f), inside_tree=inside))
    mroot = os.environ.get('N2P_MAIN_ROOT')
    want = {}
    if mroot:
        for pth in (os.environ.get('N2P_MAINALL'), os.environ.get('N2P_MAINCHAIN')):
            if pth:
                want.update(_load_manifest(pth, mroot))
    bad, unlisted, gated = [], [], 0
    for m in mods:
        k = os.path.normcase(os.path.realpath(m['path']))
        if k in want:
            gated += 1
            m['gated_sha256'] = want[k]
            if want[k] != m['sha256']:
                bad.append(m['path'])
        elif not m['inside_tree'] and mroot:
            unlisted.append(m['path'])
    rec = dict(stage=stage, tree=SI, n_modules=len(mods), modules=mods, main_root=mroot,
               main_chain_manifest=os.environ.get('N2P_MAINCHAIN'), main_all_manifest=os.environ.get('N2P_MAINALL'),
               gated_loaded=gated, mismatch=bad, outside_tree_unlisted=unlisted,
               S5_EXPERIMENTS=os.environ.get('S5_EXPERIMENTS'), INTEGRATORS_EXPERIMENTS=os.environ.get(
                   'INTEGRATORS_EXPERIMENTS'), job=os.environ.get('SLURM_JOB_ID'), time=time.strftime('%Y-%m-%d %H:%M:%S'))
    if out_dir:
        _wjson(os.path.join(out_dir, '%s.json' % stage), rec)
    if bad:
        print('STOP provenance %s: main-tree module(s) changed since the gate: %s' % (stage, bad[:3]), file=sys.stderr)
        raise SystemExit(4)
    if unlisted:
        msg = 'module(s) loaded from outside the stamped tree and not in the main-tree manifest: %s' % unlisted[:3]
        if os.environ.get('N2P_MAINALL_STRICT') == '1':
            print('STOP provenance %s: %s' % (stage, msg), file=sys.stderr)
            raise SystemExit(4)
        say('WARNING (recorded in %s): %s' % (stage, msg))
    return rec


# ------------------------------------------------------------------------------------------------ CLI
def plan_text():
    N = _n2rt()
    D = register()
    L = ['n2p plan (%s)' % SPEC, 'warm start / loop net %s sha256 %s' % (N.WARM_DIR, N.WARM_SHA),
         'piece rule %s' % json.dumps(PIECE_RULE), 'audit: %d pieces per held-out run, PASS iff r <= %g on >= %g of >= %d '
         'records' % (AUDIT_PER_RUN, AUDIT_R, AUDIT_SHARE, AUDIT_MIN),
         'extra CFL rungs (data.EXTRA_CFL): %s' % D.EXTRA_CFL]
    for sp, pts in splits().items():
        for p, rr in sorted(pts.items()):
            L.append('  %s_loop: %s rungs %s' % (sp, p, list(rr)))
    L.append('runs: %s' % {sp + '_loop': len(D.labels(sp + '_loop')) for sp in splits()})
    L.append('arms: %s; epochs %d; diagnostic cells >= %d records from >= %d attempts' % (
        ', '.join('%s = %s' % (a, ARM_WORDS[a]) for a in ARMS), N.EPOCHS, DIAG_MIN_RECORDS, DIAG_MIN_ATTEMPTS))
    return '\n'.join(L)


def costarms(models):
    """the halves arms this job costs: its trained arms (manifest complete) in the order P, B, BP"""
    N = _n2rt()
    out = []
    for a in ARMS:
        mp = os.path.join(models, N.ARM_NAME[a], 'manifest.json')
        if os.path.isfile(mp) and json.load(open(mp)).get('complete') is True:
            out.append(HALVES_ARM[a])
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('plan', 'cases', 'done', 'generate', 'check', 'audit', 'counts', 'arms', 'train',
                                    'costarms', 'prov'))
    for k in ('--split', '--case', '--root', '--old', '--rt-root', '--rt-out', '--models', '--warm', '--out', '--report',
              '--audit', '--arms', '--stage', '--expect-sha'):
        ap.add_argument(k)
    ap.add_argument('--epochs', type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'plan':
        print(plan_text())
        return 0
    if a.cmd == 'cases':
        D = register()
        print(' '.join(sorted({c for c, _, _ in D.labels(a.split)})))
        return 0
    if a.cmd == 'done':
        return 0 if case_done(a.split, a.case, a.root) else 1
    if a.cmd == 'arms':
        arms, notes = arms_of(a.rt_out, a.audit)
        for n_ in notes:
            print('# ' + n_, file=sys.stderr)
        print(','.join(arms))
        return 0
    if a.cmd == 'costarms':
        print(','.join(costarms(a.models)))
        return 0
    rc = 0
    if a.cmd == 'generate':
        generate(a.split, a.case, a.root, a.warm, want_sha=a.expect_sha)      # default: 66884ca4 (n2rt.WARM_SHA)
    elif a.cmd == 'check':
        ok, rep = check(a.split, a.root, want_sha=a.expect_sha)
        print(json.dumps({k: v for k, v in rep.items() if k != 'per_cell'}, indent=1, default=str))
        if a.report:
            _wjson(a.report, dict(rep, ok=ok))
        rc = 0 if ok else 2
    elif a.cmd == 'audit':
        rep = audit(a.root, a.out)
        print('n2p audit: %d audited records, share r <= %g: %s -> %s' % (rep['n_audited'], AUDIT_R, rep['share'],
                                                                          rep['verdict']))
        rc = 0 if rep['ok'] else 3
    elif a.cmd == 'counts':
        print('n2p counts: %d rows' % len(counts(a.root, a.out)))
    elif a.cmd == 'train':
        arms = [x for x in (a.arms or '').split(',') if x]
        if not arms:
            arms, notes = arms_of(a.rt_out, a.audit)
            for n_ in notes:
                say(n_)
        if not arms:
            say('no arm to train')
        else:
            train(arms, a.old, a.rt_root, a.rt_out, a.root, a.models, a.warm or _n2rt().WARM_DIR, a.out, epochs=a.epochs,
                  want_sha=a.expect_sha)
    if os.environ.get('N2P_PROV_OUT'):
        provenance(a.stage or a.cmd)
    return rc


if __name__ == '__main__':
    sys.exit(main())
