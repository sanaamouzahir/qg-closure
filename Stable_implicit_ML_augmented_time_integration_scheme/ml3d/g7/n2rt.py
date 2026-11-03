"""ml3d/g7/n2rt.py -- the 3-D NN2 retrain where decisions happen (warm start, in- and out-of-loop data), ONE job.
Spec (binding): experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1 (1 Nov 2026).  Decisions / deviations: experiments/S5_3d/
nn2_retrain_3d/LOG.md.  Everything is REUSED (L004 / L009 / L011): the data lane (data.generate / generate_run / check /
iter_passes, the in-loop collection path = the same generate with the net in the loop), the trainer's record filter and
target (train.n2_record), its fit (train.fit, torch-Adam in JAX, per-epoch resume), its band table bands (train.BANDS_ALL),
the family filter (famfilter), the nets (models), the scheme (rhem3 rules 'g7').

Plan (spec items 1-6):
  warm start   66884ca4... (the in-loop NN2 retrained without the slab, job 27409097), sha256 verified, STOP on mismatch
  new data     KH and TGV 64^3 (UPWIND5, no slab), two NEW CFL rungs per family appended after families.CFL_RUNGS:
               KH r3 = CFL 1.9, r4 = CFL 2.5 (dt ~1.2e-2, ~1.6e-2); TGV r3 = CFL 1.2, r4 = CFL 1.9 (dt ~1.3e-2, ~2.1e-2)
               -- the 8 high-q costing cells' dt: KH 7.7e-3 / 9.6e-3 lie in the existing r1-r2 band, 1.18e-2 / 1.53e-2 in
               the new rungs; TGV 1.02e-2 / 1.63e-2 in r1 / r2, 1.26e-2 / 2.04e-2 in the new rungs
               passes 0..KMAX_NEW = 20 recorded and drawn (not 0..6); rejected first attempts kept (data.KEEP_REJECTED);
               no sub-step passes (sub_per_run 0: no sub-step draw, no sub-step arrays); the recorder also stores D_(k-1)
               and the run its norm weights (arm B input; a-priori rho_k)
               out of loop = plain g7 Picard (no net; base splits trainx / valx, the 'thirds' draw);
               in loop = Picard + 66884ca4 in the loop (trainx_loop / valx_loop, the 'qquota' draw of the in-loop rounds)
  split        whole trajectories: train points (2 per family) -> trainx; the HELD-OUT points (1 per family, the family's
               val point nearest the costing test case) -> valx; held-out (case, dt) cells = HELD_OUT below (4 cells, all
               high-q: KH and TGV at both new rungs)
  pool         the existing records kept (train, train_loop of g7port/v4, kmax 6; the slab excluded as for 66884ca4)
  arms         A = new data only (same 23 inputs, same loss, same size); B = A + 12 new inputs (features.pass_channels_x;
               zero-initialised weights); C = B + loss weight x C_W0 on pass 0 and x C_WQ on q_in >= 0.9.  One folder each.
               Same recipe for all: warm from 66884ca4, its constants, lr = train.LR / 3 (the in-loop warm recipe), EPOCHS
               epochs, StepLR x0.3 every EPOCHS // 3, batch 32, early stopping on the arm's own validation functional.
  step-0       every arm's net reproduces 66884ca4 EXACTLY on a batch of records before training (assert, STOP otherwise)
  validation   per (split, case, dt, pass k, q band): EV, eps, a; on the new records also the true per-pass contraction
               rho_k = |u_k + d_k + c_k - u*| / |u_k - u*| (scheme norm, u* = the full-Jacobian Newton root), plain (c = 0)
               and with the net, after an identity check against the stored e_k / q_exact (L003); the old validation set
               (val, val_loop: HOT included) per cell -- never pooled only
  gate (item 9) STOP B and C unless A's late-pass (k > 6) EV beats 66884ca4's in EVERY decidable held-out cell (>= GATE_MIN
               records with k > 6, in- and out-of-loop records of the cell together), and at least one cell is decidable

  python -B -m ml3d.g7.n2rt plan                                         (no jax)
  python -B -m ml3d.g7.n2rt verify-warm --warm DIR                      (no jax; exit 4 on a mismatch)
  python -B -m ml3d.g7.n2rt cases --split S                              (no jax)
  python -B -m ml3d.g7.n2rt generate --split S --case C --root NEW [--warm DIR]   (one case per process; GPU)
  python -B -m ml3d.g7.n2rt check --split S --root NEW [--report F]
  python -B -m ml3d.g7.n2rt counts --root NEW --out F.json
  python -B -m ml3d.g7.n2rt train --arms A,B[,C] --old OLD --root NEW --models M --warm DIR --out OUT
  python -B -m ml3d.g7.n2rt accept --c3d-out OUT --out F.json            (no jax)
  python -B -m ml3d.g7.n2rt armname --arm A|B|C                          (the arm's model folder name; no jax)"""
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

SPEC = 'experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1'
WARM_DIR = '/orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab'
WARM_SHA = '66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab'
KMAX_NEW, KMAX_OLD = 20, 6
# new CFL rungs (acoustic CFL dt max(|v| + c) / min dx at t = 0, families.run_plan): matched to the acoustic CFL of the 8
# costing cells (c3d.HQ_CELLS acfl: KH 0.98 / 1.22 / 1.51 / 1.96, TGV 0.88 / 1.09 / 1.41 / 1.77); KH 0.98 and TGV 0.88 /
# 1.41 sit at the existing rungs r1 = 1.0 / r2 = 1.4 (passes 0-6 only); nothing above the costed 1.96 (review 14)
CFL_EXT = {'KH': (1.2, 1.5, 1.95), 'TGV': (1.1, 1.75)}   # -> rungs r3, r4 (, r5) after families.CFL_RUNGS r0-r2
RUNGS_OF = {'KH': ('r3', 'r4', 'r5'), 'TGV': ('r3', 'r4')}
NEW_RUNGS = ('r3', 'r4', 'r5')
TRAIN_POINTS = ('KH_dU0.9333_a0.035_k0.004907', 'KH_dU1.067_a0.03833_k0.003485',     # the LHS points nearest the costing
                'TGV_V00.325_k0.0118', 'TGV_V00.375_k0.1003')                        # test cases (KHr: dU 1, kappa0 3e-3;
HELDOUT_POINTS = ('KH_dU0.88_a0.032_k0.002143', 'TGV_V00.38_k0.06488')               # TGVL: V0 0.35, kappa0 0.05)
SPLITS = {'trainx': {p: RUNGS_OF[p.split('_')[0]] for p in TRAIN_POINTS},
          'valx': {p: RUNGS_OF[p.split('_')[0]] for p in HELDOUT_POINTS}}
HELD_OUT = tuple((p, r) for p in HELDOUT_POINTS for r in RUNGS_OF[p.split('_')[0]])   # held-out (case, rung) cells
OLD_TRAIN, OLD_VAL = ('train', 'train_loop'), ('val', 'val_loop')
NEW_TRAIN, NEW_VAL = ('trainx', 'trainx_loop'), ('valx', 'valx_loop')
# piece data (2 Nov, PREPARED, OFF by default: N2RT_PIECE_DATA=on; Sanaa decides): the halves strategy's own map -- the
# one-step member (Pade (2,3)) on the dt/2 and dt/4 pieces of the halves fallback, passes k >= 1 -- recorded as training
# records (the s_<j>.npz sub-step draw of the data lane, restricted by data.piece_ok).  NO such records exist on disk (the
# 15 out-of-loop runs of job 27590366 kept sub-step SCALARS only, under the RAMP fallback; part C of job 27632634 wrote
# piece scalars only, no arrays): the option needs NEW marches.  Same points / rungs as trainx / valx; out of the loop =
# plain Picard + halves; in the loop = 66884ca4 in the attempt and in every piece (the main arm's map).  The three-step
# draw of these runs is 0 (one change: arm P = arm A + these piece records only).
PIECE_SPLITS = {'trainp': SPLITS['trainx'], 'valp': SPLITS['valx']}
PIECE_TRAIN, PIECE_VAL = ('trainp', 'trainp_loop'), ('valp', 'valp_loop')
PIECE_DRAW = dict(sizes=(0.5, 0.25), kmin=1)
PIECE_PER_RUN = 18
PIECE_SECONDS_PER_RUN = 690 + 700        # estimate: the 15 out-of-loop runs of job 27590366 took 10300 s of marches
#                                          (687 s / run) + 10464 s of 18 Newton targets (698 s / run) on an L40S
EXCLUDE = 'SLABp'                                       # as 66884ca4 (famfilter default, ruling (i) of 30 Oct)
ARMS = ('A', 'B', 'C', 'P')
ARM_NAME = {'A': 'n2rt_A_newdata', 'B': 'n2rt_B_inputs', 'C': 'n2rt_C_lossweight', 'P': 'n2rt_P_pieces',
            'BP': 'n2p_BP_inputs_pieces'}                # BP: the n2p job's arm (ml3d/g7/n2p.py; not an n2rt arm)
ARM_WORDS = {'A': 'new data only (same inputs, loss and size as the previous in-loop net)',
             'B': 'new data + new inputs (previous applied update, per-field scale ratios, progress)',
             'C': 'new data + new inputs + loss weighted toward pass 0 and q >= 0.9',
             'P': 'new data + the halves piece records (dt/2, dt/4 pieces, one-step map, k >= 1); inputs, loss and size '
                  'of arm A',
             'BP': 'arm B (new data + new inputs) + the halves piece records and the coverage records (n2p)'}


def piece_data_on():
    v = os.environ.get('N2RT_PIECE_DATA', 'off')
    if v not in ('off', 'on'):
        raise SystemExit('N2RT_PIECE_DATA=%r: off or on' % v)
    return v == 'on'
EPOCHS = 20
C_W0, C_WQ, C_QCUT = 3.0, 3.0, 0.9
GATE_MIN = 5
PASS_BANDS = ((0, 0), (1, 6), (7, KMAX_NEW))
RHO_ID_TOL = 1e-9
STEP0_BATCH = 8
HOT_EV_TOL = 0.02                       # pre-registered (review 6): no HOT regression = every old-val HOT (case, dt) cell
#                                         EV_arm >= EV_66884ca4 - HOT_EV_TOL (reported; it does not stop the job)
RATIO = slice(29, 34)                    # the 5 ratio channels of the 35 (23 + 5 D_prev + 1 known, then 5 ratios, progress)


def say(msg):
    print('[n2rt %s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def register(splits=None, cfl=None):
    """the campaign's splits and rungs in the data lane's registries (data.EXTRA_SPLITS / EXTRA_CFL)"""
    from ml3d.g7 import data as D
    D.EXTRA_SPLITS.update(SPLITS if splits is None else splits)
    if splits is None:
        D.EXTRA_SPLITS.update(PIECE_SPLITS)
    D.EXTRA_CFL.update(CFL_EXT if cfl is None else cfl)
    D.set_variant('picard')
    return D


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify_warm(d, want=WARM_SHA):
    """(ok, why): the warm-start net's weights are exactly 66884ca4 and its manifest is the 23-channel g7 Picard net"""
    from ml3d.g7 import features as F
    wp, mp = os.path.join(d, 'weights.pkl'), os.path.join(d, 'manifest.json')
    if not (os.path.isfile(wp) and os.path.isfile(mp)):
        return False, 'missing weights.pkl / manifest.json in %s' % d
    got = sha256_file(wp)
    if got != want:
        return False, 'weights.pkl sha256 %s, not %s' % (got, want)
    m = json.load(open(mp))
    probs = []
    if m.get('complete') is not True:
        probs.append('not complete')
    if m.get('variant') != 'picard':
        probs.append('variant %r' % m.get('variant'))
    if m.get('features_version') != F.FEATURES_VERSION or int(m.get('cin', -1)) != len(F.N2_CHANNELS):
        probs.append('features %r / cin %r' % (m.get('features_version'), m.get('cin')))
    if m.get('weights_sha256') not in (None, want):
        probs.append('manifest weights_sha256 %r' % m.get('weights_sha256'))
    if not m.get('consts'):
        probs.append('no constants')
    return not probs, '; '.join(probs) or 'ok'


# ------------------------------------------------------------------------------------------------ data
def generate(split, case, root, warm=None, want_sha=WARM_SHA):
    """one case of a new split, every rung (the data lane's generate, campaign settings).  A '_loop' split runs with the
    warm-start net in the loop (sha verified first)."""
    D = register()
    loop = split.endswith('_loop')
    if loop:
        ok, why = verify_warm(warm, want_sha)
        if not ok:
            raise SystemExit('STOP: the loop net %s: %s' % (warm, why))
    elif warm is not None:
        raise SystemExit('REFUSED: --warm writes the in-loop records; pass a _loop split')
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
    if D.base_split(split) in PIECE_SPLITS:              # piece data (prepared, off by default)
        if not piece_data_on():
            raise SystemExit('REFUSED: %s is the piece data (N2RT_PIECE_DATA=on to generate it; Sanaa decides)' % split)
        opts = dict(fallback_schedule='halves', substep_net='on') if loop else dict(fallback_schedule='halves')
        D.generate(root, split, case, 'picard', warm if loop else None, 'g7', train_draw='thirds', kmax=KMAX_NEW,
                   sub_per_run=PIECE_PER_RUN, rec_extras=True, scheme_opts=opts, piece_draw=PIECE_DRAW, per_run=0)
        return
    D.generate(root, split, case, 'picard', warm if loop else None, 'g7', train_draw='qquota' if loop else 'thirds',
               kmax=KMAX_NEW, sub_per_run=0, rec_extras=True)


def iter_piece_records(root, split):
    """the drawn piece records (s_<j>.npz) of a piece split, one dict at a time, labelled as data.iter_passes labels a
    record (no rebuild: a piece record is a one-step pass k >= 1, never a three-step pass 0)"""
    D = register()
    for case, lab, dd, m in D.runs(root, split) or []:
        if m.get('piece_draw') is None:
            raise ValueError('%s: not a piece run (no piece_draw in its meta)' % dd)
        for j in range(int(m.get('n_selected_sub', 0) or 0)):
            r = D.read_row(os.path.join(dd, 's_%d.npz' % j))
            r.update(case=case, label=lab, N=int(np.shape(r['u'])[-1]), split=split, Nt=m['Nt'], dt=m['dt'],
                     family=m.get('family'), data_rule=m.get('data_rule'), pos=j)
            yield r


def check_pieces(split, root, want_sha=WARM_SHA):
    """the gate of a piece split: every run finished, drawn under the piece rule (halves; substep_net 'on' + 66884ca4
    in a _loop split), every drawn record a fallback piece pass of the asked sizes with k >= 1, finite arrays, q_in
    present, a target only where a root was found; the share gates as data.ratio_gates (>= MIN_RATIO_DENOM)"""
    D = register()
    loop = split.endswith('_loop')
    want = ['%s/%s' % (c, l) for c, l, _ in D.labels(split)]
    rep = dict(split=split, runs=0, finished=0, records=0, with_target=0, no_root=0, no_root_accepted=0, accepted=0,
               newton_unconverged=0, with_target_three=0, per_size={}, problems=[])
    for case, lab, dd, m in D.runs(root, split) or []:
        rep['runs'] += 1
        rep['finished'] += int(bool(m.get('finished')))
        if not m.get('finished'):
            rep['problems'].append('%s: run not finished (%s)' % (dd, m.get('fail')))
        so = m.get('scheme_opts') or {}
        if so.get('fallback_schedule') != 'halves' or (so.get('substep_net') == 'on') != loop:
            rep['problems'].append('%s: scheme options %r' % (dd, so))
        if loop and (m.get('loop_net') or {}).get('weights_sha256') != want_sha:
            rep['problems'].append('%s: loop net %r' % (dd, (m.get('loop_net') or {}).get('weights_sha256')))
        if json.loads(json.dumps(m.get('piece_draw'))) != json.loads(json.dumps(PIECE_DRAW)):
            rep['problems'].append('%s: piece draw %r' % (dd, m.get('piece_draw')))
        if not os.path.isfile(os.path.join(dd, 'norm_w.npy')):
            rep['problems'].append('%s: no norm_w.npy' % dd)
    for r in iter_piece_records(root, split):
        if int(r['k']) > 0 and 'D_prev' not in r:
            rep['problems'].append('%s/%s s_%d: k %d without D_prev' % (r['case'], r['label'], r['pos'], int(r['k'])))
        rep['records'] += 1
        rep['accepted'] += int(r.get('accepted', 0))
        f = os.path.join(D.sdir(root, split), r['case'], r['label'], 's_%d.npz' % r['pos'])
        bad = [k for k in D.ARRAYS if r.get(k) is not None and not np.all(np.isfinite(r[k]))]
        if not D.piece_ok(r, PIECE_DRAW):
            bad.append('not a piece pass of %s (kind %r, sub_kind %r, k %r, h %r / %r)' % (
                PIECE_DRAW, r.get('kind'), r.get('sub_kind'), r.get('k'), r.get('h'), r.get('parent_dt')))
        if r.get('q_in') is None:
            bad.append('no q_in')
        if r.get('has_target'):
            rep['with_target'] += 1
            if float(r.get('newton_L_not_at_iterate', 0.0)) == 1.0:     # as data.check: a one-step pass with L not
                rep['newton_L_not_at_iterate'] = rep.get('newton_L_not_at_iterate', 0) + 1   # at its iterate has no
            else:                                                        # x_N (the Picard target u* is kept)
                rep['with_target_three'] += 1            # the Newton share gate's denominator (here: the piece records)
                rep['newton_unconverged'] += int(float(r.get('newton_ok', 1.0)) != 1.0)
            if 'ustar' not in r:
                bad.append('has_target but no ustar')
        else:
            rep['no_root'] += 1
            rep['no_root_accepted'] += int(r.get('accepted', 0))
            if any(k in r for k in D.TARGET_KEYS):
                bad.append('a target key without a root (L010)')
        sz = 'h/dt=%g' % round(float(r['h']) / float(r['parent_dt']), 6)
        b = rep['per_size'].setdefault(sz, {})
        pb = pass_band(r['k'])
        b[pb] = b.get(pb, 0) + 1
        if bad:
            rep['problems'].append('%s: %s' % (f, bad))
    if rep['runs'] != len(want):
        rep['problems'].append('%d run folders, %d expected' % (rep['runs'], len(want)))
    if rep['with_target'] == 0:
        rep['problems'].append('no piece record with a target')
    D.ratio_gates(rep)
    return not rep['problems'], rep


def case_done(split, case, root):
    """True iff every rung of the case is a finished, drawn run of the split's chain (data.generate_run would skip it);
    no jax (the stage script's SKIP line, the dry run)"""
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


def check(split, root, want_sha=WARM_SHA):
    """the data lane's stage gate + the campaign's: kmax 20, the n2rt record extras, the loop net = 66884ca4, D_(k-1)
    stored on every k > 0 record, norm weights present"""
    D = register()
    if D.base_split(split) in PIECE_SPLITS:
        return check_pieces(split, root, want_sha)
    ok, rep = D.check(root, split, 'picard', 'g7', train_draw=('qquota' if split.endswith('_loop') else None))
    probs = list(rep['problems'])
    for case, lab, dd, m in D.runs(root, split) or []:
        if int(m.get('kmax', -1)) != KMAX_NEW:
            probs.append('%s: kmax %r' % (dd, m.get('kmax')))
        if not (m.get('n2rt') or {}).get('rec_extras'):
            probs.append('%s: no n2rt record extras' % dd)
        if not os.path.isfile(os.path.join(dd, 'norm_w.npy')):
            probs.append('%s: no norm_w.npy' % dd)
        if split.endswith('_loop') and (m.get('loop_net') or {}).get('weights_sha256') != want_sha:
            probs.append('%s: loop net %r' % (dd, (m.get('loop_net') or {}).get('weights_sha256')))
        if not split.endswith('_loop') and m.get('loop_net'):
            probs.append('%s: a net in an out-of-loop run' % dd)
        for j in range(int(m.get('n_selected', 0) or 0)):
            with np.load(os.path.join(dd, 'r_%d.npz' % j), allow_pickle=False) as z:
                k = int(json.loads(str(z['_scalars']))['k'])
                if k > 0 and 'D_prev' not in z.files:
                    probs.append('%s r_%d: k %d without D_prev' % (dd, j, k))
    rep['problems'] = probs
    return not probs, rep


def pass_band(k):
    for lo, hi in PASS_BANDS:
        if lo <= int(k) <= hi:
            return 'k%d-%d' % (lo, hi) if lo != hi else 'k%d' % lo
    return 'k>%d' % KMAX_NEW


def counts(root, out=None):
    """drawn records per (split, case, dt, pass band, in / out of loop): read, with target, trainable (train.keep_record)"""
    D = register()
    from ml3d.g7 import train as T
    rows = {}
    for sp in NEW_TRAIN + NEW_VAL + PIECE_TRAIN + PIECE_VAL:
        piece = D.base_split(sp) in PIECE_SPLITS
        for case, lab, dd, m in D.runs(root, sp) or []:
            n_ = int(m.get('n_selected_sub' if piece else 'n_selected', 0) or 0)
            for j in range(n_):
                with np.load(os.path.join(dd, '%s_%d.npz' % ('s' if piece else 'r', j)), allow_pickle=False) as z:
                    sc = json.loads(str(z['_scalars']))
                pb = pass_band(sc['k']) + ((' piece h/dt=%g' % round(float(sc['h']) / float(sc['parent_dt']), 6))
                                           if piece else '')
                key = (sp, case, lab, float(m['dt']), pb, 'in loop' if sp.endswith('_loop') else 'out of loop')
                c = rows.setdefault(key, dict(drawn=0, with_target=0, accepted=0, rejected=0))
                c['drawn'] += 1
                c['with_target'] += int(bool(sc.get('has_target')))
                c['accepted' if int(sc.get('accepted', 0)) else 'rejected'] += 1
    tab = [dict(split=k[0], case=k[1], rung=k[2], dt=k[3], pass_band=k[4], loop=k[5], **v) for k, v in sorted(rows.items())]
    if out:
        _wjson(out, dict(spec=SPEC, rows=tab, kmax=KMAX_NEW))
        md = ['# New records per (split, case, dt, pass band, in / out of loop)', '',
              '| split | case | rung | dt | pass band | loop | drawn | with root | accepted attempt | rejected attempt |',
              '|---|---|---|---|---|---|---|---|---|---|']
        md += ['| %s | %s | %s | %.4g | %s | %s | %d | %d | %d | %d |' % (r['split'], r['case'], r['rung'], r['dt'],
                                                                          r['pass_band'], r['loop'], r['drawn'],
                                                                          r['with_target'], r['accepted'], r['rejected'])
               for r in tab]
        with open(out[:-5] + '.md' if out.endswith('.json') else out + '.md', 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(md) + '\n')
    return tab


def _wjson(p, obj):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p + '.tmp', 'w') as fh:
        json.dump(obj, fh, indent=1, default=_jd)
    os.replace(p + '.tmp', p)


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ------------------------------------------------------------------------------------------------ the loaded pool
def D_prev_of(r, loop_split):
    """(D_(k-1) array or None, known): pass 0 -> (None, True); a stored D_prev -> (it, True); an out-of-loop record (no net
    in its loop: D = d) -> (dup_prev, True); an earlier in-loop record without a stored D_prev -> (None, False)"""
    if int(r['k']) == 0:
        return None, True
    if r.get('D_prev') is not None:
        return r['D_prev'], True
    if not loop_split:
        return r['dup_prev'], True
    return None, False


class Pool:
    """the records of one load, float32: X (n, 35, N, N, N) = the 23 trainer channels (train.n2_record, the parent's
    constants) + the 12 arm-B channels with the RAW ratios in channels RATIO (standardised by set_aux); Y (n, 5, ...);
    rows = per-record labels; full = float64 arrays of the held-out / new validation records (rho_k)"""

    def __init__(self):
        self.X, self.Y, self.rows, self.full = [], [], [], {}


def load_pool(groups, consts, keep_full=False, log=sys.stdout, src_of=None):
    """groups = [(root, split, kmax, label)]; every record through famfilter (SLABp out) and train.n2_record (the trainer's
    filter, channels and target: L004); returns a Pool.  src_of (n2p, 2 Nov; None = as before): f(root, split, kmax,
    label) -> (record iterator, is_piece) or None (= the default source of that group)"""
    from ml3d.g7 import data as D, famfilter as FF, features as F, train as T
    excl = FF.parse(EXCLUDE)
    P = Pool()
    fcount = {}
    drop = {}
    for root, sp, km, lab in groups:
        loop = sp.endswith('_loop')
        nw = {}
        piece = D.base_split(sp) in PIECE_SPLITS
        alt = src_of(root, sp, km, lab) if src_of is not None else None
        if alt is not None:
            src, piece = alt
        else:
            src = iter_piece_records(root, sp) if piece else D.iter_passes(sp, root, None, D.PER_RUN, km, D.SEED)
        for r in FF.filtered(src, excl, fcount):
            if piece:                                    # the trainer's filter: sub-step records ON for the piece
                keep_ss = T.SUBSTEPS[0]                  # groups only (train.SUBSTEPS, ruling f's ablation switch)
                T.SUBSTEPS[0] = True
                try:
                    o = T.n2_record(r, consts, km, 'picard')
                finally:
                    T.SUBSTEPS[0] = keep_ss
            else:
                o = T.n2_record(r, consts, km, 'picard')
            if o[0] != 'keep':
                drop[o[0]] = drop.get(o[0], 0) + 1
                continue
            _, x32, y32, q, n = o
            Dp, known = D_prev_of(r, loop)
            ex = F.extra_channels(r['dup'], Dp, known, r['u'], r['un'], int(r['k']), aux=(np.zeros(5), np.ones(5)), xp=np)
            ex32 = T._cast32(ex)
            if ex32 is None:
                drop['nonfinite_extra'] = drop.get('nonfinite_extra', 0) + 1
                continue
            sd = np.maximum(np.max(np.abs(r['dup']), axis=(1, 2, 3)), 1e-300)
            s = max(float(q), 1e-3) * sd
            P.X.append(np.concatenate([x32, ex32], axis=0))
            P.Y.append(y32)
            dd = os.path.join(D.sdir(root, sp), r['case'], r['label'])
            if dd not in nw:
                f = os.path.join(dd, 'norm_w.npy')
                nw[dd] = np.load(f) if os.path.isfile(f) else None
            i = len(P.rows)
            P.rows.append(dict(group=lab, split=sp, case=r['case'], label=r['label'], family=FF.family_of(r),
                               dt=float(r['dt']), k=int(r['k']), q=float(q), kind=r.get('kind', 'three'),
                               accepted=int(r.get('accepted', 0)), loop=bool(loop), D_known=bool(known), s=s.tolist(),
                               e_k=r.get('e_k'), q_exact=r.get('q_exact'), held_out=(r['case'], r['label']) in HELD_OUT
                               and sp in NEW_VAL, N=int(n),
                               # n2p (record labels only, read by its diagnostic): the gate secant, the net flag, the
                               # attempt / piece identity, the piece's size and target kind, the audit ratio
                               q_phi=r.get('q_phi'), net_on=int(r.get('net_on', 0) or 0), t_step=r.get('t_step'),
                               attempt=r.get('attempt'), piece_seq=r.get('piece_seq'), h=float(r['h']),
                               parent_dt=r.get('parent_dt'), target_kind=r.get('target_kind'),
                               audit_r=r.get('audit_r')))
            if keep_full and lab in ('new val', 'piece val') and nw[dd] is not None and 'ustar' in r:
                P.full[i] = dict(u=np.asarray(r['u']), dup=np.asarray(r['dup']), ustar=np.asarray(r['ustar']), w=nw[dd])
        say('loaded %s/%s (kmax %d): %d records so far' % (root, sp, km, len(P.rows)))
    print('n2rt pool: dropped %s; family filter %s' % (drop, fcount), file=log, flush=True)
    P.drop, P.fcount = drop, fcount
    return P


def aux_stats(P, idx):
    """(mu, sd) of the 5 raw ratio channels (RATIO) over the records idx (per record: the channel is constant in space)"""
    R = np.array([P.X[i][RATIO, 0, 0, 0].astype(np.float64) for i in idx])
    return R.mean(0), R.std(0) + 1e-12


def set_aux(P, aux):
    """standardise the ratio channels (RATIO) in place: (raw - mu) / sd (the run-time builder's aux rule)"""
    mu, sd = np.asarray(aux[0], np.float64), np.asarray(aux[1], np.float64)
    for x in P.X:
        x[RATIO] = ((x[RATIO].astype(np.float64) - mu[:, None, None, None]) / sd[:, None, None, None]).astype(np.float32)


def weights(rows, arm):
    """the per-record loss weight before normalisation: train.record_weight(q) (66884ca4's rule); arm C x C_W0 on pass 0
    and x C_WQ on q_in >= C_QCUT"""
    from ml3d.g7 import train as T
    w = T.record_weight([r['q'] for r in rows])
    if arm == 'C':
        w = w * np.array([(C_W0 if r['k'] == 0 else 1.0) * (C_WQ if r['q'] >= C_QCUT else 1.0) for r in rows])
    return w


# ------------------------------------------------------------------------------------------------ nets
def arm_net(arm, warm):
    """the arm's start: A = 66884ca4 itself (same shape); B, C = 66884ca4 + 12 zero-weight inputs"""
    from ml3d.g7 import features as F, models as Mo
    parent = Mo.load_net(warm)
    if arm in ('A', 'P'):
        net = Mo.Net(parent.spec, [(W.copy(), b.copy()) for W, b in parent.params], dict(parent.meta, name=ARM_NAME[arm]),
                     parent.d, parent.form)
    else:
        net = Mo.extend_inputs(parent, F.NX, F.FEATURES_VERSION_X, name=ARM_NAME[arm])
    return parent, net


def step0_assert(parent, net, X23, X35):
    """the step-0 equality (spec item 1): the arm's net at its start reproduces 66884ca4 EXACTLY (difference 0) on the
    batch; returns (max |difference|, n); a non-zero difference STOPs"""
    diffs = []
    for a, b in zip(X23, X35):
        y0 = parent.infer(a)
        y1 = net.infer(b if net.split0 is not None else a)
        diffs.append(float(np.max(np.abs(y1 - y0))))
    d = max(diffs) if diffs else float('nan')
    if not (len(diffs) and d == 0.0):
        raise SystemExit('STOP: step-0 equality failed for %s: max |difference| %r over %d records' % (net.name, d, len(diffs)))
    return d, len(diffs)


def train_forward_gap(parent, net, X23, X35):
    """max |difference| between the parent's inference and the arm's TRAINING forward (models.forward over all cin
    channels in one convolution, as train.fit starts from): float32 rounding only (reported beside the exact assert)"""
    if net.split0 is None:
        return 0.0 if net.params is not None and all(np.array_equal(a[0], b[0]) for a, b in zip(net.params,
                                                                                                 parent.params)) else \
            float('nan')
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    Pj = [(jnp.asarray(W), jnp.asarray(b)) for W, b in net.params]
    g = 0.0
    for a, b in zip(X23, X35):
        y0 = parent.infer(a)
        y1 = np.asarray(Mo.forward(Pj, jnp.asarray(b[None], jnp.float32), net.spec, net.d, net.form)[0], np.float64)
        g = max(g, float(np.max(np.abs(y1 - y0))))
    return g


def hot_check(rep_parent, rep_arm, out=None):
    """the pre-registered HOT no-regression check (review 6): per old-val HOT (split, case, dt) cell, EV_arm >= EV_parent
    - HOT_EV_TOL; reported, never a stop"""
    def cells(rep):
        c = {}
        for r in rep['records']:
            if r['family'] == 'HOT' and r['group'] == 'old val':
                c.setdefault((r['split'], r['case'], r['dt']), []).append(r)
        return c
    ev = lambda rs: float(1 - np.mean([x['res'] for x in rs]) / np.mean([x['tot'] for x in rs])) if rs and np.mean(
        [x['tot'] for x in rs]) > 0 else float('nan')     # noqa: E731
    cp, ca = cells(rep_parent), cells(rep_arm)
    rows = [dict(split=k[0], case=k[1], dt=k[2], n=len(ca.get(k, [])), EV_parent=ev(cp.get(k, [])), EV_arm=ev(ca.get(k, [])))
            for k in sorted(set(cp) | set(ca))]
    for r in rows:
        r['no_regression'] = bool(np.isfinite(r['EV_arm']) and np.isfinite(r['EV_parent']) and
                                  r['EV_arm'] >= r['EV_parent'] - HOT_EV_TOL)
    g = dict(rule='EV_arm >= EV_66884ca4 - %g on every old-val HOT cell' % HOT_EV_TOL, cells=rows,
             all_ok=bool(rows) and all(r['no_regression'] for r in rows))
    if out:
        _wjson(out, g)
    return g


def _wnorm(a, w):
    return math.sqrt(max(float(np.sum((w * w) * a * a)), 0.0))


def validate(P, idx, net, cin, which, out, log=sys.stdout, weights_sha256=None):
    """the validation tables of one net on the records idx (val of the pool): per record EV parts; on records with full
    arrays rho_k plain and with the net (identity-checked against the stored e_k / q_exact).  Writes <out>.json / .md"""
    from ml3d.g7 import train as T
    recs = []
    n_id_bad = 0
    for i in idx:
        r = P.rows[i]
        x = P.X[i][:cin]
        y = P.Y[i].astype(np.float64)
        p = net.infer(x)
        res, tot = float(np.mean((p - y) ** 2)), float(np.mean(y ** 2))
        row = dict({k: r[k] for k in ('group', 'split', 'case', 'label', 'family', 'dt', 'k', 'q', 'kind', 'accepted',
                                      'loop', 'held_out', 'D_known')}, res=res, tot=tot,
                   eps=float(np.sqrt(res / tot)) if tot > 0 else float('nan'),
                   amp=float(np.sqrt(float(np.mean(p ** 2)) / tot)) if tot > 0 else float('nan'))
        if i in P.full:
            f = P.full[i]
            s = np.asarray(r['s'])[:, None, None, None]
            e = _wnorm(f['u'] - f['ustar'], f['w'])
            e1 = _wnorm(f['u'] + f['dup'] - f['ustar'], f['w'])
            en = _wnorm(f['u'] + f['dup'] + s * p - f['ustar'], f['w'])
            ok = (r['e_k'] is not None and r['q_exact'] is not None and e > 0 and
                  abs(e - float(r['e_k'])) <= RHO_ID_TOL * max(e, 1e-300) and
                  abs(e1 / e - float(r['q_exact'])) <= RHO_ID_TOL * max(e1 / e, 1e-300))
            n_id_bad += int(not ok)
            row.update(e_k=e, rho_plain=e1 / e if e > 0 else float('nan'), rho_net=en / e if e > 0 else float('nan'),
                       rho_identity_ok=bool(ok))
        recs.append(row)
    cells = {}
    for r in recs:
        band = next(('q[%s,%s)' % (lo, hi) for lo, hi in T.BANDS_ALL if lo <= r['q'] < hi), None)
        if band is None:
            raise ValueError('n2rt validate: q %r in no band' % r['q'])
        r['q_band'] = band
        cells.setdefault((r['split'], r['case'], r['dt'], r['k'], band), []).append(r)
    table = [dict(split=k[0], case=k[1], dt=k[2], k=k[3], q_band=k[4], **_agg(rs)) for k, rs in sorted(cells.items())]
    pb = {}
    for r in recs:
        pb.setdefault((r['split'], r['case'], r['dt'], pass_band(r['k'])), []).append(r)
    by_pass_band = [dict(split=k[0], case=k[1], dt=k[2], pass_band=k[3], **_agg(rs)) for k, rs in sorted(pb.items())]
    fb = {}
    for r in recs:
        fb.setdefault((r['group'], r['family'], r['q_band']), []).append(r)
    by_family_band = [dict(group=k[0], family=k[1], q_band=k[2], **_agg(rs)) for k, rs in sorted(fb.items())]
    finite = all(t['EV'] is not None and np.isfinite(t['EV']) for t in table)
    rep = dict(spec=SPEC, which=which, model=getattr(net, 'name', None), weights_sha256=weights_sha256,
               n_records=len(recs), cells=table,
               by_pass_band=by_pass_band, by_family_band_footnote=by_family_band, finite=finite,
               rho_identity_failed=n_id_bad, ok=bool(table) and finite and n_id_bad == 0, records=recs)
    _wjson(out + '.json', rep)
    md = ['# A-priori validation: %s' % which, '',
          'Per (split, case, dt, pass k, q band); never pooled. EV = explained variance of the target; eps = |net - y| / |y| '
          '(1 = the zero net); a = |net| / |y|. rho = true per-pass contraction |u_k + d_k + c_k - u*| / |u_k - u*| (scheme '
          'norm, u* = full-Jacobian Newton root), median; plain = no correction (c = 0). rho on the new records only (the '
          'old records carry no norm weights). Identity check (stored e_k, q_exact) failures: %d.' % n_id_bad, '',
          '| split | case | dt | pass k | q band | n | EV | eps median | a median | rho plain median | rho net median |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    md += ['| %s | %s | %.4g | %d | %s | %d | %s | %.3g | %.3g | %s | %s |' % (
        t['split'], t['case'], t['dt'], t['k'], t['q_band'], t['n'], _f(t['EV']), t['eps_median'], t['amp_median'],
        _f(t['rho_plain_median']), _f(t['rho_net_median'])) for t in table]
    md += ['', '## Per (split, case, dt, pass band) (after the full table)', '',
           '| split | case | dt | pass band | n | EV | eps median | rho plain median | rho net median |',
           '|---|---|---|---|---|---|---|---|---|']
    md += ['| %s | %s | %.4g | %s | %d | %s | %.3g | %s | %s |' % (
        t['split'], t['case'], t['dt'], t['pass_band'], t['n'], _f(t['EV']), t['eps_median'], _f(t['rho_plain_median']),
        _f(t['rho_net_median'])) for t in by_pass_band]
    md += ['', 'Footnote (pooled per group, family, q band; reference only): ' + json.dumps(
        [(t['group'], t['family'], t['q_band'], t['n'], t['EV']) for t in by_family_band])]
    with open(out + '.md', 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(md) + '\n')
    print('n2rt validate %s: %d records, %d cells, identity failures %d, ok %s' % (which, len(recs), len(table), n_id_bad,
                                                                                   rep['ok']), file=log, flush=True)
    return rep


def _f(x):
    return 'n/a' if x is None or not np.isfinite(x) else '%.3f' % x


def _agg(rs):
    res = np.array([x['res'] for x in rs])
    tot = np.array([x['tot'] for x in rs])
    rp = [x['rho_plain'] for x in rs if x.get('rho_plain') is not None and np.isfinite(x['rho_plain'])]
    rn = [x['rho_net'] for x in rs if x.get('rho_net') is not None and np.isfinite(x['rho_net'])]
    return dict(n=len(rs), EV=float(1 - res.mean() / tot.mean()) if tot.mean() > 0 else None,
                eps_median=float(np.median([x['eps'] for x in rs])), amp_median=float(np.median([x['amp'] for x in rs])),
                q_median=float(np.median([x['q'] for x in rs])),
                rho_plain_median=float(np.median(rp)) if rp else None, rho_net_median=float(np.median(rn)) if rn else None,
                n_rho=len(rn))


def gate(rep_parent, rep_a, out=None):
    """spec item 9: STOP B and C unless A's late-pass (k > 6) EV beats 66884ca4's in every decidable held-out cell (>=
    GATE_MIN records with k > 6, in- and out-of-loop together) and at least one cell is decidable (L026: no decidable cell
    = STOP, never a pass)"""
    def late(rep):
        c = {}
        for r in rep['records']:
            if r['held_out'] and r['k'] > KMAX_OLD:
                c.setdefault((r['case'], r['dt']), []).append(r)
        return c
    cp, ca = late(rep_parent), late(rep_a)
    rows = []
    for key in sorted(set(cp) | set(ca)):
        p_, a_ = cp.get(key, []), ca.get(key, [])
        n = min(len(p_), len(a_))
        ev = lambda rs: float(1 - np.mean([x['res'] for x in rs]) / np.mean([x['tot'] for x in rs])) if rs and np.mean(
            [x['tot'] for x in rs]) > 0 else float('nan')     # noqa: E731
        evp, eva = ev(p_), ev(a_)
        dec = n >= GATE_MIN                              # review 2: a NaN never makes a cell undecidable
        rows.append(dict(case=key[0], dt=key[1], n=n, EV_parent=evp, EV_A=eva, decidable=bool(dec),
                         parent_finite=bool(np.isfinite(evp)),
                         A_better=bool(dec and np.isfinite(evp) and np.isfinite(eva) and eva > evp)))
    dec = [r for r in rows if r['decidable']]
    ok = bool(dec) and all(r['A_better'] for r in dec) and all(r['parent_finite'] for r in dec)
    g = dict(spec=SPEC, rule='STOP B and C unless A late-pass (k > %d) EV > 66884ca4 in every decidable held-out cell '
             '(>= %d records), at least one decidable' % (KMAX_OLD, GATE_MIN), cells=rows, n_decidable=len(dec),
             verdict='PASS' if ok else 'STOP', ok=ok)
    if out:
        _wjson(out, g)
    return g


# ------------------------------------------------------------------------------------------------ the training stage
def train(arms, old_root, new_root, models, warm, out, epochs=EPOCHS, log=sys.stdout, stop_after=None, old_groups=None,
          want_sha=WARM_SHA):
    """load once (old pool kmax 6 + new records kmax 20, slab out), then per arm in order: start net, step-0 assert, fit
    (train.fit, resumable), save, validate; 66884ca4 validated once; after A the pre-registered gate (B and C stop unless
    it passes).  A complete arm (manifest complete + validation written) is skipped on a rerun."""
    from ml3d.g7 import features as F, models as Mo, train as T
    ok, why = verify_warm(warm, want_sha)
    if not ok:
        raise SystemExit('STOP: warm start %s: %s' % (warm, why))
    register()
    os.makedirs(out, exist_ok=True)
    parent = Mo.load_net(warm)
    consts = (np.asarray(parent.meta['consts'][0], np.float64), np.asarray(parent.meta['consts'][1], np.float64))
    og = old_groups if old_groups is not None else OLD_TRAIN
    groups = ([(old_root, s, KMAX_OLD, 'old train') for s in og] + [(new_root, s, KMAX_NEW, 'new train') for s in NEW_TRAIN]
              + [(old_root, s, KMAX_OLD, 'old val') for s in (OLD_VAL if old_groups is None else
                                                              tuple(x.replace('train', 'val') for x in og))]
              + [(new_root, s, KMAX_NEW, 'new val') for s in NEW_VAL])
    if 'P' in arms:                                      # arm P: the piece records (prepared; N2RT_PIECE_DATA=on)
        if not piece_data_on():
            raise SystemExit('STOP: arm P needs the piece data (N2RT_PIECE_DATA=on); it is OFF')
        groups += ([(new_root, s, KMAX_NEW, 'piece train') for s in PIECE_TRAIN] +
                   [(new_root, s, KMAX_NEW, 'piece val') for s in PIECE_VAL])
    P = load_pool(groups, consts, keep_full=True, log=log)
    itr = [i for i, r in enumerate(P.rows) if r['group'] in ('old train', 'new train')]
    itr_piece = [i for i, r in enumerate(P.rows) if r['group'] == 'piece train']
    iva = [i for i, r in enumerate(P.rows) if r['group'] in ('old val', 'new val')]   # every arm, P on or off (review 2 Nov)
    iva_piece = [i for i, r in enumerate(P.rows) if r['group'] == 'piece val']
    if not itr or not iva:
        raise SystemExit('STOP: empty train (%d) or validation (%d) set' % (len(itr), len(iva)))
    Ns = sorted({P.rows[i]['N'] for i in itr + iva})
    if len(Ns) != 1:
        raise SystemExit('STOP: records of several grid sizes %s (one group expected)' % Ns)
    NG = Ns[0]
    aux = aux_stats(P, itr)
    set_aux(P, aux)
    pool_info = dict(n_train=len(itr), n_train_piece=len(itr_piece), n_val=len(iva), dropped=P.drop,
                     family_filter=P.fcount,
                     groups=[dict(root=g[0], split=g[1], kmax=g[2], label=g[3]) for g in groups],
                     n_by_group={g[3]: sum(1 for r in P.rows if r['group'] == g[3]) for g in groups},
                     D_unknown_train=sum(1 for i in itr if not P.rows[i]['D_known']), aux_consts=[aux[0].tolist(),
                                                                                               aux[1].tolist()])
    _wjson(os.path.join(out, 'pool.json'), pool_info)
    say('pool: %d train, %d val records; D_prev unknown on %d train records' % (len(itr), len(iva),
                                                                               pool_info['D_unknown_train']))
    reps = {}
    vp = os.path.join(out, 'validation', 'parent_66884ca4')
    reps['parent'] = json.load(open(vp + '.json')) if os.path.exists(vp + '.json') else \
        validate(P, iva, parent, 23, 'previous in-loop net 66884ca4 (no slab)', vp, log, weights_sha256=want_sha)
    late = [i for i in iva if P.rows[i]['group'] == 'new val' and P.rows[i]['k'] > KMAX_OLD and P.rows[i]['D_known']]
    rest = [i for i in iva if i not in set(late[:STEP0_BATCH // 2])]
    b0 = (late[:STEP0_BATCH // 2] + rest)[:STEP0_BATCH]
    iva_es = [i for i in iva if P.rows[i]['group'] == 'old val']      # review 3: early stopping on the OLD val records
    if not iva_es:
        raise SystemExit('STOP: no old validation record for early stopping')
    for arm in arms:
        if arm in ('B', 'C'):
            gp = os.path.join(out, 'gate_after_A.json')
            if not os.path.exists(gp):
                raise SystemExit('STOP: arm %s needs the gate after arm A (run A first)' % arm)
            g = json.load(open(gp))
            if not g['ok']:
                say('arm %s: NOT RUN (pre-registered gate after A: %s)' % (arm, g['verdict']))
                continue
        d = os.path.join(models, ARM_NAME[arm])
        va_path = os.path.join(out, 'validation', 'arm_%s' % arm)
        cin = 23 if arm in ('A', 'P') else 23 + F.NX
        itr_arm = itr + (itr_piece if arm == 'P' else [])            # arm P = arm A + the piece records (one change)
        if os.path.exists(os.path.join(d, 'manifest.json')) and Mo.load_manifest(d).get('complete') is True:
            net = Mo.load_net(d)
            if sha256_file(os.path.join(d, 'weights.pkl')) != Mo.load_manifest(d).get('weights_sha256'):
                raise SystemExit('STOP: %s weights do not match their manifest' % d)
            say('arm %s: complete model exists (%s)' % (arm, d))
        else:
            _, net = arm_net(arm, warm)
            d0, n0 = step0_assert(parent, net, [P.X[i][:23] for i in b0], [P.X[i][:cin] for i in b0])
            dtr = train_forward_gap(parent, net, [P.X[i][:23] for i in b0], [P.X[i][:cin] for i in b0])
            msg = ('step-0 equality assert arm %s: %d records (%d new held-out past pass 6), max |difference| = %r '
                   '(exact, the run-time inference path); training forward (all %d channels in one convolution) max '
                   '|difference| %.3g (float32 rounding)' % (arm, n0, len([i for i in b0 if i in set(late)]), d0, cin, dtr))
            say(msg)
            _wjson(os.path.join(out, 'step0_assert_arm_%s.json' % arm), dict(arm=arm, n=n0, max_abs_difference=d0,
                                                                            train_forward_max_abs_difference=dtr,
                                                                            ok=True, text=msg))
            w = weights([P.rows[i] for i in itr_arm], arm)
            wv = weights([P.rows[i] for i in iva_es], arm)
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
                      stop_after=stop_after, parent_sha=want_sha, init_kind='n2rt_%s' % arm,
                      family_exclude=(EXCLUDE,))
            del G, Gv
            if r is None:
                return None
            best, ep, hist = r
            meta = dict(kind='N2', arch=parent.meta['arch'], cin=cin, cout=5, variant='picard',
                        features_version=F.FEATURES_VERSION if arm in ('A', 'P') else F.FEATURES_VERSION_X,
                        channels=F.N2_CHANNELS if arm in ('A', 'P') else F.N2X_CHANNELS,
                        consts=[consts[0].tolist(), consts[1].tolist()],
                        aux_consts=(None if arm in ('A', 'P') else [aux[0].tolist(), aux[1].tolist()]),
                        target='(u*-u^(k)-dup)/s, s = max(q,1e-3) max|dup| per field',
                        loss=('mse weighted by min(1, max(q,1e-2))' + ('' if arm != 'C' else
                              ' x %g on pass 0 x %g on q_in >= %g' % (C_W0, C_WQ, C_QCUT))),
                        arm=arm, arm_words=ARM_WORDS[arm], spec=SPEC,
                        warm_start=dict(parent=warm, weights_sha256=want_sha, consts='parent', epoch0_val=pv0),
                        data=dict(pool_info, loop=True, kmax_old=KMAX_OLD, kmax_new=KMAX_NEW, family_filter=EXCLUDE,
                                  pieces=(dict(splits=list(PIECE_TRAIN), draw=PIECE_DRAW, n=len(itr_piece))
                                          if arm == 'P' else None),
                                  early_stopping='old val + val_loop only (the held-out cells score the gate)',
                                  n_val_early_stopping=len(iva_es)),
                        recipe=dict(lr=lr, epochs=epochs, step_size=max(epochs // 3, 1), gamma=T.GAMMA, batch=32,
                                    patience=40, weight_decay=1e-6, rule='in-loop warm lr (LR / 3), EPOCHS fine-tune'),
                        epochs=epochs, best_epoch=ep, best_val=best, zero_net_val=zero, history=hist, seed=0,
                        precision='float32 params / forward (lax.Precision.HIGHEST), float64 features',
                        date=time.strftime('%Y-%m-%d %H:%M'), complete=True)
            Mo.save_net(d, net, meta)
            net = Mo.load_net(d)
            say('arm %s: best val %.4e (epoch %d) vs epoch-0 %.4e; saved %s' % (arm, best, ep, pv0, d))
        wsha = Mo.load_manifest(d)['weights_sha256']
        old_ = json.load(open(va_path + '.json')) if os.path.exists(va_path + '.json') else None
        reps[arm] = old_ if (old_ is not None and old_.get('weights_sha256') == wsha) else \
            validate(P, iva, net, cin, 'arm %s: %s' % (arm, ARM_WORDS[arm]), va_path, log, weights_sha256=wsha)
        hot_check(reps['parent'], reps[arm], os.path.join(out, 'hot_check_arm_%s.json' % arm))
        if iva_piece:                                    # the held-out halves pieces: their own tables (arm vs parent)
            for nm, nt, ci, sh in (('parent_66884ca4', parent, 23, want_sha), ('arm_%s' % arm, net, cin, wsha)):
                pp_ = os.path.join(out, 'validation_pieces', nm)
                if not os.path.exists(pp_ + '.json'):
                    reps['pieces_' + nm] = validate(P, iva_piece, nt, ci, 'held-out halves pieces: %s' % nm, pp_, log,
                                                    weights_sha256=sh)
        if arm == 'A' and not os.path.exists(os.path.join(out, 'gate_after_A.json')):     # decided once (resume: kept)
            g = gate(reps['parent'], reps['A'], os.path.join(out, 'gate_after_A.json'))
            say('pre-registered gate after A: %s (%d decidable held-out cells)' % (g['verdict'], g['n_decidable']))
    try:
        plots(out, reps)
    except Exception as e:                           # noqa: BLE001  review 8: a figure never stops the job (tables
        say('plots skipped (%s: %s)' % (type(e).__name__, e))    # stand alone)
    return reps


# ------------------------------------------------------------------------------------------------ plots (PNG, CAPTIONS.md)
SERIES = (('parent', 'previous in-loop net', '#555555'), ('A', 'new data only', '#0072B2'),
          ('B', 'new data + new inputs', '#E69F00'), ('C', 'new data + new inputs + weighted loss', '#009E73'))
FAM_WORDS = {'KH': 'Kelvin' + chr(0x2013) + 'Helmholtz', 'TGV': 'Taylor' + chr(0x2013) + 'Green vortex'}


def plots(out, reps):
    """per held-out cell: EV vs pass k and the median true contraction rho_k vs pass k, one line per net (+ plain Picard
    on the rho panel); PNG only, no annotations, captions in CAPTIONS.md"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pd = os.path.join(out, 'png')
    os.makedirs(pd, exist_ok=True)
    caps = ['# Captions', '']
    cells = sorted({(r['case'], r['dt']) for rep in reps.values() for r in rep['records'] if r['held_out']})
    for case, dt in cells:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        plain = None
        for key, lab, col in SERIES:
            rep = reps.get(key)
            if rep is None:
                continue
            by = {}
            for r in rep['records']:
                if r['held_out'] and r['case'] == case and r['dt'] == dt:
                    by.setdefault(r['k'], []).append(r)
            ks = sorted(by)
            ev = [1 - np.mean([x['res'] for x in by[k]]) / np.mean([x['tot'] for x in by[k]]) for k in ks]
            rn = [np.median([x['rho_net'] for x in by[k] if x.get('rho_net') is not None]) if any(
                x.get('rho_net') is not None for x in by[k]) else np.nan for k in ks]
            ax[0].plot(ks, ev, '-o', color=col, lw=2, ms=6, label=lab)
            ax[1].plot(ks, rn, '-o', color=col, lw=2, ms=6, label=lab)
            if plain is None:
                plain = (ks, [np.median([x['rho_plain'] for x in by[k] if x.get('rho_plain') is not None]) if any(
                    x.get('rho_plain') is not None for x in by[k]) else np.nan for k in ks])
        if plain is not None:
            ax[1].plot(plain[0], plain[1], '--s', color='#999999', lw=2, ms=6, label='plain Picard (no correction)')
        fam = case.split('_')[0]
        for a, yl in ((ax[0], 'explained variance of the pass target'), (ax[1], r'median true contraction $e_{k+1}/e_k$')):
            a.set_xlabel('pass $k$')
            a.set_ylabel(yl)
            a.grid(alpha=0.3)
        ax[1].legend(fontsize=8)
        fig.suptitle(r'%s point %s, $\Delta t$ = %.3g' % (FAM_WORDS.get(fam, fam), case.split('_', 1)[-1], dt))
        fig.tight_layout()
        fn = 'heldout_%s_dt%.4g.png' % (case, dt)
        fig.savefig(os.path.join(pd, fn), dpi=120)
        plt.close(fig)
        caps += ['## %s' % fn, '',
                 'Held-out cell %s, dt %.4g (records of the in-loop and the out-of-loop runs together). Left: explained '
                 'variance of the pass-correction target per pass k, per net (1 = perfect, 0 = no better than zero). Right: '
                 'median over records of the true contraction |u_k + d_k + c_k - u*| / |u_k - u*| (scheme norm, u* = the '
                 'Newton root of the step) with each net correction c_k, and with none (plain Picard). Numbers: '
                 'validation/*.md.' % (case, dt), '']
    with open(os.path.join(pd, 'CAPTIONS.md'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(caps) + '\n')


# ------------------------------------------------------------------------------------------------ acceptance (item 9)
COST_ARMS = {'A': 'picard_rtA', 'B': 'picard_rtB', 'C': 'picard_rtC', 'anderson': 'picard_anderson'}


def accept(c3d_out, out=None):
    """spec item 9: ACCEPT an arm if its completed-step cost (f-equivalents) < plain Picard's in >= 4 of the 8 cells with
    its error <= 1.5x plain.  Per cell: the means over the measured steps of the arm's own march (light items) and of plain
    Picard / Newton on the reused 27483236 items; error = |u - u_ref| (RK3 h_RK3 / 4 reference; comparable across the two
    marches).  Wall shown beside f."""
    CODE = os.path.join(SI, 'experiments', 'S5_3d', 'cost_like_1d', 'code')
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    import c3d_report as RP
    rows = RP.collect(c3d_out)
    per = {}
    for r in rows:
        it, pc = r['item'], r['priced'] or {}
        comp = pc.get('completed') or {}
        cell = it.get('cell')
        for m, x in comp.items():
            if r['arm'] != 'picard_loop1' and m != 'picard_nn2':
                continue
            name = m if r['arm'] == 'picard_loop1' else r['arm']
            if r['arm'] == 'picard_loop1' and m == 'picard_nn2':
                name = 'picard_loop1'
            d = per.setdefault(cell, {}).setdefault(name, dict(f=[], wall=[], e=[], n=0, never=0, steps=set()))
            d['n'] += 1
            d['steps'].add(it.get('step'))
            if x.get('kind') == 'never_completed':
                d['never'] += 1
                continue
            for u in ('f', 'wall'):
                d[u].append((x.get('cost') or {}).get(u, float('nan')))
            d['e'].append(x.get('e_ref', float('nan')))
    mean = lambda v: float(np.mean(v)) if v and all(np.isfinite(v)) else float('nan')   # noqa: E731
    table, verdict = [], {}
    for cell in sorted(per):
        pl = per[cell].get('picard')
        for arm, an in COST_ARMS.items():
            a = per[cell].get(an)
            if a is None or pl is None:
                continue
            cf, pf = mean(a['f']), mean(pl['f'])
            ce, pe = mean(a['e']), mean(pl['e'])
            same = a['steps'] == pl['steps']             # review 9: a missing / failed arm step is a loss
            win = bool(same and np.isfinite(cf) and np.isfinite(pf) and cf < pf and np.isfinite(ce) and np.isfinite(pe)
                       and ce <= 1.5 * pe and a['never'] == 0)
            nw = per[cell].get('newton') or {}
            table.append(dict(cell=cell, arm=arm, n=a['n'], n_plain=pl['n'], same_steps=same, never=a['never'], cost_f=cf, cost_wall=mean(a['wall']),
                              plain_f=pf, plain_wall=mean(pl['wall']), newton_f=mean(nw.get('f', [])), e_ref=ce,
                              plain_e_ref=pe, ratio_f=cf / pf if pf else float('nan'), win=win))
            verdict.setdefault(arm, []).append(win)
    res = {a: dict(cells_won=int(sum(v)), cells=len(v), accept=bool(sum(v) >= 4)) for a, v in verdict.items()}
    rep = dict(spec=SPEC, rule='ACCEPT: cost (f-eq) < plain Picard in >= 4 of 8 cells with e_ref <= 1.5 x plain',
               table=table, verdict=res)
    if out:
        _wjson(out, rep)
        md = ['# Acceptance (pre-registered): cost at the completed step vs plain Picard, per cell', '',
              'Means over the measured steps; plain Picard and Newton = the reused high-q job (27483236) items on their '
              'march; each arm = its own march (light). e_ref = |u - u_ref|, u_ref = RK3 at h_RK3 / 4.', '',
              '| cell | arm | steps | never completed | cost f | cost wall (s) | plain f | plain wall (s) | Newton f | '
              'arm / plain f | e_ref | plain e_ref | won |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        md += ['| %s | %s | %d | %d | %.4g | %.4g | %.4g | %.4g | %.4g | %.3f | %.3g | %.3g | %s |' % (
            t['cell'], t['arm'], t['n'], t['never'], t['cost_f'], t['cost_wall'], t['plain_f'], t['plain_wall'],
            t['newton_f'], t['ratio_f'], t['e_ref'], t['plain_e_ref'], 'yes' if t['win'] else 'no') for t in table]
        md += ['', 'Verdict: ' + '; '.join('%s %d of %d cells -> %s' % (a, v['cells_won'], v['cells'],
                                                                         'ACCEPT' if v['accept'] else 'not accepted')
                                           for a, v in sorted(res.items()))]
        with open(out[:-5] + '.md' if out.endswith('.json') else out + '.md', 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(md) + '\n')
    return rep


# ------------------------------------------------------------------------------------------------ CLI
def plan_text():
    from ml3d.g7 import families as Fm
    L = ['n2rt plan (%s)' % SPEC, 'warm start %s sha256 %s' % (WARM_DIR, WARM_SHA),
         'new CFL rungs (appended after %s): %s; passes 0..%d; sub-step passes not drawn' % (Fm.CFL_RUNGS, CFL_EXT, KMAX_NEW)]
    for sp, pts in SPLITS.items():
        for p, rr in sorted(pts.items()):
            L.append('  %s (+ %s_loop): %s rungs %s' % (sp, sp, p, list(rr)))
    L.append('held-out (case, rung) cells: %s' % list(HELD_OUT))
    L.append(piece_plan_text())
    L.append('arms: %s; epochs %d; gate min records %d' % (', '.join('%s = %s' % (a, ARM_WORDS[a]) for a in ARMS),
                                                           EPOCHS, GATE_MIN))
    return '\n'.join(L)


def piece_plan():
    """the prepared piece-data option: splits, runs, records and the GPU-h estimate (no jax)"""
    runs = {sp: sum(len(v) for v in PIECE_SPLITS[sp.replace('_loop', '')].values()) for sp in PIECE_TRAIN + PIECE_VAL}
    n_runs = sum(runs.values())
    gpu_h = n_runs * PIECE_SECONDS_PER_RUN / 3600.0
    cells = sorted('%s/%s' % (p, r) for sp in PIECE_SPLITS for p, rr in PIECE_SPLITS[sp].items() for r in rr)
    return dict(on=piece_data_on(), splits=runs, runs=n_runs, records_max=n_runs * PIECE_PER_RUN,
                records_train_max=(runs['trainp'] + runs['trainp_loop']) * PIECE_PER_RUN,
                records_val_max=(runs['valp'] + runs['valp_loop']) * PIECE_PER_RUN, draw=PIECE_DRAW,
                per_run=PIECE_PER_RUN, cells=cells, gpu_h=gpu_h,
                on_disk='none: the 15 out-of-loop runs of job 27590366 kept sub-step scalars only (sub_per_run 0, '
                        'ramp fallback); part C of job 27632634 wrote piece scalars only (u_start / iterates / u_end '
                        'dropped before the items were written)')


def piece_plan_text():
    pp = piece_plan()
    return ('piece data (halves pieces dt/2, dt/4, one-step map, k >= 1; arm P): %s; %d new runs %s, up to %d records '
            '(%d train, %d held-out), cells %s; estimate %.1f GPU-h (march ~690 s + 18 Newton targets ~700 s per run, '
            'job 27590366); on disk: %s' % ('ON' if pp['on'] else 'OFF (N2RT_PIECE_DATA=on to enable)', pp['runs'],
                                            pp['splits'], pp['records_max'], pp['records_train_max'],
                                            pp['records_val_max'], pp['cells'], pp['gpu_h'], pp['on_disk']))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('plan', 'verify-warm', 'cases', 'generate', 'check', 'counts', 'train', 'accept',
                                    'armname', 'armsha', 'piece-plan', 'piece-on', 'done'))
    ap.add_argument('--arm')
    ap.add_argument('--split')
    ap.add_argument('--case')
    ap.add_argument('--root')
    ap.add_argument('--old')
    ap.add_argument('--models')
    ap.add_argument('--warm', default=None)
    ap.add_argument('--arms', default='A,B')
    ap.add_argument('--out')
    ap.add_argument('--report')
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--c3d-out')
    a = ap.parse_args(argv)
    if a.cmd == 'plan':
        print(plan_text())
        return 0
    if a.cmd == 'armname':
        print(ARM_NAME[a.arm])
        return 0
    if a.cmd == 'piece-plan':
        print(json.dumps(piece_plan(), indent=1))
        return 0
    if a.cmd == 'piece-on':                              # exit 0 = the piece data switch is on (the stage script)
        return 0 if piece_data_on() else 1
    if a.cmd == 'done':                                  # exit 0 = every rung of the case is drawn and in the chain
        return 0 if case_done(a.split, a.case, a.root) else 1
    if a.cmd == 'armsha':                                # review 10: the sha the TRAIN stage wrote, checked against the bytes
        d = os.path.join(a.models, ARM_NAME[a.arm])
        m = json.load(open(os.path.join(d, 'manifest.json')))
        if m.get('complete') is not True or m.get('weights_sha256') != sha256_file(os.path.join(d, 'weights.pkl')):
            print('STOP: %s manifest / weights mismatch' % d, file=sys.stderr)
            return 4
        print(m['weights_sha256'])
        return 0
    if a.cmd == 'verify-warm':
        ok, why = verify_warm(a.warm or WARM_DIR)
        print('== warm start %s: %s' % (a.warm or WARM_DIR, 'sha256 %s ok' % WARM_SHA if ok else 'STOP: ' + why))
        return 0 if ok else 4
    if a.cmd == 'cases':
        D = register()
        print(' '.join(sorted({c for c, _, _ in D.labels(a.split)})))
        return 0
    if a.cmd == 'generate':
        generate(a.split, a.case, a.root, a.warm)
        return 0
    if a.cmd == 'check':
        ok, rep = check(a.split, a.root)
        print(json.dumps(rep, indent=1, default=_jd))
        if a.report:
            _wjson(a.report, dict(rep, ok=ok))
        return 0 if ok else 2
    if a.cmd == 'counts':
        tab = counts(a.root, a.out)
        print('n2rt counts: %d rows' % len(tab))
        return 0
    if a.cmd == 'train':
        arms = [x.strip() for x in a.arms.split(',') if x.strip()]
        if any(x not in ARMS for x in arms) or arms != [x for x in ARMS if x in arms] or arms[0] != 'A':
            raise SystemExit('--arms: A first, then B, C in order (got %s)' % arms)
        train(arms, a.old, a.root, a.models, a.warm or WARM_DIR, a.out, epochs=a.epochs)
        return 0
    if a.cmd == 'accept':
        rep = accept(a.c3d_out, a.out)
        print(json.dumps(rep['verdict']))
        return 0
    return 2


if __name__ == '__main__':
    sys.exit(main())
