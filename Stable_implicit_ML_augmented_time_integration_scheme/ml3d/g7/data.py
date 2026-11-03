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

Records (spec v4 1c, APPROVED: divergent states kept; ruling f, 27 Oct: the sub-step records are saved for reporting and
grouping only, NOT trained on -- train.keep_record).  The candidates of a run are every pass k <= kmax of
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
step's first attempt start / the one-step guess) ONLY (ruling c, 27 Oct: no retry from another start); the distance to
the scheme's accepted state is saved as a check (nk_vs_accepted); under the tight rule the accepted state of an accepted attempt IS u*.  x_N = (I - Phi'(u_k))^-1
d_k with the same full Jacobian (records with L not formed at u_k have no x_N: flagged).  Picard target u* - u_k - d_k,
Newton target x_N - d_k; the trainer picks one by --variant.  No root => no target: the record is kept with
has_target 0 and NO target key (L010); counted per case x dt.
The draw (28 Oct): the PER_RUN training draw takes ORIGINAL-dt (three-step) candidates only (draw_run); the sub-step
candidates go to a separate capped draw (SUB_PER_RUN, files s_<j>.npz, own generator), never trained on (base and
'thirds' runs; a '_loop' run under --loop-draw qquota writes none: SLIM_DROP).
The training draw: PER_RUN = 18 per run, stratified by thirds of [0, T_end] (PER_RUN / 3 each, shortfall redistributed), each third
by the 1-D rule (numpy default_rng, ONE generator walked over the runs in sorted (case, label) order, rng.choice without
replacement, sorted); the generator state chained run to run in <set>/<split>/_chain.json, '_loop' continuing from the
base split's final state.
Saved per run (<root>/<set>/<split>/<point>/<rung>/): meta.json; r_<i>.npz (drawn records, float64: u, un, dup, dup_prev,
kappa [, ustar, xN] + scalars, incl. h = the record's own dt and parent_dt = the run's macro dt, ruling f); the step
equations are NOT stored (ruling e, 27 Oct): the full-Newton FD check runs inside the run on its first drawn three-step
record (meta 'fdcheck'); candidates.json.gz (the scalars of EVERY candidate, drawn
or not: the pass trace incl. rejected attempts and sub-steps, q over time); steps.json.gz (the scheme's per-step records:
attempt logs, error estimates, solver residuals / iterations, timing).
Sets: <root>/n2_v3_3d_base/{train,val} (Job 1: both targets) and <root>/n2_v3_3d_<variant>_loop1/{train,val} (Job 2).
Shifted solves: S5_SOLVE_TOL is set to 1e-12 here (before the 3-D problem module is imported) and asserted.
  python -B -m ml3d.g7.data generate --split train --case <point> --root DIR [--data-rule g7|tight] [--variant V --net DIR]
  python -B -m ml3d.g7.data check   --split S --root DIR [--variant V] [--data-rule R]   (the stage gate; exit 0 = complete)
  python -B -m ml3d.g7.data report  --split S --root DIR [--variant V] --out F.json      (per case x dt counts)
  python -B -m ml3d.g7.data fdcheck --split S --root DIR [--variant V] --out F.json      (full-Newton operator vs FD)
  python -B -m ml3d.g7.data fdcheck --reeval --split S (--root DIR | --from-json F.json) --out F.json
                                       (FD rule v2 on the STORED numbers of an older rule; read only; old --out kept)
  python -B -m ml3d.g7.data labels  --split S --root DIR
The trainer's q is the record's `q_in` (rhem3.g7_q_in, the q the net is / would be fed; spec v2 3' / 3'', pass 0 =
min(1, p) by Sanaa's 28 Oct ruling).  The loader REBUILDS, for every g7 run it reads (rebuild_placeholders), the pass-0
placeholder flag (p still its seed) and the pass-0 q_in = min(1, p) of Job 1's records (code 48ad6384: its flag and its p
carry defect 1, its stored pass-0 q_in is the old m-based value); the stored files are never rewritten, the rebuilt values
are applied at load and logged per run; an undecidable pass-0 q_in is flagged q_in_unknown and not trained on.  Record
labels of NEW records (28 Oct): q_unc / rho absent at pass 0 (None, never NaN), q_carried = m at pass 0, placeholder_rule
= 'p_seed'.
Run from the SI root.  Never on a login node (jax)."""
import gzip
import hashlib
import json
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
os.environ['S5_SOLVE_TOL'] = '1e-12'      # round 3, item 4: every shifted solve of the data lane at 1e-12 (asserted below)

TIGHT = 1e-12                       # 1-D data.py:76 tight=1e-12
PER_RUN, KMAX, SEED = 18, 6, 0      # kmax 6, seed 0: the 1-D CLI; per_run 18 = 6 per time third (RULED, memory budget)
N_THIRDS = 3
DATA_RULES = ('g7', 'tight')
DEFAULT_RULE = 'g7'                 # spec v4 1c (rule A); 'tight' = off switch for a later ablation
KEEP_REJECTED = True                # spec v4 1c (APPROVED): rejected / divergent attempts and sub-steps are records
FD_PER_RUN = 1                      # the full-Newton FD check: on the first drawn three-step record of every run (in the run)
DRAW_RULE = 'three_only_28oct'      # the draw's version, in every meta: a root drawn under another rule is refused
SUB_PER_RUN = 6                     # 28 Oct (supervisor, within ruling f): the sub-step (ramp / fallback one-step) records are a
#                                     SEPARATE capped draw (2 per third), files s_<j>.npz, never in the PER_RUN training draw
#                                     (which takes ORIGINAL-dt three-step candidates only) and never trained on;
#                                     a qquota '_loop' run has none (SLIM_DROP below)
# the training draw of a run (spec NN2_3d_inloop_highq_draw_spec.md v2 + v3, Sanaa's rulings of 29 Oct), meta 'train_draw'
# (absent = 'thirds': every run written before this switch, Job 1 included).  DRAW_RULE above is NOT changed by it (the
# loader and the gates compare DRAW_RULE: the finished base records stay valid).
#   'thirds'  DEFAULT, every base split: draw_thirds (today's draw: bit-identical picks and generator state)
#   'qquota'  '_loop' splits only (generate --loop-draw qquota): draw_thirds_qquota -- the same PER_RUN and time thirds,
#             inside each third a band quota by q_band = max(qphi_unc, q_D) (spec v3; QQ_PER_THIRD), shortfalls routed by
#             QQ_ROUTE (pick_qquota)
TRAIN_DRAWS = ('thirds', 'qquota')
QQ_EDGES = (0.4, 1.0)               # q_band bands: 0 = q < 0.4 (or no q at draw time), 1 = [0.4, 1), 2 = [1, inf)
QQ_NAMES = ('q_band[0,0.4)', 'q_band[0.4,1)', 'q_band[1,inf)')
# Sanaa: per run at most 15 % q < 0.4, at most 35 % 0.4 <= q < 1, 50 % q >= 1; her ruling of 29 Oct on the integer
# split at PER_RUN = 18: 2 / 6 / 10 (11.1 % / 33.3 % / 55.6 %: both upper limits hold, the spare record goes to q >= 1).
# Spread over the time thirds as evenly as possible (6 per third), [band 0, band 1, band 2] in time order:
QQ_PER_THIRD = ((1, 2, 3), (1, 2, 3), (0, 2, 4))      # run totals 2 / 6 / 10
# a band short of candidates passes its shortfall on, in this order (Sanaa: q >= 1 short -> 0.4-1 first; then q < 0.4 =
# the supervisor's reading); the other two bands by the nearest band, the higher on a tie
QQ_ROUTE = {2: (1, 0), 1: (2, 0), 0: (1, 2)}
# SLIM in-loop records (Sanaa, 29 Oct; ON with train_draw 'qquota', i.e. '_loop' splits only; base splits never change):
#   (1) no sub-step draw: no s_<j>.npz (the sub-step candidates are still in candidates.json.gz / steps.json.gz and
#       counted in meta stats sub_candidates / candidates_by_kind);
#   (2) only the variant's own target ARRAY: a picard run drops xN (its Newton scalars newton_ok, d_recompute_rel, ...
#       are kept: data.check's Newton gates read them); a newton run KEEPS ustar (train.keep_record and data.check
#       require the ustar key on every trained / target record -- dropping it would need a train.py change).
SLIM_DROP = {'picard': ('xN',), 'newton': ()}
Q_BAND_LABEL = ('q_band = max(qphi_unc, q_D): qphi_unc = the uncapped Phi secant (q_unc, k >= 1), q_D = |D_k| / |D_{k-1}| '
                '(with the net; stored q_D, else the rate-tested value; k = 0: the carried min(1, p), none for a '
                'placeholder); finite values only, a non-finite secant or |d_k| / |D_k| = divergent (q >= 1 band), neither '
                'secant = the lowest band (counted); never q_exact')
NK_TOL, NK_MAXIT = 1e-12, 12        # the independent u*: full-Jacobian Newton-Krylov to 1e-12
NEWTON_JACOBIAN = os.environ.get('G7_NEWTON_JACOBIAN', 'full')   # 'full' (ruling 3, default) | 'frozen' (switch, off)
NEWTON_RTOL = 1e-12
NEWTON_GMRES_MAX = 400
D_RECOMPUTE_TOL = 1e-10
NEWTON_MAX_UNCONVERGED = 0.1
NK_MAX_FAILED_ACCEPTED = 0.05       # data gate: accepted-attempt records without a root above this share -> STOP
MIN_RATIO_DENOM = 5                 # 2 Nov (job 27590366 STOP: 1 of 1 accepted-attempt records without a root = "100 %"):
#                                     a share gate of check() is judged only on >= MIN_RATIO_DENOM records in its
#                                     denominator; below that the counts are recorded (rep['small_sample']) and the split
#                                     goes on (L016 / L005: a share of a 1-record sample is not a measurement)
VARIANTS = ('picard', 'newton')
RUNGS = ('r0', 'r1', 'r2')
NUMERIC_ERRORS = (np.linalg.LinAlgError, FloatingPointError)   # numerical failures only: a refusal (ValueError,
#   TypeError, RuntimeError), a bug, or a device error (OOM, XlaRuntimeError) is NEVER caught: it stops the job, nothing is
#   recorded for that run, and a rerun after the fix redoes it
TEST_CASES = ('KHr_64', 'TGVL_64', 'H1_64', 'Q1a_64')            # held out of every split
_WIR = json.loads(os.environ.get('G7_WIRING', '{}'))            # laptop wiring / the CPU smoke's split (never in Job 1/2)
# 3-D NN2 retrain (ml3d/g7/n2rt.py, spec experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1): EXTRA base splits {split: {point:
# (rung labels)}} and EXTRA CFL rungs per family {family: (CFL, ...)} appended after families.CFL_RUNGS (labels r3, r4, ...).
# Filled by n2rt only; empty (the default) = every split, plan and run exactly as before.
EXTRA_SPLITS = {}
EXTRA_CFL = {}
_SMK = json.loads(os.environ.get('G7_SMOKE', '{}'))             # CPU smoke caps only: max_steps (families), per_run,
#                                                                 probe (scalars only, every step), max_wall_s


class _WallStop(Exception):
    """CPU smoke only: the wall budget of a probe run is spent (the run stops cleanly; meta truncated_at)"""
ARRAYS = ('u', 'un', 'dup', 'dup_prev', 'kappa', 'ustar', 'xN')
TARGET_KEYS = ('ustar', 'xN')
HIST_KEYS = ('u', 'um', 'uq', 'f', 'fm', 'fq', 'Jf', 't')        # the three-step history (rhem3 step state)
ENT_KEYS = ('q_phi', 'q_phi_uncapped', 'q_D', 'D', 'c', 'bound', 'stop', 'reject', 'rate_tested', 'slow', 'd')
ROW_SCALARS = ('k', 'rate', 'q_unc', 'rho', 'Lfresh', 'placeholder', 'q_in', 'net_on', 'refreshed', 'q_carried')
ROW_STRINGS = ('placeholder_rule',)  # 28 Oct (spec v2): the rule the stored placeholder flag was written by


def split_points(split):
    """{point: (rung labels)} of a base split"""
    if 'splits' in _WIR:
        return {c: tuple(v) for c, v in _WIR['splits'][split].items()}
    if split in EXTRA_SPLITS:                            # n2rt's splits (empty registry: never taken)
        return {c: tuple(v) for c, v in EXTRA_SPLITS[split].items()}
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


def train_thirds(kinds, k_all, t_all, t0, T, per_run=PER_RUN, kmax=KMAX):
    """per time third: the original-dt (three-step) candidates with k <= kmax, and the shortfall below per_run // 3"""
    c = [0] * N_THIRDS
    for kd, k, t in zip(kinds, k_all, t_all):
        if kd == 'three' and int(k) <= kmax:
            c[third_of(t, t0, T)] += 1
    return c, [max(0, per_run // N_THIRDS - n) for n in c]


def draw_run(rng, kinds, k_all, t_all, t0, T, key, per_run=PER_RUN, sub_per_run=SUB_PER_RUN, kmax=KMAX, bands=None,
             sub_ok=None):
    """the two draws of one run (28 Oct): (training positions, sub-step positions).  Training: draw_thirds over the
    ORIGINAL-dt (three-step) candidates only, accepted and rejected attempts alike, with the chained generator rng (the
    same picks and generator state as the earlier all-candidate draw when a run has no sub-step candidate; a third short
    of candidates passes its shortfall to the other thirds, never to sub-steps).  Sub-steps: draw_thirds over the one-step
    candidates with sub_per_run (2 per third), by a separate generator seeded by (SEED, crc32(key)) -- the chain never
    sees it; never trained on.
    bands (v3, '_loop' splits with --loop-draw qquota only): cand_band per candidate row -> the training draw is
    draw_thirds_qquota over the same three-step rows with the same chained generator; None = draw_thirds (today's draw,
    unchanged).  The sub-step draw is the same in both.
    sub_ok (n2rt piece data, 2 Nov; None = as before): a per-candidate flag; the sub-step draw takes the one-step
    candidates with sub_ok True only (the halves fallback pieces of the asked sizes and passes)."""
    kinds = list(kinds)
    k_all, t_all = np.asarray(k_all, dtype=int), np.asarray(t_all, dtype=float)
    pos3 = np.array([i for i, kd in enumerate(kinds) if kd == 'three'], dtype=int)
    pos1 = np.array([i for i, kd in enumerate(kinds) if kd != 'three' and (sub_ok is None or sub_ok[i])], dtype=int)
    if bands is None:
        idx = pos3[draw_thirds(rng, k_all[pos3], t_all[pos3], t0, T, per_run=per_run, kmax=kmax)] if len(pos3) else pos3
    else:
        b3 = np.asarray(bands, dtype=int)[pos3] if len(pos3) else pos3
        idx = pos3[draw_thirds_qquota(rng, k_all[pos3], t_all[pos3], b3, t0, T, per_run=per_run, kmax=kmax)] \
            if len(pos3) else pos3
    if len(pos1) and sub_per_run > 0:
        rs = np.random.default_rng([SEED, zlib.crc32(key.encode())])
        idx_sub = pos1[draw_thirds(rs, k_all[pos1], t_all[pos1], t0, T, per_run=sub_per_run, kmax=kmax)]
    else:
        idx_sub = pos1[:0]
    return idx, idx_sub


# ------------------------------------------------------------------------------------------------ the q-quota draw (v2)
def q_band(c):
    """THE q of the in-loop q-quota draw (spec v3, Sanaa 29 Oct): q_band = max(qphi_unc, q_D) of one candidate's scalars,
    all written during the run, so KNOWN AT DRAW TIME (q_exact needs u*, computed after the draw, and is never used):
      qphi_unc = the uncapped Phi secant of pass k (rhem3 _passes_g7 qphi_u, the record's q_unc: |d_k| / |d_{k-1}| after a
                 pass with no net, |d_k - d_{k-1} + D_{k-1}| / |D_{k-1}| after a net pass); k >= 1 only (absent at pass 0)
      q_D      = |D_k| / |D_{k-1}|, the secant WITH the net correction of pass k.  rhem3 stores it as ent q_D only when the
                 pass passed its rate test (or was a Phi-first accept); a rate-test reject (rate > 1, the 4th slow pass,
                 a non-finite rate) raises before that, but the tested value is stored as ent rate_tested, which IS
                 |D_k| / |D_{k-1}| on a net pass and |d_k| / |D_{k-1}| (= q_D, D = d) on a plain pass (review C, 29 Oct:
                 without it every q_D > 1 pass would be missing).  So at k >= 1: q_D, else rate_tested.  At pass 0: the
                 carried min(1, p) (the stored q_D; read as "the other one alone"), absent for a placeholder (p = its seed)
    Returns (q, kind): kind 'divergent' (q = inf, the q >= 1 band) when a present secant, or the stored |d_k| ('d') or
    |D_k| ('D'), is non-finite (a non-finite pass is divergent); 'finite' (q = the max of the present secants); 'missing'
    (none present: q = None, the lowest band, counted).  Out of the loop (no net) q_D = qphi_unc at k >= 1."""
    k = int(c.get('k', 0))
    qp = c.get('q_unc') if k >= 1 else None
    if k >= 1:
        qd = c.get('q_D') if c.get('q_D') is not None else c.get('rate_tested')
    else:
        qd = c.get('q_D') if not int(c.get('placeholder', 1)) else None
    norms = [float(c[x]) for x in ('d', 'D') if c.get(x) is not None]
    vals = [float(x) for x in (qp, qd) if x is not None]
    if not all(np.isfinite(v) for v in vals + norms):
        return float('inf'), 'divergent'
    if not vals:
        return None, 'missing'
    return max(vals), 'finite'


def qband_of(q):
    """0 = q < 0.4 (or None), 1 = 0.4 <= q < 1, 2 = q >= 1 (inf included)"""
    if q is None:
        return 0
    return 2 if q >= QQ_EDGES[1] else (1 if q >= QQ_EDGES[0] else 0)


def cand_band(c):
    """the q-quota band of one candidate: qband_of(q_band(c)[0])"""
    return qband_of(q_band(c)[0])


def pick_qquota(rng, c, b, target):
    """sum(target) rows of the candidate rows c (sorted) with bands b, target = [n_0, n_1, n_2] per band; each take by
    the 1-D rule (rng.choice without replacement; a pool with no more rows than asked: all of it, no generator call):
    (1) bands 2, 1, 0 in that order: min(target, pool) each; (2) the shortfalls in the same band order, each routed
    through QQ_ROUTE[band] to what is left of the other bands.  All of c when len(c) <= sum(target) (as today)."""
    c, b = np.asarray(c, dtype=int), np.asarray(b, dtype=int)
    quota = int(sum(target))
    if len(c) <= quota:
        return list(c)
    pools = {x: c[b == x] for x in (0, 1, 2)}
    taken = {0: [], 1: [], 2: []}

    def take(x, n):
        pool = np.setdiff1d(pools[x], np.asarray(taken[x], dtype=int))
        if n <= 0 or not len(pool):
            return []
        got = [int(v) for v in (pool if len(pool) <= n else rng.choice(pool, n, replace=False))]
        taken[x] += got
        return got
    short = {}
    for x in (2, 1, 0):
        short[x] = int(target[x]) - len(take(x, int(target[x])))
    for x in (2, 1, 0):
        for y in QQ_ROUTE[x]:
            if short[x] <= 0:
                break
            short[x] -= len(take(y, short[x]))
    return taken[2] + taken[1] + taken[0]


def draw_thirds_qquota(rng, k_all, t_all, b_all, t0, T, per_run=PER_RUN, kmax=KMAX, per_third=None):
    """the in-loop q-quota draw: candidates = rows with k <= kmax; at most per_run of them -> all (as today); else third j
    (time order) gets per_third[j] (band targets, sum per_run // 3) by pick_qquota; then the run's shortfall (thirds
    with fewer candidates) is drawn by pick_qquota from the remaining candidates of all thirds, target = the run's band
    totals minus what was drawn per band (clipped at 0; the excess over the need is removed from band 0, then 1, then
    2).  b_all = cand_band per row; per_third None = QQ_PER_THIRD (read at call time)."""
    k_all, t_all, b_all = np.asarray(k_all), np.asarray(t_all), np.asarray(b_all, dtype=int)
    per_third = QQ_PER_THIRD if per_third is None else per_third
    if len(per_third) != N_THIRDS or any(sum(t_) != per_run // N_THIRDS for t_ in per_third) or per_run % N_THIRDS:
        raise ValueError('qquota: per_third %s does not fit per_run %d' % (per_third, per_run))
    idx = np.nonzero(k_all <= kmax)[0]
    if len(idx) <= per_run:
        return idx
    th = np.array([third_of(t, t0, T) for t in t_all[idx]])
    sel = []
    for j in range(N_THIRDS):
        cj = idx[th == j]
        sel += pick_qquota(rng, cj, b_all[cj], per_third[j])
    left = np.setdiff1d(idx, np.asarray(sel, dtype=int))
    need = per_run - len(sel)
    if need > 0 and len(left):
        got = [int(np.sum(b_all[np.asarray(sel, dtype=int)] == x)) if sel else 0 for x in (0, 1, 2)]
        tgt = [max(0, sum(t_[x] for t_ in per_third) - got[x]) for x in (0, 1, 2)]
        for x in (0, 1, 2):                              # sum(tgt) >= need; trim the excess from the low bands first
            tgt[x] -= min(tgt[x], sum(tgt) - need)
        sel += pick_qquota(rng, left, b_all[left], tgt)
    return np.sort(np.asarray(sel, dtype=int))


def qband_counts(cand, t0, T, pos=None, kmax=KMAX):
    """[third][band] counts (bands QQ_NAMES, by q_band) over a run's three-step candidates with k <= kmax, or over the
    candidate positions pos only (the drawn rows)"""
    out = [[0] * len(QQ_NAMES) for _ in range(N_THIRDS)]
    for c in (cand if pos is None else [cand[int(i)] for i in pos]):
        if c.get('kind') != 'three' or int(c['k']) > kmax:
            continue
        out[third_of(c['t_step'], t0, T)][cand_band(c)] += 1
    return out


def q_band_kinds(cand, pos=None, kmax=KMAX):
    """{'finite', 'divergent', 'missing'} counts of q_band over a run's three-step candidates with k <= kmax (or the
    rows pos only): 'missing' = neither secant (lowest band), counted as the ruling asks"""
    out = dict(finite=0, divergent=0, missing=0)
    for c in (cand if pos is None else [cand[int(i)] for i in pos]):
        if c.get('kind') != 'three' or int(c['k']) > kmax:
            continue
        out[q_band(c)[1]] += 1
    return out


# ------------------------------------------------------------------------------------------------ the recorder
class Recorder:
    """the scheme's data sink (record only: the numerics never read it).  Three-step passes: the g7 loop's
    begin(attempt, u0) / row / end(accepted, reason), or the tight rule's record_passes list (append, del rec[n0:]) and
    rejected(rows, reason).  One-step passes: sub_begin(kind, u0, t0, h, uP) / sub_row / sub_end(accepted, reason, u).
    Rows wait (device arrays) until the macro step is confirmed (on_step; the ramp at on_start); on a STORED step every
    k <= kmax row goes to disk in float64 with its step equation (ctx file); on another step they are only counted."""

    def __init__(self, d, gamma, rule, kmax=KMAX, probe=False, parent_dt=None, store_D_prev=False, sub_arrays=True,
                 piece_extras=None):
        self.d, self.gamma, self.rule, self.kmax, self.probe = d, float(gamma), rule, kmax, bool(probe)
        # n2p piece data (2 Nov, spec NN2_PIECE_DATA_ARMP v1; None = the recorder exactly as before): dict(pmin=P) -> every
        # one-step row also carries its solve's pass count piece_npass (ALL passes of that solve, before the kmax cut),
        # its solve id piece_seq and the solve's accepted flag; one-step ARRAYS (and the solve's ctx) are written only for
        # the eligible piece rows (piece_eligible: a FALLBACK piece with P >= pmin, 1 <= k <= P - 1), and only for a
        # RESERVOIR sample of the pieces (review 2 Nov: the spool must not hold every piece pass of a run): per stratum
        # (time third of the piece start, size h / dt; dict keys t0, T) Algorithm R with capacity cap pieces (own generator
        # seeded by (SEED, crc32(key + '/n2p_reservoir'))), per kept piece per_piece of its eligible passes chosen at store
        # time; an evicted piece's files are deleted (its rows keep their scalars); every other one-step
        # row keeps its scalars only (candidates.json.gz)
        self.piece_extras = dict(piece_extras) if piece_extras else None
        self.n_piece_seq = 0
        if self.piece_extras is not None:
            self._res, self._res_n = {}, {}
            self._res_rng = np.random.default_rng([SEED, zlib.crc32((str(self.piece_extras.get('key', '')) +
                                                                     '/n2p_reservoir').encode())])
            self.spool_bytes = self.spool_peak = 0
            self.n_evicted = self.n_res_seen = 0
        # n2rt (3-D NN2 retrain): store_D_prev = also store the previous APPLIED update D_(k-1) of every three-step row
        # (arm B input); sub_arrays False = the one-step (sub-step) rows keep their scalars only (no arrays, no ctx: no
        # sub-step draw).  Defaults = the recorder exactly as before.
        self.store_D_prev, self.sub_arrays = bool(store_D_prev), bool(sub_arrays)
        self.parent_dt = None if parent_dt is None else float(parent_dt)      # the run's macro dt (ruling f)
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

    def _row_out(self, r, extra, t_step, ctx, keep, arrays=True):
        if self.kmax is not None and int(r['k']) > self.kmax:
            return
        sc = {key: float(r[key]) for key in ROW_SCALARS if r.get(key) is not None and np.ndim(r.get(key)) == 0}
        sc.update({key: str(r[key]) for key in ROW_STRINGS if isinstance(r.get(key), str)})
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
        if not self.sub_arrays and extra.get('kind') == 'one':   # n2rt: no sub-step arrays (scalars kept above)
            return
        if not arrays:                                       # n2p: a one-step row that is not an eligible piece row
            return
        keys = ('u', 'dup', 'dup_prev', 'kappa') + (('D_prev',) if self.store_D_prev else ())
        out = {key: np.asarray(r[key], dtype=np.float64) for key in keys if r.get(key) is not None}
        out['_scalars'] = np.array(json.dumps(sc))
        f = os.path.join(self.d, 'row_%07d.npz' % pos)
        _savez(f, **out)
        self.files.append((pos, f))
        if self.piece_extras is not None and extra.get('kind') == 'one':
            self._spool_add(f)
        return f

    def _spool_add(self, f, sign=1):
        self.spool_bytes += sign * os.path.getsize(f)
        self.spool_peak = max(self.spool_peak, self.spool_bytes)

    def _reservoir(self, s, px, elig):
        """n2p: (keep this piece's arrays?, the chosen row indices); evicts a reservoir member (files deleted)"""
        pe = self.piece_extras
        E = [j for j, e in enumerate(elig) if e and (self.kmax is None or int(s['rows'][j]['k']) <= self.kmax)]
        if not E:
            return False, []
        st = (third_of(s['t0'], float(pe['t0']), float(pe['T'])), round(float(s['h']) / float(self.parent_dt), 9))
        n = self._res_n[st] = self._res_n.get(st, 0) + 1
        self.n_res_seen += 1
        R = self._res.setdefault(st, [])
        cap = int(pe['cap'])
        slot = len(R) if len(R) < cap else int(self._res_rng.integers(0, n))
        if slot >= cap:
            return False, []
        if slot < len(R):                                # evict (Algorithm R): its files go, its scalars stay
            old = R[slot]
            for f in old['files']:
                if os.path.exists(f):
                    self._spool_add(f, -1)
                    os.remove(f)
            gone = set(old['files'])
            self.files = [x for x in self.files if x[1] not in gone]
            self.n_evicted += 1
        m = min(int(pe['per_piece']), len(E))
        chosen = sorted(int(E[i]) for i in self._res_rng.choice(len(E), m, replace=False))
        ent = dict(seq=px['piece_seq'], files=[])
        if slot < len(R):
            R[slot] = ent
        else:
            R.append(ent)
        return ent, chosen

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
            self._row_out(r, dict(kind='three', sub_kind='', h=float(h), parent_dt=self.parent_dt), S_hist['t'], ctx, keep)
        for s in subs:
            sctx = None
            px = None
            if self.piece_extras is not None:                # n2p: the solve's pass count and id (record only)
                px = dict(piece_npass=len(s['rows']), piece_seq=self.n_piece_seq, piece_accepted=int(s['accepted']))
                self.n_piece_seq += 1
                elig = [piece_eligible(dict(kind='one', sub_kind=s['kind'], k=r_['k'], **px), self.piece_extras)
                        for r_ in s['rows']]
                ent, chosen = (self._reservoir(s, px, elig) if (keep and not self.probe and any(elig)) else (False, []))
                elig = [j_ in chosen for j_ in range(len(s['rows']))]
            if keep and s['rows'] and not self.probe and self.sub_arrays and (px is None or any(elig)):
                arrs = dict(u0=np.asarray(s['u0'], dtype=np.float64), t0=np.float64(s['t0']), h=np.float64(s['h']),
                            uP=np.asarray(s['uP'], dtype=np.float64), kind=np.array('one'),
                            accepted=np.float64(s['accepted']))
                if s['u_acc'] is not None:
                    arrs['u_acc'] = np.asarray(s['u_acc'], dtype=np.float64)
                sctx = self._ctx_file(arrs)
                if px is not None:
                    fc = os.path.join(self.d, sctx)
                    self._spool_add(fc)
                    ent['files'].append(fc)
            for j_, r in enumerate(s['rows']):
                ex_ = dict(kind='one', sub_kind=s['kind'], h=s['h'], parent_dt=self.parent_dt)
                if px is not None:
                    ex_.update(px)
                f_ = self._row_out(dict(r, accepted=s['accepted'], reason=s['reason'], attempt='one-step',
                                        step_fallback=int(s['kind'] == 'fallback')),
                                   ex_, s['t0'], sctx, keep, arrays=(px is None or elig[j_]))
                if px is not None and f_ and elig[j_]:
                    ent['files'].append(f_)


def piece_eligible(x, pe):
    """n2p piece data: a candidate row is an eligible piece pass -- a halves FALLBACK one-step solve with piece_npass P >=
    pe['pmin'] and 1 <= k <= P - 1 (k = P - 1, the last pass, is a self-label under the raw proxy u_P; it is eligible here
    because every n2p target is a polished or a Newton root, never u_P itself)"""
    if x.get('kind') != 'one' or x.get('sub_kind') != 'fallback' or x.get('piece_npass') is None:
        return False
    P, k = int(x['piece_npass']), int(x.get('k', -1))
    return P >= int(pe['pmin']) and 1 <= k <= P - 1


def piece_ok(x, pd):
    """n2rt piece data: a candidate row is a halves FALLBACK piece pass of one of the asked sizes (h / parent dt in
    pd['sizes'], to 1e-9) with k >= pd['kmin']"""
    if x.get('kind') != 'one' or x.get('sub_kind') != 'fallback' or int(x.get('k', -1)) < int(pd.get('kmin', 1)):
        return False
    pdt = x.get('parent_dt')
    if not pdt:
        return False
    f = float(x['h']) / float(pdt)
    return any(abs(f - float(s_)) <= 1e-9 for s_ in pd['sizes'])


def piece_counts(cand, pd):
    """{'h/dt=<size>': {'k1-6': n, 'k7+': n}} of the piece candidates (piece_ok) of a run (meta, the counts table)"""
    out = {}
    for x in cand:
        if not piece_ok(x, pd):
            continue
        f = float(x['h']) / float(x['parent_dt'])
        sz = min(pd['sizes'], key=lambda s_: abs(f - float(s_)))
        band = 'k1-6' if int(x['k']) <= 6 else 'k7+'
        d_ = out.setdefault('h/dt=%g' % float(sz), {})
        d_[band] = d_.get(band, 0) + 1
    return out


# ------------------------------------------------------------------------------------------------ n2p piece data
# spec experiments/S5_3d/spec/NN2_PIECE_DATA_ARMP_spec.md v1 (2 Nov) + the plan it implements (PLAN_better_arms_and_piece_
# data_20261102.md section 2).  piece_rule (generate_run; None = everything as before):
#   pmin, per_piece, per_run      pieces with P >= pmin passes; at most per_piece records per piece, per_run per run;
#                                 passes 1 <= k <= P - 1 (piece_eligible); stratified by (time third, piece size)
#   polish                        record-only POLISH of a converged piece: plain Picard on the piece's one-step equation
#                                 G1 (L re-formed at every iterate = rhem3.onestep_full_ops, the equation whose root the
#                                 data lane's Newton target u* solves), from the piece's end state u_P, uncounted, after the
#                                 march (the march never sees it); stop when the secant error estimate |d_j| / (1 - rho_j)
#                                 is <= drop x the estimate at u_P and rho_j < rate_ok; give up at rho_j > rate_fail or cap
#                                 passes (the records are kept with NO target, counted: L010)
#   failed_newton_budget_s        a FAILED piece: the Newton root of its one-step equation (ustar_of, record only) while
#                                 the job's ledger (<root>/_n2p_ledger.json, every run's seconds) has budget left; else no
#                                 target (counted)
#   audit_pieces                  (held-out runs) the first audit_pieces polished pieces of the draw also get a real Newton
#                                 root: r = |u_pol - u*| / |u* - u_k - d_k| per record (scheme norm), stored as audit_r
LEDGER = '_n2p_ledger.json'


def piece_depth(h, parent_dt):
    """rhem3's halving depth of a halves piece (_pdepth: the two top-level halves dt/2 are depth 0), or None when h /
    parent_dt is not a power of 1/2"""
    f = float(h) / float(parent_dt)
    d = int(round(-np.log2(f))) - 1
    return d if d >= 0 and abs(f - 2.0 ** -(d + 1)) <= 1e-9 * f else None


def polish_piece(sch, c, pol):
    """the record-only polish of one converged piece (piece_rule['polish'] = dict(drop, rate_ok, rate_fail, cap)):
    (u_pol float64 or None, info).  u_(j+1) = u_j - G1(u_j) from u_0 = u_P (the piece's end state); the rate rho_j =
    |d_j| / |d_(j-1)|; the error estimate est_j = |d_j| / (1 - rho_j); est at u_P = |d_0| / (1 - rho_1).  Success:
    rho_j < rate_ok and est_j <= drop x est_0 -> u_pol = u_j + d_j.  Uncounted (the target stage runs after the march)."""
    xp = sch.p.xp
    t1 = time.time()
    G1, _ = sch.onestep_full_ops(xp.asarray(c['u0']), float(c['t0']), float(c['h']))
    u = xp.asarray(c['u_acc'])
    nds, rates = [], []
    est0 = None
    info = dict(polish_ok=0, polish_passes=0, polish_reason='', polish_rates=rates, polish_d=nds)
    for j in range(int(pol['cap'])):
        d = -1.0 * G1(u)
        nd = float(sch.p.norm(d))
        info['polish_passes'] = j + 1
        if not np.isfinite(nd):
            info.update(polish_reason='nonfinite')
            break
        nds.append(nd)
        if nd <= float(pol.get('abs_tol', 0.0)) * (1.0 + float(sch.p.norm(u))):   # review 2 Nov: at the solve floor
            up = u + d                                   # (|G1| <= NK_TOL (1 + |u|), the Newton target's own stop):
            info.update(polish_ok=1, polish_reason='floor', polish_est=nd)    # rates there are noise, never a give-up
            info['wall_s'] = time.time() - t1
            return np.asarray(up, dtype=np.float64), info
        if j == 0:
            u = u + d
            continue
        rate = nd / nds[-2] if nds[-2] > 0 else float('inf')
        rates.append(rate)
        est = nd / (1.0 - rate) if rate < 1.0 else float('inf')
        if j == 1:
            est0 = nds[0] / (1.0 - rate) if rate < 1.0 else float('inf')
            info['polish_est0'] = est0
        info.update(polish_rate_last=rate, polish_est=est)
        if not rate <= float(pol['rate_fail']):          # NaN-safe: a NaN rate fails
            info.update(polish_reason='rate %.4g > %g' % (rate, float(pol['rate_fail'])))
            break
        if rate < float(pol['rate_ok']) and np.isfinite(est0) and est <= float(pol['drop']) * est0:
            up = u + d
            if not bool(xp.all(xp.isfinite(up))):
                info.update(polish_reason='nonfinite')
                break
            info.update(polish_ok=1, polish_reason='drop', polish_est_ratio=(est / est0) if est0 > 0 else 0.0)
            info['wall_s'] = time.time() - t1
            return np.asarray(up, dtype=np.float64), info
        u = u + d
    else:
        info['polish_reason'] = 'cap %d' % int(pol['cap'])
    info['wall_s'] = time.time() - t1
    return None, info


def draw_pieces(cand, have_pos, key, t0, T, rule):
    """the n2p piece draw of one run: [(piece_seq, [candidate positions])] in pick order.  Eligible = piece_eligible rows
    with an array file (have_pos); pieces grouped by (time third of the piece start, size h / dt); strata in sorted order,
    round robin, one piece per stratum per round (pieces in a stratum in a random order); per piece at most per_piece
    passes (random, sorted), at most per_run records in all.  Own generator seeded by (SEED, crc32(key + '/n2p'))."""
    rs = np.random.default_rng([SEED, zlib.crc32((key + '/n2p').encode())])
    by = {}
    for x in cand:
        if piece_eligible(x, rule) and int(x['pos']) in have_pos:
            by.setdefault(int(x['piece_seq']), []).append(x)
    strata = {}
    for seq in sorted(by):
        x0 = by[seq][0]
        st = (third_of(x0['t_step'], t0, T), round(float(x0['h']) / float(x0['parent_dt']), 9))
        strata.setdefault(st, []).append(seq)
    order = {st: [v[i] for i in rs.permutation(len(v))] for st, v in sorted(strata.items())}
    out, n = [], 0
    per_run, per_piece = int(rule['per_run']), int(rule['per_piece'])
    while n < per_run and any(order.values()):
        for st in sorted(order):
            if not order[st] or n >= per_run:
                continue
            seq = order[st].pop(0)
            xs = sorted(by[seq], key=lambda x: int(x['k']))
            m = min(per_piece, len(xs), per_run - n)
            pick = sorted(int(i) for i in rs.choice(len(xs), m, replace=False))
            out.append((seq, [int(xs[i]['pos']) for i in pick]))
            n += m
    return out


def piece_table(cand):
    """one row per one-step solve recorded with n2p extras (scalars from the candidates): seq, kind, t0, h / dt, depth,
    passes, accepted, net passes -- every piece of the run, drawn or not"""
    seen = {}
    for x in cand:
        if x.get('kind') != 'one' or x.get('piece_seq') is None:
            continue
        sq = int(x['piece_seq'])
        if sq not in seen:
            f = float(x['h']) / float(x['parent_dt']) if x.get('parent_dt') else None
            seen[sq] = dict(seq=sq, sub_kind=x.get('sub_kind'), t0=float(x['t_step']), h_over_dt=f,
                            depth=(piece_depth(x['h'], x['parent_dt']) if f else None), npass=int(x['piece_npass']),
                            accepted=int(x['piece_accepted']), net_passes_recorded=0, rows_recorded=0)
        seen[sq]['net_passes_recorded'] += int(x.get('net_on', 0) or 0)
        seen[sq]['rows_recorded'] += 1
    return [seen[k] for k in sorted(seen)]


def _ledger_spent(root, key):
    """(seconds of failed-piece Newton spent by OTHER runs, the ledger dict)"""
    p = os.path.join(root, LEDGER)
    L = _rjson(p) if os.path.exists(p) else {}
    return float(sum(float(v) for k, v in L.items() if k != key)), L


def piece_targets(sch, rec, cand, key, t0, T, rule, d, root, stats, ledger_key=None):
    """the n2p piece records of one run (after the march): the draw, the targets (polish / failed-piece Newton / audit),
    the files p_<j>.npz.  Returns the drawn positions in file order.  A numerical failure of one piece's target solve:
    that piece gets no target (counted), never a run failure."""
    xp = sch.p.xp
    pos2f = dict(rec.files)
    picks = draw_pieces(cand, set(pos2f), key, t0, T, rule)
    by_pos = {int(x['pos']): x for x in cand}
    lk = ledger_key or key                               # review 2 Nov: the ledger key carries the split
    spent_other, ledger = _ledger_spent(root, lk)
    budget = float(rule.get('failed_newton_budget_s', 0.0)) - spent_other
    spent = 0.0
    n_audit_left = int(rule.get('audit_pieces', 0) or 0)
    sel, j = [], 0
    stats.update(drawn=0, pieces=len(picks), with_target=0, polish_ok=0, polish_failed=0, polish_reasons={},
                 failed_pieces=0, failed_newton_ok=0, failed_newton_no_root=0, failed_budget_exhausted=0,
                 audit_pieces=0, audit_records=0, target_error=0, polish_passes=[], wall_polish=0.0,
                 wall_failed_newton=0.0, wall_audit=0.0, budget_left_at_start=budget)
    for seq, poss in picks:
        x0 = by_pos[poss[0]]
        c = load_ctx(os.path.join(rec.d, x0['ctx_file']))
        acc = int(x0['piece_accepted'])
        tgt, kind, tinfo, aud = None, None, {}, None
        try:
            if acc and 'u_acc' in c:
                tgt, tinfo = polish_piece(sch, c, rule['polish'])
                stats['wall_polish'] += tinfo.get('wall_s', 0.0)
                stats['polish_passes'].append(int(tinfo['polish_passes']))
                if tgt is not None:
                    kind = 'polish'
                    stats['polish_ok'] += 1
                else:
                    stats['polish_failed'] += 1
                    rr = str(tinfo.get('polish_reason')).split(' ')[0]
                    stats['polish_reasons'][rr] = stats['polish_reasons'].get(rr, 0) + 1
                if tgt is not None and n_audit_left > 0:     # the pre-registered independent check (a Newton root)
                    ta = time.time()
                    ust, ainfo = ustar_of(sch, c, {}, 'audit')
                    stats['wall_audit'] += time.time() - ta
                    aud = dict(audit=1, audit_newton_converged=int(ust is not None), audit_nk_its=ainfo.get('its'),
                               audit_nk_res=ainfo.get('res'))
                    if ust is not None:
                        aud['_ustar'] = ust
                    n_audit_left -= 1
                    stats['audit_pieces'] += 1
            else:
                stats['failed_pieces'] += 1
                if budget - spent > 0.0:
                    tn = time.time()
                    ust, ninfo = ustar_of(sch, c, {}, 'failed')
                    spent += time.time() - tn
                    ledger[lk] = spent                   # review 2 Nov: written after every solve (a later crash keeps it)
                    _wjson(os.path.join(root, LEDGER), ledger)
                    tinfo = dict(nk_its=ninfo.get('its'), nk_res=ninfo.get('res'), ustar_start=ninfo.get('start'))
                    if ust is not None:
                        tgt, kind = ust, 'newton'
                        stats['failed_newton_ok'] += 1
                    else:
                        tinfo['no_target_reason'] = 'failed piece: Newton did not converge'
                        stats['failed_newton_no_root'] += 1
                else:
                    tinfo = dict(no_target_reason='failed-piece Newton budget spent')
                    stats['failed_budget_exhausted'] += 1
        except NUMERIC_ERRORS as e:
            tgt, kind, aud = None, None, None
            tinfo = dict(tinfo, target_error='%s: %s' % (type(e).__name__, str(e)[:160]))
            stats['target_error'] += 1
        for pos in poss:
            src = pos2f[pos]
            with np.load(src, allow_pickle=False) as z:
                arrs = {k: np.array(z[k]) for k in z.keys()}
            sc = json.loads(str(arrs['_scalars']))
            u, dup = arrs['u'], arrs['dup']
            ax = tuple(range(1, np.ndim(dup)))
            arrs['un'] = np.asarray(c['u0'], dtype=np.float64)
            sc.update(sd_field=np.max(np.abs(dup), axis=ax).tolist(),
                      su_field=np.max(np.abs(u - arrs['un']), axis=ax).tolist(),
                      third=third_of(sc['t_step'], t0, T), has_target=int(tgt is not None), target_kind=kind,
                      piece_h_over_dt=float(sc['h']) / float(sc['parent_dt']),
                      piece_depth=piece_depth(sc['h'], sc['parent_dt']), piece_rule_version=rule.get('version'),
                      **{k_: v_ for k_, v_ in tinfo.items() if k_ not in ('polish_rates', 'polish_d', 'wall_s')})
            if 'polish_rates' in tinfo:
                sc.update(polish_rates=list(tinfo['polish_rates']), polish_d=list(tinfo['polish_d']),
                          polish_wall_s=tinfo.get('wall_s'))
            if tgt is not None:
                arrs['ustar'] = np.asarray(tgt, dtype=np.float64)
                e = float(sch.p.norm(xp.asarray(u) - xp.asarray(tgt)))
                sc.update(e_k=e, q_exact=float(sch.p.norm(xp.asarray(u) + xp.asarray(dup) - xp.asarray(tgt))) / max(
                    e, 1e-300))
                stats['with_target'] += 1
            if aud is not None:
                a_ = {k_: v_ for k_, v_ in aud.items() if k_ != '_ustar'}
                if '_ustar' in aud:
                    us = xp.asarray(aud['_ustar'])
                    den = float(sch.p.norm(us - xp.asarray(u) - xp.asarray(dup)))
                    gap = float(sch.p.norm(xp.asarray(tgt) - us))
                    a_.update(audit_r=gap / max(den, 1e-300), audit_target_size=den, audit_root_gap=gap)
                    stats['audit_records'] += 1
                sc.update(a_)
            arrs['_scalars'] = np.array(json.dumps(sc, default=_jd))
            _savez(os.path.join(d, 'p_%d.npz' % j), **arrs)
            sel.append(pos)
            j += 1
            stats['drawn'] += 1
    stats['wall_failed_newton'] = spent
    ledger[lk] = spent
    _wjson(os.path.join(root, LEDGER), ledger)
    return sel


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


def load_ctx(f):
    """a spool ctx file (the step equation of a stored step; temporary, deleted after the run's draw)"""
    with np.load(f) as z:
        c = {k: np.array(z[k]) for k in z.keys()}
    c['kind'] = str(c['kind'])
    return c


def read_scalars(f):
    """the scalars of a record file plus its array names (value True), without loading the arrays (reports, counts)"""
    with np.load(f, allow_pickle=False) as z:
        r = {k: True for k in z.files if k != '_scalars'}
        r.update(json.loads(str(z['_scalars'])))
    return r


# ------------------------------------------------------------------------------------------------ placeholder rebuild
# Job 2 fixes spec v2 (ruling 1) and Sanaa's 28 Oct pass-0 ruling; audit K0_AUDIT_3D.md defect 1.  The trainer's q is the
# record's q_in = rhem3.g7_q_in; at pass 0 q_in = min(1, p), p = crate_p, the carried pass-1 rate: p <- max(0.3 p, q_D,1) at
# every pass 1 that reaches its update (the 1.0 seed before any).  A pass-0 record is a PLACEHOLDER iff p is still its seed
# (no real pass-1 rate measured yet in the run).  Job 1's code (48ad6384) also updated p from a NaN pass 1 (max(0.3 p, nan) =
# 0.3 p, flag cleared): that p and every p after it until the max() washes it out are made up.  Its files are never
# rewritten; the loader replays the run's attempts in time order and rebuilds, per pass-0 row:
#   placeholder = 1 iff no earlier 'real' pass-1 event (q_D present and finite); an attempt the traces do not show (the
#   main attempt of a non-stored sub-step-fallback step, a possible Phi-first stop at pass 1 there) is 'unknown': the flag
#   stays 1 (conservative) unless a later stored flag 1 proves no event happened (counted 'ambiguous');
#   q_in = g7_q_in(0, p_fixed) = min(1, p_fixed), p_fixed = the p of the FIXED rule (real events only, from the stored
#   q_D values, the scheme's own float operations); undecidable (an unknown attempt after a NaN event) -> q_in_unknown = 1,
#   not trained.  The stored q_in is kept as q_in_stored.
# Self-checks (L003 / L008), any failure raises (STOP), never a guess: the replay of Job 1's own rule (real or NaN event)
# reproduces every determinate stored flag (Job 1 rows) / the fixed rule reproduces the stored flag (fixed-code rows,
# placeholder_rule 'p_seed'); p of Job 1's rule == the steps trace's crate_p_start of every attempt and min(1, p) == the
# stored `rate` of every pass-0 row (bit for bit); before any NaN event the rebuilt q_in == the stored `rate`; fixed-code
# rows: stored q_in == rate == the rebuilt q_in; every pass-0 candidate sits on a known attempt; the steps trace and the
# candidates agree on the pass-1 event of every stored formula step.
ATT_ORDER = {'main': 0, 'rational_fallback': 1, 'retry': 2}
REBUILD_LOG = {}                    # run dir -> summary (one rebuild per run per process; train.py writes it to the manifest)
RULE_P = 'p_seed'                   # the placeholder rule of the fixed code's rows (rhem3 _passes_g7)


def _fin(x):
    return x is not None and bool(np.isfinite(float(x)))


def _ev(e):
    """(pass-1 event, its q_D) of one attempt from its pass-1 entry (pass log ent, or a candidate row's scalars)"""
    if e is None or e.get('q_D') is None:
        return 'none', None
    return ('real', float(e['q_D'])) if _fin(e['q_D']) else ('fake', None)


def _timeline(steps, cand):
    """[dict(t, att, ev, q1, p0, src)] of every formula-step attempt of a run, in time order (p0 = the steps trace's
    crate_p_start, None where not recorded)"""
    by_t = {}
    for x in cand:
        if x.get('kind') == 'three':
            by_t.setdefault(float(x['t_step']), []).append(x)
    out = []
    for rec in steps:
        kind = rec.get('kind') if isinstance(rec, dict) else None
        if kind == 'three_step':
            atts = (rec.get('g7') or {}).get('attempts')
            if atts is None:
                raise ValueError('steps trace: a formula step at t %s without its g7 attempt log' % rec.get('t_from'))
            for a in atts:
                e1 = next((e for e in a.get('passes') or [] if int(e.get('k', -1)) == 1), None)
                ev, q1 = _ev(e1)
                out.append(dict(t=float(rec['t_from']), att=a['attempt'], ev=ev, q1=q1, p0=a.get('crate_p_start'),
                                src='steps'))
        elif kind == 'three_step_substep_fallback':
            t = float(rec['t_from'])
            rows = by_t.get(t, [])
            if rows:                                     # a stored step: every attempt's rows are candidates
                for att in sorted({x['attempt'] for x in rows}, key=lambda a: ATT_ORDER[a]):
                    e1 = next((x for x in rows if x['attempt'] == att and int(x['k']) == 1), None)
                    ev, q1 = _ev(e1)
                    out.append(dict(t=t, att=att, ev=ev, q1=q1, p0=None, src='candidates'))
                continue
            n_att = 1 + int(rec.get('n_retry', 0) or 0) + int(rec.get('n_predfb', 0) or 0)
            rates = rec.get('attempt_rates') or []       # the LAST attempt's pass history (rhem3 _step_1d)
            if len(rates) >= 2:
                ev, q1 = ('real', float(rates[1])) if _fin(rates[1]) else ('fake', None)
            else:
                ev, q1 = 'none', None
            if ev == 'none' and int(rec.get('n_phi_first', 0) or 0) > 0:
                ev = 'unknown'                           # a Phi-first stop at pass 1 leaves no pass history
            out += [dict(t=t, att='?', ev='unknown', q1=None, p0=None, src='not stored')] * (n_att - 1)
            out.append(dict(t=t, att='?last', ev=ev, q1=q1, p0=None, src='steps (last attempt)'))
    return out


def rebuild_placeholders(dd, m=None):
    """the rebuilt pass-0 values of every three-step pass-0 candidate of one run: ({pos: (placeholder, t, attempt, q_in,
    q_in_unknown)}, summary).  Raises when a stored trace is missing (L026) or contradicts the replay (block comment)."""
    if dd in REBUILD_LOG:
        return REBUILD_LOG[dd]['_flags'], REBUILD_LOG[dd]
    cp, spp = os.path.join(dd, 'candidates.json.gz'), os.path.join(dd, 'steps.json.gz')
    for f in (cp, spp):
        if not os.path.exists(f):
            raise ValueError('placeholder rebuild: %s is missing (the rebuild never defaults to the stored flag)' % f)
    cand, steps = _rjson(cp), _rjson(spp)
    tl = _timeline(steps, cand)
    rows0 = {}
    for x in cand:
        if x.get('kind') == 'three' and int(x['k']) == 0:
            rows0.setdefault((float(x['t_step']), x['attempt']), []).append(x)
    known = {(e['t'], e['att']) for e in tl}
    lost = sorted(set(rows0) - known)
    if lost:
        raise ValueError('placeholder rebuild %s: pass-0 candidates on attempts the steps trace does not have: %s' % (dd, lost[:5]))
    ev_c = {}
    for x in cand:
        if x.get('kind') == 'three' and int(x['k']) == 1:
            ev_c[(float(x['t_step']), x['attempt'])] = _ev(x)
    for e in tl:
        key = (e['t'], e['att'])
        if e['src'] == 'steps' and key in ev_c and ev_c[key][0] != e['ev']:
            raise ValueError('placeholder rebuild %s: t %s %s: steps trace says %s, candidates say %s' % (
                dd, e['t'], e['att'], e['ev'], ev_c[key][0]))
        if e['src'] == 'steps' and key in rows0 and key not in ev_c and e['ev'] != 'none':
            raise ValueError('placeholder rebuild %s: t %s %s: a pass-1 event %s with no pass-1 candidate' % (
                dd, e['t'], e['att'], e['ev']))
    from integrators.scheme.rhem3 import g7_q_in         # THE q function (one code path with the scheme)
    flags = {}
    S = dict(k0_candidates=sum(len(v) for v in rows0.values()), attempts=len(tl), changed=0, changed_0_to_1=0,
             changed_1_to_0=0, ambiguous=0, fake_events=0, unknown_events=0, real_events=0, q_in_rebuilt_differs=0,
             q_in_unknown=0, compared_flags=0, compared_rate=0, compared_p0=0, rule_rows={})
    meas, amb = False, False                             # fixed rule: a real pass-1 event happened / undecidable
    meas_bug, bug_known = False, True                    # Job 1's rule: a real OR NaN pass-1 event happened
    pf, pb = 1.0, 1.0                                    # p under the fixed rule / under Job 1's rule (None: unknown)
    desync = False                                       # pf may differ from pb (after a NaN or an unseen attempt)
    saved = None                                         # (pb, pf, desync) before the first unseen attempt, for a stored
    #                                                      flag 1 that proves nothing happened in it
    # p <= 1 without a net (every update is a rate-tested q <= 1): a real q1 >= 0.3 then sets p = q1 exactly, whatever p
    # was (0.3 p <= 0.3 <= q1) -- the max() washes a made-up / unknown p out.  With a net (Phi-first) p may exceed 1: off.
    bound_ok = not ((m or {}).get('loop_net'))
    for e in tl:
        where = 'placeholder rebuild %s: t %s %s' % (dd, e['t'], e['att'])
        if e['p0'] is not None:                          # Job 1's p at the attempt start, as the scheme recorded it
            if pb is not None and float(e['p0']) != pb:
                raise ValueError('%s: the Job-1-rule p replay gives %r, the steps trace %r -- STOP' % (where, pb, e['p0']))
            S['compared_p0'] += int(pb is not None)
            pb = float(e['p0'])
            if pf is None and not desync:
                pf = pb
        for x in rows0.get((e['t'], e['att']), []):
            st_ = int(x['placeholder'])
            rule = x.get('placeholder_rule') or 'job1_p_seed'
            S['rule_rows'][rule] = S['rule_rows'].get(rule, 0) + 1
            rate = float(x['rate'])
            if rule == 'job1_p_seed' and not bug_known and st_ == 1 and saved is not None:
                pb, pf, desync = saved                   # a stored flag 1: nothing (real or NaN) happened unseen
                saved = None
            if pb is None and rate < 1.0:                # the stored rate = min(1, p) gives p back exactly below 1
                pb = rate
                if pf is None and not desync:
                    pf = pb
            if pb is not None:
                if g7_q_in(0, pb, None, False) != rate:
                    raise ValueError('%s: min(1, p) of the Job-1-rule replay %r != stored rate %r -- STOP' % (where, pb, rate))
                S['compared_rate'] += 1
            if rule == RULE_P:
                if not amb and st_ != (0 if meas else 1):
                    raise ValueError('%s: fixed-code flag %d, the replay gives %d -- STOP' % (where, st_, 0 if meas else 1))
                S['compared_flags'] += int(not amb)
                if amb and st_ == 1:
                    amb = False
            elif rule == 'job1_p_seed':
                if not bug_known:                        # the stored flag settles the Job-1-rule state
                    meas_bug, bug_known = st_ == 0, True
                    if st_ == 1:                         # nothing (real or NaN) happened in the unknown attempts
                        amb = False
                elif (0 if meas_bug else 1) != st_:
                    raise ValueError('%s: the Job-1-rule replay gives %d, stored %d -- the trace is not understood: '
                                     'STOP' % (where, 0 if meas_bug else 1, st_))
                else:
                    S['compared_flags'] += 1
            else:
                raise ValueError('%s: unknown placeholder_rule %r' % (where, rule))
            new = 0 if meas else 1
            S['ambiguous'] += int(amb)
            qn = None if pf is None else g7_q_in(0, pf, None, False)
            if rule == RULE_P and qn is not None and not (float(x['q_in']) == qn == rate):
                raise ValueError('%s: fixed-code q_in %r / rate %r, the replay gives %r -- STOP' % (where, x['q_in'], rate, qn))
            if qn is not None and not desync and qn != rate:
                raise ValueError('%s: rebuilt q_in %r != stored rate %r with the two p in step -- STOP' % (where, qn, rate))
            if rule == RULE_P and qn is None:
                qn = float(x['q_in'])                    # the fixed code's record IS the fed value
            S['q_in_unknown'] += int(qn is None)
            S['q_in_rebuilt_differs'] += int(qn is not None and qn != rate)
            flags[int(x['pos'])] = (new, e['t'], e['att'], qn, int(qn is None))
            if new != st_:
                S['changed'] += 1
                S['changed_0_to_1' if new else 'changed_1_to_0'] += 1
        # the attempt's own pass-1 event, after its pass-0 rows (the scheme's float operations)
        if e['ev'] == 'real':
            meas = meas_bug = bug_known = True
            amb = False
            q1 = e['q1']
            wash = bound_ok and q1 >= 0.3
            pb = max(0.3 * pb, q1) if pb is not None else (q1 if wash else None)
            pf = max(0.3 * pf, q1) if pf is not None else (q1 if wash else None)
            if pb is not None and pf is not None and pb == pf:
                desync = False
            saved = None
            S['real_events'] += 1
        elif e['ev'] == 'fake':
            meas_bug = bug_known = True
            pb = None if pb is None else max(0.3 * pb, float('nan'))     # = 0.3 pb, Job 1's builtin max
            desync = True
            saved = None
            S['fake_events'] += 1
        elif e['ev'] == 'unknown':
            S['unknown_events'] += 1
            if not meas:
                amb = True
            if not meas_bug:
                bug_known = False
                if saved is None:
                    saved = (pb, pf, desync)
            pb = pf = None
            desync = True
    if S['changed_1_to_0']:
        raise ValueError('placeholder rebuild %s: %d flags would go 1 -> 0 (the rebuild can only restore placeholders)' % (
            dd, S['changed_1_to_0']))
    S['_flags'] = flags
    REBUILD_LOG[dd] = S
    print('  placeholder rebuild %s: %d pass-0 three-step candidates (%s): placeholder (p still the seed) flags changed %d '
          '(0 -> 1; %d ambiguous, set 1); pass-0 q_in = min(1, p) rebuilt: %d differ from the stored rate (a NaN-made p), '
          '%d undecidable (not trained); pass-1 events: %d real, %d NaN, %d unseen; checks: %d flags, %d rates, %d p '
          'starts reproduced' % (dd, S['k0_candidates'], S['rule_rows'], S['changed'], S['ambiguous'],
                                 S['q_in_rebuilt_differs'], S['q_in_unknown'], S['real_events'], S['fake_events'],
                                 S['unknown_events'], S['compared_flags'], S['compared_rate'], S['compared_p0']), flush=True)
    return flags, S


def apply_rebuild(r, flags, dd=''):
    """set a loaded record's pass-0 values to the rebuilt ones (three-step pass 0): placeholder (stored kept as
    placeholder_stored), q_in = min(1, p_fixed) (stored kept as q_in_stored), q_in_unknown; the record must be the
    candidate it claims to be"""
    if r.get('kind') != 'three' or int(r['k']) != 0:
        return r
    pos = int(r['pos'])
    if pos not in flags:
        raise ValueError('placeholder rebuild %s: record at candidate %d is not a pass-0 three-step candidate' % (dd, pos))
    new, t, a, qn, qunk = flags[pos]
    if float(r['t_step']) != t or r['attempt'] != a:
        raise ValueError('placeholder rebuild %s: record at candidate %d is (t %s, %s), the candidate (t %s, %s)' % (
            dd, pos, r['t_step'], r['attempt'], t, a))
    r['placeholder_stored'] = int(r['placeholder'])
    r['placeholder'] = int(new)
    r['q_in_stored'] = r.get('q_in')
    r['q_in'] = float('nan') if qn is None else float(qn)
    r['q_in_unknown'] = int(qunk)                    # p undecidable after a NaN event: not trained (keep_record)
    return r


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
    plan = Fm.run_plan(fam, params, fields, u, float(cx.S.h_rk3), fields.dx, cfl_ext=EXTRA_CFL.get(fam, ()))
    info = dict(cx.info, family=fam, params=params, numbers=plan['numbers'], case_json=os.path.join(root, '_setup', case),
                hess_mode=getattr(prob, 'hess_mode', None), hess_err=getattr(prob, 'hess_err', None),
                solve_tol=JH.SOLVE_TOL, smoke=Fm.SMOKE or None)
    return dict(prob=prob, fields=fields, u0=u, t0=0.0, h_rk3=float(cx.S.h_rk3), dx=fields.dx, family=fam, params=params,
                plan=plan, info=info)


def scheme(prob, fields, net, rec, rule, opts=None):
    """the data-lane scheme of one data rule: 'g7' = rules 'g7' (default); 'tight' = rules '1d' + pass_tight (v3).
    opts (n2rt piece data, 2 Nov; None = as before): extra rhem3 options of rules 'g7' (fallback_schedule, substep_net)"""
    from integrators.scheme import rhem3 as R3
    if rule == 'tight':
        if opts:
            raise ValueError('scheme options %s: rules g7 only' % opts)
        sch = R3.RHEM3(prob, fields=fields, pass_net=net, record_passes=rec, pass_tight=TIGHT, rules='1d')
    elif rule == 'g7':
        sch = R3.RHEM3(prob, fields=fields, pass_net=net, rules='g7', **(opts or {}))
    else:
        raise ValueError('--data-rule %r: g7 or tight' % rule)
    sch.data_recorder = rec
    return sch


def _hist(xp, c):
    S = {k: xp.asarray(c[k]) for k in HIST_KEYS if k != 't'}
    S['t'] = float(c['t'])
    return S


def ustar_of(sch, c, cache, key):
    """the root u* of a context's step equation by full-Jacobian NK to NK_TOL from the predictor ONLY (ruling c, 27 Oct:
    no retry from another start; no root => no target); cached per context.  Returns (u* or None, info)"""
    if key in cache:
        return cache[key]
    xp = sch.p.xp
    keep = sch.gmres_max
    sch.gmres_max = NEWTON_GMRES_MAX
    tried = []
    try:
        if c['kind'] == 'three':
            S = _hist(xp, c)
            starts = [('predictor', c['u_pred'])]               # ruling c (27 Oct): no retry from another start
            solve = lambda u_s: sch.fixed_point_full_nk(S, float(c['h']), xp.asarray(u_s), tol=NK_TOL, maxit=NK_MAXIT)
        else:
            starts = [('predictor', c['uP'])]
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


def _check_train_draw(split, train_draw):
    """the training draw asked for a split: one of TRAIN_DRAWS; anything but 'thirds' on a '_loop' split only (the base
    records of Job 1 are never redrawn)"""
    if train_draw not in TRAIN_DRAWS:
        raise SystemExit('train draw %r: one of %s' % (train_draw, TRAIN_DRAWS))
    if train_draw != 'thirds' and not split.endswith('_loop'):
        raise SystemExit('REFUSED: train draw %r on split %s: the q-quota draw is for the _loop splits only' % (
            train_draw, split))


def generate_run(root, split, case, label, rung, variant='picard', net_dir=None, rule=DEFAULT_RULE, ctx=None,
                 verbose=True, train_draw='thirds', kmax=None, sub_per_run=None, rec_extras=False, scheme_opts=None,
                 piece_draw=None, per_run=None, piece_rule=None):
    """one (case, rung) run -> its candidates, draw, targets and files (resumable: a drawn run is skipped).
    train_draw: 'thirds' (default, today's draw) | 'qquota' (v2 band quota, '_loop' splits only); one draw per split (a run
    drawn under another one, or a split chain begun under another one, is refused: move it aside).
    n2rt (3-D NN2 retrain; None / False = exactly as before): kmax = the deepest recorded / drawn pass (default KMAX);
    sub_per_run = the sub-step draw size (default SUB_PER_RUN; 0 = no sub-step draw and no sub-step arrays);
    rec_extras = the recorder also stores D_(k-1) of every row and the run writes the scheme's norm weights (norm_w.npy);
    scheme_opts = extra rhem3 options of the run's scheme (piece data: fallback_schedule 'halves', substep_net 'on');
    piece_draw = dict(sizes=(fractions of dt), kmin=k) -> the sub-step draw takes the FALLBACK pieces of those sizes and
    passes k >= kmin only (piece_ok); per_run = the training (three-step) draw size (default PER_RUN; 0 = none).
    piece_rule (n2p, spec NN2_PIECE_DATA_ARMP v1; None = as before): the n2p piece draw + polish / failed-piece Newton /
    audit targets (piece_targets), files p_<j>.npz, meta n_selected_piece / stats_piece / piece_table; the recorder
    tags every one-step row with its solve's pass count and keeps arrays of the eligible piece rows only"""
    _check_train_draw(split, train_draw)
    km = KMAX if kmax is None else int(kmax)
    d = os.path.join(sdir(root, split), case, label)
    mp = os.path.join(d, 'meta.json')
    key = '%s/%s' % (case, label)
    ch = chain_load(root, split)
    if os.path.exists(mp) and _rjson(mp).get('finished') is not None and key in ch['done']:
        if _rjson(mp).get('draw_rule') != DRAW_RULE:
            raise RuntimeError('%s: drawn under draw rule %r, this code is %r (move the old root aside)' % (
                d, _rjson(mp).get('draw_rule'), DRAW_RULE))
        if _rjson(mp).get('train_draw', 'thirds') != train_draw:
            raise RuntimeError('%s: drawn with train draw %r, this job asks %r (move the old root aside)' % (
                d, _rjson(mp).get('train_draw', 'thirds'), train_draw))
        return _rjson(mp)
    if ch['done'] and ch.get('train_draw', 'thirds') != train_draw:
        raise RuntimeError('chain %s: %d runs drawn with train draw %r, this job asks %r (one draw per split: move the '
                           'split aside)' % (split, len(ch['done']), ch.get('train_draw', 'thirds'), train_draw))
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
    per_run = int(_SMK.get('per_run', PER_RUN if per_run is None else int(per_run)))   # CPU smoke: fewer (in meta)
    if probe:
        n_dt = 1
    spr = int(_SMK.get('sub_per_run', SUB_PER_RUN if sub_per_run is None else int(sub_per_run)))
    rec = Recorder(os.path.join(d, 'spool'), fields.g, rule, kmax=km, probe=probe, parent_dt=dt,
                   store_D_prev=bool(rec_extras), sub_arrays=(sub_per_run is None or spr > 0 or piece_rule is not None),
                   piece_extras=(dict(pmin=int(piece_rule['pmin']), per_piece=int(piece_rule['per_piece']),
                                      cap=max(1, int(piece_rule['per_run']) // int(piece_rule['per_piece'])), t0=t0,
                                      T=t0 + float(C['plan']['T_end']), key=key)
                                 if piece_rule is not None else None))
    if rec_extras:                                       # n2rt: the scheme norm's weights (a-priori true contraction rho_k)
        np.save(os.path.join(d, 'norm_w.npy'), np.asarray(prob.w, dtype=np.float64))
    sch = scheme(prob, fields, net, rec, rule, scheme_opts)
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
    sel, sel_sub, sel_piece = [], [], []
    stats_piece = {}
    stats = dict(drawn=0, with_target=0, no_root=0, no_root_accepted=0, no_root_divergent=0, divergent=0, rejected=0,
                 substep=0, placeholder=0, newton_missing=0, target_error=0, per_third=[0] * N_THIRDS,
                 candidates_per_third=[0] * N_THIRDS, nk_its=[], vs_accepted_max=0.0)
    stats_sub = dict(drawn=0, with_target=0, no_root=0, no_root_accepted=0, no_root_divergent=0, divergent=0, rejected=0,
                     substep=0, placeholder=0, newton_missing=0, target_error=0, per_third=[0] * N_THIRDS, nk_its=[],
                     vs_accepted_max=0.0)
    t2 = time.time()
    for t in rec.t_all:
        stats['candidates_per_third'][third_of(t, t0, T_end)] += 1
    # the TRAINING draw: original-dt (three-step) candidates only, accepted and rejected attempts alike, by draw_thirds
    # with the chained generator (identical to the earlier draw when a run has no sub-step candidate); the sub-step
    # candidates: a separate capped draw with its own per-run generator (the training chain never sees it)
    sub_per_run = spr
    slim = train_draw == 'qquota'                        # the slim in-loop records (SLIM_DROP above)
    if slim:
        sub_per_run = 0                                  # no sub-step records (their candidates are still counted)
    slim_drop = SLIM_DROP[variant] if slim else ()
    kinds = [x['kind'] for x in rec.cand]
    tc3, short = train_thirds(kinds, rec.k_all, rec.t_all, t0, T_end, per_run, kmax=km)
    stats.update(train_candidates_per_third=tc3, shortfall_per_third=short,
                 sub_candidates=sum(1 for x in kinds if x != 'three'))
    # q_band bands of every candidate (v3; recorded under both draws, used by the draw under 'qquota' only)
    bands = [cand_band(x) for x in rec.cand]
    stats.update(q_band_names=list(QQ_NAMES), q_band_def=Q_BAND_LABEL,
                 q_band_candidates_per_third=qband_counts(rec.cand, t0, T_end, kmax=km),
                 q_band_kinds_candidates=q_band_kinds(rec.cand, kmax=km))
    fdres = []
    try:                                                 # the draw and the targets (numerical failures: this run only)
        if ok and rec.k_all and not probe:
            idx, idx_sub = draw_run(rng, kinds, rec.k_all, rec.t_all, t0, T_end, key, per_run, sub_per_run, kmax=km,
                                    bands=(bands if train_draw == 'qquota' else None),
                                    sub_ok=(None if piece_draw is None else [piece_ok(x, piece_draw) for x in rec.cand]))
            pos2f = dict(rec.files)
            cache = {}
            xp = sch.p.xp
            todo = [('r', j, int(i), stats, sel) for j, i in enumerate(idx)] +                    [('s', j, int(i), stats_sub, sel_sub) for j, i in enumerate(idx_sub)]
            for pre, j, i, st_, sl_ in todo:
                src = pos2f[int(i)]
                r = read_row(src)
                cf = os.path.join(rec.d, r['ctx_file'])
                c = load_ctx(cf)
                if pre == 'r' and r['kind'] == 'three' and sum(not x.get('skipped') for x in fdres) < FD_PER_RUN:
                    try:                                     # on a REAL record; a skipped check goes on to the next one
                        fx = fd_one(sch, _hist(xp, c), float(c['h']), r['u'])
                    except NUMERIC_ERRORS as e:
                        fx = _fd_skipped('%s: %s' % (type(e).__name__, str(e)[:160]))
                    fdres.append(dict(fx, record=j, t_step=r['t_step'], k=r['k'], accepted=r['accepted']))
                # a numerical failure of a target solve (a non-finite or inadmissible state inside GMRES: LinAlgError,
                # FloatingPointError) = no target for THIS record, counted (stats target_error), no target key (L010);
                # never a crash of the run (smoke 27083624)
                try:
                    if rule == 'tight' and r['kind'] == 'three' and r['accepted'] and not r['step_fallback']:
                        ust, info = c['u_next'], dict(converged=True, start='tight accepted state', its=0)
                    else:
                        ust, info = ustar_of(sch, c, cache, r['ctx_file'])
                except NUMERIC_ERRORS as e:
                    ust, info = None, dict(converged=False, start='predictor', error='%s: %s' % (type(e).__name__, str(e)[:160]))
                    cache[r['ctx_file']] = (None, info)
                    st_['target_error'] += 1
                xa, nsc = {}, {}
                if ust is not None:
                    try:
                        xa, nsc = newton_target(sch, c, r)
                    except NUMERIC_ERRORS as e:
                        nsc = dict(newton_ok=0.0, newton_L_not_at_iterate=0.0, newton_rel=float('nan'),
                                   newton_error='%s: %s' % (type(e).__name__, str(e)[:160]))
                        st_['target_error'] += 1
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
                    arrs.update({k_: v_ for k_, v_ in xa.items() if k_ not in slim_drop})
                    sc.update(nsc)
                    st_['newton_missing'] += int('xN' not in xa)
                    st_['with_target'] += 1
                    if info.get('its') is not None:
                        st_['nk_its'].append(int(info['its']))
                    if info.get('vs_accepted') is not None:
                        va_ = float(info['vs_accepted'])
                        st_['vs_accepted_max'] = va_ if not np.isfinite(va_) else float(np.nanmax([st_['vs_accepted_max'], va_]))
                else:                                            # no root => no target key (L010); counted
                    st_['no_root'] += 1
                    st_['no_root_accepted'] += int(sc['accepted'])
                    st_['no_root_divergent'] += int(sc['divergent'])
                    sc['nk_tried'] = info.get('tried')
                    if info.get('error'):
                        sc['target_error'] = info['error']
                arrs['_scalars'] = np.array(json.dumps(sc, default=_jd))
                _savez(os.path.join(d, '%s_%d.npz' % (pre, j)), **arrs)
                sl_.append(int(i))
                st_['drawn'] += 1
                st_['per_third'][sc['third']] += 1
                st_['divergent'] += sc['divergent']
                st_['rejected'] += int(not sc['accepted'])
                st_['substep'] += int(sc['kind'] == 'one')
                st_['placeholder'] += int(sc.get('placeholder', 0))
            if piece_rule is not None:                   # n2p: the piece records (after the training draw's targets)
                sel_piece = piece_targets(sch, rec, rec.cand, key, t0, T_end, piece_rule, d, root, stats_piece,
                                          ledger_key='%s/%s' % (split, key))
    except NUMERIC_ERRORS as e:                          # a numerical failure outside the per-record guards: the run
        import traceback                                 # is recorded as failed, its drawn files removed, the draw state
        traceback.print_exc()                            # left as before the run (a failed run draws nothing: 1-D
        ok, err = False, ('targets: %s: %s' % (type(e).__name__, e))[:200]     # load_passes); the order goes on (27083624)
        for pre_, n_ in (('r', len(sel)), ('s', len(sel_sub)), ('p', len(sel_piece) + 2 * len(rec.cand))):
            for j in range(n_ + 1):
                fj = os.path.join(d, '%s_%d.npz' % (pre_, j))
                if os.path.exists(fj):
                    os.remove(fj)
        sel, sel_sub, sel_piece = [], [], []
        stats_piece = dict(failed_in_targets=1) if piece_rule is not None else {}
        for k_ in ('drawn', 'with_target', 'no_root', 'no_root_accepted', 'no_root_divergent', 'divergent', 'rejected',
                   'substep', 'placeholder', 'newton_missing', 'target_error'):
            stats_sub[k_] = 0
        stats_sub.update(per_third=[0] * N_THIRDS, nk_its=[], vs_accepted_max=0.0)
        for k_ in ('drawn', 'with_target', 'no_root', 'no_root_accepted', 'no_root_divergent', 'divergent', 'rejected',
                   'substep', 'placeholder', 'newton_missing', 'target_error'):
            stats[k_] = 0
        stats.update(per_third=[0] * N_THIRDS, nk_its=[], vs_accepted_max=0.0, failed_in_targets=1)
        rng.bit_generator.state = state_before
    stats['q_band_drawn_per_third'] = qband_counts(rec.cand, t0, T_end, pos=sel, kmax=km)  # the rows written (none if failed)
    stats['q_band_kinds_drawn'] = q_band_kinds(rec.cand, pos=sel, kmax=km)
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
                selected_rows=sel, n_selected=len(sel), stats=stats, per_run=per_run,
                draw_rule=DRAW_RULE, train_draw=train_draw,
                slim=(dict(substeps=False, dropped_arrays=list(slim_drop), variant=variant) if slim else None),
                selected_rows_sub=sel_sub, n_selected_sub=len(sel_sub), stats_sub=stats_sub, sub_per_run=sub_per_run,
                kmax=km, seed=SEED,
                n2rt=(dict(rec_extras=True, D_prev_stored=True, norm_w='norm_w.npy', sub_arrays=rec.sub_arrays)
                      if rec_extras else None),
                scheme_opts=scheme_opts or None, piece_draw=piece_draw,
                piece_candidates=(None if piece_draw is None else piece_counts(cand, piece_draw)),
                piece_rule=piece_rule, selected_rows_piece=sel_piece, n_selected_piece=len(sel_piece),
                stats_piece=(stats_piece if piece_rule is not None else None),
                piece_table=(piece_table(cand) if piece_rule is not None else None),
                piece_spool=(dict(peak_bytes=rec.spool_peak, pieces_seen=rec.n_res_seen, evicted=rec.n_evicted,
                                  reservoir_cap=rec.piece_extras['cap']) if piece_rule is not None else None),
                probe=probe, truncated_at=truncated, smoke=_SMK or None, fdcheck=fdres,
                chain_state_before=state_before, chain_state_after=rng.bit_generator.state, counters=counters,
                wall=wall_run, wall_targets=time.time() - t2, code_hash=code_hash(), loop_net=net_meta, info=C['info'],
                solve_tol=os.environ.get('S5_SOLVE_TOL'),
                nk=dict(tol=NK_TOL, maxit=NK_MAXIT, gmres_max=NEWTON_GMRES_MAX),
                newton=dict(rtol=NEWTON_RTOL, gmres_max=NEWTON_GMRES_MAX, jacobian=NEWTON_JACOBIAN))
    _wjson(mp, meta)
    ch['done'] = ch['done'] + [key]
    ch['state'] = rng.bit_generator.state
    if train_draw != 'thirds':                           # the split's draw (absent = 'thirds': the chains as before)
        ch['train_draw'] = train_draw
    os.makedirs(sdir(root, split), exist_ok=True)
    _wjson(chain_path(root, split), ch)
    if verbose:
        print('  %s %s [%s]: dt %.4g, %d steps to T %.4g, %d stored (every %d): %d candidates %s, %d drawn (thirds %s, '
              'shortfall %s) + %d sub-step records apart, '
              '%d with target, %d no root (%d accepted), %d sub-step fallbacks%s (%.0fs + %.0fs targets); train draw %s, '
              'q_band bands %s per third: candidates %s, drawn %s; q_band kinds drawn %s' % (
                  split, key, rule, dt, Nt, T, rec.n_stored, n_dt, len(rec.k_all), meta['candidates_by_kind'], len(sel),
                  stats['per_third'], stats['shortfall_per_third'], len(sel_sub), stats['with_target'], stats['no_root'],
                  stats['no_root_accepted'],
                  int(counters.get('n_subfb', 0)), '' if ok else ' (FAILED: %s)' % err, wall_run, meta['wall_targets'],
                  train_draw, list(QQ_NAMES), stats['q_band_candidates_per_third'], stats['q_band_drawn_per_third'],
                  stats['q_band_kinds_drawn']),
              flush=True)
    return meta


def generate(root, split, case, variant='picard', net_dir=None, rule=DEFAULT_RULE, train_draw='thirds', **n2rt):
    """every rung of one case of the split, in the 1-D load order (one case per process: one context per process);
    train_draw 'qquota' (v2) on a '_loop' split only; n2rt = generate_run's kmax / sub_per_run / rec_extras (n2rt only)"""
    set_variant(variant)
    _check_train_draw(split, train_draw)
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
        generate_run(root, split, c, l, n, variant, net_dir, rule, ctx=ctx, train_draw=train_draw, **n2rt)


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
            if m.get('draw_rule') != DRAW_RULE:
                raise ValueError('%s: drawn under draw rule %r, this code is %r' % (dd, m.get('draw_rule'), DRAW_RULE))
            if (m.get('per_run'), m.get('kmax'), m.get('seed')) != (per_run, kmax, seed):
                raise ValueError('%s: drawn with per_run/kmax/seed %s, asked %s' % (dd, (m.get('per_run'), m.get('kmax'),
                                                                                         m.get('seed')), (per_run, kmax, seed)))
            if m.get('data_rule') not in DATA_RULES:          # L026: no default: the rebuild keys on it
                raise ValueError('%s: meta data_rule %r is not one of %s' % (dd, m.get('data_rule'), DATA_RULES))
            rules.add(m.get('data_rule'))
            if len(rules) > 1:
                raise ValueError('records of more than one data rule in one load: %s' % sorted(map(str, rules)))
            n_sel = int(m.get('n_selected', 0))
            g7 = m.get('data_rule') == 'g7'                              # ruling 1: the g7 placeholder flag, rebuilt per run
            flags = rebuild_placeholders(dd, m)[0] if (n_sel and g7) else None
            for j in range(n_sel):
                r = read_row(os.path.join(dd, 'r_%d.npz' % j))
                if flags is not None:
                    r = apply_rebuild(r, flags, dd)
                r.update(case=case, label=lab, N=int(np.shape(r['u'])[-1]), split=sp, Nt=m['Nt'], dt=m['dt'],
                         family=m.get('family'), data_rule=m.get('data_rule'))
                yield r


def load_passes(splits_csv, root, cases=None, per_run=PER_RUN, kmax=KMAX, seed=SEED):
    """iter_passes as a list (tests, small loads)"""
    return list(iter_passes(splits_csv, root, cases, per_run, kmax, seed))


def check(root, split, variant=None, rule=None, train_draw=None):
    """the stage gate of one split: every run drawn in order under the job's data rule, every drawn record readable with
    finite arrays, targets only where a root was found, every design point with target records, accepted-attempt records
    with a root, the Newton gates (convergence, d recomputed = recorded dup).  train_draw (None = not asked): every run's
    meta 'train_draw' (absent = 'thirds') must be it; a base split is 'thirds' whatever is asked"""
    if variant is not None:
        set_variant(variant)
    if train_draw is not None:
        _check_train_draw(split, train_draw)
    rep = dict(split=split, record_set=record_set(split), runs=0, finished=0, failed=0, records=0, with_target=0,
               no_root=0, no_root_accepted=0, accepted=0, newton_unconverged=0, newton_unconverged_one=0,
               newton_L_not_at_iterate=0, newton_L_not_at_iterate_one=0, newton_L_not_at_iterate_three=0,
               with_target_three=0, records_sub=0, with_target_sub=0, problems=[])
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
        if not m.get('finished'):
            rep.setdefault('failed_runs', []).append('%s/%s: %s' % (case, lab, m.get('fail')))
        if m.get('draw_rule') != DRAW_RULE:
            rep['problems'].append('%s: draw rule %r, this code is %r' % (dd, m.get('draw_rule'), DRAW_RULE))
        td_ = m.get('train_draw', 'thirds')
        if (not split.endswith('_loop') and td_ != 'thirds') or (train_draw is not None and td_ != train_draw):
            rep['problems'].append('%s: train draw %r, the job is %r' % (dd, td_, train_draw or 'thirds'))
        sl_ = m.get('slim')                              # the slim in-loop records: exactly what qquota writes
        if (td_ == 'qquota') != bool(sl_):
            rep['problems'].append('%s: train draw %r with slim %r' % (dd, td_, sl_))
        elif sl_ and (int(m.get('n_selected_sub', 0) or 0) or list(sl_.get('dropped_arrays') or []) !=
                      list(SLIM_DROP.get(sl_.get('variant'), ('?',))) or sl_.get('variant') != _VAR[0]):
            rep['problems'].append('%s: slim record set %r (n_selected_sub %r, variant %r)' % (
                dd, sl_, m.get('n_selected_sub'), _VAR[0]))
        if rule is not None and m.get('data_rule') != rule:
            rep['problems'].append('%s: data rule %r, the job is %r' % (dd, m.get('data_rule'), rule))
        if split.endswith('_loop') and (m.get('loop_net') or {}).get('variant') != _VAR[0]:
            rep['problems'].append('%s: loop net variant %r' % (dd, (m.get('loop_net') or {}).get('variant')))
        if int(m.get('n_selected', 0) or 0) and m.get('data_rule') == 'g7':     # ruling 1: the rebuild and its checks
            try:
                _, rb = rebuild_placeholders(dd, m)
                for k_ in ('changed', 'ambiguous', 'fake_events', 'unknown_events', 'q_in_rebuilt_differs',
                           'q_in_unknown'):
                    rep['rebuild_' + k_] = rep.get('rebuild_' + k_, 0) + int(rb[k_])
            except Exception as e:                       # noqa: BLE001
                rep['problems'].append('%s: placeholder rebuild: %s' % (dd, e))
        for j in range(int(m.get('n_selected_sub', 0) or 0)):      # the sub-step records (never trained on): apart
            f = os.path.join(dd, 's_%d.npz' % j)
            try:
                r = read_row(f)
                bad = [k for k in ARRAYS if r.get(k) is not None and not np.all(np.isfinite(r[k]))]
                if r.get('kind') != 'one':
                    bad.append('a %r record in the sub-step draw' % r.get('kind'))
                if not r.get('has_target') and any(k in r for k in TARGET_KEYS):
                    bad.append('a target key without a root (L010)')
                rep['records_sub'] += 1
                rep['with_target_sub'] += int(bool(r.get('has_target')))
                if bad:
                    rep['problems'].append('%s: %s' % (f, bad))
            except Exception as e:                       # noqa: BLE001
                rep['problems'].append('%s: %s' % (f, e))
        for j in range(int(m.get('n_selected', 0))):
            f = os.path.join(dd, 'r_%d.npz' % j)
            try:
                r = read_row(f)
                bad = [k for k in ARRAYS if r.get(k) is not None and not np.all(np.isfinite(r[k]))]
                if r.get('kind') != 'three':              # 28 Oct: the training draw is original-dt (three-step) only
                    bad.append('a %r record in the training draw' % r.get('kind'))
                if sl_ and any(k_ in r for k_ in (sl_.get('dropped_arrays') or [])):
                    bad.append('a dropped array %s in a slim record' % [k_ for k_ in sl_['dropped_arrays'] if k_ in r])
                rep['records'] += 1
                rep['accepted'] += int(r['accepted'])
                if r.get('has_target'):
                    if 'ustar' not in r:
                        bad.append('has_target but no ustar')
                    rep['with_target'] += 1
                    per_point[case] = per_point.get(case, 0) + 1
                    three = r.get('kind') == 'three'
                    if float(r.get('newton_L_not_at_iterate', 0.0)) == 1.0:
                        # no x_N: L was not formed at this iterate.  Under the g7 rule this is a ONE-STEP (sub-step)
                        # pass only: pass 0 of every one-step solve (L at the sub-step's start u0, the iterate is its
                        # guess uP) and the passes after a skipped refresh (1-D one-step rule: refresh only when the
                        # rate > 0.2, at most 3).  A g7 three-step pass always forms L at its iterate (rhem3 _passes_g7:
                        # setup(u) before every pass), so a g7 three-step record here is a defect (it would lose its
                        # Newton target): a problem.  Smoke 27087574: 3 of 12, all one-step ramp passes.
                        rep['newton_L_not_at_iterate'] += 1
                        rep['newton_L_not_at_iterate_three' if three else 'newton_L_not_at_iterate_one'] += 1
                        if three and m.get('data_rule') == 'g7':
                            bad.append('g7 three-step record with L not at its iterate (no Newton target)')
                    elif float(r.get('newton_ok', 0.0)) != 1.0:
                        rep['with_target_three'] += int(three)
                        rep['newton_unconverged' if three else 'newton_unconverged_one'] += 1
                    else:
                        rep['with_target_three'] += int(three)
                        if not float(r.get('d_recompute_rel', np.inf)) <= D_RECOMPUTE_TOL:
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
    ratio_gates(rep)
    return not rep['problems'], rep


def ratio_gates(rep, min_denom=None):
    """the share gates of check() (in place on rep): a share above its limit is a problem only when its denominator has
    >= MIN_RATIO_DENOM records; a smaller denominator is recorded in rep['small_sample'] (gate, numerator, denominator,
    the limit) and printed, never a STOP (2 Nov: job 27590366 stopped on 1 of 1).  A zero denominator: nothing to judge."""
    md = MIN_RATIO_DENOM if min_denom is None else int(min_denom)
    gates = (('no_root_accepted', 'accepted', NK_MAX_FAILED_ACCEPTED,
              'u* (full-Jacobian NK to %g) not found for %%d of %%d accepted-attempt records (> %g)' % (
                  NK_TOL, NK_MAX_FAILED_ACCEPTED)),
             # the Newton gate counts THREE-STEP records only, numerator and denominator alike (the trained records; 28
             # Oct: the denominator used to be every record with a target, sub-steps included, which diluted the share
             # ~2-3x in the r2 probe)
             ('newton_unconverged', 'with_target_three', NEWTON_MAX_UNCONVERGED,
              'Newton increment not at %g on %%d of %%d three-step target records (> %g): STOP, no looser tolerance' % (
                  NEWTON_RTOL, NEWTON_MAX_UNCONVERGED)))
    rep.setdefault('small_sample', [])
    rep['ratio_gate_min_denominator'] = md
    for num, den, lim, text in gates:
        n, d = int(rep.get(num, 0) or 0), int(rep.get(den, 0) or 0)
        if d <= 0:
            continue
        if d < md:
            note = dict(gate=num, numerator=n, denominator=den, n_denominator=d, limit=lim, judged=False,
                        would_exceed=bool(n > lim * d))
            rep['small_sample'].append(note)
            print('  check %s: share gate %s / %s NOT judged: %d of %d (< %d records in the denominator; limit %g)%s' % (
                rep.get('split'), num, den, n, d, md, lim, ' -- would exceed on this sample' if n > lim * d else ''),
                flush=True)
            continue
        if n > lim * d:
            rep['problems'].append(text % (n, d))
    return rep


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


def _trainable_counts(dd, m):
    """audit 7: per run, drawn vs trainable = the records train.keep_record keeps with the REBUILT flags (k <= kmax, not a
    placeholder, not q_in_unknown, a root found, three-step), and the Newton variant's (also a converged x_N); the
    trainer's later non-finite drops are counted in its own log (per run: drawn read vs trained)"""
    from ml3d.g7 import train as T
    n = int(m.get('n_selected', 0) or 0)
    out = dict(drawn=n, trainable=0, trainable_newton=0, placeholder_stored=0, placeholder_rebuilt=0, no_root=0)
    if 'xN' in ((m.get('slim') or {}).get('dropped_arrays') or []):
        out['trainable_newton'] = None                   # a slim picard loop run stores no xN: not countable
    if not n:
        return out
    flags = None
    if m.get('data_rule') == 'g7':
        flags, S = rebuild_placeholders(dd, m)
        out['placeholder_flags_changed_run'] = S['changed']
    for j in range(n):
        r = read_scalars(os.path.join(dd, 'r_%d.npz' % j))
        if flags is not None:
            r = apply_rebuild(r, flags, dd)
        out['placeholder_stored'] += int(r.get('placeholder_stored', r.get('placeholder', 0)))
        out['placeholder_rebuilt'] += int(r['placeholder'])
        out['no_root'] += int(not r.get('has_target'))
        if T.keep_record(r, KMAX):
            out['trainable'] += 1
            if out['trainable_newton'] is not None:
                out['trainable_newton'] += int(float(r.get('newton_ok', 0.0)) == 1.0 and 'xN' in r)
            qi = float(r['q_in']) if r.get('q_in') is not None else float('nan')   # the trainer's q (train.record_q)
            bq = qband_of(qi if np.isfinite(qi) else None)
            out.setdefault('trainable_per_q_in_band', [0] * len(QQ_NAMES))[bq] += 1
    out.setdefault('trainable_per_q_in_band', [0] * len(QQ_NAMES))
    return out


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
        qbc = qbd = qkc = qkd = None
        if os.path.exists(cp):
            cl_ = _rjson(cp)
            # the q_band band counts (v3 draw), recomputed from the candidates and the drawn rows for EVERY run (runs
            # drawn before the switch included: the Job 1 draw's band counts); the run's own stats must agree
            qbc = qband_counts(cl_, m['t0'], m['T_end'])
            qbd = qband_counts(cl_, m['t0'], m['T_end'], pos=m.get('selected_rows') or [])
            qkc, qkd = q_band_kinds(cl_), q_band_kinds(cl_, pos=m.get('selected_rows') or [])
            for nm_, v_ in (('q_band_kinds_candidates', qkc), ('q_band_kinds_drawn', qkd)):
                if st.get(nm_) is not None and st[nm_] != v_:
                    raise ValueError('%s: %s %s in meta, %s from the candidates' % (dd, nm_, st[nm_], v_))
            for nm_, v_ in (('q_band_candidates_per_third', qbc), ('q_band_drawn_per_third', qbd)):
                if st.get(nm_) is not None and st[nm_] != v_:
                    raise ValueError('%s: %s %s in meta, %s from the candidates' % (dd, nm_, st[nm_], v_))
            for x in cl_:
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
        tr = _trainable_counts(dd, m)
        rows.append(dict(case=case, rung=lab, family=m.get('family'), split=split, train_draw=m.get('train_draw', 'thirds'),
                         q_band_names=list(QQ_NAMES), q_band_def=Q_BAND_LABEL,
                         q_band_candidates_per_third=qbc, q_band_drawn_per_third=qbd, q_band_kinds_candidates=qkc,
                         q_band_kinds_drawn=qkd,
                         dt=m.get('dt'), Nt=m.get('Nt'), n_dt=m.get('n_dt'), T_end=m.get('T_end'),
                         drawn_vs_trainable=tr,
                         tau=m.get('tau'), finished=m.get('finished'), candidates=m.get('n_candidates'),
                         candidates_by_kind=m.get('candidates_by_kind'), drawn=m.get('n_selected'),
                         with_target=st.get('with_target'), no_root=st.get('no_root'),
                         no_root_accepted=st.get('no_root_accepted'), no_root_divergent=st.get('no_root_divergent'),
                         divergent_drawn=st.get('divergent'), rejected_drawn=st.get('rejected'),
                         substep_drawn=st.get('substep'), placeholder_drawn=st.get('placeholder'),
                         sub_drawn=m.get('n_selected_sub'), sub_candidates=st.get('sub_candidates'),
                         train_candidates_per_third=st.get('train_candidates_per_third'),
                         shortfall_per_third=st.get('shortfall_per_third'),
                         newton_missing=st.get('newton_missing'), nk_vs_accepted_max=st.get('vs_accepted_max'),
                         candidates_per_third=st.get('candidates_per_third'), drawn_per_third=st.get('per_third'),
                         q_unc_median_per_third=[float(np.median(v)) if v else None for v in qt],
                         q_unc_p90_per_third=[float(np.percentile(v, 90)) if v else None for v in qt],
                         q_D_median_per_third=[float(np.median(v)) if v else None for v in qd],
                         rejected_candidates_per_third=nrej, divergent_candidates_per_third=ndiv,
                         probe=m.get('probe'), truncated_at=m.get('truncated_at'),
                         sd_field_min=_field_min(dd, m, 'sd_field'), su_field_min=_field_min(dd, m, 'su_field'),
                         sub_step_fallbacks=(m.get('counters') or {}).get('n_subfb'), wall=m.get('wall'),
                         # rejects: the fixed code's 'rate_nonfinite' (non-finite pass quantity, rejected at once) is what
                         # Job 1's code counted as 'diverged' (rejected after the NaN update): the _job1_equiv column adds them
                         reject_diverged=(m.get('counters') or {}).get('n_reject_diverged'),
                         reject_rate_nonfinite=(m.get('counters') or {}).get('n_reject_nonfinite_rate', 0),
                         reject_diverged_job1_equiv=int((m.get('counters') or {}).get('n_reject_diverged', 0) or 0)
                         + int((m.get('counters') or {}).get('n_reject_nonfinite_rate', 0) or 0),
                         wall_targets=m.get('wall_targets')))
    return rows


def qband_table(rows):
    """per (split, family, rung): runs, train draw(s), and the q_band band counts [band] of the candidates and of the
    drawn rows (summed over thirds and runs), plus per third [third][band] -- the report's band table (spec v2)"""
    out = {}
    for r in rows:
        key = '%s/%s/%s' % (r.get('split'), r.get('family'), r.get('rung'))
        o = out.setdefault(key, dict(runs=0, train_draw=[], bands=list(QQ_NAMES), q=Q_BAND_LABEL,
                                     trainable_per_q_in_band=[0] * len(QQ_NAMES),
                                     candidates=[0] * len(QQ_NAMES), drawn=[0] * len(QQ_NAMES),
                                     candidates_per_third=[[0] * len(QQ_NAMES) for _ in range(N_THIRDS)],
                                     drawn_per_third=[[0] * len(QQ_NAMES) for _ in range(N_THIRDS)]))
        o['runs'] += 1
        for b_, n_ in enumerate((r.get('drawn_vs_trainable') or {}).get('trainable_per_q_in_band') or []):
            o['trainable_per_q_in_band'][b_] += n_
        if r.get('train_draw') not in o['train_draw']:
            o['train_draw'].append(r.get('train_draw'))
        for nm_, src in (('candidates', 'q_band_candidates_per_third'), ('drawn', 'q_band_drawn_per_third')):
            for j, v in enumerate(r.get(src) or []):
                for b_, n_ in enumerate(v):
                    o[nm_][b_] += n_
                    o[nm_ + '_per_third'][j][b_] += n_
    return out


FD_EPS_REL = 1e-3                   # the base FD step, relative: eps = FD_EPS_REL (1 + |u|) / |v| (scheme norm)
FD_EPS_SHRINK, FD_EPS_TRIES = 10.0, 5   # eps / 10 until u +- eps v keeps rho, p >= FD_ADM_MARGIN x their values at u
FD_ADM_MARGIN = 0.5
FD_L_TOL = 1e-2                     # the gate: the dL/du part of the full operator vs its Richardson FD, relative
FD_L_MIN = 1e-10                    # rule v1 only (Job 1, 48ad6384): L_size < this was a FAIL; superseded by FD_L_RESOLVE
# FD gate rule v2 (29 Oct, after Job 1 27092384 failed on TGV_V00.305_k0.0286 r0: FDCHECK_DIAGNOSIS.md sections 1 and 5;
# LOG.md section 32).  Per record, from the stored numbers only (fd_verdict):
#   non-finite (any of FD_FINITE_KEYS)                  -> FAIL (L016: a NaN is never inconclusive)
#   option B: e_L * L_size > FD_EABS_TOL                -> FAIL (every finite record; the dL/du error in units of the whole
#                                                          operator, the quantity that reaches x_N)
#   option A: FD_NOISE_FACTOR * noise_L >= FD_L_TOL or L_size < FD_L_RESOLVE -> INCONCLUSIVE (counted, listed, excluded
#                                                          from pass/fail; the factor 3: noise_L is a model, not a bound --
#                                                          among Job 1's TGV records e_L / noise_L reaches 1.42 (TGV 0.305
#                                                          r1; fdcheck_val.json); on HOT it reaches 34 where e_L ~ 1e-7 is
#                                                          not noise-limited at all, so the ratio is no calibration there)
#   else e_L <= FD_L_TOL -> PASS, else FAIL
# Per split (fd_split): at least one completed check, no FAIL, and every family >= 1 conclusive PASS (no vacuous pass).
FD_RULE = 'v2_inconclusive_eabs'
FD_NOISE_FACTOR = 3.0
FD_L_RESOLVE = 1e-7                 # = 1e5 x SOLVE_TOL: a dL/du part below this is under the shifted-solve floor
FD_EABS_TOL = 1e-7
FD_FINITE_KEYS = ('e_L', 'e_L_frozen', 'full_vs_fd_rich', 'frozen_vs_fd_rich', 'L_size', 'noise_L')


def _pressure(sch, w):
    g = float(sch.fields.g)
    return (g - 1.0) * (w[4] - 0.5 * (w[1] ** 2 + w[2] ** 2 + w[3] ** 2) / w[0])


def _fd_step(sch, u, v, eps0):
    """the FD step: eps0, divided by FD_EPS_SHRINK until BOTH u + eps v and u - eps v are finite, admissible, and keep
    rho and p >= FD_ADM_MARGIN x their values at u in every cell (a white-noise direction at a fixed relative size drives
    p and T negative in a cold region: SLABp, T0 = 1e-3, smoke 27083624).  Returns (eps, n_shrink) or (None, tries)."""
    xp = sch.p.xp
    rho0, p0 = u[0], _pressure(sch, u)
    eps = eps0
    for n in range(FD_EPS_TRIES):
        good = True
        for s in (1.0, -1.0):
            w = u + (s * eps) * v
            if not (bool(xp.all(xp.isfinite(w))) and sch.p.admissible(w) and bool(xp.all(w[0] >= FD_ADM_MARGIN * rho0))
                    and bool(xp.all(_pressure(sch, w) >= FD_ADM_MARGIN * p0))):
                good = False
                break
        if good:
            return eps, n
        eps = eps / FD_EPS_SHRINK
    return None, FD_EPS_TRIES


def _rmax(a, b):
    """max |a - b| / max |b|"""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(float(np.max(np.abs(np.asarray(b)))), 1e-300))


def fd_one(sch, S, h, u_rec):
    """the full-Newton operator at a real iterate vs finite differences of G(u) = u - Phi_{L(u)}(u) (hist_ops' G, L
    re-formed at every point).  G has two u-dependences: through f (and J f), and through L(u) (the exact heat Jacobian,
    kappa(T)).  The f-part is only piecewise smooth on the real RHS (HLLC / Einfeldt signal speeds: min / max / sign
    switches), so ITS central FD does not converge at O(eps^2) (smoke 27083624: O(eps), and the whole-G check could not
    tell full from frozen, L008).  The L-part is smooth.  So the gate is on the L-part, the only place full and frozen
    differ:  dA = A_full(v) - A_frozen(v) (= -dPhi/dL [dL/du v]) vs the central FD of G(u, L(u +- eps v)) (Phi at u, L
    re-formed at u +- eps v), Richardson-extrapolated from eps and eps/2 (O(eps^4)).  The frozen operator's error on the
    same quantity is 1 (it has no L-part).  ok = finite, e_L <= FD_L_TOL and the L-part resolvable (L_size >=
    FD_L_MIN: a problem whose L does not depend on u cannot pass vacuously).  The whole-G and the f-part comparisons are
    reported (central and Richardson), not gated.  eps: FD_EPS_REL, shrunk until u +- eps v is admissible with a margin
    (_fd_step); none admissible -> skipped (reported, counted; never a crash, never a stored target)."""
    xp = sch.p.xp
    u = xp.asarray(u_rec)
    v = xp.asarray(np.random.default_rng(1).standard_normal(np.shape(u_rec)))
    nu, nv = float(sch.p.norm(u)), float(sch.p.norm(v))
    eps, nshr = _fd_step(sch, u, v, FD_EPS_REL * (1.0 + nu) / nv)
    if eps is None:
        return _fd_skipped('no admissible FD step within %d shrinks of %g' % (FD_EPS_TRIES, FD_EPS_REL))
    Phi, d, A = sch.pass_map_full(S, h, u)
    Af = np.asarray(A(v))
    Az = np.asarray(A(v, dl=False))
    dA = Af - Az
    setup, G = sch.hist_ops(S, h)
    lev = {}
    for k, e in (('e', eps), ('e2', eps / 2.0), ('e10', eps / 10.0)):
        up, um = u + e * v, u - e * v
        dp = setup(up)                                   # L at u + e v; G(., dp) right after (the L3D context is global)
        lp = np.asarray(G(u, dp)[0])
        gp = np.asarray(G(up, dp)[0]) if k != 'e10' else None
        dm = setup(um)
        lm = np.asarray(G(u, dm)[0])
        gm = np.asarray(G(um, dm)[0]) if k != 'e10' else None
        lev[k] = dict(L=(lp - lm) / (2 * e))
        if k != 'e10':                                   # eps / 10: the L-part only (the convergence trend; cost)
            d0 = setup(u)
            fp = np.asarray(G(up, d0)[0])
            fm = np.asarray(G(um, d0)[0])
            lev[k].update(tot=(gp - gm) / (2 * e), F=(fp - fm) / (2 * e))
    R = {q: (4.0 * lev['e2'][q] - lev['e'][q]) / 3.0 for q in ('tot', 'L', 'F')}
    rows = []
    for k, rel in (('e', 1.0), ('e2', 0.5), ('e10', 0.1)):
        X = lev[k]
        row = dict(eps_rel=FD_EPS_REL * rel / FD_EPS_SHRINK ** nshr, kind='central', Lpart_full=_rmax(dA, X['L']))
        if 'tot' in X:
            row.update(full_vs_fd=_rmax(Af, X['tot']), frozen_vs_fd=_rmax(Az, X['tot']), frozen_fpart=_rmax(Az, X['F']))
        rows.append(row)
    e_L = _rmax(dA, R['L'])
    # the solver-noise floor of the L-part FD: every G carries the shifted solves' relative error SOLVE_TOL; the central
    # difference divides it by 2 eps, Richardson multiplies it by ~5/3 (eps/2 dominates: x 4/3 x 2); relative to |FD L-part|
    from integrators.rhs import jaxfluids_heat as JH
    noise_L = (5.0 / 3.0) * float(JH.SOLVE_TOL) * float(np.max(np.abs(np.asarray(u)))) / (
        eps * max(float(np.max(np.abs(R['L']))), 1e-300))
    e_L_frozen = _rmax(np.zeros_like(dA), R['L'])         # = 1: the frozen operator has no L-part
    out = dict(rows=rows, eps_rel=FD_EPS_REL / FD_EPS_SHRINK ** nshr, n_shrink=nshr, skipped=False,
               e_L=e_L, e_L_frozen=e_L_frozen,
               e_L_central=_rmax(dA, lev['e2']['L']),             # the plain central FD at eps/2 (Richardson's gain)
               richardson_L_change=_rmax(lev['e2']['L'], R['L']),  # how far the extrapolation moved: an error estimate
               L_size=float(np.max(np.abs(R['L'])) / max(float(np.max(np.abs(R['tot']))), 1e-300)),
               full_vs_fd_rich=_rmax(Af, R['tot']), frozen_vs_fd_rich=_rmax(Az, R['tot']),
               frozen_fpart_rich=_rmax(Az, R['F']), tol_L=FD_L_TOL, noise_L=noise_L)
    out.update(fd_verdict(out))                          # rule v2: the same function the re-evaluation applies
    return out


def _fd_skipped(reason):
    """a check that could not be made (no admissible FD step, a numerical error): not a verdict, counted apart"""
    return dict(ok=False, skipped=True, reason=reason, rows=[], inconclusive=False, eL_x_Lsize=None, status='skipped',
                fd_rule=FD_RULE)


def _fd_fin(v):
    """FD gate only (fd_verdict): finite float, else False (None, NaN, inf, a string); the loader's _fin is separate"""
    try:
        return v is not None and bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def fd_verdict(x):
    """the rule-v2 verdict of ONE FD record from its stored numbers only (nothing recomputed; see the FD_RULE block):
    dict(ok, inconclusive, status in {'pass', 'fail', 'inconclusive', 'skipped'}, reason, eL_x_Lsize, fd_rule).  ok is
    True only for a conclusive pass.  A record made with another tol_L is refused (the tolerance is part of the rule)."""
    if x.get('skipped'):
        return dict(ok=False, inconclusive=False, status='skipped', reason=x.get('reason'), eL_x_Lsize=None,
                    fd_rule=FD_RULE)
    if x.get('tol_L') is not None and float(x['tol_L']) != FD_L_TOL:
        raise ValueError('FD record made with tol_L %r, this rule is %r' % (x['tol_L'], FD_L_TOL))
    bad = [k for k in FD_FINITE_KEYS if not _fd_fin(x.get(k))]
    if bad:                                              # L016: non-finite or missing = FAIL, never inconclusive
        return dict(ok=False, inconclusive=False, status='fail', eL_x_Lsize=None, fd_rule=FD_RULE,
                    reason='non-finite or missing %s (a NaN is never inconclusive)' % bad)
    e_L, L_size, noise_L = float(x['e_L']), float(x['L_size']), float(x['noise_L'])
    eabs = e_L * L_size
    causes = []
    if FD_NOISE_FACTOR * noise_L >= FD_L_TOL:
        causes.append('noise: %g x noise_L = %.2e >= tol_L %g' % (FD_NOISE_FACTOR, FD_NOISE_FACTOR * noise_L, FD_L_TOL))
    if L_size < FD_L_RESOLVE:
        causes.append('L_size %.2e < %g: the dL/du part is below the shifted-solve floor' % (L_size, FD_L_RESOLVE))
    fails = []
    if not causes and e_L > FD_L_TOL:
        fails.append('the dL/du part does not match its FD (e_L %.2e > tol_L %g)' % (e_L, FD_L_TOL))
    if eabs > FD_EABS_TOL:                               # option B: every finite record, conclusive or not
        fails.append('e_L * L_size = %.2e > %g (the dL/du error in units of the whole operator)' % (eabs, FD_EABS_TOL))
    if fails:
        st, reason = 'fail', '; '.join(fails + (['(also inconclusive: %s)' % '; '.join(causes)] if causes else []))
    elif causes:
        st, reason = 'inconclusive', 'inconclusive: ' + '; '.join(causes)
    else:
        st, reason = 'pass', 'pass: e_L %.2e <= tol_L %g, conclusive (%g x noise_L %.2e, L_size %.2e), e_L * L_size ' \
            '%.2e <= %g' % (e_L, FD_L_TOL, FD_NOISE_FACTOR, FD_NOISE_FACTOR * noise_L, L_size, eabs, FD_EABS_TOL)
    return dict(ok=st == 'pass', inconclusive=st == 'inconclusive', status=st, reason=reason, eL_x_Lsize=eabs,
                fd_rule=FD_RULE)


def _family_of(case):
    """the family of a case id when no meta is at hand (an fdcheck json): its prefix (HOT_..., KH_..., SLABp_..., TGV_...)"""
    return str(case).split('_')[0]


_VERDICT_KEYS = ('ok', 'inconclusive', 'status', 'reason', 'eL_x_Lsize', 'fd_rule')


def fd_split(records, families=None, reeval=False):
    """the split verdict of collected FD records (each with case, rung, family): every record judged by fd_verdict from
    its stored numbers; ok = at least one completed check AND no FAIL AND every family (the given ones, e.g. every family
    with a finished run, plus those of the records) >= 1 conclusive PASS.  reeval=False: a record written under another
    rule is refused, and a rule-v2 record whose stored verdict differs from the recomputed one is refused (consistency).
    reeval=True: records of any rule are re-judged; the stored verdict is kept as ok_stored / reason_stored /
    fd_rule_stored (the first one, when re-evaluated twice).  Pure: the input dicts are not modified."""
    recs = []
    for x in records:
        if not x.get('skipped') and x.get('fd_rule') != FD_RULE and not reeval:
            raise ValueError('FD record %s/%s was written under rule %r, this code is %r: use fdcheck --reeval' % (
                x.get('case'), x.get('rung'), x.get('fd_rule'), FD_RULE))
        v = fd_verdict(x)
        if not reeval and not x.get('skipped'):
            diff = [k for k in ('ok', 'inconclusive', 'status') if x.get(k) != v[k]]
            if diff:
                raise ValueError('FD record %s/%s: stored %s differ from the rule-v2 verdict %s' % (
                    x.get('case'), x.get('rung'), {k: x.get(k) for k in diff}, {k: v[k] for k in diff}))
        y = dict(x)
        if reeval and 'ok_stored' not in x:
            y.update(ok_stored=x.get('ok'), reason_stored=x.get('reason'), fd_rule_stored=x.get('fd_rule', 'v1'))
        y.update(v)
        y['family'] = x.get('family') or _family_of(x.get('case'))
        recs.append(y)
    fams = sorted(set(families or ()) | {y['family'] for y in recs})
    by = {f: dict(passed=0, failed=0, inconclusive=0, skipped=0) for f in fams}
    for y in recs:
        by[y['family']][{'pass': 'passed', 'fail': 'failed', 'inconclusive': 'inconclusive',
                         'skipped': 'skipped'}[y['status']]] += 1
    lst = {s: ['%s/%s' % (y.get('case'), y.get('rung')) for y in recs if y['status'] == s]
           for s in ('pass', 'fail', 'inconclusive', 'skipped')}
    done = [y for y in recs if y['status'] != 'skipped']
    nopass = [f for f in fams if by[f]['passed'] == 0]
    problems = (['no completed FD check'] if not done else []) + \
        ['FAILED %s/%s: %s' % (y.get('case'), y.get('rung'), y['reason']) for y in recs if y['status'] == 'fail'] + \
        ['family %s has no conclusive pass' % f for f in nopass]
    return dict(records=recs, n=len(done), n_skipped=len(recs) - len(done), tol_L=FD_L_TOL, fd_rule=FD_RULE,
                noise_factor=FD_NOISE_FACTOR, L_resolve=FD_L_RESOLVE, eabs_tol=FD_EABS_TOL, reeval=bool(reeval),
                n_passed=len(lst['pass']), n_failed=len(lst['fail']), n_inconclusive=len(lst['inconclusive']),
                failed=lst['fail'], inconclusive=lst['inconclusive'], skipped=lst['skipped'], by_family=by,
                families_without_conclusive_pass=nopass, problems=problems, ok=not problems)


def fdcheck(root, split, variant=None, rule=DEFAULT_RULE, case=None, reeval=False):
    """the full-Newton FD checks made inside the runs (meta 'fdcheck', one real three-step record per run) of a split,
    collected and judged by fd_split (rule v2, from the stored numbers: nothing is recomputed, nothing is written);
    every family with a finished run must have a conclusive pass; a failed run's checks do not count.  reeval=True
    re-judges records written under rule v1 (Job 1, 48ad6384)"""
    if variant is not None:
        set_variant(variant)
    out, fams = [], set()
    for c, lab, dd, m in runs(root, split) or []:
        if case and c != case:
            continue
        if not m.get('finished'):                        # a failed run's checks do not count
            continue
        fam = m.get('family') or _family_of(c)
        fams.add(fam)
        for x in m.get('fdcheck') or []:
            out.append(dict(x, case=c, rung=lab, family=fam))
    return fd_split(out, fams, reeval)


def fdcheck_from_json(path, reeval=True):
    """fd_split on the records of a stored fdcheck json (e.g. Job 1's final/json/fdcheck_val.json): read only; the
    families are those of the records (the root path, fdcheck, also sees finished runs without a record)"""
    return fd_split(_rjson(path)['records'], None, reeval)


def _keep_old(path):
    """move an existing output aside under a new name (never deleted, never overwritten): <base>.rule_<its fd_rule>.json
    (rule v1 files have none: 'v1'; an unreadable one: 'prev'), then .1, .2, ...; returns the new name"""
    if not os.path.exists(path):
        return None
    try:
        tag = 'rule_' + str(_rjson(path).get('fd_rule') or 'v1')
    except Exception:                                    # noqa: BLE001  (kept as it is, whatever it holds)
        tag = 'prev'
    base = path[:-5] if path.endswith('.json') else path
    n, new = 0, '%s.%s.json' % (base, tag)
    while os.path.exists(new):
        n += 1
        new = '%s.%s.%d.json' % (base, tag, n)
    os.rename(path, new)
    return new


def _cli(a):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('generate', 'check', 'labels', 'report', 'fdcheck'))
    ap.add_argument('--split', required=True)
    ap.add_argument('--case')
    ap.add_argument('--root')
    ap.add_argument('--variant', default='picard', choices=VARIANTS)
    ap.add_argument('--data-rule', choices=DATA_RULES, default=DEFAULT_RULE)
    ap.add_argument('--net')
    ap.add_argument('--loop-draw', choices=TRAIN_DRAWS, default=None,
                    help="the training draw of a '_loop' split (generate, check): thirds (default, today's draw) | qquota "
                         '(v3: band quota by q_band = max(qphi_unc, q_D) per time third)')
    ap.add_argument('--report')
    ap.add_argument('--out')
    ap.add_argument('--reeval', action='store_true',
                    help='fdcheck: re-judge stored FD records of an older rule (rule v2, read only, nothing recomputed); '
                         'an existing --out is kept under a new name (.rule_v1[.N].json)')
    ap.add_argument('--from-json', help='fdcheck --reeval: the records of a stored fdcheck json instead of --root')
    x = ap.parse_args(a)
    if x.from_json and not (x.cmd == 'fdcheck' and x.reeval):
        ap.error('--from-json goes with fdcheck --reeval only')
    if x.from_json and x.root:
        ap.error('--from-json and --root: give one record source')
    if x.root is None and not x.from_json:
        ap.error('--root is required')
    set_variant(x.variant)
    if x.cmd == 'labels':
        print(' '.join(sorted({c for c, _, _ in labels(x.split)})))
        return 0
    if x.cmd == 'generate':
        os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
        generate(x.root, x.split, x.case, x.variant, x.net, x.data_rule, train_draw=x.loop_draw or 'thirds')
        return 0
    if x.cmd == 'report':
        rows = report(x.root, x.split, x.variant)
        tab = qband_table(rows)
        if x.out:
            _wjson(x.out, rows)
            _wjson((x.out[:-5] if x.out.endswith('.json') else x.out) + '_q_band.json', tab)
        print(json.dumps(rows, indent=1, default=_jd))
        for k_, o in tab.items():                        # per (split, family, rung): the q_band band counts
            print('== q_band bands %s: %d runs, train draw %s; bands %s: candidates %s, drawn %s, trainable (by q_in) %s; '
                  'drawn per third %s' % (k_, o['runs'], o['train_draw'], o['bands'], o['candidates'], o['drawn'],
                                          o['trainable_per_q_in_band'], o['drawn_per_third']))
        return 0
    if x.cmd == 'fdcheck':
        if x.from_json:
            out = fdcheck_from_json(x.from_json, reeval=True)
            out['source'] = os.path.abspath(x.from_json)
        else:
            out = fdcheck(x.root, x.split, x.variant, x.data_rule, x.case, reeval=x.reeval)
        if x.out:
            if x.reeval:                                 # the new file complete on disk BEFORE the old one moves aside
                tmp = x.out + '.new'
                _wjson(tmp, out)
                same = x.from_json and os.path.abspath(x.from_json) == os.path.abspath(x.out)
                kept = _keep_old(x.out)
                out['previous_kept_as'] = kept
                if same:
                    out['source'] = os.path.abspath(kept)
                _wjson(tmp, out)
                os.replace(tmp, x.out)
                if kept:
                    print('== fdcheck --reeval: the previous %s is kept as %s' % (x.out, kept))
            else:
                _wjson(x.out, out)
        print('== fdcheck %s (rule %s%s): %d completed, %d pass, %d fail, %d inconclusive %s, %d skipped; by family %s; '
              '%s' % (x.split, FD_RULE, ', re-evaluated' if x.reeval else '', out['n'], out['n_passed'], out['n_failed'],
                      out['n_inconclusive'], out['inconclusive'], out['n_skipped'], out['by_family'],
                      'OK' if out['ok'] else 'FAILED: %s' % out['problems']))
        print(json.dumps(out, indent=1, default=_jd))
        return 0 if out['ok'] else 2
    ok, rep = check(x.root, x.split, x.variant, x.data_rule,
                    train_draw=x.loop_draw)          # None = not asked; qquota on a base split is refused
    print(json.dumps(rep, indent=1, default=_jd))
    if x.report:
        _wjson(x.report, dict(rep, ok=ok))
    return 0 if ok else 2


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
