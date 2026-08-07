"""Reduce the ORCD lockstep rollout arms to one compact .npz per case.

Runs ON ORCD (numpy only, no torch, no GPU).  Reads only; writes to
/home/sanaamz/pull_final7/.  Nothing here recomputes a metric: every
accumulator is copied verbatim from the run's own stats.npz, which is
the single source for these quantities (L009).  Centring, the n_stats
division and the free-stream restoration all happen in the PLOTTER, on
the raw accumulators, per CONVENTIONS 13.

Arm identity is NOT taken from the directory name.  It is passed in
explicitly below from the slurm `[job] ... NR_SGS=` line of the job that
produced the directory, and the job id is carried into the output so the
figure's provenance is traceable to that log line (the lockstep metas
write the sbatch JOB NAME into code_sha, so meta cannot identify an arm).

Snapshot selection: the panel time is t_start + 3 T_shed; the frame
chosen is the stored snapshot NEAREST that time, and its actual time is
carried out so the panel can state it (CONVENTIONS 3b).
"""
import json
import os

import numpy as np

DATA = '/home/sanaamz/qg-data/SGS_closure_ensemble_noreflection'
OUT = '/home/sanaamz/pull_final7'

T_SHED = 2.9724018557226906
T_START = 45.09
PANEL_PERIODS = 3.0

# case tag -> (member, run dir, NR_SGS mode, slurm job id, hou-li on?)
# The mode and job id come from the slurm [job] line, verified 2026-08-07.
RUNS = [
    ('02_jonly_true_subgrid', 'FPC-const', 'NR_SGSONLY_20P',
     'sgsonly', 19796664, False),
    ('02_companion_houli', 'FPC-const', 'NR_HL_SGSONLY',
     'sgsonly', 19805156, True),
    ('03_nn_brinkman_houli_sponge', 'FPC-const', 'NR_HL_NN',
     'hybrid', 19800387, True),
    ('06_commut', 'FPC-const', 'NR_E_OPENLOOP_COMMUT_3P',
     'commut', 19780346, False),
    ('07_subgrid_plus_brinkman', 'FPC-const', 'NR_SGSBRINK_20P',
     'sgs_brink', 19819710, False),
]

# accumulators copied verbatim (raw sums; divide by n_stats downstream)
MOMENT = ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv')
SHELL = ('s_Zk', 's_Ek', 's_Zk_ap', 's_Ek_ap', 's_TZ', 's_TE', 'E_from_Z')
SCALAR = ('n_stats', 'k_dealias_idx', 'taper_w2')
GRID = ('k_phys_shell', 'shell_count', 'valid', 'taper', 'stat_times',
        'U_series', 'err_rel')


def snapshot_times(z):
    """(step, t) for every snapshot stored, sorted by time."""
    out = []
    for k in z.files:
        if k.endswith('_t') and k.startswith('step'):
            out.append((k[:-2], float(z[k])))
    return sorted(out, key=lambda p: p[1])


def pick(z, target):
    st = snapshot_times(z)
    if not st:
        raise RuntimeError('no snapshots stored')
    j = int(np.argmin([abs(t - target) for _, t in st]))
    return st[j]


def reduce_run(tag, member, run, mode, job, houli):
    d = os.path.join(DATA, member, run)
    out = {}
    meta = json.load(open(os.path.join(d, 'meta.json')))
    out['meta_json'] = json.dumps(meta)
    out['case_tag'] = tag
    out['member'] = member
    out['run_dir'] = d
    out['host'] = 'ORCD'
    out['sgs_mode'] = mode
    out['slurm_job'] = str(job)
    out['houli'] = bool(houli)
    out['T_shed'] = T_SHED
    out['t_start'] = T_START

    S = np.load(os.path.join(d, 'stats.npz'), allow_pickle=True)
    for leg in ('arm', 'truth'):
        for k in MOMENT + SHELL:
            key = '%s_%s' % (leg, k)
            if key in S.files:
                out[key] = np.asarray(S[key])
    for k in SCALAR + GRID:
        if k in S.files:
            out[k] = np.asarray(S[k])

    P = np.load(os.path.join(d, 'snapshots.npz'), allow_pickle=True)
    t_panel = T_START + PANEL_PERIODS * T_SHED
    pre, tt = pick(P, t_panel)
    out['short_t'] = tt
    out['short_arm'] = np.asarray(P[pre + '_omega_arm'], np.float64)
    out['short_truth'] = np.asarray(P[pre + '_omega_truth'], np.float64)
    st = snapshot_times(P)
    pre_l, tl = st[-1]
    out['long_t'] = tl
    out['long_arm'] = np.asarray(P[pre_l + '_omega_arm'], np.float64)
    out['long_truth'] = np.asarray(P[pre_l + '_omega_truth'], np.float64)
    out['n_snapshots'] = len(st)
    out['snapshot_times'] = np.array([t for _, t in st])

    bs = os.path.join(d, 'brink_split.csv')
    if os.path.exists(bs):
        out['brink_split_csv'] = open(bs).read()
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for tag, member, run, mode, job, houli in RUNS:
        o = reduce_run(tag, member, run, mode, job, houli)
        p = os.path.join(OUT, tag + '.npz')
        np.savez_compressed(p, **o)
        print('%-32s %-24s mode=%-10s job=%s  short_t=%.4f (%.3f T)  '
              'long_t=%.4f (%.3f T)  n_stats=%s  %.1f MB'
              % (tag, run, mode, job, float(o['short_t']),
                 (float(o['short_t']) - T_START) / T_SHED,
                 float(o['long_t']),
                 (float(o['long_t']) - T_START) / T_SHED,
                 o.get('n_stats'), os.path.getsize(p) / 1e6), flush=True)

    # case 03 long-horizon OUTCOME: the 20-period attempt diverged.
    # The L018 dump is the last finite state and is a result, not a gap.
    nd = os.path.join(DATA, 'FPC-const', 'NR_HYBRID_20P', 'nan_dump.npz')
    Z = np.load(nd, allow_pickle=True)
    o = dict(case_tag='03_divergence', run_dir=os.path.dirname(nd),
             host='ORCD', sgs_mode='hybrid', slurm_job='19815388',
             houli=False, T_shed=T_SHED, t_start=T_START,
             keys=json.dumps(sorted(Z.files)))
    for k in Z.files:
        o[k] = np.asarray(Z[k])
    p = os.path.join(OUT, '03_divergence.npz')
    np.savez_compressed(p, **o)
    print('03_divergence  NR_HYBRID_20P  step=%s t=%.4f (%.3f T_shed)  keys=%s'
          % (Z['step'], float(Z['t']),
             (float(Z['t']) - T_START) / T_SHED, sorted(Z.files)), flush=True)


if __name__ == '__main__':
    main()
