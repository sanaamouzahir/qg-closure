"""arm_inventory.py -- authoritative location inventory of every rollout arm.

Classifies each arm from ITS OWN meta.json, never from the directory name:
a directory called NR_ref_nn_houli is an NN arm, not an LES arm, and only
the metadata says so.

  LES-CNN : meta NR_SGS / sgs_mode == 'sgs_brink'   (lockstep + live twin)
  NN      : meta carries a network (sgs_mode in nn/hybrid/... or a ckpt)
  SMAG    : meta smagorinsky is not None
  LES     : reference arm, no model, no network
  TWIN    : the fine reference arm

Completeness comes from an explicit end-of-run stamp, never from a file
merely existing (see `completeness` for the full reasoning).  That ladder
is IMPORTABLE (`from arm_inventory import completeness`) and is the ONE
implementation every pull/delivery gate uses (L009/L025) -- the module no
longer executes at import.

Usage: python arm_inventory.py <ensemble_root> [host_label]
Emits one TSV row per arm on stdout, columns:
  member  arm  kind  periods  done  progress  host  path
`progress` is '-' for a finished or not-yet-started arm and
'step <steps_done> t=<t_reached>' for a run caught mid-flight.
"""
import json
import os
import sys


def npz_stamp(path):
    """Return the partial-record stamp carried INSIDE an .npz, or {}.

    Only used as a fallback when meta.json predates the stamp; the rig
    writes meta.json and stats.npz in the same write_products() call, so
    normally the two agree and meta alone answers the question.
    """
    if not os.path.exists(path):
        return {}
    try:
        import numpy as np
        with np.load(path, allow_pickle=False) as z:
            if 'complete' not in z.files:
                return {}
            return dict(complete=bool(z['complete']),
                        steps_done=int(z['steps_done'])
                        if 'steps_done' in z.files else -1,
                        t_reached=float(z['t_reached'])
                        if 't_reached' in z.files else float('nan'))
    except Exception:
        return {}


def completeness(adir, meta=None):
    """THE L025 ladder: is the arm at `adir` a FINISHED run?

    Returns dict(complete=bool, evidence=str, steps_done, t_reached).

    Established by reading nr_perfect_run.py's write_products() (the ONLY
    writer of stats.npz/meta.json on the lockstep path) rather than by
    inference from the directory listing:

     * write_products(complete, steps_done, t_reached) stamps those three
       keys into meta.json AND into every .npz it writes
       (stats/joint_hist/probes/snapshots/gp_probe), in one call.
     * Since the NR_FLUSH_EVERY change (default 50000 steps) that same
       function ALSO runs periodically mid-loop with complete=False; only
       the post-loop call passes complete=True.  So `stats.npz exists` no
       longer implies a finished run -- it is now true of any run past its
       first flush.  That test is what this ladder replaces.
     * The coarse/reference payloads (nr_ref_run.py, nr512_arm.py,
       nr_nn_run.py) are a different rig: they write a top-level 'wall_s'
       into meta.json after their loop and never flush partials, so
       wall_s remains valid end-of-run evidence there.  (nr_nn_run.py
       does write a stats.npz, but only post-loop and without the stamp
       -- hence the unstamped-npz rule below.)

    Ladder, most authoritative first:
      1. meta 'complete' -- the stamp itself.
      2. the stamp inside stats.npz, for a meta.json that predates it.
      3. an UNSTAMPED stats.npz -- pre-flush vintage, written only after
         the loop, so its existence is still end-of-run proof.
      4. top-level 'wall_s' -- the coarse-arm end-of-run key.
    Anything else: not complete.
    """
    if meta is None:
        mp = os.path.join(adir, 'meta.json')
        try:
            with open(mp) as fh:
                meta = json.load(fh)
        except Exception as e:
            return dict(complete=False,
                        evidence='meta.json unreadable (%s)'
                                 % type(e).__name__,
                        steps_done=None, t_reached=None)
    spath = os.path.join(adir, 'stats.npz')
    steps_done, t_reached = meta.get('steps_done'), meta.get('t_reached')
    if 'complete' in meta:
        return dict(complete=bool(meta['complete']),
                    evidence="meta 'complete' stamp",
                    steps_done=steps_done, t_reached=t_reached)
    st = npz_stamp(spath)
    if st:
        return dict(complete=st['complete'],
                    evidence='stamp inside stats.npz',
                    steps_done=st['steps_done'], t_reached=st['t_reached'])
    if os.path.exists(spath):
        return dict(complete=True,
                    evidence='unstamped stats.npz (pre-flush vintage, '
                             'written only post-loop)',
                    steps_done=steps_done, t_reached=t_reached)
    if 'wall_s' in meta:
        return dict(complete=True,
                    evidence="meta 'wall_s' (coarse-arm end-of-run key)",
                    steps_done=steps_done, t_reached=t_reached)
    return dict(complete=False, evidence='no end-of-run evidence',
                steps_done=steps_done, t_reached=t_reached)


def require_complete(adir, meta=None, what=''):
    """L025 gate for pulls/deliveries: raise on a run without the
    complete=true stamp.  The periodic flush makes every product file
    exist mid-run, so 'the file is there' must never admit an arm."""
    c = completeness(adir, meta)
    if not c['complete']:
        raise RuntimeError(
            '[L025] %s: %s is NOT a finished run (%s%s). Refusing to '
            'reduce/deliver a mid-flight arm -- its stats window is still '
            'moving.' % (what or 'completeness gate', adir, c['evidence'],
                         ('' if c['steps_done'] in (None, -1) else
                          ', at step %s t=%s' % (c['steps_done'],
                                                 c['t_reached']))))
    return c


NN_MODES = {'nn', 'nnonly', 'hybrid', 'p_swap_nn', 'sgsonly_chain'}


def inventory(root, host='?'):
    rows = []
    for member in sorted(os.listdir(root)):
        mdir = os.path.join(root, member)
        if not os.path.isdir(mdir):
            continue
        for arm in sorted(os.listdir(mdir)):
            adir = os.path.join(mdir, arm)
            if not os.path.isdir(adir) or not arm.startswith('NR_'):
                continue
            mp = os.path.join(adir, 'meta.json')
            if not os.path.exists(mp):
                rows.append((member, arm, 'NO_META', '-', 'no', '-', host,
                             adir))
                continue
            try:
                with open(mp) as fh:
                    j = json.load(fh)
            except Exception as e:
                rows.append((member, arm, 'BAD_META:%s' % type(e).__name__,
                             '-', 'no', '-', host, adir))
                continue

            sgs = str(j.get('NR_SGS') or j.get('sgs_mode') or '').lower()
            flags = j.get('sgs_flags') or {}
            if not sgs:
                sgs = str(flags.get('NR_SGS') or '').lower()
            ckpt = str(flags.get('NR_SGS_CKPT') or j.get('NR_SGS_CKPT')
                       or '')
            smag = j.get('smagorinsky', None)

            if sgs == 'sgs_brink':
                kind = 'LES-CNN'
            elif sgs in NN_MODES or ckpt:
                kind = 'NN'
            elif smag not in (None, '', 0):
                kind = 'SMAG'
            elif 'twin' in arm.lower():
                kind = 'TWIN'
            else:
                kind = 'LES'

            # Name-based fallback, LABELLED as such: several older metas
            # carry no SGS-mode field at all, and silently calling those
            # 'LES' turns an NN arm into a reference arm in the inventory
            # (observed 2026-08-10).
            if kind == 'LES':
                low = arm.lower()
                if '_nn' in low or low.endswith('nn') or 'nnonly' in low:
                    kind = 'NN?'
                elif 'hybrid' in low:
                    kind = 'NN?'
                elif 'sgsonly' in low or 'commut' in low or 'nosource' in low:
                    kind = 'ABL?'

            per = j.get('periods', j.get('n_periods', '-'))
            c = completeness(adir, j)
            done = 'yes' if c['complete'] else 'no'
            prog = '-'
            if not c['complete'] and c['steps_done'] not in (None, -1):
                prog = 'step %s t=%.3f' % (
                    c['steps_done'],
                    float(c['t_reached'] if c['t_reached'] is not None
                          else float('nan')))
            rows.append((member, arm, kind, str(per), done, prog, host,
                         adir))
    return rows


if __name__ == '__main__':
    for r in inventory(sys.argv[1],
                       sys.argv[2] if len(sys.argv) > 2 else '?'):
        print('\t'.join(r))
