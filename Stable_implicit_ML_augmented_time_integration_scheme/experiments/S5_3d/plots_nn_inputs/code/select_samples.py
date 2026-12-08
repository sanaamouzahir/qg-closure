"""select_samples.py -- READ-ONLY selector of the sample records for the 3-D NN input/target plots (phase 2 samples).

Runs on the ORCD login node, fed on stdin (python - < select_samples.py); numpy + stdlib only, reads only the
`_scalars` member / `meta` member of each npz (no field array is loaded).  Prints ONE JSON object on stdout:
  {"nn2": {...selected record, its scalars, the run meta path...}, "nn1": {...}, "files": [absolute paths to copy]}

NN2 (g7 port Job 1 base records, ml3d/g7/data.py:880-1047): a TGV point, rung r1 (CFL 1.0), finished run (meta.json);
  the point closest to V0 = 0.325 among those finished (train first, then val).  Record rule (FIELD_LIST.md 4.2):
  kind three, has_target 1, newton_ok 1, ustar and xN present, placeholder 0, 1 <= k <= 6 (k >= 1 so the stored q_in
  is the net-fed value: the loader's rebuild touches pass-0 rows only, data.py:583/728), time third 1 (else the nearest
  third); median q_in, ties lower k.
NN1 (26 Oct job, nnj.py:337-350): TGVm_64 (val), the middle dt rung of its dt* folders, the middle anchor s_*.npz.
"""
import glob
import json
import os
import re
import sys

import numpy as np

NN2_ROOT = '/orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_base'
NN1_ROOT = '/orcd/pool/005/sanaamz/S5_3d/nn12_job/run_20261026/nn1/val/TGVm_64'
NN1_MODEL = '/orcd/pool/005/sanaamz/S5_3d/nn12_job/run_20261026/models/nn1/manifest.json'


def scalars(p):
    with np.load(p, allow_pickle=False) as z:
        sc = json.loads(str(z['_scalars']))
        sc['_files'] = list(z.files)
    return sc


def v0_of(pid):
    m = re.match(r'TGV_V0([0-9.]+)_k', pid)
    return float(m.group(1)) if m else None


def pick_nn2():
    cands = []
    for split in ('train', 'val'):
        for d in sorted(glob.glob(os.path.join(NN2_ROOT, split, 'TGV_*', 'r1'))):
            if os.path.exists(os.path.join(d, 'meta.json')):
                pid = os.path.basename(os.path.dirname(d))
                cands.append((0 if split == 'train' else 1, abs((v0_of(pid) or 9.0) - 0.325), split, pid, d))
    if not cands:
        return {'error': 'no finished TGV r1 run under %s' % NN2_ROOT}
    cands.sort()
    tried = []
    for _, _, split, pid, d in cands:
        rows = []
        for p in sorted(glob.glob(os.path.join(d, 'r_*.npz'))):
            sc = scalars(p)
            ok = (sc.get('kind', 'three') == 'three' and int(sc.get('has_target', 0)) == 1
                  and float(sc.get('newton_ok', 0.0)) == 1.0 and 'ustar' in sc['_files'] and 'xN' in sc['_files']
                  and int(sc.get('placeholder', 1)) == 0 and 1 <= int(sc['k']) <= 6 and sc.get('q_in') is not None)
            if ok:
                rows.append((p, sc))
        tried.append((pid, len(rows)))
        if not rows:
            continue
        for third in (1, 0, 2):
            sel = [r for r in rows if int(r[1].get('third', -1)) == third]
            if sel:
                break
        sel.sort(key=lambda r: (float(r[1]['q_in']), int(r[1]['k'])))
        p, sc = sel[(len(sel) - 1) // 2]
        sc.pop('_files', None)
        return {'split': split, 'point': pid, 'rung': 'r1', 'record': p, 'meta': os.path.join(d, 'meta.json'),
                'third_used': third, 'n_eligible_in_third': len(sel), 'n_eligible_run': len(rows),
                'scalars': sc, 'tried': tried}
    return {'error': 'no eligible record', 'tried': tried}


def pick_nn1():
    dirs = glob.glob(os.path.join(NN1_ROOT, 'dt*'))
    if not dirs:
        return {'error': 'no dt folders under %s' % NN1_ROOT}

    def dtv(d):
        return float(os.path.basename(d)[2:].replace('p', '.').replace('m', '-'))
    dirs.sort(key=dtv)
    d = dirs[len(dirs) // 2]
    fs = sorted(glob.glob(os.path.join(d, 's_*.npz')))
    if not fs:
        return {'error': 'no s_*.npz in %s' % d}
    p = fs[len(fs) // 2]
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        files = list(z.files)
    return {'record': p, 'dt_folders': [os.path.basename(x) for x in dirs], 'dt_folder': os.path.basename(d),
            'anchors': [os.path.basename(x) for x in fs], 'meta': meta, 'npz_keys': files,
            'model_manifest': NN1_MODEL if os.path.exists(NN1_MODEL) else None}


def main():
    out = {'nn2': pick_nn2(), 'nn1': pick_nn1()}
    files = []
    for k in ('record', 'meta'):
        if out['nn2'].get(k):
            files.append(out['nn2'][k])
    if out['nn1'].get('record'):
        files.append(out['nn1']['record'])
    if out['nn1'].get('model_manifest'):
        files.append(out['nn1']['model_manifest'])
    out['files'] = files
    json.dump(out, sys.stdout, indent=1, default=str)
    sys.stdout.write('\n')


main()
