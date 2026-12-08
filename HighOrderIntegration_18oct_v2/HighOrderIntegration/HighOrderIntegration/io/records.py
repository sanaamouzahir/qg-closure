"""io/records.py — the two on-disk objects, one schema each:
  * a RECORD file (data/<split>/<family>/<run_label>/records.npz): one accepted step per index, arrays stacked along axis 0
    (h, t, un, um, uq, fn, fm, fq, u1, uP, alpha, e_sharp, e_bound, kappa, dx, ncorr) + meta.json (equation params, integrator, counters)
  * a ROW file (results/testing/csv/rows/<group>/<run_label>__<integrator>.csv): one line per run — the benchmark table unit."""
import os, json, csv, numpy as np

def write_records(path_dir, recs, meta):
    os.makedirs(path_dir, exist_ok=True)
    if recs:
        keys = [k for k in recs[0] if isinstance(recs[0][k], (np.ndarray, float, int, np.floating, np.integer))]
        arrays = {k: np.stack([np.asarray(r[k]) for r in recs]) for k in keys}
        np.savez_compressed(os.path.join(path_dir, 'records.npz'), **arrays)
    json.dump(meta, open(os.path.join(path_dir, 'meta.json'), 'w'), indent=1, default=str)

def read_records(path_dir):
    """(records, meta). Each key of records.npz is decompressed ONCE and every record holds views (rows) of that one array.
    Before 26 Oct (job 1904085) `z[k][i]` re-read the whole array for every record and each view kept its own full copy alive:
    held memory n x data and time n^2 per setting (31 TB for the NN2 train set; SIGKILL). Values are unchanged (same bytes)."""
    with np.load(os.path.join(path_dir, 'records.npz')) as z: A = {k: z[k] for k in z.files}
    n = A[next(iter(A))].shape[0]
    recs = [{k: A[k][i] for k in A} for i in range(n)]
    meta = json.load(open(os.path.join(path_dir, 'meta.json')))
    for r in recs: r.update({k: v for k, v in meta.get('record_fields', {}).items()})
    return recs, meta

def write_row(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(row.keys())
    tmp = f'{path}.tmp{os.getpid()}'                # atomic (20 Oct): a preempted / killed task never leaves a truncated row that a
    with open(tmp, 'w', newline='') as fh:          # resubmission would read as a finished rung; the bytes written are unchanged
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerow({k: row[k] for k in keys})
    os.replace(tmp, path)

def read_rows(directory):
    """every <label>__<integrator>.csv in a results group, as dicts with numeric fields converted"""
    rows = []
    if not os.path.isdir(directory): return rows
    for fn in sorted(os.listdir(directory)):
        if not fn.endswith('.csv'): continue
        for r in csv.DictReader(open(os.path.join(directory, fn))):
            for k, v in list(r.items()):
                if v in ('True', 'False'): r[k] = (v == 'True'); continue
                try: r[k] = float(v) if ('.' in v or 'e' in v.lower() or v in ('nan', 'inf')) else int(v)
                except (ValueError, TypeError): pass
            r['stable'] = bool(r.get('stable', False)); r['rejected_regime'] = bool(r.get('rejected_regime', False))
            rows.append(r)
    return rows
