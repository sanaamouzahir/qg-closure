"""p2d.records -- the stored NN2 records (n2v2-record-4 / il-roots-1 folders) read through the PRODUCTION reader
(il_train.list_dir_records: folder order, DONE.json authoritative, scalars by n2v2's reader) and the P13 / D3
quantities computed from their arrays.  CPU only, streaming (one record in memory at a time).

Record arrays used (n2d3_core.record_arrays): x19 (float32, the 19 field channels of ml3d.g7.features.N2_CHANNELS:
'dup/sd[f]' = d_k / max|d_k| per field, 'dup_prev/sd[f]' = d_(k-1) / max|d_k|), sd (max|d_k| per field), y columns
((u* - u_k - d_k) / sd), d_k / c_k (in-loop records only, float32 field units).  Scalars: k, v2kind, dt, h, the q keys.

P13 row (raw, no derived statistic across records):
  q_in        the first present of records.q_in_keys (config: the q fed to the net BEFORE log10 and the max(q, 1e-3)
              clip of features.pass_channels)
  k, piece (v2kind), dt_ratio = dt / h
  rms_x[f]    RMS over the grid of x = d_k / max|d_k| for field f ('dup/sd[f]' channel; or d_k / sd when d_k is stored:
              both are written by the same record builder, the first is used, the second cross-checked when present)
  kurt_x[f]   the kurtosis (fourth standardised moment, NOT excess) of the same values
  prev_ratio  max over fields of max|d_(k-1)| / max|d_k| = max_f max|'dup_prev/sd[f]'| (0 on a first pass)"""
import json
import os

import numpy as np


def channel_index(names, prefix, fields):
    idx = []
    for f in fields:
        nm = "%s[%s]" % (prefix, f)
        if nm not in names:
            raise ValueError("channel %s not in N2_CHANNELS" % nm)
        idx.append(list(names).index(nm))
    return idx


def kurtosis(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    m = a.mean()
    v = ((a - m) ** 2).mean()
    if not v > 0:
        return None
    return float(((a - m) ** 4).mean() / (v * v))


def stats_row(z, sc, fields, names, q_keys, set_name, rid, crosscheck_tol=1e-5):
    x19 = np.asarray(z["x19"], dtype=np.float64)
    i_d = channel_index(names, "dup/sd", fields)
    i_p = channel_index(names, "dup_prev/sd", fields)
    q = None
    for k in q_keys:
        if sc.get(k) is not None:
            q = float(sc[k])
            break
    row = dict(record_set=set_name, record_id=rid, case=sc.get("case"), k=int(sc["k"]), piece=str(sc.get("v2kind")),
               dt_ratio=float(sc["dt"]) / float(sc["h"]), q_in=q)
    probs = []
    for j, f in enumerate(fields):
        x = x19[i_d[j]]
        row["rms_x[%s]" % f] = float(np.sqrt(np.mean(x * x)))
        row["kurt_x[%s]" % f] = kurtosis(x)
        if "d_k" in z and "sd" in z:
            sd = float(np.asarray(z["sd"], dtype=np.float64).ravel()[j])
            xd = np.asarray(z["d_k"], dtype=np.float64)[j] / (sd if sd > 0 else 1.0)
            if np.max(np.abs(xd - x)) > crosscheck_tol:
                probs.append("field %s: d_k / sd != x19 dup/sd (max diff %.3e)" % (f, float(np.max(np.abs(xd - x)))))
    row["prev_ratio"] = float(max(float(np.max(np.abs(x19[i]))) for i in i_p))
    return row, probs


def iter_records(list_dir_records, roots):
    """(path, scalars, npz) over every root, the production order"""
    for r in roots:
        for p, sc in list_dir_records(r):
            with np.load(p, allow_pickle=False) as z:
                yield p, sc, {k: z[k] for k in z.files if k != "_scalars"}


def record_stats(list_dir_records, sets, fields, names, q_keys, source_label):
    rows, probs = [], []
    for s in sets:
        for p, sc, z in iter_records(list_dir_records, s["roots"]):
            rid = os.path.relpath(p, os.path.commonpath([p] + list(s["roots"])))
            r, pb = stats_row(z, sc, fields, names, q_keys, s["name"], rid)
            r["source"] = "converted:%s" % p if source_label == "path" else source_label
            rows.append(r)
            probs += ["%s: %s" % (p, x) for x in pb]
    return rows, probs


def ustar_rows(list_dir_records, roots, w_of_case, fields, names):
    """D3 on the stored records: per record |u* - u_k| (2 and S), |d_k|_S, from the record's own arrays
    (u* - u_k = y_fd sd + d_k; d_k = 'dup/sd' sd); the record's solver-norm e_k scalar (left_e_k) cross-checked"""
    i_d = channel_index(names, "dup/sd", fields)
    out, probs = [], []
    for r in roots:
        for p, sc, z in iter_records(list_dir_records, [r]):
            sd = np.asarray(z["sd"], dtype=np.float64).reshape((-1, 1, 1, 1))
            x19 = np.asarray(z["x19"], dtype=np.float64)
            d = np.asarray(z["d_k"], dtype=np.float64) if "d_k" in z else x19[i_d] * sd
            e = np.asarray(z["y_fd"], dtype=np.float64) * sd + d
            w = w_of_case(sc.get("case"))
            wb = np.asarray(w, dtype=np.float64).reshape((-1, 1, 1, 1)) if w is not None else 1.0
            eS = float(np.sqrt(np.sum((wb * e) ** 2)))
            dS = float(np.sqrt(np.sum((wb * d) ** 2)))
            ref = sc.get("left_e_k")
            if ref is not None and abs(eS - float(ref)) > 1e-4 * max(abs(float(ref)), 1e-300):
                probs.append("%s: e_S %.6e vs record left_e_k %.6e (float32 arrays)" % (p, eS, float(ref)))
            out.append(dict(path=p, case=sc.get("case"), N=sc.get("N"), step=sc.get("step"), k=int(sc["k"]),
                            piece=str(sc.get("v2kind")), h=float(sc["h"]), dt=float(sc["dt"]), nu=sc.get("nu"),
                            e_2=float(np.sqrt(np.sum(e * e))), e_S=eS, d_S=dS, net_on=sc.get("net_on")))
    return out, probs


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
