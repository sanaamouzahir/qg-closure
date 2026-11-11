"""hq_explain_job.py -- Task B (11 Nov) per-record spectra + worked examples (numpy only, no jax).
  spectra:  per record, the energy share of the q-free target t (y_fd), the net output p (hq_scan pred files), the residual
            t - p and d_k / max|d_k| at high wavenumber: max_i |k_i| >= N/4 ('hi') and the checkerboard corner, all three
            |k_i| >= 3N/8 ('cb'); rows -> <out>/spectra_<shard>.jsonl
  example:  for named records, every input channel, the target, the net output before and after scaling at the cell of
            max |t_f| of each field, plus field rms / max; -> <out>/examples.json
  python hq_explain_job.py spectra --list per_record.csv --pred P --out O --shard i --nshard n
  python hq_explain_job.py example --pred P --out O --manifest M/manifest.json --rec tag=path ..."""
import argparse
import csv
import json
import os

import numpy as np

FIELDS = ("rho", "mx", "my", "mz", "E")
CH = (["d/sd[%s]" % f for f in FIELDS] + ["dprev/sd[%s]" % f for f in FIELDS] + ["(u-un)/su[%s]" % f for f in FIELDS] +
      ["kappa/max", "a_x/max", "a_y/max", "a_z/max"])


def pred_path(pred, f, split, case):
    parts = f.split("/")
    return os.path.join(pred, "%s__%s__%s__%s.npy" % (split, case, parts[-2], parts[-1][:-4]))


def shares(a):
    N = a.shape[-1]
    k = np.abs(np.fft.fftfreq(N) * N)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    hi = np.maximum(np.maximum(KX, KY), KZ) >= N / 4
    cb = (KX >= 3 * N / 8) & (KY >= 3 * N / 8) & (KZ >= 3 * N / 8)
    E = np.abs(np.fft.fftn(a, axes=(1, 2, 3))) ** 2
    tot = float(E.sum())
    return (float(E[:, hi].sum()) / tot, float(E[:, cb].sum()) / tot) if tot > 0 else (None, None)


def spectra(a):
    rows = list(csv.DictReader(open(a.list)))
    os.makedirs(a.out, exist_ok=True)
    op = os.path.join(a.out, "spectra_%02d.jsonl" % a.shard)
    have = set()
    if os.path.exists(op):
        for ln in open(op):
            try:
                have.add(json.loads(ln)["path"])
            except (ValueError, KeyError):
                pass
    with open(op, "a") as fh:
        for i, r in enumerate(rows):
            if i % a.nshard != a.shard or r["path"] in have:
                continue
            with np.load(r["path"], allow_pickle=False) as z:
                t = np.asarray(z["y_fd"], dtype=np.float64)
                dh = np.asarray(z["x19"][0:5], dtype=np.float64)
            p = np.asarray(np.load(pred_path(a.pred, r["path"], r["split"], r["case"])), dtype=np.float64)
            o = dict(path=r["path"])
            for nm, arr in (("t", t), ("p", p), ("r", t - p), ("d", dh)):
                o["hi_" + nm], o["cb_" + nm] = shares(arr)
            fh.write(json.dumps(o) + "\n")
            fh.flush()


def example(a):
    m = json.load(open(a.manifest))
    sig = np.asarray(m["target_norm"]["sigma"], dtype=np.float64)
    mu, sdv = np.asarray(m["consts"][0]), np.asarray(m["consts"][1])
    out = dict(sigma=sig.tolist(), consts_mean=mu.tolist(), consts_sd=sdv.tolist(), records={})
    for item in a.rec:
        tag, f = item.split("=", 1)
        parts = f.split("/")
        with np.load(f, allow_pickle=False) as z:
            sc = json.loads(str(z["_scalars"]))
            x = np.asarray(z["x19"], dtype=np.float64)
            t = np.asarray(z["y_fd"], dtype=np.float64)
            sd = np.asarray(z["sd"], dtype=np.float64)
            su = np.asarray(z["su"], dtype=np.float64)
            raw = np.asarray(z["raw4_clean"], dtype=np.float64)
        p = np.asarray(np.load(pred_path(a.pred, f, sc["split"], sc["case"])), dtype=np.float64)
        rec = dict(path=f, split=sc["split"], case=sc["case"], N=sc["N"], k=sc["k"], kind=sc["v2kind"],
                   q_clean=sc["q_clean"], q_exact=sc.get("q_exact"), h=sc["h"], nd=sc["nd"], nu=sc["nu"],
                   max_abs_d=sd.tolist(), su=su.tolist(), raw4_clean=raw.tolist(),
                   consts_standardised=((raw - mu) / sdv).tolist(), cells={})
        for i, fn in enumerate(FIELDS):
            rec["rms_t_" + fn] = float(np.sqrt(np.mean(t[i] ** 2)))
            rec["rms_p_" + fn] = float(np.sqrt(np.mean(p[i] ** 2)))
            rec["max_t_" + fn] = float(np.max(np.abs(t[i])))
            rec["max_p_" + fn] = float(np.max(np.abs(p[i])))
            idx = np.unravel_index(int(np.argmax(np.abs(t[i]))), t[i].shape)
            cell = dict(index=[int(j) for j in idx])
            cell["inputs"] = {CH[c]: float(x[c][idx]) for c in range(19)}
            for j, g in enumerate(FIELDS):
                cell[g] = dict(target_qfree_t=float(t[j][idx]), target_trainer_unit_t_over_sigma=float(t[j][idx] / sig[j]),
                               net_raw_y=float(p[j][idx] / sig[j]), net_qfree_p=float(p[j][idx]),
                               correction_c=float(p[j][idx] * sd[j]), error_e1=float(t[j][idx] * sd[j]),
                               d_k=float(x[j][idx] * sd[j]))
            rec["cells"]["argmax_t_" + fn] = cell
        out["records"][tag] = rec
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "examples.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("spectra", "example"))
    ap.add_argument("--list")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--manifest")
    ap.add_argument("--rec", nargs="*", default=[])
    a = ap.parse_args()
    (spectra if a.cmd == "spectra" else example)(a)


if __name__ == "__main__":
    main()
