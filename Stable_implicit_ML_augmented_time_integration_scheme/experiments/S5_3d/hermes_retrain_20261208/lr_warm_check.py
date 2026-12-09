"""lr_warm_check.py -- laptop check (CPU) for the warm-start schedule: does a 2e-2 peak throw the stage-1c weights away?
Trains the warm-started n2w12 for 200 steps (the first 200 of a 20,000-step cosine, so lr ~ the peak) at peak 2e-2, 6e-3,
2e-3, seed 0 data order, on the present real records fetched to the laptop (1-D and 2-D fit records; the one local 3-D
TGVk0p2 record is used as a d = 3 fit stand-in), b1_train's own step / loss / sampler.  Reports every 25 steps:
the mean L_log over ALL local fit records, and the selection score (mean over d of the per-d median r) on the local
selection records.  Step 0 = the stage-1c network itself.
    python lr_warm_check.py <code dir hermes_retrain_20261208> <rt_real> <big1_inputs> <warm pkl> <out dir>"""
import csv
import json
import math
import os
import sys

import numpy as np

CODE, REAL, B1IN, WARM, OUT = sys.argv[1:6]
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(os.path.dirname(CODE), "hermes_big1_20261203"))
import r2_src as R  # noqa: E402
import r2_train as RT  # noqa: E402
import b1_rec as B  # noqa: E402
import b1_train as T  # noqa: E402

B.SLAB_REL_TOL = 1e-2
T.CUR["arch"] = "n2w12"
os.makedirs(OUT, exist_ok=True)
roles1 = json.load(open(os.path.join(os.path.dirname(CODE), "hermes_big1_20261203", "b1_roles_d1.json")))
roles2 = json.load(open(os.path.join(os.path.dirname(CODE), "hermes_big1_20261203", "b1_roles_d2.json")))
J = dict(drop_cases=[], sources=[])
for nm, sub, d, roles in (("own1", "rec1d", 1, roles1), ("own2", "tg2A", 2, roles2), ("own2_2", "tg2B", 2, roles2)):
    root = os.path.join(REAL, sub)
    idx = [r for r in R.read_csv(os.path.join(root, "record_index.csv")) if os.path.exists(os.path.join(root, r["rec_file"]))]
    p = os.path.join(OUT, "idx_%s.csv" % nm)
    R.write_csv(p, idx, list(idx[0].keys()))
    J["sources"].append(dict(name=nm, kind="lab", root=root, d=d, version="stage1", index=p, roles=roles))
for nm in ("armA", "d1"):
    idx = [r for r in R.read_csv(os.path.join(B1IN, "%s_record_index.csv" % nm)) if os.path.exists(os.path.join(B1IN, nm, r["rec_file"]))]
    p = os.path.join(OUT, "idx_%s.csv" % nm)
    R.write_csv(p, idx, list(idx[0].keys()))
    J["sources"].append(dict(name=nm, kind="lab", root=os.path.join(B1IN, nm), d=3, version="stage1", index=p,
                             roles={"TGVk0p2_64": "train", "TGVk0p4_64": "select"}))
ps = os.path.join(OUT, "sources.json")
json.dump(J, open(ps, "w"), indent=1)
srcs, extra = R.load_sources(ps)
rows = R.manifest(srcs, extra, hash_files=False)
roots = {s["name"]: s["root"] for s in srcs}
for m in rows:
    if m["case"] == "TGVk0p2_64":
        m["split"] = "fit"
fit = [m for m in rows if m["include"] and m["split"] == "fit"]
sel = [m for m in rows if m["include"] and m["split"] == "select"]
data, bad = RT.load_set(fit, roots, 1)
sdata, sbad = RT.load_set(sel, roots, 1)
assert not bad and not sbad, (bad, sbad)
ts = T.TrainSet(fit, data, 1.0)
val = [(m["d"], sdata[m["rid"]]) for m in sel]
print("fit %d records in %d (d, case) groups (d: %s); selection %d records (d: %s)" % (
    len(data), len(ts.keys), T.count_by(fit, lambda m: m["d"]), len(val), T.count_by(sel, lambda m: m["d"])), flush=True)

import jax.numpy as jnp  # noqa: E402
lr_full = T.lr_at
T.lr_at = lambda step, total, lr0: lr_full(step, 20000, lr0)


def fit_loss(P):
    per = {}
    for m in fit:
        r, _, _ = T.r_record(P, data[m["rid"]], None, m["d"])
        per.setdefault(m["d"], []).append(0.5 * math.log(r * r + 0.02 ** 2))
    return float(np.mean([np.mean(v) for v in per.values()])), {d: float(np.mean(v)) for d, v in per.items()}


Pw = RT.warm_params(WARM)
res = []
for lr0 in (2e-2, 6e-3, 2e-3):
    nm = "lr%g" % lr0
    run = os.path.join(OUT, "runs")
    RT.write_warm_state(run, nm, Pw, 0, val)
    prev = [tuple(jnp.asarray(x) for x in L) for L in Pw]
    fl0 = fit_loss(prev)
    sc0, md0 = T.sel_score(prev, None, False, val)
    res.append(dict(lr0=lr0, step=0, fit_loss=fl0[0], **{"fit_loss_d%d" % d: v for d, v in fl0[1].items()}, sel=sc0,
                    **{"sel_d%d" % d: v for d, v in md0.items()}))
    for upto in (25, 50, 100, 200):
        cfg = dict(d_weight="equal", log_every=25, val_every=10 ** 9, ckpt_every=upto)
        T.train_one(run, nm, ts, None, False, "log", 0, upto, lr0, val, cfg)
        P, _ = T.load_params(run, nm)
        os.remove(os.path.join(run, "train", nm, "DONE.json"))
        fl = fit_loss(P)
        sc, md = T.sel_score(P, None, False, val)
        res.append(dict(lr0=lr0, step=upto, fit_loss=fl[0], **{"fit_loss_d%d" % d: v for d, v in fl[1].items()}, sel=sc,
                        **{"sel_d%d" % d: v for d, v in md.items()}))
        print("lr0 %g step %d: fit mean L_log %.4f %s; selection score %.4f %s" % (
            lr0, upto, fl[0], {d: round(v, 4) for d, v in fl[1].items()}, sc, {d: round(v, 4) for d, v in md.items()}), flush=True)
cols = sorted({k for r in res for k in r}, key=lambda k: (k != "lr0", k != "step", k))
R.write_csv(os.path.join(OUT, "lr_warm_check.csv"), res, cols)
print("written", os.path.join(OUT, "lr_warm_check.csv"))
