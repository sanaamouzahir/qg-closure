"""C11: compare the h5 outputs of the patched and unpatched runs dataset by dataset (bitwise; K4: report the max
difference and its location if not identical).

    python u1_compare_outputs.py <runs_root> <out_json>     runs_root/<example>/{patched,stock}/...
"""
import glob
import json
import os
import sys

import h5py
import numpy as np

root, outp = sys.argv[1], sys.argv[2]
res = {}
for ex in sorted(os.listdir(root)):
    P, S = os.path.join(root, ex, "patched"), os.path.join(root, ex, "stock")
    if not (os.path.isdir(P) and os.path.isdir(S)):
        continue
    fp = sorted(os.path.relpath(p, P) for p in glob.glob(os.path.join(P, "**", "*.h5"), recursive=True))
    fs = sorted(os.path.relpath(p, S) for p in glob.glob(os.path.join(S, "**", "*.h5"), recursive=True))
    r = {"n_h5_patched": len(fp), "n_h5_stock": len(fs), "same_file_list": fp == fs, "n_datasets": 0,
         "n_datasets_identical": 0, "differences": []}
    for rel in sorted(set(fp) & set(fs)):
        with h5py.File(os.path.join(P, rel), "r") as a, h5py.File(os.path.join(S, rel), "r") as b:
            names = []
            a.visit(lambda n: names.append(n) if isinstance(a[n], h5py.Dataset) else None)
            for n in names:
                if n not in b:
                    r["differences"].append({"file": rel, "dataset": n, "missing_in_stock": True})
                    continue
                x, y = a[n][()], b[n][()]
                r["n_datasets"] += 1
                if isinstance(x, np.ndarray) and x.dtype.kind in "fiu":
                    same = x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
                else:
                    same = bool(np.all(x == y))
                if same:
                    r["n_datasets_identical"] += 1
                else:
                    d = np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
                    k = np.unravel_index(int(np.nanargmax(d)), d.shape) if d.size else ()
                    r["differences"].append({"file": rel, "dataset": n, "max_abs_diff": float(np.nanmax(d)),
                                             "argmax": [int(i) for i in k],
                                             "n_diff_entries": int(np.count_nonzero(x != y)),
                                             "max_abs_value": float(np.nanmax(np.abs(np.asarray(y, dtype=np.float64))))})
    r["bitwise_identical"] = bool(r["same_file_list"] and r["n_datasets"] > 0 and not r["differences"])
    nonclock = [d for d in r["differences"] if not d["dataset"].startswith("wall_clock/")]
    r["n_differing_datasets"] = len(r["differences"])
    r["n_differing_wall_clock_datasets"] = len(r["differences"]) - len(nonclock)
    r["n_differing_non_wall_clock_datasets"] = len(nonclock)
    r["bitwise_identical_excluding_wall_clock"] = bool(r["same_file_list"] and r["n_datasets"] > 0 and not nonclock)
    r["non_wall_clock_differences"] = nonclock[:50]
    r["differences"] = r["differences"][:50]
    res[ex] = r
json.dump(res, open(outp, "w"), indent=1)
print(json.dumps({k: {kk: v[kk] for kk in ("n_h5_patched", "n_datasets", "n_datasets_identical", "n_differing_wall_clock_datasets",
                                     "n_differing_non_wall_clock_datasets", "bitwise_identical_excluding_wall_clock")}
                  for k, v in res.items()}, indent=1))
