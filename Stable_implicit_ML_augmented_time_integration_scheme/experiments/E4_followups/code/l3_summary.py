"""Compact L3 summary from results/L3/table.csv (pure python, login-safe): one line per (state, grid, rhs, h_mult):
direct-T4 count (L1 table E2 column), unprec its, fprec 1e-10 / 1e-6 outer its + inner its + true res,
prec (right, plain) 1e-10 / 1e-6 outer its + status.   python l3_summary.py [--rhs hf] [--launch L3]"""
import argparse
import csv
import os

from e4_paths import RESULTS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--rhs", default="hf")
ap.add_argument("--launch", default="L3")
a = ap.parse_args()
rows = list(csv.DictReader(open(os.path.join(RESULTS_DIR, a.launch, "table.csv"))))
l1 = {}
try:
    for r in csv.DictReader(open(os.path.join(RESULTS_DIR, "L1", "table.csv"))):
        if r["measurement"] == "L1":
            l1[(r["state"], r["grid"], r["variant"].split("_")[-1], r["h_mult"])] = r
except Exception:
    pass
D = {}
for r in rows:
    if r["measurement"] != "L3" or not r["variant"].endswith("_" + a.rhs):
        continue
    var = r["variant"][:-len(a.rhs) - 1]
    D.setdefault((r["state"], int(r["grid"]), float(r["h_mult"])), {})[var] = r


def g(r, k):
    return r.get(k, "") if r else ""


print("state N h | zL | unprec its st | fprec1e-10 k inner res | fprec1e-6 k inner res | prec1e-10 k st res | prec1e-6 k st res")
for key in sorted(D):
    d = D[key]
    u, f10, f6, p10, p6 = (d.get(v) for v in ("unprec", "fprec_1e-10", "fprec_1e-6", "prec_1e-10", "prec_1e-6"))
    print("%s %d %g | %s | %s %s | %s %s %s | %s %s %s | %s %s %s | %s %s %s" % (
        key[0], key[1], key[2], g(u, "z_L")[:6], g(u, "count"), g(u, "status"),
        g(f10, "count"), g(f10, "total_inner_its"), g(f10, "true_res_x")[:8],
        g(f6, "count"), g(f6, "total_inner_its"), g(f6, "true_res_x")[:8],
        g(p10, "outer_its"), g(p10, "status"), g(p10, "true_res_x")[:8],
        g(p6, "outer_its"), g(p6, "status"), g(p6, "true_res_x")[:8]))
