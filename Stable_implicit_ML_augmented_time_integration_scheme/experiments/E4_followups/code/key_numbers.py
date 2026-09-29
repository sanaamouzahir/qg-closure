"""E4 key-number extract for the supervisor's final report (pure python, login-safe; reads the assembled tables and
the plan; never writes entries).   python key_numbers.py > ../report/E4_key_numbers.txt
Sections: reconciliation (planned / recorded / missing / statuses per launch), L1 128^3 hf, L2 x20 tol 1e-12,
L3 + L4/L7 FGMRES k (hf, inner 1e-10), L4/L7 state table, L5 ratios at 128^3, L6 ranges, cross-checks vs raw json."""
import csv
import json
import os
from collections import Counter, defaultdict

from e4_paths import RESULTS_DIR, all_states, state_files
from e4_plan import build_plan
import e4_results as RS


def tab(L, name="table.csv"):
    return list(csv.DictReader(open(os.path.join(RESULTS_DIR, L, name))))


def f(x, fmt="%.3g"):
    try:
        return fmt % float(x)
    except Exception:
        return x or "-"


print("== RECONCILIATION")
ids = RS.recorded_ids()
plan = build_plan()
P, R, ST, MISS = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
for g in plan:
    for e in g["entries"]:
        k = e["launch"] + "/" + e["measurement"]
        P[k] += 1
        if RS.is_recorded_fast(e["entry_id"], ids):
            R[k] += 1
            st = RS.load_entry(e["entry_id"])["row"]["status"]
            ST[k][st.split(":")[0]] += 1
        else:
            MISS[k][e["state"] + "_" + str(e["grid"])] += 1
for k in sorted(P):
    print("%-10s planned %5d recorded %5d  %s  missing %s" % (k, P[k], R[k], dict(ST[k]), dict(MISS[k])))
print("TOTAL planned %d recorded %d missing %d; non-ok %d" % (sum(P.values()), sum(R.values()),
      sum(P.values()) - sum(R.values()), sum(v for c in ST.values() for s, v in c.items() if s != "ok")))
unpl = len(ids) - sum(R.values())
print("recorded entry files not in the plan:", unpl)

print("\n== L1 (hf): total its over 4 factors [per-factor its] | E2 direct-T4 its_converged | true res (Re x) | wall s")
for r in tab("L1") + tab("L4") + tab("L7"):
    if r["measurement"] == "L1" and r["variant"] == "t4fact_hf":
        print("%s %s x%s zL=%s: %s [%s,%s,%s,%s] | %s | %s | %s | %s" % (
            r["state"], r["grid"], r["h_mult"], f(r["z_L"]), r["total_its"], r["f1_its"], r["f2_its"], r["f3_its"],
            r["f4_its"], r.get("E2T4_its_converged") or "-", f(r["true_res_real"]), f(r["wall_s"]), r["status"]))

print("\n== L2 (128^3, tol 1e-12, h x5 and x20): its / matvecs / wall ms per solve (mean) / ms per matvec / true res")
for r in tab("L2"):
    if r["measurement"] == "L2" and r["tol"] in ("1e-12", "1e-12.0") or (r["measurement"] == "L2" and "tol1e-12" in r["variant"]):
        print("%s %s x%s %-10s: %s / %s / %s / %s / %s %s" % (r["state"], r["op"] or r["variant"].split("_")[0],
              r["h_mult"], r["solver"], r["its"], r["matvecs"], f(r["wall_ms_mean"]), f(r["wall_ms_per_matvec"]),
              f(r["true_res"]), r["status"]))
print("-- tol 1e-8, x20")
for r in tab("L2"):
    if r["measurement"] == "L2" and "tol1e-8" in r["variant"] and r["h_mult"] == "20":
        print("%s x20 %s %-10s: %s its, %s ms/solve" % (r["state"], r["variant"].split("_")[0], r["solver"],
                                                        r["its"], f(r["wall_ms_mean"])))

print("\n== L3 family (hf): k FGMRES@1e-10 | k FGMRES@1e-6 | unprec its | right-prec@1e-10 its st  (per h)")
for L in ("L3", "L4", "L7"):
    D = defaultdict(dict)
    for r in tab(L):
        if r["measurement"] == "L3" and r["variant"].endswith("_hf"):
            D[(r["state"], int(r["grid"]))][(r["variant"][:-3], float(r["h_mult"]))] = r
    for key in sorted(D):
        d = D[key]
        hs = sorted({h for (_v, h) in d})

        def seq(v, col="count"):
            return ",".join((d[(v, h)][col] if (v, h) in d else "-") for h in hs)
        print("%s %s_%d: F10 %s | F6 %s | U %s | P10 %s (%s)" % (L, key[0], key[1], seq("fprec_1e-10"),
              seq("fprec_1e-6"), seq("unprec"), seq("prec_1e-10", "outer_its"), seq("prec_1e-10", "status")))

print("\n== L4/L7 state table")
for s, info in all_states().items():
    if info["source"] == "e2":
        continue
    for n in (64, 128):
        try:
            m = json.load(open(state_files(s, n)["meta"]))
            q = m["quantities"]
            print("%s_%d roles=%s t=%.6g dx=%.4g h_RK3=%.4g lam_diff=%.4g lam_ac=%.4g ratio=%.4g Mach=%.4g binding=%s "
                  "verified=%s" % (s, n, info.get("roles", "Q1"), m["t"], q["dx"], m["h_RK3"], q["lambda_diff"],
                                   q["lambda_ac"], q["ratio"], q["max_mach"], q["binding_limit"], m.get("verified")))
        except Exception as ex:
            print(s, n, "unreadable", ex)

print("\n== M4 (L4/L7): |lambda J_G| power, max|Ritz J_E| k60, zL x20, zN x20")
for L in ("L4", "L7"):
    rows = tab(L)
    for r in rows:
        if r["measurement"] == "M4" and r["variant"] in ("zL", "zN_stable_tangent") and r["h_mult"] == "20":
            print(L, r["state"], r["grid"], r["variant"], f(r.get("z_abs_max") or r.get("z_L") or r.get("count_detail")))

print("\n== L5 at 128^3: ratio to RK3 per scheme/variant, m = 1,2,5,10,20")
D = defaultdict(dict)
for r in tab("L5", "L5_table.csv"):
    if r["grid"] == "128":
        D[(r["state"], r["scheme"], r["variant"])][int(r["m"])] = r["ratio_to_RK3"]
for key in sorted(D):
    print("%s %s %s: %s" % (key[0], key[1], key[2], ",".join(f(D[key].get(m), "%.3g") for m in (1, 2, 5, 10, 20))))

print("\n== L6: per case / population, field E: min..max over k of ||u5||, ||u5 - L u4||/||u5||, ||L^5 u||/||u5||")
A = defaultdict(list)
for r in tab("L6"):
    if r["field"] == "E" and r["status"] == "ok":
        try:
            u5 = float(r["u5"])
            A[(r["case"], r["population"])].append((u5, float(r["u5_minus_Lu4"]) / u5 if u5 else float("nan"),
                                                     float(r["L5u"]) / u5 if u5 else float("nan")))
        except Exception:
            pass
for key in sorted(A):
    v = A[key]
    print("%s %s (n=%d): u5 %.3g..%.3g | r1 %.3g..%.3g | r2 %.3g..%.3g" % (key[0], key[1], len(v),
          min(x[0] for x in v), max(x[0] for x in v), min(x[1] for x in v), max(x[1] for x in v),
          min(x[2] for x in v), max(x[2] for x in v)))
