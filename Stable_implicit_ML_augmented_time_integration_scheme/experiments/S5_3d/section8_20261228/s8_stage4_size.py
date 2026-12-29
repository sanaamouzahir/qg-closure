"""Stage 4 production size from the pace twins.  Per-step ALONE wall per (method, part, D, rung):
measured rungs (D0.01: r0, r9; D50: r4, r9), slower twin (max), wall / steps (start + compile included -> conservative);
log-linear in rung index between measured rungs, flat outside; D = 2, 10: max of the D0.01 and D50 curves.
Run cost = 90 s child start + N x per-step.  Ladder bound = every kept rung runs.  Refs: RK3, h = dt_finest/4 and h/2,
per part, alone 3 f + 10 %."""
import csv, json, math, os, sys
B = sys.argv[1]
W = {}
for r in csv.DictReader(open(os.path.join(B, "an", "pace_walls.csv"))):
    row = r["row"]; D, pk, m, rg = row.split("_", 1)[0][1:], row.split("_")[1], "_".join(row.split("_")[2:-1]), int(row.split("_r")[-1])
    E = json.load(open(os.path.join(B, r["twin"], "run_" + pk, "runs", row, "end.json")))
    steps = max(1, int(round(E["t_reached"] / E["dt"]))) if E.get("t_reached") else 0
    ps = float(r["wall_s"]) / steps if (r["status"] == "ok" and steps) else None
    k = (m, pk, float(D), rg)
    W.setdefault(k, []).append((ps, r["status"], float(r["wall_s"])))
def ps_meas(m, pk, D, i):
    v = W.get((m, pk, D, i))
    if not v: return None
    xs = [x[0] for x in v if x[0]]
    return max(xs) if xs else None
def curve(m, pk, D, i):
    pts = {j: ps_meas(m, pk, D, j) for j in range(10)}
    pts = {j: v for j, v in pts.items() if v}
    if not pts: return None
    js = sorted(pts)
    if i <= js[0]: return pts[js[0]]
    if i >= js[-1]: return pts[js[-1]]
    a, b = [j for j in js if j <= i][-1], [j for j in js if j >= i][0]
    if a == b: return pts[a]
    w = (i - a) / (b - a)
    return math.exp((1 - w) * math.log(pts[a]) + w * math.log(pts[b]))
def per_step(m, pk, D, i):
    if D in (0.01, 50.0):
        c = curve(m, pk, D, i)
        if c is None:   # method not admissible / failed at the measured rungs of this D: take the other level's curve
            o = curve(m, pk, 50.0 if D == 0.01 else 0.01, i)
            return o
        return c
    cs = [x for x in (curve(m, pk, 0.01, i), curve(m, pk, 50.0, i)) if x]
    return max(cs) if cs else None
plan = {pk: json.load(open(os.path.join(B, "pace_2_pace", "run_" + pk, "plan.json"))) for pk in ("L0", "L0mu")}
METH = {"L0": ["HERM31", "AdamsPade5_i", "SBDF4", "SBDF5", "ARK4"], "L0mu": ["HERM31", "AdamsPade5_i", "SBDF4", "SBDF5", "ARK4", "Enright3"]}
LK = {"HERM31": "herm", "ARK4": "ark4", "AdamsPade5_i": "ms", "SBDF4": "ms", "SBDF5": "ms", "Enright3": "enr"}
out, lad = [], {}
for pk in ("L0", "L0mu"):
    for Dk, c in plan[pk]["cases"].items():
        D = float(Dk)
        for m in METH[pk]:
            for r in c["rungs"]:
                if r["status"] != "run": continue
                ps = per_step(m, pk, D, r["i"])
                s = 90.0 + r["N"] * (ps or 0.05)
                out.append(dict(part=pk, D=D, method=m, rung=r["i"], N=r["N"], per_step_s=ps, run_h=s / 3600))
                lad.setdefault((pk, D, LK[m]), []).append(s / 3600)
        fin = c["rungs"][-1]["dt"]; h = fin / 4.0; n = math.ceil(c["t_f"] / h)
        rs = 3 * 0.0108 * 1.1      # slower twin c_f, + 10 %
        out.append(dict(part=pk, D=D, method="RK3 ref h + h/2", rung="", N=3 * n, per_step_s=rs, run_h=(180 + 3 * n * rs) / 3600))
        lad[(pk, D, "ref")] = [(90 + n * rs) / 3600, (90 + 2 * n * rs) / 3600]
w = csv.DictWriter(open(os.path.join(B, "an", "size_runs.csv"), "w", newline=""), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
tot = 0
print("%-5s %-6s %-5s %7s %8s %s" % ("part", "D", "kind", "lad_h", "max_h", "per-rung h"))
for k in sorted(lad, key=lambda k: (k[0], k[1], k[2])):
    v = lad[k]; tot += sum(v)
    print("%-5s %-6g %-5s %7.2f %8.2f %s" % (k[0], k[1], k[2], sum(v), max(v), " ".join("%.2f" % x for x in v)))
print("TOTAL alone card-h (all rungs, bound) %.1f" % tot)
print("longest single run h %.2f" % max(r["run_h"] for r in out if r["method"] != "RK3 ref h + h/2"))

# ---- S8_EST_JSON files (shared wall per step = alone x f(n), f(n) = 1 + 0.5 (n - 1), n children on the card)
def write_est(path, n, note):
    f = 1.0 + 0.5 * (n - 1)
    e = {"_note": note + "; alone per-step from the pace twins 35063265 / 35063557 (slower twin), x f(%d) = %.2f" % (n, f),
         "ref": round(3 * 0.0108 * 1.1 * f, 6)}
    for r in out:
        if r["method"].startswith("RK3") or r["per_step_s"] is None:
            continue
        e["%s|%s|%g|%d" % (r["method"], {"L0": "lambda0", "L0mu": "lambda0+mu"}[r["part"]], r["D"], r["rung"])] = round(r["per_step_s"] * f, 6)
    json.dump(e, open(path, "w"), indent=0, sort_keys=True)
    print("wrote", path, len(e))
if len(sys.argv) > 2:
    write_est(os.path.join(sys.argv[2], "s8_stage4_est_long.json"), 2, "long jobs: one part, S8_NPROC 2")
    write_est(os.path.join(sys.argv[2], "s8_stage4_est_short.json"), 3, "short jobs: one part, S8_NPROC 3")
