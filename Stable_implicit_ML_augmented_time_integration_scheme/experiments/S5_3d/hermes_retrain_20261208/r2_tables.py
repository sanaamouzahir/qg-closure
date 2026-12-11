"""r2_tables.py -- the retrain's tables, stage-1c style, from RUN/eval/*.csv (one row per record and model).
Full per-case tables first (never only pooled numbers); pooled numbers only as a footnote at the end.
  A  every (set, d, case): median r [95 % bootstrap, 1,000 resamples] (n) for zero, baseline (= the warm-start stage-1c
     uncoupled network), the champion and every seed
  B  champion / baseline per record: median ratio [95 %] (n) and the share of records where the champion is better
  C  every (set, d, case, step size N): baseline and champion median r (n) -- old and new step sizes side by side
  D  per field (baseline, champion)
  E  present vs new records inside a case (record_path_version), baseline and champion
  F  seed scores on the selection set
Sets: select (selection cases, never trained), V (held steps n % 5 == 0 of the training cases), eval (KH test cases)."""
import os

import numpy as np

import r2_src as R

FIELDS = {1: ("u",), 2: ("rho", "rho u", "rho v", "E"), 3: ("rho", "rho u", "rho v", "rho w", "E")}
SETS = ("select", "V", "eval")


def boot(x, n=1000, seed=0):
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(x, size=(n, x.size), replace=True), axis=1)
    return float(np.median(x)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def fmt(x):
    m, lo, hi = boot(x)
    return "—" if not np.isfinite(m) else "%.3f [%.3f, %.3f] (%d)" % (m, lo, hi, len(x))


def load(run, names, eval_dir="eval"):
    out = {}
    for nm in ["zero", "baseline"] + list(names):
        p = os.path.join(run, eval_dir, "%s.csv" % nm)
        if os.path.exists(p):
            out[nm] = R.read_csv(p)
    return out


def key_rows(rows, keyf):
    g = {}
    for r in rows:
        g.setdefault(keyf(r), []).append(r)
    return g


def dcols(r0):
    """D / CFL cells of one row. Rows carrying D_case_txt (written by r2_dfill.py) get three columns:
    case D_window (1-D: rho), D at this N, acoustic CFL at this N; other rows keep the single stored D."""
    if "D_case_txt" in r0:
        return [r0["D_case_txt"], r0["D_at_N_txt"], r0["CFL_txt"]]
    return [r0["D"]]


def dhead(E):
    r0 = E["baseline"][0]
    if "D_case_txt" in r0:
        return ["D_window (case; 1-D: rho)", "D at this N", "acoustic CFL at this N"]
    return ["D"]


def write_all(run, names, champ, eval_dir="eval", out_dir="tables", notes=None):
    E = load(run, names, eval_dir)
    DH = dhead(E)
    base = {r["rid"]: r for r in E["baseline"]}
    ch = {r["rid"]: r for r in E[champ]}
    order = lambda k: (SETS.index(k[0]) if k[0] in SETS else 9,) + tuple(k[1:])
    L = ["# Retrain 8 Dec: tables", "",
         "baseline = the stage-1c uncoupled network (warm start, LPW_s2); champion = %s (best seed on the selection set)." % champ,
         "r = |e - c|_S / |e|_S per record, full field. Median r [95 % bootstrap] (n).", ""]
    L += list(notes or [])
    L += ["## 0. FULL TABLE FIRST: every set x case x step size N, whole field and per field (median r)", "",
          "baseline = the warm start (stage-1c uncoupled network); every seed beside it; * = champion.", "",
          "| set | d | case | N | dt | " + " | ".join(DH) + " | records | baseline | "
          + " | ".join(nm + ("*" if nm == champ else "") for nm in names)
          + " | champion / baseline (share better) | baseline per field | champion per field |",
          "|---|---|---|---|---|" + "---|" * len(DH) + "---|---|" + "---|" * len(names) + "---|---|---|"]
    seedr = {nm: {r["rid"]: float(r["r"]) for r in E[nm]} for nm in names}
    base0 = {r["rid"]: r for r in E["baseline"]}
    ch0 = {r["rid"]: r for r in E[champ]}
    g0 = key_rows(E["baseline"], lambda r: (r["split"], int(r["d"]), r["case"], r["rung"]))
    for k in sorted(g0, key=lambda k: order(k[:3]) + (R.fnum(k[3]),)):
        rids = [r["rid"] for r in g0[k]]
        b = [float(base0[i]["r"]) for i in rids]
        c = [float(ch0[i]["r"]) for i in rids if i in ch0]
        rat = [float(ch0[i]["r"]) / float(base0[i]["r"]) for i in rids if i in ch0 and float(base0[i]["r"]) > 0]
        pf = lambda src: ", ".join("%s %.3f" % (f, np.median([R.fnum(src[i]["r_f%d" % j]) for i in rids if i in src]))
                                   for j, f in enumerate(FIELDS[k[1]]))
        r0 = g0[k][0]
        sc = " | ".join("%.3f" % np.median([seedr[nm][i] for i in rids if i in seedr[nm]]) for nm in names)
        L.append("| %s | %d | %s | %s | %s | %s | %d | %.3f | %s | %.3f (%.0f %%) | %s | %s |" % (
            k[0], k[1], k[2], k[3], r0["dt"], " | ".join(dcols(r0)), len(rids), np.median(b), sc,
            np.median(rat) if rat else np.nan, 100 * float(np.mean(np.asarray(rat) < 1.0)) if rat else np.nan,
            pf(base0), pf(ch0)))
    L += ["", "## A. Every case, every set (all step sizes together)", "",
         "| set | d | case | zero | baseline | champion | " + " | ".join(names) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(names)]
    A, Bt, Ct, Dt, Et = [], [], [], [], []
    gb = key_rows(E["baseline"], lambda r: (r["split"], int(r["d"]), r["case"]))
    for k in sorted(gb, key=order):
        rids = [r["rid"] for r in gb[k]]
        cols = {}
        for nm in ["zero", "baseline", champ] + list(names):
            dd = {r["rid"]: float(r["r"]) for r in E[nm] if (r["split"], int(r["d"]), r["case"]) == k}
            cols[nm] = [dd[i] for i in rids if i in dd]
        L.append("| %s | %d | %s | %s | %s | %s | %s |" % (k[0], k[1], k[2], fmt(cols["zero"]), fmt(cols["baseline"]),
                                                          fmt(cols[champ]), " | ".join(fmt(cols[nm]) for nm in names)))
        A.append(dict(set=k[0], d=k[1], case=k[2], n=len(rids), **{"med_%s" % nm: boot(v)[0] for nm, v in cols.items()}))
        rat = [float(ch[i]["r"]) / float(base[i]["r"]) for i in rids if i in ch and float(base[i]["r"]) > 0]
        m, lo, hi = boot(rat)
        Bt.append(dict(set=k[0], d=k[1], case=k[2], n=len(rat), ratio_med=m, lo=lo, hi=hi,
                       share_better=float(np.mean(np.asarray(rat) < 1.0)) if rat else np.nan))
    L += ["", "## B. Champion / baseline, per record (ratio < 1: the retrain is better)", "",
          "| set | d | case | ratio median [95 %] (n) | share better |", "|---|---|---|---|---|"]
    for b in Bt:
        L.append("| %s | %d | %s | %.3f [%.3f, %.3f] (%d) | %.0f %% |" % (b["set"], b["d"], b["case"], b["ratio_med"], b["lo"],
                                                                         b["hi"], b["n"], 100 * b["share_better"]))
    L += ["", "## C. Every case and step size N", "",
          "| set | d | case | N | dt | " + " | ".join(DH) + " | records | baseline | champion |",
          "|---|---|---|---|---|" + "---|" * len(DH) + "---|---|---|"]
    gN = key_rows(E["baseline"], lambda r: (r["split"], int(r["d"]), r["case"], r["rung"]))
    for k in sorted(gN, key=lambda k: order(k[:3]) + (R.fnum(k[3]),)):
        rids = [r["rid"] for r in gN[k]]
        b = [float(base[i]["r"]) for i in rids]
        c = [float(ch[i]["r"]) for i in rids if i in ch]
        r0 = gN[k][0]
        L.append("| %s | %d | %s | %s | %s | %s | %d | %.3f | %.3f |" % (k[0], k[1], k[2], k[3], r0["dt"], " | ".join(dcols(r0)),
                                                                        len(rids), np.median(b), np.median(c) if c else np.nan))
        extra = dict(D_case=r0["D_case_txt"], D_at_N=r0["D_at_N_txt"], CFL=r0["CFL_txt"]) if "D_case_txt" in r0 else {}
        Ct.append(dict(set=k[0], d=k[1], case=k[2], N=k[3], dt=r0["dt"], D=r0["D"], **extra, n=len(rids),
                       med_baseline=np.median(b), med_champion=np.median(c) if c else np.nan))
    L += ["", "## D. Per field: median r", "", "| set | d | case | model | per field |", "|---|---|---|---|---|"]
    for k in sorted(gb, key=order):
        for nm, src in (("baseline", base), ("champion", ch)):
            rs = [src[r["rid"]] for r in gb[k] if r["rid"] in src]
            parts = []
            for j, f in enumerate(FIELDS[k[1]]):
                v = [R.fnum(r["r_f%d" % j]) for r in rs]
                parts.append("%s %.3f" % (f, np.median(v)))
                Dt.append(dict(set=k[0], d=k[1], case=k[2], model=nm, field=f, med=np.median(v)))
            L.append("| %s | %d | %s | %s | %s |" % (k[0], k[1], k[2], nm, ", ".join(parts)))
    L += ["", "## E. Present vs new records inside a case", "", "| set | d | case | records | baseline | champion |",
          "|---|---|---|---|---|---|"]
    gV = key_rows(E["baseline"], lambda r: (r["split"], int(r["d"]), r["case"], r["version"]))
    for k in sorted(gV, key=lambda k: order(k[:3]) + (k[3],)):
        rids = [r["rid"] for r in gV[k]]
        Et.append(dict(set=k[0], d=k[1], case=k[2], version=k[3], n=len(rids)))
        L.append("| %s | %d | %s (%s) | %d | %s | %s |" % (k[0], k[1], k[2], k[3], len(rids), fmt([float(base[i]["r"]) for i in rids]),
                                                          fmt([float(ch[i]["r"]) for i in rids if i in ch])))
    L += ["", "## G. AGGREGATE (pools cases and step sizes; read after table 0): every (set, d, stiffness band D = dt x rho)", "",
          "| set | d | D band | cases | records | baseline | champion | champion / baseline per record | share better |",
          "|---|---|---|---|---|---|---|---|---|"]
    Gt = []
    gD = key_rows(E["baseline"], lambda r: (r["split"], int(r["d"]), R.d_band(r["D"])))
    bands = [R.d_band(lo) for lo, _ in R.D_BANDS] + ["unknown"]
    for k in sorted(gD, key=lambda k: order(k[:2]) + (bands.index(k[2]),)):
        rids = [r["rid"] for r in gD[k]]
        b = [float(base[i]["r"]) for i in rids]
        c = [float(ch[i]["r"]) for i in rids if i in ch]
        rat = [float(ch[i]["r"]) / float(base[i]["r"]) for i in rids if i in ch and float(base[i]["r"]) > 0]
        m, lo, hi = boot(rat)
        cases = sorted({r["case"] for r in gD[k]})
        L.append("| %s | %d | %s | %s | %d | %s | %s | %.3f [%.3f, %.3f] | %.0f %% |" % (
            k[0], k[1], k[2], ", ".join(cases), len(rids), fmt(b), fmt(c), m, lo, hi,
            100 * float(np.mean(np.asarray(rat) < 1.0)) if rat else float("nan")))
        Gt.append(dict(set=k[0], d=k[1], D_band=k[2], cases=";".join(cases), n=len(rids), med_baseline=boot(b)[0],
                       med_champion=boot(c)[0], ratio_med=m, ratio_lo=lo, ratio_hi=hi))
    L += ["", "## F. Selection score per seed (mean over d of the per-d median r on the full selection set)", "",
          "| model | score | per d |", "|---|---|---|"]
    for nm in ["baseline"] + list(names):
        by = {}
        for r in E[nm]:
            if r["split"] == "select":
                by.setdefault(int(r["d"]), []).append(float(r["r"]))
        meds = {d: float(np.median(v)) for d, v in sorted(by.items())}
        L.append("| %s | %.5f | %s |" % (nm + (" (champion)" if nm == champ else ""), np.mean(list(meds.values())),
                                         ", ".join("d %d %.4f" % kv for kv in meds.items())))
    L += ["", "## Footnote: pooled per d (orientation only; the per-case tables above are the result)", "",
          "| set | d | baseline | champion |", "|---|---|---|---|"]
    gp = key_rows(E["baseline"], lambda r: (r["split"], int(r["d"])))
    for k in sorted(gp, key=order):
        rids = [r["rid"] for r in gp[k]]
        L.append("| %s | %d | %s | %s |" % (k[0], k[1], fmt([float(base[i]["r"]) for i in rids]),
                                           fmt([float(ch[i]["r"]) for i in rids if i in ch])))
    os.makedirs(os.path.join(run, out_dir), exist_ok=True)
    with open(os.path.join(run, out_dir, "TABLES.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    for nm, rows in (("A_cases", A), ("B_ratio", Bt), ("C_steps", Ct), ("D_fields", Dt), ("E_versions", Et), ("G_Dband", Gt)):
        if rows:
            R.write_csv(os.path.join(run, out_dir, "%s.csv" % nm), rows, list(rows[0].keys()))
    return L
