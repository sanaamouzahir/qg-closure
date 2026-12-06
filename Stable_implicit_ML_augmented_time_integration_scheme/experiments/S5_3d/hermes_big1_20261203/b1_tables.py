"""b1_tables.py -- the offline tables A-F of the order (section 9; deliverable D5) and the [MISSING] values (section 10;
D6) from one b1_train RUN.  Numpy only; reads RUN/b1_manifest.csv, RUN/done/*.json, RUN/done/load_records.csv,
RUN/eval/<model>.csv, RUN/train/*/DONE.json and the unit-test output file; writes RUN/tables/*.csv + TABLES.md.
    python b1_tables.py --run RUN --tests <test_b1_n2 output txt>
Rules (no verdicts; raw numbers): r = |e - c|_S / |e|_S on the full field (c without P_0, as NN-OOL; r_P0 beside it);
medians with a 95 % bootstrap interval of the median (1,000 resamples, seed 20261203); rho = r_model / r_ref per record.
Kept model per arm = the seed with the lowest selection score = mean over d of the median r over that d's selection
records (role select)."""
import argparse
import glob
import re
import json
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import b1_rec as B  # noqa: E402

BANDS = ("0.4-0.6", "0.6-1", "1-2.5")
# ruling (d), 3 Dec: the 1-D settings without a hermLOCKED campaign run use borrowed ladders; accepted as built, FLAGGED
FLAGS1 = {"F3_sindecay_n1": "borrowed ladder (F3_sindecay_n0's); no campaign run",
          "F4_pert_k0p04_n1": "borrowed ladder (F4_two_front's, T = 2) at T = 5: steps 2.5x longer; no campaign run",
          "F4_two_front": "campaign run at M1024 only (M512 / M2048 borrowed)",
          "F4_two_front_diffusive": "campaign run at M1024 only (M512 / M2048 borrowed)",
          "F3_steep_shock": "validation viscous Burgers k0 0.1 uses the steep initial condition"}
# ruling (2), 3 Dec ~19:50: the two 3-D cases whose raw records are lost are DROPPED (regenerable from the same seeds)
DROPPED3 = {"TGVk0p252_64": "3-D selection case: raw records absent from data_r0; dropped (ruling 3 Dec)",
            "KHk0p0336_64": "3-D evaluation case: raw records absent from data_r0; dropped (ruling 3 Dec)"}


def flag_of(d, case):
    if str(d) == "1":
        st = case.split("__")[0]
        f = FLAGS1.get(st, "")
        if st in ("F4_two_front", "F4_two_front_diffusive") and case.endswith("__M1024"):
            f = ""
        return f
    return DROPPED3.get(case, "") if str(d) == "3" else ""
NBOOT = 1000


def med_ci(x, seed=20261203):
    x = np.asarray([v for v in x if math.isfinite(v)], np.float64)
    if x.size == 0:
        return math.nan, math.nan, math.nan, 0
    rng = np.random.default_rng(seed)
    bs = np.median(x[rng.integers(0, x.size, size=(NBOOT, x.size))], axis=1)
    return float(np.median(x)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), int(x.size)


def fmt(m, lo, hi, n):
    return "%.4f [%.4f, %.4f] (n %d)" % (m, lo, hi, n) if n else "-"


def load_eval(run):
    ev = {}
    for p in sorted(glob.glob(os.path.join(run, "eval", "*.csv"))):
        nm = os.path.basename(p)[:-4]
        ev[nm] = {r["rid"]: r for r in B.read_csv(p)}
    return ev


MAIN_ARMS = ("LS", "LE", "LP", "LPlog", "LPE", "LPC", "LPW")   # + stage 1c: LPC (field-coupled), LPW (widened control)       # stage 1 (LS, LE, LP) and stage 1b (LPlog, LPE: N2 alone everywhere)


def alone_name(arm, d):
    """the d-alone control of a main arm: stage 1 'LSalone_d<d>', stage 1b '<arm>_alone_d<d>'"""
    return "LSalone_d%s" % d if arm == "LS" else "%s_alone_d%s" % (arm, d)


def score(rows, only_d=None):
    """mean over d of the median selection r; only_d: that d alone (a d-alone arm is ranked on its own d -- fix of the
    FROM_LANE_108 finding: the old rank averaged over the two d the alone model was never trained on)"""
    by = {}
    for r in rows:
        if r["role"] == "select" and (only_d is None or str(r["d"]) == str(only_d)):
            by.setdefault(r["d"], []).append(float(r["r"]))
    return float(np.mean([np.median(v) for v in by.values()])) if by else math.nan, {d: float(np.median(v)) for d, v in by.items()}


def kept(ev, arm):
    m = re.search(r"alone_d(\d)$", arm)
    pat = re.compile(r"^%s_s\d+$" % re.escape(arm))
    seeds = {nm: score(rows.values(), m.group(1) if m else None) for nm, rows in ev.items() if pat.match(nm)}
    if not seeds:
        return None, {}
    best = min(seeds, key=lambda k: seeds[k][0])
    return best, seeds


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--tests", default="")
    a = p.parse_args(argv)
    run = a.run
    out = os.path.join(run, "tables")
    os.makedirs(out, exist_ok=True)
    man = B.read_csv(os.path.join(run, "b1_manifest.csv"))
    lr = {r["rid"]: r for r in (B.read_csv(os.path.join(run, "done", "load_records.csv"))
                                if os.path.exists(os.path.join(run, "done", "load_records.csv")) else [])}
    ev = load_eval(run)
    md = ["# Big training stage 1 -- offline tables (record only; no verdicts)", ""]
    # ---------------------------------------------------------------- A
    rowsA = []
    zero = ev.get("zero", {})
    for key in sorted({(m["d"], m["case"]) for m in man}):
        ms = [m for m in man if (m["d"], m["case"]) == key]
        labs = [B.fnum((lr.get(m["rid"]) or zero.get(m["rid"]) or {}).get("label_res_over_e")) for m in ms]
        labs = np.asarray([x for x in labs if math.isfinite(x)])
        rowsA.append(dict(d=key[0], case=key[1], role=ms[0]["role"], flag=flag_of(key[0], key[1]), records=len(ms),
                          fit=sum(m["split"] == "fit" for m in ms), V=sum(m["split"] == "V" for m in ms),
                          select=sum(m["split"] == "select" for m in ms), eval=sum(m["split"] == "eval" for m in ms),
                          share_rejected=np.mean([m["attempt"] == "rejected" for m in ms]),
                          share_pieces=np.mean([m["level"] == "piece" for m in ms]),
                          first=sum(m["pick"] == "first" for m in ms), random=sum(m["pick"] == "random" for m in ms),
                          label_n=labs.size, label_med=np.median(labs) if labs.size else "",
                          label_q90=np.quantile(labs, 0.9) if labs.size else "", label_max=labs.max() if labs.size else ""))
    gate = json.load(open(os.path.join(run, "done", "files_gate.json"))) if os.path.exists(
        os.path.join(run, "done", "files_gate.json")) else {}
    dropped = set(gate.get("drop_cases") or [])
    for r in rowsA:
        if r["case"] in dropped:
            r["flag"] = (r["flag"] + "; " if r["flag"] else "") + "DROPPED: files absent, not loaded"
    B.write_csv(os.path.join(out, "A_records.csv"), rowsA)
    man = [m for m in man if m["case"] not in dropped]          # counts below = records actually used
    tot = dict(total=len(man), train=sum(m["split"] == "fit" for m in man),
               selection=sum(m["role"] == "select" for m in man), V=sum(m["split"] == "V" for m in man),
               eval=sum(m["role"] == "eval" for m in man))
    md += ["## A. Records per d and case (A_records.csv)", "", "totals: %s" % tot, ""]
    md += ["flagged: %s" % "; ".join("d%s %s: %s" % (r["d"], r["case"], r["flag"]) for r in rowsA if r["flag"]) or "none", "",
           "dropped by ruling (3 Dec): %s" % DROPPED3, "",
           "LS / LE = N2 alone at d = 1, 2 (base 0) and R-1 + N2 at d = 3 (ruling (b)); every table splits by d.", ""]
    # ---------------------------------------------------------------- kept models
    keptm = {}
    arms = [x for x in MAIN_ARMS if any(re.match(r"^%s_s\d+$" % x, n) for n in ev)]
    for arm in arms:
        k, seeds = kept(ev, arm)
        keptm[arm] = k
        md.append("kept %s = %s; selection score per seed %s" % (arm, k, {s: round(v[0], 5) for s, v in seeds.items()}))
        for d in ("1", "2", "3"):
            k, seeds = kept(ev, alone_name(arm, d))
            if k:
                keptm[alone_name(arm, d)] = k
                md.append("kept %s = %s (ranked on d = %s only); per seed %s" % (
                    alone_name(arm, d), k, d, {s: round(v[0], 5) for s, v in seeds.items()}))
    md.append("")
    models = [keptm[x] for x in arms if keptm.get(x)] + [x for x in ("R-1", "A-L1", "zero") if x in ev]
    # ---------------------------------------------------------------- B
    rowsB = []
    for nm in models:
        rr = [r for r in ev[nm].values() if r["role"] == "select"]
        for key in sorted({(r["d"], r["case"]) for r in rr}):
            for b in BANDS + ("all",):
                x = [float(r["r"]) for r in rr if (r["d"], r["case"]) == key and (b == "all" or r["band"] == b)]
                mm = med_ci(x)
                rowsB.append(dict(model=nm, d=key[0], case=key[1], band=b, median_r=mm[0], lo=mm[1], hi=mm[2], n=mm[3]))
    B.write_csv(os.path.join(out, "B_selection_by_band.csv"), rowsB)
    md += ["## B. Median r on the selection set by q band (B_selection_by_band.csv)", ""]
    md += ["| model | d | case | band | median r [95 %] |", "|---|---|---|---|---|"]
    md += ["| %s | %s | %s | %s | %s |" % (r["model"], r["d"], r["case"], r["band"], fmt(r["median_r"], r["lo"], r["hi"], r["n"]))
           for r in rowsB]
    md.append("")
    # ---------------------------------------------------------------- C
    rowsC = []
    allseeds = sorted(n for n in ev if any(re.match(r"^%s_s\d+$" % x, n) for x in arms))
    for nm in allseeds + ["R-1", "A-L1"]:
        if nm not in ev:
            continue
        for role in ("select", "V", "eval"):
            rr = [r for r in ev[nm].values() if (r["role"] if role != "V" else r["split"]) == role]
            for key in sorted({(r["d"], r["case"]) for r in rr}):
                x = [r for r in rr if (r["d"], r["case"]) == key]
                row = dict(model=nm, kept=nm in keptm.values(), set=role, d=key[0], case=key[1])
                mm = med_ci([float(r["r"]) for r in x])
                row.update(median_r=mm[0], lo=mm[1], hi=mm[2], n=mm[3])
                row["median_r_P0"] = med_ci([float(r["r_P0"]) for r in x])[0]
                for ref in ("R-1", "A-L1"):
                    if ref in ev and ref != nm and key[0] == "3":
                        rho = [float(r["r"]) / float(ev[ref][r["rid"]]["r"]) for r in x if r["rid"] in ev[ref]]
                        mr = med_ci(rho)
                        row.update({"rho_vs_%s" % ref: mr[0], "rho_vs_%s_lo" % ref: mr[1], "rho_vs_%s_hi" % ref: mr[2]})
                rowsC.append(row)
    colsC = ["model", "kept", "set", "d", "case", "median_r", "lo", "hi", "n", "median_r_P0", "rho_vs_R-1", "rho_vs_R-1_lo",
             "rho_vs_R-1_hi", "rho_vs_A-L1", "rho_vs_A-L1_lo", "rho_vs_A-L1_hi"]
    B.write_csv(os.path.join(out, "C_arms.csv"), rowsC, colsC)
    md += ["## C. Arms LS / LE / LP (every seed) against R-1 and A-L1 (C_arms.csv; per set, d, case)", ""]
    md += ["| model | set | d | case | median r [95 %] | rho vs R-1 | rho vs A-L1 |", "|---|---|---|---|---|---|---|"]
    md += ["| %s%s | %s | %s | %s | %s | %s | %s |" % (r["model"], " (kept)" if r["kept"] else "", r["set"], r["d"], r["case"],
                                                    fmt(r["median_r"], r["lo"], r["hi"], r["n"]),
                                                    "%.4f" % r["rho_vs_R-1"] if "rho_vs_R-1" in r else "-",
                                                    "%.4f" % r["rho_vs_A-L1"] if "rho_vs_A-L1" in r else "-") for r in rowsC]
    md.append("")
    # ---------------------------------------------------------------- D
    rowsD = []
    pairs = [(keptm.get(arm), keptm.get(alone_name(arm, d)), d) for arm in arms for d in ("1", "2", "3")]
    for sh, al, d in pairs:
        if not sh or not al or sh not in ev or al not in ev:
            continue
        for role in ("select", "eval"):
            x = [r for r in ev[sh].values() if r["d"] == d and r["role"] == role and r["rid"] in ev[al]]
            if not x:
                continue
            ms, ma = med_ci([float(r["r"]) for r in x]), med_ci([float(ev[al][r["rid"]]["r"]) for r in x])
            rho = med_ci([float(r["r"]) / float(ev[al][r["rid"]]["r"]) for r in x])
            rowsD.append(dict(d=d, set=role, shared=sh, alone=al, median_r_shared=ms[0], median_r_alone=ma[0],
                              rho_shared_over_alone=rho[0], rho_lo=rho[1], rho_hi=rho[2], n=rho[3]))
    B.write_csv(os.path.join(out, "D_sharing.csv"), rowsD)
    md += ["## D. What sharing costs: each shared arm vs the same arm trained on one d alone (D_sharing.csv)", ""]
    md += ["| shared | alone | d | set | median r shared | median r alone | rho shared / alone [95 %] |",
           "|---|---|---|---|---|---|---|"]
    md += ["| %s | %s | %s | %s | %.4f | %.4f | %s |" % (r["shared"], r["alone"], r["d"], r["set"], r["median_r_shared"], r["median_r_alone"],
                                            fmt(r["rho_shared_over_alone"], r["rho_lo"], r["rho_hi"], r["n"])) for r in rowsD]
    md.append("")
    # ---------------------------------------------------------------- E
    rowsE = []
    for nm in models:
        for role in ("select", "eval"):
            rr = [r for r in ev[nm].values() if r["role"] == role]
            for key in sorted({(r["d"], r["case"]) for r in rr}):
                x = [r for r in rr if (r["d"], r["case"]) == key]
                row = dict(model=nm, set=role, d=key[0], case=key[1], n=len(x))
                for f in range(B.NF[int(key[0])]):
                    row["r_f%d" % f] = med_ci([B.fnum(r["r_f%d" % f]) for r in x])[0]
                rowsE.append(row)
    B.write_csv(os.path.join(out, "E_per_field.csv"), rowsE, ["model", "set", "d", "case", "n"] + ["r_f%d" % f for f in range(5)])
    md += ["## E. Median r per field (E_per_field.csv)", ""]
    md += ["| model | set | d | case | n | per-field median r |", "|---|---|---|---|---|---|"]
    md += ["| %s | %s | %s | %s | %s | %s |" % (r["model"], r["set"], r["d"], r["case"], r["n"],
                                           " / ".join("%.4f" % r["r_f%d" % f] for f in range(B.NF[int(r["d"])])))
           for r in rowsE]
    md.append("")
    # ---------------------------------------------------------------- F
    tl = [ln.rstrip() for ln in open(a.tests)] if a.tests and os.path.exists(a.tests) else ["(test output not given)"]
    md += ["## F. Parameters and the unit tests of 3.3", "", "N2 parameters: 281 for d = 1, 2, 3 (T1).", "", "```"] + tl + ["```", ""]
    # ---------------------------------------------------------------- section 10
    ld = json.load(open(os.path.join(run, "done", "load.json"))) if os.path.exists(os.path.join(run, "done", "load.json")) else {}
    md += ["## [MISSING] values (section 10)", "", "| where | value |", "|---|---|",
           "| Table 3 |D_train| | %s |" % tot["train"], "| Table 3 |D_val| (selection) | %s |" % tot["selection"],
           "| SM splits: total / training / selection / held steps V / evaluation | %s / %s / %s / %s / %s |" % (
               tot["total"], tot["train"], tot["selection"], tot["V"], tot["eval"]),
           "| Table 3 loss row | read from C (kept %s); Sanaa decides |" % " / ".join(arms),
           "| dropped by ruling (not counted above) | %s |" % (sorted(dropped) or "none"),
           "| training host memory | %s GB |" % (round(ld.get("bytes_host", 0) / 1e9, 2) if ld else "-"), ""]
    with open(os.path.join(out, "TABLES.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("tables written: %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
