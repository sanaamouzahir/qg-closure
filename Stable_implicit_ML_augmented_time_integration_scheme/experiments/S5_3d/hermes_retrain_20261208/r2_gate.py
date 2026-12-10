"""r2_gate.py -- the BLOCKING coverage gate before the retrain is submitted (Sanaa, 10 Dec ~00:20).  Computed from the
actual manifest (r2_train.py manifest), trained-on records only (role train, split fit, included); held steps reported
separately, never counted toward a rule.  Any FAIL holds the submit (exit 8); the rules are pre-registered here and never
relaxed in code.

  python r2_gate.py --run RUN --levels levels.json      -> RUN/GATE.md, RUN/gate.json, exit 0 (PASS) | 8 (FAIL)

D of a record (levels.json, one entry per index case label of a TRAINING case):
  2-D / 3-D: the case's D_window = dt_ref x rho at the record window start (data lane, ruling 9 Dec); a case whose window
             value is not measured carries D_kind 'level' (dt_ref x rho at t0 ~ 1.2) or 'estimate' -- shown in the table
  1-D:       dt x rho per record (rho of the case and grid; 1-D cases have no dt_ref); rho missing -> FAIL (loud)
Bands per decade: <0.03, 0.03-0.3, 0.3-3, 3-30, 30-300, >=300.
RULES (pre-registered, 10 Dec):
  R1  every D level the spec v2 ensemble targets is present with >= 150 trained-on records:
        2-D: 0.01, 0.1, 1, 3, 10 (cases with D_window within a factor 2 of the target) and the band 30-300;
        3-D: 0.01, 0.1, 1, 3, 10 and the bands 3-30, 30-300, >=300;
        1-D: every (case, grid) of the training set, except a case named in levels.json "exemptions" (Sanaa's
             rulings only, each printed with its reason and date)
  R2  no populated (d, D band) has fewer than 50 trained-on records
  R3  every training case has >= 3 ladder steps represented and both accepted and rejected attempts (trained-on records)
  R4  no single case is more than 25 % of its dimension's trained-on records
  R0  every training case has a D (levels.json); 1-D rho missing is a FAIL
Inside every populated band the table also gives counts per rate band (0.4-0.6, 0.6-1, 1-2.5), per ladder position
(fine / mid / coarse: the case's step sizes split in three by dt, coarse = largest dt) and accepted vs rejected."""
import argparse
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import r2_src as R  # noqa: E402

TARGETS = {2: (0.01, 0.1, 1.0, 3.0, 10.0), 3: (0.01, 0.1, 1.0, 3.0, 10.0)}
EXISTING_BANDS = {2: ("30-300",), 3: ("3-30", "30-300", ">=300")}
N_LEVEL, N_BAND, N_STEPS, SHARE = 150, 50, 3, 0.25
RATE_BANDS = [b[0] for b in R.BANDS]


def bands():
    return [R.d_band(lo) for lo, _ in R.D_BANDS]


def record_D(m, lv):
    d, case = int(m["d"]), m["case"]
    e = lv.get("cases", {}).get(case)
    if d == 1:
        rho = R.fnum((e or {}).get("rho"))
        return (R.fnum(m["dt"]) * rho, "dt x rho") if math.isfinite(rho) else (math.nan, "missing")
    if e is None or not math.isfinite(R.fnum(e.get("D_window"))):
        return math.nan, "missing"
    return R.fnum(e["D_window"]), e.get("D_kind", "window")


def positions(rows):
    """{(d, case): {N: fine|mid|coarse}} over the case's step sizes among its included records (largest dt = coarse)"""
    steps = {}
    for m in rows:
        steps.setdefault((int(m["d"]), m["case"]), {})[str(m["rung"])] = R.fnum(m["dt"])
    out = {}
    for k, s in steps.items():
        order = sorted(s, key=lambda N: s[N])
        n = len(order)
        out[k] = {N: ("fine" if i < n / 3.0 else "mid" if i < 2 * n / 3.0 else "coarse") for i, N in enumerate(order)}
    return out


def exemption(lv, rule, case):
    """an explicit, named exemption of levels.json "exemptions": [{rule, case_prefix, reason, ruling}] -- only Sanaa's
    rulings go there; each one is printed in the gate output"""
    for e in lv.get("exemptions", []):
        if e.get("rule") == rule and e.get("case_prefix") and case.startswith(e["case_prefix"]):
            return e
    return None


CFL_BANDS = ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, math.inf))
CAMPAIGN_CFL = (0.18, 0.5)
CFL_FLAG_MIN = 50


def cfl_band(x):
    if not math.isfinite(x):
        return "unknown"
    for lo, hi in CFL_BANDS:
        if lo <= x < hi:
            return ("<%g" % hi) if lo == 0 else ("%g-%g" % (lo, hi) if math.isfinite(hi) else ">=%g" % lo)
    return "unknown"


def cfl_table(fit, lv):
    """INFORMATION (Sanaa 10 Dec ~13:00), not a gate rule: advective CFL of every trained-on record = (CFL x N of its case at
    the start state, levels.json cfl_N) / N of the record (CFL is proportional to dt = span / N).  FLAG (not FAIL): in d = 2
    or 3, fewer than 50 trained-on records inside the campaign CFL range 0.18-0.5, or inside either part of it (0.18-0.25,
    0.25-0.5)"""
    tab, flags, camp = {}, [], {}
    for m in fit:
        d = int(m["d"])
        cN = R.fnum((lv.get("cases", {}).get(m["case"]) or {}).get("cfl_N"))
        N = R.fnum(m["rung"])
        x = cN / N if math.isfinite(cN) and N > 0 else math.nan
        t = tab.setdefault((d, cfl_band(x)), dict(n=0, cases=set()))
        t["n"] += 1
        t["cases"].add(m["case"])
        if CAMPAIGN_CFL[0] <= x <= CAMPAIGN_CFL[1]:
            c = camp.setdefault(d, [0, 0])
            c[0 if x < 0.25 else 1] += 1
    for d in (2, 3):
        lo, hi = camp.get(d, [0, 0])
        if lo + hi < CFL_FLAG_MIN or lo < CFL_FLAG_MIN or hi < CFL_FLAG_MIN:
            flags.append("CFL d %d: campaign range 0.18-0.5 has %d trained-on records (0.18-0.25: %d, 0.25-0.5: %d; flag "
                         "below %d)" % (d, lo + hi, lo, hi, CFL_FLAG_MIN))
    return tab, flags, camp


def evaluate(rows, lv):
    train = [m for m in rows if int(m["include"]) and m["role"] == "train"]
    fit = [m for m in train if m["split"] == "fit"]
    held = [m for m in train if m["split"] == "V"]
    pos = positions(train)
    fails, notes = [], []
    cases = {}
    for m in train:
        k = (int(m["d"]), m["case"])
        D, kind = record_D(m, lv)
        m["_D"], m["_Dkind"] = D, kind
        c = cases.setdefault(k, dict(fit=0, fitonly=0, held=0, N=set(), acc=0, rej=0, D=set(), kind=kind))
        if m["split"] == "fit":
            c["fit"] += 1
            c["fitonly"] += int(str(m.get("index_split", "")).upper() != "SELECT")
            c["N"].add(str(m["rung"]))
            c["acc" if m["attempt"] == "accepted" else "rej"] += 1
            if math.isfinite(D):
                c["D"].add(round(D, 6) if int(m["d"]) > 1 else None)
        else:
            c["held"] += 1
    for k, c in sorted(cases.items()):
        if c["kind"] == "missing":
            fails.append("R0 %s (d %d): no D%s" % (k[1], k[0], " -- 1-D rho missing" if k[0] == 1 else ""))
        elif c["kind"] not in ("window", "dt x rho"):
            notes.append("%s (d %d): D is %s, not the window value" % (k[1], k[0], c["kind"]))
    tab, per_d = {}, {}
    for m in fit:
        d = int(m["d"])
        b = R.d_band(m["_D"])
        t = tab.setdefault((d, b), dict(n=0, n_fitonly=0, cases=set(), rate={x: 0 for x in RATE_BANDS + ["other"]},
                                        pos=dict(fine=0, mid=0, coarse=0), accepted=0, rejected=0))
        t["n"] += 1
        t["n_fitonly"] += int(str(m.get("index_split", "")).upper() != "SELECT")
        t["cases"].add(m["case"])
        t["rate"][m["band"] if m["band"] in RATE_BANDS else "other"] += 1
        t["pos"][pos[(d, m["case"])][str(m["rung"])]] += 1
        t["accepted" if m["attempt"] == "accepted" else "rejected"] += 1
        per_d[d] = per_d.get(d, 0) + 1
    held_tab = {}
    for m in held:
        k = (int(m["d"]), R.d_band(m.get("_D", math.nan)))
        held_tab[k] = held_tab.get(k, 0) + 1
    level = {}
    for d, tg in TARGETS.items():
        for x in tg:
            n = sum(c["fit"] for k, c in cases.items() if k[0] == d and c["D"] and
                    any(D is not None and x / 2.0 <= D <= 2.0 * x for D in c["D"]))
            level[(d, "D %g" % x)] = n
            if n < N_LEVEL:
                fails.append("R1 d %d: target D %g has %d trained-on records (< %d)" % (d, x, n, N_LEVEL))
        for b in EXISTING_BANDS[d]:
            n = tab.get((d, b), {}).get("n", 0)
            level[(d, "band " + b)] = n
            if n < N_LEVEL:
                fails.append("R1 d %d: existing band %s has %d trained-on records (< %d)" % (d, b, n, N_LEVEL))
    exempt = []
    for k, c in sorted(cases.items()):
        if k[0] == 1 and c["fit"] < N_LEVEL:
            ex = exemption(lv, "R1", k[1])
            if ex:
                exempt.append("R1 d 1: %s has %d trained-on records (< %d) -- EXEMPT by %s: %s" % (
                    k[1], c["fit"], N_LEVEL, ex.get("ruling", "?"), ex.get("reason", "?")))
            else:
                fails.append("R1 d 1: %s has %d trained-on records (< %d)" % (k[1], c["fit"], N_LEVEL))
    for (d, b), t in sorted(tab.items()):
        if t["n"] < N_BAND:
            fails.append("R2 d %d band %s: %d trained-on records (< %d)" % (d, b, t["n"], N_BAND))
    for k, c in sorted(cases.items()):
        if len(c["N"]) < N_STEPS:
            fails.append("R3 %s (d %d): %d ladder steps among trained-on records (< %d)" % (k[1], k[0], len(c["N"]), N_STEPS))
        if not (c["acc"] and c["rej"]):
            fails.append("R3 %s (d %d): accepted %d, rejected %d trained-on records" % (k[1], k[0], c["acc"], c["rej"]))
        if per_d.get(k[0]) and c["fit"] > SHARE * per_d[k[0]]:
            fails.append("R4 %s (d %d): %d of %d trained-on records (%.0f %% > 25 %%)" % (
                k[1], k[0], c["fit"], per_d[k[0]], 100.0 * c["fit"] / per_d[k[0]]))
    ctab, cflags, camp = cfl_table(fit, lv)
    return dict(passed=not fails, fails=fails, exempt=exempt, notes=notes, cfl=ctab, cfl_flags=cflags, cfl_campaign=camp, table=tab, held=held_tab, level=level, cases=cases, per_d=per_d)


def markdown(res):
    L = ["# Coverage gate (pre-submit, BLOCKING): %s" % ("PASS" if res["passed"] else "FAIL"), "",
         "Trained-on records only (role train, step n % 5 != 0, included; the index's own FIT / SELECT split is NOT used "
         "for training, unchanged from stage 1c -- the gate rules use these counts); 'of them FIT-only' = those whose "
         "index split is FIT (information only); held steps (n % 5 == 0) in their own column. "
         "D = D_window (2-D / 3-D, per case) or dt x rho (1-D, per record).", "",
         "| d | D band | trained-on | of them FIT-only (info) | held | cases | rate 0.4-0.6 / 0.6-1 / 1-2.5 | fine / mid / coarse | accepted / rejected |",
         "|---|---|---|---|---|---|---|---|---|"]
    bl = bands() + ["unknown"]
    for (d, b), t in sorted(res["table"].items(), key=lambda kv: (kv[0][0], bl.index(kv[0][1]))):
        L.append("| %d | %s | %d | %d | %d | %s | %d / %d / %d | %d / %d / %d | %d / %d |" % (
            d, b, t["n"], t["n_fitonly"], res["held"].get((d, b), 0), ", ".join(sorted(t["cases"])), t["rate"]["0.4-0.6"],
            t["rate"]["0.6-1"], t["rate"]["1-2.5"], t["pos"]["fine"], t["pos"]["mid"], t["pos"]["coarse"],
            t["accepted"], t["rejected"]))
    L += ["", "## Per case (trained-on)", "", "| d | case | D | D kind | trained-on | FIT-only (info) | held | steps | accepted / rejected | share of d |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in sorted(res["cases"].items()):
        Ds = sorted(x for x in c["D"] if x is not None)
        L.append("| %d | %s | %s | %s | %d | %d | %d | %d | %d / %d | %.1f %% |" % (
            k[0], k[1], ("%g" % Ds[0]) if len(Ds) == 1 else ("per record" if k[0] == 1 else "?"), c["kind"], c["fit"],
            c["fitonly"], c["held"], len(c["N"]), c["acc"], c["rej"], 100.0 * c["fit"] / max(res["per_d"].get(k[0], 1), 1)))
    L += ["", "## CFL coverage (information, not a gate rule; CFL = case CFL x N at the start state / record N)", "",
          "| d | CFL band | trained-on | cases |", "|---|---|---|---|"]
    cb = [cfl_band(lo) for lo, _ in CFL_BANDS] + ["unknown"]
    for (d, b), t in sorted(res["cfl"].items(), key=lambda kv: (kv[0][0], cb.index(kv[0][1]))):
        L.append("| %d | %s | %d | %s |" % (d, b, t["n"], ", ".join(sorted(t["cases"]))))
    L += [""] + ["- campaign CFL 0.18-0.5, d %d: %d trained-on (0.18-0.25: %d, 0.25-0.5: %d)" % (
        d, sum(v), v[0], v[1]) for d, v in sorted(res["cfl_campaign"].items())]
    L += ["- FLAG " + f for f in res["cfl_flags"]]
    L += ["", "## R1 levels", "", "| d | level | trained-on |", "|---|---|---|"]
    for (d, x), n in sorted(res["level"].items()):
        L.append("| %d | %s | %d |" % (d, x, n))
    L += ["", "## Verdict", ""] + (["- FAIL " + f for f in res["fails"]] or ["- PASS: every rule R0-R4 holds"])
    L += ["- " + x for x in res.get("exempt", [])]
    L += [""] + ["- note: " + x for x in res["notes"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--levels", required=True)
    a = p.parse_args(argv)
    rows = R.read_csv(os.path.join(a.run, "manifest.csv"))
    lv = json.load(open(a.levels))
    res = evaluate(rows, lv)
    with open(os.path.join(a.run, "GATE.md"), "w", encoding="utf-8") as fh:
        fh.write(markdown(res))
    js = dict(passed=res["passed"], fails=res["fails"], exempt=res["exempt"], notes=res["notes"],
              cfl_flags=res["cfl_flags"], cfl={"d%d %s" % k: dict(n=v["n"], cases=sorted(v["cases"])) for k, v in res["cfl"].items()}, per_d=res["per_d"],
              level={"d%d %s" % k: v for k, v in res["level"].items()},
              table={"d%d %s" % k: dict(v, cases=sorted(v["cases"])) for k, v in res["table"].items()},
              levels_sha256=R.sha256_file(a.levels))
    with open(os.path.join(a.run, "gate.json"), "w") as fh:
        json.dump(js, fh, indent=1, default=str)
    print("coverage gate: %s (%d fails)" % ("PASS" if res["passed"] else "FAIL", len(res["fails"])))
    return 0 if res["passed"] else 8


if __name__ == "__main__":
    sys.exit(main())
