"""d1_score.py -- the smoke identity of job D1 (TO_LANE_032 rule d).  CPU, numpy only; nothing is fitted.

On the prepared memmaps of the new cases (Test 2's layout, written by j4_prep8 + t2_prep):
  gate (a)  the header of every prep/<case>.csv equals the header of Test 2's run_2/prep/<case>.csv (same names, same
            order); the reference is the first csv (sorted) of --ref-prep, and it is also compared with t2_prep.PREP_COLS
  gate (b)  r of the ladder stencil LIN5 is finite on EVERY record.  r = |e - c|_S / |e|_S with c = s_k (W x): J4a's W
            file (<cf>/W/LIN5.npz) through j4_cf's own functions, unchanged: load_fits (W sigma), _init, score_chunk
            (the full-field Gram, quad_res; its consistency stop: |e|_S from the memmap equals the prep csv's to 1e-8)
  gate (c)  (with --census; TO_LANE_033 point 4) the pass index k of every record equals the pass that
            bn_select.netoff_passes -- the function that made the selection, imported, unchanged -- picks from the
            record's census row: iteration 'first' = the first gate-open pass (census gate_open_ks) whose |d_k| is at
            least stage_c.min_d_over_floor floors; 'later' = its seeded random pick among the other such passes.
            Reported beside it: how many first records sit at the census's very first gate-open index gate_open_ks[0]
  reported  per case x iteration and over all: n, the median of r, the share with r >= 1   (not gating)
j4_data.load stops on a case that j4_common.role_of does not know.  The new cases have no role yet (TO_LANE_032 1), so
role_of is replaced IN THIS PROCESS for the cases named in --cases: they are read like a FIT case, i.e. set 'fit' for
steps n % 5 != 0 and 'V' for n % 5 == 0 -- a label for the table only; no fit uses them.  Sealed cases stay refused.
LIN5's task entry is built here with j4_cf's own column helpers (j4_cf.tasks cannot be called: its random subsets need
fit records of the FIT5 cases); it is the entry `add("LIN5", "-", None, L5)` of j4_cf.tasks.

    python d1_score.py --src RUN=first --src RUN=later --cf CFDIR --ref-prep DIR --cases C1,C2 --out identity.json
                       [--census CENSUS_STEPS_CSV --config SEL/cfg_v2_stageb.json]
Writes --out and, next to it, lin5_records.csv.  Exit 0 gates passed; 5 a gate failed."""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
for _d in (os.path.join(S5, "nn2_inloop1", "benign_v1"), os.path.join(S5, "test2_net_first_gate_20261125"),
           os.path.join(S5, "hermes_j4_20261130")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402
import j4_cf as CF  # noqa: E402

RC_GATE = 5
REC_COLS = ["rid", "case", "iteration", "set", "step", "k", "q_k", "qhat", "r", "finite", "why"]


def header_of(p):
    with open(p, newline="") as fh:
        return next(csv.reader(fh))


def ref_columns(ref_prep):
    """(file, header) of the first prep csv (sorted) of Test 2's prep folder"""
    fs = sorted(f for f in os.listdir(ref_prep) if f.endswith(".csv"))
    if not fs:
        raise SystemExit("d1_score: no prep csv under %s" % ref_prep)
    p = os.path.join(ref_prep, fs[0])
    return p, header_of(p)


def columns_gate(specs, cases, ref_prep):
    ref_file, ref = ref_columns(ref_prep)
    rows = []
    for s in specs:
        run = s.rpartition("=")[0]
        for c in cases:
            p = os.path.join(run, "prep", "%s.csv" % c)
            if not os.path.exists(p):
                rows.append(dict(file=p, ok=False, why="missing"))
                continue
            hd = header_of(p)
            rows.append(dict(file=p, ok=hd == ref, n_columns=len(hd), missing=[x for x in ref if x not in hd],
                             extra=[x for x in hd if x not in ref], same_order=hd == ref))
    try:
        import t2_prep as TP
        code_cols = list(TP.PREP_COLS)
    except Exception as ex:                                  # noqa: BLE001  record only
        code_cols = "t2_prep not importable here: %s" % ex
    return dict(reference_file=ref_file, reference_columns=ref, reference_equals_t2_prep_PREP_COLS=(code_cols == ref),
                files=rows, ok=bool(rows) and all(r["ok"] for r in rows))


def first_k_gate(census_csv, cfg_json, specs, cases):
    """gate (c): k of every prepared record == bn_select.netoff_passes' pick on the record's census row"""
    import bn_select as BS
    cfg = json.load(open(cfg_json))
    with open(census_csv, newline="") as fh:
        cen = [r for r in csv.DictReader(fh) if r["case"] in cases]
    have = {(r["case"], str(int(r["rung"])), str(int(r["n"]))): r for r in cen}
    recs = []
    for sp in specs:
        run, _, it = sp.rpartition("=")
        for c in cases:
            pth = os.path.join(run, "prep", "%s.csv" % c)
            if os.path.exists(pth):
                with open(pth, newline="") as fh:
                    recs += [dict(rid=r["rid"], case=c, rung=str(int(r["N"])), n=str(int(r["step"])), k=int(r["k"]), it=it)
                             for r in csv.DictReader(fh)]
    steps = sorted({(r["case"], r["rung"], r["n"]) for r in recs})
    miss = [s_ for s_ in steps if s_ not in have]
    sel = [dict(case=c, rung=have[(c, g, n)]["rung"], n=have[(c, g, n)]["n"], split="FIT", draw_order=i, quota=10 ** 9,
                **{"class": "-"}) for i, (c, g, n) in enumerate(s_ for s_ in steps if s_ in have)]
    want = {(p["case"], str(int(p["rung"])), str(int(p["n"])), p["pick"]): int(p["k"]) for p in BS.netoff_passes(cfg, sel, cen)}
    bad, raw = [], 0
    for r in recs:
        w = want.get((r["case"], r["rung"], r["n"], "first" if r["it"] == "first" else "random"))
        if w != r["k"]:
            bad.append(dict(rid=r["rid"], iteration=r["it"], k=r["k"], census_pick=w))
        row = have.get((r["case"], r["rung"], r["n"]))
        ks = json.loads(row["gate_open_ks"]) if row else []
        if r["it"] == "first" and ks and ks[0] == r["k"]:
            raw += 1
    nf = sum(1 for r in recs if r["it"] == "first")
    return dict(ok=bool(recs) and not bad and not miss, n_records=len(recs), n_first=nf, mismatches=bad[:50],
                steps_not_in_census=miss[:20], first_at_gate_open_ks0=raw, first_not_at_gate_open_ks0=nf - raw,
                min_d_over_floor=cfg["stage_c"]["min_d_over_floor"], census=census_csv, config=cfg_json,
                rule="k == the pick of bn_select.netoff_passes (imported) on the record's census row: first = first "
                     "gate-open pass (gate_open_ks) with d_over_floor >= min_d_over_floor; later = its seeded random "
                     "pick among the other such passes")


def with_roles(cases):
    """j4_common.role_of for this process: the named (non-sealed) cases are read as 'FIT' (set labels only)"""
    r0 = getattr(JC.role_of, "_orig", JC.role_of)

    def role_of(case):
        if not JC.is_sealed(case) and case in cases:
            return "FIT"
        return r0(case)
    role_of._orig = r0
    JC.role_of = role_of


def lin5_task(cf):
    """LIN5's entry of j4_cf.tasks (190 columns: d_k and d_(k-1) at the 19 offsets, input and output scale max|d_k|),
    checked against what the W file itself records"""
    z = np.load(os.path.join(cf, "W", "LIN5.npz"))
    offs = [[-1 if ax is None else ax, o] for ax, o in CF.OFF19]
    if z["W"].shape[1:] != (5, 190) or z["offs"].tolist() != offs or str(z["a_in"]) != "max" or str(z["s_out"]) != "max":
        raise SystemExit("d1_score: %s is not LIN5's file (W %s, a_in %s, s_out %s)" % (
            os.path.join(cf, "W", "LIN5.npz"), z["W"].shape, z["a_in"], z["s_out"]))
    return dict(name="LIN5", block="-", ref=None, cols=CF.cols(range(10), CF.OFF19), a_in="max", s_out="max", wt="e",
                nb=1, binf=None, report=None, alias_of=None, note="", feats=190)


def score(specs, cases, cf, max_records=0):
    with_roles(cases)
    recs = JD.load(JD.parse_sources(specs), cases)
    if max_records and len(recs) > max_records:
        recs = [recs[i] for i in np.linspace(0, len(recs) - 1, max_records).astype(int).tolist()]
    t = lin5_task(cf)
    Wd = CF.load_fits(cf, [t])
    CF._init(specs, None, JD.partners(recs), None, [t], Wd)
    rows = []
    for r in recs:
        why, v = "", math.nan
        try:
            o = CF.score_chunk([r])[0]
            v = float(o["tasks"]["LIN5"][0]) if o["tasks"].get("LIN5") is not None else math.nan
            if not math.isfinite(v):
                why = "r not finite"
        except Exception as ex:                              # noqa: BLE001  a record that cannot be scored fails gate (b)
            why = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        rows.append(dict(rid=r["rid"], case=r["case"], iteration=r["iteration"], set=r["set"], step=r["step"], k=r["k"],
                         q_k=r["q_k"], qhat=r["qhat"], r=v, finite=bool(math.isfinite(v)), why=why))
    return rows, Wd


def summary(rows):
    out = []
    keys = sorted({(r["case"], r["iteration"]) for r in rows}) + [("all", "all")]
    for c, it in keys:
        g = [r["r"] for r in rows if (c == "all" or (r["case"], r["iteration"]) == (c, it)) and r["finite"]]
        out.append(dict(case=c, iteration=it, n=len(g), r_median=(float(np.median(g)) if g else None),
                        share_r_ge1=(float(np.mean(np.asarray(g) >= 1.0)) if g else None)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--src", action="append", required=True)
    p.add_argument("--cf", required=True)
    p.add_argument("--ref-prep", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--census", default=None)
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    if bool(a.census) != bool(a.config):
        raise SystemExit("d1_score: --census and --config go together")
    cases = [c for c in a.cases.split(",") if c]
    for c in cases:
        if JC.is_sealed(c):
            raise SystemExit("d1_score: %s is sealed: never read" % c)
    cg = columns_gate(a.src, cases, a.ref_prep)
    rows, why = [], None
    if cg["ok"]:
        try:
            rows, _ = score(a.src, cases, a.cf, a.max_records)
        except SystemExit as ex:
            why = str(ex)
    else:
        why = "columns gate failed: records not scored"
    bad = [dict(rid=r["rid"], why=r["why"]) for r in rows if not r["finite"]]
    fin = bool(rows) and not bad
    fk = first_k_gate(a.census, a.config, a.src, cases) if a.census else None
    ok = bool(cg["ok"] and fin and (fk is None or fk["ok"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    JC.write_csv(os.path.join(os.path.dirname(os.path.abspath(a.out)), "lin5_records.csv"), rows or [dict.fromkeys(REC_COLS, "")],
                 REC_COLS)
    JC.wjson(a.out, dict(
        ok=ok, gate_columns_ok=cg["ok"], gate_finite_ok=fin, gate_first_k_ok=(None if fk is None else fk["ok"]),
        gate_first_k=fk, gate_columns=cg, n_records=len(rows), n_finite=len(rows) - len(bad),
        not_finite=bad[:50], not_scored_why=why, reported=summary(rows), sources=a.src, cases=cases,
        W=os.path.join(a.cf, "W", "LIN5.npz"),
        rule="gating: (a) prep csv columns == the reference's, same order; (b) r of LIN5 (j4_cf.score_chunk, J4a's W) "
             "finite on every record; (c) with --census: every record's k == bn_select.netoff_passes' pick on its census "
             "row.  Reported, not gating: the median of r, the share with r >= 1",
        set_labels="fit = step n % 5 != 0, V = n % 5 == 0; a table label only (the role of the new cases is not decided)"))
    print("d1_score: columns %s; first-k %s; %d records, %d not finite; %s -> %s" % (
        cg["ok"], None if fk is None else fk["ok"], len(rows), len(bad), [(s["case"], s["iteration"], s["n"], s["r_median"], s["share_r_ge1"])
                                        for s in summary(rows)], "OK" if ok else "GATE FAILED"), flush=True)
    return 0 if ok else RC_GATE


if __name__ == "__main__":
    sys.exit(main())
