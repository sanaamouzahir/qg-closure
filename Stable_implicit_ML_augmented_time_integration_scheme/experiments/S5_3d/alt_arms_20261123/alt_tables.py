"""alt_tables.py -- the tables of the alternatives job (alt_job.py report/alt_runs.csv), CPU, laptop:
  alt_scores.csv   per variant and norm: S_eq, worst ratio, S_acc against the DENSE locked HERM ladder (eq_tables.herm_ref:
                   stored sweep10 + the 22 Nov equal-error job's HERM reruns), and the same two scores against Anderson
                   depth 1 and depth 2 (the net-free bar; their runs of the 22 Nov job, filled with HERM at the rungs they
                   did not run); then one row per rung: cost ratio at the same dt, passes per counted step, how often the
                   changed start was used, the realised factor f (median, quartiles), guard refusals, net calls
  alt_gen_identity.csv  the record-generation runs on SELECT against the dense HERM ladder (cost, error, passes: the
                   recorder must not change HERM)
Rules = eq_tables' (single source: front / envelope / fill / score are imported): a variant's envelope = its own runs
plus HERM's at the rungs it did not run; S_acc population = rungs where HERM rejects no full step and uses no fallback.
P_acc is NOT computed here (it needs the paired steps tables: v2_pacc on the two run folders).
    python -B alt_tables.py --alt-runs report/alt_runs.csv --eq-runs <eq_runs_merged.csv> --j5 <PartII_data_J5> --out DIR
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (os.path.join(os.path.dirname(HERE), "eqerr_20261122"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import eq_tables as ET  # noqa: E402

BARS = (("HERM", None), ("Anderson depth 1", "aa:1"), ("Anderson depth 2", "aa:2"))


def tables(alt_runs, eq_runs, j5):
    st, nw = ET.stored(j5), ET.new(eq_runs)
    ref, _, _ = ET.herm_ref(st, nw)
    clean = set(ref[ref.clean & ref.ok].N)
    raw = pd.read_csv(alt_runs)
    al = ET.new(alt_runs)
    for c in ("case", "split", "alt_quintic", "alt_used", "alt_guard_fb", "alt_nn_calls", "f_used_median", "f_used_p25",
              "f_used_p75", "alt_records"):
        al[c] = raw[c].values if c in raw else None
    bars = {}
    for name, v in BARS:
        bars[name] = ref if v is None else ET.fill(nw[(nw.variant == v) & (nw.arm == "herm_lock6")], ref)
    rows = []
    sel = al[(al.case == ET.CASE) & (al.track != "Fgen")]
    for v, g in sel.groupby("variant", sort=False):
        full = ET.fill(g, ref)
        for name, _ in BARS:
            sc = ET.score(full, bars[name], clean)
            for en, s in sc.items():
                row = dict(variant=v, against=name, norm=en, S_eq=s["S_eq"], worst=s["worst"], n_targets=s["n"],
                           S_acc=s["S_acc"], n_targets_acc=s["n_acc"], rungs_run=" ".join(str(n) for n in sorted(g.N)),
                           runs_ok="%d of %d" % (int(g.ok.sum()), len(g)), note="HERM taken at rungs not run")
                for eps, h, x, rr in s["per"]:
                    row["ratio_%g" % eps] = rr
                rows.append(row)
        for _, r in g.sort_values("N").iterrows():
            h = ref[ref.N == r.N]
            rows.append(dict(variant=v, against="HERM", norm="per rung", N=r.N, ok=r.ok, C=r.C,
                             C_HERM=h.C.iloc[0] if len(h) else None,
                             ratio_same_dt=(r.C / h.C.iloc[0]) if len(h) else None, e_rl2=r.e_rl2,
                             passes_per_step=(r.passes / r.steps) if r.steps else None,
                             HERM_passes_per_step=(h.passes.iloc[0] / h.steps.iloc[0]) if len(h) else None,
                             quintic_attempts=r.alt_quintic, start_used=r.alt_used, guard_refused=r.alt_guard_fb,
                             net_calls=r.alt_nn_calls, oracle_starts=r.u0_calls, anderson_passes=r.aa_pass,
                             f_median=r.f_used_median, f_p25=r.f_used_p25, f_p75=r.f_used_p75, clean=r.clean))
    gen = []
    for _, r in al[(al.case == ET.CASE) & (al.track == "Fgen")].sort_values("N").iterrows():
        h = ref[ref.N == r.N]
        if len(h):
            h = h.iloc[0]
            gen.append(dict(N=r.N, C_gen=r.C, C_HERM=h.C, e_rl2_gen=r.e_rl2, e_rl2_HERM=h.e_rl2, passes_gen=r.passes,
                            passes_HERM=h.passes, records=r.alt_records,
                            rel_dC=(r.C - h.C) / h.C, rel_de=(r.e_rl2 - h.e_rl2) / h.e_rl2,
                            identical=bool(r.C == h.C and r.passes == h.passes and abs(r.e_rl2 - h.e_rl2) <=
                                           1e-12 * abs(h.e_rl2))))   # the error column is a printed float (job 30241461: 4e-16)
    return pd.DataFrame(rows), pd.DataFrame(gen)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt-runs", required=True)
    ap.add_argument("--eq-runs", required=True)
    ap.add_argument("--j5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    sc, gen = tables(a.alt_runs, a.eq_runs, a.j5)
    sc.to_csv(os.path.join(a.out, "alt_scores.csv"), index=False)
    gen.to_csv(os.path.join(a.out, "alt_gen_identity.csv"), index=False)
    print("written", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
