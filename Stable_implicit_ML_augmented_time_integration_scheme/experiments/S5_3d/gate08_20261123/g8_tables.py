"""g8_tables.py -- the tables of the gate replay job (g8_job.py report/g8_runs.csv), CPU, laptop:
  g8_per_rung.csv   per rung and arm (HERM, control, gate 0.8, gate 0.8 + off after one harmful pass): passes per counted
                    step, net calls per step, full-step acceptance, fallback steps, cost, cost / HERM's at the same dt,
                    both errors, P_acc on the steps both arms accept (with the number of such steps), the gate counters
  g8_scores.csv     per variant and norm: S_eq, worst ratio, S_acc against the DENSE locked HERM ladder and against
                    Anderson depth 1 and depth 2 (their runs of the 22 Nov job, HERM at the rungs they did not run)
  g8_control.csv    (iii) the control (delivered gate 0.2 through the wrapper) against the DELIVERED HERMES rows, and this
                    job's HERM against the delivered HERM rows, per rung: cost, both errors, net calls, fallback steps,
                    accepted full steps, counted steps; tolerance: integers equal, cost within COST_TOL (relative),
                    errors within ERR_TOL (relative; the 22 Nov HERM reruns reproduced the stored errors to 5e-16)
Rules = eq_tables' (single source: stored / new / herm_ref / fill / score / front / envelope are imported):
  HERM ladder   = stored sweep10 + the 22 Nov job's HERM reruns (eq_tables.herm_ref), NOT this job's HERM (it is
                  compared with that ladder in g8_control.csv)
  a variant's envelope = its own runs + what is KNOWN at the rungs it did not run:
     control    the delivered HERMES runs (stored sweep10 + the 22 Nov job's) -- so its score must reproduce the
                delivered dense score (1.0787 relative l2 / 1.0764 scheme norm) when the control reproduces the rows
     gate 0.8, gate 0.8 + off   HERM's runs at the rungs ABOVE the finest rung run (there even the delivered gate 0.2
                never opens: delivered HERMES = HERM bit for bit); NOTHING at the coarser rungs not run
  S_acc population = rungs where HERM rejects no full step and uses no fallback.
    python -B g8_tables.py --g8-runs report/g8_runs.csv --eq-runs <eq_runs_merged.csv> --j5 <PartII_data_J5> --out DIR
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
COST_TOL = 1e-12
ERR_TOL = 1e-9
INT_COLS = ("net_calls", "steps_fell_back", "full_steps_accepted", "counted_steps")
EXTRA = ("name", "gate", "net_calls", "steps_fell_back", "full_steps_accepted", "counted_steps", "C_net", "P_acc",
         "n_steps_both_accept", "cn_over_cp", "g8_calls_full", "g8_calls_piece", "g8_delivered_gate_open",
         "g8_closed_by_limit", "g8_closed_by_latch", "g8_judged", "g8_harmful", "g8_steps_latched")


def num(x):
    return pd.to_numeric(x, errors="coerce")


def load_g8(path):
    raw = pd.read_csv(path)
    g = ET.new(path)
    for c in EXTRA:
        g[c] = raw[c].values if c in raw else None
    return g


def delivered(j5, eq_runs):
    """the delivered rows of SELECT with the columns the control is compared on: (herm, hermes) frames, N-indexed; the
    22 Nov job's runs replace the stored sweep10 ones at the same rung (as eq_tables.herm_ref)"""
    r = pd.read_csv(os.path.join(j5, "runs.csv"), low_memory=False)
    r = r[(r.case == ET.CASE) & r.arm.isin(["herm_lock6", "hermes_lock6"])]
    st = pd.DataFrame(dict(arm=r.arm.values, N=r.N.astype(int).values, C=num(r.cost).values, e_rl2=num(r.err_rl2).values,
                           e_sn=num(r.err_scheme).values, net_calls=num(r.net_calls).fillna(0).values,
                           steps_fell_back=num(r.steps_fell_back).fillna(0).values,
                           full_steps_accepted=num(r.full_acc).values, counted_steps=num(r.steps).values,
                           source="stored sweep10"))
    e = pd.read_csv(eq_runs)
    e = e[(e.variant == "herm") & (e.ok.astype(str) == "True")]
    nw = pd.DataFrame(dict(arm=e.arm.values, N=e.N.astype(int).values, C=num(e.C).values, e_rl2=num(e.err_rel_l2).values,
                           e_sn=num(e.err_scheme_norm).values, net_calls=num(e.net_calls).fillna(0).values,
                           steps_fell_back=num(e.steps_fell_back).fillna(0).values,
                           full_steps_accepted=num(e.full_steps_accepted).values,
                           counted_steps=num(e.counted_steps).values, source="22 Nov job"))
    al = pd.concat([st, nw], ignore_index=True).drop_duplicates(["arm", "N"], keep="last")
    return (al[al.arm == "herm_lock6"].set_index("N"), al[al.arm == "hermes_lock6"].set_index("N"))


def compare(new, old, what):
    """rows: one per rung of `new` (a g8 frame) against the delivered frame `old`"""
    rows = []
    for _, r in new.sort_values("N").iterrows():
        row = dict(what=what, N=int(r.N), ok_run=bool(r.ok))
        if int(r.N) not in old.index:
            row.update(delivered="none at this rung", reproduced=None)
            rows.append(row)
            continue
        o = old.loc[int(r.N)]
        row["delivered"] = o.source
        good = bool(r.ok)
        for c, tol in (("C", COST_TOL), ("e_rl2", ERR_TOL), ("e_sn", ERR_TOL)):
            a, b = float(r[c]), float(o[c])
            rel = abs(a - b) / abs(b) if b else float("nan")
            row.update({c + "_new": a, c + "_delivered": b, c + "_rel_diff": rel})
            good = good and rel <= tol
        for c in INT_COLS:
            a, b = num(r[c]), num(o[c])
            row.update({c + "_new": a, c + "_delivered": b})
            good = good and bool(pd.notna(a) and pd.notna(b) and float(a) == float(b))
        row["reproduced"] = good
        rows.append(row)
    return rows


def _ratio(a, b):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return None
    return (a / b) if (b and a == a and b == b) else None


def tables(g8_runs, eq_runs, j5):
    st, nw = ET.stored(j5), ET.new(eq_runs)
    ref, _, _ = ET.herm_ref(st, nw)
    clean = set(ref[ref.clean & ref.ok].N)
    g8 = load_g8(g8_runs)
    dH, dM = delivered(j5, eq_runs)
    deliv_M = pd.concat([st[st.arm == "hermes_lock6"], nw[(nw.arm == "hermes_lock6") & (nw.variant == "herm")]],
                        ignore_index=True).drop_duplicates("N", keep="last")
    bars = {name: (ref if v is None else ET.fill(nw[(nw.variant == v) & (nw.arm == "herm_lock6")], ref))
            for name, v in BARS}
    herm = g8[g8.name == "herm"].set_index("N")
    per, sc = [], []
    for name, g in g8.groupby("name", sort=False):
        for _, r in g.sort_values("N").iterrows():
            h = herm.loc[r.N] if r.N in herm.index else None
            hr = ref[ref.N == r.N]
            per.append(dict(
                arm=name, variant=r.variant, N=int(r.N), ok=bool(r.ok),
                passes_per_step=_ratio(r.passes, r.steps), net_calls_per_step=_ratio(r.net_calls, r.steps),
                full_step_acceptance=_ratio(r.full_steps_accepted, r.steps),
                fallback_steps=r.steps_fell_back, counted_steps=r.steps, cost=r.C,
                cost_over_HERM_same_dt=_ratio(r.C, h.C) if h is not None else None,
                cost_over_delivered_HERM_same_dt=_ratio(r.C, hr.C.iloc[0]) if len(hr) else None,
                err_relative_l2=r.e_rl2, err_scheme_norm=r.e_sn,
                err_over_HERM_relative_l2=_ratio(r.e_rl2, h.e_rl2) if h is not None else None,
                err_over_HERM_scheme_norm=_ratio(r.e_sn, h.e_sn) if h is not None else None,
                P_acc=r.P_acc, steps_both_accept=r.n_steps_both_accept, cn_over_cp=r.cn_over_cp,
                net_calls=r.net_calls, C_net=r.C_net, calls_full=r.g8_calls_full, calls_piece=r.g8_calls_piece,
                delivered_gate_open=r.g8_delivered_gate_open, closed_by_limit=r.g8_closed_by_limit,
                closed_by_latch=r.g8_closed_by_latch, net_passes_judged=r.g8_judged, harmful_passes=r.g8_harmful,
                steps_latched=r.g8_steps_latched, HERM_clean_rung=int(r.N) in clean))
        if name == "herm":
            continue
        if name == "control":
            full, note = ET.fill(g, deliv_M), "delivered HERMES taken at rungs not run"
        else:
            full = ET.fill(g, ref[ref.N > g.N.max()])
            note = "HERM taken at rungs above N %d (net never called there); nothing at coarser rungs not run" % g.N.max()
        for bar, _ in BARS:
            s = ET.score(full, bars[bar], clean)
            for en, x in s.items():
                row = dict(arm=name, variant=g.variant.iloc[0], against=bar, norm=en, S_eq=x["S_eq"], worst=x["worst"],
                           n_targets=x["n"], S_acc=x["S_acc"], n_targets_acc=x["n_acc"],
                           rungs_run=" ".join(str(n) for n in sorted(g.N)),
                           runs_ok="%d of %d" % (int(g.ok.sum()), len(g)), note=note)
                for eps, hc, vc, rr in x["per"]:
                    row["ratio_%g" % eps] = rr
                    row["C_variant_%g" % eps] = vc
                    row["C_bar_%g" % eps] = hc
                sc.append(row)
    ctl = compare(g8[g8.name == "control"], dM, "control (gate 0.2 through the wrapper) vs delivered HERMES") + \
        compare(g8[g8.name == "herm"], dH, "this job's HERM vs delivered HERM")
    return pd.DataFrame(per), pd.DataFrame(sc), pd.DataFrame(ctl)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--g8-runs", required=True)
    ap.add_argument("--eq-runs", required=True)
    ap.add_argument("--j5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    per, sc, ctl = tables(a.g8_runs, a.eq_runs, a.j5)
    per.to_csv(os.path.join(a.out, "g8_per_rung.csv"), index=False)
    sc.to_csv(os.path.join(a.out, "g8_scores.csv"), index=False)
    ctl.to_csv(os.path.join(a.out, "g8_control.csv"), index=False)
    c = ctl[ctl.what.str.startswith("control")]
    done = c[c.reproduced.notna()]
    print("control: %d of %d compared rungs reproduce the delivered HERMES rows (cost within %g, errors within %g, "
          "integers equal)" % (int(done.reproduced.astype(bool).sum()), len(done), COST_TOL, ERR_TOL))
    print("written", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
