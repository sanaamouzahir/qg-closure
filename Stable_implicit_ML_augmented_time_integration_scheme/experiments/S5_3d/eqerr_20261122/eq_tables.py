"""eq_tables.py -- the tables of the GPU job (eq_job.py report/eq_runs.csv) against locked HERM, CPU:
  oracle_ceilings.csv    T1d: per oracle variant S_eq, worst, S_acc, passes per counted step per rung, oracle calls
  tolerance_ladder.csv   C1: per arm, cost at each target = min over (N, floor); S_eq / S_acc with both arms at their best
  anderson_baseline.csv  C5: Anderson depth 1, 2 against HERM
  c4_identity.csv        the job's HERM reruns against the stored sweep10 HERM (cost, both errors, passes)
Population rules (DECISIONS D6-D8): HERM = the stored sweep10 lock runs of SELECT, replaced by the job's own HERM rerun
where one exists; a variant's envelope = its own runs plus HERM's runs at the rungs it did not run (the variant is taken
equal to HERM there: an oracle at rungs where the v2 gate never opens IS HERM; for the initial-guess oracle this
understates its gain, flagged in the CSV).  S_acc population = rungs where HERM rejects no full step and uses no fallback.
    python -B eq_tables.py --eq-runs report/eq_runs.csv --j5 Downloads/PartII_data_J5_20261120 --out <folder>
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eq_common as E  # noqa: E402

CASE = "TGVk0p2_64"
NORMS = (("e_rl2", "relative l2"), ("e_sn", "scheme norm"))


def stored(j5):
    r = pd.read_csv(os.path.join(j5, "runs.csv"), low_memory=False)
    r = r[(r.case == CASE) & r.arm.isin(["herm_lock6", "hermes_lock6"])]
    out = pd.DataFrame(dict(arm=r.arm, variant="herm", N=r.N.astype(int), C=pd.to_numeric(r.cost, errors="coerce"),
                            e_rl2=pd.to_numeric(r.err_rl2, errors="coerce"),
                            e_sn=pd.to_numeric(r.err_scheme, errors="coerce"),
                            ok=r.completed.astype(str).str.startswith("yes"),
                            clean=(pd.to_numeric(r.full_acc, errors="coerce") == pd.to_numeric(r.full_att, errors="coerce"))
                            & (pd.to_numeric(r.steps_fell_back, errors="coerce").fillna(0) == 0),
                            passes=pd.to_numeric(r.passes, errors="coerce"), steps=pd.to_numeric(r.steps, errors="coerce"),
                            source="stored sweep10"))
    return out


def new(eq_runs):
    r = pd.read_csv(eq_runs)
    num = lambda c: pd.to_numeric(r.get(c), errors="coerce")  # noqa: E731
    return pd.DataFrame(dict(track=r.track, arm=r.arm, variant=r.variant, N=r.N.astype(int), C=num("C"),
                             e_rl2=num("err_rel_l2"), e_sn=num("err_scheme_norm"), ok=r.ok.astype(str) == "True",
                             clean=(num("full_rejected_rate").fillna(0) + num("full_rejected_exit_rule").fillna(0) == 0)
                             & (num("steps_fell_back").fillna(0) == 0),
                             passes=num("passes_total"), steps=num("counted_steps"), calls=num("oracle_calls"),
                             u0_calls=num("u0_calls"), aa_pass=num("aa_pass"), shadow_fail=num("shadow_fail"),
                             source="eq job"))


def pts(df, ek):
    return [dict(e=float(r[ek]), c=float(r.C), N=int(r.N)) for _, r in df.iterrows() if r.ok and r[ek] > 0 and r.C > 0]


def score(var_df, herm_df, clean_rungs):
    out = {}
    for ek, en in NORMS:
        frH = E.front(pts(herm_df, ek))
        frV = E.front(pts(var_df, ek))
        frHa = E.front(pts(herm_df[herm_df.N.isin(clean_rungs)], ek))
        frVa = E.front(pts(var_df[var_df.N.isin(clean_rungs)], ek))
        rat, rat_a, per = [], [], []
        for eps in E.TARGETS:
            h, v = E.envelope(frH, eps)[0], E.envelope(frV, eps)[0]
            ha, va = E.envelope(frHa, eps)[0], E.envelope(frVa, eps)[0]
            if h and v:
                rat.append(v / h)
            if ha and va:
                rat_a.append(va / ha)
            per.append((eps, h, v, (v / h) if h and v else None))
        out[en] = dict(S_eq=E.geomean(rat), worst=max(rat) if rat else None, n=len(rat), S_acc=E.geomean(rat_a),
                       n_acc=len(rat_a), per=per)
    return out


def herm_ref(st, nw):
    h = st[st.arm == "herm_lock6"].set_index("N")
    hn = nw[(nw.arm == "herm_lock6") & (nw.variant == "herm")].set_index("N")
    ref = h.copy()
    for N, r in hn.iterrows():
        ref.loc[N, ["C", "e_rl2", "e_sn", "ok", "clean", "passes", "steps", "source"]] = [
            r.C, r.e_rl2, r.e_sn, r.ok, r.clean, r.passes, r.steps, "eq job"]
    return ref.reset_index(), h.reset_index(), hn.reset_index()


def fill(var, ref):
    """the variant's runs + HERM at the rungs the variant did not run"""
    have = set(var.N)
    return pd.concat([var, ref[~ref.N.isin(have)]], ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eq-runs", required=True)
    ap.add_argument("--j5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    st, nw = stored(a.j5), new(a.eq_runs)
    ref, hst, hnew = herm_ref(st, nw)
    clean = set(ref[ref.clean & ref.ok].N)
    # C4 identity
    rows = []
    for _, r in hnew.iterrows():
        s = hst[hst.N == r.N]
        if len(s):
            s = s.iloc[0]
            rows.append(dict(N=r.N, C_new=r.C, C_stored=s.C, rel_dC=(r.C - s.C) / s.C, e_rl2_new=r.e_rl2,
                             e_rl2_stored=s.e_rl2, passes_new=r.passes, passes_stored=s.passes,
                             identical=bool(r.C == s.C and r.e_rl2 == s.e_rl2 and r.passes == s.passes)))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "c4_identity.csv"), index=False)
    # T1d + C5
    for track, fname in (("T1d", "oracle_ceilings.csv"), ("C5", "anderson_baseline.csv")):
        rows = []
        for v, g in nw[(nw.track == track) & (nw.variant != "herm")].groupby("variant"):
            sc = score(fill(g, ref), ref, clean)
            for en, s in sc.items():
                base = dict(variant=v, norm=en, S_eq=s["S_eq"], worst=s["worst"], n_targets=s["n"], S_acc=s["S_acc"],
                            n_targets_acc=s["n_acc"], rungs_run=" ".join(str(n) for n in sorted(g.N)),
                            note="HERM taken at rungs not run" + (" (understates an initial-guess oracle)"
                                                                  if v.startswith("oracle_u0") else ""))
                for eps, h, x, rr in s["per"]:
                    base["ratio_%g" % eps] = rr
                rows.append(base)
            for _, r in g.iterrows():                    # per rung
                h = ref[ref.N == r.N]
                hp = (h.passes.iloc[0] / h.steps.iloc[0]) if len(h) else None
                rows.append(dict(variant=v, norm="per rung", N=r.N, ok=r.ok, C=r.C, C_HERM=h.C.iloc[0] if len(h) else None,
                                 ratio_same_dt=(r.C / h.C.iloc[0]) if len(h) else None, e_rl2=r.e_rl2,
                                 passes_per_step=r.passes / r.steps if r.steps else None, HERM_passes_per_step=hp,
                                 oracle_calls=r.calls, u0_calls=r.u0_calls, aa_passes=r.aa_pass,
                                 shadow_fail=r.shadow_fail, clean=r.clean))
        pd.DataFrame(rows).to_csv(os.path.join(a.out, fname), index=False)
    # C1: min over (N, floor) per arm
    rows = []
    c1 = nw[nw.track.isin(["C1", "C2"])]
    allH = pd.concat([ref.assign(floor="3e-10"), c1[c1.arm == "herm_lock6"].assign(
        floor=c1.variant.str.replace("floor:", "", regex=False).str.replace("herm", "3e-10", regex=False))],
        ignore_index=True)
    stM = st[st.arm == "hermes_lock6"].assign(floor="3e-10")
    allM = pd.concat([stM, c1[c1.arm == "hermes_lock6"].assign(
        floor=c1.variant.str.replace("floor:", "", regex=False).str.replace("herm", "3e-10", regex=False))],
        ignore_index=True)
    for ek, en in NORMS:
        for eps in E.TARGETS:
            row = dict(norm=en, target=eps)
            for nm, df in (("HERM", allH), ("HERMES", allM)):
                best = None
                for fl, g in df.groupby("floor"):
                    c = E.envelope(E.front(pts(g, ek)), eps)[0]
                    row["C_%s_floor_%s" % (nm, fl)] = c
                    if c and (best is None or c < best[0]):
                        best = (c, fl)
                row["C_%s_best" % nm] = best[0] if best else None
                row["best_floor_%s" % nm] = best[1] if best else None
            row["ratio_best_floors"] = (row["C_HERMES_best"] / row["C_HERM_best"]) if row["C_HERM_best"] and \
                row["C_HERMES_best"] else None
            rows.append(row)
    t = pd.DataFrame(rows)
    t["target"] = t["target"].astype(object)
    for en in ("relative l2", "scheme norm"):
        x = t[t.norm == en].ratio_best_floors.dropna().tolist()
        t.loc[len(t)] = dict(norm=en, target="S_eq (both arms at their best floor)", ratio_best_floors=E.geomean(x))
    t.to_csv(os.path.join(a.out, "tolerance_ladder.csv"), index=False)
    # C2: ladder density -- each arm's cost at each target on the sweep10 ladder vs with the job's added 3e-10 rungs
    rows = []
    for nm, base, add in (("HERM", hst, ref), ("HERMES", st[st.arm == "hermes_lock6"],
                                               pd.concat([st[st.arm == "hermes_lock6"],
                                                          c1[(c1.arm == "hermes_lock6") & (c1.variant == "herm")]],
                                                         ignore_index=True))):
        for ek, en in NORMS:
            for eps in E.TARGETS:
                c0 = E.envelope(E.front(pts(base, ek)), eps)
                c1_ = E.envelope(E.front(pts(add, ek)), eps)
                ch = (c1_[0] / c0[0] - 1.0) if c0[0] and c1_[0] else None
                rows.append(dict(arm=nm, norm=en, target=eps, C_sweep10_ladder=c0[0], set_by_sweep10=c0[1],
                                 C_dense_ladder=c1_[0], set_by_dense=c1_[1], rel_change=ch,
                                 needs_more_rungs=(ch is not None and abs(ch) >= 0.02),
                                 dense_rungs=" ".join(str(n) for n in sorted(set(add.N)))))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "ladder_density.csv"), index=False)
    print("written", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
