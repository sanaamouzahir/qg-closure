"""v2_scores.py -- the CPU tables of stages D and E (rulings v2 4, 5, 7) with eq_tables' scorer (eq_common.front /
envelope: lower envelope, log-log interpolation, cheapest run above the largest envelope error, empty below the smallest;
reproduces the stored S_eq exactly) against the locked HERM runs of the sweep rerun (PartII_data_J5 runs.csv, arm
herm_lock6; same predictor, same pricer).  Every number written comes from the job's v2_runs_<phase>.csv and runs.csv.
    cn      --j5 DIR [--extra CSV]  -> cn_over_cp.json: per case c_n = the case's measured net price (hermes_lock6 rows'
            net_price_used) / c_p = the median over the case's herm_lock6 runs of cost / passes (one HERM pass's price);
            --extra: rows case,net_price,c_pass for cases outside J5 (KH kappa0 0.0101: from stage A' tables)
    select  --runs v2_runs_D.csv --j5 DIR --out DIR -> selection_scores.csv (checkpoint, target, C_HERMES, C_HERM, ratio,
            passes per step per rung), the chosen checkpoint (min S_eq in the scheme norm... both norms reported; rule:
            S_eq relative l2 decides, S_acc tie-break) subject to passes per step <= 1.02 x HERM on every rung >= 260
            AND P_acc > 0 (v2_pacc, matched accepted steps) on N 184 / 260 + the HERMES envelope rungs (Sanaa 23 Nov;
            an equal-error win with P_acc <= 0 is flagged "error accident", never chosen); every candidate also scored
            against Anderson depth 1 / 2 (dense ladder), both norms;
            FROZEN.json (net dir + weights sha) -- the only key that unseals stage E
    test    --runs v2_runs_E.csv --j5 DIR [--herm-extra CSV] --out DIR -> test_equal_error.csv, passes_per_rung.csv,
            test_criteria.json (geomean <= 0.90, worst <= 1.02, HERMES full-step rejects at rungs where HERM rejects none)"""
import argparse
import hashlib
import json
import math
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EQ = os.path.join(os.path.dirname(HERE), "eqerr_20261122")
sys.path.insert(0, EQ)
import eq_common as E  # noqa: E402
import eq_tables as ET  # noqa: E402

NOHARM_FROM = {"TGV": 260, "KH": 320}
PACC_RUNGS = (184, 260)    # Sanaa 23 Nov: P_acc > 0 required at least here, plus every rung on the HERMES envelope
NORMS = (("e_rl2", "relative l2"), ("e_sn", "scheme norm"))


def herm_runs(j5, case, extra=None):
    r = pd.read_csv(os.path.join(j5, "runs.csv"), low_memory=False)
    r = r[(r.case == case) & (r.arm == "herm_lock6")]
    num = lambda c: pd.to_numeric(r[c], errors="coerce")  # noqa: E731
    out = pd.DataFrame(dict(N=r.N.astype(int), C=num("cost"), e_rl2=num("err_rl2"), e_sn=num("err_scheme"),
                            ok=r.completed.astype(str).str.startswith("yes"),
                            clean=(num("full_acc") == num("full_att")) & (num("steps_fell_back").fillna(0) == 0),
                            passes=num("passes"), steps=num("steps"),
                            rej=num("full_att") - num("full_acc")))
    if extra is not None and os.path.isfile(extra):
        x = pd.read_csv(extra)
        x = x[x.case == case]
        out = pd.concat([out, x[out.columns]], ignore_index=True)
    return out


def v2_runs(p, phase_tag=None):
    r = pd.read_csv(p)
    num = lambda c: pd.to_numeric(r.get(c), errors="coerce")  # noqa: E731
    return pd.DataFrame(dict(tag=r.tag, net=r.net, sha=r.net_sha256, case=r.case, N=r.N.astype(int), C=num("C"),
                             e_rl2=num("err_rel_l2"), e_sn=num("err_scheme_norm"), ok=r.ok.astype(str) == "True",
                             clean=(num("full_rejected_rate").fillna(0) + num("full_rejected_exit_rule").fillna(0) == 0)
                             & (num("steps_fell_back").fillna(0) == 0),
                             passes=num("passes_total"), steps=num("counted_steps"), calls=num("v2_net_calls"),
                             rej=num("full_rejected_rate").fillna(0) + num("full_rejected_exit_rule").fillna(0),
                             P_acc=num("P_acc") if "P_acc" in r else float("nan"),
                             n_both=num("n_steps_both_accept") if "n_steps_both_accept" in r else float("nan")))


def envelope_rungs(var, ek="e_rl2"):
    """the rungs whose runs SET the HERMES lower envelope at the scored targets (eq_common.envelope's (p, q, w): p always,
    q when its log-log weight is > 0)"""
    fr = E.front(ET.pts(var, ek))
    out = set()
    for eps in E.TARGETS:
        _, _, pqw = E.envelope(fr, eps)
        if pqw:
            p, q, w = pqw
            out.add(int(p["N"]))
            if q is not None and w > 0:
                out.add(int(q["N"]))
    return out


def pacc_gate(g, rungs=PACC_RUNGS):
    """Sanaa 23 Nov (selection rule): passes saved net of the net price on matched accepted steps (v2_pacc P_acc) must be
    > 0 on rungs {184, 260} + the HERMES envelope rungs.  A missing P_acc on a required rung fails (never assumed)."""
    req = sorted(set(int(x) for x in rungs) | envelope_rungs(g))
    by = {int(r.N): (None if pd.isna(r.P_acc) else float(r.P_acc)) for _, r in g.iterrows()}
    missing = [N for N in req if by.get(N) is None]
    nonpos = [N for N in req if by.get(N) is not None and by[N] <= 0.0]
    return dict(pacc_rungs=req, P_acc_by_rung={N: by.get(N) for N in req}, pacc_missing=missing, pacc_nonpos=nonpos,
                pacc_ok=(not missing and not nonpos))


def cn(a):
    r = pd.read_csv(os.path.join(a.j5, "runs.csv"), low_memory=False)
    out = {}
    for case, g in r.groupby("case"):
        h = g[g.arm == "herm_lock6"]
        cpp = (pd.to_numeric(h.cost, errors="coerce") / pd.to_numeric(h.passes, errors="coerce")).dropna()
        nps = pd.to_numeric(g[g.arm == "hermes_lock6"].net_price_used, errors="coerce").dropna().unique()
        if len(cpp) and len(nps):
            import statistics
            cn_ = float(statistics.median(nps))
            out[case] = dict(c_net=cn_, c_pass=float(cpp.median()), cn_over_cp=cn_ / float(cpp.median()),
                             n_herm_runs=int(len(cpp)), net_price_spread=[float(min(nps)), float(max(nps))],
                             source="J5 runs.csv: median hermes_lock6 net_price_used / median herm_lock6 cost/passes"
                                    + ("" if max(nps) - min(nps) <= 1e-9 * max(nps) else " (net price varies across runs)"))
    if a.extra and os.path.isfile(a.extra):
        for _, x in pd.read_csv(a.extra).iterrows():
            out[x.case] = dict(c_net=float(x.net_price), c_pass=float(x.c_pass),
                               cn_over_cp=float(x.net_price) / float(x.c_pass), source="extra: " + a.extra)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "cn_over_cp.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def pps(df):
    return {int(r.N): (r.passes / r.steps if r.steps else None) for _, r in df.iterrows() if r.ok}


def score_tab(var, herm, case, label):
    clean = set(herm[herm.clean & herm.ok].N)
    sc = ET.score(var, herm, clean)
    rows = []
    for en, s in sc.items():
        for eps, h, v, rr in s["per"]:
            rows.append(dict(checkpoint=label, case=case, norm=en, target=eps, C_HERMES=v, C_HERM=h, ratio=rr))
        rows.append(dict(checkpoint=label, case=case, norm=en, target="S_eq", ratio=s["S_eq"]))
        rows.append(dict(checkpoint=label, case=case, norm=en, target="worst", ratio=s["worst"]))
        rows.append(dict(checkpoint=label, case=case, norm=en, target="S_acc", ratio=s["S_acc"]))
    hp, vp = pps(herm), pps(var)
    for N in sorted(set(vp)):
        rows.append(dict(checkpoint=label, case=case, norm="passes per step", target=N, C_HERMES=vp.get(N),
                         C_HERM=hp.get(N), ratio=(vp[N] / hp[N]) if hp.get(N) and vp.get(N) else None))
    return sc, rows, hp, vp


def dense_herm(a, case):
    """the DENSE-ladder HERM reference (eq lane, 22 Nov: C2 moved HERM ~5 % and HERMES ~16 % at 1e-9): eq_tables.herm_ref
    = the stored sweep10 lock runs replaced / extended by the eq job's own HERM lock6 reruns (eq_runs.csv, the C2 dense
    rungs), the scorer's own merge; refused without --eq-runs (the sparse sweep10 ladder alone is not a reference)"""
    if not a.eq_runs or not os.path.isfile(a.eq_runs):
        raise SystemExit("REFUSED: the HERM reference must be the dense ladder: give --eq-runs (eq job report/eq_runs.csv)")
    if case != ET.CASE:
        raise SystemExit("REFUSED: the dense HERM ladder exists for %s only (got %s)" % (ET.CASE, case))
    ref, _, hnew = ET.herm_ref(ET.stored(a.j5), ET.new(a.eq_runs))
    num = lambda c: pd.to_numeric(ref[c], errors="coerce")      # noqa: E731
    out = pd.DataFrame(dict(N=ref.N.astype(int), C=num("C"), e_rl2=num("e_rl2"), e_sn=num("e_sn"),
                            ok=ref.ok.astype(bool), clean=ref.clean.astype(bool), passes=num("passes"),
                            steps=num("steps"), rej=0.0))
    return out, sorted(int(x) for x in hnew.N)


def anderson_refs(a):
    """main D26: the net-free bar -- Anderson depth 1 / 2 (eq job C5 rows, eq_runs.csv), each filled with the dense HERM
    reference at the rungs it did not run (eq_tables.fill: the anderson_baseline.csv rule); {depth: DataFrame}"""
    ref, _, _ = ET.herm_ref(ET.stored(a.j5), ET.new(a.eq_runs))
    nw = ET.new(a.eq_runs)
    out = {}
    for v in ("aa:1", "aa:2"):
        g = nw[(nw.track == "C5") & (nw.variant == v)]
        if len(g):
            out[v] = ET.fill(g, ref).assign(rej=0.0)
    return out, ref


def select(a):
    runs = v2_runs(a.runs)
    case = runs.case.iloc[0]
    herm, dense_rungs = dense_herm(a, case)
    AA, _ = anderson_refs(a)
    flow = "KH" if case.startswith("KH") else "TGV"
    allrows, cand = [], []
    for tag, g in runs.groupby("tag"):
        sc, rows, hp, vp = score_tab(g, herm, case, tag)
        allrows += [dict(r, reference="HERM lock6 (dense)") for r in rows]
        viol = [N for N in vp if N >= NOHARM_FROM[flow] and hp.get(N) and vp[N] is not None and vp[N] > 1.02 * hp[N]]
        s = sc["relative l2"]
        vs_aa, vs_aa_full = {}, {}
        for v, adf in AA.items():                        # main D26: HERMES against Anderson depth 1 / 2 as well
            sa, rows_a, _, _ = score_tab(g, adf, case, tag + " vs " + v)
            allrows += [dict(r, reference=v) for r in rows_a if r["norm"] != "passes per step"]
            vs_aa[v] = sa["relative l2"]["S_eq"]
            vs_aa_full[v] = {en: dict(S_eq=x["S_eq"], S_acc=x["S_acc"], worst=x["worst"]) for en, x in sa.items()}
        pg = pacc_gate(g, getattr(a, "pacc_rungs", None) or PACC_RUNGS)   # Sanaa 23 Nov: P_acc > 0 as well
        for N, v in pg["P_acc_by_rung"].items():
            allrows.append(dict(checkpoint=tag, case=case, norm="P_acc (passes saved net of net price, matched accepted "
                                "steps)", target=N, ratio=v, reference="HERM lock6 (same rung)"))
        flags = []
        if s["S_eq"] is not None and s["S_eq"] < 1.0 and pg["pacc_nonpos"]:
            flags.append("error accident")               # wins equal error while saving no passes net of the net price
        if pg["pacc_missing"]:
            flags.append("P_acc missing")
        cand.append(dict(tag=tag, net=g.net.iloc[0], sha=g.sha.iloc[0], S_eq=s["S_eq"], S_acc=s["S_acc"],
                         worst=s["worst"], S_eq_scheme=sc["scheme norm"]["S_eq"], noharm_violations=viol,
                         admissible=(not viol and s["S_eq"] is not None and pg["pacc_ok"]),
                         S_eq_vs_aa1=vs_aa.get("aa:1"), S_eq_vs_aa2=vs_aa.get("aa:2"),
                         vs_anderson=vs_aa_full, anderson_available=sorted(AA),
                         beats_anderson=all(x is not None and x < 1.0 for x in vs_aa.values()) if vs_aa else None,
                         flags=flags, **pg))
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(allrows).to_csv(os.path.join(a.out, "selection_scores.csv"), index=False)
    ok = sorted([c for c in cand if c["admissible"]], key=lambda c: (c["S_eq"], c["S_acc"] if c["S_acc"] else math.inf))
    res = dict(candidates=cand, chosen=ok[0] if ok else None, herm_reference="dense: stored sweep10 + eq job reruns at N "
               + " ".join(str(x) for x in dense_rungs),
               rule="min S_eq (relative l2, rulings v2 4), tie-break S_acc; passes per step <= 1.02 HERM on rungs >= %d; "
                    "P_acc > 0 on N %s + the HERMES envelope rungs (Sanaa 23 Nov; equal-error win with P_acc <= 0 = "
                    "'error accident', not selected)" % (NOHARM_FROM[flow], "/".join(str(x) for x in
                                                         (getattr(a, "pacc_rungs", None) or PACC_RUNGS))),
               error_accidents=[c["tag"] for c in cand if "error accident" in c["flags"]])
    with open(os.path.join(a.out, "selection.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    if ok and a.freeze:
        net = ok[0]["net"]
        sha = hashlib.sha256(open(os.path.join(a.freeze_root or "", net, "weights.pkl") if a.freeze_root else
                                  os.path.join(net, "weights.pkl"), "rb").read()).hexdigest() if a.freeze_check else \
            ok[0]["sha"]
        with open(os.path.join(a.out, "FROZEN.json"), "w") as fh:
            json.dump(dict(net=net, weights_sha256=sha, chosen=ok[0], frozen_by="v2_scores select"), fh, indent=1,
                      default=str)
    return res


def test(a):
    runs = v2_runs(a.runs)
    rows, prow, crit = [], [], {}
    for case, g in runs.groupby("case"):
        herm = herm_runs(a.j5, case, a.herm_extra)
        if herm.empty:
            crit[case] = dict(note="no HERM reference rows for this case")
            continue
        sc, r, hp, vp = score_tab(g, herm, case, "frozen")
        rows += [x for x in r if x["norm"] != "passes per step"]
        for _, x in g.iterrows():
            h = herm[herm.N == x.N]
            prow.append(dict(case=case, N=x.N, HERM_passes_per_step=hp.get(int(x.N)),
                             HERMES_passes_per_step=vp.get(int(x.N)),
                             net_calls_per_step=(x.calls / x.steps) if x.steps else None,
                             rejects_HERMES=x.rej, rejects_HERM=(h.rej.iloc[0] if len(h) else None),
                             P_acc=(None if pd.isna(x.P_acc) else float(x.P_acc)),
                             n_steps_both_accept=(None if pd.isna(x.n_both) else int(x.n_both))))
        s = sc["relative l2"]
        bad = [int(x.N) for _, x in g.iterrows() if x.rej and len(herm[herm.N == x.N]) and
               float(herm[herm.N == x.N].rej.iloc[0]) == 0]
        crit[case] = dict(S_eq=s["S_eq"], worst=s["worst"], S_acc=s["S_acc"], rungs_HERMES_rejects_HERM_none=bad)
        crit[case]["P_acc_by_rung"] = {int(x.N): (None if pd.isna(x.P_acc) else float(x.P_acc)) for _, x in g.iterrows()}
        crit[case]["vs_anderson"] = "no dense Anderson ladder for this case (eq job C5 rows exist for %s only)" % ET.CASE
        if getattr(a, "eq_runs", None) and os.path.isfile(a.eq_runs) and case == ET.CASE:
            AA, _ = anderson_refs(a)                    # Sanaa 23 Nov: every result against Anderson 1 / 2 as well
            crit[case]["vs_anderson"] = {}
            for v, adf in AA.items():
                sa, ra, _, _ = score_tab(g, adf, case, "frozen vs " + v)
                rows += [dict(x, reference=v) for x in ra if x["norm"] != "passes per step"]
                crit[case]["vs_anderson"][v] = {en: dict(S_eq=x["S_eq"], S_acc=x["S_acc"], worst=x["worst"])
                                                for en, x in sa.items()}
    gm = E.geomean([c.get("S_eq") for c in crit.values()])
    worst = max([c["worst"] for c in crit.values() if c.get("worst") is not None] or [None]) if crit else None
    out = dict(per_case=crit, geomean_over_cases=gm, worst=worst,
               pass_geomean=(gm is not None and gm <= 0.90), pass_worst=(worst is not None and worst <= 1.02),
               pass_rejects=all(not c.get("rungs_HERMES_rejects_HERM_none") for c in crit.values()),
               note="rejects compared per rung (HERMES full-step rejects at rungs where HERM rejects none); the per-step "
                    "comparison needs both runs' steps tables")
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "test_equal_error.csv"), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(a.out, "passes_per_rung.csv"), index=False)
    with open(os.path.join(a.out, "test_criteria.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("cn", "select", "test"))
    ap.add_argument("--j5", required=True)
    ap.add_argument("--runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra")
    ap.add_argument("--herm-extra")
    ap.add_argument("--eq-runs", help="the eq job's report/eq_runs.csv (dense HERM ladder; required by select)")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--freeze-check", action="store_true")
    ap.add_argument("--freeze-root")
    ap.add_argument("--pacc-rungs", type=lambda t: [int(x) for x in t.split(",")], default=list(PACC_RUNGS),
                    help="rungs where P_acc > 0 is required (plus the HERMES envelope rungs); default 184,260")
    a = ap.parse_args(argv)
    r = {"cn": cn, "select": select, "test": test}[a.cmd](a)
    print(json.dumps(r, indent=1, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
