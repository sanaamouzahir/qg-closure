"""t1_records.py -- tracks T1a, T1b, T1c and T5 of HERMES_autonomous_equal_error_spec_20261122.md on STORED records (CPU).

Source: Downloads/PartII_data_J5_20261120 (schema conversion of the delivered lock runs; README there): runs.csv, steps_<arm>,
passes_<arm>.  Arms used: herm_lock6 (locked HERM, quintic, exit rule, the v2 twin) and hermes_lock6 (= herm_lock6 + the
round-5 champion net, sha 6ae0b75c, gate k >= 2 and min(1, q) > 0.2: the CURRENT net, not the v2 gate).
TEST cases (TGV kappa0 0.317, 0.4; KH 0.0101) are SEALED: they are written to separate *_TEST_sealed.csv files and
never enter a table that ranks levers (DECISIONS D3).

Outputs (--out):
  split_equal_error.csv        T1a: per case, norm, target: C_HERMES - C_HERM split into accepted-attempt passes, rejected
                               attempts, fallback pieces, net calls, other; plus the share of the same-dt gain that comes
                               from steps HERM rejects.  Also S_eq, S_acc, T5 split per case (scores_records.csv).
  gain_same_dt.csv             per case, N: same-dt cost difference split by HERM's step outcome
  rho_measured_vs_required.csv T1b: estimated rho of the current net per class, q bin, pass index; required rho
  e0_budget.csv                T1c: e0 / tau of the quintic predictor per case, rung (HERM lock6 full-step attempts)
  p_acc_records.csv            P_acc on the records (same step index; approximate: trajectories are not identical)
  scores_records.csv           S_eq, S_acc, S_eq without the coarse-dt route (T5) per case, norm
  t1_checks.json               consistency checks (identities, null tests)

Estimator of rho (no u* is stored): one-mode linear model.  After the net pass k (applied D_k = d_k + c_k) the error is
e_(k+1) = e - c; the next plain update d_(k+1) ~ (1 - q) e_(k+1); a plain pass would have given d_(k+1) ~ q d_k.  So
rho_hat = |d_(k+1)| / (q |d_k|) with q = q_phi of pass k (the gate secant, rate of Phi along the last applied update).
Null test: on HERM passes (no net) the same estimator must sit at 1 (reported in t1_checks.json).  Censored: a net pass
that stopped the attempt has no d_(k+1) (counted, not estimated).

    python -B t1_records.py --j5 <PartII_data_J5_20261120> --out <deliverable folder>
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eq_common as E  # noqa: E402

BENIGN = os.path.join(os.path.dirname(HERE), "nn2_inloop1", "benign_v1")
sys.path.insert(0, BENIGN)
import bn_classes as BC  # noqa: E402  (the census class rule, unchanged)

ARMS = ("herm_lock6", "hermes_lock6")
QBINS = ((0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.0), (1.0, 1e300))   # spec bins; > 0.95 split at 1
COMP = ("acc", "rej", "fb", "net", "other")


def qbin(q):
    if q is None or not math.isfinite(q):
        return "none"
    for lo, hi in QBINS:
        if lo <= q < hi:
            return "%.2f-%.2f" % (lo, hi) if hi < 10 else ">=1 (Picard not contracting)"
    return "<0.20"


def load(j5):
    runs = pd.read_csv(os.path.join(j5, "runs.csv"), low_memory=False)
    runs = runs[runs.arm.isin(ARMS)].copy()
    steps, passes = {}, {}
    for a in ARMS:
        steps[a] = pd.read_csv(os.path.join(j5, "steps_%s.csv.gz" % a), low_memory=False)
        passes[a] = pd.read_csv(os.path.join(j5, "passes_%s.csv.gz" % a), low_memory=False,
                                dtype={"reject": str, "phi_pre": str, "test": str, "stop": str})
    return runs, steps, passes


# ------------------------------------------------------------------------------------------------- per-run components
def run_components(runs, steps, passes, checks):
    """per (arm, case, N): cost split acc / rej / fb / net / other (scaled to the headline cost), passes split"""
    out = []
    for a in ARMS:
        st, ps = steps[a], passes[a]
        fbstep = st.set_index(["case", "N", "step"])["fell_back"]
        ps = ps.join(fbstep, on=["case", "N", "step"])
        ps["where"] = np.where(ps.kind == "piece", "fb", np.where(ps.fell_back == 1, "rej", "acc"))
        pc = ps.groupby(["case", "N", "where"]).size().unstack(fill_value=0)
        nc = ps[ps.net_on == 1].groupby(["case", "N", "where"]).size().unstack(fill_value=0)
        sg = st.groupby(["case", "N"])[["Cv2_step_per_solve", "Cv2_accepted_attempt", "Cv2_rejected_attempts",
                                         "Cv2_fallback_pieces", "Cv2_other", "Cv2_net", "net_calls"]].sum(min_count=1)
        for _, r in runs[runs.arm == a].iterrows():
            key = (r.case, int(r.N))
            row = dict(arm=a, case=r.case, N=int(r.N), dt=r["dt"], completed=str(r.completed).startswith("yes"),
                       cost=E.fnum(r.cost), err_scheme=E.fnum(r.err_scheme), err_rl2=E.fnum(r.err_rl2),
                       passes=E.fnum(r.passes), steps=int(r.steps), net_calls=E.fnum(r.net_calls) or 0.0,
                       net_price=E.fnum(r.net_price_used), full_acc=E.fnum(r.full_acc), full_att=E.fnum(r.full_att),
                       steps_fell_back=E.fnum(r.steps_fell_back), lower_bound=str(r.cost_is_lower_bound) in ("1", "1.0", "True"))
            for w in ("acc", "rej", "fb"):
                row["passes_" + w] = int(pc.loc[key, w]) if (key in pc.index and w in pc.columns) else 0
                row["netcalls_" + w] = int(nc.loc[key, w]) if (key in nc.index and w in nc.columns) else 0
            if key in sg.index and row["completed"] and pd.notna(sg.loc[key, "Cv2_step_per_solve"]):
                s = sg.loc[key]
                tot = float(s.Cv2_step_per_solve)
                ncall = float(s.net_calls)
                price = float(s.Cv2_net) / ncall if ncall > 0 else 0.0
                comp = dict(net=float(s.Cv2_net),
                            acc=float(s.Cv2_accepted_attempt) - price * row["netcalls_acc"],
                            rej=float(s.Cv2_rejected_attempts) - price * row["netcalls_rej"],
                            fb=float(s.Cv2_fallback_pieces) - price * row["netcalls_fb"],
                            other=float(s.Cv2_other))
                # identity: the parts add up to the per-solve total; the net allocation adds up to the net cost
                checks["comp_sum_max_rel"] = max(checks.get("comp_sum_max_rel", 0.0),
                                                 abs(sum(comp.values()) - tot) / tot)
                checks["netcalls_alloc_mismatch"] = checks.get("netcalls_alloc_mismatch", 0) + int(
                    abs(row["netcalls_acc"] + row["netcalls_rej"] + row["netcalls_fb"] - ncall) > 0.5)
                scale = row["cost"] / tot if row["cost"] else float("nan")      # TGC_64: headline = mean-count rcs
                row["scale_headline_over_persolve"] = scale
                for k in COMP:
                    row["C_" + k] = comp[k] * scale
            out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------- envelopes
def pts_of(rc, arm, case, ek, keep=None):
    sub = rc[(rc.arm == arm) & (rc.case == case) & rc.completed]
    pts = []
    for _, r in sub.iterrows():
        if keep is not None and int(r.N) not in keep:
            continue
        p = dict(e=r[ek], c=r.cost, N=int(r.N), lb=bool(r.lower_bound))
        for k in COMP:
            p["C_" + k] = r.get("C_" + k)
        pts.append(p)
    return pts


def env_split(fr, eps):
    c, how, pqw = E.envelope(fr, eps)
    if c is None:
        return None
    p, q, w = pqw
    comp = {}
    for k in COMP:
        sp = (p["C_" + k] / p["c"]) if p.get("C_" + k) is not None and pd.notna(p.get("C_" + k)) else float("nan")
        sq = ((q["C_" + k] / q["c"]) if q is not None and pd.notna(q.get("C_" + k)) else sp)
        comp[k] = c * ((1 - w) * sp + w * sq)
    return dict(C=c, how=how, N_p=p["N"], N_q=(q["N"] if q else None), w=w, lb=p["lb"] or bool(q and q["lb"]), **comp)


def herm_clean_rungs(rc, case):
    """rungs where HERM rejects no full step and uses no fallback (S_acc population)"""
    h = rc[(rc.arm == "herm_lock6") & (rc.case == case) & rc.completed]
    return set(int(r.N) for _, r in h.iterrows() if r.full_acc == r.full_att and (r.steps_fell_back or 0) == 0)


def gain_same_dt(steps, rc):
    """per case, N: sum over aligned steps of (C_HERM - C_HERMES) split by HERM's step outcome"""
    h, m = steps["herm_lock6"], steps["hermes_lock6"]
    j = h.merge(m, on=["case", "N", "step"], suffixes=("_H", "_M"))
    j["herm_rejected"] = (j.fell_back_H == 1) | (j.n_attempts_H > 1)
    j["gain"] = j.Cv2_step_per_solve_H - j.Cv2_step_per_solve_M
    rows = []
    for (case, N), g in j.groupby(["case", "N"]):
        if g.gain.isna().all():
            continue
        tot = g.gain.sum()
        gr = g[g.herm_rejected].gain.sum()
        rows.append(dict(case=case, split=E.split_of(case), N=int(N), steps_aligned=len(g),
                         steps_herm_rejected=int(g.herm_rejected.sum()), gain_total=tot, gain_from_herm_rejected=gr,
                         gain_from_herm_accepted=tot - gr,
                         note="per-solve step costs (Cv2_step_per_solve); positive gain = HERMES cheaper"))
    return pd.DataFrame(rows)


def t1a_t5(rc, steps, out, checks):
    gs = gain_same_dt(steps, rc)
    gi = {(r.case, r.N): r for _, r in gs.iterrows()}
    rows, scores = [], []
    for case in sorted(rc.case.unique()):
        clean = herm_clean_rungs(rc, case)
        for ek, en in E.NORMS:
            frH = E.front(pts_of(rc, "herm_lock6", case, ek))
            frM = E.front(pts_of(rc, "hermes_lock6", case, ek))
            frHa = E.front(pts_of(rc, "herm_lock6", case, ek, keep=clean))
            frMa = E.front(pts_of(rc, "hermes_lock6", case, ek, keep=clean))
            ratios, ratios_acc, ratios_no5 = [], [], []
            for eps in E.TARGETS:
                H, M = env_split(frH, eps), env_split(frM, eps)
                Ha, Ma = env_split(frHa, eps), env_split(frMa, eps)
                row = dict(case=case, flow=E.words(case), split=E.split_of(case), norm=en, target=eps)
                if H and M:
                    row.update(C_HERM=H["C"], C_HERMES=M["C"], ratio=M["C"] / H["C"], diff=M["C"] - H["C"],
                               HERM_set_by=H["how"], HERMES_set_by=M["how"],
                               lower_bound_cost_used=bool(H["lb"] or M["lb"]))
                    for k in COMP:
                        row["diff_" + k] = M[k] - H[k]
                        row["HERM_" + k] = H[k]
                        row["HERMES_" + k] = M[k]
                    ratios.append(M["C"] / H["C"])
                    # share of the same-dt gain that comes from steps HERM rejects, at HERMES's envelope rung(s)
                    num = den = 0.0
                    for N, wt in ((M["N_p"], 1 - M["w"]), (M["N_q"], M["w"])):
                        if N is None or wt == 0:
                            continue
                        g = gi.get((case, N))
                        if g is not None:
                            num += wt * g.gain_from_herm_rejected
                            den += wt * g.gain_total
                    row["same_dt_gain_at_HERMES_rungs"] = den
                    row["same_dt_gain_from_HERM_rejected_steps"] = num
                    row["share_gain_from_HERM_rejected"] = (num / den) if den > 0 else None
                    # T5: HERMES restricted to rungs no coarser than HERM's envelope rungs for this target
                    nmin = min(x for x in (H["N_p"], H["N_q"]) if x is not None)
                    fr5 = E.front([p for p in pts_of(rc, "hermes_lock6", case, ek) if p["N"] >= nmin])
                    M5 = env_split(fr5, eps)
                    row["C_HERMES_no_coarse_route"] = M5["C"] if M5 else None
                    row["ratio_no_coarse_route"] = (M5["C"] / H["C"]) if M5 else None
                    if M5:
                        ratios_no5.append(M5["C"] / H["C"])
                else:
                    row.update(note="target not reached by %s" % ("HERM" if not H else "HERMES"))
                if Ha and Ma:
                    row.update(C_HERM_acc=Ha["C"], C_HERMES_acc=Ma["C"], ratio_acc=Ma["C"] / Ha["C"])
                    ratios_acc.append(Ma["C"] / Ha["C"])
                rows.append(row)
            scores.append(dict(case=case, flow=E.words(case), split=E.split_of(case), norm=en,
                               S_eq=E.geomean(ratios), worst=max(ratios) if ratios else None, n_targets=len(ratios),
                               S_acc=E.geomean(ratios_acc), n_targets_acc=len(ratios_acc),
                               S_eq_no_coarse_route=E.geomean(ratios_no5),
                               T5_factor=(E.geomean(ratios) / E.geomean(ratios_no5)) if ratios and ratios_no5 and
                               len(ratios) == len(ratios_no5) else None,
                               S_acc_rungs=" ".join(str(n) for n in sorted(clean))))
    df = pd.DataFrame(rows)
    # identity: components add to the envelope cost
    for arm in ("HERM", "HERMES"):
        cols = [arm + "_" + k for k in COMP]
        sub = df.dropna(subset=["C_" + arm] + cols)
        if len(sub):
            checks["envelope_comp_sum_max_rel_" + arm] = float(
                (abs(sub[cols].sum(axis=1) - sub["C_" + arm]) / sub["C_" + arm]).max())
    write_split(df, os.path.join(out, "split_equal_error"))
    write_split(gs, os.path.join(out, "gain_same_dt"))
    write_split(pd.DataFrame(scores), os.path.join(out, "scores_records"))
    return df, pd.DataFrame(scores)


def write_split(df, stem):
    """TEST rows go to a separate sealed file"""
    if "split" in df.columns:
        t = df[df.split == "TEST"]
        df[df.split != "TEST"].to_csv(stem + ".csv", index=False)
        if len(t):
            t.to_csv(stem + "_TEST_sealed.csv", index=False)
    else:
        df.to_csv(stem + ".csv", index=False)


# ------------------------------------------------------------------------------------------------- classes (twin)
def herm_classes(passes, cc):
    """class of each HERM lock6 step (its full-step attempt), the census rule (bn_classes.classify, alt17 reading) plus
    ruling 17's provisional budget-exit split: pass_budget exit at k >= 6 with every rate <= 1.5 -> L, at k 2..5 -> E"""
    f = passes[(passes.kind == "full")].sort_values(["case", "N", "step", "k"])
    out = {}
    for (case, N, step), g in f.groupby(["case", "N", "step"], sort=False):
        rates = [None] + [E.fnum(x) for x in g.q_phi.tolist()[1:]]
        last = g.iloc[-1]
        reason = last.test if isinstance(last.test, str) else "none"
        npass = len(g)
        if reason == "pass_budget":
            tail = [r for r in rates[2:] if r is not None]
            mx = max(tail) if tail else None
            kx = int(last.k)
            if mx is not None and mx > float(cc["wild_rate"]):
                cls = "W"
            elif kx >= 6:
                cls = "L"
            else:
                cls = "E"
        else:
            cls = BC.classify(npass, reason, rates, cc)["cls"]
        out[(case, int(N), int(step))] = cls
    return out


def t1b(rc, passes, cls_map, out, checks):
    """rho_hat per net pass of hermes_lock6, null test on herm_lock6"""
    cp = {}
    for _, r in rc[(rc.arm == "herm_lock6") & rc.completed].iterrows():
        cp[(r.case, int(r.N))] = r.cost / r.passes if r.passes else None
    price = {}
    for _, r in rc[(rc.arm == "hermes_lock6")].iterrows():
        if r.net_price and math.isfinite(r.net_price):
            price[r.case] = r.net_price

    def est(ps, net_only):
        ps = ps.sort_values(["case", "N", "step", "kind", "depth", "solve", "k"]).reset_index(drop=True)
        nxt = ps.groupby(["case", "N", "step", "kind", "depth", "solve"]).d.shift(-1)
        ps["d_next"] = nxt
        ps["q_next"] = ps.groupby(["case", "N", "step", "kind", "depth", "solve"]).q_phi.shift(-1)
        sel = ps[(ps.net_on == 1)] if net_only else ps[(ps.k >= 2)]
        sel = sel.copy()
        sel["censored"] = sel.d_next.isna()
        sel["rho_hat"] = sel.d_next / (sel.q_phi * sel.d)
        sel["rho_hat_qnext"] = sel.d_next / (sel.q_next * sel.d)
        return sel

    H = est(passes["herm_lock6"][passes["herm_lock6"].kind == "full"], net_only=False)
    hv = H[~H.censored & (H.q_phi > 0.2) & (H.q_phi < 0.95)].rho_hat
    checks["null_rho_hat_HERM_median"] = float(hv.median())
    checks["null_rho_hat_HERM_p10_p90"] = [float(hv.quantile(0.1)), float(hv.quantile(0.9))]
    checks["null_rho_hat_HERM_n"] = int(len(hv))
    M = est(passes["hermes_lock6"], net_only=True)
    M["split"] = M.case.map(E.split_of)
    M["cls"] = [cls_map.get((c, int(n), int(s)), "?") if kd == "full" else "piece"
                for c, n, s, kd in zip(M.case, M.N, M.step, M.kind)]
    M["qbin"] = M.q_phi.map(qbin)
    M["kbin"] = M.k.clip(upper=8).map(lambda k: "k>=8" if k >= 8 else "k=%d" % k)
    M["cn_cp"] = [price.get(c, np.nan) / cp.get((c, int(n)), np.nan) if cp.get((c, int(n))) else np.nan
                  for c, n in zip(M.case, M.N)]
    M["saved"] = [E.passes_saved(r, q, x) if (pd.notna(r) and pd.notna(x)) else np.nan
                  for r, q, x in zip(M.rho_hat, M.q_phi, M.cn_cp)]
    checks["rho_hat_net_censored_share"] = float(M.censored.mean())
    rows = []
    for (sp, cl, qb, kb), g in M[M.split != "TEST"].groupby(["split", "cls", "qbin", "kbin"]):
        u = g[~g.censored]
        qmed = float(g.q_phi.median()) if len(g) else None
        x = float(g.cn_cp.median()) if g.cn_cp.notna().any() else None
        row = dict(split=sp, cls=cl, q_bin=qb, k_bin=kb, net_calls=len(g), censored=int(g.censored.sum()),
                   rho_hat_median=float(u.rho_hat.median()) if len(u) else None,
                   rho_hat_p25=float(u.rho_hat.quantile(.25)) if len(u) else None,
                   rho_hat_p75=float(u.rho_hat.quantile(.75)) if len(u) else None,
                   rho_hat_qnext_median=float(u.rho_hat_qnext.median()) if len(u) else None,
                   q_median=qmed, cn_over_cp_median=x,
                   passes_saved_per_call_mean=float(u.saved.mean()) if u.saved.notna().any() else None,
                   passes_saved_per_call_median=float(u.saved.median()) if u.saved.notna().any() else None)
        if qmed is not None and 0 < qmed < 1 and x is not None:
            row.update(rho_req_break_even=E.required_rho(qmed, x, 0), rho_req_save1=E.required_rho(qmed, x, 1),
                       rho_req_save2=E.required_rho(qmed, x, 2))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "rho_measured_vs_required.csv"), index=False)
    # the spec's table (c_n/c_p -> 0) for reference, plus per-case c_n / c_p
    ref = [dict(q=q, rho_break_even=q, rho_save1=q ** 2, rho_save2=q ** 3)
           for q in (0.2, 0.3, 0.5, 0.7, 0.9, 0.97)]
    pd.DataFrame(ref).to_csv(os.path.join(out, "rho_required_reference.csv"), index=False)
    cc = M.groupby("case").cn_cp.median().reset_index().rename(columns={"cn_cp": "cn_over_cp_median"})
    cc.to_csv(os.path.join(out, "cn_over_cp_by_case.csv"), index=False)
    return df, M


def t1c(rc, passes, out, checks):
    """e0 / tau of the quintic predictor on HERM lock6 full-step attempts that were ACCEPTED (one-mode estimate)"""
    f = passes["herm_lock6"][passes["herm_lock6"].kind == "full"].sort_values(["case", "N", "step", "k"])
    rows = []
    for (case, N, step), g in f.groupby(["case", "N", "step"], sort=False):
        last = g.iloc[-1]
        if not isinstance(last.stop, str):
            continue                                   # rejected attempts: no converged u*, excluded
        d = g.d.to_numpy()
        qs = g.q_phi.to_numpy()[2:]
        qs = qs[np.isfinite(qs) & (qs > 0)]
        q = float(np.median(qs)) if len(qs) else np.nan
        tau = max(float(last.floor_thr), float(last.theta_thr) / float(last.F_q)) if pd.notna(last.F_q) else float(
            last.floor_thr)
        e0_onemode = d[0] / (1 - q) if (np.isfinite(q) and q < 1) else np.nan
        e0_sum = float(d.sum()) + (float(d[-1]) * q / (1 - q) if np.isfinite(q) and q < 1 else 0.0)
        rows.append(dict(case=case, N=int(N), step=int(step), npass=len(g), q=q, tau=tau, d0=float(d[0]),
                         e0_onemode=e0_onemode, e0_sum=e0_sum, stop=last.stop))
    s = pd.DataFrame(rows)
    s["ratio"] = s.e0_onemode / s.tau
    s["passes_explained"] = np.log(s.ratio) / np.log(1 / s.q)
    agg = []
    for (case, N), g in s.groupby(["case", "N"]):
        g2 = g[np.isfinite(g.ratio) & (g.q > 0) & (g.q < 1)]
        if not len(g2):
            continue
        row = dict(case=case, flow=E.words(case), split=E.split_of(case), N=int(N), accepted_attempts=len(g),
                   e0_over_tau_median=float(g2.ratio.median()), e0_over_tau_p10=float(g2.ratio.quantile(.1)),
                   e0_over_tau_p90=float(g2.ratio.quantile(.9)),
                   e0sum_over_tau_median=float((g2.e0_sum / g2.tau).median()),
                   q_median=float(g2.q.median()), passes_actual_median=float(g2.npass.median()),
                   passes_actual_mean=float(g2.npass.mean()),
                   passes_explained_median=float(g2.passes_explained.median()),
                   f_for_one_pass_median=float((1 / g2.q).median()))
        for fct in (2, 4, 10):
            row["passes_saved_f%d_mean" % fct] = float((math.log(fct) / np.log(1 / g2.q)).mean())
        row["stops_floor_share"] = float((g.stop == "floor").mean())
        agg.append(row)
    df = pd.DataFrame(agg)
    write_split(df, os.path.join(out, "e0_budget"))
    sub = df[df.split != "TEST"]
    checks["e0_passes_explained_vs_actual_median_diff"] = float(
        (sub.passes_explained_median - sub.passes_actual_median).median())
    return df


def p_acc(rc, steps, out):
    """P_acc on records: steps both arms accept on the first full attempt at the same (case, N, step index)"""
    cp = {(r.case, int(r.N)): r.cost / r.passes for _, r in rc[(rc.arm == "herm_lock6") & rc.completed].iterrows()
          if r.passes}
    price = {(r.case, int(r.N)): r.net_price for _, r in rc[rc.arm == "hermes_lock6"].iterrows()}
    h, m = steps["herm_lock6"], steps["hermes_lock6"]
    j = h.merge(m, on=["case", "N", "step"], suffixes=("_H", "_M"))
    j = j[(j.fell_back_H == 0) & (j.fell_back_M == 0) & (j.n_attempts_H == 1) & (j.n_attempts_M == 1)]
    rows = []
    for (case, N), g in j.groupby(["case", "N"]):
        x = (price.get((case, int(N))) or 0.0) / cp[(case, int(N))] if cp.get((case, int(N))) else np.nan
        v = g.passes_total_H - g.passes_total_M - g.net_calls_M * x
        rows.append(dict(case=case, split=E.split_of(case), N=int(N), steps_both_accept=len(g), cn_over_cp=x,
                         P_acc=float(v.mean()), passes_HERM_mean=float(g.passes_total_H.mean()),
                         passes_HERMES_mean=float(g.passes_total_M.mean()), net_calls_mean=float(g.net_calls_M.mean()),
                         share_steps_net_fired=float((g.net_calls_M > 0).mean()),
                         note="approximate: same step index, the two trajectories are not bit-identical"))
    df = pd.DataFrame(rows)
    write_split(df, os.path.join(out, "p_acc_records"))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--j5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(BENIGN, "bn_config_v2.json"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(a.config))
    cc = dict(cfg["classes"])
    cc.update(cfg["classes_alt17"]) if isinstance(cfg.get("classes_alt17"), dict) else None
    checks = {"classes_used": {k: cc[k] for k in ("reject_pass_is", "wild_includes_reject_pass", "L_min_reject_pass",
                                                  "F_max_passes", "M_max_passes", "wild_rate")}}
    runs, steps, passes = load(a.j5)
    rc = run_components(runs, steps, passes, checks)
    rc.to_csv(os.path.join(a.out, "run_components.csv"), index=False)
    t1a_t5(rc, steps, a.out, checks)
    cls_map = herm_classes(passes["herm_lock6"], cc)
    checks["class_counts_herm_lock6_nonTEST"] = pd.Series(
        [v for (c, n, s), v in cls_map.items() if E.split_of(c) != "TEST"]).value_counts().to_dict()
    t1b(rc, passes, cls_map, a.out, checks)
    t1c(rc, passes, a.out, checks)
    p_acc(rc, steps, a.out)
    with open(os.path.join(a.out, "t1_checks.json"), "w") as fh:
        json.dump(checks, fh, indent=1, default=float)
    print(json.dumps(checks, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
