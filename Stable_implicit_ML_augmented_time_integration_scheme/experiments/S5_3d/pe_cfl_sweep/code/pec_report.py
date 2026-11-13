"""pec_report.py -- the sweep's tables (no jax, no PNG; Sanaa 12 Nov: record as much as possible, as many tables as
possible).  Reads the setup records (case root), the reference records and every hfa run row of the sweep labels, the
per-step monitor series (npz on the pool, when present), and writes markdown + all-columns CSV:

  <tables>/cases_all_columns.csv, cases.md           one row per (case, kappa0 row): calibration, Pi, Peclet, h_RK3, W ...
  <tables>/rungs_all_columns.csv                      every (row, CFL target): N, dt, dt/h_RK3, start CFL / heat numbers
  <tables>/cells_all_columns.csv                      one row per (row, CFL) cell: every scalar of the run row (hfa_report
                                                      flat_run + counts) + q per pass kind, passes, rejections, fallbacks,
                                                      verdicts, CFL / heat / Pi / Pe series statistics, f-eq
  <tables>/cells_<TGV|KH>.md                          kappa0 x CFL tables per quantity (one table per quantity)
  <tables>/steps/<label>_N<N>.csv                     per step (hfa_report.step_rows: attempts, passes, pieces, halvings,
                                                      caps, q stats, f-eq per step / piece / attempt, wall, CFL)
  <tables>/passes/<label>_N<N>.csv                    per pass (attempt and piece passes: k, d, D, q_k, q_phi, reject, stop)
  <tables>/series/<label>_N<N>.csv                    per observed state (monitor): t, finite u / f, min rho, min p,
                                                      faces theta < 1, flux-limiter sum, dt, smax / min dx, kappa_max_cv,
                                                      derived acoustic CFL, heat r_cv / r_cp, Pi, cell / box Peclet
  <tables>/{attempts,passes_all,pieces,solves,stepsdetail,stepslog,rowseries}/<label>_N<N>.csv  every key of every
                                                      attempt / pass / piece / inexact solve / step the run recorded
  <tables>/SUMMARY.md                                 what ran, verdict maps, not-recorded list, rules
Verdicts (pre-registered): strict = completed, 0 rate > 1 rejections, 0 pass-cap rejections, q_map < 0.9; rate companion
= completed, rate > 1 rejections <= 0.5 % of steps, 0 pass-cap rejections, q_map < 0.9.  q_map = the median over full-step
attempts of the median over passes k >= 1 of q_phi (uncapped; the attempt's rate_tested when q_phi is absent).
    python -B pec_report.py --out OUT [--out OUT2 ...] --case-root CR --price-root PR [--tables DIR] [--final]"""
import argparse
import csv
import glob
import json
import math
import os
import statistics as st
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
for _d in (os.path.join(S5, "halves_fullT_vs_ark3", "code"), os.path.join(S5, "ark3_comparator", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

GAMMA = 5.0 / 3.0
STRICT_Q, RATE_MAX = 0.9, 0.005
NOT_RECORDED = [
    "timed repeats: each cell runs ONCE; wall = shared-GPU wall incl. JIT compile (a by-product, never a cost)",
    "comparators (RK3 / RK4 / ARK3 / ARK4): not run in this sweep (Sanaa 12 Nov: HERM + HERMES only)",
    "HERMES (in-loop net) cells: a separate later job, after the round-1 net is accepted",
    "per-pass wall time (per step and per piece: counts and f-eq yes; per-step wall from the scheme record)",
    "full fields at every step (saved: start state, reference grid every GRID_EVERY h_RK3, the last field of every run, "
    "guard dumps)"]


def fin(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def med(x):
    x = [float(v) for v in x if fin(v)]
    return st.median(x) if x else None


def pct(x, p):
    x = sorted(float(v) for v in x if fin(v))
    if not x:
        return None
    i = (len(x) - 1) * p
    lo = int(i)
    hi = min(lo + 1, len(x) - 1)
    return x[lo] + (x[hi] - x[lo]) * (i - lo)


def qstats(x, tag):
    x = [float(v) for v in x if fin(v)]
    return {"%s_n" % tag: len(x), "%s_median" % tag: med(x), "%s_p90" % tag: pct(x, 0.9),
            "%s_max" % tag: max(x) if x else None, "%s_frac_gt1" % tag: (sum(1 for v in x if v > 1) / len(x)) if x else None}


def wcsv(path, rows, cols=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list, tuple)) else v) for k, v in r.items()})
    return path


def fmt(v, p=4):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int,)):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "-"
    return "%.*g" % (p, f)


# ------------------------------------------------------------------------------------------------ pass-level numbers
def attempt_q(row):
    """per full-step attempt: the q_phi of passes k >= 1 (uncapped; rate_tested / q_D when absent); k == 1 and k >= 2
    apart; per piece: q of passes k >= 1 (the gate's q_phi when recorded)"""
    q1, q2, qmap_att, qp = [], [], [], []
    for s in row.get("steps_detail") or []:
        for at in s.get("attempts") or []:
            v = []
            for p in at.get("passes") or []:
                k = int(p.get("k") or 0)
                if k < 1:
                    continue
                q = p.get("q_phi_uncapped", p.get("q_phi"))
                if not fin(q):
                    q = p.get("rate_tested", p.get("q_D"))
                if not fin(q):
                    continue
                (q1 if k == 1 else q2).append(float(q))
                v.append(float(q))
            if v:
                qmap_att.append(st.median(v))
        for pc in s.get("pieces") or []:
            for g in pc.get("gate") or []:
                try:
                    k, q = int(g[0]), g[1]
                except (TypeError, ValueError, IndexError):
                    continue
                if k >= 1 and fin(q):
                    qp.append(float(q))
    return q1, q2, qmap_att, qp


def passes_per_step(row):
    out = []
    for s in row.get("steps_detail") or []:
        n = sum(len(at.get("passes") or []) for at in s.get("attempts") or [])
        n += sum(int(pc.get("npass", 0) or 0) for pc in s.get("pieces") or [])
        out.append(n)
    return out


def verdicts(c):
    comp = bool(c.get("completed"))
    qm = c.get("q_map")
    steps = c.get("n_steps") or 0
    rej, cap = c.get("rejections_rate_gt1") or 0, c.get("rejections_pass_cap") or 0
    strict = comp and rej == 0 and cap == 0 and fin(qm) and qm < STRICT_Q
    rate = comp and steps > 0 and rej / steps <= RATE_MAX and cap == 0 and fin(qm) and qm < STRICT_Q
    return dict(verdict_strict="HERM enough" if strict else "net needed",
                verdict_rate="HERM enough" if rate else "net needed",
                verdict_rule="strict: completed, 0 rate>1 rejections, 0 cap rejections, q_map < %g; rate: rate>1 "
                             "rejections <= %g of steps" % (STRICT_Q, RATE_MAX))


# ------------------------------------------------------------------------------------------------ monitor series
COLS = ("t", "finite_u", "finite_f", "rho_min", "p_min", "faces_theta_lt_1", "flux_limiter_sum", "dt", "acoustic_rate",
        "kappa_max_cv", "mean_rho", "mean_rho_u", "mean_rho_v", "mean_rho_w", "mean_E", "T_min", "T_max")


def series_rows(path, rec, dt_run=None):
    import numpy as np
    z = np.load(path, allow_pickle=False)
    a = z["series"]
    dx = rec["dx"]
    s2 = sum(1.0 / float(d) ** 2 for d in dx)
    U, mdx = (0.35 if rec.get("case_family") == "TGV" else 1.0), min(dx)
    out = []
    tprev = None
    for i in range(a.shape[0]):
        r = {k: float(a[i, j]) for j, k in enumerate(COLS[:a.shape[1]])}
        dt = r.get("dt")
        if not fin(dt):
            dt = (r["t"] - tprev) if tprev is not None else dt_run
        tprev = r["t"]
        rate, km = r.get("acoustic_rate"), r.get("kappa_max_cv")
        r["dt_used"] = dt
        if fin(rate) and fin(dt):
            r["acoustic_cfl"] = rate * dt
        if fin(km) and fin(dt):
            r["heat_r_cv"] = dt * km * s2
            r["heat_r_cp"] = r["heat_r_cv"] / GAMMA
        if fin(rate) and fin(km) and km > 0:
            r["Pi"] = rate / (km * s2 / GAMMA)
            r["pe_cell"] = U * mdx / km
            r["pe_box"] = U / km
        out.append(r)
    return out


def _flat(d, skip=()):
    """the scalar entries of a dict; lists / dicts as compact json (the CSV keeps everything the row recorded)"""
    out = {}
    for k, v in (d or {}).items():
        if k in skip:
            continue
        out[k] = json.dumps(v, default=repr) if isinstance(v, (dict, list, tuple)) else v
    return out


def _count(it):
    out = {}
    for x in it:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


def raw_tables(r, tables, tag):
    """EVERY per-attempt, per-pass, per-piece, per-solve and per-step quantity the hfa row recorded (the diagnostics the
    in-loop / out-of-loop pipelines logged that this scheme path records too), one CSV each, all keys:
      attempts/<tag>.csv    step, attempt index + every attempt key (reason, thr, e_prev, e_ref, e_ref_src, crate_p_start)
      passes_all/<tag>.csv  step, where, attempt / piece index + every pass key (k, d, D, c, q_phi, q_phi_uncapped, q_D,
                            rate_tested, bound, slow, n_solves, gmres_its, gmres_rel_max, stop, net_on); piece passes from
                            the piece's d / D / rates / gate lists
      pieces/<tag>.csv      step + every piece key (h, t0, depth, npass, ok, rule, reason, stop_kind, stop_rule,
                            stop_value, e_piece, e_ref, est_prev, n_refresh, map, four_levels, ledger)
      solves/<tag>.csv      step + every inexact shifted solve (solves_inexact: where, kind r / c, tolerance, GMRES its, rel)
      stepsdetail/<tag>.csv every step key (stop, npass, predictor, fallback / attempt reason, skip state, fd_jv, counters,
                            ledger, wall); stepslog/<tag>.csv the scheme's steps_log (e_est, attempt rates, retry)
      rowseries/<tag>.csv   t, acoustic CFL (cfl_series) and the heat-CFL entries (heat_cfl_series) per step"""
    att, pas, pcs, sol, std = [], [], [], [], []
    for s in r.get("steps_detail") or []:
        i = s.get("i")
        std.append(dict(step=i, **_flat(s, skip=("attempts", "pieces"))))
        for j, at in enumerate(s.get("attempts") or []):
            att.append(dict(step=i, attempt_index=j, n_passes=len(at.get("passes") or []), **_flat(at, skip=("passes",))))
            for p in at.get("passes") or []:
                pas.append(dict(step=i, where="attempt", index=j, attempt=at.get("attempt"), **_flat(p)))
        for j, pc in enumerate(s.get("pieces") or []):
            pcs.append(dict(step=i, piece_index=j, **_flat(pc)))
            ds, Ds, rs = pc.get("d") or [], pc.get("D") or [], pc.get("rates") or []
            gate = {}
            for g in pc.get("gate") or []:
                if isinstance(g, (list, tuple)) and g:
                    try:
                        gate[int(g[0])] = list(g[1:])
                    except (TypeError, ValueError):
                        pass
            for k in range(max(len(ds), len(Ds))):
                pas.append(dict(step=i, where="piece", index=j, attempt=None, k=k, d=ds[k] if k < len(ds) else None,
                                D=Ds[k] if k < len(Ds) else None,
                                rate=(rs[k - 1] if 0 < k <= len(rs) else None) if isinstance(rs, list) else None,
                                gate=json.dumps(gate.get(k)) if k in gate else None, piece_ok=pc.get("ok"),
                                piece_depth=pc.get("depth"), piece_h=pc.get("h")))
        for x in s.get("solves_inexact") or []:
            x = list(x) + [None] * 5
            sol.append(dict(step=i, where=x[0], kind=x[1], tol=x[2], gmres_its=x[3], rel=x[4]))
    sl = [dict(index=j, **_flat(x)) for j, x in enumerate(r.get("steps_log") or [])]
    hs = {}
    for e in r.get("heat_cfl_series") or []:
        if e:
            hs[round(float(e[0]), 9)] = list(e[1:])
    rs_ = []
    for e in r.get("cfl_series") or []:
        rs_.append(dict(t=e[0], acoustic_cfl=e[1], heat_cfl_entries=json.dumps(hs.get(round(float(e[0]), 9)))))
    for sub, rows in (("attempts", att), ("passes_all", pas), ("pieces", pcs), ("solves", sol), ("stepsdetail", std),
                      ("stepslog", sl), ("rowseries", rs_)):
        wcsv(os.path.join(tables, sub, tag + ".csv"), rows)
    its = [int(x["gmres_its"]) for x in sol if fin(x["gmres_its"])]
    tols = [float(x["tol"]) for x in sol if fin(x["tol"])]
    est = [float(x["e_est"]) for x in sl if fin(x.get("e_est"))]
    return dict(n_attempt_rows=len(att), n_pass_rows=len(pas), n_piece_rows=len(pcs), n_solve_rows=len(sol),
                n_steplog_rows=len(sl), solve_gmres_its_total=sum(its), solve_gmres_its_max=max(its) if its else None,
                solve_gmres_its_mean=(sum(its) / len(its)) if its else None,
                solve_tol_min=min(tols) if tols else None, solve_tol_max=max(tols) if tols else None,
                pass_bound_median=med([p.get("bound") for p in pas if p.get("where") == "attempt"]),
                pass_gmres_its_mean=med([p.get("gmres_its") for p in pas if p.get("where") == "attempt"]),
                stop_kinds_full=json.dumps(_count(p.get("stop") for p in pas if p.get("where") == "attempt" and p.get("stop"))),
                stop_kinds_pieces=json.dumps(_count(pc.get("stop_kind") for pc in pcs)),
                attempt_reasons=json.dumps(_count(a_.get("reason") for a_ in att)),
                slow_passes=sum(1 for p in pas if p.get("slow")),
                e_est_median=med(est), e_est_max=max(est) if est else None)


def series_stats(rows, tag=""):
    o = {}
    m0 = next((r for r in rows if fin(r.get("mean_rho"))), None)
    if m0:
        for k in ("mean_rho", "mean_rho_u", "mean_rho_v", "mean_rho_w", "mean_E"):
            x = [abs(float(r[k]) - float(m0[k])) for r in rows if fin(r.get(k))]
            o["%s%s_drift_max" % (tag, k)] = max(x) if x else None
            if k in ("mean_rho", "mean_E") and float(m0[k]):
                o["%s%s_drift_rel_max" % (tag, k)] = (max(x) / abs(float(m0[k]))) if x else None
    for k in ("acoustic_cfl", "heat_r_cp", "heat_r_cv", "Pi", "pe_cell", "rho_min", "p_min", "faces_theta_lt_1",
              "T_min", "T_max"):
        x = [r.get(k) for r in rows]
        x = [float(v) for v in x if fin(v)]
        if x:
            o["%s%s_max" % (tag, k)] = max(x)
            o["%s%s_min" % (tag, k)] = min(x)
            o["%s%s_mean" % (tag, k)] = sum(x) / len(x)
            o["%s%s_median" % (tag, k)] = st.median(x)
    return o


# ------------------------------------------------------------------------------------------------ main
def load_json(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def setup_records(case_root):
    import pec as P
    recs = {}
    for lab in P.LABELS:
        p = os.path.join(case_root, lab, "setup.json")
        if os.path.isfile(p):
            recs[lab] = load_json(p)
    return recs


def run_rows(out, labels):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "json", "*", "runs", "*", "*_N*.json"))):
        b = os.path.basename(p)
        if b.endswith((".error.json", ".attempts.json")) or ".tmp" in b:
            continue
        lab = b.rsplit("_N", 1)[0]
        if lab not in labels:
            continue
        r = load_json(p)
        r["_file"] = p
        rows.append(r)
    return rows


def ref_records(out):
    refs = {}
    for p in glob.glob(os.path.join(out, "json", "*", "reference", "*.json")):
        if not p.endswith(".refused.json"):
            refs[os.path.basename(p)[:-5]] = load_json(p)
    return refs


def case_row(lab, rec):
    cal = rec.get("kappa_calibration") or {}
    st_ = rec.get("stiffness_start") or {}
    sp = rec.get("spinup") or {}
    pe = rec.get("peclet_start") or {}
    return dict(label=lab, case=rec.get("case_family"), row=rec.get("row"), kappa0=rec.get("kappa0"),
                kappa_parent=rec.get("kappa_parent"), kappa_rule=cal.get("accepted"), anchor=cal.get("anchor"),
                kappa_trial=cal.get("kappa_trial"), k1=cal.get("k1"), second_spinup=cal.get("second_spinup"),
                pi_target=cal.get("pi_target"), pi_trial=cal.get("pi_trial"), pi_start=rec.get("pi_start"),
                pi_rel_dev=cal.get("pi_rel_dev"), pi_flagged=cal.get("flagged"), pe_cell_start=pe.get("pe_cell"),
                pe_box_start=pe.get("pe_box"), alpha_max_start=pe.get("alpha_max"), t0=rec.get("t0"),
                h_rk3=rec.get("h_rk3"), lambda_max=rec.get("lambda_max"), window_h_rk3=rec.get("window"),
                T_window=rec.get("T_window"), smax_start=rec.get("smax_start"), acoustic_rate=rec.get("acfl_per_dt"),
                kappa_max_cv_start=rec.get("kappa_max_cv_start"), lambda_diff=st_.get("lambda_diff"),
                lambda_ac=st_.get("lambda_ac"), lambda_diff_over_ac=st_.get("ratio_diff_over_ac"),
                spinup_steps=sp.get("n"), spinup_dt=sp.get("dt"), spinup_wall_s=sp.get("wall_s"),
                spinup_reused=sp.get("reused"), rho_min_start=(rec.get("ic_checks") or {}).get("start", {}).get("rho_min"),
                p_min_start=(rec.get("ic_checks") or {}).get("start", {}).get("p_min"),
                T_min_start=(rec.get("ic_checks") or {}).get("start", {}).get("T_min"),
                T_max_start=(rec.get("ic_checks") or {}).get("start", {}).get("T_max"),
                speed_max_start=(rec.get("ic_checks") or {}).get("start", {}).get("speed_max"),
                start_sha256=(rec.get("start") or {}).get("sha256"), node=rec.get("node"), job=rec.get("job"),
                code_commit=rec.get("code_commit"), setup_wall_s=rec.get("wall_s"))


def cell_of(r, rec, ref, price_root, tables, write_detail=True, outs=None, recs=None):
    import hfa_report as HR
    lab, N = r["case"], int(r["N"])
    by = {}
    for x in rec.get("cfl_table") or []:                 # the first CFL of a shared rung names the cell
        by.setdefault(int(x["N"]), x)
    c = dict(label=lab, case=rec.get("case_family"), row=rec.get("row"), kappa0=rec.get("kappa0"),
             pi_start=rec.get("pi_start"), cfl_target=(by.get(N) or {}).get("cfl_target"), N=N)
    try:
        fl = HR.flat_run(r, price_root, ref)
    except Exception as ex:                              # noqa: BLE001  (a missing price table: costs blank, noted)
        fl = dict(cost_status="flat_run failed: %s: %s" % (type(ex).__name__, str(ex)[:200]))
    c.update(fl)
    c.update(label=lab, case=rec.get("case_family"), run_case=r["case"], row=rec.get("row"), N=N)
    c["arm_id"] = r.get("arm_id")
    q1, q2, qa, qp = attempt_q(r)
    c.update(qstats(q1, "q_pass1"))
    c.update(qstats(q2, "q_pass_ge2"))
    c.update(qstats(qp, "q_pieces"))
    c["q_map"] = med(qa)
    c["n_full_attempts_with_passes"] = len(qa)
    pps = passes_per_step(r)
    c.update(passes_per_step_mean=(sum(pps) / len(pps)) if pps else None, passes_per_step_max=max(pps) if pps else None,
             passes_total=sum(pps), n_steps=len(r.get("steps_detail") or []))
    cn = r.get("counters") or {}
    c["rejections_rate_gt1"] = cn.get("n_reject_rate_gt1")
    c["rejections_pass_cap"] = cn.get("n_reject_cap")
    c["first_step_rejections"] = cn.get("n_first_step_reject")
    c["rejections_nonfinite_rate"] = cn.get("n_reject_nonfinite_rate")
    for k, v in sorted(cn.items()):
        c["counter_%s" % k] = v
    c["rejection_rate_per_step"] = ((c["rejections_rate_gt1"] or 0) / c["n_steps"]) if c["n_steps"] else None
    c["completed"] = r.get("completed")
    c["status"] = r.get("status")
    c["acoustic_cfl_max_row"] = r.get("acoustic_cfl_max")
    c["heat_cfl_max_row"] = r.get("heat_cfl_max")
    c["heat_cfl_cv_max_row"] = r.get("heat_cfl_cv_max")
    lm = r.get("lean_monitor") or {}
    for k in ("rho_min", "p_min", "steps_with_theta_lt_1", "faces_theta_lt_1_max", "flux_limiter_steps", "all_finite",
              "acoustic_rate_max", "kappa_max_cv_max", "n_observed"):
        c["monitor_%s" % k] = lm.get(k)
    c["stop_error_sum"] = r.get("stop_error_sum")
    c["halve_counts"] = r.get("halve_counts")
    c["start_errors"] = r.get("start_errors")
    c["scheme_preset"] = ((r.get("rule_preset") or {}).get("name"))
    c.update(verdicts(c))
    try:                                                 # the NEW component table (pec_rcs job), raw counts x f-eq
        import pec_rcs as PRC
        c.update(PRC.reprice(r, list(outs or []), recs or {}))
    except Exception as ex:                              # noqa: BLE001
        c["component_table_note"] = "reprice failed: %s: %s" % (type(ex).__name__, str(ex)[:200])
    tag = "%s_N%04d" % (lab, N)
    sp = (lm.get("series") or {}).get("path")
    c["series_file"] = sp
    if sp and os.path.isfile(sp):
        try:
            rows = series_rows(sp, rec, dt_run=r.get("dt"))
            c.update(series_stats(rows, "series_"))
            if write_detail:
                wcsv(os.path.join(tables, "series", tag + ".csv"), rows)
        except Exception as ex:                          # noqa: BLE001
            c["series_error"] = "%s: %s" % (type(ex).__name__, ex)
    else:
        c["series_error"] = "series file not on this machine"
    for k, v in r.items():                               # every remaining scalar of the row, prefixed
        if not isinstance(v, (dict, list, tuple)) and k not in c and ("row_" + k) not in c:
            c["row_" + k] = v
    if write_detail:
        try:
            c.update(raw_tables(r, tables, tag))
        except Exception as ex:                          # noqa: BLE001
            c["raw_tables_error"] = "%s: %s" % (type(ex).__name__, ex)
        try:
            s, p = HR.step_rows(r, price_root)
            wcsv(os.path.join(tables, "steps", tag + ".csv"), s)
            wcsv(os.path.join(tables, "passes", tag + ".csv"), p)
        except Exception as ex:                          # noqa: BLE001
            c["step_rows_error"] = "%s: %s" % (type(ex).__name__, ex)
    return c


MAP_QUANTITIES = (("q_map", "q_map (median over attempts of the median pass q, k >= 1)"),
                  ("q_pass1_median", "q, pass 1 (median)"), ("q_pass_ge2_median", "q, passes >= 2 (median)"),
                  ("q_pieces_median", "q, pieces (median)"), ("verdict_strict", "verdict (strict)"),
                  ("verdict_rate", "verdict (rate companion, <= 0.5 % of steps)"),
                  ("passes_per_step_mean", "passes per step (mean)"), ("passes_per_step_max", "passes per step (max)"),
                  ("rejections_rate_gt1", "rate > 1 rejections"), ("rejections_pass_cap", "60-pass cap rejections"),
                  ("fallback_frac", "fallback share of steps"), ("err_T_rel_l2", "error vs reference, rel l2"),
                  ("err_T_scheme_norm", "error vs reference, scheme norm"), ("feq_component", "f-eq total (NEW component table; start included)"),
                  ("feq_component_ops", "f-eq, ops only (component table; start + bookkeeping excluded)"),
                  ("component_table", "component table used"), ("feq", "f-eq total (old in-job table, if built)"),
                  ("feq_per_step", "f-eq per step"), ("dt_over_h_rk3", "dt / h_RK3 (eigen rule)"),
                  ("series_acoustic_cfl_max", "acoustic CFL (max over the run)"),
                  ("series_heat_r_cp_max", "heat number r_cp (max over the run)"), ("series_Pi_median", "Pi (median)"),
                  ("series_pe_cell_median", "cell Peclet (median)"), ("wall_single_s", "wall, shared GPU (s)"))


def case_md(cells, cases, fam):
    rows = sorted({(c["row"], c["label"], c["kappa0"]) for c in cells if c.get("case") == fam})
    cfls = sorted({c["cfl_target"] for c in cells if c.get("case") == fam and c.get("cfl_target") is not None})
    if not rows:
        return "# %s\n\nno cells yet\n" % fam
    out = ["# %s: kappa0 rows x acoustic-CFL columns\n" % fam,
           "Rows: kappa0 (Pi at the start, cell Peclet at the start). Columns: target acoustic CFL. One table per "
           "quantity. '-' = not run / not recorded.\n"]
    for key, words in MAP_QUANTITIES:
        out.append("## %s\n" % words)
        out.append("| row | kappa0 | Pi start | " + " | ".join("CFL %g" % c for c in cfls) + " |")
        out.append("|---|---|---|" + "---|" * len(cfls))
        for (rw, lab, k0) in rows:
            cr = cases.get(lab) or {}
            vals = []
            for cf in cfls:
                x = next((c for c in cells if c["label"] == lab and c["cfl_target"] == cf), None)
                vals.append(fmt(x.get(key)) if x else "-")
            out.append("| %s | %s | %s | %s |" % (rw, fmt(k0), fmt(cr.get("pi_start")), " | ".join(vals)))
        out.append("")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, action="append", help="run folder(s): one per case job; repeat the flag")
    ap.add_argument("--case-root", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--tables", default=None)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--no-detail", action="store_true")
    a = ap.parse_args(argv)
    outs = list(a.out)
    tables = a.tables or os.path.join(outs[0], "tables")
    os.makedirs(tables, exist_ok=True)
    recs = setup_records(a.case_root)
    cases = {lab: case_row(lab, r) for lab, r in recs.items()}
    wcsv(os.path.join(tables, "cases_all_columns.csv"), list(cases.values()))
    rungs = [dict(label=lab, case=r.get("case_family"), row=r.get("row"), kappa0=r.get("kappa0"), **x)
             for lab, r in recs.items() for x in r.get("cfl_table") or []]
    wcsv(os.path.join(tables, "rungs_all_columns.csv"), rungs)
    refs, rows = {}, []
    for o in outs:
        refs.update(ref_records(o))
        rows += run_rows(o, set(recs))
    cells = [cell_of(r, recs[r["case"]], refs.get(r["case"]), a.price_root, tables, not a.no_detail, outs, recs)
             for r in rows]
    wcsv(os.path.join(tables, "cells_all_columns.csv"), cells)
    refrows = []
    for lab, rr in refs.items():
        if lab in recs:
            refrows.append(dict(label=lab, **{k: v for k, v in rr.items() if not isinstance(v, (dict, list))},
                                own_error_at_T=json.dumps(rr.get("own_error_at_T"))))
    wcsv(os.path.join(tables, "references_all_columns.csv"), refrows)
    with open(os.path.join(tables, "cases.md"), "w", encoding="utf-8") as fh:
        fh.write("# Cases (one per kappa0 row)\n\n| label | case | row | kappa0 | rule | Pi target | Pi start | dev | "
                 "cell Pe | box Pe | h_RK3 | W | t0 | lambda_diff/lambda_ac |\n|---|---|---|---|---|---|---|---|---|---|---|"
                 "---|---|---|\n")
        for c in cases.values():
            fh.write("| %s |\n" % " | ".join(fmt(c.get(k)) for k in (
                "label", "case", "row", "kappa0", "kappa_rule", "pi_target", "pi_start", "pi_rel_dev", "pe_cell_start",
                "pe_box_start", "h_rk3", "window_h_rk3", "t0", "lambda_diff_over_ac")))
    for fam in ("TGV", "KH"):
        with open(os.path.join(tables, "cells_%s.md" % fam), "w", encoding="utf-8") as fh:
            fh.write(case_md(cells, cases, fam))
    nv = sum(1 for c in cells if c.get("verdict_strict") == "HERM enough")
    with open(os.path.join(tables, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("# CFL x Peclet sweep (HERM): summary%s\n\n" % (" (final)" if a.final else " (partial)"))
        fh.write("- cases with a complete setup record: %d; run rows: %d; cells with strict verdict 'HERM enough': %d\n"
                 % (len(recs), len(cells), nv))
        fh.write("- tables: cases.md, cells_TGV.md, cells_KH.md; all-columns CSV: cases_, rungs_, cells_, references_; "
                 "per cell: steps/, passes/, series/\n\n## Not recorded\n\n")
        for x in NOT_RECORDED:
            fh.write("- %s\n" % x)
    print("[pec_report] %d cases, %d cells -> %s" % (len(recs), len(cells), tables), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
