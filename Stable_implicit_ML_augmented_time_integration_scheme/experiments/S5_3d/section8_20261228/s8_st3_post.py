"""s8_st3_post.py -- the Stage 3 (d = 2) tables of the Section 8 spec, section 7: runs.csv, limits.csv, limits_grid.csv,
slopes.csv, matched.csv, checks.json, answers_part.json (one job = one linear part), and `combine` (both parts ->
the final runs.csv / limits.csv / slopes.csv / matched.csv / checks.json / ANSWERS_2D.md).  numpy + pure python (no jax):
runs in the job's CPU tail and on the laptop on pulled records.

ERRORS (spec 0.7)  relative l2 and l-infinity of the full state (5 fields) at t_f against the reference u_h/2 of the case;
  floor = (8/7) |u_h - u_h/2| / |u_h/2| (RK3 order 3), both norms.
WORK C (spec 0.6)  C = sum_k n_k c_k / c_f over the run's ledger counts (component|key), component 'start' EXCLUDED
  (start-up work recorded apart: C_start = the run's own 'start' component + for the multistep methods the HERM(1,2)
  ramp's ledger), INFO keys never priced, aliases f_fd, f_fd_base -> f and fdnorm[n] -> norm[n] (the V2 rule,
  rcs.priced_q).  c_k = the run's (case, part) price table measured in the same job on the same node, alone on the card
  (s8_stage3 price phase).  CHECK: C recomputed independently by ledger3d.price_run on the same aliased counts.
SLOPES (Section 8.3)  least squares of log err_l2 against log dt over the ok runs with 1e-11 < err < 1e-2, at least 3 runs;
  HERM(3,1) runs with a recomputed step (any step that fell back to pieces, or a march halving) left out (slope_all
  beside it with them in).
LIMITS (Section 8.4)  per case and part, HERM(3,1): the largest Courant number with no halved step and the smallest with a
  halved step (halved = a step that fell back to pieces), the same two values of dt rho(L_mu) at t = 0.
MATCHED (Table 9)  per case, part, method and target eps in (1e-6, 1e-7, 1e-8, 1e-9): the work of the cheapest ok run with
  err_l2 <= eps and its ratio to HERM(3,1) with the same part; comparator_cheaper flags every ratio < 1 (spec 0.5).
CONSISTENCY  group counts (rows per case x part x method = 10), math.isfinite (never truthiness) on every error and C of an
  ok run, C recomputed, every run row has its end.json, refs finite."""
import argparse
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
from integrators.tools import ledger3d as LG  # noqa: E402

TARGETS = (1e-6, 1e-7, 1e-8, 1e-9)
SLOPE_LO, SLOPE_HI, SLOPE_MIN = 1e-11, 1e-2, 3
OK = ("ok", "ok_halved")
ALIAS = {"f_fd": "f", "f_fd_base": "f"}
METHOD_WORDS = {"HERM31": "HERM(3,1)", "AdamsPade5_i": "Adams-Pade 5 (Pade(3,4))", "SBDF4": "SBDF4", "SBDF5": "SBDF5",
                "ARK4": "ARK4(3)6L[2]SA", "ARK5": "ARK5(4)8L[2]SA"}


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(tmp, p)


def fin(x):
    """finite float or None (math.isfinite, never truthiness)"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------------------------------------ pricing (pure)
def alias_key(key):
    if key in ALIAS:
        return ALIAS[key]
    if key.startswith("fdnorm[n="):
        return "norm[" + key[len("fdnorm["):]
    return key


def split_counts(ledger):
    """{'comp|key': n} -> (counts without 'start' {(comp, aliased key): n}, start counts {(comp, key): n})"""
    main, start = {}, {}
    for ck, n in (ledger or {}).items():
        comp, key = ck.split("|", 1)
        dst = start if comp == "start" else main
        k2 = (comp, alias_key(key))
        dst[k2] = dst.get(k2, 0) + int(n)
    return main, start


def price(counts, prices):
    """sum_k n_k c_k / c_f over (comp, key) counts; INFO keys skipped; -> (C, missing keys)"""
    pf = prices.get("f")
    if fin(pf) is None or pf <= 0:
        return None, ["f"]
    T, miss = 0.0, set()
    for (comp, key), n in counts.items():
        if key in LG.INFO_KEYS:
            continue
        if key not in prices:
            miss.add(key)
            continue
        T += float(n) * float(prices[key])
    return (None, sorted(miss)) if miss else (T / pf, [])


def price_check(counts, prices):
    """the same C by ledger3d.price_run (independent code path)"""
    try:
        return LG.price_run(counts, prices)["Cmeas"]
    except ValueError:
        return None


def totals(counts):
    t = {}
    for (_c, k), n in counts.items():
        t[k] = t.get(k, 0) + n
    return t


# ------------------------------------------------------------------------------------------------ fits (pure)
def lsq_slope(pts):
    """least squares slope of log e against log dt"""
    xs = [math.log(dt) for dt, _ in pts]
    ys = [math.log(e) for _, e in pts]
    m = len(xs)
    mx, my = sum(xs) / m, sum(ys) / m
    v = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / v if v > 0 else None


def slope_rows(rows):
    out = []
    keys = sorted(set((r["D"], r["part"], r["method"]) for r in rows))
    for D, part, m in keys:
        grp = [r for r in rows if (r["D"], r["part"], r["method"]) == (D, part, m) and r.get("status") in OK]
        def pts(rs):
            return sorted((float(r["dt"]), float(r["err_l2"])) for r in rs
                          if fin(r.get("err_l2")) is not None and SLOPE_LO < float(r["err_l2"]) < SLOPE_HI)
        clean = [r for r in grp if not (m == "HERM31" and recomputed(r))]
        pc, pa = pts(clean), pts(grp)
        out.append(dict(D=D, part=part, method=m, n_points=len(pc),
                        slope=(lsq_slope(pc) if len(pc) >= SLOPE_MIN else None),
                        dt_points=";".join("%.6g" % x for x, _ in pc), n_points_all=len(pa),
                        slope_all=(lsq_slope(pa) if len(pa) >= SLOPE_MIN else None),
                        n_left_out_recomputed=len(grp) - len(clean),
                        rule="1e-11 < err_l2 < 1e-2, >= 3 ok runs; HERM runs with a recomputed step left out"))
    return out


def recomputed(r):
    """HERM: a step that fell back to pieces, or a march halving"""
    return (fin(r.get("steps_halved")) or 0) > 0 or r.get("status") == "ok_halved"


def limits_rows(rows):
    out = []
    for D, part in sorted(set((r["D"], r["part"]) for r in rows)):
        h = [r for r in rows if (r["D"], r["part"]) == (D, part) and r["method"] == "HERM31" and
             r.get("status") in OK + ("failed_step", "failed_run", "inadmissible") and fin(r.get("steps_halved")) is not None]
        noh = [r for r in h if float(r["steps_halved"]) == 0 and r.get("status") in OK]
        yh = [r for r in h if float(r["steps_halved"]) > 0]
        a = max(noh, key=lambda r: float(r["courant"])) if noh else None
        b = min(yh, key=lambda r: float(r["courant"])) if yh else None
        out.append(dict(D=D, part=part, n_herm_rows=len(h),
                        courant_max_no_halving=(a or {}).get("courant"),
                        dt_rho_Lmu_t0_max_no_halving=(a or {}).get("dt_rho_Lmu_t0"),
                        courant_min_with_halving=(b or {}).get("courant"),
                        dt_rho_Lmu_t0_min_with_halving=(b or {}).get("dt_rho_Lmu_t0"),
                        halved_rungs=";".join("%g" % float(r["courant"]) for r in sorted(yh, key=lambda r: float(r["courant"])))))
    return out


def grid_rows(rows):
    return [dict(D=r["D"], part=r["part"], rung=r["rung"], courant=r["courant"], dt_rho_Lmu_t0=r.get("dt_rho_Lmu_t0"),
                 mean_iter_per_step=r.get("mean_iter_per_step"), C=r.get("C"), status=r.get("status"),
                 steps_halved=r.get("steps_halved"))
            for r in rows if r["method"] == "HERM31" and r.get("plan_status") == "run"]


def matched_rows(rows):
    out = []
    for D, part in sorted(set((r["D"], r["part"]) for r in rows)):
        for eps in TARGETS:
            best = {}
            for r in rows:
                if (r["D"], r["part"]) != (D, part) or r.get("status") not in OK:
                    continue
                e, C = fin(r.get("err_l2")), fin(r.get("C"))
                if e is None or C is None or e > eps:
                    continue
                if r["method"] not in best or C < best[r["method"]]["C"]:
                    best[r["method"]] = dict(C=C, rung=r["rung"], N=r["N"], err=e, id=r["id"])
            hb = best.get("HERM31")
            for m in sorted(set(r["method"] for r in rows)):
                b = best.get(m)
                ratio = (b["C"] / hb["C"]) if (b and hb and hb["C"] > 0) else None
                out.append(dict(D=D, part=part, target=eps, method=m, reached=bool(b), C=(b or {}).get("C"),
                                rung=(b or {}).get("rung"), N=(b or {}).get("N"), err_l2=(b or {}).get("err"),
                                run=(b or {}).get("id"), herm_C=(hb or {}).get("C"), ratio_to_herm=ratio,
                                comparator_cheaper=bool(ratio is not None and m != "HERM31" and ratio < 1.0)))
    return out


# ------------------------------------------------------------------------------------------------ one part
def _ref(out, D):
    import numpy as np
    ph, p2 = (os.path.join(out, "ref", "D%g_%s" % (D, x), "state_tf.npy") for x in ("h", "h2"))
    if not (os.path.isfile(ph) and os.path.isfile(p2)):
        return None
    R, Rh = np.load(p2)[:5], np.load(ph)[:5]
    nr, ni = float(np.linalg.norm(R)), float(np.max(np.abs(R)))
    return dict(R=R, nr=nr, ni=ni, floor_l2=(8.0 / 7.0) * float(np.linalg.norm(Rh - R)) / nr,
                floor_linf=(8.0 / 7.0) * float(np.max(np.abs(Rh - R))) / ni,
                finite=bool(np.all(np.isfinite(R)) and np.all(np.isfinite(Rh))))


def _shares(d):
    p = os.path.join(d, "rejected_full_shares.jsonl")
    if not os.path.isfile(p):
        return {}
    rs = [json.loads(x) for x in open(p) if x.strip()]
    sh = [r for r in rs if fin(r.get("share_rho")) is not None]
    out = dict(n_rejected_full=len(rs), n_with_shares=len(sh))
    if sh:
        for k in ("share_rho", "share_mom", "share_E"):
            out[k + "_mean"] = sum(float(r[k]) for r in sh) / len(sh)
        dom = {"rho": 0, "mom": 0, "E": 0}
        for r in sh:
            dom[max(("rho", "mom", "E"), key=lambda c: float(r["share_" + c]))] += 1
        out.update(dominant_rho=dom["rho"], dominant_mom=dom["mom"], dominant_E=dom["E"])
        reasons = {}
        for r in rs:
            reasons[r.get("reason")] = reasons.get(r.get("reason"), 0) + 1
        out["reject_reasons"] = json.dumps(reasons, sort_keys=True)
    return out


def row_of(out, plan, pr, refs, base):
    import numpy as np
    r = dict(base)
    if base["plan_status"] != "run":
        r["status"] = base["plan_status"]
        return r
    e = rjson(os.path.join(out, "runs", base["id"], "end.json"))
    if not e:
        r["status"] = "missing"
        return r
    d = os.path.join(out, "runs", base["id"], e["attempt_dir"])
    r.update(status=e["status"], end_cause=e.get("end_cause"), attempt=e.get("attempt"), wall_s=e.get("wall_s"),
             t_reached=e.get("t_reached"), courant_t0=e.get("courant_t0"), courant_tf=e.get("courant_tf"))
    ref = refs.get(base["D"])
    p = os.path.join(d, "state_tf.npy")
    if ref and os.path.isfile(p) and e["status"] in OK:
        U = np.load(p)[:5]
        r.update(err_l2=float(np.linalg.norm(U - ref["R"])) / ref["nr"], err_linf=float(np.max(np.abs(U - ref["R"]))) / ref["ni"])
    if ref:
        r.update(floor_l2=ref["floor_l2"], floor_linf=ref["floor_linf"])
    P = (pr.get(base["D"]) or {})
    prices = {k: v for k, v in (P.get("prices") or {}).items() if not str(k).startswith("_")}
    main, start = split_counts(e.get("ledger"))
    ramp_led = ((e.get("ramp") or {}).get("ledger_start") or {})
    _m2, rs = split_counts(ramp_led)
    for k, n in rs.items():
        start[k] = start.get(k, 0) + n
    C, miss = price(main, prices)
    Cs, _ms = price(start, prices)
    Cc = price_check(main, prices) if C is not None else None
    r.update(C=C, C_start=Cs, C_check_price_run=Cc, unpriced_keys=";".join(miss),
             C_rel_diff=(abs(C - Cc) / C if (C and Cc is not None) else None), price_table=P.get("table"),
             price_table_sha256=P.get("table_sha256"), c_f_s=prices.get("f"))
    tot = totals(main)
    for k in ("f", "jv", "hv", "L_apply", "L_form[3d]", "solve_r", "solve_c", "gmres_it_r", "gmres_it_c", "solve_setup_r",
              "solve_setup_c", "admissible"):
        r["n_" + k] = tot.get(k, 0)
    r["counts_json"] = json.dumps({"%s|%s" % ck: n for ck, n in sorted(main.items())}, sort_keys=True)
    ns = r["n_solve_r"] + r["n_solve_c"]
    r["gmres_mean_per_solve"] = ((r["n_gmres_it_r"] + r["n_gmres_it_c"]) / ns) if ns else None
    dt = float(base["dt"])
    s0 = (P.get("spectra_t0") or {})
    for k in ("L", "JmL", "Lmu"):
        v = fin((s0.get(k) or {}).get("rho"))
        r["dt_rho_%s_t0" % k] = dt * v if v is not None else None
        v = fin(((e.get("spectra_tf") or {}).get(k) or {}).get("rho"))
        r["dt_rho_%s_tf" % k] = dt * v if v is not None else None
        r["rho_%s_tf_converged" % k] = ((e.get("spectra_tf") or {}).get(k) or {}).get("converged")
    if base["method"] == "HERM31":
        h = e.get("herm") or {}
        pc = e.get("s8_piece") or {}
        nb = fin(h.get("Nbar_k"))
        if nb is None and fin(h.get("passes_total")) is not None and fin(h.get("passes_start")) is not None and \
                e.get("status") in OK and int(base["N"]) > 3:          # passes after the start / counted steps (N - 3)
            nb = (float(h["passes_total"]) - float(h["passes_start"])) / (int(base["N"]) - 3)
        r.update(mean_iter_per_step=nb, full_steps_kept=h.get("full_steps_accepted"), steps_halved=h.get("steps_fell_back"),
                 deepest_level=h.get("deepest_level"), q_full_median=h.get("q_full_median"), q_full_p90=h.get("q_full_p90"),
                 q_full_max=h.get("q_full_max"), full_rejected_rate=h.get("full_rejected_rate"),
                 full_rejected_exit_rule=h.get("full_rejected_exit_rule"), gmres_max=max(
                     [x for x in (fin(h.get("gmres_pass_real_max")), fin(h.get("gmres_pass_cplx_max"))) if x is not None]
                     or [None]) if (h.get("gmres_pass_real_max") is not None or h.get("gmres_pass_cplx_max") is not None)
                 else None,
                 passes_with_gmres_at_cap=h.get("passes_with_gmres_at_cap"),
                 piece_exit_tests=pc.get("exit_tests"), piece_exit_rejects=pc.get("exit_rejects"),
                 piece_stops=pc.get("stops"), piece_fail_q098=pc.get("fail_q098"), end_dt32=pc.get("end_dt32"),
                 end_dt32_exit_only=pc.get("end_dt32_exit_only"))
        r.update(_shares(d))
    else:
        g = e.get("gmres") or {}
        st = int(e.get("steps_done") or 0)
        r.update(mean_iter_per_step=(((g.get("gmres_its_real") or 0) + (g.get("gmres_its_cplx") or 0)) / st) if st else None,
                 gmres_max=max(g.get("gmres_max_real") or 0, g.get("gmres_max_cplx") or 0),
                 solver_not_converged=g.get("n_not_converged"), worst_rel_true=g.get("worst_rel_true"),
                 mom_its=g.get("mom_its"), energy_its=g.get("energy_its"), steps_done=e.get("steps_done"))
    return r


def part(out):
    plan = rjson(os.path.join(out, "plan.json"))
    pr = {float(D): rjson(os.path.join(out, "price", "D%g.json" % float(D))) for D in plan["cases"]}
    refs = {float(D): _ref(out, float(D)) for D in plan["cases"]}
    rows = [row_of(out, plan, pr, refs, b) for b in plan["rows"]]
    rep = os.path.join(out, "report")
    write_tables(rep, rows)
    chk = checks(rows, plan, refs)
    wjson(os.path.join(rep, "checks.json"), chk)
    wjson(os.path.join(rep, "answers_part.json"), answers(rows))
    print("[s8_st3_post] part %s: %d rows, checks %s" % (plan["part"], len(rows), "OK" if chk["ok"] else chk["fails"]),
          flush=True)
    return 0 if chk["ok"] else 5


def write_csv(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})
    os.replace(tmp, p)


def write_tables(rep, rows):
    write_csv(os.path.join(rep, "runs.csv"), rows)
    write_csv(os.path.join(rep, "limits.csv"), limits_rows(rows))
    write_csv(os.path.join(rep, "limits_grid.csv"), grid_rows(rows))
    write_csv(os.path.join(rep, "slopes.csv"), slope_rows(rows))
    write_csv(os.path.join(rep, "matched.csv"), matched_rows(rows))


def checks(rows, plan=None, refs=None):
    fails, info = [], {}
    grp = {}
    for r in rows:
        grp[(r["D"], r["part"], r["method"])] = grp.get((r["D"], r["part"], r["method"]), 0) + 1
    bad = {"%s" % (k,): v for k, v in grp.items() if v != 10}
    if bad:
        fails.append("group counts != 10: %s" % bad)
    run = [r for r in rows if r.get("plan_status") == "run"]
    info["n_rows"], info["n_run_planned"] = len(rows), len(run)
    miss = [r["id"] for r in run if r.get("status") in (None, "missing")]
    if miss:
        fails.append("%d planned runs without end.json: %s" % (len(miss), miss[:8]))
    okr = [r for r in run if r.get("status") in OK]
    nf_e = [r["id"] for r in okr if fin(r.get("err_l2")) is None or fin(r.get("err_linf")) is None]
    nf_c = [r["id"] for r in okr if fin(r.get("C")) is None]
    if nf_e:
        fails.append("ok runs with a non-finite / missing error: %s" % nf_e[:8])
    if nf_c:
        fails.append("ok runs with a non-finite / unpriced C: %s" % nf_c[:8])
    cd = [fin(r.get("C_rel_diff")) for r in okr if fin(r.get("C_rel_diff")) is not None]
    info["C_recompute_max_rel_diff"] = max(cd) if cd else None
    if cd and max(cd) > 1e-9:
        fails.append("C recomputed by ledger3d.price_run differs: max rel %.3g" % max(cd))
    if refs is not None:
        for D, ref in refs.items():
            if not ref or not ref["finite"] or fin(ref["floor_l2"]) is None:
                fails.append("reference D=%g missing or non-finite" % D)
    st = {}
    for r in run:
        st[r.get("status")] = st.get(r.get("status"), 0) + 1
    info["status_counts"] = st
    info["n_ok"] = len(okr)
    info["dt32_exit_only"] = sum(1 for r in run if r.get("end_dt32_exit_only") in (True, "True"))
    info["dt32_end"] = sum(1 for r in run if r.get("end_dt32") in (True, "True"))
    info["solver_not_converged_runs"] = sum(1 for r in run if (fin(r.get("solver_not_converged")) or 0) > 0)
    return dict(ok=not fails, fails=fails, **info)


def answers(rows):
    sl = slope_rows(rows)
    lim = limits_rows(rows)
    mt = matched_rows(rows)
    herm = [r for r in rows if r["method"] == "HERM31" and r.get("status") in OK + ("failed_step", "failed_run")]
    sh = [r for r in herm if fin(r.get("share_rho_mean")) is not None]
    dom = {c: sum(int(r.get("dominant_" + c) or 0) for r in sh) for c in ("rho", "mom", "E")}
    rat = {}
    for m in mt:
        if m["method"] != "HERM31" and m["ratio_to_herm"] is not None:
            rat.setdefault((m["part"], m["target"]), []).append(m["ratio_to_herm"])
    return dict(herm_slopes=[s for s in sl if s["method"] == "HERM31"], limits=lim,
                rejected_component_dominance=dom, n_rejected_full=sum(int(r.get("n_rejected_full") or 0) for r in herm),
                ratio_ranges={"%s %g" % k: [min(v), max(v)] for k, v in rat.items()},
                comparator_cheaper=[m for m in mt if m["comparator_cheaper"]],
                dt32_exit_only=[r["id"] for r in rows if r.get("end_dt32_exit_only") in (True, "True")])


# ------------------------------------------------------------------------------------------------ combine (both parts)
def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def _num(rows):
    for r in rows:
        for k in ("D", "rung", "N", "courant", "dt"):
            if k in r and r[k] not in (None, ""):
                r[k] = float(r[k]) if k != "rung" and k != "N" else int(float(r[k]))
    return rows


def combine(outs, dest):
    rows = []
    for o in outs:
        rows += _num(read_csv(os.path.join(o, "report", "runs.csv")))
    write_tables(dest, rows)
    chk = checks(rows)
    chk["parts"] = sorted(set(r["part"] for r in rows))
    if chk["parts"] != ["lambda0", "lambda0+mu"]:
        chk["fails"].append("combine needs both parts, got %s" % chk["parts"])
        chk["ok"] = False
    wjson(os.path.join(dest, "checks.json"), chk)
    ans = answers(rows)
    wjson(os.path.join(dest, "answers.json"), ans)
    with open(os.path.join(dest, "ANSWERS_2D.md"), "w", encoding="utf-8") as fh:
        fh.write(answers_md(ans, rows))
    print("[s8_st3_post] combine: %d rows, checks %s" % (len(rows), "OK" if chk["ok"] else chk["fails"]), flush=True)
    return 0 if chk["ok"] else 5


def answers_md(ans, rows):
    L = ["# Section 8, d = 2 (Stage 3): answers for the paper", "",
         "Generated by s8_st3_post.combine from runs.csv; every number traces to a row there.", "",
         "## 1. Slopes of HERM(3,1) per case and linear part (Section 8.3)", "",
         "| D | linear part | slope | points | slope with recomputed-step runs | points |", "|---|---|---|---|---|---|"]
    for s in ans["herm_slopes"]:
        L.append("| %g | %s | %s | %s | %s | %s |" % (float(s["D"]), s["part"], _f(s["slope"]), s["n_points"],
                                                       _f(s["slope_all"]), s["n_points_all"]))
    L += ["", "## 2.-3. Halved steps per linear part (Section 8.4)", "",
          "| D | linear part | largest Courant, no halving | dt rho(L_mu) there | smallest Courant with halving | dt rho(L_mu) there |",
          "|---|---|---|---|---|---|"]
    for x in ans["limits"]:
        L.append("| %g | %s | %s | %s | %s | %s |" % (float(x["D"]), x["part"], _f(x["courant_max_no_halving"]),
                                                       _f(x["dt_rho_Lmu_t0_max_no_halving"]),
                                                       _f(x["courant_min_with_halving"]),
                                                       _f(x["dt_rho_Lmu_t0_min_with_halving"])))
    d = ans["rejected_component_dominance"]
    L += ["", "## 4. Which equation carries the rejected updates (Section 8.4)", "",
          "Rejected full-step attempts: %d. Largest share of the last update's squared scheme norm: density %d, "
          "momentum %d, energy %d." % (ans["n_rejected_full"], d["rho"], d["mom"], d["E"]), "",
          "## 5. Ranges of Table 9 (d = 2): work of each comparator / HERM(3,1), same linear part", "",
          "| linear part | eps_T | min ratio | max ratio |", "|---|---|---|---|"]
    for k, v in sorted(ans["ratio_ranges"].items()):
        p, e = k.rsplit(" ", 1)
        L.append("| %s | %s | %s | %s |" % (p, e, _f(v[0]), _f(v[1])))
    L += ["", "Cases where a comparator needs less work than HERM(3,1) (spec 0.5): %d." % len(ans["comparator_cheaper"])]
    for m in ans["comparator_cheaper"]:
        L.append("- D %g, %s, eps %g: %s ratio %s" % (float(m["D"]), m["part"], m["target"], m["method"],
                                                       _f(m["ratio_to_herm"])))
    L += ["", "Runs ending at dt/32 by piece exit rejections alone: %d." % len(ans["dt32_exit_only"]), "",
          "## 6. Enright: d = 3 only (Stage 4).", ""]
    return "\n".join(L) + "\n"


def _f(x):
    v = fin(x)
    return "-" if v is None else ("%.4g" % v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("part", "combine"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--outs", nargs="*", default=None)
    ap.add_argument("--dest", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "part":
        return part(a.out)
    return combine(a.outs, a.dest)


if __name__ == "__main__":
    sys.exit(main())
