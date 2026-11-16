"""wp_report.py -- tables of the work-precision job (16 Nov; no jax).  Sanaa's rulings: the LATEST cost convention (the
recost V2 component table: every price in f-eq, solve price t = a + b k + c2 k^2 (+ w r0), cost = sum(count x f-eq),
start and bookkeeping excluded, feature builds excluded), the net forward priced BOTH ways (measured under the nzm
projection; arithmetic), the plain measured wall recorded; the old cold comparator rows (ltj2, census CSV) keep their
STORED f-eq AS IS, labelled 'priced on the pre-recost straight-line table', every equal-error comparison using one is
flagged; their V2 cost is reported apart as a LOWER BOUND (kbar from the totals), information only.
Commands
  python -B wp_report.py agree  --plan P --out O     the 3-dt fit agreement per method (tables/agree.json)
  python -B wp_report.py report --plan P --out O --census CSV
Outputs (OUT/report/): runs_all.csv (the full per-run table, first), fits.csv, equal_error.csv / .md, old_rows_v2_lower_bound.csv,
REPORT.md."""
import argparse
import csv
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
sys.path.insert(1, os.path.join(S5, "lowq_recost", "code"))
sys.path.insert(0, CODE)
import wp_solvek as SK  # noqa: E402

AGREE_TOL = 0.05                     # 'a, b, c2 agree within a few %': each within 5 % of the base-dt value
OLD_LABEL = "priced on the pre-recost straight-line table"
FIT_OF = {("hermes", "r"): ("hermes_r", "joint"), ("hermes", "c"): ("hermes_c", "joint"),
          ("ark3", "cold"): ("ark3_r", "cold"), ("ark3", "warm"): ("ark3_r", "joint"),
          ("ark4", "cold"): ("ark4_r", "cold"), ("ark4", "warm"): ("ark4_r", "joint")}
INFO = ("vcycle_r", "vcycle_c", "vcycle_pair_r", "vcycle_pair_c", "warm_resid_r", "warm_resid_c")
ALIAS = {"f_fd": "f", "f_fd_base": "f", "fdnorm[n=1310720]": "norm[n=1310720]"}
BOOKKEEPING = ("admissible", "norm[n=1310720]")
NORMS = (("eps_scheme", "scheme norm"), ("eps_rel_l2", "relative l2"))


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def wcsv(p, rows, cols=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


# ------------------------------------------------------------------------------------------------ tables / fits
def load_tables(out, case):
    T = {}
    for tag in ("main", "rungs"):
        t = rjson(os.path.join(out, "tables", "%s__%s.json" % (case, tag)), {})
        if t.get("complete"):
            T[tag] = t
    return T


def fam_fits(T):
    """{(fam, N): {mode: {a, b, c2, w}, setup}} (f-eq means over states) from every table of the flow"""
    out = {}
    for tag in ("main", "rungs"):
        t = T.get(tag)
        if not t:
            continue
        for key, d in t["summary"]["fams"].items():
            fam, n = key.split("@N")
            e = {m: {p: d[m][p]["mean"] for p in ("a", "b", "c2", "w")} for m in ("cold", "joint")}
            e["setup"] = (d.get("setup") or {}).get("mean")
            e["its_range"] = d.get("its_range")
            e["r2_min"] = {m: d[m].get("r2_min") for m in ("cold", "joint")}
            e["table"] = tag
            out.setdefault((fam, int(n)), e)
    return out


def agree_of(fits, fam, mode, Ns, base):
    devs, ok = {}, True
    b = fits.get((fam, base), {}).get(mode) or {}
    for N in Ns:
        f = fits.get((fam, N), {}).get(mode) or {}
        for p in ("a", "b", "c2") + (("w",) if mode == "joint" and fin(b.get("w")) else ()):
            x, y = f.get(p), b.get(p)
            if not (fin(x) and fin(y)) or y == 0:
                dv = None
                ok = False
            else:
                dv = abs(x - y) / abs(y)
                ok = ok and dv <= AGREE_TOL
            devs["%s@N%d" % (p, N)] = dv
    return ok, devs


def agree(a):
    P = rjson(a.plan)
    res = {}
    for case in P["flows"]:
        T = load_tables(a.out, case)
        if "main" not in T:
            continue
        fits = fam_fits(T)
        dts = {m: sorted(int(n) for n in v) for m, v in T["main"]["dts"].items()}
        res[case] = {}
        for meth in ("hermes", "ark3", "ark4"):
            Ns = dts.get(meth)
            if not Ns:
                continue
            base = Ns[len(Ns) // 2]
            fams = [("hermes_r", "joint"), ("hermes_c", "joint")] if meth == "hermes" else \
                [("%s_r" % meth, "cold"), ("%s_r" % meth, "joint")]
            items, ok_all = {}, True
            for fam, mode in fams:
                ok, devs = agree_of(fits, fam, mode, Ns, base)
                items["%s/%s" % (fam, mode)] = dict(ok=ok, devs=devs)
                ok_all = ok_all and ok
            res[case][meth] = dict(one_fit=ok_all, base_N=base, Ns=Ns, items=items, tol=AGREE_TOL,
                                   rule="each of a, b, c2 (and w for the joint fit) within %g of the base-dt value at "
                                        "every one of the 3 dts -> one fit (the base dt's); else per-rung fits" % AGREE_TOL)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    with open(os.path.join(a.out, "tables", "agree.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for c, d in res.items():
        for m, v in d.items():
            print("[wp_report] agree %s %s: one fit %s (N %s, base %d)" % (c, m, v["one_fit"], v["Ns"], v["base_N"]))
    return 0


def price_keys(T):
    """the non-solve f-eq prices of the flow (main table), + nn both ways"""
    t = T["main"]["summary"]
    pr = {k: v["feq"]["mean"] for k, v in t["keys"].items() if fin(v["feq"]["mean"])}
    pr["f"] = 1.0
    return pr, dict(measured=t["nn"]["feq_measured"]["mean"], arith=t["nn"]["feq_arith"]["mean"],
                    measured_s=t["nn"]["measured_s"]["mean"], arith_s=t["nn"]["arith_s"]["mean"],
                    key=T["main"]["nn_net"]["key"])


def choose_fit(fits, ag, meth, fam, mode, N):
    """(fit dict, rule): one fit (base dt) when the method agreed; else the rung's own fit, else the nearest measured dt"""
    a_ = (ag or {}).get(meth) or {}
    if a_.get("one_fit"):
        f = fits.get((fam, a_["base_N"]))
        return (f or {}).get(mode), dict(rule="one fit (base N %d)" % a_["base_N"], N_fit=a_["base_N"],
                                         table=(f or {}).get("table"))
    if (fam, N) in fits:
        return fits[(fam, N)].get(mode), dict(rule="per-rung fit (own N)", N_fit=N, table=fits[(fam, N)]["table"])
    cand = [n for (fm, n) in fits if fm == fam]
    if not cand:
        return None, dict(rule="no fit")
    n = min(cand, key=lambda x: abs(math.log(x / float(N))))
    return fits[(fam, n)].get(mode), dict(rule="nearest measured dt (N %d; per-rung fit of N %d not measured)" % (n, N),
                                          N_fit=n, table=fits[(fam, n)]["table"], flag="nearest")


def price_other(ledger, pr, skip_solves=True):
    """sum(count x f-eq) of the non-solve keys; INFO never priced; aliases; bookkeeping and feature builds excluded;
    nn[...] keys returned apart (count)"""
    tot, miss, nn, excl = 0.0, [], 0, {}
    for k, v in (ledger or {}).items():
        v = float(v or 0)
        if not v or k in INFO:
            continue
        if skip_solves and (k.startswith("solve_r") or k.startswith("solve_c") or k.startswith("gmres_it_")) and \
                not k.startswith("solve_setup_"):
            continue
        if k.startswith("nn["):
            nn += int(v)
            continue
        if k.startswith("feat[") or k == "kappa":
            excl[k] = v
            continue
        kk = k if k in pr else ALIAS.get(k, k)
        if kk in BOOKKEEPING:
            excl[k] = v
            continue
        if k.startswith("solve_setup_"):
            continue                                            # priced with the family's set-up (price_run)
        if kk not in pr:
            miss.append(k)
            continue
        tot += v * pr[kk]
    return tot, sorted(miss), nn, excl


def sub_ledger(a, b):
    out = dict(a or {})
    for k, v in (b or {}).items():
        out[k] = (out.get(k, 0) or 0) - (v or 0)
    return out


def price_run(meth, variant, N, ledger, ledger_start, solves, fits, ag, pr, nnp):
    """V2 cost (f-eq, start and bookkeeping excluded) of one new run: per-solve exact (solves_k) and kbar (ledger)"""
    L = sub_ledger(ledger, ledger_start)
    other, miss, nn, excl = price_other(L, pr)
    kinds = ("r", "c") if meth == "hermes" else ("r",)
    solve_exact = solve_kbar = 0.0
    fit_rec = {}
    flags = []
    for kind in kinds:
        fam, mode = FIT_OF[("hermes", kind)] if meth == "hermes" else FIT_OF[(meth, variant)]
        fit, rule = choose_fit(fits, ag.get(meth) if isinstance(ag, dict) else None, meth, fam, mode, N)
        fit_rec[kind] = dict(rule, fam=fam, mode=mode, **({p: (fit or {}).get(p) for p in ("a", "b", "c2", "w")}))
        if rule.get("flag"):
            flags.append("%s fit: %s" % (kind, rule["rule"]))
        n = int(L.get("solve_" + kind, 0) or 0)
        if not n:
            continue
        if not fit or not all(fin(fit.get(p)) for p in ("a", "b", "c2")):
            miss.append("fit:%s/%s" % (fam, mode))
            continue
        w = fit.get("w") if fin(fit.get("w")) else 0.0
        if n and w == 0.0 and int(L.get("warm_resid_" + kind, 0) or 0):
            flags.append("%s: warm residuals counted but the fit has no w (cold fit): priced 0" % kind)
        nw = int(L.get("warm_resid_" + kind, 0) or 0)
        K = float(L.get("gmres_it_" + kind, 0) or 0) - nw
        kb = K / n
        solve_kbar += n * (fit["a"] + fit["b"] * kb + fit["c2"] * kb * kb) + nw * w
        su = (fits.get((fam, fit_rec[kind]["N_fit"])) or {}).get("setup")
        ns = int(L.get("solve_setup_" + kind, 0) or 0)
        if ns:
            if fin(su):
                solve_exact += ns * su
                solve_kbar += ns * su
            else:
                miss.append("solve_setup_" + kind)
        if solves is not None:
            rs = [r for r in solves if r["g"] == kind and r["phase"] != "start"]
            solve_exact += sum(fit["a"] + fit["b"] * r["k"] + fit["c2"] * r["k"] ** 2 + w * r["nA_r0"] for r in rs)
    base = other + (solve_exact if solves is not None else solve_kbar)
    return dict(C_v2=base if not [m for m in miss] else None, C_v2_kbar=other + solve_kbar,
                C_other=other, C_solves_exact=(solve_exact if solves is not None else None), C_solves_kbar=solve_kbar,
                nn_calls=nn, C_nn_measured=nn * nnp["measured"] if nn else 0.0, C_nn_arith=nn * nnp["arith"] if nn else 0.0,
                missing="; ".join(miss), excluded=json.dumps(excl), fits=fit_rec, flags="; ".join(flags),
                solve_pricing=("per-solve k (solves_k)" if solves is not None else "kbar from the ledger (solves_k missing "
                                                                                    "or failed its check)"))


# ------------------------------------------------------------------------------------------------ rows
def new_rows(out, P, case, T, ag):
    pr, nnp = price_keys(T)
    fits = fam_fits(T)
    rows = []
    for t in P["tasks"]:
        if t["case"] != case:
            continue
        if t["kind"] == "solver":
            arm = "plain" if t["arm"] == "HERM" else "IL2"
            d = os.path.join(out, "solver", t["arm"], case, "N%04d" % t["N"], arm)
            sm, rw = rjson(os.path.join(d, "summary.json")), rjson(os.path.join(d, "row.json"))
            base = dict(case=case, arm=t["arm"], scheme="rhem3 g10p (HERM)" if t["arm"] == "HERM" else
                        "rhem5 IL2 no-cap + round-5 champion (HERMES)", variant="", N=t["N"], source="new (this job)",
                        cost_label="V2 component table (this job)")
            if not (sm and rw):
                rows.append(dict(base, note="run missing"))
                continue
            chk = rjson(os.path.join(d, "solves_k_check.json"), {})
            sol = None
            if chk.get("ok") and os.path.exists(os.path.join(d, "solves_k.csv")):
                sol = SK.read(d)
            st = (rw.get("ledger_by_comp") or {}).get("start") or {}
            c = price_run("hermes", None, t["N"], rw.get("ledger"), st, sol, fits, ag, pr, nnp)
            r = dict(base, dt=rw.get("dt"), dt_over_h_rk3=rw.get("dt_over_h_rk3"), completed=bool(sm.get("complete")),
                     status=sm.get("status") or rw.get("status"), eps_scheme=sm.get("err_T_scheme_norm"),
                     eps_rel_l2=sm.get("err_T_rel_l2"), steps=sm.get("n_steps"), wall_s=rw.get("wall_single_s"),
                     wall_process_run_s=rw.get("wall_process_run_s"),
                     wall_condition="shared GPU (work-precision job: up to WP_NPROC processes on one L40S)",
                     passes_per_step=sm.get("passes_per_step"), full_rejected=sm.get("full_attempts_rejected"),
                     n_full_attempts=sm.get("n_full_attempts"), n_pieces=sm.get("n_pieces"), net_calls=sm.get("net_calls"),
                     feq_injob_old_table=(sm.get("cost") or {}).get("cost_head") if isinstance(sm.get("cost"), dict) else None,
                     solves_k_check=chk.get("ok"), peak_bytes=(rw.get("peak_memory") or {}).get("peak_bytes_in_use"),
                     rc=sm.get("rc"), dir=d, **c)
            r["C_measured_nn"] = (c["C_v2"] + c["C_nn_measured"]) if fin(c["C_v2"]) else None
            r["C_arith_nn"] = (c["C_v2"] + c["C_nn_arith"]) if fin(c["C_v2"]) else None
            rows.append(r)
        else:
            d = os.path.join(out, "cmp", "%s__%s" % (t["scheme"], t["variant"]), case)
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if not (f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit()):
                    continue
                rw = rjson(os.path.join(d, f), {})
                N = int(rw.get("N") or int(f[1:-5]))
                chk = (rjson(os.path.join(d, "N%05d_wp.json" % N), {}) or {}).get("solves_check") or {}
                sol = SK.read(d, "N%05d_solves_k" % N) if chk.get("ok") else None
                if t["scheme"] in ("rk3", "rk4"):
                    other, miss, _nn, excl = price_other(rw.get("ledger"), pr)
                    c = dict(C_v2=other if not miss else None, C_v2_kbar=other, C_other=other, missing="; ".join(miss),
                             excluded=json.dumps(excl), solve_pricing="explicit (no solves)", flags="")
                else:
                    c = price_run(t["scheme"], t["variant"], N, rw.get("ledger"), None, sol, fits, ag, pr, nnp)
                r = dict(case=case, arm="%s %s" % (t["scheme"].upper(), t["variant"]), scheme=t["scheme"],
                         variant=t["variant"], N=N, source="new (this job)", cost_label="V2 component table (this job)",
                         dt=rw.get("dt"), dt_over_h_rk3=rw.get("dt_over_h_rk3"), completed=bool(rw.get("completed")),
                         status=rw.get("status"), broke_reason=rw.get("broke_reason"),
                         eps_scheme=rw.get("err_T_scheme_norm"), eps_rel_l2=rw.get("err_T_rel_l2"),
                         steps=rw.get("steps"), wall_s=rw.get("wall_single_s"),
                         wall_condition="shared GPU (work-precision job: up to WP_NPROC processes on one L40S)",
                         acoustic_cfl_max=rw.get("acoustic_cfl_max"), ledger_check=json.dumps(rw.get("ledger_check")),
                         solves_k_check=chk.get("ok"), task=t["id"], **c)
                r["C_measured_nn"] = r["C_arith_nn"] = r.get("C_v2")
                rows.append(r)
    return rows


def old_rows(census, case, T, ag):
    """the ltj2 cold rows: stored f-eq AS IS (headline) + the V2 kbar lower bound (information)"""
    pr, nnp = price_keys(T) if T.get("main") else ({}, {})
    fits = fam_fits(T) if T.get("main") else {}
    rows = []
    for r in csv.DictReader(open(census, newline="")):
        if r["case"] != case or r.get("variant") != "cold":
            continue
        led = json.loads(r["ledger"]) if r.get("ledger") else {}
        N = int(r["N"])
        lb = None
        if pr:
            if r["scheme"] in ("rk3", "rk4"):
                lb = price_other(led, pr)[0]
            else:
                lb = price_run(r["scheme"], "cold", N, led, None, None, fits, ag, pr, nnp)["C_v2_kbar"]
        feq = fnum(r.get("feq"))
        rows.append(dict(case=case, arm="%s cold" % r["scheme"].upper(), scheme=r["scheme"], variant="cold", N=N,
                         source="old (ltj2 job %s, census)" % r.get("job"), cost_label=OLD_LABEL, dt=fnum(r.get("dt")),
                         dt_over_h_rk3=fnum(r.get("dt_over_h_rk3")), completed=r.get("completed") == "True",
                         eps_scheme=fnum(r.get("eps_scheme")), eps_rel_l2=fnum(r.get("eps_rel_l2")), steps=r.get("steps"),
                         wall_s=fnum(r.get("wall_s")), wall_condition=r.get("wall_condition"), C_v2=None,
                         C_stored_old_table=feq, C_measured_nn=feq, C_arith_nn=feq, C_v2_lower_bound_info=lb,
                         old=True))
    return rows


# ------------------------------------------------------------------------------------------------ equal error
def interp(lad, target, ek, ck):
    """cost at eps = target along the ladder (sorted by N, completed, finite eps and cost): log-log between the first
    consecutive pair with eps_i > target >= eps_{i+1}; never extrapolated -> (None, why)"""
    pts = [r for r in sorted(lad, key=lambda r: r["N"]) if r.get("completed") and fin(fnum(r.get(ek))) and
           fnum(r.get(ek)) > 0 and fin(fnum(r.get(ck))) and fnum(r.get(ck)) > 0]
    if not pts:
        return None, "no completed priced run", []
    if fnum(pts[0][ek]) <= target:
        return None, "not reached (the coarsest completed run is already below the target)", []
    for x, y in zip(pts, pts[1:]):
        ex, ey = fnum(x[ek]), fnum(y[ek])
        if ex > target >= ey:
            f = math.log(target / ex) / math.log(ey / ex)
            c = math.exp(math.log(fnum(x[ck])) + f * math.log(fnum(y[ck]) / fnum(x[ck])))
            return c, "N %d..%d" % (x["N"], y["N"]), [x, y]
    return None, "not reached (the finest completed run is above the target)", []


def equal_error(rows, case):
    arms = {}
    for r in rows:
        if r["case"] != case:
            continue
        arms.setdefault(r["arm"], []).append(r)
    lo = min([fnum(r.get(k)) for r in rows for k, _ in NORMS if r["case"] == case and r.get("completed")
              and fin(fnum(r.get(k))) and fnum(r.get(k)) > 0] or [1.0])
    hi = max([fnum(r.get(k)) for r in rows for k, _ in NORMS if r["case"] == case and r.get("completed")
              and fin(fnum(r.get(k))) and fnum(r.get(k)) > 0] or [1.0])
    targets = [10 ** (j / 2.0) for j in range(int(math.floor(2 * math.log10(lo))), int(math.ceil(2 * math.log10(hi))) + 1)]
    out = []
    herm = "HERM"
    hermes = "HERMES"
    for ek, enm in NORMS:
        for tgt in targets:
            cell = {}
            for arm, lad in arms.items():
                for ck in ("C_measured_nn", "C_arith_nn"):
                    c, why, used = interp(lad, tgt, ek, ck)
                    cell[(arm, ck)] = (c, why, any(u.get("old") for u in used))
            for ck, nnlab in (("C_measured_nn", "nn measured (nzm)"), ("C_arith_nn", "nn arithmetic")):
                cH = cell.get((hermes, ck), (None, "no HERMES", False))
                for arm in sorted(arms):
                    if arm == hermes:
                        continue
                    cX = cell.get((arm, ck))
                    ratio = (cH[0] / cX[0]) if (cH[0] and cX and cX[0]) else None
                    out.append(dict(case=case, norm=enm, eps_target=tgt, nn_pricing=nnlab, other=arm,
                                    C_HERMES=cH[0], C_HERMES_how=cH[1], C_other=cX[0] if cX else None,
                                    C_other_how=cX[1] if cX else None,
                                    HERMES_over_other=ratio,
                                    flag=(OLD_LABEL if (cX and cX[2]) else ""),
                                    pair="HERMES / HERM" if arm == herm else "HERMES / comparator"))
    return out


# ------------------------------------------------------------------------------------------------ report
def report(a):
    P = rjson(a.plan)
    ag = rjson(os.path.join(a.out, "tables", "agree.json"), {})
    allrows, eq, fits_rows, lb_rows = [], [], [], []
    for case in P["flows"]:
        T = load_tables(a.out, case)
        if "main" not in T:
            print("[wp_report] %s: no main table: unpriced" % case)
            continue
        rs = new_rows(a.out, P, case, T, ag.get(case) or {}) + old_rows(a.census, case, T, ag.get(case) or {})
        allrows += rs
        eq += equal_error(rs, case)
        for (fam, N), f in sorted(fam_fits(T).items()):
            for mode in ("cold", "joint"):
                fits_rows.append(dict(case=case, family=fam, N=N, dt_over_h_rk3=2000.0 / N, mode=mode, table=f["table"],
                                      a_feq=f[mode]["a"], b_feq=f[mode]["b"], c2_feq=f[mode]["c2"], w_feq=f[mode]["w"],
                                      setup_feq=f["setup"], r2_min=f["r2_min"][mode], its_range=f["its_range"]))
        lb_rows += [dict(case=r["case"], arm=r["arm"], N=r["N"], eps_scheme=r["eps_scheme"], eps_rel_l2=r["eps_rel_l2"],
                         C_stored_old_table=r["C_stored_old_table"], C_v2_lower_bound_info=r["C_v2_lower_bound_info"],
                         note="information only (never the headline): V2 with kbar from the stored totals (k^2 term a "
                              "lower bound by c2 n var(k))") for r in allrows if r.get("old") and r["case"] == case]
    R = os.path.join(a.out, "report")
    wcsv(os.path.join(R, "runs_all.csv"), allrows)
    wcsv(os.path.join(R, "fits.csv"), fits_rows)
    wcsv(os.path.join(R, "equal_error.csv"), eq)
    wcsv(os.path.join(R, "old_rows_v2_lower_bound.csv"), lb_rows)
    md = ["# Work-precision: cost at equal error (KH, TGV)", "",
          "Costs in f-equivalents on the V2 component table of this job (start, bookkeeping and feature builds "
          "excluded); HERMES with the net forward priced two ways.  Rows marked '%s' keep their stored cost." % OLD_LABEL,
          "", "| case | norm | eps | nn | other | C HERMES | C other | HERMES / other | flag |", "|---|---|---|---|---|---|---|---|---|"]
    for e in eq:
        if e["HERMES_over_other"] is None:
            continue
        md.append("| %s | %s | %.3g | %s | %s | %.4g | %.4g | %.3g | %s |" % (
            e["case"], e["norm"], e["eps_target"], e["nn_pricing"], e["other"], e["C_HERMES"], e["C_other"],
            e["HERMES_over_other"], e["flag"]))
    with open(os.path.join(R, "equal_error.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("[wp_report] %d runs, %d equal-error cells (%d with a ratio), %d fit rows -> %s" % (
        len(allrows), len(eq), sum(1 for e in eq if e["HERMES_over_other"] is not None), len(fits_rows), R))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("agree", "report"))
    ap.add_argument("--plan", default=os.path.join(CODE, "plan.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--census", default=None)
    a = ap.parse_args(argv)
    return agree(a) if a.cmd == "agree" else report(a)


if __name__ == "__main__":
    sys.exit(main())
