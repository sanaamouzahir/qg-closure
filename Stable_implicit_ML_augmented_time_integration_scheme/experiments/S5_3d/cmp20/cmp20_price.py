"""cmp20_price.py -- V2 cost of every comparator run of the cost-at-target job + the Pareto envelopes + the cost at the
fixed targets (1e-6 .. 1e-9, both norms).  No jax; runs in the job (price20) and on the laptop.
Pricing (nothing re-derived; the wp16 / rcs code paths):
  cs16 cases   non-solve keys + net: the case's OWN cs16 V2 table (inputs/tables/<case>__main.json; wp_report.price_keys);
               ARK3 / ARK4 solves: the quadratic V2 fit of the family at the run's own N (wp_report.fam_fits /
               choose_fit / price_run, warm -> joint fit with w, cold -> cold fit) from THIS job's table
               (tables/<case>__cmp20.json, same rcs V2 protocol, alone on the card), every solve at its own GMRES count
               (solves_k, checked) -- else the ledger kbar (flagged).  RK3 / RK4: wp_report.price_other (ledger keys).
  wp16 cases   stored wp16 rows AS PRICED by wp16 (runs_all.csv C_measured_nn = C_v2 for comparators); old ltj2 rows
               only for RK3 / RK4 (C_v2_lower_bound_info: for an explicit method no solve term, so it is the V2 cost);
               new rungs: wp16's main table + wp16's fits and agreement (agree.json) -- the rule its stored rows used --
               with this job's family fit at the run's own N when wp16 has none.
  TGC_64       its own V2 table (run_rcs2 TGC_64.json, rcs.quad_tables: per scheme ark3 / ark3w / ark4 / rk3 / rk4) by
               rcs.priced_q (ops, bookkeeping dropped; solves n (a + b kbar + c2 kbar^2) + n_r0 w) for stored AND new rows.
  A charged key without a price -> the run's cost is None and listed in report/PRICE_CHECK.json (STOP when the run is
  on an envelope).
Envelope (wp_report6.front / envelope, unchanged): cost at eps = the Pareto lower envelope (cheapest run meeting eps,
log-log between consecutive front points).  A target above EVERY completed run's error is not interpolated: reported
as 'met by the cheapest completed run' with that run's cost, labelled 'stability-bound' when a coarser rung of the same
method broke (the method cannot run coarser), else 'coarse end untested' (an upper bound).
    python -B cmp20_price.py --out OUT --plan P [--wp16-runs CSV] [--tgc-root DIR] [--tgc-table JSON]"""
import argparse
import csv
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
for _d in (os.path.join(S5, "nn2_inloop1", "wp16"), os.path.join(S5, "lowq_recost", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import wp_report as WR  # noqa: E402  (no jax)
import wp_report6 as W6  # noqa: E402  (no jax)

NORMS = (("eps_scheme", "scheme norm"), ("eps_rel_l2", "relative l2"))
METHODS = ("RK3", "RK4", "ARK3", "ARK4")


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def fnum(x):
    return W6.fnum(x)


def wcsv(p, rows):
    WR.wcsv(p, rows)


# ------------------------------------------------------------------------------------------------ pricing
def tables_of(out, case, group):
    tdir = os.path.join(out, "inputs", "tables")
    own = rjson(os.path.join(out, "tables", "%s__cmp20.json" % case), {}) or {}
    if group == "cs16":
        return dict(main=rjson(os.path.join(tdir, "%s__main.json" % case), {}), cmp=own)
    if group == "wp16":
        return dict(main=rjson(os.path.join(tdir, "%s__main.json" % case), {}),
                    rungs=rjson(os.path.join(tdir, "%s__rungs.json" % case), {}),
                    agree=(rjson(os.path.join(tdir, "agree.json"), {}) or {}).get(case, {}), cmp=own)
    return {}


def fits_of(T, group):
    fits = {}
    if group == "wp16":
        fits.update(WR.fam_fits({k: T[k] for k in ("main", "rungs") if (T.get(k) or {}).get("complete")}))
    if (T.get("cmp") or {}).get("complete"):
        for k, v in WR.fam_fits({"main": T["cmp"]}).items():
            fits.setdefault(k, dict(v, table="cmp20"))
    return fits


def price_new(row, scheme, variant, N, d, T, group):
    """V2 cost of one of THIS job's runs (cs16 / wp16 cases); returns the wp_report cost dict"""
    pr, nnp = WR.price_keys({"main": T["main"]})
    if scheme in ("rk3", "rk4"):
        other, miss, _nn, excl = WR.price_other(row.get("ledger"), pr)
        return dict(C_v2=other if not miss else None, C_other=other, missing="; ".join(miss), excluded=json.dumps(excl),
                    solve_pricing="explicit (no solves)", flags="")
    chk = (rjson(os.path.join(d, "N%05d_wp.json" % N), {}) or {}).get("solves_check") or {}
    sol = WR.SK.read(d, "N%05d_solves_k" % N) if chk.get("ok") else None
    ag = T.get("agree") or {}
    return WR.price_run(scheme, variant, N, row.get("ledger"), None, sol, fits_of(T, group), ag, pr, nnp)


def tgc_tabs(tgc_table):
    import cmp20_rcs as SH
    return SH.quad_tabs(tgc_table)


def price_tgc(row, scheme, variant, qtabs):
    import cmp20_rcs as SH
    key = {"ark3": "ark3w" if variant == "warm" else "ark3", "ark4": "ark4", "rk3": "rk3", "rk4": "rk4"}[scheme]
    if variant == "warm" and scheme == "ark4":
        return dict(C_v2=None, missing="no warm ARK4 table in the TGC V2 table", solve_pricing="", flags="")
    c, miss = SH.priced_q(row.get("ledger") or {}, qtabs[key])
    return dict(C_v2=c if not miss else None, missing="; ".join(miss), solve_pricing="TGC V2 table (rcs.quad_tables "
                "'%s', kbar from the ledger)" % key, flags="")


# ------------------------------------------------------------------------------------------------ rows
def row_of(case, scheme, variant, N, r, source, c, extra=None):
    out = dict(case=case, method=scheme.upper(), variant=variant, N=N, source=source,
               dt=r.get("dt"), dt_over_h_rk3=r.get("dt_over_h_rk3"), completed=bool(r.get("completed")),
               status=r.get("status"), broke_reason=r.get("broke_reason"), eps_scheme=r.get("err_T_scheme_norm"),
               eps_rel_l2=r.get("err_T_rel_l2"), steps=r.get("steps"), cost=c.get("C_v2"),
               missing=c.get("missing", ""), solve_pricing=c.get("solve_pricing", ""), flags=c.get("flags", ""))
    out.update(extra or {})
    return out


def new_rows(out, P):
    rows = []
    base = os.path.join(out, "cmp")
    if not os.path.isdir(base):
        return rows
    for sv in sorted(os.listdir(base)):
        scheme, variant = sv.split("__")
        for case in sorted(os.listdir(os.path.join(base, sv))):
            d = os.path.join(base, sv, case)
            grp = P["cases"][case]["group"]
            T = tables_of(out, case, grp) if grp != "tgc" else None
            qt = tgc_tabs(os.path.join(out, "inputs", "tables", "TGC_64.json")) if grp == "tgc" else None
            for f in sorted(os.listdir(d)):
                if not (f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit()):
                    continue
                N = int(f[1:-5])
                r = rjson(os.path.join(d, f), {})
                if not r.get("completed"):
                    c = dict(C_v2=None)
                elif grp == "tgc":
                    c = price_tgc(r, scheme, variant, qt)
                else:
                    c = price_new(r, scheme, variant, N, d, T, grp)
                wp = rjson(os.path.join(d, "N%05d_wp.json" % N), {}) or {}
                rows.append(row_of(case, scheme, variant, N, r, "new (this job)", c, dict(
                    abs_guard=(wp.get("abs_guard") or {}).get("abs_guard"), solves_check=(wp.get("solves_check") or {})
                    .get("ok"), reference_record_sha256=wp.get("reference_record_sha256"))))
    return rows


def wp16_rows(csv_path, cases):
    rows = []
    if not csv_path or not os.path.exists(csv_path):
        return rows
    for r in csv.DictReader(open(csv_path, newline="")):
        if r["case"] not in cases or r.get("scheme") not in ("rk3", "rk4", "ark3", "ark4"):
            continue
        old = r.get("old") == "True"
        if old and r["scheme"] not in ("rk3", "rk4"):
            continue                      # old ltj2 ARK rows: not V2-priced (wp16's straight-line table); not used
        cost = fnum(r.get("C_v2_lower_bound_info")) if old else fnum(r.get("C_measured_nn"))
        rows.append(dict(case=r["case"], method=r["scheme"].upper(), variant=r.get("variant") or "cold",
                         N=int(float(r["N"])), source=("stored wp16 job 29362856" if not old else
                                                       "stored ltj2 census row (explicit: V2 from its ledger)"),
                         dt=fnum(r.get("dt")), dt_over_h_rk3=fnum(r.get("dt_over_h_rk3")),
                         completed=r.get("completed") == "True", status=r.get("status"),
                         broke_reason=r.get("broke_reason"), eps_scheme=fnum(r.get("eps_scheme")),
                         eps_rel_l2=fnum(r.get("eps_rel_l2")), steps=r.get("steps"), cost=cost,
                         missing=r.get("missing") or "", solve_pricing=r.get("solve_pricing") or "",
                         flags=r.get("flags") or ""))
    return rows


def tgc_rows(root, tgc_table):
    """the stored lean-job-1 comparators of TGC_64 (ark3/, cmp/ark4, cmp/rk3, cmp/rk4 under root), priced on its table"""
    rows = []
    if not root or not os.path.isdir(root):
        return rows
    qt = tgc_tabs(tgc_table)
    for sub, scheme in (("ark3", "ark3"), ("cmp/ark4", "ark4"), ("cmp/rk3", "rk3"), ("cmp/rk4", "rk4")):
        d = os.path.join(root, sub, "TGC_64__T29130")
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if not (f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit()):
                continue
            r = rjson(os.path.join(d, f), {})
            variant = r.get("variant") or "cold"
            c = price_tgc(r, scheme, variant, qt) if r.get("completed") else dict(C_v2=None)
            rows.append(row_of("TGC_64", scheme, variant, int(f[1:-5]), r, "stored lean job 1 (run_ltj1t)", c))
    return rows


# ------------------------------------------------------------------------------------------------ envelopes
def cost_at(rows, eps, ek):
    """(cost, how, set_by) on the method's envelope; the stability-bound rule for a target above every error"""
    runs = [dict(r, completed=str(bool(r.get("completed"))), C=r.get("cost"), old="False") for r in rows]
    pts, fr = W6.front(runs, ek, "C")
    c, how, by, _old = W6.envelope(pts, fr, eps)
    if c is None and pts and max(p["e"] for p in pts) <= eps:
        p = min(pts, key=lambda p: p["c"])
        coarsest_ok = min(int(r["N"]) for r in rows if r.get("completed"))
        broke = sorted(int(r["N"]) for r in rows if not r.get("completed") and int(r["N"]) < coarsest_ok)
        lab = ("stability-bound: a coarser rung broke (N %s)" % broke[-1]) if broke else \
            "coarse end untested: an upper bound"
        return p["c"], "met by the cheapest completed run N %d (%s)" % (p["N"], lab), "N %d" % p["N"]
    return c, how, by


def envelopes(rows, P):
    out, fronts = [], []
    for case in P["cases"]:
        for m in METHODS:
            rs = [r for r in rows if r["case"] == case and r["method"] == m]
            if not rs:
                continue
            for ek, enm in NORMS:
                runs = [dict(r, completed=str(bool(r.get("completed"))), C=r.get("cost"), old="False") for r in rs]
                _pts, fr = W6.front(runs, ek, "C")
                for p in fr:
                    fronts.append(dict(case=case, method=m, norm=enm, N=p["N"], err=p["e"], cost=p["c"]))
                floor = P["cases"][case].get("floor")
                for t in P["targets"]:
                    if floor and t < floor:
                        out.append(dict(case=case, method=m, norm=enm, target=t, cost=None,
                                        how="dropped: below the reference floor %.2g" % floor))
                        continue
                    c, how, by = cost_at(rs, t, ek)
                    out.append(dict(case=case, method=m, norm=enm, target=t, cost=c, how=how, set_by=by,
                                    variants=" ".join(sorted(set(r["variant"] for r in rs)))))
    return out, fronts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--wp16-runs", default=None)
    ap.add_argument("--tgc-root", default=None)
    a = ap.parse_args(argv)
    P = rjson(a.plan)
    tt = os.path.join(a.out, "inputs", "tables", "TGC_64.json")
    rows = new_rows(a.out, P) + wp16_rows(a.wp16_runs, ("TGVL_64", "KHr_64")) + tgc_rows(a.tgc_root, tt)
    eq, fronts = envelopes(rows, P)
    R = os.path.join(a.out, "report")
    os.makedirs(R, exist_ok=True)
    wcsv(os.path.join(R, "runs_priced.csv"), rows)
    wcsv(os.path.join(R, "cost_at_targets.csv"), eq)
    wcsv(os.path.join(R, "pareto_fronts.csv"), fronts)
    front_keys = {(f["case"], f["method"], f["N"]) for f in fronts}
    unpriced = [dict(case=r["case"], method=r["method"], variant=r["variant"], N=r["N"], missing=r["missing"])
                for r in rows if r.get("completed") and r.get("cost") is None]
    stop = [u for u in unpriced if (u["case"], u["method"], u["N"]) in front_keys or u["missing"]]
    chk = dict(n_rows=len(rows), n_completed=sum(1 for r in rows if r.get("completed")), unpriced=unpriced,
               ok=not stop, stop=stop, rule="a completed run with a charged key without a price = STOP")
    with open(os.path.join(R, "PRICE_CHECK.json"), "w") as fh:
        json.dump(chk, fh, indent=1, default=str)
    print("[cmp20_price] %d rows (%d completed), %d cost-at-target cells, unpriced %d -> %s" % (
        len(rows), chk["n_completed"], len(eq), len(unpriced), "OK" if chk["ok"] else "STOP"))
    return 0 if chk["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
