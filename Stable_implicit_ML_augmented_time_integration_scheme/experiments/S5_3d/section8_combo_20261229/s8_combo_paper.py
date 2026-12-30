"""s8_combo_paper.py -- the three d = 2 tables Part I Section 8 waits for (SPEC_12 section 2 items 1-3, 29 Dec 2026), one
row per cell, from the SAME records and row builders as s8_combo_work (read only; s8_combo_work is not changed and its
outputs are not touched).  Called by s8_combo.py cmd_work after s8_combo_work.build (S8_COMBO_PAPER=off skips it).

    python -B s8_combo_paper.py --root ROOT [--grid DIR] [--stage N=CSV ...] [--recost CSV] [--dest DIR]

Population (every table): d = 2; cases K1 / K2 / K3 = D 2 / 10 / 50 (K4 = the warm D = 10 start is a different initial
state: not a level of the tables); full-step tolerance 3e-10 (the G3 tolerance ladders are left out); the paper's four
linear parts and its schemes only:
    Llock_l0  L_lambda0(u^(k))            conduction only, formed at the iterate (G7; Stage 3 part lambda0 for HERM(3,1))
    Llock     (L_lambda0+L_mu)(u^(k))     formed at the iterate (G5 / G6; Stage 3 part lambda0+mu for HERM(3,1))
    Lfrozen   (L_lambda0+L_mu)(u_n)       formed once per step (G4)
    Lref      (L_lambda0+L_mu)(ubar)      the reference state's operator (G1 / G2)
  members HERM31 HERM33 HERM44 HERM62 HERM71 (every rule set that ran: one row each); competing methods AdamsPade5_i
  SBDF4 SBDF5 ARK4 ARK5.  L_D and ETDRK4 are not in the paper's tables.  Every cell without a run says 'no run'.
  Nothing is interpolated except the work at eps_T = 1e-8, by s8_combo_work's own log-log rule, between two measured rungs
  of the same ladder that bracket 1e-8; outside a ladder's measured range the cell says 'out of range'.

Outputs in DEST (ROOT/paper):
  limits_paper_d2.csv   Section 8.4.  table 'a' (conduction-only linear part): quantity dt rho(L_mu) at t = 0; table 'b'
                        (each linear part): quantity = the Courant number C = dt max(c + |v|)(u0) / dx_min (the
                        Taylor-Green number of MEMBER_COURANT_LIMITS.md).  'observed_min_with_halving' = the smallest value
                        of a run with a halved step (a step that fell back to pieces, any status); 'observed_max_without_
                        halving' = the largest value of an ok run with no halved step.  'boundary' = |Phi'| = 1 from (6.1):
                        table b the d = 2 Courant limit C* (64 x 64 modes, coded alpha, U/s0 = 0.072); table a the
                        real-axis value r of |Phi'(-r)| = 1 (the viscous modes only, z = -dt rho(L_mu)).  Both are
                        the boundary with NO acoustic term in L (z_L = 0); on Lref (acoustics in L) the column says
                        'not applicable (acoustics in L)'.
  work_paper_d2.csv     Section 8.5.  work C at eps_T = 1e-8 (the job's recost: one card model, alone; C after the
                        start), ratio_case = C / the cheapest C of the same level D over all schemes, rule sets and the four
                        linear parts, ratio_same_lin = the same within the linear part.  role main = D 10, supplement = D 2, 50.
  fig_ladders_d2_D10.csv  Section 8.5 figure: every run at D = 10 per scheme x linear part x rule set (dt, Courant, C,
                        eps_T, share of halved steps, status).
  paper.json            sources, definitions, the rows left out by reason, consistency checks.
dt rho(L_mu) at t = 0 is D x Courant_actual / 0.3165 (D = dt_max rho(L_mu), dt_max = the step at Courant 0.3165, s8_stage2);
for Stage 3 rows the recorded dt_rho_Lmu_t0 is used and the identity is checked (paper.json 'checks')."""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import s8_combo_work as W  # noqa: E402

PAPER_LIN = (("Llock_l0", "L_lambda0(u^(k))"), ("Llock", "(L_lambda0+L_mu)(u^(k))"),
             ("Lfrozen", "(L_lambda0+L_mu)(u_n)"), ("Lref", "(L_lambda0+L_mu)(ubar)"))
LIN_NAME = dict(PAPER_LIN)
MEMBERS = ("HERM31", "HERM33", "HERM44", "HERM62", "HERM71")
COMPETING = ("AdamsPade5_i", "SBDF4", "SBDF5", "ARK4", "ARK5")
CASES = (("K1", 2.0), ("K2", 10.0), ("K3", 50.0))
TOL_DEFAULT = 3.0e-10
C_MAX = 0.3165                     # s8_stage2.C_MAX: dt_max = the step at this Courant number
EPS_WORK = 1e-8
NO_RUN = "no run"
# |Phi'| = 1 boundaries, from Downloads/HERM_partII_member_limits_20261229/member_limits.json (sha256 below; laptop test
# test_paper_boundaries_match_member_limits re-reads the file): population 'd2_64x64 (= slab z-uniform modes)', alpha_mode
# 'soft' (coded alpha), U/s0 = 0.072 -> C*; checks 'axis_limits|<member>' real_axis -> r.
LIMITS_SHA256 = "2256cffc4015e98b7cad195c1f61bec01b3eebde6088a91e5acce8b7e6ba10a1"
BOUNDARY_COURANT = {"HERM31": 0.6265700074643101, "HERM33": 0.9032469282192682, "HERM44": 0.9897339618995737,
                    "HERM62": 0.9118793462000736, "HERM71": 0.7237009318167905}
ACOUSTIC_IN_L = ("Lref",)          # linear parts whose L holds the acoustics (the z_L = 0 boundary does not apply)
BOUNDARY_REAL_AXIS = {"HERM31": 1.3967410943708607, "HERM33": 2.015872172088725, "HERM44": 2.2098250012406475,
                      "HERM62": 2.0354623491893347, "HERM71": 1.6150060111188784}

LCOLS = ("table", "member", "lin", "linear_part", "rules", "D", "case", "quantity", "boundary", "boundary_what",
         "flag_runs_tol_unknown",
         "observed_max_without_halving", "observed_min_with_halving", "courant_at_max_without", "courant_at_min_with",
         "consistent", "n_runs", "rungs", "source")
WCOLS = ("role", "D", "case", "lin", "linear_part", "scheme", "kind", "rules", "eps_T_target", "work", "ratio_case",
         "cheapest_case", "ratio_same_lin", "cheapest_same_lin", "how", "C_cheapest_below", "err_at_C_cheapest_below",
         "eps_T_range_ok_runs", "n_ok", "n_runs", "source", "note", "flag_runs_tol_unknown")
FCOLS = ("D", "case", "scheme", "kind", "rules", "lin", "linear_part", "courant", "courant_actual", "dt", "N", "C",
         "eps_T", "share_halved", "halved_steps", "counted_steps", "status", "source", "run", "flag_runs_tol_unknown")


def _g(x):
    return "" if x is None else ("%.6g" % x if isinstance(x, float) else x)


def enrich(rows, ladders, stage_extra):
    for r in rows:
        e = W.rjson(os.path.join(r["path"], "end.json"), {}) if (r["source"] == "grid" and r.get("path")) else {}
        fb, cs = r.get("fallback_steps"), r.get("counted_steps")
        sh = W.fin(e.get("fallback_share"))
        if fb is None and sh is not None and cs is not None:      # the locked path (gHERM31_RL): share x counted steps
            fb = round(sh * cs)
        if fb is None and W.is_herm(r["scheme"]) and r["source"].startswith("stage"):
            fb = W.fin(stage_extra.get(r["run"], {}).get("steps_halved"))
        r["halved_steps"] = fb if W.is_herm(r["scheme"]) else None
        r["share_halved"] = (fb / cs if (fb is not None and cs) else (sh if W.is_herm(r["scheme"]) else None))
        ca = r.get("courant_actual") if r.get("courant_actual") is not None else r.get("courant")
        r["dt_rho_Lmu_calc"] = (r["D"] * ca / C_MAX) if (r.get("D") is not None and ca is not None) else None
        rec = W.fin(stage_extra.get(r["run"], {}).get("dt_rho_Lmu_t0")) if r["source"].startswith("stage") else None
        r["dt_rho_Lmu_rec"] = rec
        r["dt_rho_Lmu"] = rec if rec is not None else r["dt_rho_Lmu_calc"]
    return rows


def select(rows):
    keep, out = [], {}
    cases = dict(CASES)
    for r in rows:
        why = None
        if r["d"] != 2:
            why = "d != 2"
        elif r["case"] not in cases:
            why = "case %s not a level (K4 = warm start; Mach scans)" % r["case"]
        elif r["lin"] not in LIN_NAME:
            why = "linear part %s not in the paper" % r["lin"]
        elif r["scheme"] not in MEMBERS + COMPETING:
            why = "scheme %s not in the paper" % r["scheme"]
        elif r["tol_source"] == "default":
            why = "MEMBER RUN WITH NO TOLERANCE RECORD (tol_source default: no ladder file, no name suffix)"
        elif r["tol"] is not None and abs(r["tol"] / TOL_DEFAULT - 1.0) > 1e-9:
            why = "full-step tolerance %g != 3e-10" % r["tol"]
        if why:
            out[why] = out.get(why, 0) + 1
        else:
            keep.append(r)
    return keep, out


def _rungs(rs, q):
    return ";".join("%s:%s:%s" % (_g(r[q]), "" if r["halved_steps"] is None else "%d" % r["halved_steps"], r["status"])
                    for r in sorted(rs, key=lambda r: (r[q] if r[q] is not None else -1.0)))


BOUNDARY_NA = "not applicable (acoustics in L)"


def boundary(tab, m, lin):
    """the |Phi'| = 1 boundary of the cell.  C* (and r) are the boundary with NO acoustic term in L (z_L = 0, acoustics in
    the remainder): it holds for Llock, Lfrozen, Llock_l0.  On L_ref the acoustics are in L (z_L != 0): not applicable"""
    if lin in ACOUSTIC_IN_L:
        return BOUNDARY_NA
    return BOUNDARY_REAL_AXIS[m] if tab == "a" else BOUNDARY_COURANT[m]


def boundary_what(tab, lin):
    if lin in ACOUSTIC_IN_L:
        return "the z_L = 0 boundary does not apply: L_ref holds the acoustics, conduction and viscosity"
    return ("real-axis |Phi'| = 1 (viscous modes only)" if tab == "a" else
            "|Phi'| = 1 from (6.1), no acoustic term in L (z_L = 0): d = 2 C* (64x64 modes, coded alpha, U/s0 0.072)")


def ran(r):
    """a run that ran (plan rows 'not_run_*' and wall-cap skips 'skipped_*' did not)"""
    st = str(r.get("status") or "")
    return bool(st) and not st.startswith(("not_run", "skipped"))


TOL_UNKNOWN = "tolerance not recorded (flagged: not used)"


def limits(rows, unk=()):
    out = []
    for m in MEMBERS:
        for lin, lname in PAPER_LIN:
            for tab, q in ((("a", "dt_rho_Lmu"), ("b", "courant")) if lin == "Llock_l0" else (("b", "courant"),)):
                for case, D in CASES:
                    rs = [r for r in rows if (r["scheme"], r["lin"], r["case"]) == (m, lin, case)]
                    us = [r for r in unk if (r["scheme"], r["lin"], r["case"]) == (m, lin, case)]
                    rules = sorted(set(r["rules"] for r in rs + us)) or [""]
                    for ru in rules:
                        g_all = [r for r in rs if r["rules"] == ru]
                        g = [r for r in g_all if ran(r)]
                        o = dict(table=tab, member=m, lin=lin, linear_part=lname, rules=ru, D=D, case=case,
                                 quantity=("dt rho(L_mu) at t = 0" if tab == "a" else "Courant (Taylor-Green)"),
                                 boundary=boundary(tab, m, lin), boundary_what=boundary_what(tab, lin),
                                 n_runs=len(g), source=";".join(sorted(set(r["source"] for r in g))))
                        if not g:
                            t = TOL_UNKNOWN if any(r["rules"] == ru for r in us) else NO_RUN
                            o.update(observed_max_without_halving=t, observed_min_with_halving=t,
                                     rungs=_rungs(g_all, q))
                            out.append(o)
                            continue
                        known = [r for r in g if r["halved_steps"] is not None and r[q] is not None]
                        noh = [r for r in known if r["halved_steps"] == 0 and r["status"] == "ok"]
                        yh = [r for r in known if r["halved_steps"] > 0]
                        a = max(noh, key=lambda r: r[q]) if noh else None
                        b = min(yh, key=lambda r: r[q]) if yh else None
                        top = max((r[q] for r in g if r[q] is not None), default=None)
                        if not known:
                            o.update(observed_max_without_halving="halving not recorded",
                                     observed_min_with_halving="halving not recorded")
                        else:
                            o["observed_max_without_halving"] = a[q] if a else "none (no ok run without a halved step)"
                            o["observed_min_with_halving"] = b[q] if b else "not reached (largest run %s)" % _g(top)
                        o.update(courant_at_max_without=(a or {}).get("courant"), courant_at_min_with=(b or {}).get("courant"),
                                 consistent=("" if not (a and b) else ("yes" if a[q] < b[q] else
                                             "NO: a run without halving lies above one with halving")),
                                 rungs=_rungs(g_all, q))
                        out.append(o)
    return out


def work(rows, unk=()):
    M = [m for m in W.matched(rows) if m["eps"] == EPS_WORK]
    by = {}
    for m in M:
        by.setdefault((m["case"], m["lin"], m["scheme"]), []).append(m)
    out = []
    for case, D in CASES:
        for lin, lname in PAPER_LIN:
            for s in MEMBERS + COMPETING:
                ms = by.get((case, lin, s)) or []
                have = set(m["rules"] for m in ms)
                extra = sorted(set(r["rules"] for r in unk if (r["case"], r["lin"], r["scheme"]) == (case, lin, s)) - have)
                for m in (ms + [dict(_unk=ru) for ru in extra]) or [None]:
                    kind = "member" if s in MEMBERS else "competing method"
                    o = dict(role=("main" if D == 10.0 else "supplement"), D=D, case=case, lin=lin, linear_part=lname,
                             scheme=s, kind=kind, eps_T_target=EPS_WORK)
                    if m is None:
                        o.update(rules="", work=NO_RUN, how=NO_RUN, n_ok=0, n_runs=0)
                        out.append(o)
                        continue
                    if "_unk" in m:
                        o.update(rules=m["_unk"], work=TOL_UNKNOWN, how="every run of this rule set has tol_source "
                                                                       "default (no ladder file, no name suffix)",
                                 n_ok=0, n_runs=0)
                        out.append(o)
                        continue
                    g = [r for r in rows if W.gkey(r) == tuple(m[k] for k in W.KEYF)]
                    errs = [r["err"] for r in g if r["status"] == "ok" and r["err"] is not None]
                    o.update(rules=m["rules"], source=m["source"], n_ok=m["n_ok"], n_runs=m["n_runs"],
                             C_cheapest_below=m.get("C"), err_at_C_cheapest_below=m.get("err_at_C"),
                             eps_T_range_ok_runs=("%.3g..%.3g" % (min(errs), max(errs)) if errs else ""))
                    if m.get("C_loglog") is not None:
                        o.update(work=m["C_loglog"], how="log-log between the two measured rungs bracketing 1e-8 "
                                                         "(s8_combo_work C_loglog)")
                        if m.get("C") is not None and m["C"] < m["C_loglog"]:
                            o["note"] = "non-monotone ladder: a measured run with eps_T %.3g <= 1e-8 costs %.6g" % (
                                m["err_at_C"], m["C"])
                    elif not errs:
                        o.update(work=NO_RUN, how="no ok run with a finite error")
                    elif min(errs) > EPS_WORK:
                        o.update(work="out of range", how="every ok run above 1e-8 (smallest %.3g)" % min(errs))
                    elif max(errs) <= EPS_WORK:
                        o.update(work="out of range", how="every ok run at or below 1e-8 (largest %.3g)" % max(errs))
                    else:
                        o.update(work="not priced", how=m.get("why") or "the bracketing rungs have no recost C")
                    out.append(o)
    for case, D in CASES:
        cur = [o for o in out if o["case"] == case and isinstance(o["work"], float)]
        for o in cur:
            ba = min(cur, key=lambda x: x["work"])
            sl = [x for x in cur if x["lin"] == o["lin"]]
            bs = min(sl, key=lambda x: x["work"])
            o.update(ratio_case=o["work"] / ba["work"], cheapest_case="%s/%s on %s" % (ba["scheme"], ba["rules"], ba["lin"]),
                     ratio_same_lin=o["work"] / bs["work"], cheapest_same_lin="%s/%s" % (bs["scheme"], bs["rules"]))
    return out


def fig(rows):
    out = []
    for lin, lname in PAPER_LIN:
        for s in MEMBERS + COMPETING:
            g = sorted([r for r in rows if (r["case"], r["lin"], r["scheme"]) == ("K2", lin, s)],
                       key=lambda r: (str(r["rules"]), r["courant"] if r["courant"] is not None else -1.0))
            kind = "member" if s in MEMBERS else "competing method"
            if not g:
                out.append(dict(D=10.0, case="K2", scheme=s, kind=kind, rules="", lin=lin, linear_part=lname, status=NO_RUN))
            for r in g:
                out.append(dict(D=10.0, case="K2", scheme=s, kind=kind, rules=r["rules"], lin=lin, linear_part=lname,
                                courant=r["courant"], courant_actual=r["courant_actual"], dt=r["dt"], N=r["N"],
                                C=(r["C_combo"] if r["C_combo"] is not None else "not priced"), eps_T=r["err"],
                                share_halved=r["share_halved"], halved_steps=r["halved_steps"],
                                counted_steps=r["counted_steps"], status=r["status"], source=r["source"], run=r["run"]))
    return out


def stage_extras(stages):
    ex = {}
    for _, p in stages:
        p = W.winpath(p)
        if os.path.isfile(p):
            with open(p, newline="") as fh:
                for r in csv.DictReader(fh):
                    ex[r["id"]] = dict(dt_rho_Lmu_t0=r.get("dt_rho_Lmu_t0"), steps_halved=r.get("steps_halved"))
    return ex


def build(root, grid=None, stages=(), s4outs=(), recost=None, dest=None):
    dest = dest or os.path.join(root, "paper")
    os.makedirs(dest, exist_ok=True)
    recost = recost or os.path.join(root, "recost", "recost.csv")
    rc = W.load_recost(recost)
    ladders = {}
    if grid:
        import glob
        for p in glob.glob(os.path.join(grid, "ladders", "*.json")):
            x = W.rjson(p, {})
            if x.get("name"):
                ladders[x["name"]] = x
    rows = W.rows_grid(grid, rc)
    for st, p in stages:
        rows += W.rows_stage(st, p, rc, s4outs)
    rows = enrich(rows, ladders, stage_extras(stages))
    keep, left_out = select(rows)
    chk = [abs(r["dt_rho_Lmu_rec"] / r["dt_rho_Lmu_calc"] - 1.0) for r in keep
           if r["dt_rho_Lmu_rec"] is not None and r["dt_rho_Lmu_calc"]]
    unk = [r for r in rows if r["tol_source"] == "default" and r["d"] == 2]
    L, Wk, F = limits(keep, unk), work(keep, unk), fig(keep)

    def nunk(o, rules=True):
        n = sum(1 for r in unk if (r["scheme"], r["lin"], r["case"]) == (o.get("member") or o.get("scheme"), o["lin"],
                                                                          o["case"]) and (not rules or not o.get("rules")
                                                                                          or r["rules"] == o["rules"]))
        return n or None
    for o in L + Wk:
        o["flag_runs_tol_unknown"] = nunk(o)
    for o in F:
        if o.get("status") == NO_RUN:
            o["flag_runs_tol_unknown"] = nunk(o, rules=False)
    W.wcsv(os.path.join(dest, "limits_paper_d2.csv"), LCOLS, [{k: _g(v) if k != "rungs" else v for k, v in o.items()}
                                                              for o in L])
    W.wcsv(os.path.join(dest, "work_paper_d2.csv"), WCOLS, Wk)
    W.wcsv(os.path.join(dest, "fig_ladders_d2_D10.csv"), FCOLS, F)
    info = dict(utc=time.strftime("%FT%TZ", time.gmtime()),
                sources=dict(grid=grid, stages=list(stages), recost=recost, recost_rows=len(rc), n_ladders=len(ladders)),
                n_rows_read=len(rows), n_rows_used=len(keep), left_out=left_out,
                tol_source={k: sum(1 for r in rows if r["tol_source"] == k) for k in sorted(set(r["tol_source"] for r in rows))},
                n_rows_tol_default=len(unk), rows_tol_default=sorted(r["run"] for r in unk),
                tol_source_rule="ladder_file | name_suffix | default (no record: the row is NOT used and its cell is "
                                "flagged, column flag_runs_tol_unknown) | stage_spec (Stage 3, 3e-10) | locked_path | "
                                "not applicable (competing methods: no full-step iteration)",
                checks=dict(dt_rho_Lmu_identity_n=len(chk), dt_rho_Lmu_identity_max_rel=(max(chk) if chk else None),
                            limits_inconsistent=[(o["member"], o["lin"], o["rules"], o["case"], o["table"]) for o in L
                                                 if str(o.get("consistent", "")).startswith("NO")]),
                n_cells=dict(limits=len(L), limits_no_run=sum(1 for o in L if o.get("n_runs") == 0),
                             work=len(Wk), work_with_value=sum(1 for o in Wk if isinstance(o["work"], float)),
                             fig=len(F), fig_no_run=sum(1 for o in F if o.get("status") == NO_RUN)),
                boundaries=dict(file="HERM_partII_member_limits_20261229/member_limits.json", sha256=LIMITS_SHA256,
                                courant=BOUNDARY_COURANT,
                                courant_what="|Phi'| = 1 from (6.1) with no acoustic term in L (z_L = 0): table b on "
                                             "Llock, Lfrozen, Llock_l0",
                                real_axis=BOUNDARY_REAL_AXIS,
                                real_axis_what="real-axis |Phi'| = 1 (viscous modes only): table a",
                                not_applicable={k: BOUNDARY_NA for k in ACOUSTIC_IN_L}),
                definitions=__doc__)
    with open(os.path.join(dest, "paper.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print("paper: %d rows used of %d; limits %d cells (%d no run), work %d (%d with a value), fig %d -> %s" % (
        len(keep), len(rows), len(L), info["n_cells"]["limits_no_run"], len(Wk), info["n_cells"]["work_with_value"],
        len(F), dest), flush=True)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--grid")
    ap.add_argument("--stage", action="append", default=[], help="N=path of a Stage N report runs.csv")
    ap.add_argument("--s4out", action="append", default=[])
    ap.add_argument("--recost")
    ap.add_argument("--dest")
    a = ap.parse_args(argv)
    build(a.root, a.grid, [tuple(x.split("=", 1)) for x in a.stage], a.s4out, a.recost, a.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
