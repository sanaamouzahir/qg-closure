"""pa3_table.py -- the V2 (solve-inclusive) price tables of the 3-D paper-anchored Johnsen TGV cases A0-A5 (campaign_3d_2,
64^3) and the re-pricing of HERM / ARK3 / ARK4 at t 8 on them (Sanaa 28 Dec, job 2).  ADDITIVE (new folder).
The table code is paa_price_tables_20261222/pp_table.py of the DEPLOYED tree 4e9226de (HP_PP_ROOT, its COMMIT.txt
checked by the job), UNCHANGED on disk -- the code that timed the 7 Lecoanet 2-D tables (job 34485223 phase 1) -- with
these in-memory settings of THIS process only (declared):
  cases      pp_table.CASES = A0..A5 (rows of pa_ark.JOB2: campaign_3d_2, rungs 0-3, t_end 8);
             pp_table.COMPARE_T = 8 for every A case (the A ladder runs to t 8); W = 8 (pp_table's own)
  A0         the as-published anchor has NO HERM run (HERM was not run on it; inventory 28 Dec section 6): case_plan's
             'no HERM meta' line for A0 is recorded as declared, not a refusal.  The context is pinned exactly as for the
             other cases (pa_ark.build: u(0) bit for bit vs the campaign's state_t0, ref_h norm weights sha-checked);
             without a HERM meta the comparator dt is ref_h meta rungs[r][1] (the dt every A0 ARK run used).
  families   hermes_r / hermes_c / ark3_r / ark4_r at every rung's dt (pp_table METHODS_ALL), all 6 cases alike
  states     the campaign's saved ref_h2 states at t <= 8, flow rows (pp_table's rule)
  axpy       the axpy-slope fallback of tgv_price_fix_20261228 (tcp_axpy.install on integrators.tools.cost3d) is
             installed; pp_table never calls cost3d.axpy_slope (its nn entry is 'none', no slope), so the expected call
             count is 0 -- recorded in OUT/checks/axpy_fallback_<case>.json
  check      pp_table.check_table with the 64^3 state-length keys (n = 5 x 64^3 = 1310720) in place of the 2-D slab's
             3276800 (the rest of the rule unchanged); pp_price.missing_report with pp_price.HERM_RUNS = campaign_3d_2
             rungs 0-3 for A1..A5 (none for A0); pp_price.STATE['keys'] preset (the 64^3 names ARE the pricers' native
             constants: lk_chain.slab_price_keys(256) must not run)
  reprice    every HERM-locked run (A1..A5 rung 0-3; exit ON, B 19) to t 8 by pp_price.herm_ledger + price_herm
             (hl_v2price.WPPrice, kbar form: these runs saved no solves_k) and every completed ARK3 / ARK4 run of
             paa_job2_run_3 by pp_price.ark_ledger + price_ark (cmp20_price.price_new, warm, kbar); errors at t 8 from
             paa_job2_run_3/report/errors_ark.csv (the comparator job's own scorer, never re-scored here); cells: every
             HERM run against the cheapest ARK3 / ARK4 run at least as accurate (V2 and doc pricing, doc = f + f_fd)
    <jax py> -B pa3_table.py plan    --out OUT              (CPU: OUT/plan.json; rc 2 if refused)
    <jax py> -B pa3_table.py table   --out OUT --case A#    (GPU, alone; [--dry])
    <jax py> -B pa3_table.py check   --out OUT              (CPU)
    <jax py> -B pa3_table.py reprice --out OUT              (CPU: OUT/report/A_priced.csv, A_cells.csv)
    <jax py> -B pa3_table.py alone   --out OUT
Run with S5_CODE_ROOT = HP_PP_ROOT (pa_ark puts that tree first on sys.path).  Exit 0 ok; 2 refused; 4 failed; 6 not
alone on the card."""
import argparse
import csv
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(os.path.dirname(HERE), "tgv_price_fix_20261228")
PP_ROOT = os.environ.get("HP_PP_ROOT", "")
PPD = os.path.join(PP_ROOT, "experiments", "S5_3d", "paa_price_tables_20261222")
for _d in (FIX, PPD):
    if _d not in sys.path:
        sys.path.insert(1, _d)

CASES = ("A0", "A1", "A2", "A3", "A4", "A5")
NO_HERM = ("A0",)
CAMPAIGN = "campaign_3d_2"
T8 = 8.0
N3D = 5 * 64 ** 3
A0_WHY = re.compile(r"^A0 rung \d+: no HERM meta ")
ARK_F = {"ark3": 4, "ark4": 6}


def say(m):
    print("[pa3_table %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def modules():
    """pp_table / pp_price of HP_PP_ROOT with this job's in-memory settings (module doc)"""
    if not os.path.isfile(os.path.join(PPD, "pp_table.py")):
        raise SystemExit("pa3_table: HP_PP_ROOT has no paa_price_tables_20261222/pp_table.py (%s)" % PPD)
    import pp_table as PT
    import pp_price as PP
    PT.CASES = CASES
    PT.COMPARE_T = {c: T8 for c in CASES}
    PP.HERM_RUNS = {c: ([] if c in NO_HERM else [(CAMPAIGN, r) for r in range(4)]) for c in CASES}
    PP.STATE["keys"] = dict(rule="64^3: the pricers' native state-length names (5 x 64^3 = %d); slab keys not set" % N3D)
    return PT, PP


# ------------------------------------------------------------------------------------------------ pure helpers (tested)
def split_why(cid, why):
    """(refusing, declared): A0's 'no HERM meta' lines are declared (no HERM run exists on A0)"""
    if cid not in NO_HERM:
        return list(why), []
    dec = [w for w in why if A0_WHY.match(w)]
    return [w for w in why if not A0_WHY.match(w)], dec


def check_table3d(T, pl):
    """pp_table.check_table's rule with the 64^3 state-length keys"""
    why = []
    if not (T or {}).get("complete") or T.get("dry"):
        return ["no complete main table"]
    fams = (T.get("summary") or {}).get("fams") or {}
    for fk in pl["families"]:
        d = fams.get(fk)
        if not d:
            why.append("family %s missing" % fk)
            continue
        for mode in ("cold", "joint"):
            for p in ("a", "b", "c2"):
                v = ((d.get(mode) or {}).get(p) or {}).get("mean")
                if not fin(v):
                    why.append("%s %s.%s not finite" % (fk, mode, p))
        if not fin((d.get("setup") or {}).get("mean")):
            why.append("%s setup not finite" % fk)
    keys = (T.get("summary") or {}).get("keys") or {}
    for k in ("f", "f_fd", "L_apply", "L_form[3d]", "axpy[n=%d]" % N3D, "scale[n=%d]" % N3D, "vop[n=%d]" % N3D,
              "norm[n=%d]" % N3D, "admissible"):
        if k not in keys:
            why.append("key %s missing" % k)
    fs = [st["keys"]["f"]["mean"] for st in T.get("per_state", [])]
    if len(fs) != len(pl["states"]):
        why.append("%d states timed, plan %d" % (len(fs), len(pl["states"])))
    if fs and max(fs) > 2.0 * min(fs):
        why.append("f time spread across states > 2x (%s): crowded card?" % fs)
    if not (T.get("alone") or {}).get("ok"):
        why.append("alone check not ok")
    if "L40S" not in str(T.get("gpu")):
        why.append("not an L40S: %s" % T.get("gpu"))
    return why


def error_rows(path):
    """{(case, rung, method): row} at t 8 of the comparator job's errors_ark.csv"""
    out = {}
    for r in csv.DictReader(open(path, newline="")):
        if fnum(r.get("t")) == T8:
            out[(r["case"], int(r["rung"]), r["method"].lower())] = r
    return out


def cells(rows):
    """every HERM run (case, rung) x {ARK3, ARK4}: the cheapest completed ARK run with rel l2 <= HERM's, V2 and doc"""
    out = []
    for h in [r for r in rows if r["method"] == "HERM"]:
        e = fnum(h.get("rel_l2_t8"))
        c = dict(case=h["case"], rung=h["rung"], cfl=h.get("cfl"), herm_rel_l2_t8=e, herm_floor_tie=h.get("floor_tie"),
                 herm_v2=h.get("cost_v2"), herm_doc=h.get("doc_cost"))
        for m in ("ARK3", "ARK4"):
            cand = [x for x in rows if x["case"] == h["case"] and x["method"] == m and fnum(x.get("rel_l2_t8")) is not None
                    and e is not None and fnum(x["rel_l2_t8"]) <= e]
            for lab, ck in (("v2", "cost_v2"), ("doc", "doc_cost")):
                cc = [x for x in cand if fnum(x.get(ck)) is not None]
                b = min(cc, key=lambda x: fnum(x[ck])) if cc else None
                c["%s_rung_%s" % (m, lab)] = b["rung"] if b else None
                c["%s_rel_l2_%s" % (m, lab)] = fnum(b["rel_l2_t8"]) if b else None
                c["%s_over_HERM_%s" % (m, lab)] = (fnum(b[ck]) / fnum(h[ck])) if b and fnum(h.get(ck)) else None
        out.append(c)
    return out


# ------------------------------------------------------------------------------------------------ phases
def plan(a):
    PT, _PP = modules()
    rows = PT.job2_rows()
    cases, declared = {}, {}
    for c in CASES:
        pl = PT.case_plan(a.src_root, c, rows)
        ref, dec = split_why(c, pl.get("why", []))
        pl["why"], pl["declared"] = ref, dec
        cases[c] = pl
        declared[c] = dec
    P = dict(cases=cases, src_root=a.src_root, W=PT.W, utc=time.strftime("%FT%TZ", time.gmtime()),
             job2_rows=[list(r[:2]) + [list(r[2]), r[3]] for r in rows], declared=declared,
             settings=dict(CASES=list(CASES), COMPARE_T=PT.COMPARE_T, no_herm=list(NO_HERM)))
    why = [w for c in cases.values() for w in c["why"]]
    P["ok"] = not why and sorted(r[1] for r in rows) == sorted(CASES)
    PT.wjson(os.path.join(a.out, "plan.json"), P)
    for c, p in cases.items():
        say("%s: %s rungs %s (N %s), %d states, %d families; %s%s" % (
            c, p.get("campaign"), [r["rung"] for r in p.get("rungs", [])], [r["N"] for r in p.get("rungs", [])],
            len(p.get("states", [])), len(p.get("families", [])), p["why"] or "ok",
            "; declared: %d 'no HERM meta' (no HERM run on A0)" % len(p["declared"]) if p["declared"] else ""))
    return 0 if P["ok"] else 2


def table(a):
    PT, _PP = modules()
    import pa_ark  # noqa: F401  (the tree root first on sys.path, before integrators -- pp_table.table's own order)
    from integrators.tools import cost3d as C3
    import tcp_axpy as TA
    log = []
    if not getattr(C3.axpy_slope, "_tcp_fallback", False):
        TA.install(C3, log)
    rc = PT.table(argparse.Namespace(case=a.case, out=a.out, dry=a.dry))
    PT.wjson(os.path.join(a.out, "checks", "axpy_fallback_%s%s.json" % (a.case, "_dry" if a.dry else "")),
             dict(installed=True, calls=len(log), fallbacks=sum(1 for e in log if e.get("fallback")), log=log,
                  rule=TA.RULE, rc=rc))
    return rc


def check(a):
    PT, PP = modules()
    P = PT.rjson(os.path.join(a.out, "plan.json"), {}) or {}
    res = {}
    for c in CASES:
        pl = P["cases"][c]
        tj = os.path.join(a.out, "tables", "%s__main.json" % c)
        T = PT.rjson(tj, {}) or {}
        why = check_table3d(T, pl)
        pr = None
        if not why:
            pr = PP.missing_report(a.out, c, pl, P.get("src_root", PT.SRC_ROOT))
            why += pr["why"]
        res[c] = dict(ok=not why, why=why, priced_check=pr, sha256=(PT.sha(tj) if T else None))
        say("check %s: %s" % (c, why or "ok"))
    ok = all(v["ok"] for v in res.values())
    PT.wjson(os.path.join(a.out, "checks", "check.json"), dict(ok=ok, cases=res, utc=time.strftime("%FT%TZ", time.gmtime())))
    return 0 if ok else 4


def reprice(a):
    PT, PP = modules()
    P = PT.rjson(os.path.join(a.out, "plan.json"), {}) or {}
    src = P.get("src_root", PT.SRC_ROOT)
    paa = os.path.join(src, "paa_job2_run_3")
    E = error_rows(os.path.join(paa, "report", "errors_ark.csv"))
    rows, bad = [], []
    for c in CASES:
        pl = P["cases"][c]
        for ru in pl["rungs"]:
            r, N = int(ru["rung"]), int(ru["N"])
            base = dict(case=c, rung=r, cfl=ru["cfl"], dt=ru["dt"], N=N)
            if c not in NO_HERM:
                d = os.path.join(src, CAMPAIGN, "runs", c, "rung%d" % r)
                e = E.get((c, r, "herm"), {})
                try:
                    tot, st, info = PP.herm_ledger(d, T8)
                    pc = PP.price_herm(a.out, c, N, tot, st)
                except (OSError, ValueError, KeyError, TypeError) as ex:
                    bad.append("%s HERM rung %d: %s: %s" % (c, r, type(ex).__name__, str(ex)[:200]))
                    tot, st, info, pc = {}, {}, {}, dict(C=None, start_f=None, missing=str(ex)[:200])
                nf = (tot.get("f", 0) or 0) + (tot.get("f_fd", 0) or 0)
                rows.append(dict(base, method="HERM", status=e.get("status"), t_reached=fnum(e.get("t_reached")),
                                 rel_l2_t8=fnum(e.get("rel_l2")), ref_floor=fnum(e.get("ref_floor")),
                                 floor_tie=(fnum(e.get("rel_l2")) is not None and fnum(e.get("ref_floor")) is not None
                                            and fnum(e["rel_l2"]) < 3.0 * fnum(e["ref_floor"])),
                                 cost_v2=pc.get("C"), start_f=pc.get("start_f"), missing="; ".join(pc.get("missing") or [])
                                 if isinstance(pc.get("missing"), list) else pc.get("missing"),
                                 doc_cost=nf, f=tot.get("f"), f_fd=tot.get("f_fd"), solve_r=tot.get("solve_r"),
                                 solve_c=tot.get("solve_c"), gmres_it_r=tot.get("gmres_it_r"),
                                 gmres_it_c=tot.get("gmres_it_c"), ledger_rule="pp_price.herm_ledger to t 8 (segments, "
                                 "superseded rows dropped)", segments=info.get("segments"), t_last=info.get("t_last"),
                                 solve_pricing="kbar (no solves_k in the campaign runs)", dir=d))
                if not fin(rows[-1]["cost_v2"]):
                    bad.append("%s HERM rung %d unpriced: %s" % (c, r, rows[-1]["missing"]))
            for sch in ("ark3", "ark4"):
                td = os.path.join(paa, "runs", c, "%s_rung%d" % (sch, r))
                led, end = PP.ark_ledger(td)
                e = E.get((c, r, sch), {})
                if not end or end.get("status") != "ok":
                    rows.append(dict(base, method=sch.upper(), status=(end or {}).get("status"), cost_v2=None,
                                     missing="not completed", dir=td))
                    continue
                pc = PP.price_ark(a.out, c, sch, N, led)
                fchk = int(led.get("f", 0) or 0) == ARK_F[sch] * N
                rows.append(dict(base, method=sch.upper(), status=end.get("status"), t_reached=fnum(e.get("t_reached")),
                                 rel_l2_t8=fnum(e.get("rel_l2")), ref_floor=fnum(e.get("ref_floor")),
                                 floor_tie=(fnum(e.get("rel_l2")) is not None and fnum(e.get("ref_floor")) is not None
                                            and fnum(e["rel_l2"]) < 3.0 * fnum(e["ref_floor"])),
                                 cost_v2=pc.get("C_v2_kbar"), C_other=pc.get("C_other"),
                                 C_solves_kbar=pc.get("C_solves_kbar"), missing=pc.get("missing"), flags=pc.get("flags"),
                                 doc_cost=led.get("f"), f=led.get("f"), solve_r=led.get("solve_r"),
                                 gmres_it_r=led.get("gmres_it_r"), f_eq_stages_x_steps=fchk,
                                 solve_pricing=pc.get("solve_pricing"), dir=td))
                if not fin(rows[-1]["cost_v2"]) or not fchk:
                    bad.append("%s %s rung %d: cost %s, f check %s" % (c, sch, r, rows[-1]["cost_v2"], fchk))
    C = cells(rows)
    PT.wjson(os.path.join(a.out, "report", "A_reprice.json"), dict(rows=rows, cells=C, bad=bad, errors_csv=os.path.join(
        paa, "report", "errors_ark.csv"), errors_csv_sha256=PT.sha(os.path.join(paa, "report", "errors_ark.csv"))))
    PP.wcsv(os.path.join(a.out, "report", "A_priced.csv"), rows)
    PP.wcsv(os.path.join(a.out, "report", "A_cells.csv"), C)
    say("reprice: %d rows, %d cells, %d problems %s" % (len(rows), len(C), len(bad), bad[:6]))
    return 0 if not bad else 4


def alone(a):
    PT, _PP = modules()
    return PT.alone(a)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "table", "check", "reprice", "alone"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", default=None)
    ap.add_argument("--src-root", default="/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "table" and a.case not in CASES:
        raise SystemExit("pa3_table: --case must be one of %s" % (CASES,))
    return dict(plan=plan, table=table, check=check, reprice=reprice, alone=alone)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
