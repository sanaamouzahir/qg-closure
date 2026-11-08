"""eqerr_now.py -- equal error of the g10 rows (new rule g10s_plain AND old rule g10_plain) against the STORED competitor
runs only (Sanaa 8 Nov: "now, one CPU job"; no competitor is run).  No jax.

Reuses, never reimplements:
  * g1s_report.rows_of        the g10 rows of an arm under a json/<camp> root
  * g1s_report.stored_cmp     the stored cold competitor runs (foc.cmp_run_path / hfa.ark3_path folders)
  * g1s_report.eq_search      the exact integer bracket: N* meets, N* - 1 stored and misses (or broke); never interpolated
  * bn.price_row (= G.B)      f-eq at the locked L40S unit prices (hfa_report.flat_run -> ft3d.cost_of), start excluded
                              in the headline, the start ramp priced on its own
  * foc stab_path layout      cmp/<scheme>/<case>__T<w>__stability.json = the RK3 / RK4 stability record (N_lim)

Sources are READ ONLY (lean run_ltj1t is still being written by job 28252585; run_g1s by job 28363683): the competitor
folders are read live (unparsable / .tmp / error / attempts files are skipped, as g1s_report does).  Every write goes to
--out, which is refused if it lies under a source.

Pairing gate (per pair, both norms): the g10 row and the competitor run must carry the same reference record
(record_sha256, base_dir, c_base, own error at T), the same window, completed g10 row, and each run's err_T_<norm>
must equal its own error-on-grid value at T (the norm is the one the harness computed at T).  A failed gate refuses
the pairing (table entry 'REFUSED: <why>').

Sanity test (must pass, else exit 1 after writing the tables): old-rule g10 TGC_64 N 1821 (rel l2 5.98e-10) vs ARK4
cold -> N* 5604 (N* - 1 = 5603 misses), as the lean job's match record cmpmatch/ark4__rel_l2 says.

    python -B eqerr_now.py --out OUT --price-root-hq P --price-root-lq PL [--lean-root L] [--g1s-out G]"""
import argparse
import csv
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GCODE = os.path.join(os.path.dirname(HERE), "code")
if GCODE not in sys.path:
    sys.path.insert(0, GCODE)
import g1s as G  # noqa: E402  (sets the stamped tree first on sys.path; no jax)
import g1s_report as GR  # noqa: E402

B = GR.B
CAMP = G.CAMP
COMPS = ("ark3", "ark4", "rk3", "rk4")
NORMS = (("rel_l2", "err_T_rel_l2", "errors_rel_l2"), ("scheme", "err_T_scheme_norm", "errors"))
RULES = (("new", G.ARM), ("old", G.CONTROL_ARM))
HEAVY = ("cfl_series", "heat_cfl_series", "steps_log", "steps_detail", "stops", "e_est", "passes_per_step",
         "err_T_fields_bands", "last_field", "lean_monitor", "start_solves", "smooth_flux", "smooth_positivity")
SANITY = dict(case="TGC_64", N=1821, rule="old", comp="ark4", norm="rel_l2", N_star=5604, e_arm=5.98e-10)


def say(m):
    print("[eqerr_now %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def fin(x):
    return GR.fin(x)


def light_load(p):
    """the search index only needs completed / errors / reference: drop the big series (pricing reloads the full row)"""
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    for k in HEAVY:
        r.pop(k, None)
    r["_path"] = p
    return r


def full_load(p):
    with open(p, encoding="utf-8") as fh:
        r = json.load(fh)
    r["_path"] = p
    return r


def ref_sig(r):
    ref = r.get("reference") or {}
    own = ref.get("own_error_at_T") or {}
    return (ref.get("record_sha256"), ref.get("base_dir"), ref.get("c_base"), own.get("rel_l2"), own.get("scheme_norm"))


def norm_ok(r, ek, gk):
    """the run's err_T_<norm> is its own error-on-grid at T (same norm, same time); None if not checkable"""
    w = str(int(r.get("window_h_rk3") or r.get("window") or 0))
    grid = r.get(gk) or {}
    if not r.get("completed"):
        return True, "not completed (counts as a miss)"
    if w not in grid:
        return False, "no %s[%s]" % (gk, w)
    a, b = grid[w], r.get(ek)
    if not (fin(a) and fin(b)) or abs(a - b) > 1e-12 * max(abs(a), abs(b)):
        return False, "%s %r != %s[%s] %r" % (ek, b, gk, w, a)
    return True, "ok"


def gate(arm_row, cmp_rows, ek, gk):
    """refuse the pairing unless every competitor run used (N*, N* - 1) has the arm row's reference + window + norm"""
    why = []
    sa = ref_sig(arm_row)
    if sa[0] is None:
        why.append("g10 row carries no reference record")
    ok, w = norm_ok(arm_row, ek, gk)
    if not ok:
        why.append("g10 row: " + w)
    for r in cmp_rows:
        if r is None:
            continue
        if ref_sig(r) != sa:
            why.append("N %s reference %s != g10 %s" % (r.get("N"), ref_sig(r)[0], sa[0]))
        if int(r.get("window_h_rk3") or 0) != int(arm_row.get("window_h_rk3") or -1):
            why.append("N %s window %s != %s" % (r.get("N"), r.get("window_h_rk3"), arm_row.get("window_h_rk3")))
        ok, w = norm_ok(r, ek, gk)
        if not ok:
            why.append("N %s: %s" % (r.get("N"), w))
    return why


def price(r, pr):
    try:
        tot, cs, head, status, fr = B.price_row(r, pr)
        return dict(total=tot, start=cs, head=head, status=status, table=(fr or {}).get("price_table"))
    except Exception as ex:                              # noqa: BLE001  a record: the cost cannot be priced
        return dict(total=None, start=None, head=None, status="price error %s: %s" % (type(ex).__name__, str(ex)[:160]),
                    table=None)


def stability(jr, scheme, case, win):
    p = os.path.join(jr, "cmp", scheme, "%s__T%d__stability.json" % (case, int(win)))
    if not os.path.isfile(p):
        return None
    try:
        m = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return dict(N_lim=m.get("N_star"), dt_lim_over_h_rk3=m.get("dt_lim_over_h_rk3"), verdict=m.get("verdict"), path=p)


def nearest(runs, e, ek):
    """'not bracketed': the nearest stored N above (smallest meeting) and below (largest missing under it), with errors"""
    def meets(r):
        return bool(r.get("completed")) and fin(r.get(ek)) and r[ek] <= e
    up = sorted(N for N, r in runs.items() if meets(r))
    lo = sorted(N for N, r in runs.items() if not meets(r) and (not up or N < up[0]))
    a = up[0] if up else None
    b = lo[-1] if lo else None
    ea = runs[a].get(ek) if a else None
    eb = (runs[b].get(ek) if runs[b].get("completed") else "broke") if b else None
    return a, ea, b, eb


def under(p, root):
    p, root = os.path.realpath(p), os.path.realpath(root)
    return p == root or p.startswith(root.rstrip(os.sep) + os.sep)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root-hq", required=True)
    ap.add_argument("--price-root-lq", required=True)
    ap.add_argument("--lean-root", default=os.path.join(G.MAIN, "experiments", "S5_3d", "lean_two_jobs"))
    ap.add_argument("--g1s-out", default=os.path.join(G.MAIN, "experiments", "S5_3d", "g10_stop_fix", "run_g1s"))
    a = ap.parse_args(argv)
    src = {"run_ltj2": G.jroot(os.path.join(a.lean_root, "run_ltj2")),
           "run_ltj1t": G.jroot(os.path.join(a.lean_root, "run_ltj1t")), "run_g1s": G.jroot(a.g1s_out)}
    for s in list(src.values()) + [a.price_root_hq, a.price_root_lq]:
        if under(a.out, s) or under(s, a.out):
            say("REFUSED: --out %s overlaps the read-only source %s" % (a.out, s))
            return 2
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    GR.load = light_load                                  # stored_cmp / rows_of read through the light loader
    new = GR.rows_of(src["run_g1s"], G.ARM)
    old = {}
    old.update(GR.rows_of(src["run_ltj2"], G.CONTROL_ARM))
    old.update(GR.rows_of(src["run_ltj1t"], G.CONTROL_ARM))
    say("rows: new %d, old %d" % (len(new), len(old)))
    out_rows, md = [], []
    sanity = dict(SANITY, result="NOT RUN")
    md += ["# Equal error now: g10 new rule (g10s_plain) and old rule (g10_plain) vs the STORED competitor runs", "",
           "Exact integer pairs only (N* meets, N* - 1 stored and misses or broke). Costs in f-eq at the locked L40S "
           "prices (bn.price_row), start excluded; the g10 start ramp in its own column. No competitor was run. "
           "Built %s UTC." % time.strftime("%Y-%m-%d %H:%M", time.gmtime()), ""]
    for case, d in G.CASES.items():
        jr = src[d["run"]]
        pr = a.price_root_hq if d["job"] == "2" else a.price_root_lq
        Ns = sorted({N for (c, N) in list(new) + list(old) if c == case and (c, N) in new}, reverse=True)
        if not Ns:
            md += ["## %s: no new-rule rows" % case, ""]
            continue
        any_row = new.get((case, Ns[0]))
        win = int(any_row.get("window_h_rk3") or G.H.WINDOW)
        st = GR.stored_cmp(jr, case, win)
        stab = {s: stability(jr, s, case, win) for s in ("rk3", "rk4")}
        say("%s (window %d): stored %s; stability %s" % (case, win, {s: len(v) for s, v in st.items()},
                                                      {s: (v or {}).get("N_lim") for s, v in stab.items()}))
        md += ["## %s (window %d h_RK3; competitors from %s)" % (case, win, d["run"]), "",
               "Stored cold runs: %s. Stability limits: %s." % (
                   ", ".join("%s %d" % (s.upper(), len(st[s])) for s in COMPS),
                   ", ".join("%s N_lim %s (dt/h %s)" % (s.upper(), (stab[s] or {}).get("N_lim", "none stored"),
                                                         GR.g((stab[s] or {}).get("dt_lim_over_h_rk3"), "%.4g"))
                             for s in ("rk3", "rk4"))), ""]
        pcache = {}

        def cprice(s, N):
            if (s, N) not in pcache:
                pcache[(s, N)] = price(full_load(st[s][N]["_path"]), pr)
            return pcache[(s, N)]
        for nm, ek, gk in NORMS:
            md += ["### %s" % nm, "",
                   "| N | dt/h | rule | g10 err | g10 f-eq | start | " + " | ".join(
                       "%s N* / f-eq / ratio" % s.upper() for s in COMPS) + " |", "|" + "---|" * (6 + len(COMPS))]
            for N in Ns:
                for rule, arm in RULES:
                    rr = (new if rule == "new" else old).get((case, N))
                    if rr is None:
                        md.append("| %d | - | %s | no row | | | %s |" % (N, rule, " | ".join("-" for _ in COMPS)))
                        continue
                    full = full_load(rr["_path"])
                    p = price(full, pr)
                    del full
                    e = rr.get(ek)
                    cells = []
                    for s in COMPS:
                        row = dict(case=case, N=N, dt_over_h_rk3=rr.get("dt_over_h_rk3"), rule=rule, arm_id=rr.get("arm_id"),
                                   norm=nm, g10_err=e, g10_completed=rr.get("completed"), g10_feq_head=p["head"],
                                   g10_feq_start=p["start"], g10_feq_total=p["total"], g10_cost_status=p["status"],
                                   g10_price_table=p["table"], comparator=s, n_stored=len(st[s]),
                                   stab_N_lim=(stab.get(s) or {}).get("N_lim"),
                                   stab_dt_lim_over_h_rk3=(stab.get(s) or {}).get("dt_lim_over_h_rk3"))
                        if not st[s]:
                            row.update(status="no stored runs")
                            cells.append("no stored runs")
                        elif not (rr.get("completed") and fin(e)):
                            row.update(status="g10 row not completed")
                            cells.append("g10 broke")
                        else:
                            m = GR.eq_search(st[s], e, ek)
                            if m["status"] == "bracketed":
                                Ns_, Nm = m["N_star"], m["N_star_minus_1"]
                                why = gate(rr, [st[s][Ns_], st[s][Nm]], ek, gk)
                                if why:
                                    row.update(status="REFUSED", refusal="; ".join(why)[:400], N_star=Ns_)
                                    cells.append("REFUSED (%s)" % why[0][:60])
                                else:
                                    cp = cprice(s, Ns_)
                                    rat = (p["head"] / cp["head"]) if (fin(p["head"]) and fin(cp["head"]) and
                                                                      cp["head"] > 0) else None
                                    row.update(status="bracketed", N_star=Ns_, err_N_star=m["err_N_star"],
                                               N_star_minus_1=Nm, err_N_star_minus_1=m["err_N_star_minus_1"],
                                               broke_N_star_minus_1=m["broke_N_star_minus_1"],
                                               non_monotone_below=json.dumps(m["non_monotone_below"]),
                                               cmp_feq_head=cp["head"], cmp_feq_start=cp["start"],
                                               cmp_cost_status=cp["status"], cmp_price_table=cp["table"], ratio=rat,
                                               cmp_dt_over_h_rk3=st[s][Ns_].get("dt_over_h_rk3"))
                                    cells.append("%d / %s / %s%s" % (Ns_, GR.g(cp["head"], "%.4g"), GR.g(rat, "%.3f"),
                                                                     " NONMONO" if m["non_monotone_below"] else ""))
                                    if (case, N, rule, s, nm) == (SANITY["case"], SANITY["N"], SANITY["rule"],
                                                                  SANITY["comp"], SANITY["norm"]):
                                        sanity.update(got_N_star=Ns_, got_e_arm=e,
                                                      result="PASS" if Ns_ == SANITY["N_star"] else "FAIL")
                            else:
                                na, ea, nb, eb = nearest(st[s], e, ek)
                                row.update(status="not bracketed", N_above=na, err_above=ea, N_below=nb, err_below=eb)
                                cells.append("not bracketed (above %s: %s; below %s: %s)" % (
                                    na, GR.g(ea), nb, GR.g(eb) if eb != "broke" else "broke"))
                            if (case, N, rule, s, nm) == (SANITY["case"], SANITY["N"], SANITY["rule"], SANITY["comp"],
                                                          SANITY["norm"]) and m["status"] != "bracketed":
                                sanity.update(got=m["status"], result="FAIL")
                        out_rows.append(row)
                    md.append("| %d | %s | %s | %s | %s | %s | %s |" % (
                        N, GR.g(rr.get("dt_over_h_rk3"), "%.4g"), rule, GR.g(e) + ("" if rr.get("completed") else
                                                                                 " BROKE"),
                        GR.g(p["head"], "%.4g"), GR.g(p["start"], "%.4g"), " | ".join(cells)))
            md.append("")
    md += ["## Sanity test", "", "old-rule g10 TGC_64 N 1821 rel l2 vs ARK4 cold: want N* 5604; %s" % json.dumps(sanity), ""]
    with open(os.path.join(a.out, "md", "EQERR_NOW.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    keys = []
    for r in out_rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(a.out, "csv", "eqerr_now.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys or ["empty"])
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    with open(os.path.join(a.out, "sanity.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sanity, fh, indent=1)
    say("wrote md/EQERR_NOW.md, csv/eqerr_now.csv (%d cells); sanity %s" % (len(out_rows), sanity["result"]))
    return 0 if sanity["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
