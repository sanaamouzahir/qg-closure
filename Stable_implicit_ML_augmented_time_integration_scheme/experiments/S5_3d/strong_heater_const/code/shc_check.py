"""shc_check.py -- the dry run's triple check (no jax): reads what the dry-run stages WROTE and prints, for every quantity
the SHC job claims to record, PRESENT / ABSENT / NOT EXERCISED with the file / key and the value seen.
    python -B shc.py checktable --dry-root R --out O --case-root CR [--price-root P] [--fluxcheck-root FC]
                                [--setup-dry-root SD] --require D,E,G
--require: the stages that RAN (D = LJC_DRY setup, E = fluxcheck, G = the small real run: setup, ref, both arms, the
four comparators, report).  A quantity of a required stage that is absent -> ABSENT and exit 1; a quantity of a stage
not run -> NOT EXERCISED; a quantity the tiny run cannot produce (e.g. pieces without a fallback) -> NOT EXERCISED with
the reason, never a pass."""
import argparse
import glob
import json
import math
import os

CAMP = "halves_fullT_vs_ark3_3d"
CASE = "SHC_64"
ARMS = ("g10_plain", "g10s_plain")
COMPS = ("rk3", "rk4", "ark3", "ark4")
NORMS = ("rel_l2", "scheme")


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load(p):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError, TypeError):
        return None


def dig(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


class T:
    def __init__(self, req):
        self.req, self.rows, self.absent = set(req), [], 0

    def q(self, stage, what, where, val, ok, why_notex=None):
        """ok True -> PRESENT; ok False -> ABSENT if the stage ran, NOT EXERCISED otherwise; why_notex -> NOT EXERCISED"""
        if why_notex:
            st = "NOT EXERCISED: " + why_notex
        elif stage not in self.req:
            st = "NOT EXERCISED: stage %s not run" % stage
        elif ok:
            st = "PRESENT"
        else:
            st = "ABSENT"
            self.absent += 1
        self.rows.append((stage, what, where, str(val)[:100], st))

    def show(self):
        w = [max(len(r[i]) for r in self.rows) for i in range(4)]
        print("%-*s | %-*s | %-*s | %-*s | status" % (w[0], "st", w[1], "quantity", w[2], "file : key", w[3], "value seen"))
        for r in self.rows:
            print("%-*s | %-*s | %-*s | %-*s | %s" % (w[0], r[0], w[1], r[1], w[2], r[2], w[3], r[3], r[4]))


def setup_checks(t, stage, rec, where):
    icn = dig(rec, "ic_numbers") or {}
    t.q(stage, "IC background p, T", where + ":ic_numbers.background", (dig(icn, "background", "p"), dig(icn, "background", "T")),
        fin(dig(icn, "background", "p")) and fin(dig(icn, "background", "T")))
    t.q(stage, "IC core p, T", where + ":ic_numbers.core", (dig(icn, "core", "p"), dig(icn, "core", "T")),
        fin(dig(icn, "core", "p")) and fin(dig(icn, "core", "T")))
    for k in ("sound_speed", "kappa", "thermal_diffusivity"):
        t.q(stage, "IC %s min / max" % k, where + ":ic_numbers.%s" % k, (dig(icn, k, "min"), dig(icn, k, "max")),
            fin(dig(icn, k, "min")) and fin(dig(icn, k, "max")))
    t.q(stage, "h_RK3 / stored H1_64 h_rk3", where + ":ic_numbers.h_rk3_over_stored_H1_64", icn.get("h_rk3_over_stored_H1_64"),
        fin(icn.get("h_rk3_over_stored_H1_64")))
    t.q(stage, "h_RK3 (+repr)", where + ":h_rk3, h_rk3_repr", (dig(rec, "h_rk3"), dig(rec, "h_rk3_repr")),
        fin(dig(rec, "h_rk3")) and repr(float(dig(rec, "h_rk3") or 0)) == dig(rec, "h_rk3_repr"))
    t.q(stage, "h_RK3 FIXED = stored H1_64 h (Sanaa 8 Nov); u(0) h recorded", where + ":h_rule, h_rk3, h_rk3_measured_u0",
        (dig(rec, "h_rule"), dig(rec, "h_rk3"), dig(rec, "h_rk3_measured_u0")),
        dig(rec, "h_rule") == "fixed_stored_H1_64" and dig(rec, "h_rk3") == 1.1148977326439335e-05
        and fin(dig(rec, "h_rk3_measured_u0")))
    wr = dig(rec, "dry_override", "window_rule") or dig(rec, "window_rule") or {}
    t.q(stage, "window W = 3393 h_RK3 exactly", where + ":window_rule.W (setup's)", wr.get("W"), wr.get("W") == 3393)
    t.q(stage, "window (T_phys / h_RK3)", where + ":window_rule (setup's)", (wr.get("W"), wr.get("T_phys")),
        isinstance(wr.get("W"), int) and fin(wr.get("T_phys")))
    tab = dig(rec, "dry_override", "rung_table") or dig(rec, "rung_table") or []
    t.q(stage, "rungs + acoustic CFL (setup's table)", where + ":rung_table[].N, acoustic_cfl",
        [(r.get("N"), round(r.get("acoustic_cfl") or 0, 3)) for r in tab][:8],
        bool(tab) and all(fin(r.get("acoustic_cfl")) and isinstance(r.get("N"), int) for r in tab))
    t.q(stage, "heater buffer verified", where + ":heater.verified", dig(rec, "heater", "verified"),
        dig(rec, "heater", "verified") is True)
    t.q(stage, "start check (finite, rho, p > 0)", where + ":ic_checks.start", (dig(rec, "ic_checks", "start", "rho_min"),
        dig(rec, "ic_checks", "start", "p_min")), (dig(rec, "ic_checks", "start", "rho_min") or 0) > 0 and
        (dig(rec, "ic_checks", "start", "p_min") or 0) > 0)
    t.q(stage, "start rule half2, t0 0", where + ":start_rule, t0", (dig(rec, "start_rule"), dig(rec, "t0")),
        dig(rec, "start_rule") == "half2" and dig(rec, "t0") == 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--case-root", required=True)
    ap.add_argument("--price-root", default=None)
    ap.add_argument("--setup-dry-root", default=None)
    ap.add_argument("--fluxcheck-root", default=None)
    ap.add_argument("--lamprobe-root", default=None)
    ap.add_argument("--require", default="")
    a = ap.parse_args(argv)
    t = T([x for x in a.require.split(",") if x])
    J = os.path.join(a.out, "json", CAMP)
    # ---- D: LJC_DRY setup (setup_dry.json)
    sd = load(os.path.join(a.setup_dry_root, CASE, "setup_dry.json")) if a.setup_dry_root else None
    setup_checks(t, "D", sd or {}, "D setup_dry.json")
    # ---- E: fluxcheck (smooth flux + spos at u(0))
    fc = load(os.path.join(a.fluxcheck_root, "fluxcheck_%s.json" % CASE)) if a.fluxcheck_root else None
    fc = fc or {}
    t.q("E", "smooth flux d at u(0)", "fluxcheck:d_repr", fc.get("d_repr"), bool(fc.get("d_repr")))
    t.q("E", "flux patch active (f, J f, hvp changed)", "fluxcheck:install.label", dig(fc, "install", "label"),
        dig(fc, "install", "label") == "PASS")
    t.q("E", "spos sigma 0.5 installed", "fluxcheck:spos.sigma", dig(fc, "spos", "sigma"), dig(fc, "spos", "sigma") == 0.5)
    pr = fc.get("probe_at_u0") or {}
    t.q("E", "f finite with smooth flux + spos at u(0)", "fluxcheck:f_finite_smooth, probe finite_f",
        (fc.get("f_finite_smooth"), pr.get("finite_f")), fc.get("f_finite_smooth") is True and pr.get("finite_f") == 1.0)
    t.q("E", "min rho / min p / faces theta<1 at u(0)", "fluxcheck:probe_at_u0", (pr.get("rho_min"), pr.get("p_min"),
        pr.get("faces_theta_lt_1")), fin(pr.get("rho_min")) and fin(pr.get("p_min")) and fin(pr.get("faces_theta_lt_1")))
    # ---- L: lamprobe (record only)
    lp = (load(os.path.join(a.lamprobe_root, "lamprobe_%s.json" % CASE)) if a.lamprobe_root else None) or {}
    pts = lp.get("lambda_points") or []
    t.q("L", "lambda_max at u0 / warm-up end / mid / T", "lamprobe:lambda_points[].lambda_max",
        [(x.get("where", "")[:12], x.get("lambda_max")) for x in pts], len(pts) >= 1 and all(fin(x.get("lambda_max")) for x in pts))
    t.q("L", "lambda h/2, h/4, h/8 vs 2.51", "lamprobe:lambda_points[].lam_h_over_k, any_leg_exceeds_bound",
        ([round(x.get("lam_h_over_2") or 0, 3) for x in pts], lp.get("any_leg_exceeds_bound")),
        bool(pts) and isinstance(lp.get("any_leg_exceeds_bound"), dict))
    t.q("L", "min rho / min p / core T max over warm-up + window", "lamprobe:rho_min, p_min, T_max_core",
        (lp.get("rho_min"), lp.get("p_min"), lp.get("T_max_core"), lp.get("completed")),
        fin(lp.get("rho_min")) and fin(lp.get("p_min")) and fin(lp.get("T_max_core")))
    # ---- G: the small real run
    rec = load(os.path.join(a.case_root, CASE, "setup.json")) or {}
    setup_checks(t, "G", rec, "G setup.json")
    t.q("G", "dry window override recorded", "setup.json:dry_override", dig(rec, "dry_override", "window"),
        "dry_override" in rec)
    rr = load(os.path.join(J, "reference", "%s.json" % CASE)) or {}
    t.q("G", "reference complete", "reference:complete", rr.get("complete"), rr.get("complete") is True)
    t.q("G", "smooth flux d (frozen, window start)", "reference:smooth_flux.d_repr", dig(rr, "smooth_flux", "d_repr"),
        bool(dig(rr, "smooth_flux", "d_repr")))
    t.q("G", "smooth positivity sigma (ref process)", "reference:smooth_flux.install.smooth_positivity",
        dig(rr, "smooth_flux", "install", "smooth_positivity", "sigma") or dig(rr, "smooth_flux", "install", "smooth_positivity"),
        bool(dig(rr, "smooth_flux", "install", "smooth_positivity")))
    t.q("G", "flux patch check label", "reference:smooth_flux.install.label", dig(rr, "smooth_flux", "install", "label"),
        dig(rr, "smooth_flux", "install", "label") in ("PASS", "FAIL"))
    t.q("G", "warm-up 48 h_RK3", "reference:start.warm_h_rk3", dig(rr, "start", "warm_h_rk3"),
        dig(rr, "start", "warm_h_rk3") == 48)
    t.q("G", "reference legs h/4, h/8, h/2 (walls)", "reference:wall_h4_s, wall_h8_s, wall_h2_s",
        (rr.get("wall_h4_s"), rr.get("wall_h8_s"), rr.get("wall_h2_s")),
        all(fin(rr.get(k)) for k in ("wall_h4_s", "wall_h8_s", "wall_h2_s")))
    t.q("G", "self-convergence verdict", "reference:self_convergence.verdict", dig(rr, "self_convergence", "verdict"),
        bool(dig(rr, "self_convergence", "verdict")))
    rm = load(os.path.join(J, "ltj_ref_monitor", "%s.json" % CASE)) or {}
    ck = rm.get("ltj_ckpt") or {}
    t.q("G", "reference checkpoints written", "ltj_ref_monitor:ltj_ckpt (dir, writes)", (ck.get("dir"), ck.get(
        "writes_this_process")), bool(ck.get("dir")) and (ck.get("writes_this_process") or 0) > 0)
    rs = load(os.path.join(J, "ltj_ref_resume", "%s.json" % CASE)) or {}
    t.q("G", "checkpoint resume record (+ folder deleted)", "ltj_ref_resume:checkpoint_dir", rs.get("checkpoint_dir"),
        bool(rs.get("checkpoint_dir")) and not os.path.isdir(rs.get("checkpoint_dir") or "/nonexistent_x"))
    bp = rm.get("by_phase") or {}
    t.q("G", "reference per-step monitor by phase", "ltj_ref_monitor:by_phase", sorted(bp), "warm_up" in bp and len(bp) >= 4)
    t.q("G", "reference min rho / min p / theta census", "ltj_ref_monitor:rho_min, p_min, steps_with_theta_lt_1",
        (rm.get("rho_min"), rm.get("p_min"), rm.get("steps_with_theta_lt_1")),
        fin(rm.get("rho_min")) and fin(rm.get("p_min")) and isinstance(rm.get("steps_with_theta_lt_1"), int))
    # both arms
    for arm in ARMS:
        ps = sorted(p for p in glob.glob(os.path.join(J, "runs", arm + "*", "%s_N*.json" % CASE))
                    if not p.endswith((".error.json", ".attempts.json")))
        rows = [r for r in (load(p) for p in ps) if r and str(r.get("arm_id", "")).split("__")[0] == arm]
        t.q("G", "%s rows" % arm, "runs/%s*/%s_N*.json" % (arm, CASE), [r.get("N") for r in rows], len(rows) >= 1)
        for r in rows:
            tag = "%s N %s" % (arm, r.get("N"))
            so, lm = r.get("scheme_options") or {}, r.get("lean_monitor") or {}
            sd_ = r.get("steps_detail") or []
            pcs = [p for s in sd_ for p in (s.get("pieces") or [])]
            atts = [x for s in sd_ for x in (s.get("attempts") or [])]
            want = "g10s" if arm == "g10s_plain" else "g10"
            t.q("G", "[%s] preset" % tag, "scheme_options.preset", so.get("preset"), so.get("preset") == want)
            t.q("G", "[%s] status / errors both norms" % tag, "status, err_T_rel_l2, err_T_scheme_norm",
                (r.get("status"), r.get("err_T_rel_l2"), r.get("err_T_scheme_norm")),
                fin(r.get("err_T_rel_l2")) and fin(r.get("err_T_scheme_norm")) or bool(r.get("guard_break")))
            t.q("G", "[%s] dt, dt/h_RK3, acoustic CFL" % tag, "dt, dt_over_h_rk3, acoustic_cfl_max",
                (r.get("dt"), r.get("dt_over_h_rk3"), r.get("acoustic_cfl_max")),
                fin(r.get("dt")) and fin(r.get("dt_over_h_rk3")) and fin(r.get("acoustic_cfl_max")))
            t.q("G", "[%s] passes per step" % tag, "passes_per_step", r.get("passes_per_step"), bool(r.get("passes_per_step")))
            t.q("G", "[%s] fallbacks" % tag, "nsubfb", r.get("nsubfb"), isinstance(r.get("nsubfb"), int))
            t.q("G", "[%s] full-step stop kinds" % tag, "steps_detail[].stop", sorted({str(s.get("stop")) for s in sd_}),
                bool(sd_) and any(s.get("stop") is not None for s in sd_))
            if arm == "g10s_plain":
                fk = r.get("floor_knobs") or {}
                t.q("G", "[%s] unified stop in force" % tag, "floor_knobs.stop_unified, newton_tol, piece_floor",
                    (fk.get("stop_unified"), fk.get("newton_tol"), fk.get("piece_floor")),
                    fk.get("stop_unified") == "on" and fk.get("newton_tol") == 1e-10 and fk.get("piece_floor") == 1e-10)
                t.q("G", "[%s] e_ref_src (attempts)" % tag, "steps_detail[].attempts[].e_ref_src",
                    sorted({str(x.get("e_ref_src")) for x in atts}), bool(atts) and all(
                        x.get("e_ref_src") in ("full_step", "piece", "none") for x in atts))
                if pcs:
                    t.q("G", "[%s] piece stop kinds + e_ref_src" % tag, "..pieces[].stop_kind, e_ref_src",
                        (sorted({str(p.get("stop_kind")) for p in pcs}), sorted({str(p.get("e_ref_src")) for p in pcs})),
                        all(p.get("e_ref_src") in ("full_step", "piece", "none") for p in pcs))
                else:
                    t.q("G", "[%s] piece stop kinds + e_ref_src" % tag, "..pieces[]", 0, False,
                        why_notex="no fallback in the tiny low-q run (pieces exercised by g1s armsmoke on TGV16)")
            t.q("G", "[%s] per-step min rho / min p" % tag, "lean_monitor.rho_min, p_min", (lm.get("rho_min"), lm.get("p_min")),
                fin(lm.get("rho_min")) and fin(lm.get("p_min")))
            t.q("G", "[%s] theta<1 census, finite flags" % tag, "lean_monitor.steps_with_theta_lt_1, all_finite",
                (lm.get("steps_with_theta_lt_1"), lm.get("all_finite")),
                isinstance(lm.get("steps_with_theta_lt_1"), int) and isinstance(lm.get("all_finite"), bool))
            t.q("G", "[%s] monitor series saved" % tag, "lean_monitor.series.saved", dig(lm, "series", "saved"),
                dig(lm, "series", "saved") is True)
            t.q("G", "[%s] smooth positivity sigma 0.5 / flux d" % tag, "smooth_positivity.installed, smooth_flux.d_repr",
                (dig(r, "smooth_positivity", "installed"), dig(r, "smooth_flux", "d_repr")),
                dig(r, "smooth_positivity", "installed") == 0.5 and dig(r, "smooth_flux", "d_repr") == dig(rr, "smooth_flux", "d_repr"))
            if r.get("guard_break"):
                t.q("G", "[%s] guard BREAK row" % tag, "guard_break, broke_reason", r.get("broke_reason"), True)
    nb = 0
    for p in glob.glob(os.path.join(J, "runs", "*", "%s_N*.json" % CASE)):
        nb += int(bool((load(p) or {}).get("guard_break")))
    t.q("G", "guard BREAK rows", "runs/*:guard_break", nb, True, why_notex=None if nb else
        "no non-finite state in the tiny run (the guard is exercised by test_ltj / ltj selftest)")
    # comparators: runs + equal-error matches (both arms x both norms)
    m_all = []
    for p in glob.glob(os.path.join(J, "**", "%s_N*.json" % CASE), recursive=True):
        m = load(p)
        if m and "N_star" in m and m.get("case") == CASE:
            m_all.append((p, m))
    for s in COMPS:
        runs = [p for p in glob.glob(os.path.join(J, "cmp", s, "%s__T*" % CASE, "N*.json"))] if s != "ark3" else \
            [p for p in glob.glob(os.path.join(J, "ark3", "%s*" % CASE, "N*.json"))]
        t.q("G", "%s runs" % s.upper(), "cmp|ark3/%s/..." % s, len(runs), len(runs) >= 1)
        if s in ("rk3", "rk4"):
            st = glob.glob(os.path.join(J, "cmp", s, "%s__T*__stability.json" % CASE))
            t.q("G", "%s stability record (N_lim)" % s.upper(), "cmp/%s/*__stability.json" % s,
                (load(st[0]) or {}).get("N_star") if st else None, bool(st))
        for arm in ARMS:
            for norm in NORMS:
                hit = [m for p, m in m_all if str(m.get("arm_id", "")).split("__")[0] == arm and (
                    m.get("comparator") == s or (s == "ark3" and m.get("ark3_variant") is not None and m.get(
                        "comparator") is None)) and (m.get("norm") or "rel_l2") == norm]
                t.q("G", "%s equal-error vs %s (%s)" % (s.upper(), arm, norm), "cmpmatch|match*: N_star, verdict",
                    [(m.get("N_arm"), m.get("N_star"), str(m.get("verdict"))[:20]) for m in hit][:3], len(hit) >= 1)
    # prices / f-eq / start excluded / report
    pt = glob.glob(os.path.join(a.price_root or "/nonexistent_x", CASE, "N64", "csv", "prices3d_*.csv"))
    t.q("G", "price table (in-job, ljc.prices)", "prices/%s/N64/csv/*.csv" % CASE, pt[:1], bool(pt),
        why_notex=None if a.price_root else "no --price-root")
    rows_csv = os.path.join(a.out, "csv", "foc_rows.csv")
    fe = []
    if os.path.exists(rows_csv):
        import csv
        fe = [(x.get("arm_id"), x.get("N"), x.get("feq_headline"), x.get("feq_start"), x.get("feq_total"))
              for x in csv.DictReader(open(rows_csv, encoding="utf-8"))]
    t.q("G", "f-eq per arm row (headline, start, total)", "csv/foc_rows.csv", fe[:2], bool(fe) and all(
        x[2] not in (None, "", "not recorded") for x in fe), why_notex=None if pt else "no price table (prices stage off)")
    t.q("G", "start excluded (headline = total - start)", "csv/foc_rows.csv feq_start", [x[3] for x in fe][:3],
        bool(fe) and all(x[3] not in (None, "", "not recorded") for x in fe),
        why_notex=None if pt else "no price table (prices stage off)")
    for md in ("SMOOTH_FLUX_CMP.md", "LEAN_CHECKS.md", "SHC_BOTH_ARMS.md"):
        t.q("G", "report md/%s" % md, "md/%s" % md, os.path.exists(os.path.join(a.out, "md", md)),
            os.path.exists(os.path.join(a.out, "md", md)))
    t.show()
    print("== checktable: %d quantities, %d PRESENT, %d ABSENT, %d NOT EXERCISED" % (
        len(t.rows), sum(1 for r in t.rows if r[4] == "PRESENT"), t.absent,
        sum(1 for r in t.rows if r[4].startswith("NOT EXERCISED"))))
    return 1 if t.absent else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
