"""E8 report (pure python + numpy, no jax: safe on the login node).  Called by the driver after every group and by the
chain at job end; manual:  python e8_report.py
Writes report/E8_report_tables.md (+ .json): the instructions' Section-5 tables, numbers only, and
report/E8_per_step.md: every march's per-step log (instructions 0.6) with the E7 reference columns where they exist.
Inputs read at run time (read-only): E8 entries (results/entries, results/smoke/entries) and per-step files;
E7 task-C spectra entries (E7 results/entries/E7Z__*.json); E7 reference runs E7B50 (50-step baseline: today's scheme,
exact-L predictor tau_P 1e-6, e_est stop rule, heat-only M, weak heater 128^3 20x) and E7X (its 10-step twin).
Every number goes through fmt(): non-finite prints as nan/inf, missing as '-' (lesson L016)."""
import glob
import json
import math
import os
from datetime import datetime, timezone

import numpy as np

import e8_paths as P
import e8_formulas as FM

MARCH_KINDS = ("MARCH",)
COORD_E7C = "coordinator summary of E7 task C (per RK3 step, max|z_N|): Taylor-Green 64^3 0.11 (FD) / 0.18 (AD); " \
            "Taylor-Green 128^3 0.052; blast 64^3 0.36; blast 128^3 0.155; weak heater 0.0114 / 0.0058; strong heater " \
            "0.0019 / 0.00095 (printed for cross-checking the numbers computed below from the E7Z entries)"
DEVIATIONS = [
    "(a) Order gate with kappa_0/100: dt multiples are of the ORIGINAL case's RK3 step h_RK3 (not recomputed for "
    "kappa_0/100).  End time t0 + 64 h_RK3 for every dt (the start step u_{n-1} -> u_n is refined RK3, then 63/31/15/7 "
    "scheme steps), so 'same end time' holds; the largest dt makes 8 intervals.  Reference = RK3 at h/8 with Richardson "
    "(p = 3) against h/4.  Run twice: S0 (the march setting) and T9 (|G| <= 1e-9 |G0|, cap 50); the order is read from "
    "T9 because the 1e-6-relative stop leaves a per-step solve error ~1e-6 |G(u^P)| that can exceed the truncation "
    "error at dt = h_RK3 (laptop mock: 2e-9 vs 6e-12).",
    "(b) Linear sound wave (kappa_0 = 0): M is relative to the wave case's own RK3 step, acoustic-limited, defined as "
    "0.9 dx / max(|u_i| + c).  '64^3, one wavelength along x with 16 cells per wavelength' read as mode kx = 4 "
    "(16 cells per wavelength, 4 wavelengths in the box).  Background (rho, p) = means of the Taylor-Green 64^3 "
    "state, its case/numerics with kappa set to 0.  The wave's z at 1x = the Ritz pair of a 2-step Arnoldi on "
    "h (J - L) started from the wave perturbation.  Amplitude = |Fourier coefficient| of the y,z-averaged density "
    "perturbation at kx = 4.",
    "Conduction test: background (T, p) = medians of the weak heater 64^3 state, its case/numerics with the heater "
    "forcing switched off; RK3 conduction step = 0.9 x 2.51 / |lambda_max(J_G)| (power iteration); if the acoustic "
    "step 0.9 dx/c_max is smaller, it is used and flagged.",
    "S0 floor: the floor is registered at the first stall (a pass with |G_k| >= 0.9 |G_{k-1}|) as the smallest |G| so "
    "far; a step that stops on 10 x floor with floor > 1e-4 |G(u^0)| is flagged 'stalled' and, like a capped step, "
    "excluded from the verdict and listed.",
    "Capped = the outer cap (10 passes) reached without the stop rule firing, OR any pass whose FGMRES ended at 100 "
    "inner iterations unconverged.",
    "Predictor: FGMRES(10) on the energy-row reduction, right-preconditioned by the energy-row Jacobi-CG of "
    "(I - (2/3) dt L_kappa) at tau_CG = 1e-3 (the E7 exact-L predictor was unpreconditioned GMRES(10) at tau_P 1e-6).",
    "Predictor-out-of-the-answer gate: outer cap raised to 50 for the 1e-9 solve (tau_in 1e-3).",
    "Controls (today's scheme) use the same exact-L predictor (preconditioned, tau_P 1e-3) and the S0 stop rule; the "
    "E7 50-step baseline (tau_P 1e-6, e_est rule) is shown as a separate reference column, not as the control.",
    "Cost arms S1/S2 (SPEC.md) use tau_in = 1e-2 (SPEC.md), each its own line; S2 at step 1 uses the start history's "
    "Ndot_n (nodes 0,0,-1,-1,-2; one f outside the step), from step 2 on N_{n-2} (nodes 0,0,-1,-2,-3).",
    "Fractional multiples (M = 1.5, 0.5): the RK3 reference marches ceil(M) substeps of dt/ceil(M) per step "
    "(<= h_RK3); integer M uses h_RK3 exactly, as E7.",
    "Split baseline: Strang splitting conduction(dt/2) - RK3 flow(dt) - conduction(dt/2); conduction = two-stage "
    "L-stable SDIRK on the internal energy with rho, m frozen and kappa frozen at the substep start (linear "
    "energy-row problem), each stage one Jacobi-CG solve at tau_CG 1e-6; acoustic dt = 0.9 min dx / max(|u_i| + c), "
    "recomputed every step, last step clipped to the end time.",
    "Mode-family table: the family of E7b (z_L = s^2 z_L,ext, z_N = s z_N,j, s in [0.005, 1], 200 points) built from the "
    "E7 task-C Ritz values (all Ritz values of the FD operators dt (J - L) and dt L at 1x), scaled by M.",
]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fmt(x, f="%.3e"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return str(x) if not math.isfinite(x) else f % x
    return str(x)


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def entry(eid, sub=""):
    d = os.path.join(P.E8, "results", sub, "entries") if sub else os.path.join(P.E8, "results", "entries")
    return P.load_json(P.entry_path(eid, d))


def steps_of(eid, sub=""):
    ent = entry(eid, sub)
    if ent is not None and isinstance(ent.get("row", {}).get("steps"), list):
        return "entry", ent["row"].get("status"), ent["row"]["steps"], ent
    sd = os.path.join(P.E8, "results", sub, "steps", P.safe_name(eid)) if sub else P.steps_dir(eid)
    out = []
    for f in sorted(glob.glob(os.path.join(sd, "step_*.json"))):
        d = P.load_json(f)
        if d:
            out.append(d["rec"])
    return ("steps-files" if out else "none"), (None if ent is None else ent.get("row", {}).get("status")), out, ent


def e7_steps(eid):
    d = P.load_json(P.entry_path(eid, P.E7_ENTRIES))
    if d is not None and isinstance(d.get("row", {}).get("steps"), list):
        return {s["step"]: s for s in d["row"]["steps"]}, d["row"].get("status")
    out = {}
    for f in sorted(glob.glob(os.path.join(P.E7_STEPS, P.safe_name(eid), "step_*.json"))):
        x = P.load_json(f)
        if x:
            out[x["rec"]["step"]] = x["rec"]
    return out, ("in flight (steps files)" if out else "unreadable")


def e7z(state, grid):
    return P.load_json(os.path.join(P.E7_ENTRIES, "E7Z__%s_%d.json" % (state, grid)))


def zmax_1x(state, grid):
    """max |z_N| at 1x (= h_RK3 max |lambda| over ALL Ritz values) from E7 task C, FD and AD routes; z_L,ext at 1x."""
    d = e7z(state, grid)
    if d is None:
        return None
    r = d.get("row", {})
    h = r.get("h_rk3")
    out = {"h_rk3": h}
    for nm in ("N_fd", "N_jvp", "L_fd"):
        rz = (((r.get("ops") or {}).get(nm) or {}).get("arnoldi") or {}).get("all_ritz")
        if rz and fin(h):
            z = np.array([complex(a, b) for a, b in rz]) * h
            out[nm] = {"max_abs": float(np.max(np.abs(z))), "min_re": float(np.min(z.real)), "z": z}
    return out


def summarize_march(e, steps):
    fins = [s for s in steps if s.get("finite")]
    conv = [s for s in steps if s.get("converged")]
    capd = [s["step"] for s in steps if s.get("capped")]
    stl = [s["step"] for s in steps if s.get("stalled")]
    errs = [s.get("step_err") for s in steps if fin(s.get("step_err"))]
    rat = [s.get("err_ratio") for s in steps if fin(s.get("err_ratio"))]
    rat_late = [s.get("err_ratio") for s in steps if fin(s.get("err_ratio")) and s["step"] > 3]

    def mins(key, sub):
        v = [((s.get(sub) or {}).get(key)) for s in steps]
        v = [x for x in v if fin(x)]
        return min(v) if v else None
    cost = [s.get("cost_tf_counted") for s in steps if fin(s.get("cost_tf_counted"))]
    wall = [s.get("t_step_over_tf") for s in steps if fin(s.get("t_step_over_tf"))]
    nf1 = next((s for s in steps if not s.get("finite")), None)
    return {"steps": len(steps), "finite_steps": len(fins), "converged": len(conv), "capped": capd, "stalled": stl,
            "max_err": max(errs) if errs else None, "final_err": steps[-1].get("step_err") if steps else None,
            "final_step": steps[-1]["step"] if steps else None,
            "max_ratio": max(rat) if rat else None, "max_ratio_after_3": max(rat_late) if rat_late else None,
            "min_p_unext": mins("min_p", "phys_u_next"), "min_T_unext": mins("min_T", "phys_u_next"),
            "min_p_uP": mins("min_p", "phys_uP"), "min_T_uP": mins("min_T", "phys_uP"),
            "mean_cost_tf": float(np.mean(cost)) if cost else None, "mean_wall_tf": float(np.mean(wall)) if wall else None,
            "rk3_tf": 3.0 * float(e["h_mult"]), "first_nonfinite": (nf1 or {}).get("first_nonfinite"),
            "first_nonfinite_step": (nf1 or {}).get("step"),
            "inner_mean": float(np.mean([x for s in steps for x in (s.get("inner_its_per_pass") or []) if fin(x)]))
            if any(s.get("inner_its_per_pass") for s in steps) else None,
            "inner_max": max([x for s in steps for x in (s.get("inner_its_per_pass") or []) if fin(x)] or [None],
                             key=lambda v: -1 if v is None else v)}


def gate_section(J):
    L = ["## 1. Gate (instructions Section 1)", ""]
    w = entry("E8G|weights")
    if w:
        r = w["row"]
        L += ["**Weights** (status %s; worst relative difference to Section 0.2 = %s; no W_4 term in the step: %s)" % (
            r.get("status"), fmt(r.get("worst_rel_vs_instructions")), fmt(r.get("no_W4_term"))), "",
              "| numerator | power | code (12 digits) | instructions | rel. diff |", "|---|---|---|---|---|"]
        for k, rows in (r.get("table") or {}).items():
            for x in rows:
                L.append("| %s | %d | %s | %s | %s |" % (k, x["power"], x["code_12_digits"], x["instructions"],
                                                         fmt(x["rel_diff"])))
        L.append("")
    else:
        L += ["**Weights**: not recorded yet.", ""]
    o = entry("E8G|order|Q1a_128|kappa_over_100")
    if o:
        r = o["row"]
        L += ["**Order** (weak heater 128^3, kappa_0/100; status %s, read from %s)" % (r.get("status"),
                                                                                     r.get("pass_read_from")), "",
              "| solve | dt/h_RK3 | steps after start | finite | error at t0+64h | capped | stalled | mean passes |",
              "|---|---|---|---|---|---|---|---|"]
        for arm in ("T9", "S0"):
            for m, x in ((r.get("arms") or {}).get(arm, {}).get("per_dt") or {}).items():
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (arm, m, x.get("steps_after_start"), fmt(x.get("finite")),
                                                                      fmt(x.get("err_end")), x.get("n_capped"),
                                                                      x.get("n_stalled"), fmt(x.get("passes_mean"), "%.2f")))
        L += ["", "Slopes (consecutive pairs): T9 %s; S0 %s (expected >= 3.8)." % (
            [fmt(s, "%.2f") for s in r.get("slopes_T9") or []], [fmt(s, "%.2f") for s in r.get("slopes_S0") or []]), ""]
    else:
        L += ["**Order**: %s" % ("error/not recorded" if o is None else o["row"].get("status")), ""]
    L += ["**FD products vs AD** (5 random unit directions; A additivity on 5 pairs)", "",
          "| state | status | max rel J | max rel J(J) | max additivity |", "|---|---|---|---|---|"]
    for st in ("Q1a_128", "TGVr_128"):
        d = entry("E8G|fd|%s" % st)
        r = (d or {}).get("row", {})
        L.append("| %s | %s | %s | %s | %s |" % (st, r.get("status", "-"), fmt(r.get("max_J_rel")), fmt(r.get("max_JJ_rel")),
                                                 fmt(r.get("max_additivity_rel"))))
    d = entry("E8G|pred|Q1a_128|x20")
    r = (d or {}).get("row", {})
    L += ["", "**Predictor out of the answer** (weak heater 128^3, 20x, |G| <= 1e-9 |G0|): status %s; "
          "|u(a) - u(b)|/|u(a)| = %s, |u(a) - u(c)|/|u(a)| = %s" % (r.get("status", "-"), fmt(r.get("rel_diff_a_b")),
                                                                     fmt(r.get("rel_diff_a_c"))), "",
          "| predictor | status | passes | final G/G0 | inner its per pass | capped |", "|---|---|---|---|---|---|"]
    for k, x in (r.get("runs") or {}).items():
        L.append("| %s | %s | %s | %s | %s | %s |" % (k, x.get("status"), x.get("passes"), fmt(x.get("G_final_over_G0")),
                                                      x.get("inner_its_per_pass"), fmt(x.get("capped"))))
    src, st3, s3, _ = steps_of("E8G3|Q1a_128|x20|new-S0|n3")
    L += ["", "**Three-step march** (weak heater 128^3, 20x, S0): run status %s; " % st3 +
          "; ".join("step %d: finite %s, converged %s, passes %s, error %s" % (
              s["step"], fmt(s.get("finite")), fmt(s.get("converged")), s.get("passes"), fmt(s.get("step_err")))
              for s in s3), ""]
    L += ["**Acoustic extremes and cap lists** (max |z_N| at 1x from E7 task C, all Ritz values; Ritz residual of the "
          "extreme pair from the E8 40-vector Arnoldi)", "", COORD_E7C, "",
          "| state | E7 FD max|z_N| 1x | E7 AD max|z_N| 1x | E8 FD extreme |z| | E8 rel. Ritz residual | E8 AD extreme |z| "
          "| E8 AD rel. residual | M inside cap (<= 2) | M at cap (<= 3) | Section-2 multiples: inside / at / past |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    caps = {}
    planned = {}
    for e in P.march_entries():
        if e["kind"] == "MARCH":
            planned.setdefault((e["state"], e["grid"]), set()).add(float(e["h_mult"]))
    for st, g in (("TGVr", 64), ("TGVr", 128), ("B2", 64), ("B2", 128), ("Q1a", 64), ("Q1a", 128), ("H1", 64),
                  ("H1", 128)):
        z = zmax_1x(st, g) or {}
        a = entry("E8G|arn|%s" % P.sg(st, g))
        ar = ((a or {}).get("row") or {}).get("routes") or {}
        zfd = (z.get("N_fd") or {}).get("max_abs")
        zad = (z.get("N_jvp") or {}).get("max_abs")
        zz = max([x for x in (zfd, zad, (ar.get("FD") or {}).get("extreme_abs"), (ar.get("AD") or {}).get("extreme_abs"))
                  if fin(x)] or [None], key=lambda v: -1 if v is None else v)
        caps[P.sg(st, g)] = zz
        Ms = sorted(planned.get((st, g), []))
        cls = "-"
        if fin(zz) and zz > 0 and Ms:
            ins = [m for m in Ms if m * zz <= 2]
            at = [m for m in Ms if 2 < m * zz <= 3]
            past = [m for m in Ms if m * zz > 3]
            cls = "%s / %s / %s" % (ins, at, past)
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            P.sg(st, g), fmt(zfd), fmt(zad), fmt((ar.get("FD") or {}).get("extreme_abs")),
            fmt((ar.get("FD") or {}).get("extreme_rel_residual")), fmt((ar.get("AD") or {}).get("extreme_abs")),
            fmt((ar.get("AD") or {}).get("extreme_rel_residual")),
            fmt(2.0 / zz, "%.1f") if fin(zz) and zz > 0 else "-", fmt(3.0 / zz, "%.1f") if fin(zz) and zz > 0 else "-",
            cls))
    L += ["", "Cap lists use the largest of the available extremes per state (FD/AD, E7/E8).", ""]
    syn = entry("E8G|synth")
    if syn:
        for nm, x in ((syn["row"].get("states")) or {}).items():
            L.append("Synthetic state %s: h_RK3 %s (%s); wave z at 1x %s" % (
                nm, fmt(x.get("h_RK3")), json.dumps(x.get("h_sources"), default=str)[:300], x.get("wave_z1x")))
        L.append("")
    J["caps"] = caps
    return L


def march_tables(J):
    caps = J.get("caps", {})
    rows, L = [], ["## 2. Per march (Sections 2-4)", "",
                   "| section | case | M | scheme/arm | run status | finite/total | converged | capped steps | stalled | max err | "
                   "final err (step) | max err ratio (all / after step 3) | min p u_{n+1} | min T u_{n+1} | min p u^P | "
                   "min T u^P | mean cost [t_f counted / wall] | RK3 [t_f] | first non-finite |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    per = {}
    for e in P.march_entries():
        if e["kind"] != "MARCH":
            continue
        src, status, steps, ent = steps_of(e["entry_id"])
        s = summarize_march(e, steps) if steps else None
        per[e["entry_id"]] = (e, s, steps, status)
        if s is None:
            L.append("| %s | %s | %s | %s | %s | - | - | - | - | - | - | - | - | - | - | - | - | %s | - |" % (
                e["section"], P.sg(e["state"], e["grid"]), fmt(e["h_mult"], "%g"), e["entry_id"].split("|")[3],
                status or "not run yet", fmt(3.0 * e["h_mult"], "%g")))
            continue
        L.append("| %s | %s | %s | %s | %s | %d/%d | %d | %s | %s | %s | %s (%s) | %s / %s | %s | %s | %s | %s | %s / %s | %s | %s |" % (
            e["section"], P.sg(e["state"], e["grid"]), fmt(e["h_mult"], "%g"), e["entry_id"].split("|")[3], status,
            s["finite_steps"], e["nsteps"], s["converged"], s["capped"] or "none", s["stalled"] or "none",
            fmt(s["max_err"]), fmt(s["final_err"]), s["final_step"], fmt(s["max_ratio"], "%.3f"),
            fmt(s["max_ratio_after_3"], "%.3f"), fmt(s["min_p_unext"]), fmt(s["min_T_unext"]), fmt(s["min_p_uP"]),
            fmt(s["min_T_uP"]), fmt(s["mean_cost_tf"], "%.1f"), fmt(s["mean_wall_tf"], "%.1f"), fmt(s["rk3_tf"], "%g"),
            ("step %s: %s" % (s["first_nonfinite_step"], s["first_nonfinite"])) if s["first_nonfinite_step"] else "-"))
        rows.append({"entry": e["entry_id"], **{k: v for k, v in s.items()}})
    J["marches"] = rows
    L.append("")
    # 3. controls side by side
    L += ["## 3. New scheme vs controls (today's scheme) on the shared cells", "",
          "| case | M | new: finite/conv/capped | new: max err | new: max ratio | control: finite/conv/capped | "
          "control: max err | control: max ratio | control first non-finite |", "|---|---|---|---|---|---|---|---|---|"]
    for st, g, M in (("Q1a", 128, 20), ("Q1a", 128, 30), ("TGVr", 64, 1), ("TGVr", 64, 2)):
        tagn = next((k for k in per if k.startswith("E8H|%s|x%s|new-S0" % (P.sg(st, g), P.mtag(M))) or
                     k.startswith("E8T|%s|x%s|new-S0|n50" % (P.sg(st, g), P.mtag(M)))), None)
        tagc = next((k for k in per if k.startswith("E8C|%s|x%s|ctl-S0" % (P.sg(st, g), P.mtag(M)))), None)
        sn = per.get(tagn, (None, None))[1] if tagn else None
        sc = per.get(tagc, (None, None))[1] if tagc else None

        def tri(s):
            return "%s/%s/%s" % (s["finite_steps"], s["converged"], len(s["capped"])) if s else "-"
        L.append("| %s | %g | %s | %s | %s | %s | %s | %s | %s |" % (
            P.sg(st, g), M, tri(sn), fmt((sn or {}).get("max_err")), fmt((sn or {}).get("max_ratio"), "%.3f"), tri(sc),
            fmt((sc or {}).get("max_err")), fmt((sc or {}).get("max_ratio"), "%.3f"),
            (sc or {}).get("first_nonfinite") or "-"))
    L.append("")
    # E7 reference columns, weak heater 128^3 20x
    b50, b50s = e7_steps(P.E7_B50)
    x10, x10s = e7_steps(P.E7_X)
    en = per.get(next((k for k in per if k.startswith("E8H|Q1a_128|x20|new-S0")), None), (None, None, [], None))
    ec = per.get(next((k for k in per if k.startswith("E8C|Q1a_128|x20|ctl-S0")), None), (None, None, [], None))
    L += ["Weak heater 128^3, 20x, step by step with the E7 reference columns (E7 50-step baseline: status %s; E7 10-step "
          "exact-L run: status %s).  Same norm (spec-2.9, scales of u_n), same RK3 reference." % (b50s, x10s), "",
          "| step | new S0 err | control S0 err | E7 50-step err | E7 10-step err | new/E7-50 | new passes | new inner its |",
          "|---|---|---|---|---|---|---|---|"]
    nsteps = {s["step"]: s for s in (en[2] or [])}
    csteps = {s["step"]: s for s in (ec[2] or [])}
    for k in sorted(set(nsteps) | set(csteps) | set(b50)):
        a, c_, b, x = nsteps.get(k, {}), csteps.get(k, {}), b50.get(k, {}), x10.get(k, {})
        ea, eb = a.get("step_err"), b.get("step_err")
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (k, fmt(ea), fmt(c_.get("step_err")), fmt(eb),
                                                               fmt(x.get("step_err")),
                                                               fmt(ea / eb, "%.2f") if fin(ea) and fin(eb) and eb > 0 else "-",
                                                               a.get("passes", "-"), a.get("inner_its_per_pass", "-")))
    L.append("")
    return L, per


def wave_cond(per):
    L = ["## 4. Wave test and conduction test", ""]
    syn = entry("E8G|synth")
    z1 = None
    if syn:
        z1 = ((syn["row"].get("states") or {}).get("WAVE") or {}).get("wave_z1x")
    L += ["Wave z at 1x (Arnoldi from the wave perturbation): %s" % (z1,), "",
          "| M | steps | finite/conv/capped | mean a_{n+1}/a_n (steps >= 3) | min / max ratio | scalar prediction rho(M z) "
          "(both roots) | rho(i M |z|) | RK3-reference amplitude ratio |", "|---|---|---|---|---|---|---|---|"]
    for k, (e, s, steps, status) in per.items():
        if not k.startswith("E8W|") or not steps:
            continue
        M = float(e["h_mult"])
        a = [st.get("wave_amp") for st in steps]
        a0 = None
        ent = entry(k)
        if ent:
            a0 = ent["row"].get("wave_amp0")
        seq = ([a0] if fin(a0) else []) + a
        r = [seq[i + 1] / seq[i] for i in range(len(seq) - 1) if fin(seq[i]) and fin(seq[i + 1]) and seq[i] > 0]
        rr = [seq[i + 1] / seq[i] for i in range(2, len(seq) - 1) if fin(seq[i]) and fin(seq[i + 1]) and seq[i] > 0]
        ar = [st.get("wave_amp_ref") for st in steps]
        rref = [ar[i + 1] / ar[i] for i in range(len(ar) - 1) if fin(ar[i]) and fin(ar[i + 1]) and ar[i] > 0]
        pred = predi = None
        if z1:
            zz = complex(*z1) * M
            r1, r2 = FM.scalar_roots(0.0, zz)
            pred = "%.4f / %.4f" % (abs(complex(r1)), abs(complex(r2)))
            q1, q2 = FM.scalar_roots(0.0, 1j * abs(zz))
            predi = max(abs(complex(q1)), abs(complex(q2)))
        L.append("| %g | %d | %s/%s/%s | %s | %s / %s | %s | %s | %s |" % (
            M, len(steps), s["finite_steps"], s["converged"], len(s["capped"]),
            fmt(float(np.mean(rr)) if rr else None, "%.5f"), fmt(min(r) if r else None, "%.5f"),
            fmt(max(r) if r else None, "%.5f"), pred or "-", fmt(predi, "%.4f"),
            fmt(float(np.mean(rref)) if rref else None, "%.5f")))
    L += ["", "| conduction M | steps | finite/conv/capped | max err | final err | max err ratio (after step 3) |",
          "|---|---|---|---|---|---|"]
    for k, (e, s, steps, status) in per.items():
        if k.startswith("E8K|") and s:
            L.append("| %g | %d | %s/%s/%s | %s | %s | %s |" % (e["h_mult"], len(steps), s["finite_steps"], s["converged"],
                                                              len(s["capped"]), fmt(s["max_err"]), fmt(s["final_err"]),
                                                              fmt(s["max_ratio_after_3"], "%.3f")))
    return L + [""]


def mode_family(per):
    L = ["## 5. Mode-family consistency (2.7)", "",
         "| case | M | E7 spectrum | max rho (new scheme, family) | measured max err ratio (after step 3) |",
         "|---|---|---|---|---|"]
    s = np.linspace(0.005, 1.0, 200)
    out = []
    for k, (e, sm, steps, status) in per.items():
        if e["section"] not in ("2.1", "2.2", "2.3") or e["scheme"] != "new":
            continue
        z = zmax_1x(e["state"], e["grid"])
        if not z or "N_fd" not in z or "L_fd" not in z:
            L.append("| %s | %g | missing (E7Z entry unreadable) | - | %s |" % (P.sg(e["state"], e["grid"]), e["h_mult"],
                                                                            fmt((sm or {}).get("max_ratio_after_3"))))
            continue
        M = float(e["h_mult"])
        zN = z["N_fd"]["z"] * M
        zLe = min(0.0, z["L_fd"]["min_re"]) * M
        ZL = (s ** 2)[:, None] * zLe
        ZN = s[:, None] * zN[None, :]
        r1, r2 = FM.scalar_roots(ZL, ZN)
        rho = float(np.max(np.maximum(np.abs(r1), np.abs(r2))))
        out.append({"entry": k, "max_rho": rho})
        L.append("| %s | %g | %d Ritz values, z_L,ext(1x) = %s | %s | %s |" % (
            P.sg(e["state"], e["grid"]), M, len(z["N_fd"]["z"]), fmt(z["L_fd"]["min_re"]), fmt(rho, "%.6f"),
            fmt((sm or {}).get("max_ratio_after_3"), "%.3f")))
    return L + [""], out


def cap_table(per, caps):
    L = ["## 6. Solver cap (Section 3)", "",
         "| case | M | scheme/arm | M x max|z_N|(1x) | mean inner its per pass | max inner its | capped steps |",
         "|---|---|---|---|---|---|---|"]
    rows = []
    for k, (e, s, steps, status) in per.items():
        if not s:
            continue
        zz = caps.get(P.sg(e["state"], e["grid"]))
        if e["state"] == "WAVE":
            syn = entry("E8G|synth")
            z1 = ((syn or {}).get("row", {}).get("states", {}).get("WAVE") or {}).get("wave_z1x") if syn else None
            zz = abs(complex(*z1)) if z1 else None
        mz = e["h_mult"] * zz if fin(zz) else None
        rows.append((mz if mz is not None else -1, k))
        L.append("| %s | %g | %s | %s | %s | %s | %s |" % (P.sg(e["state"], e["grid"]), e["h_mult"], k.split("|")[3],
                                                         fmt(mz, "%.3f"), fmt(s["inner_mean"], "%.1f"), s["inner_max"],
                                                         len(s["capped"])))
    return L + [""]


def split_section(per):
    L = ["## 7. Split baseline vs the 20x weak-heater march", ""]
    d = entry("E8SPLIT|Q1a_128|T=51x20")
    r = (d or {}).get("row", {})
    m = per.get(next((k for k in per if k.startswith("E8H|Q1a_128|x20|new-S0")), None), (None, None, [], None))
    last = (m[2] or [{}])[-1] if m[2] else {}
    L += ["| run | status | steps | error at the end (refnorm) | cost [t_f counted] | wall [t_f] | RK3 for the same time [t_f] |",
          "|---|---|---|---|---|---|---|",
          "| split baseline | %s | %s acoustic steps (mean dt %s h_RK3) | %s | %s | %s | %s |" % (
              r.get("status", "-"), r.get("n_acoustic_steps", "-"), fmt(r.get("dt_mean_over_hrk3"), "%.1f"),
              fmt(r.get("err_end_refnorm")), fmt(r.get("cost_total_tf_counted"), "%.0f"),
              fmt(r.get("wall_total_over_tf"), "%.0f"), fmt(r.get("rk3_cost_tf_same_time"), "%.0f")),
          "| new scheme S0, 20x, 50 steps | %s | %s | %s | %s | %s | %s |" % (
              m[3] or "-", len(m[2] or []), fmt(last.get("step_err_refnorm")),
              fmt(sum(s.get("cost_tf_counted") or 0 for s in (m[2] or [])), "%.0f"),
              fmt(sum(s.get("t_step_over_tf") or 0 for s in (m[2] or [])), "%.0f"), fmt(3.0 * 20 * 50, "%.0f"))]
    return L + [""]


def per_step_md(per):
    L = ["# E8 per-step logs (instructions 0.6)", "", "Updated %s." % _now(), ""]
    for k, (e, s, steps, status) in per.items():
        L += ["## %s -- %s, M = %g, %s" % (k, e["label"], e["h_mult"], k.split("|")[3]), "",
              "| step | finite | status | stop | conv | capped | stalled | passes | inner its/pass | |G0| | final G/G0 | floor/G0 | "
              "|u^P-u_{n+1}| | err | err ratio | min rho/p/T u^P (cells) | min rho/p/T u_{n+1} (cells) | cost t_f (counted/wall; "
              "pred/resid/inner) | first non-finite |", "|" + "---|" * 19]
        for st in steps:
            def ph(d):
                if not d:
                    return "-"
                if d.get("finite") is False:
                    return "NONFINITE %s" % d.get("first_nonfinite")
                return "%s@%s / %s@%s / %s@%s" % (fmt(d.get("min_rho"), "%.4g"), d.get("argmin_rho"), fmt(d.get("min_p"), "%.4g"),
                                                  d.get("argmin_p"), fmt(d.get("min_T"), "%.4g"), d.get("argmin_T"))
            cs = st.get("cost_split_tf") or {}
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s; %s / %s / %s | %s |" % (
                st["step"], fmt(st.get("finite")), st.get("status"), st.get("stop_fired"), fmt(st.get("converged")),
                fmt(st.get("capped")), fmt(st.get("stalled")), st.get("passes"), st.get("inner_its_per_pass"),
                fmt(st.get("G0_abs")), fmt(st.get("G_final_over_G0")), fmt(st.get("floor_over_G0")), fmt(st.get("dist_uP")),
                fmt(st.get("step_err")), fmt(st.get("err_ratio"), "%.3f"), ph(st.get("phys_uP")), ph(st.get("phys_u_next")),
                fmt(st.get("cost_tf_counted"), "%.1f"), fmt(st.get("t_step_over_tf"), "%.1f"), fmt(cs.get("predictor"), "%.1f"),
                fmt(cs.get("residual"), "%.1f"), fmt(cs.get("inner"), "%.1f"), st.get("first_nonfinite") or "-"))
        L.append("")
    return L


def smoke_section():
    L = ["## 0. Smoke (64^3, 2 steps)", ""]
    chk = P.load_json(os.path.join(P.E8, "results", "smoke", "SMOKE_CHECK.json"))
    L.append("Smoke check: %s" % ("not run yet" if chk is None else ("PASS" if chk.get("pass") else "FAIL")))
    for e in P.smoke_entries():
        src, status, steps, _ = steps_of(e["entry_id"], "smoke")
        L.append("- %s: status %s; %s" % (e["entry_id"], status, "; ".join(
            "step %d finite %s passes %s G/G0 %s capped %s err %s" % (s["step"], fmt(s.get("finite")), s.get("passes"),
                                                                       fmt(s.get("G_final_over_G0")), fmt(s.get("capped")),
                                                                       fmt(s.get("step_err"))) for s in steps)))
    return L + [""]


def write(job=None, group=None, event=None):
    J = {}
    L = ["# E8 stability confirmation: tables (numbers only; verdicts are written in the report by the agent)", "",
         "Updated %s (job %s; %s %s)." % (_now(), job, event or "", group or ""),
         "Step error = |u_{n+1} - u_ref(t_{n+1})| in the spec-2.9 norm (RMS over fields of RMS over ALL cells / max|u_n|"
         " per field; population = every cell), u_ref = RK3 from the same state at dt/ceil(M).", ""]
    L += smoke_section()
    L += gate_section(J)
    mt, per = march_tables(J)
    L += mt
    L += wave_cond(per)
    mf, J["mode_family"] = mode_family(per)
    L += mf
    L += cap_table(per, J.get("caps", {}))
    L += split_section(per)
    L += ["## 8. Deviations from the instructions", ""] + ["%d. %s" % (i + 1, d) for i, d in enumerate(DEVIATIONS)] + [""]
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    out = os.path.join(P.REPORT_DIR, "E8_report_tables.md")
    for path, txt in ((out, "\n".join(L) + "\n"), (out[:-3] + ".json", json.dumps(J, indent=1, default=str)),
                      (os.path.join(P.REPORT_DIR, "E8_per_step.md"), "\n".join(per_step_md(per)) + "\n")):
        tmp = path + ".tmp.%d" % os.getpid()
        with open(tmp, "w") as fh:
            fh.write(txt)
        os.replace(tmp, path)
    return out


if __name__ == "__main__":
    print(write(job=os.environ.get("SLURM_JOB_ID"), event="manual"))
