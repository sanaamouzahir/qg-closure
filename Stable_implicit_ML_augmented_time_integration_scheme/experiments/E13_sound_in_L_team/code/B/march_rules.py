"""E13 PART_B driver: every stop rule of stepB on one (cell, residual form, norm), 20 steps, histories shared between
rules for as long as their decisions coincide (a rule's march is exactly what it would be alone).

Cells = the 12 at-rest-blocker cells of code/base/partF_run.py (set-up copied verbatim: wave_state / companion from
partC4, same dt, amplitudes, grids) and the smooth order problems of partG_order.py (wave, spot; M = 1, 2, 4, 8).
Forms: full | frozen_un | lin_uP (gcommon.RESIDUALS).  Norm: prod | floor (momentum scale floored at rho c = 1).
Settings: production (tau_P 1e-3, tau_in 1e-3, caps 10 passes / 100 inner, tau_cg 1e-3), relaxed weights, FD c = 1e-7.
Per accepted step and rule: stop kind, |G|/|G0|, passes, f-equivalents, inner its, capped flag;
  solver error = |u_rule - u_tight| / |u_tight - u_RK3,1step| (u_tight: same Step class, gcommon.TIGHT cfg, stop 1e-8,
  from the same history; u_RK3,1step = RK3 CFL 0.1 over dt from u_n); scheme error = |u - u_ref(t_n)|/|u_ref - u_bg|,
  u_ref = RK3 CFL 0.1 accumulated from the initial state; waves: seeded-mode amplitude ratio vs the companion prediction.
Usage: python march_rules.py cells <form> <norm> [cell,cell,...] [--no-tight]
       python march_rules.py order <wave|spot> <form> <norm>
Writes results/B/cells_<form>_<norm>.json (merged per cell, checkpoint after every cell) / order_<prob>_<form>_<norm>.json"""
import json
import os
import sys
import time

import numpy as np

import stepB as SB

G, SF, CS, EU, B = SB.G, SB.SF, SB.CS, SB.EU, SB.B
E13 = os.path.abspath(os.path.join(SB.HERE, "..", ".."))
RES = os.environ.get("RESB", os.path.join(E13, "results", "B"))
os.makedirs(RES, exist_ok=True)
src = open(os.path.join(SB.BASE, "partC4.py")).read().split("def march_wave")[0]
ns = {"__file__": os.path.join(SB.BASE, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
wave_state, symbols, companion, LA = ns["wave_state"], ns["symbols"], ns["companion"], ns["LA"]
assert ns["B"].W.WD == B.W.WD          # relaxed weights visible to the companion prediction
NSTEP = int(os.environ.get("NSTEP", 20))
CELL_WALL = float(os.environ.get("CELL_WALL", 2400))
RULESET = os.environ.get("RULESET", ",".join(SB.ALL)).split(",")
TAG = os.environ.get("TAG", "")
CELLS = ["rest_y0.35", "rest_y1", "rest_y2", "rest_y3.5", "rest_y7", "rest_y18", "flow_y1", "flow_y2", "flow_y3.5",
         "spot_c0.5", "spot_c1", "spot_c2"]


def setup_cell(cell):
    kind, val = cell.split("_")
    v = float(val[1:])
    if kind in ("rest", "flow"):
        N, n_per, amp = 64, 16, 1e-4
        dx = 1.0 / N
        Uf = 0.3 if kind == "flow" else 0.0
        d = -1 if kind == "flow" else 1
        th = 2 * np.pi / n_per
        s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
        dt = v / s6 * dx
        Ubg = EU.cons(np.ones(N), Uf * np.ones(N), 0.6 * np.ones(N))
        un1, un = wave_state(N, dx, -dt, Uf, d, amp, n_per), wave_state(N, dx, 0.0, Uf, d, amp, n_per)
        rho, u, p = EU.prim(Ubg)
        J, Lh = symbols(Ubg, dx, N // n_per, LA.Acoustic(LA.Background(rho, u, p, dx)), amp=amp, recon=EU.weno5z_left)
        C = companion(J, Lh, dt)
        kb = N // n_per
        vec = np.concatenate([np.fft.fft(un - Ubg, axis=1)[:, kb], np.fft.fft(un1 - Ubg, axis=1)[:, kb]])
        pa = [np.linalg.norm(vec[:3])]
        for _ in range(NSTEP):
            vec = C @ vec
            pa.append(np.linalg.norm(vec[:3]))
        return {"kind": kind, "dt": dt, "dx": dx, "un1": un1, "un": un, "Ubg": Ubg, "kb": kb, "pred_amp": pa,
                "CFL_ac": v / s6, "y": v, "smax": 1.0 + Uf + 1e-3}
    N, dx = 128, 1.0 / 128
    x = (np.arange(N) + 0.5) * dx
    U = 0.3
    dt = v * dx / U

    def st(t):
        xx = (x - U * t) % 1.0
        dd = np.minimum(np.abs(xx - 0.5), 1 - np.abs(xx - 0.5))
        return EU.cons(1 + 0.2 * np.exp(-(dd / 0.05) ** 2), U * np.ones(N), 0.6 * np.ones(N))
    Ubg = EU.cons(np.ones(N), U * np.ones(N), 0.6 * np.ones(N))
    return {"kind": "spot", "dt": dt, "dx": dx, "un1": st(-dt), "un": st(0.0), "Ubg": Ubg, "exact": st,
            "CFL_ac": v / 0.3, "conv_CFL": v, "smax": 1.3 * 1.2}


def jfn_start(un, fn, dx):
    e = CS.EPS_C * (1.0 + np.linalg.norm(un)) / np.linalg.norm(fn)
    return (EU.f_euler(un + e * fn, dx) - fn) / e


def tight_solve(StepCls, h, dt, dx, mf):
    k = {"cfg": dict(G.TIGHT)}
    s = StepCls(h["un"], h["un1"], h["fn"], h["fn1"], dt, dx, mfloor=mf, **k)
    dec, passes, its, fus, meta = SB.solve_rules(s, ["tight"], {"tight": {}}, h)
    d = dec["tight"]
    return its[d["k"]], d


def group_march(StepCls, mf, un1, un, dt, dx, nsteps, rules, ref_states=None, Ubg=None, kb=None, do_tight=True,
                smax=1.0, wall=CELL_WALL, log=print):
    fn1, fn = EU.f_euler(un1, dx), EU.f_euler(un, dx)
    h0 = {"un1": un1, "un": un, "fn1": fn1, "fn": fn, "un2": None, "fn2": None, "Jfn": jfn_start(un, fn, dx)}
    groups = [{"rules": list(rules), "h": h0}]
    states = {r: {} for r in rules}
    rec = {r: {"steps": [], "status": "ok", "final": None} for r in rules}
    amp0 = np.linalg.norm(np.fft.fft(un - Ubg, axis=1)[:, kb]) if kb is not None else None
    for r in rules:
        rec[r]["amps"] = [amp0] if amp0 is not None else []
    t0 = time.time()
    for n in range(nsteps):
        if not groups:
            break
        if time.time() - t0 > wall:
            for g in groups:
                for r in g["rules"]:
                    rec[r]["status"] = "wall limit after %d steps" % n
            break
        new = []
        for g in groups:
            h = g["h"]
            s = StepCls(h["un"], h["un1"], h["fn"], h["fn1"], dt, dx, mfloor=mf)
            try:
                dec, passes, its, fus, meta = SB.solve_rules(s, g["rules"], states, h)
            except Exception as ex:                       # noqa: BLE001
                for r in g["rules"]:
                    rec[r]["status"] = "error at step %d: %r" % (n + 1, ex)
                continue
            ut, dt_info = (None, None)
            if do_tight and any(not dec[r]["fail"] for r in g["rules"]):
                try:
                    ut, dt_info = tight_solve(StepCls, h, dt, dx, mf)
                except Exception as ex:                   # noqa: BLE001
                    ut, dt_info = None, {"kind": "error %r" % ex}
            u1s = G.rk3_to(h["un"].copy(), dt, dx, smax, 0.1)
            sub = {}
            for r in g["rules"]:
                d = dec[r]
                row = {"step": n + 1, "kind": d["kind"], "G_over_G0": d["G_over_G0"], "passes": d["passes"],
                       "nf": d["nf"], "inner": d["inner"], "capped": d["capped"], "fail": d["fail"],
                       "eest_over_G0": (passes[d["k"]]["eest"] / meta["g0"]) if passes[d["k"]]["eest"] else None,
                       "G0": meta["g0"]}
                if d["fail"]:
                    rec[r]["status"] = ("nonfinite at step %d" % (n + 1)) if d["kind"] == "nonfinite" else (
                        "FAILED at step %d (%s)" % (n + 1, d["kind"]))
                    rec[r]["steps"].append(row)
                    continue
                u = its[d["k"]]
                if ut is not None and dt_info.get("kind") == "tight1e-8":
                    row["solver_err"] = float(np.linalg.norm(u - ut) / np.linalg.norm(ut - u1s))
                row["tight"] = None if dt_info is None else {"kind": dt_info.get("kind"),
                                                             "G_over_G0": dt_info.get("G_over_G0")}
                row["onestep_err_rel"] = float(np.linalg.norm(u - u1s) / np.linalg.norm(u1s - Ubg))
                if ref_states is not None:
                    ur = ref_states[n + 1]
                    row["scheme_err"] = float(np.linalg.norm(u - ur) / np.linalg.norm(ur - Ubg))
                if kb is not None:
                    a = float(np.linalg.norm(np.fft.fft(u - Ubg, axis=1)[:, kb]))
                    rec[r]["amps"].append(a)
                    row["amp"] = a
                rec[r]["steps"].append(row)
                if kb is not None and a > 1e3 * amp0:
                    rec[r]["status"] = "grew > 1e3x at step %d" % (n + 1)
                    rec[r]["final"] = u
                    continue
                sub.setdefault(d["k"], []).append(r)
                rec[r]["final"] = u
            for k, rr in sub.items():
                u = its[k]
                fu, extra = SB.full_f(s, u, fus[k])
                for r in rr:
                    rec[r]["steps"][-1]["nf"] += extra
                new.append({"rules": rr, "h": {"un2": h["un1"], "fn2": h["fn1"], "un1": h["un"], "fn1": h["fn"],
                                               "un": u, "fn": fu, "Jfn": None}})
            log("  step %d group %s -> %s  (%.0f s)" % (n + 1, ",".join(g["rules"]),
                                                      {r: "%s@%d %.1e" % (dec[r]["kind"], dec[r]["k"], dec[r]["G_over_G0"])
                                                       for r in g["rules"]}, time.time() - t0))
        groups = new
    return rec


def summarise(rec, pred_amp=None):
    out = {}
    for r, d in rec.items():
        st = d["steps"]
        acc = [x for x in st if not x["fail"]]
        kinds = {}
        for x in st:
            kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
        gg = [x["G_over_G0"] for x in acc]
        se = [x["solver_err"] for x in acc if x.get("solver_err") is not None]
        o = {"status": d["status"], "steps_completed": len(acc), "kinds": kinds,
             "capped_accepted": sum(1 for x in acc if x["capped"]),
             "max_G_over_G0": max(gg) if gg else None, "median_G_over_G0": float(np.median(gg)) if gg else None,
             "solver_err_max": max(se) if se else None, "solver_err_median": float(np.median(se)) if se else None,
             "n_solver_err": len(se),
             "scheme_err_final": acc[-1].get("scheme_err") if acc else None,
             "scheme_err_max": max([x.get("scheme_err", 0) for x in acc]) if acc else None,
             "nf_per_step": float(np.mean([x["nf"] for x in acc])) if acc else None,
             "inner_per_step": float(np.mean([x["inner"] for x in acc])) if acc else None,
             "passes_per_step": float(np.mean([x["passes"] for x in acc])) if acc else None}
        if pred_amp is not None and len(d["amps"]) > 6:
            a = np.array(d["amps"])
            rat = a[1:] / a[:-1]
            pr = np.array(pred_amp[1:]) / np.array(pred_amp[:-1])
            o["ratio_mean_6_end"] = float(np.mean(rat[5:]))
            o["pred_ratio_mean_6_end"] = float(np.mean(pr[5:len(rat)]))
            o["ratio_vs_pred_rel"] = o["ratio_mean_6_end"] / o["pred_ratio_mean_6_end"] - 1
            o["steps_in_ratio"] = "steps 6-%d" % len(rat)
        out[r] = o
    return out


def strip(rec):
    return {r: {k: v for k, v in d.items() if k != "final"} for r, d in rec.items()}


def main_cells(form, norm, cells, do_tight):
    mf = 1.0 if norm == "floor" else None
    StepCls = G.RESIDUALS[form]()
    fn = os.path.join(RES, "cells_%s_%s%s.json" % (form, norm, TAG))
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "form": form, "norm": norm, "cells": {}}
    for c in cells:
        T0 = time.time()
        cs = setup_cell(c)
        dt, dx = cs["dt"], cs["dx"]
        ref = [cs["un"]]
        u = cs["un"].copy()
        for _ in range(NSTEP):
            u = G.rk3_to(u, dt, dx, cs["smax"], 0.1)
            ref.append(u.copy())
        print("cell", c, form, norm, "dt", dt, flush=True)
        rec = group_march(StepCls, mf, cs["un1"], cs["un"], dt, dx, NSTEP, RULESET, ref_states=ref, Ubg=cs["Ubg"],
                          kb=cs.get("kb"), do_tight=do_tight, smax=cs["smax"],
                          log=lambda m: print(m, flush=True))
        summ = summarise(rec, cs.get("pred_amp"))
        for r in RULESET:
            sm = summ[r]
            full = sm["status"] == "ok" and sm["steps_completed"] == NSTEP and sm["capped_accepted"] == 0
            if cs["kind"] != "spot":
                sm["PASS_E9"] = bool(full and sm.get("ratio_vs_pred_rel") is not None and abs(sm["ratio_vs_pred_rel"]) <= 0.02)
            else:
                if rec[r]["final"] is not None and sm["steps_completed"] == NSTEP:
                    ex = cs["exact"](NSTEP * dt)
                    sm["rho_err_rel"] = float(np.linalg.norm(rec[r]["final"][0] - ex[0]) / np.linalg.norm(ex[0] - 1))
                sm["PASS_E9"] = bool(full)
        res["cells"][c] = {"dt": dt, "CFL_ac": cs["CFL_ac"], "y": cs.get("y"), "conv_CFL": cs.get("conv_CFL"),
                           "tight": do_tight, "summary": summ, "records": strip(rec), "wall_s": time.time() - T0}
        for r in RULESET:
            s = summ[r]
            print("  PASS" if s["PASS_E9"] else "  fail", end="")
            print("  %-7s %-34s done %2d kinds %s capped %d maxG %.1e solv %s sch %s nf %.0f rat %s" % (
                r, s["status"], s["steps_completed"], s["kinds"], s["capped_accepted"], s["max_G_over_G0"] or 0,
                "%.1e" % s["solver_err_max"] if s["solver_err_max"] is not None else "-",
                "%.1e" % s["scheme_err_final"] if s["scheme_err_final"] is not None else "-",
                s["nf_per_step"] or 0, "%.5f/%.5f" % (s["ratio_mean_6_end"], s["pred_ratio_mean_6_end"])
                if "ratio_mean_6_end" in s else "-"), flush=True)
        json.dump(res, open(fn + ".tmp", "w"), indent=1, default=float)
        os.replace(fn + ".tmp", fn)
        print("cell done", c, round(time.time() - T0), "s", flush=True)


def main_order(prob, form, norm):
    mf = 1.0 if norm == "floor" else None
    StepCls = G.RESIDUALS[form]()
    if prob == "wave":
        N = 64; dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        a = 1e-2
        ph = np.cos(2 * np.pi * 2 * x)
        u0 = EU.cons(1 + a * ph, a * ph, 0.6 + a * ph)
        ubg = EU.cons(np.ones(N), 0 * x, 0.6 * np.ones(N))
        smax, h = 1.0 + 2 * a, 0.5 * dx / 1.0
    else:
        N = 128; dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        dd = np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5))
        u0 = EU.cons(1 + 0.2 * np.exp(-(dd / 0.05) ** 2), 0.3 * np.ones(N), 0.6 * np.ones(N))
        ubg = EU.cons(np.ones(N), 0.3 * np.ones(N), 0.6 * np.ones(N))
        smax, h = 1.3 * 1.2, 0.125 * dx / 0.3
    T = 64 * h
    fn = os.path.join(RES, "order_%s_%s_%s%s.json" % (prob, form, norm, TAG))
    out = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "problem": prob, "form": form, "norm": norm,
                                                          "rows": {}}
    uref = G.rk3_to(u0.copy(), T, dx, smax, 0.1)
    scale = np.linalg.norm(uref - ubg)
    for M in (1, 2, 4, 8):
        if str(M) in out["rows"]:
            continue
        T0 = time.time()
        dt = M * h
        un = G.rk3_to(u0.copy(), dt, dx, smax, 0.1)
        nst = int(round(T / dt)) - 1
        rec = group_march(StepCls, mf, u0.copy(), un, dt, dx, nst, RULESET, Ubg=ubg, do_tight=False, smax=smax,
                          wall=3600, log=lambda m: None)
        row = {"M": M, "dt": dt, "steps": nst, "rules": {}}
        for r in RULESET:
            d = rec[r]
            acc = [x for x in d["steps"] if not x["fail"]]
            ok = d["status"] == "ok" and len(acc) == nst
            kinds = {}
            for xx in d["steps"]:
                kinds[xx["kind"]] = kinds.get(xx["kind"], 0) + 1
            row["rules"][r] = {"status": d["status"], "steps_completed": len(acc), "kinds": kinds,
                               "global_err": float(np.linalg.norm(d["final"] - uref) / scale) if ok else None,
                               "max_G_over_G0": max([xx["G_over_G0"] for xx in acc]) if acc else None,
                               "nf_per_step": float(np.mean([xx["nf"] for xx in acc])) if acc else None,
                               "inner_per_step": float(np.mean([xx["inner"] for xx in acc])) if acc else None,
                               "eest_over_G0_median": float(np.median([xx["eest_over_G0"] for xx in acc
                                                                      if xx["eest_over_G0"]])) if acc else None}
        row["wall_s"] = time.time() - T0
        out["rows"][str(M)] = row
        print(prob, form, norm, "M", M, {r: (v["status"][:20], v["global_err"], round(v["nf_per_step"] or 0))
                                          for r, v in row["rules"].items()}, round(row["wall_s"]), flush=True)
        json.dump(out, open(fn + ".tmp", "w"), indent=1, default=float)
        os.replace(fn + ".tmp", fn)


if __name__ == "__main__":
    if sys.argv[1] == "cells":
        form, norm = sys.argv[2], sys.argv[3]
        cl = [a for a in sys.argv[4:] if not a.startswith("--")]
        main_cells(form, norm, cl[0].split(",") if cl else CELLS, "--no-tight" not in sys.argv)
    else:
        main_order(sys.argv[2], sys.argv[3], sys.argv[4])
