"""E28 T2: 1D marches of the adopted step (linear-weight f, guarded E1, GCRO(10), caps 10/100) with one preconditioner
arm, over the acoustic-CFL ladder.  Resumable: cells already in the JSON are skipped; JSON rewritten after every cell.
Usage: python t2_march.py <state> <arm> [--cfls 0.25,0.5,...] [--cell-wall 1500]
Weight set: e28_weights.WeightSet.from_env() (E28_WEIGHTS=<json> selects another; results go to results/T2/march_<ws>/).
Cell (t2_common): u_{-1} = U0, u_0 = RK3 start over dt (substeps <= h_RK3/2; e28_precond.start_pair), 30 scheme steps,
end time 31 dt; the solution is saved after steps 10/20/30 (npz) and errors vs the T2 reference are filled when the
reference exists (else by the table builder).  A failed step (stop rule failure, pass cap, non-finite) ends the march.
Step = e28_precond.Step28.run: exact-L SBDF2 predictor (tau_P 1e-3), chord on FD products of the linear-weight f at
u_n (c = 1e-7), GCRO(10) with the kept space carried across the step's passes (reuse item 2 OFF), stop E1 + guard
(E1 may accept only if |G_k| <= 1e-3 |G0|) + ruled fail-safe (1e-6; 10 x floor if floor <= 1e-3 G0, else FAIL), caps
10 passes / 100 inner, tau_in 3e-2 at rest / 3e-3 flowing (production).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t2_common as TC  # noqa: E402
import e28_precond as P  # noqa: E402
import t2_comparators as C  # noqa: E402


CS_H = 1e-30


class Step28CS(P.Step28):
    """T3 one-change arm: the SLOPE inside the residual G (and so E1's Ndot(u)) by the complex step
    J f ~ Im f(u + i h f) / h, h = 1e-30 (a stable tangent: no subtraction, additive to 1e-14 on the T2 states, the 1D
    analogue of U1's stable-tangent JVP) instead of the FD product with c = 1e-7.  The chord A (FD products), the
    predictor, the first-step Ndot_n history term of the E1 estimate and everything else are unchanged.
    One complex f evaluation is counted as one f (its wall is in tim['f'])."""

    def Geval(self, u, F):
        fu = self.f(u)
        t0 = time.perf_counter()
        self.cnt["f"] += 1
        Jfu = np.imag(P.EH.f_full(u + 1j * CS_H * fu, self.dx, self.kap0, P.RECON_LIN)) / CS_H
        self.tim["f"] += time.perf_counter() - t0
        N, Nd = fu - self.L(u), Jfu - self.L(fu)
        return F - P.Lhs8w(self.ws, self.L, self.dt, u, N, Nd), fu, N, Nd


class _GCROFresh(P.GCRO):
    """T3 one-change arm 'nokept': the GCRO kept space is emptied at the start of every solve (no recycling across the
    step's passes); everything else identical.  Installed per process only (P.GCRO swapped inside run_cell)."""

    def solve(self, b, kept):
        kept.U.clear()
        kept.C.clear()
        return super().solve(b, kept)


class _GCRORecompute(P.GCRO):
    """T3 one-change arm 'recompute' (coordinator 2026-10-09): at the start of every solve the kept pairs are rebuilt
    from the kept U: C_l = A u_l (|U| chord products, counted as f-calls by the step), then modified Gram-Schmidt on C
    with the same transform on U (pairs whose new C norm falls below 1e-10 of |A u_l| are dropped).  The recycled
    subspace is kept, the drift of A U - C is removed."""

    def solve(self, b, kept):
        if kept.n:
            U_old = list(kept.U)
            kept.U.clear()
            kept.C.clear()
            for u in U_old:
                c = self.As(u)
                nc0 = float(np.linalg.norm(c))
                for i in range(len(kept.C)):
                    s_ = np.vdot(kept.C[i], c)
                    c = c - s_ * kept.C[i]
                    u = u - s_ * kept.U[i]
                nn = float(np.linalg.norm(c))
                if np.isfinite(nn) and nn > 1e-10 * max(nc0, 1e-300):
                    kept.C.append(c / nn)
                    kept.U.append(u / nn)
        return super().solve(b, kept)


TC_COUNT = {"restarts": 0, "solves": 0}


def _with_true_check(base):
    """GCRO class with the library's true-residual check at every convergence claim (Sanaa ruling 2026-10-09:
    ON for new E28 runs); false-convergence restarts are counted in TC_COUNT."""
    class _T(base):
        def __init__(self, *a, **k):
            k["true_check"] = True
            super().__init__(*a, **k)

        def solve(self, b, kept):
            d, r, rec = super().solve(b, kept)
            TC_COUNT["solves"] += 1
            TC_COUNT["restarts"] += int(rec.get("true_restarts", 0))
            return d, r, rec
    return _T


def free_ram_gb():
    """Free physical RAM (GB) via Win32_OperatingSystem.FreePhysicalMemory (KB); None if unavailable."""
    import subprocess
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out) / 1048576.0
    except Exception:
        return None


def wait_for_ram(min_gb=1.5):
    """Coordinator RAM rule 2026-10-10: before each new cell wait until >= 1.5 GB free, polling every 60 s."""
    while True:
        g = free_ram_gb()
        if g is None or g >= min_gb:
            return g
        log("free RAM %.2f GB < %.1f GB: waiting 60 s" % (g, min_gb))
        time.sleep(60)


def log(msg):
    print("%s %s" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def jdump(obj, fn):
    tmp = fn + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (
            float(o) if isinstance(o, (np.floating,)) else (int(o) if isinstance(o, np.integer) else str(o))))
    os.replace(tmp, fn)


def load_ref(name):
    fn = os.path.join(TC.REFD, "ref_%s.npz" % name)
    if not os.path.exists(fn):
        return None, None
    try:
        d = np.load(fn, allow_pickle=True)
        meta = d["meta"].item()
        return {m: d["u_%d" % m] for m in meta["mults"]}, meta
    except Exception:
        return None, None


def classify_step(info):
    """Mechanism of a failed step: non-finite / floor (floor > 1e-3 G0 -> FAIL) / pass cap; contributing: inner-cap
    passes, guard refusals."""
    if info["status"] == "ok":
        return None
    st = info["stop"]
    if st == "nonfinite_before_solve":
        mech = "non-finite: predictor (G0 non-finite before any pass)"
    elif info["status"] == "nonfinite" or st == "nonfinite":
        mech = "non-finite"
    elif st == "FAIL_floor_gt_1e-3":
        mech = "floor"
    elif st == "cap_hit":
        mech = "pass cap"
    elif st == "wall_limit":
        mech = "wall limit"
    else:
        mech = str(st)
    n_cap = sum(1 for i in info["inner_its"] if i >= 100)
    return {"mechanism": mech, "inner_cap_passes": n_cap, "guard_refusals": info.get("guard_refusals", 0),
            "passes": info["passes"]}


def run_cell(st, arm, cfl, ws, refs, cell_wall, ckdir, slope="fd", kept="carry", truecheck=False):
    G_saved = P.GCRO
    if kept == "reset":
        P.GCRO = _GCROFresh
    elif kept == "recompute":
        P.GCRO = _GCRORecompute
    if truecheck:
        P.GCRO = _with_true_check(P.GCRO)
    TC_COUNT.update(restarts=0, solves=0)
    try:
        r = _run_cell(st, arm, cfl, ws, refs, cell_wall, ckdir, slope, kept + ("_tc" if truecheck else ""))
        r["true_check"] = bool(truecheck)
        r["true_check_restarts"] = TC_COUNT["restarts"] if truecheck else None
        r["gcro_solves"] = TC_COUNT["solves"] if truecheck else None
        return r
    finally:
        P.GCRO = G_saved


def _run_cell(st, arm, cfl, ws, refs, cell_wall, ckdir, slope, kept):
    form, opts = TC.ARMS[arm]
    dx, k0 = st["dx"], st["kap0"]
    dt = P.dt_of_cfl(st, cfl)
    cfg = {"tau_in": st["tau_in"]}
    t_start = time.perf_counter()
    un1, un, nf_start = P.start_pair(st, dt)
    fn1, fn = P.f_lin(un1, dx, k0), P.f_lin(un, dx, k0)
    nf_start += 2
    wall_start = time.perf_counter() - t_start
    hist = (None, un1, un, None, fn1, fn)
    rows, status, fail = [], "ok", None
    tot = {k: 0 for k in P.CNT_KEYS}
    tim = {k: 0.0 for k in P.TIM_KEYS}
    wall_steps = 0.0
    saved = {}
    t0 = time.perf_counter()
    for k in range(1, TC.N_STEPS + 1):
        un2, un1, un, fn2, fn1, fn = hist
        S = Step28CS if slope == "cs" else P.Step28
        s = S(un, un1, fn, fn1, dt, dx, k0, ws, cfg=cfg, un2=un2, fn2=fn2)
        u, fu, info = s.run(form, opts, wall_limit=max(60.0, cell_wall / 3))
        wall_steps += info["wall_s"]
        for o in tot:
            tot[o] += info["cnt"].get(o, 0)
        for o in tim:
            tim[o] += info["tim"].get(o, 0.0)
        cls = classify_step(info)
        rows.append({"k": k, "status": info["status"], "stop": info["stop"], "passes": info["passes"],
                     "capped": info["capped"], "inner": info["inner_its"], "Ghist": info["Ghist"], "dhist": info["dhist"],
                     "ehist": info["ehist"], "e0": info["e0"], "G0": info["G0"], "floor": info["rule_floor_over_G0"],
                     "guard_refusals": info["guard_refusals"], "pred_its": info["pred_its"], "w_mean": info["w_mean"],
                     "f": info["cnt"]["f"], "wall_s": info["wall_s"], "fail": cls, "prec": info["prec"]})
        if cls is not None or not np.all(np.isfinite(u)):
            fail = cls or {"mechanism": "non-finite", "inner_cap_passes": 0, "guard_refusals": 0, "passes": info["passes"]}
            fail["step"] = k
            status = "failed at step %d: %s" % (k, fail["mechanism"])
            break
        hist = (un1, un, u, fn1, fn, fu)
        if k in TC.CHECK_STEPS:
            saved[k] = u.copy()
        if time.perf_counter() - t0 > cell_wall and k < TC.N_STEPS:
            status = "cell wall cap after step %d" % k
            fail = {"mechanism": "cell wall cap", "step": k}
            break
    nd = len(rows)
    done = status == "ok"
    np.savez(os.path.join(ckdir, "%s__%s%s%s__cfl%g.npz" % (st["name"], arm, "" if slope == "fd" else "__" + slope,
                                                           {"carry": "", "reset": "__nokept", "recompute": "__recompute", "carry_tc": "__tc",
                                                            "reset_tc": "__nokept__tc", "recompute_tc": "__recompute__tc"}[kept], cfl)),
             **{"u_step%d" % k: v for k, v in saved.items()})
    errs = {}
    if refs is not None:
        for k, v in saved.items():
            errs[str(k)] = C.rel_err(v, refs[TC.mult_of(cfl, k)])
    capped = sum(1 for r in rows if r["capped"])
    inner_all = [i for r in rows for i in r["inner"]]
    clauses = {}
    for r in rows:
        clauses[str(r["stop"])] = clauses.get(str(r["stop"]), 0) + 1
    f_total = tot["f"] + nf_start
    wall_total = wall_steps + wall_start
    return {"state": st["name"], "arm": arm, "slope": slope, "kept": kept, "form": form, "opts": opts, "prec_label": rows[0]["prec"] if rows else None, "cfl": cfl, "dt": dt,
            "M": dt / st["h_rk3"], "dx": dx, "T_end": (1 + TC.N_STEPS) * dt, "n_steps_planned": TC.N_STEPS,
            "n_steps_done": sum(1 for r in rows if r["fail"] is None), "status": status, "completed": done,
            "fail": fail, "capped_steps": capped, "clauses": clauses, "errs": errs,
            "err_end": errs.get(str(TC.N_STEPS)), "f_start": nf_start, "f_steps": tot["f"], "f_total": f_total,
            "wall_start_s": wall_start, "wall_steps_s": wall_steps, "wall_total_s": wall_total,
            "f_per_step": tot["f"] / max(nd, 1), "wall_per_step_s": wall_steps / max(nd, 1),
            "passes_mean": float(np.mean([r["passes"] for r in rows])) if rows else None,
            "inner_per_pass_mean": float(np.mean(inner_all)) if inner_all else None,
            "inner_per_pass_max": int(max(inner_all)) if inner_all else None,
            "guard_refusals": sum(r["guard_refusals"] for r in rows),
            "counts_total": tot, "tim_total": tim, "steps": rows, "ws": ws.name,
            "w_mean": rows[0]["w_mean"] if rows else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state"); ap.add_argument("arm")
    ap.add_argument("--cfls", default=",".join("%g" % c for c in TC.LADDER))
    ap.add_argument("--cell-wall", type=float, default=1500.0)
    ap.add_argument("--slope", default="fd", choices=("fd", "cs"), help="T3: 'cs' = complex-step slope in G")
    ap.add_argument("--kept", default="carry", choices=("carry", "reset", "recompute"),
                    help="T3: 'reset' = no kept-space recycling; 'recompute' = C = A U rebuilt at every solve")
    ap.add_argument("--truecheck", action="store_true", help="GCRO true-residual check at convergence claims (E28 default "
                    "for new runs per ruling 2026-10-09); results get the suffix __tc")
    ap.add_argument("--smoke", type=int, default=0, help="smoke test: this many steps, results to results/T2/smoke_<ws>/")
    a = ap.parse_args()
    if a.smoke:
        TC.N_STEPS = a.smoke
        TC.CHECK_STEPS = (a.smoke,)
    # workflow control: arms listed in results/T2/logs/defer.txt are postponed (exit 3, not recorded as done);
    # a lock file prevents two queues running the same (state, arm, slope) at once (exit 4).
    deff = os.path.join(TC.LOGD, "defer.txt")
    if not a.smoke and os.path.exists(deff) and a.arm in open(deff).read().split():
        print("deferred:", a.state, a.arm, flush=True)
        sys.exit(3)
    lock = os.path.join(TC.LOGD, "lock_%s__%s__%s%s.lock" % (a.state, a.arm, a.slope, {"carry": "", "reset": "_nokept", "recompute": "_recompute"}[a.kept] + ("_tc" if a.truecheck else "")))
    if not a.smoke:
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 6 * 3600:
            print("locked (running elsewhere):", a.state, a.arm, flush=True)
            sys.exit(4)
        open(lock, "w").write(str(os.getpid()))
    try:
        _main(a)
    finally:
        if not a.smoke and os.path.exists(lock):
            os.remove(lock)


def _main(a):
    ws = P.get_ws()
    st = TC.build_state(a.state)
    d = TC.ws_dir(ws.name) if not a.smoke else os.path.join(TC.RES, "smoke_%s" % ws.name)
    os.makedirs(d, exist_ok=True)
    ckdir = os.path.join(d, "ck")
    os.makedirs(ckdir, exist_ok=True)
    fn = os.path.join(d, "%s__%s%s%s.json" % (a.state, a.arm, "" if a.slope == "fd" else "__" + a.slope,
                                             {"carry": "", "reset": "__nokept", "recompute": "__recompute"}[a.kept]
                                             + ("__tc" if a.truecheck else "")))
    res = json.load(open(fn)) if os.path.exists(fn) else {"cells": {}}
    res.update({"doc": __doc__, "state": a.state, "desc": st["desc"], "arm": a.arm, "arm_change": TC.ARM_CHANGE[a.arm],
                "arm_parent": TC.ARM_PARENT[a.arm], "slope": a.slope, "kept": a.kept, "form_opts": TC.ARMS[a.arm], "ws": ws.name, "ws_check": ws.check(),
                "N": st["N"], "dx": st["dx"], "kap0": st["kap0"], "heat_ratio": st["heat_ratio"], "mach": st["mach"],
                "smax": st["smax"], "h_rk3": st["h_rk3"], "h_ac": st["h_ac"], "h_heat": st["h_heat"], "tau_in": st["tau_in"],
                "cfl_convention": "acoustic CFL = max(c + |u|) dt / dx at U0", "why": "E28 T2 ladder: largest guarded step, "
                "cost at target error vs RK3 and the corrected split on the same linear-weight f; T3 stop classification"})
    refs, _ = load_ref(a.state) if not a.smoke else (None, None)
    for cfl in [float(x) for x in a.cfls.split(",")]:
        key = "%g" % cfl
        if key in res["cells"]:
            continue
        if not a.smoke:
            wait_for_ram(1.5)
        t0 = time.time()
        r = run_cell(st, a.arm, cfl, ws, refs, a.cell_wall, ckdir, a.slope, a.kept, a.truecheck)
        res["cells"][key] = r
        jdump(res, fn)
        log("%s %s CFL %g (M %.2f): %s; err %s; f/step %.1f; passes %.2f; inner/pass %.1f (max %s); capped %d; "
            "refusals %d; %.0f s" % (a.state, a.arm, cfl, r["M"], r["status"],
                                     ("%.2e" % r["err_end"]) if r["err_end"] is not None else "-", r["f_per_step"],
                                     r["passes_mean"] or -1, r["inner_per_pass_mean"] or -1, r["inner_per_pass_max"],
                                     r["capped_steps"], r["guard_refusals"], time.time() - t0))


if __name__ == "__main__":
    main()
