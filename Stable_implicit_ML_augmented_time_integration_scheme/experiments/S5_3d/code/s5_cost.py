"""S5 cost lane in 3-D (the 3-D analogue of HOI benchmark/prices.py + step_profile.py + the Cmeas parts of recost):

    python s5_cost.py prices  --case C --out ROOT [--state u0|ref:<c>|mid] [--nets]   price table of (case, N, GPU)
    python s5_cost.py recost  --runs DIR --prices ROOT --out DIR [--strict]           Cmeas of every S5 row from its ledger
    python s5_cost.py profile --case C --scheme rhem3|ark3 --M m --out DIR            per-step measured cost profile
    python s5_cost.py keys    --case C                                                  the key-coverage check (one context)

prices   tools/prices3d.build_price_table at the case's state (u0, a reference state ref:<c>, or 'mid' = the reference
         at the middle of the S5 window, the plan's "realistic state"): every primitive key, every vector-op key of the
         state size, the solves (converged, real and complex pole of the three-step scheme), and with --nets the net and
         feature keys of ml3d/nnprice (untrained nets of every default architecture unless ML3D_PRICE_NETS names model
         folders).  One CSV per (case, N, GPU model): <ROOT>/csv/prices3d_<case>_N<N>_<gpu>.csv.
recost   for every row of every S5 JSON in --runs: its ledger counts x the price table of (case, N, the run's GPU) ->
         Cmeas, T_model, the per-component C_<comp>, f count, and coverage = T_model / wall (wall = the run's median of 3
         after one warm-up).  Price-coverage preflight per row: a counted key without a price refuses that row ('refused:
         no price for ...'); --strict exits non-zero if any row was refused.  Writes RECOST.json + RECOST_TABLE.md.
profile  the HOI step_profile protocol in 3-D: one cold march (compiles; not profiled), then a march with the
         device-synchronised per-key timers ON (rhem3 timing=True, ARK3 timer); per step: the ledger counts, the timed
         seconds per key, t_step (synced), t_other = t_step - sum of the timed keys, the per-call price of each key
         measured IN this run (tau_k = time / count), Cmeas_step = sum_k n_k tau_k / tau_f and Cwall_step = t_step / tau_f.
keys     runs every 3-D path that charges the ledger (rhem3 defaults; rhem3 with the measured fallback and L at every
         iterate; rhem3 with untrained pass / estimator / predictor nets; ARK3; RK3) a few steps on the case and asserts
         that every key it charged is priced by prices3d + nnprice on the same case (tests/test_price_keys3d.py runs it).
One process per call; jax only inside the commands (pure python at import).
"""
import argparse
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import s5_run as S5  # noqa: E402  (sets the deterministic XLA flag; jax-free at import)
from integrators.tools import cost3d as CO  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402

MID = {"TGVL_64": 100, "KHr_64": 100, "SLABprm_64": 100, "H1_64": 452, "Q1a_64": 335, "HOT_64": 800,
       "TGV16": 12, "SLAB16": 12}


def state_of(case, how):
    if how == "u0":
        return case.u0, "u0 (t0)"
    c = MID.get(case.name) if how == "mid" else int(how.split(":", 1)[1])
    if c is None:
        return case.u0, "u0 (no mid-window reference point listed for %s)" % case.name
    if hasattr(case, "R31"):
        u = case.R31.load_ref(case.name, c, case.u0.shape)
    else:
        u = case.refs.get(int(c))
    if u is None:
        return case.u0, "u0 (reference at c = %s missing)" % c
    return u, "reference at c = %d (t0 + %d h_RK3)" % (c, c)


def cmd_prices(a):
    from integrators.tools import prices3d as PR
    case = S5.Case(a.case)
    u, desc = state_of(case, a.state)
    extra = {}
    if a.nets:
        from ml3d import nnprice
        extra = nnprice.price_callables(case.prob, u, h=case.h)
    N = int(u.shape[-1])
    path, pr = PR.build_price_table(case.prob, u, case.spec["M"][0] * case.h if case.spec["M"] else case.h, a.case, N,
                                    a.out, fields=_fields(case), extra=extra,
                                    note="state = %s" % desc)
    print("== price table %s (%d keys, state %s): f %.3g ms" % (path, len([k for k in pr if not k.startswith("_")]), desc,
                                                               1e3 * pr["f"]))
    return 0


def _fields(case):
    from ml3d.fields3d import Fields
    return Fields.from_context(case.cx, case.prob.w)


def cmd_recost(a):
    import glob
    out, refused = [], 0
    tables = {}
    for p in sorted(glob.glob(os.path.join(a.runs, "*.json"))):
        if os.path.basename(p).startswith("RECOST"):
            continue
        d = json.load(open(p))
        dev = d.get("gpu")
        for r in d.get("rows", []):
            o = {k: r.get(k) for k in ("case", "scheme", "M", "dt", "Nt", "err_T", "wall_s", "compile_s", "status",
                                         "f_count")}
            o["gpu"] = dev
            if not str(r.get("status", "")).startswith("ok") or not (r.get("ledger") or r.get("ledger_by_comp")):
                o["cost_status"] = "not priced: run status %s" % r.get("status")
                out.append(o)
                continue
            try:
                key = (r["case"], CO.grid_of(r["case"]), dev)
                if key not in tables:
                    tp = CO.find_table(a.prices, key[0], key[1], dev)
                    tables[key] = (tp, CO.load_prices(tp), CO.solve_its_of(tp))
                tp, pr, its = tables[key]
                c = CO.cost_row(r, pr, solve_its=its)
                o.update({k: c[k] for k in c if k.startswith(("C", "T_", "coverage", "solve_iteration"))})
                o["price_table"] = tp
                o["cost_status"] = "ok"
            except CO.PriceCoverageError as ex:
                o["cost_status"] = "refused: %s" % ex
                refused += 1
            except Exception as ex:                      # noqa: BLE001
                o["cost_status"] = "error: %s: %s" % (type(ex).__name__, str(ex)[:300])
                refused += 1
            out.append(o)
    os.makedirs(a.out, exist_ok=True)
    json.dump(S5.jsonable(out), open(os.path.join(a.out, "RECOST.json"), "w"), indent=1)
    L = ["# S5 measured cost per (case, scheme, M)", "",
         "Cmeas = sum of ledger counts x measured prices of (case, N, GPU model) / price of one f. Coverage = priced model "
         "time / measured wall (median of 3 after one warm-up). f = the exact f count.", "",
         "Shifted solves are priced per solve and rescaled to the run's mean GMRES iterations per solve (Cmeas); the "
         "plain per-solve figure is Cmeas (per solve).", "",
         "| case | scheme | M | dt | Nt | error at T | f | Cmeas | Cmeas (per solve) | C einv | C pass | C newton | C est | "
         "C start | wall s | coverage | cost status |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in out:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            o.get("case"), o.get("scheme"), CO.fmt(o.get("M"), "%g"), CO.fmt(o.get("dt")), CO.fmt(o.get("Nt"), "%d"),
            CO.fmt(o.get("err_T")), CO.fmt(o.get("f_count"), "%d"), CO.fmt(o.get("Cmeas"), "%.1f"),
            CO.fmt(o.get("Cmeas_per_solve"), "%.1f"),
            CO.fmt(o.get("C_einv"), "%.1f"), CO.fmt(o.get("C_pass"), "%.1f"), CO.fmt(o.get("C_newton"), "%.1f"),
            CO.fmt(o.get("C_est"), "%.1f"), CO.fmt(o.get("C_start"), "%.1f"), CO.fmt(o.get("wall_s"), "%.2f"),
            CO.fmt(o.get("coverage"), "%.2f"), o.get("cost_status")))
    open(os.path.join(a.out, "RECOST_TABLE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 1 if (a.strict and refused) else 0


def _diff(a, b):
    return {k: a.get(k, 0) - b.get(k, 0) for k in set(a) | set(b) if a.get(k, 0) - b.get(k, 0)}


def cmd_profile(a):
    import jax
    case = S5.Case(a.case)
    M = float(a.M) if "." in a.M else int(a.M)
    dt = M * case.h
    nint = max(3, int(math.floor(case.spec["cend"] / M + 1e-9)))
    if a.scheme == "rhem3":
        S5.run_rhem3(case, M)                            # cold: compiles every primitive and kernel (not profiled)
        from integrators.scheme import rhem3 as R3, march3 as M3
        sch = R3.RHEM3(case.prob, timing=True)
        timer, led = sch.timer, sch.led
    else:
        S5.run_ark3(case, M)
        from integrators.baseline import ark3 as A3
        timer = LG.SyncTimer(True)
        sch = A3.ARK3(case.prob, timer=timer)
        led = sch.led
    steps = []
    last = {"t": dict(timer.t), "n": dict(timer.n), "led": led.totals_by_key(), "w": time.perf_counter()}

    def snap(kind, t):
        w = time.perf_counter()
        tt, nn, ll = dict(timer.t), dict(timer.n), led.totals_by_key()
        steps.append({"kind": kind, "t": t, "t_step_s": w - last["w"], "timed_s": _diff(tt, last["t"]),
                      "timed_n": _diff(nn, last["n"]), "counts": _diff(ll, last["led"])})
        last.update(t=tt, n=nn, led=ll, w=time.perf_counter())

    if a.scheme == "rhem3":
        def on_start(S, recs):
            case.prob.take()
            LG.block(S["u"])
            snap("start", S["t"])

        def on_step(S, rec, u_prev):
            case.prob.take()
            LG.block(S["u"])
            snap(rec.get("kind"), S["t"])
        res = M3.march(sch, case.u0, case.t0, dt, case.t0 + nint * dt, start=case.spec["start"], on_start=on_start,
                       on_step=on_step, on_fail=lambda ex, info: case.prob.take())
        status = res["status"]
    else:
        def on_step(k, t, u):
            case.prob.take()
            LG.block(u)
            snap("ark3", t)
        res = A3.march(sch, case.u0, case.t0, dt, nint, on_step=on_step)
        status = res["status"]
    tot_t, tot_n = dict(timer.t), dict(timer.n)
    tau = {k: tot_t[k] / tot_n[k] for k in tot_t if tot_n.get(k)}
    tau_f = tau.get("f")
    for s in steps:
        tk = sum(s["timed_s"].values())
        s["t_other_s"] = s["t_step_s"] - tk
        if tau_f:
            s["Cmeas_step"] = sum(n * tau[k] for k, n in s["counts"].items() if k in tau) / tau_f
            s["Cwall_step"] = s["t_step_s"] / tau_f
            s["timed_share"] = tk / s["t_step_s"] if s["t_step_s"] > 0 else None
    out = {"case": a.case, "scheme": a.scheme, "M": M, "dt": dt, "status": status, "gpu": str(jax.devices()[0].device_kind),
           "tau_per_call_s": tau, "tau_f_s": tau_f, "steps": steps, "info": case.info,
           "note": "per-call prices measured IN this run (synced timers); t_other = host control flow, vector algebra, "
                   "Arnoldi bookkeeping (the untimed rest)"}
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "PROFILE__%s__%s__x%s.json" % (a.case, a.scheme, ("%g" % M).replace(".", "p")))
    json.dump(S5.jsonable(out), open(p, "w"), indent=1)
    body = [s for s in steps if s["kind"] not in ("start",)]
    for s in steps:
        print("== %-10s t %.5g  t_step %.3f s  timed %.0f%%  Cmeas_step %s  Cwall_step %s" % (
            s["kind"], s["t"], s["t_step_s"], 100 * (s.get("timed_share") or 0), CO.fmt(s.get("Cmeas_step"), "%.1f"),
            CO.fmt(s.get("Cwall_step"), "%.1f")))
    if body and tau_f:
        print("== mean regular step: Cmeas %.1f  Cwall %.1f  (tau_f %.3g ms)" % (
            sum(s["Cmeas_step"] for s in body) / len(body), sum(s["Cwall_step"] for s in body) / len(body), 1e3 * tau_f))
    print("== profile written:", p)
    return 0 if str(status).startswith("ok") else 1


def charged_keys(case, nsteps=3):
    """every ledger key the 3-D paths charge on this case (a few steps each)"""
    import jax
    from integrators.scheme import rhem3 as R3, march3 as M3
    from integrators.baseline import ark3 as A3
    from ml3d import models3d
    keys = {}
    M = case.spec["M"][-1] if case.spec["M"] else 1
    dt = M * case.h
    t_end = case.t0 + (2 + nsteps) * dt

    def run3(tag, **kw):
        sch = R3.RHEM3(case.prob, **kw)
        r = M3.march(sch, case.u0, case.t0, dt, t_end, start=case.spec["start"], on_step=lambda S, rec, u: case.prob.take(),
                     on_start=lambda S, recs: case.prob.take(), on_fail=lambda ex, info: case.prob.take())
        keys[tag] = {"status": r["status"], "keys": sorted(sch.led.totals_by_key())}

    run3("rhem3 defaults")
    run3("rhem3 measured fallback, L at every iterate", fallback="measured", L_at="iterate", pred="quintic")
    fields = _fields(case)
    nets = dict(pass_net=models3d.build("N2", "dil2t", variant="full", name="N2_dil2t_full"),
                est_net=models3d.build("N3", name="N3_mlp"), pred_net=models3d.build("P1", "small", variant="full",
                                                                                   name="P1_small_full"))
    nets["est_net"].meta.setdefault("mu", [0.0] * 9)      # untrained: identity standardisation (keys only, no numbers)
    nets["est_net"].meta.setdefault("sd", [1.0] * 9)
    run3("rhem3 with pass / estimator / predictor nets", fields=fields, est="ml", pred="ml3", **nets)
    sch = A3.ARK3(case.prob)
    r = A3.march(sch, case.u0, case.t0, dt, nsteps, on_step=lambda k, t, u: case.prob.take())
    keys["ark3"] = {"status": r["status"], "keys": sorted(sch.led.totals_by_key())}
    rk = S5.run_rk3(case, 1)
    keys["rk3"] = {"status": rk[3]["status"], "keys": sorted(rk[3]["ledger"])}
    return keys, nets


def priced_keys(case, nets):
    from integrators.tools import prices3d as PR
    from ml3d import nnprice
    extra = nnprice.price_callables(case.prob, case.u0, nets=list(nets.values()), h=case.h)
    k, _ = PR.price_keys(case.prob, case.u0, case.h, fields=_fields(case), extra=extra)
    return set(k)


def cmd_keys(a):
    case = S5.Case(a.case)
    ch, nets = charged_keys(case)
    pk = priced_keys(case, nets)
    bad = {}
    for tag, d in ch.items():
        miss = sorted(k for k in d["keys"] if k not in pk and k not in LG.INFO_KEYS)
        print("== %-45s %s: %d keys, unpriced %s" % (tag, d["status"], len(d["keys"]), miss or "none"))
        if miss:
            bad[tag] = miss
    print("== priced keys:", sorted(pk))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prices")
    p.add_argument("--case", required=True, choices=sorted(S5.CASES))
    p.add_argument("--state", default="mid")
    p.add_argument("--nets", action="store_true")
    p.add_argument("--out", required=True)
    r = sp.add_parser("recost")
    r.add_argument("--runs", required=True)
    r.add_argument("--prices", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--strict", action="store_true")
    q = sp.add_parser("profile")
    q.add_argument("--case", required=True, choices=sorted(S5.CASES))
    q.add_argument("--scheme", default="rhem3", choices=("rhem3", "ark3"))
    q.add_argument("--M", required=True)
    q.add_argument("--out", required=True)
    k = sp.add_parser("keys")
    k.add_argument("--case", required=True, choices=sorted(S5.CASES))
    a = ap.parse_args()
    sys.exit({"prices": cmd_prices, "recost": cmd_recost, "profile": cmd_profile, "keys": cmd_keys}[a.cmd](a))


if __name__ == "__main__":
    main()
