"""lad.py -- HERM vs HERMES dt ladder (Sanaa 13 Nov; plan accepted, items 1-10).  Additive: no existing file edited.
Arms (one tree, one code version):
  HERM    nof.py run --arm plain              (rhem3 preset g10p, plain Picard + halves, net off)
  HERMES  il_gen_nocap.py run --arm IL2       (60-epoch net stage4b/model_zm 6791ddf5, gate caps 1e300, stop/reject D)
Phases (each resumable: done markers; a finished item is skipped on requeue):
  table   component price table per case (KHr_64, TGVL_64) by lowq_recost/code/rcs.py (byte copy of 1b542438: the V2
          k^2 solve model), patched in-process like pe_cfl_sweep's pec_rcs (P1 ltj job '2' wiring = g10p.wire, P2 the
          case + HERM-only families, P3 n_gen = W), + the net forward 'nn[model]' timed on the same states (alone).
  runs    the ladder: dt = base x {1, 1/2, 1/4, 1/8, 1/16} (KH N 80.., TGV N 65..), both arms, packed P at a time on the
          one L40S (longest first), IL_REC_OFF=1, --no-save, --no-eps; a 1/32 rung is added per flow when the HERM
          full-pass median q_phi does not straddle 0.4.
  perpass one mid-window step per flow at the base dt, both arms: every pass iterate of the full attempt (and, when it
          is rejected, of the dt/2 pieces), u* per solve by Newton-Krylov (rhem3 fixed_point_full_nk / onestep_full_nk,
          exact J.f as n2d3's newton_exact) to tol 1e-13 (1 + |u|); per-pass CSV.
  report  table A (CSV + MD) and the B CSVs; a done-marker check (rc 1 when any planned item lacks its marker).
Commands: <py> -B lad.py {preflight|table|runs|perpass|report|check} --out OUT [--case C] [--nproc P]"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import types

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)                                     # experiments/S5_3d/nn2_inloop1
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
IL_CODE = os.path.join(INL, "code")
NOF_CODE = os.path.join(S5, "nn2_netonoff", "code")
RCS_CODE = os.path.join(S5, "lowq_recost", "code")
RCS_BLOB = "rcs.py of 1b542438 (V2, quadratic solve model)"
FLOWS = {"KHr_64": 80, "TGVL_64": 65}                          # base N (= stage 5b's)
LADDER = (1, 2, 4, 8, 16)                                      # N = base x m  (dt = base dt / m)
EXTRA = 32
ARMS = ("HERM", "HERMES")
NET_DIR_REL = "stage4b/model_zm"
NET_SHA = "6791ddf5d9af0d134af8d49d1ca8ad9b7bb23e90d3e8b0a5a924c70c844253d1"
WINDOW = 2000
PP_STEP = {"KHr_64": 38, "TGVL_64": 31}                         # perpass: mid-window step at the base dt
NK_TOL = 1e-13
TRAIN_RUNGS = {"KHr_64": (65, 80, 100), "TGVL_64": (50, 65, 80)}   # stage-1 generation rungs (full steps + pieces)


def say(m):
    print("[lad %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def rjson(p):
    with open(p) as fh:
        return json.load(fh)


def data_root():
    return os.environ["IL_DATA_ROOT"]


# ================================================================================================ phase 1: price table
def load_rcs():
    if RCS_CODE not in sys.path:
        sys.path.insert(0, RCS_CODE)
    import rcs as R
    return R


def patch_rcs(R, case_name, n_base):
    """P1-P3 (the pec_rcs pattern) for the S5 smooth-flux cases (ltj job '2')"""
    for d in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code")):
        if d not in sys.path:
            sys.path.insert(1, d)

    def _stack2(real):
        import g10p as G1
        L, H = G1.wire()
        w0 = H.wire_case

        def wire_case(ns, name):                                 # the reference lives in G10P_SRC_OUT / WORK
            ns2 = argparse.Namespace(**dict(vars(ns), out=os.environ["G10P_SRC_OUT"], work=os.environ["G10P_SRC_WORK"]))
            return w0(ns2, name)
        H.wire_case = wire_case
        return types.SimpleNamespace(F=None, H=H, S=L.S, STATE=L.STATE)
    R._stack = _stack2
    R.CASE = case_name
    R.CASE_OF[0] = case_name
    R.SCHEMES = {"hermes": dict(N=int(n_base), runner="arm", arm="g10p_plain", comparator=None, variant=None,
                                words="HERM: rhem3 preset g10p (base N %d)" % n_base)}
    R.TFAMILIES = tuple(x for x in R.TFAMILIES if x[1] == "hermes")
    R.TSCHEME = {"hermes": R.TSCHEME["hermes"]}
    R.rk_step_keys = lambda case, u, jax, dts: {}
    k0 = R.state_keys

    def state_keys(case, u, NJ, LG, jnp, jax, dts):
        keys, f0 = k0(case, u, NJ, LG, jnp, jax, dts)
        fn = nn_forward_fn(u, jnp)
        if fn is not None:
            keys["nn[model]"] = fn
        return keys, f0
    R.state_keys = state_keys
    return R


_NET = {}


def nn_forward_fn(u, jnp):
    """the HERMES net's forward (the run's 'nn[model]' charge: net.infer on one (cin, 64^3) sample), the stamped
    zero-mean 60-epoch net loaded as in production (il_net.activate, nzm.activate, models.load_net)"""
    try:
        if "net" not in _NET:
            for d in (IL_CODE, os.path.join(S5, "nn2_lock2", "code")):
                if d not in sys.path:
                    sys.path.insert(0, d)
            import il_net
            import nzm
            il_net.activate()
            nzm.activate()
            from ml3d.g7 import models as Mo
            net = Mo.load_net(os.path.join(data_root(), NET_DIR_REL))
            cin = int(il_net.CIN)
            _NET.update(net=net, cin=cin)
        net, cin = _NET["net"], _NET["cin"]
        x = jnp.concatenate([u] * (cin // u.shape[0] + 1), axis=0)[:cin].astype(jnp.float32)
        net.infer(x)
        _NET["ok"] = True
        return lambda: net.infer(x)
    except Exception as ex:                                     # noqa: BLE001  recorded; nn priced as missing
        _NET["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
        say("nn[model] not timed: %s" % _NET["error"])
        return None


def table(a):
    R = load_rcs()
    case = a.case
    tj = os.path.join(R.rroot(a.out), "table", "%s.json" % case)
    if os.path.exists(tj) and R.rjson(tj).get("complete"):
        say("table %s: done (skip)" % case)
        return 0
    patch_rcs(R, case, FLOWS[case])
    ns = argparse.Namespace(out=a.out, work=a.work, reps=None, n_gen=4 * WINDOW, rep_n=None, window=str(WINDOW),
                            toy_N={"hermes": FLOWS[case]})
    rc = R.table(ns, real=False)
    if rc == 0 and os.path.exists(tj):
        T = R.rjson(tj)
        T["lad"] = dict(case=case, N_base=FLOWS[case], rcs=RCS_BLOB, nn=dict(_NET.get("error") and {"error": _NET["error"]}
                                                                             or {"timed": bool(_NET.get("ok"))}),
                        rule="pec_rcs pattern: ltj job '2' (g10p.wire), HERM g10p families only, n_gen = 4 W (RK3 at h_RK3/4)")
        R.wjson(tj, T)
    return rc


# ================================================================================================ phase 2: the ladder
def run_id(flow, N, arm):
    return "%s_N%05d_%s" % (flow, N, arm)


def arm_dir(out, flow, N, arm):
    return os.path.join(out, "runs", flow, "N%04d" % N, "plain" if arm == "HERM" else "IL2")


def run_done(out, flow, N, arm):
    p = os.path.join(out, "done", run_id(flow, N, arm) + ".rc")
    s = os.path.join(arm_dir(out, flow, N, arm), "summary.json")
    try:
        return open(p).read().strip() == "0" and bool(rjson(s).get("complete"))
    except (OSError, ValueError):
        return False


def cmd_of(out, flow, N, arm, py):
    if arm == "HERM":
        return ([py, "-B", os.path.join(NOF_CODE, "nof.py"), "run", "--case", flow, "--N", str(N), "--arm", "plain",
                 "--out", os.path.join(out, "runs"), "--no-save", "--no-eps"], {})
    return ([py, "-B", os.path.join(IL_CODE, "il_gen_nocap.py"), "run", "--case", flow, "--N", str(N), "--arm", "IL2",
             "--out", os.path.join(out, "runs"), "--no-save", "--no-eps"],
            dict(IL_REC_OFF="1", N2D3_NET=os.path.join(data_root(), NET_DIR_REL), N2D3_NET_SHA256=NET_SHA,
                 N2D3_V3_NET_STOP_READS="D"))


def plan(out):
    """[(flow, N, arm)]: the 5 rungs + the 1/32 rung when out/extra.json says so"""
    ex = rjson(os.path.join(out, "extra.json")) if os.path.exists(os.path.join(out, "extra.json")) else {}
    items = []
    for flow, nb in FLOWS.items():
        ms = list(LADDER) + ([EXTRA] if ex.get(flow) else [])
        for m in ms:
            for arm in ARMS:
                items.append((flow, nb * m, arm))
    return items


def run_pool(out, items, nproc, py, mf):
    """run the items not done, at most nproc at a time, longest (largest N) first; rc files written by the child"""
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    os.makedirs(os.path.join(out, "log"), exist_ok=True)
    todo = sorted([it for it in items if not run_done(out, *it)], key=lambda t: (-t[1], t[0], t[2]))
    say("runs: %d of %d to do, %d at a time" % (len(todo), len(items), nproc))
    live = []
    while todo or live:
        while todo and len(live) < nproc:
            flow, N, arm = todo.pop(0)
            cmd, env_add = cmd_of(out, flow, N, arm, py)
            env = dict(os.environ, NOF_OUT=os.path.join(out, "runs"), XLA_PYTHON_CLIENT_PREALLOCATE="false",
                       XLA_PYTHON_CLIENT_MEM_FRACTION=str(mf), **env_add)
            rid = run_id(flow, N, arm)
            lf = open(os.path.join(out, "log", rid + ".log"), "a")
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=SI)
            live.append((p, lf, rid))
            say("start %s (pid %d)" % (rid, p.pid))
        time.sleep(10)
        for x in list(live):
            p, lf, rid = x
            if p.poll() is not None:
                lf.close()
                with open(os.path.join(out, "done", rid + ".rc"), "w") as fh:
                    fh.write("%d\n" % p.returncode)
                say("end %s rc %d" % (rid, p.returncode))
                live.remove(x)


def q_full_median(out, flow, N, arm="HERM"):
    """median of q_phi over the full-attempt passes (k >= 1) of a run (passes.csv)"""
    p = os.path.join(arm_dir(out, flow, N, arm), "passes.csv")
    qs = []
    try:
        with open(p) as fh:
            for r in csv.DictReader(fh):
                if r.get("kind") == "full" and r.get("q_phi") not in ("", None):
                    try:
                        q = float(r["q_phi"])
                    except ValueError:
                        continue
                    if math.isfinite(q):
                        qs.append(q)
    except OSError:
        return None
    qs.sort()
    return qs[len(qs) // 2] if qs else None


def runs(a):
    py = sys.executable
    items = plan(a.out)
    run_pool(a.out, items, a.nproc, py, a.mem_fraction)
    ex = rjson(os.path.join(a.out, "extra.json")) if os.path.exists(os.path.join(a.out, "extra.json")) else {}
    add = {}
    for flow, nb in FLOWS.items():
        qs = [q_full_median(a.out, flow, nb * m) for m in LADDER]
        qs = [q for q in qs if q is not None]
        crosses = bool(qs) and min(qs) < 0.4 < max(qs)
        say("%s HERM q_k medians %s: crosses 0.4: %s" % (flow, ["%.3g" % q for q in qs], crosses))
        if not crosses and not ex.get(flow):
            add[flow] = True
    if add:
        wjson(os.path.join(a.out, "extra.json"), dict(ex, **add))
        say("adding the 1/32 rung for %s" % sorted(add))
        run_pool(a.out, plan(a.out), a.nproc, py, a.mem_fraction)
    return 0


# ================================================================================================ phase 3: per-pass
def perpass(a):
    """one process per (flow, arm): march to step PP_STEP with --max-steps, record every pass iterate of that step's
    full attempt (and pieces when it is rejected), then u* per solve and the per-pass CSV"""
    flow, arm = a.case, a.arm
    csvp = os.path.join(a.out, "perpass", "%s_%s_step%03d.csv" % (flow, arm, PP_STEP[flow]))
    if os.path.exists(csvp):
        say("perpass %s %s: done (skip)" % (flow, arm))
        return 0
    for d in (NOF_CODE, IL_CODE, os.path.join(S5, "nn2_lock2", "code"), os.path.join(S5, "nn2_data_v3", "code")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import nof_core as K
    import numpy as np
    target = PP_STEP[flow]
    box = dict(sch=None, rec=None, S=None, ev=[], solves=[])
    inst0 = K.install

    def install(sch, rec, *aa, **kk):
        r = inst0(sch, rec, *aa, **kk)
        box["sch"], box["rec"] = sch, rec
        hook0 = sch.pass_hook
        step0 = sch.step

        def step(S, dt, tight=False):
            if len(rec.steps) == target:
                box["S"] = {k: np.array(S[k]) for k in ("u", "um", "uq", "f", "fm", "fq", "Jf")}
                box["S"]["t"] = float(S["t"])
                box["dt"] = float(dt)
            return step0(S, dt, tight=tight)
        sch.step = step

        def hook(ev):
            if getattr(rec, "step_i", None) == target:
                e = {k: (np.array(v) if hasattr(v, "shape") and getattr(v, "ndim", 0) > 0 else v) for k, v in ev.items()}
                box["ev"].append(e)
            return hook0(ev)
        sch.pass_hook = hook
        return r
    K.install = install
    argv = ["run", "--case", flow, "--N", str(FLOWS[flow]), "--out", os.path.join(a.out, "perpass_runs"),
            "--max-steps", str(target + 1), "--no-save", "--no-eps"]
    if arm == "HERM":
        import nof
        rc = nof.main(argv + ["--arm", "plain"])
    else:
        os.environ.update(IL_REC_OFF="1", N2D3_NET=os.path.join(data_root(), NET_DIR_REL), N2D3_NET_SHA256=NET_SHA,
                          N2D3_V3_NET_STOP_READS="D")
        import il_gen_nocap  # noqa: F401  (the IL2 arm with the caps removed)
        import il_gen as G
        rc = G.main(argv + ["--arm", "IL2"])
    say("perpass %s %s: march rc %s, %d events at step %d" % (flow, arm, rc, len(box["ev"]), target))
    if not box["ev"] or box["S"] is None:
        raise SystemExit("perpass: no events recorded at step %d" % target)
    rows = perpass_rows(box, flow, arm, target, np)
    os.makedirs(os.path.dirname(csvp), exist_ok=True)
    cols = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(csvp + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(csvp + ".tmp", csvp)
    say("perpass %s %s: %d rows -> %s" % (flow, arm, len(rows), csvp))
    return 0


def perpass_rows(box, flow, arm, target, np):
    import jax.numpy as jnp
    from integrators.scheme import rhem3 as R3
    sch = box["sch"]
    p = sch.p
    solves, cur = [], None
    for e in box["ev"]:
        if e.get("ev") == "begin":
            cur = dict(kind=e["kind"], h=float(e["h"]), t0=e.get("t0"), t1=e.get("t1"), nu=float(e["nu"]),
                       u0=e.get("u0"), depth=e.get("depth"), attempt=e.get("attempt"), passes=[], end=None)
            solves.append(cur)
        elif e.get("ev") == "pass" and cur is not None:
            cur["passes"].append(e)
        elif e.get("ev") == "end" and cur is not None:
            cur["end"] = dict(ok=bool(e.get("ok")), reason=str(e.get("reason")))
    full_rejected = any(s["kind"] == "full" and s["end"] and not s["end"]["ok"] for s in solves)
    keep = [s for s in solves if s["kind"] == "full" or (full_rejected and s.get("depth") in (0, None))]
    rows = []
    if True:
        import n2d3_core as N2K
        import n2d3_names as N2M
        N2M.NEWTON_TOL = NK_TOL                                 # u*: n2d3's newton_exact (exact J.f, full Jacobian NK)
        S = {k: jnp.asarray(v) for k, v in box["S"].items() if k != "t"}
        S["t"] = box["S"]["t"]
        for si, s in enumerate(keep):
            last = min(s["passes"], key=lambda e: float(e.get("nd") or float("inf")))   # smallest |D|: Newton start
            ustart = jnp.asarray(last["u"]) + jnp.asarray(last.get("D", last["d"]))
            t1 = time.perf_counter()
            if s["kind"] == "full":
                ctx = dict(S, kind="three", u_pred=ustart, h=s["h"], u_next=None, start_name="last iterate + D",
                           start_k=int(last["k"]))
            else:
                ctx = dict(kind="one", u0=jnp.asarray(s["u0"]), t0=float(s["t0"]), h=s["h"], uP=ustart, u_acc=None,
                           start_name="last iterate + D", start_k=int(last["k"]))
            ustar, info = N2K.newton_exact(sch, ctx, "perpass/%s/%s/%d" % (flow, arm, si))
            if ustar is None:
                say("perpass: u* not converged for solve %d (%s): %s" % (si, s["kind"], info))
                continue
            us = np.asarray(ustar, dtype=np.float64)
            prev_e = prev_D = None
            ncalls = 0
            for e in s["passes"]:
                uk = np.asarray(e["u"], dtype=np.float64)
                d = np.asarray(e["d"], dtype=np.float64)
                D = np.asarray(e["D"], dtype=np.float64) if e.get("D") is not None else d
                ek = float(np.linalg.norm(uk - us))
                nD = float(np.linalg.norm(D))
                ncalls += int(bool(e.get("net_on")))
                rows.append(dict(flow=flow, arm=arm, dt=box["dt"], step=target, solve=si, kind=s["kind"],
                                 attempt=s.get("attempt"), depth=s.get("depth"), h=s["h"], h_over_dt=s["h"] / box["dt"],
                                 k=int(e["k"]), e_k_l2=ek, e_k_solver=float(p.norm(jnp.asarray(uk - us))),
                                 d_l2=float(np.linalg.norm(d)), D_l2=nD, nd_solver=e.get("nd"), nu=s["nu"],
                                 q_phi=e.get("q_gate", e.get("q")), q_D=e.get("q_D", e.get("q")),
                                 rho_e=(ek / prev_e if prev_e else None), rho_D=(nD / prev_D if prev_D else None),
                                 net_on=int(bool(e.get("net_on"))), net_calls_cum=ncalls, test=e.get("test"),
                                 act=e.get("act"), pass_cap=R3.PASS_CAP, solve_end_ok=(s["end"] or {}).get("ok"),
                                 solve_end_reason=(s["end"] or {}).get("reason"), ustar_route="n2d3 newton_exact, exact J.f, full-Jacobian NK, tol %.0e (1+|u|)" % NK_TOL,
                                 ustar_converged=info.get("converged"), ustar_res=info.get("res"), ustar_tol=NK_TOL,
                                 ustar_its=info.get("its"), ustar_wall_s=round(time.perf_counter() - t1, 2)))
                prev_e, prev_D = ek, nD
    return rows


# ================================================================================================ report / check
def check(a):
    items = plan(a.out)
    bad = [run_id(*it) for it in items if not run_done(a.out, *it)]
    R = load_rcs()
    tabs = [c for c in FLOWS if not (os.path.exists(os.path.join(R.rroot(a.out), "table", c + ".json")) and
                                     R.rjson(os.path.join(R.rroot(a.out), "table", c + ".json")).get("complete"))]
    pp = [(f, ar) for f in FLOWS for ar in ARMS
          if not os.path.exists(os.path.join(a.out, "perpass", "%s_%s_step%03d.csv" % (f, ar, PP_STEP[f])))]
    tA = os.path.exists(os.path.join(a.out, "tableA.csv"))
    say("check: runs missing %s; tables missing %s; perpass missing %s; table A %s" % (bad, tabs, pp, tA))
    return 0 if not (bad or tabs or pp or not tA) else 1


def report(a):
    R = load_rcs()
    qt = {}
    for c in FLOWS:
        tj = os.path.join(R.rroot(a.out), "table", c + ".json")
        if os.path.exists(tj):
            patch_rcs(R, c, FLOWS[c])
            qt[c] = R.quad_tables(R.rjson(tj))[0].get("hermes")
    rows = []
    for flow, N, arm in plan(a.out):
        d = arm_dir(a.out, flow, N, arm)
        try:
            sm, rw = rjson(os.path.join(d, "summary.json")), rjson(os.path.join(d, "row.json"))
        except (OSError, ValueError):
            rows.append(dict(flow=flow, N=N, arm=arm, note="run missing"))
            continue
        led = dict(rw.get("ledger") or {})
        lbc = rw.get("ledger_by_comp") or {}
        start = lbc.get("start") if isinstance(lbc, dict) else None
        excl = {k: led.pop(k) for k in list(led) if k.startswith("feat[") or k == "kappa"}   # feature build: not costed
        C = miss = None
        if qt.get(flow):
            C, miss = R.cost_feq_q(dict(ledger=led, ledger_start=start or {}), qt[flow], ops=False)
            if start:
                C -= R.cost_feq_q(dict(ledger=start, ledger_start={}), qt[flow], ops=False)[0]
        nb = FLOWS[flow]
        q_off = q_full_median(a.out, flow, N)
        h = float(rw.get("h_rk3") or 0) or None
        rows.append(dict(
            flow=flow, lam=rw.get("lam", rw.get("lambda", "not recorded")), grid="64^3", window_h_rk3=WINDOW,
            dt=rw.get("dt"), dt_over_h_rk3=rw.get("dt_over_h_rk3"), N=N, steps=sm.get("n_steps"), arm=arm,
            q_k_herm_full_median=q_off, passes_per_step_after_start=sm.get("passes_per_step"),
            C_component_feq_after_start=C, C_missing_keys=";".join(miss or []),
            C_excluded_feature_build=";".join("%s:%s" % kv for kv in sorted(excl.items())),
            feq_injob_head=(sm.get("cost") or {}).get("cost_head") if isinstance(sm.get("cost"), dict) else None,
            eps_T_rel_l2=sm.get("err_T_rel_l2"), eps_T_scheme=sm.get("err_T_scheme_norm"),
            full_rejected=int(sm.get("full_attempts_rejected") or 0) > 0,
            full_rejected_count=sm.get("full_attempts_rejected"), n_full_attempts=sm.get("n_full_attempts"),
            in_training_set=("yes: full steps + pieces (stage-1 rung)" if N in TRAIN_RUNGS[flow] else
                             "pieces only (dt = base/%d = a piece size of rung %d)" % (N // nb, nb) if N // nb in (2, 4, 8, 16)
                             else "no"),
            completed=sm.get("completed"), net_calls=sm.get("net_calls")))
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(os.path.join(a.out, "tableA.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    md = ["# HERM vs HERMES (60-epoch net, no caps): dt ladder", "",
          "C = component-table f-eq after the start (lowq_recost rcs V2 k^2 solve model, per-case table measured "
          "alone in this job; feature build excluded, net forward priced); in-job f-eq beside it.  q_k = median "
          "q_phi over the full-step passes of the HERM run at that dt (on both rows).  Training note: stage-1 "
          "generation ran KH N 65/80/100 and TGV N 50/65/80 (full steps + pieces at dt/2..dt/16); the halved rungs "
          "appear in training only as piece sizes.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join("%.4g" % v if isinstance(v, float) else str(v) for v in (r.get(c, "") for c in cols))
                  + " |")
    with open(os.path.join(a.out, "tableA.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    say("table A: %d rows" % len(rows))
    return 0


def preflight(a):
    """CPU, no runs: real modules import, the options of both arms, the plan, the net sha, the rcs patches"""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    for d in (NOF_CODE, IL_CODE, os.path.join(S5, "nn2_lock2", "code")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import il_gen_nocap as NC
    NC.check()
    R = patch_rcs(load_rcs(), "KHr_64", FLOWS["KHr_64"])
    assert hasattr(R, "quad_tables") and hasattr(R, "cost_feq_q"), "rcs is not V2"
    got = hashlib.sha256(open(os.path.join(data_root(), NET_DIR_REL, "weights.pkl"), "rb").read()).hexdigest()
    assert got == NET_SHA, (got, NET_SHA)
    import nof  # noqa: F401
    import n2d3_core  # noqa: F401
    items = plan(a.out)
    say("preflight OK: %d runs planned %s; rcs families %s; net sha ok" % (
        len(items), sorted(set((f, N) for f, N, _ in items)), [x[0] for x in R.TFAMILIES]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preflight", "table", "runs", "perpass", "report", "check"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--nproc", type=int, default=10)
    ap.add_argument("--mem-fraction", type=float, default=0.085)
    a = ap.parse_args(argv)
    return {"preflight": preflight, "table": table, "runs": runs, "perpass": perpass, "report": report,
            "check": check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
