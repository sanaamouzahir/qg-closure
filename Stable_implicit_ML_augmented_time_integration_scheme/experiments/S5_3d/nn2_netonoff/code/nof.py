"""nof.py -- NET ON / NET OFF solver run (combined NN2 diagnostic job, task c, Sanaa's order 11 Nov 2026).
The g10p scheme (rhem3 preset 'g10p': stop rule v3, L re-formed at the iterate every pass, plain floor 3e-10, reject at a
clean q > 1 from pass 2) over the FULL window (2000 h_RK3) of one case at one rung, twice: net OFF (plain Picard) and net
ON (the out-of-loop NN2 v2.1 net n2v2_out, weights sha pinned; it acts in the full-step attempts AND in every fallback
piece, substep_net 'on'; the stop reads D = d + c, Sanaa's ruling 11 Nov).
Thin: nothing numerical is written here.  Wiring = the in-loop generator's (nn2_data_v3/code/n2d3.py make_scheme_net:
g10p.wire -> ltj.wire('2') + sfc.patch(run_ltj2) + hfa.wire_scheme; arm opts {'preset': 'g10p'} (+ v3_net_stop_reads);
the net checked by n2d3_core.net_input and loaded by ml3d.g7.models.load_net), the full-window run = hfa.one_run
(s5_run.cell -> nnj.run_arm -> march3, start 'ramp1d', fallback 'halves'), the reference = run_ltj2's smooth-flux record
(hfa.load_ref / wire_case: errors at every 100 h_RK3 and at T, scheme norm and rel l2 = the existing tables' measures),
the per-step record = hfa._install_log, the cost = hfa_report (ledger counts x the locked L40S price table, f-eq, start
excluded headline = bn.price_row's rule).  Added (record only, nof_core): the per-pass / per-solve recorder on rhem3's
pass_hook, net forward timing, step walls, the runtime finite guard.
Commands
  <jax py> -B nof.py run --case KHr_64 --N 80 --arm plain|net [--max-steps k] [--toy16]   one arm (resumable: skipped
                                                                                         when its summary is complete)
  python -B nof.py compare [--out O]                       side-by-side table of every (case, N) with both arms + the
                                                           cross-check against the stored g10_plain row (no jax)
Environment (job inputs; refused when unset where needed): NOF_OUT (output root), G10P_SRC_OUT / G10P_SRC_WORK (run_ltj2
OUT / WORK, READ ONLY: the reference), G10P_PRICE_ROOT (the locked price tables; optional: unpriced without it), net arm:
N2D3_NET (model dir), N2D3_NET_SHA256 (REQUIRED 64-hex pin), N2D3_V3_NET_STOP_READS (default and only accepted value 'D').
NOF_G10_ROWS (optional): run_ltj2's runs folder for the g10_plain cross-check.
Exit 0 ok; 1 the run broke / code error; 2 refused; 3 finite guard (non-finite accepted state); 5 smoke check failed."""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                          # the stamped tree FIRST
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "nn2_data_v3", "code"), os.path.join(S5, "code"),
           os.path.join(S5, "halves_fullT_vs_ark3", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import nof_core as K  # noqa: E402  (no jax)

PRESET = "g10p"
WINDOW = 2000
DEFAULT_N = {"KHr_64": 80, "TGVL_64": 65}
STOP_READS = "D"                                               # Sanaa's ruling 11 Nov (settled)
ARMS = {"plain": dict(net=False, substep_net="off", words="g10p, plain Picard, no net (net OFF)"),
        "net": dict(net=True, substep_net="on", words="g10p + the out-of-loop NN2 v2.1 net n2v2_out in every full-step "
                                                      "attempt and every fallback piece, stop reads D = d + c (net ON)")}
# 11 Nov diagnostic job (SPEC.txt): arms A, B1, B2, B3, C1, C2, C3, P, P2 (nof_core.DIAG_ARMS); 'plain' / 'net' kept
for _k, _v in K.DIAG_ARMS.items():
    ARMS[_k] = dict(net=_v["net"], substep_net=("on" if _v["net"] else "off"), words=_v["words"], diag=True)
OWN_FILES = ("nof.py", "nof_core.py", "nof_task.sh", "nof_piece_law.json")
PIECE_LAW = os.path.join(CODE, "nof_piece_law.json")
PIECE_LAW_SHA256 = "1cfebbffcac0d962caa85a439e43ca293ad8f29680ad272341b63ee7d2c2a353"           # frozen fit (nof.py freeze-law); arms P / P2 refuse any other bytes
PIECE_LAW_SRC = os.path.join("C:" + os.sep, "Users", "mouza", "Downloads", "piece_pass_validity_20261111",
                             "richardson_pairs.csv")


def say(msg):
    print("[nof %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


class Refused(Exception):
    pass


def env(k, required=True):
    v = os.environ.get(k)
    if required and not v:
        raise Refused("job input %s is not set" % k)
    return v


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arm_dir(out, case, N, arm):
    return os.path.join(out, case, "N%04d" % int(N), arm)


def summary_done(d):
    p = os.path.join(d, "summary.json")
    if not os.path.exists(p):
        return False
    try:
        return bool(json.load(open(p, encoding="utf-8")).get("complete"))
    except ValueError:
        return False


def tree_commit():
    p = os.path.join(SI, "DEPLOY_COMMIT.txt")
    if not os.path.isfile(p):
        return None
    import re
    for tok in open(p, encoding="utf-8").read().split():
        if re.fullmatch(r"[0-9a-f]{40}", tok):
            return tok
    return None


def net_input(arm):
    """net arm: n2d3_core.net_input (complete, weights sha = manifest, v2.1, data preset label g10p) with the pin
    N2D3_NET_SHA256 REQUIRED here; stop reads 'D' only.  plain: none."""
    if not ARMS[arm]["net"]:
        return dict(net="none", net_weights_sha256=None, net_preset=None, net_name=None)
    import n2d3_core as NK
    pin = env("N2D3_NET_SHA256")
    if len(pin.strip()) != 64:
        raise Refused("N2D3_NET_SHA256 must be the full 64-hex sha256")
    sr = (os.environ.get("N2D3_V3_NET_STOP_READS") or STOP_READS).strip()
    if sr != STOP_READS:
        raise Refused("N2D3_V3_NET_STOP_READS=%r: this run is ruled 'D' (Sanaa 11 Nov)" % sr)
    try:
        return NK.net_input(env("N2D3_NET"), PRESET, expect_sha=pin)
    except NK.NetRefused as ex:
        raise Refused(str(ex))


# ------------------------------------------------------------------------------------------------ the run (jax)
def run(a):
    out = a.out or env("NOF_OUT")
    case_name, arm = a.case, a.arm
    if a.toy16 and not a.max_steps:
        raise Refused("--toy16 is a CPU dry run: it needs --max-steps (the 16^3 case has no reference)")
    N = 6 if a.toy16 else int(a.N or DEFAULT_N.get(case_name, 80))
    dg = K.DIAG_ARMS.get(arm)
    if dg is not None and case_name not in dg["cases"] and not a.toy16:
        raise Refused("arm %s runs on %s only (SPEC), not %s" % (arm, dg["cases"], case_name))
    d = arm_dir(out, case_name + ("_toy16" if a.toy16 else ""), N, arm + ("_smoke" if a.max_steps else ""))
    if summary_done(d) and not a.force:
        say("%s N %d %s: done (summary complete), skipped" % (case_name, N, arm))
        return 0
    try:                                                       # a run that only failed to price: reprice, no solver
        if not a.force and json.load(open(os.path.join(d, "summary.json"), encoding="utf-8")).get("rc") == 6:
            return reprice_dir(d)
    except (OSError, ValueError):
        pass
    os.makedirs(d, exist_ok=True)
    spec = ARMS[arm]
    nrec = net_input(arm)                                      # refused before any jax work
    import g10p as G1                                          # sets LTJ_JOB=2; imports ltj -> nnj chain (jax after)
    _L, H = G1.wire(toy=a.toy16)
    import nnj as NJ
    import jax
    import jax.numpy as jnp
    import jaxstats
    from integrators.scheme import rhem3 as R3
    S5R = NJ.S5R
    if a.toy16:
        case_name = "TGV16"
        window = 12
        case = NJ.case_of(case_name, window)
        case.err = lambda c, u: None                          # no reference on the 16^3 wiring case
        rrec, rel = {}, {}
    else:
        window = WINDOW
        ns = argparse.Namespace(out=env("G10P_SRC_OUT"), work=env("G10P_SRC_WORK"), window=window)
        case, rf, rrec, rel = H.wire_case(ns, case_name)       # the run_ltj2 reference (sha-checked, read only)
        H._CUR.update(refgen=H.make_refgen(case, rf), case=case, rf=rf)
    net, ninfo = None, None
    if spec["net"]:
        from ml3d.g7 import models as Mo
        net = Mo.load_net(nrec["net"])
        if sha_file(os.path.join(nrec["net"], "weights.pkl")) != env("N2D3_NET_SHA256").strip().lower():
            raise Refused("net weights changed between the check and the load")
        ninfo = dict(path=nrec["net"], sha256=nrec["net_weights_sha256"], name=nrec.get("net_name"),
                     preset=nrec.get("net_preset"), macs_per_point=int(net.meta["macs_per_point"]),
                     tanh_per_point=int(net.meta.get("tanh_per_point") or 0), variant=net.meta.get("variant"),
                     loader="ml3d.g7.models.load_net")
    H._CUR["substep_net"] = spec["substep_net"]
    H._CUR["arm_opts"] = dict({"preset": PRESET}, **({"v3_net_stop_reads": STOP_READS} if spec["net"] else {}))
    law, law_rec, cls = None, None, R3.RHEM3
    if dg is not None:
        H._CUR["arm_opts"] = K.diag_arm_opts(arm, PRESET, STOP_READS)
        if dg.get("scheme") == "rhem4":                        # P / P2 / S1 / G1 / G3: rhem4.RHEM4 (rhem3 untouched)
            from integrators.scheme import rhem4 as R4
            cls = R4.RHEM4
        if dg.get("law_scale") is not None:                    # arms P / P2 only: the frozen piece law
            lcase = "KHr_64" if a.toy16 else case_name
            law, law_rec = K.load_piece_law(PIECE_LAW, lcase, PIECE_LAW_SHA256, scale=dg["law_scale"])
            if not a.toy16:                                    # the fit's time origin / unit = this run's
                if abs(float(case.t0) - law.T0) > 1e-9 * max(1.0, abs(law.T0)) or \
                        abs(float(case.h) - law.h_rk3) > 1e-9 * law.h_rk3:
                    raise Refused("piece law T0 %r / h_RK3 %r != this case's t0 %r / h %r" % (
                        law.T0, law.h_rk3, float(case.t0), float(case.h)))
            else:                                              # 16^3 dry run: the toy's own origin and unit
                law.T0, law.h_rk3 = float(case.t0), float(case.h)
            H._CUR["arm_opts"].update(v3_piece_eref=law, v3_piece_F=dg["piece_F"], v3_piece_theta=dg["piece_theta"])
    save_on = bool(dg is not None and (dg.get("save") == "always" or (dg.get("save") == "flag" and a.save_states)))
    if a.no_save:
        save_on = False
    key = "nof_%s" % arm
    NJ.ARM_NETS[key] = (None, "nof_net" if spec["net"] else None)
    NJ.ARM_WORDS[key] = spec["words"]
    nets = {"nof_net": net} if spec["net"] else {}
    mon = H.new_mon()
    S5R.RUNNERS["rhem3_" + key] = H.watched(case, lambda c_, M_, obs=None: NJ.run_arm(c_, M_, key, nets, obs=obs), mon)
    box = {}
    meta = dict(arm=arm, case=case_name, N=N)
    orig = NJ.scheme
    import numpy as np
    states = []                                                # (step, t, host copy of the accepted state): eps per step

    def keep(i, S2):                                           # after the step's wall is taken (record only)
        states.append((i, float(S2["t"]), np.array(S2["u"], dtype=np.float64)))

    def to_host(x):
        return np.asarray(x)

    def scheme_nof(case_, **kw):                               # record only: the instrumentation of the live scheme
        sch = K.build_scheme_class(orig, cls, R3, case_, **kw)
        fops = K.FieldOps(jnp, getattr(getattr(sch, "prob_raw", None), "w", None), to_host)
        saver = None
        if save_on:
            saver = K.StepSaver(os.path.join(d, "saved_states"), K.save_steps_plan(a.max_steps or N),
                                to_host=to_host, meta=meta)
        rec = K.PassRecorder(sch, R3.g7_q_in, meta=meta, fac_fn=R3.fac_g7, fops=fops, saver=saver)
        if dg is not None and dg.get("zero_mean"):            # arm C2: the projection is part of the arm's scheme
            K.install_zero_mean(sch, fops, rec)
        K.install(sch, rec, block=jax.block_until_ready, guard_finite=lambda u: bool(jnp.all(jnp.isfinite(u))),
                  max_steps=a.max_steps, on_step=None if (a.toy16 or a.no_eps) else keep,
                  limit_steps=(dg or {}).get("limit_steps"))
        box["sch"], box["rec"] = sch, rec
        return sch
    NJ.scheme = scheme_nof
    M = float(window) / N
    H._CUR["steps"] = []
    H._CUR["start_err"] = None
    extra = dict(case=case_name, arm=key, arm_id=key, arm_words=spec["words"], M=M, N=N, net=ninfo,
                 substep_net=spec["substep_net"], preset=PRESET, code_commit=tree_commit(),
                 job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), device=H.C.device(),
                 solve_tol=os.environ.get("S5_SOLVE_TOL"), reference=dict(
                     record=(H.ref_json(env("G10P_SRC_OUT"), case_name) if not a.toy16 else None),
                     record_sha256=rrec.get("_record_sha256"), base_dir=rrec.get("base_dir"), c_base=rrec.get("c_base"),
                     own_error_at_T=rrec.get("own_error_at_T")),
                 path="hfa.one_run -> s5_run.cell -> nnj.run_arm (march3, ramp1d, fallback halves), repeats 0",
                 max_steps=a.max_steps)
    say("%s N %d (dt/h_RK3 %.6g, window %d) arm %s: start (net %s)" % (case_name, N, M, window, arm,
                                                                         (ninfo or {}).get("sha256")))
    stopped, kind = None, None
    t0 = time.perf_counter()
    try:
        row, kind = H.one_run(case, "rhem3_" + key, M, N, mon, rel, extra)
    except K.FiniteGuard as ex:
        stopped, kind = "finite_guard", "finite_guard"
        row = dict(extra, status="stopped:finite_guard", error=str(ex), completed=False)
        row.update(H._so_far(rel, mon))
    except K.SmokeStop as ex:
        stopped, kind = "smoke", "smoke"
        row = dict(extra, status="stopped:smoke", note=str(ex), completed=False)
        row.update(H._so_far(rel, mon))
    except K.StepLimit as ex:                                  # arm B3: the planned production stop (16 steps)
        stopped, kind = "step_limit", "step_limit"
        row = dict(extra, status="stopped:step_limit", note=str(ex), completed=False)
        row.update(H._so_far(rel, mon))
    wall_proc = time.perf_counter() - t0
    plan_fields(row, case, M, N, window)                       # job 2: h_RK3 / dt / Nt_planned / T on EVERY run
    row["steps_detail"] = H._CUR["steps"] or []
    H._CUR["steps"] = None
    rec, sch = box.get("rec"), box.get("sch")
    if rec is None:
        raise RuntimeError("the instrumented scheme was never built (wiring)")
    rec.finish()
    row["peak_memory"] = jaxstats.peak_memory()                # the run's peak (before the eps sweep below)
    eps, eps_bad = {}, []
    if states:                                                 # eps per main step, AFTER the run (outside every wall):
        import ft3d as FT                                      # the reference at the step's time = n2d3.RefSweep (the
        import n2d3 as GEN                                     # in-loop generator's: stored grid state + RK3 h/4, a
        sw = GEN.RefSweep(case, rf.state, jax, jnp, np)        # fractional c by <= h/4 substeps); hfa's two norms
        t1 = time.perf_counter()
        for i, t, u in states:
            c = (t - case.t0) / case.h
            ur, src = sw.at(c)
            uj = jnp.asarray(u)
            eps[i] = dict(c=c, scheme=float(rf.Norm(ur)(uj - ur)), rel_l2=float(FT.rel_l2(uj, ur)), source=src)
            g = (row.get("errors") or {}).get(int(round(c)), (row.get("errors") or {}).get(str(int(round(c)))))
            if abs(c - round(c)) < 1e-6 and g is not None and abs(float(g) - eps[i]["scheme"]) > 1e-9 * max(abs(float(g)), 1e-300):
                eps_bad.append("step %d c %d: eps %r != the run's grid error %r" % (i, int(round(c)), eps[i]["scheme"], g))
        row["eps_sweep"] = dict(wall_s=time.perf_counter() - t1, n=len(eps), restarts=sw.n_restart, substeps=sw.n_sub,
                                stored_state_checks=dict(sw.checks), rule="n2d3.RefSweep; record only, after the run")
        del states[:]
    row["wall_process_run_s"] = wall_proc
    row["window_h_rk3"] = window
    row["dt_over_h_rk3"] = M
    row["leaf"] = H.leaf_summary(row["steps_detail"], case.h)
    row["start_errors"] = H._CUR.get("start_err")
    # the scheme IS g10p (+ the net) -- checked on the live scheme, recorded
    o = sch.o
    chk = scheme_checks(arm, sch, cls, net, R3)
    # only the net differs: the live scheme's options = the plain production path's (g10p.make_scheme, the in-loop
    # generator's no-net scheme), except the arm's declared overrides (K.declared_overrides: the SAME skip set as
    # preset_switches -- FIX_2 standing rule)
    NJ.scheme = orig
    try:
        ref_o = dict(G1.make_scheme(H, NJ, case, PRESET).o)
        diff, skip = options_vs_plain(arm, o, ref_o)
        chk["options_equal_plain_path"] = not diff
        row["options_vs_plain_path"] = dict(diff=diff, skipped=sorted(skip), rule="g10p.make_scheme options")
    except Exception as ex:                                    # noqa: BLE001  recorded; the check then fails
        chk["options_equal_plain_path"] = False
        row["options_vs_plain_path"] = dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
    if dg is not None:                                         # each arm's settings took effect on the live scheme
        row["arm_expect"] = K.arm_expect_check(arm, sch)
        chk["arm_settings_live"] = all(v["ok"] for v in row["arm_expect"].values())
        row["p4_knobs"] = dict(getattr(sch, "p4_knobs", {}) or {})
        row["p4_counters"] = dict(getattr(sch, "p4cnt", {}) or {})
        if law is not None:
            row["piece_law"] = dict(law_rec, describe=law.describe(), n_calls=len(law.log),
                                    n_law=sum(1 for x in law.log if x["src"] == "law_C(t)"),
                                    n_lagged=sum(1 for x in law.log if x["src"] == "lagged"),
                                    n_clamped=sum(1 for x in law.log if x["clamped"]))
            K.write_csv(os.path.join(d, "piece_law_calls.csv"), law.log, K.LAW_COLS)
        row["zero_mean"] = bool(getattr(sch, "nof_zero_mean", False))
        row["arm_diag"] = dict(arm=arm, words=dg["words"], opts=K.diag_arm_opts(arm, PRESET, STOP_READS),
                               scheme=dg.get("scheme", "rhem3"), law_scale=dg.get("law_scale"),
                               limit_steps=dg.get("limit_steps"), save=save_on, baseline=K.baseline_of(arm))
    row["scheme_check"] = chk
    row["floor_knobs"] = dict(getattr(sch, "floor_knobs", {}) or {})
    row["v3_counters"] = dict(getattr(sch, "v3cnt", {}) or {})
    row["subnet_counters"] = dict(getattr(sch, "subnet", {}) or {})
    row["halve_counts"] = dict(getattr(sch, "halve_cnt", {}) or {})
    ss_ = dict(getattr(sch, "stop_sum", {}) or {})
    row["stop_error_sum"] = ss_
    row["preset_record"] = getattr(sch, "preset_record", None)
    K.wjson(os.path.join(d, "row.json"), row)
    # tables
    cost, priced = price(row, a.toy16)
    steps = K.step_table(rec, meta, row, priced, eps)
    K.write_csv(os.path.join(d, "passes.csv"), rec.passes, K.PASS_COLS)
    K.write_csv(os.path.join(d, "solves.csv"), [dict(s, h_over_dt=s["h"] / (M * case.h)) for s in rec.solves],
                K.SOLVE_COLS)
    K.write_csv(os.path.join(d, "pieces.csv"),                 # job 3: one row per fallback piece (record only)
                [dict(r, h_over_dt=r["h"] / (M * case.h)) for r in K.piece_table(
                    rec, (getattr(sch, "f3", None) or {}).get("piece_floor_reads"))], K.PIECE_COLS)
    K.write_csv(os.path.join(d, "steps.csv"), steps, K.STEP_COLS)
    errs = sorted(set(int(c) for c in (row.get("errors") or {})) | set(int(c) for c in (row.get("errors_rel_l2") or {})))
    K.write_csv(os.path.join(d, "errors.csv"), [dict(c=c, t=case.t0 + c * case.h, scheme_norm=(row.get("errors") or {}).get(
        c, (row.get("errors") or {}).get(str(c))), rel_l2=(row.get("errors_rel_l2") or {}).get(str(c))) for c in errs],
        ("c", "t", "scheme_norm", "rel_l2"))
    bad = K.consistency(rec, row) + eps_bad
    gd = dict(complete=False, kind=kind, stopped=stopped, scheme_check=chk, consistency_findings=bad,
              peak_memory=row["peak_memory"], wall_process_run_s=wall_proc, dt_over_h=M, window=window,
              provenance=provenance(nrec), net=ninfo, reference=extra["reference"], status=row.get("status"),
              tree_commit=tree_commit(), reference_record_sha256=extra["reference"].get("record_sha256"),
              n_steps_planned=row.get("Nt_planned"), t0=float(case.t0), toy16=bool(a.toy16),
              start_ledger=(row.get("ledger_by_comp") or {}).get("start"),
              arm_expect=row.get("arm_expect"), piece_law=row.get("piece_law"), p4_counters=row.get("p4_counters"),
              arm_diag=row.get("arm_diag"), price_table_fingerprint=price_fingerprint())
    sm = K.summarize(rec, steps, meta, row, cost, gd)
    sm["switch_passes"] = K.switch_counts(rec)                 # job 2: S1 tight / G1 skipped / G3 scaled (record only)
    sm.update(finite_outputs(row, rec, steps, eps, sm))
    if stopped == "finite_guard":
        sm["last_clean_step"] = max([s["step"] for s in rec.steps if s.get("finite")], default=None)
    cp = K.cost_problems(cost, steps)                          # review B1: an unpriced cost is never rc 0
    sm["priced"] = not cp
    sm["cost_problems"] = cp
    if a.max_steps:                                            # smoke: every output key written, finite, right-shaped
        rc = smoke_check(d, sm, rec, a.max_steps, cp, a.toy16)
    else:                                                      # production: ONE check set, full run or step-limited
        rc, kind, sm["rc_checks"] = decide_rc(stopped, kind, chk, bad, sm["finite_guard_ok"], sm["err_T_finite"],
                                              len(rec.steps), (dg or {}).get("limit_steps"), cp)
    sm["complete"] = rc == 0 and not a.max_steps and kind == "completed"
    sm["stopped"] = stopped
    sm["rc"] = rc
    K.wjson(os.path.join(d, "summary.json"), sm)
    say("%s N %d %s: %s rc %d; passes/step %s, full rejections %s, pieces %s, net calls %s, cost head %s, err T scheme %s"
        " rel %s, wall %.1f s, peak %s, consistency findings %d" % (
            case_name, N, arm, kind, rc, sm["passes_per_step"], sm["full_attempts_rejected"], sm["n_pieces"],
            sm["net_calls"], (cost or {}).get("cost_head"), sm["err_T_scheme_norm"], sm["err_T_rel_l2"], wall_proc,
            (row["peak_memory"] or {}).get("peak_bytes_in_use"), len(bad)))
    return rc


def plan_fields(row, case, M, N, window):
    """job 2 (B3 FINDINGS): a stopped run (step limit, smoke, finite guard) never reached hfa's row builder, so its
    row.json had no h_rk3 / dt / Nt_planned / T.  Filled the way the full run's row has them (dt = window h_RK3 / N);
    setdefault only: a full run's own values are never touched."""
    h = getattr(case, "h", None)
    if h is None:
        return row
    row.setdefault("h_rk3", float(h))
    row.setdefault("dt", float(M) * float(h))
    row.setdefault("Nt_planned", int(N))
    if getattr(case, "t0", None) is not None:
        row.setdefault("T", float(case.t0) + float(window) * float(h))
    return row


def scheme_checks(arm, sch, cls, net, R3):
    """the live scheme IS g10p (+ the net) with ONLY the arm's declared changes; every entry decides rc.
    preset_switches skips K.declared_overrides(arm) (FIX_2) -- the same set options_vs_plain skips"""
    spec = ARMS[arm]
    o = sch.o
    skip = K.declared_overrides(arm, spec["net"])
    return {"preset": o.get("preset") == PRESET, "stop_v3": o.get("stop_v3") == "on",
            "scheme_class": type(sch) is cls,
            "substep_net": o.get("substep_net") == spec["substep_net"],
            "pass_net": (sch.pass_net is net) if spec["net"] else (sch.pass_net is None),
            "v3_net_stop_reads": o.get("v3_net_stop_reads") == STOP_READS,
            "preset_switches": all(o.get(k_) == v_ for k_, v_ in R3.preset_switches(PRESET).items() if k_ not in skip)}


def options_vs_plain(arm, o, ref_o):
    """(diff, skip): the live options vs the plain production path's, the arm's declared overrides skipped"""
    skip = K.declared_overrides(arm, ARMS[arm]["net"])
    diff = {k_: (o.get(k_), ref_o.get(k_)) for k_ in sorted(set(o) | set(ref_o))
            if k_ not in skip and _orepr(o.get(k_)) != _orepr(ref_o.get(k_))}
    return diff, skip


def finite_outputs(row, rec, steps, eps, sm):
    """job 2: finite_guard_ok = the runtime finite guard never fired AND no non-finite value in ANY numeric output
    (row.json, passes, solves, steps, per-step eps, summary), whether or not the run reached T.
    err_T_finite = the end-time error requirement, SEPARATE (a step-limited run has no error at T: False there)."""
    n, where = K.nonfinite_outputs(dict(row=row, passes=rec.passes, solves=rec.solves, steps=steps, eps=eps, summary=sm))
    fired = row.get("status") == "stopped:finite_guard"
    return dict(finite_guard_ok=bool(not fired and n == 0), finite_guard_fired=fired, n_nonfinite_outputs=n,
                nonfinite_where=where,
                err_T_finite=bool(K.fin(row.get("err_T_scheme_norm")) and K.fin(row.get("err_T_rel_l2"))))


def decide_rc(stopped, kind, chk, bad, finite_ok, err_T_ok, n_steps, limit_steps, cp):
    """(rc, kind, checks) of a PRODUCTION run (never the smoke path).  ONE check set for a full run and a step-limited run
    (job 2: the step-limit branch used to have its own smaller set):
        3  the runtime finite guard fired
        2  a scheme check failed (scheme_checks + options_equal_plain_path + arm_settings_live)
        0  every check holds: no consistency finding, finite_guard_ok, and the END requirement --
           full run: completed with a finite error at T (err_T_finite);  step-limited: exactly limit_steps steps
        6  as 0, but the cost is not priced (reprice)
        1  otherwise"""
    limited = stopped == "step_limit"
    end_ok = (limit_steps is not None and n_steps == int(limit_steps)) if limited else (kind == "completed" and err_T_ok)
    checks = dict(scheme_checks=all(chk.values()), no_consistency_findings=not bad, finite_guard_ok=bool(finite_ok),
                  end_requirement=bool(end_ok),
                  end_rule=("%s steps (step-limited)" % limit_steps) if limited else "completed, err_T_finite")
    if stopped == "finite_guard":
        return 3, kind, checks
    if not checks["scheme_checks"]:
        return 2, kind, checks
    if checks["no_consistency_findings"] and checks["finite_guard_ok"] and checks["end_requirement"]:
        return (6 if cp else 0), "completed", checks
    return 1, kind, checks


def reprice_dir(d):
    """review B1 (no jax): price an arm again from its row.json (a pricing failure never needs a solver re-run); steps.csv's
    feq columns and summary.json's cost / priced / rc / complete are rewritten; rc 6 while still unpriced"""
    import csv
    sp = os.path.join(d, "summary.json")
    sm = json.load(open(sp, encoding="utf-8"))
    if sm.get("rc") not in (0, 6):
        say("reprice %s: the run itself has rc %s (not a pricing failure): nothing done" % (d, sm.get("rc")))
        return int(sm.get("rc") or 1)
    row = json.load(open(os.path.join(d, "row.json"), encoding="utf-8"))
    cost, priced = price(row, bool(sm.get("toy16")))
    with open(os.path.join(d, "steps.csv"), newline="", encoding="utf-8") as fh:
        steps = list(csv.DictReader(fh))
    for s in steps:
        pr = priced.get(int(s["step"]), {})
        for k in ("feq_step", "feq_pieces", "feq_attempts_rejected", "feq_attempts_accepted"):
            s[k] = pr.get(k)
    cp = K.cost_problems(cost, steps)
    K.write_csv(os.path.join(d, "steps.csv"), steps, K.STEP_COLS)
    rc = 6 if cp else 0
    sm.update(cost=cost, priced=not cp, cost_problems=cp, rc=rc, complete=(rc == 0 and sm.get("kind") == "completed"),
              repriced_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    K.wjson(sp, sm)
    say("reprice %s: rc %d, cost head %s, problems %s" % (d, rc, cost.get("cost_head"), cp[:3]))
    return rc


def reprice(a):
    out = a.out or env("NOF_OUT")
    ds = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(out, "*", "N*", "*", "summary.json")))
    if a.case:
        ds = [x for x in ds if os.sep + a.case + os.sep in x + os.sep]
    rc = 0
    for x in ds:
        rc = max(rc, reprice_dir(x))
    return rc if ds else 1


def _orepr(v):
    return "callable" if callable(v) else repr(v)


def price(row, toy):
    """(run cost, {step: priced step row}) by hfa_report (bn.price_row's rule: headline = total - start ramp)"""
    pr = os.environ.get("G10P_PRICE_ROOT")
    if toy or not pr:
        return dict(cost_status="unpriced (%s)" % ("toy" if toy else "G10P_PRICE_ROOT unset")), {}
    try:
        import hfa_report as HR
        fr = HR.flat_run(row, pr, None)
        st = (row.get("ledger_by_comp") or {}).get("start") or {}
        cs = HR.price_ckeys({"start|%s" % k: int(n) for k, n in st.items()}, row, pr) if st else 0.0
        tot = fr.get("feq")
        cost = dict(cost_total=tot, cost_start=cs, cost_head=(float(tot) - float(cs)) if K.fin(tot) else None,
                    cost_status=fr.get("cost_status"), price_table=fr.get("price_table"), C_nn_arith=fr.get("C_nn_arith"),
                    counts={k: fr.get(k) for k in ("n_f", "n_Jf", "n_Jf_fd", "n_f_fd", "n_solve_real", "n_solve_complex",
                                                   "n_Einv_actions", "n_krylov", "n_Lform", "n_Lrefresh", "n_net_calls",
                                                   "net_MACs")},
                    rule="hfa_report.flat_run (ledger x the locked L40S table; feature builds and bookkeeping excluded, "
                         "net forward at its arithmetic price); headline = total - the start ramp's priced ledger")
        priced = {}
        try:
            srows, _p = HR.step_rows(row, pr)
            priced = {int(s["step"]): s for s in srows}
        except Exception as ex:                                # noqa: BLE001
            cost["step_pricing_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        return cost, priced
    except Exception as ex:                                    # noqa: BLE001  a record: the cost cannot be priced
        return dict(cost_status="price error %s: %s" % (type(ex).__name__, str(ex)[:200])), {}


def price_fingerprint():
    """sha256 over the locked price table folder's files (one table for every arm; recorded per arm)"""
    pr = os.environ.get("G10P_PRICE_ROOT")
    if not pr or not os.path.isdir(pr):
        return None
    h = hashlib.sha256()
    n = 0
    for root, _ds, fs in sorted(os.walk(pr)):
        for f in sorted(fs):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, pr).replace(os.sep, "/").encode())
            h.update(sha_file(p).encode())
            n += 1
    return dict(root=pr, files=n, sha256=h.hexdigest())


def provenance(nrec):
    files = {f: sha_file(os.path.join(CODE, f)) for f in OWN_FILES if os.path.exists(os.path.join(CODE, f))}
    for rel in ("integrators/scheme/rhem3.py", "experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py",
                "experiments/S5_3d/g10p_test/code/g10p.py", "experiments/S5_3d/nn12_job/code/nnj.py",
                "experiments/S5_3d/nn2_data_v3/code/n2d3_core.py"):
        p = os.path.join(SI, *rel.split("/"))
        if os.path.exists(p):
            files[rel] = sha_file(p)
    return dict(tree=SI, tree_commit=tree_commit(), files_sha256=files, net_input=nrec,
                env={k: os.environ.get(k) for k in ("XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE",
                                                    "XLA_PYTHON_CLIENT_MEM_FRACTION", "S5_SOLVE_TOL", "S5_PIECE_FLOOR",
                                                    "LTJ_JOB", "N2D3_V3_NET_STOP_READS", "SLURM_JOB_ID")})


def smoke_check(d, sm, rec, nmax, cost_bad=(), toy=False):
    ok = []
    if not toy:                                                # review B1: the cost must be priced (16^3 case: no table)
        ok.append(("cost priced: cost_status ok, cost_head / total finite, feq_step finite on every step %s" % (
            list(cost_bad)[:3],), not cost_bad))
    for f in ("row.json", "passes.csv", "solves.csv", "steps.csv", "errors.csv"):
        ok.append(("%s written" % f, os.path.exists(os.path.join(d, f))))
    ok.append(("%d steps recorded (%d)" % (nmax, len(rec.steps)), len(rec.steps) == int(nmax)))
    ok.append(("passes recorded (%d)" % len(rec.passes), len(rec.passes) >= 1))
    ok.append(("every pass |d|, |D| finite or the solve rejected", all(
        (K.fin(p["d"]) and K.fin(p["D"])) or p["reject"] for p in rec.passes)))
    ok.append(("every pass row has every column", all(set(K.PASS_COLS) <= set(p) | {"h_over_dt"} for p in rec.passes)))
    if sm.get("arm_expect") is not None:
        ok.append(("arm settings live %s" % sm.get("arm_expect"), all(v["ok"] for v in sm["arm_expect"].values())))
    ok.append(("per-pass diag fields finite where defined (shares, means, solve log, rec_s)", K.diag_finite(rec)))
    ok.append(("rates finite on k >= 1 passes", all(K.fin(p["q_phi"]) and K.fin(p["q_D"]) for p in rec.passes
                                                    if p["k"] >= 1 and K.fin(p["d"]))))
    ok.append(("step walls finite", all(K.fin(s["wall_step_s"]) for s in rec.steps)))
    ok.append(("no consistency findings (%s)" % sm.get("consistency_findings"), not sm.get("consistency_findings")))
    ok.append(("scheme check %s" % sm.get("scheme_check"), all((sm.get("scheme_check") or {}).values())))
    ok.append(("no recorder anomalies %s" % rec.anomalies, not rec.anomalies))
    if sm.get("arm") == "net":
        ok.append(("net forward timed on every ledger net call (%d / %d; net_on passes %d)" % (
            rec.n_net_fwd, sm["net_calls_ledger"], sm["net_calls"]), rec.n_net_fwd == sm["net_calls_ledger"]))
    for k, v in ok:
        say("smoke: %s %s" % ("OK  " if v else "FAIL", k))
    sm["smoke_checks"] = [dict(check=k, ok=bool(v)) for k, v in ok]
    return 0 if all(v for _k, v in ok) else 5


# ------------------------------------------------------------------------------------------------ compare (no jax)
def compare(a):
    out = a.out or env("NOF_OUT")
    sums = []
    for p in sorted(glob.glob(os.path.join(out, "*", "N*", "*", "summary.json"))):
        s = json.load(open(p, encoding="utf-8"))
        if s.get("arm") in ARMS and not str(os.path.basename(os.path.dirname(p))).endswith("_smoke"):
            sums.append(s)
    md = ["# Net ON / net OFF: g10p over the full window (%s)" % time.strftime("%Y-%m-%d %H:%M"), "",
          "One table per case and rung; nothing pooled. Net ON = the out-of-loop net n2v2_out in every full-step attempt and "
          "every fallback piece; the stop reads D = d + c. Errors at T against run_ltj2's smooth-flux reference (scheme norm "
          "and rel l2, as the existing tables). Cost = f-eq at the locked L40S prices, start ramp excluded (headline). "
          "Walls are measured on a SHARED GPU (the arms and the other tasks run concurrently).", ""]
    ident_bad = {}                                             # review B2: the two arms had identical inputs
    md += ["## Same inputs in both arms (tree, reference sha, dt, window, steps planned, t0, start-ramp ledger)", ""]
    for case, N in sorted({(s["case"], int(s["N"])) for s in sums}):
        pl = [s for s in sums if s["case"] == case and int(s["N"]) == N and s["arm"] == "plain"]
        nt = [s for s in sums if s["case"] == case and int(s["N"]) == N and s["arm"] == "net"]
        dga = [s for s in sums if s["case"] == case and int(s["N"]) == N and s["arm"] in K.DIAG_ARMS]
        if dga:                                                # diagnostic job: every arm vs arm A (same inputs)
            A_ = [s for s in dga if s["arm"] == "A"]
            ident_bad[(case, N)] = (["arm A is missing"] if not A_ else
                                    sum((["%s: %s" % (s["arm"], x) for x in K.arms_identity(A_[0], s)
                                          if not x.startswith("n_steps")] for s in dga if s["arm"] != "A"), []))
        elif not (pl and nt):
            ident_bad[(case, N)] = ["an arm is missing"]
        else:
            ident_bad[(case, N)] = K.arms_identity(pl[0], nt[0])
        md.append("- %s N %d: %s" % (case, N, "IDENTICAL" if not ident_bad[(case, N)] else
                                       "MISMATCH: " + "; ".join(ident_bad[(case, N)])))
    md.append("")
    bl = sorted({(s["arm"], K.baseline_of(s["arm"])) for s in sums if s["arm"] in K.DIAG_ARMS})
    if bl:                                                     # job 2: each arm's baseline (G arms: C2; set in nof_core)
        md += ["## Baseline of each arm (nof_core.DIAG_ARMS[arm]['baseline']; G1 G2 G3 -> C2, others -> A)", ""]
        md += ["- %s -> %s" % x for x in bl] + [""]
        K.wjson(os.path.join(out, "md", "nof_baselines.json"), dict(bl))
    md += K.side_by_side(sums)
    xc = [(lab, os.environ.get(ev), sub) for lab, ev, sub in (
        ("g10_plain (run_ltj2, rule g10)", "NOF_G10_ROWS", "g10_plain"),
        ("g10s_plain (run_n2sf, rule g10s)", "NOF_G10S_ROWS", "g10s_plain"))]
    for lab, rows, sub in xc:
        if not rows:
            continue
        md += ["## Cross-check: net OFF (g10p) vs the stored %s full-window row" % lab, "",
               "Different rule, same case: no full-window g10p run existed before this job, so no exact match is "
               "possible. Shown side by side for orientation only.", "",
               "| case | N | quantity | g10p net OFF (this job) | %s |" % lab, "|---|---|---|---|---|"]
        for s in [x for x in sums if x["arm"] == "plain"]:
            p = os.path.join(rows, sub, "%s_N%04d.json" % (s["case"], int(s["N"])))
            if not os.path.exists(p):
                md.append("| %s | %d | - | - | no stored row %s |" % (s["case"], int(s["N"]), p))
                continue
            r = json.load(open(p, encoding="utf-8"))
            pps = r.get("passes_per_step") or []
            cn = r.get("counters") or {}
            for nm, mine, theirs in (
                    ("err T scheme norm", s.get("err_T_scheme_norm"), r.get("err_T_scheme_norm")),
                    ("err T rel l2", s.get("err_T_rel_l2"), r.get("err_T_rel_l2")),
                    ("formula steps", s.get("n_steps"), r.get("n_three_step")),
                    ("accepted-attempt passes median", (s.get("passes_accepted_full_attempts") or {}).get("median"),
                     sorted(int(x) for x in pps if x is not None)[len(pps) // 2] if pps else None),
                    ("full-attempt rejections at q > 1", (s.get("full_attempt_reject_reasons") or {}).get("rate_gt1"),
                     cn.get("n_reject_rate_gt1")),
                    ("steps with a fallback / subfb counter", s.get("steps_fell_back"), r.get("nsubfb")),
                    ("RHS evaluations f (ledger)", (s.get("cost") or {}).get("counts", {}).get("n_f"),
                     (r.get("ledger") or {}).get("f"))):
                md.append("| %s | %d | %s | %s | %s |" % (s["case"], int(s["N"]), nm, mine, theirs))
        md.append("")
    os.makedirs(os.path.join(out, "md"), exist_ok=True)
    K.write_csv(os.path.join(out, "md", "nof_side_by_side.csv"), [_flat(s) for s in sums], FLAT_COLS)
    with open(os.path.join(out, "md", "NOF_NET_ON_OFF.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    K.wjson(os.path.join(out, "md", "nof_summaries.json"), sums)
    say("compare: %d arm summaries -> %s" % (len(sums), os.path.join(out, "md", "NOF_NET_ON_OFF.md")))
    need = {(c, n, arm) for c, n in {(s["case"], int(s["N"])) for s in sums} for arm in ARMS
            if (arm in K.DIAG_ARMS and c in K.DIAG_ARMS[arm]["cases"] and any(x["arm"] in K.DIAG_ARMS for x in sums))
            or (arm in ("plain", "net") and any(x["arm"] in ("plain", "net") for x in sums))}
    have = {(s["case"], int(s["N"]), s["arm"]) for s in sums}
    K.wjson(os.path.join(out, "md", "nof_arms_identity.json"), {"%s_N%d" % k: v for k, v in ident_bad.items()})
    if any(ident_bad.values()):
        say("compare: arms with different inputs: %s" % {k: v for k, v in ident_bad.items() if v})
    return 0 if sums and need <= have and not any(ident_bad.values()) else 1


FLAT_COLS = ("case", "N", "arm", "rc", "complete", "n_steps", "passes_per_step", "passes_full_per_step", "n_full_attempts",
             "full_attempts_rejected", "steps_fell_back", "n_pieces", "pieces_ok", "pieces_failed", "passes_pieces",
             "net_calls", "net_calls_full", "net_calls_pieces", "gate_opens", "net_forward_s", "cost_head", "cost_total",
             "cost_status", "n_rhs_steps", "wall_steps_s", "wall_run_s", "err_T_scheme_norm", "err_T_rel_l2",
             "q_phi_full_median", "q_phi_full_max", "q_D_full_median", "q_D_full_max", "q_phi_pieces_median",
             "q_D_pieces_median", "peak_bytes")


def _flat(s):
    c = s.get("cost") or {}
    rf, rp = s.get("rates_full") or {}, s.get("rates_pieces") or {}
    return dict({k: s.get(k) for k in FLAT_COLS}, cost_head=c.get("cost_head"), cost_total=c.get("cost_total"),
                cost_status=c.get("cost_status"), q_phi_full_median=(rf.get("q_phi") or {}).get("median"),
                q_phi_full_max=(rf.get("q_phi") or {}).get("max"), q_D_full_median=(rf.get("q_D") or {}).get("median"),
                q_D_full_max=(rf.get("q_D") or {}).get("max"), q_phi_pieces_median=(rp.get("q_phi") or {}).get("median"),
                q_D_pieces_median=(rp.get("q_D") or {}).get("median"),
                peak_bytes=(s.get("peak_memory") or {}).get("peak_bytes_in_use"))


def freeze_law(a):
    """arms P / P2: freeze check 5's per-flow trend fit of the piece truncation constant (pstop_check5_C_variation_20261111
    code/c_variation.py, verbatim rule: T0 = median over step-first pieces of t0 - c_start h_RK3, c = (t0 - T0) / h_RK3,
    coef = numpy.polyfit(log10 c, log10 C, 2) over ALL rungs of the flow) from richardson_pairs.csv into a JSON file"""
    import csv as _csv
    import statistics as _S
    import numpy as np
    rows = list(_csv.DictReader(open(a.src, encoding="utf-8")))
    flows = {}
    for case in ("KHr_64", "TGVL_64"):
        rc = [r for r in rows if r["case"] == case]
        for r in rc:
            for k in ("C", "t0", "hh", "H", "c_start"):
                r[k] = float(r[k])
            r["hrk3"] = r["H"] / r["hh"]
        T0s = [r["t0"] - r["c_start"] * r["hrk3"] for r in rc
               if abs(r["t0"] - min(x["t0"] for x in rc if x["step"] == r["step"])) < 1e-12]
        T0 = _S.median(T0s)
        c = np.array([(r["t0"] - T0) / r["hrk3"] for r in rc])
        coef = np.polyfit(np.log10(c), np.log10([r["C"] for r in rc]), 2)
        flows[case] = dict(coef=[float(x) for x in coef], T0=float(T0), h_rk3=float(rc[0]["hrk3"]), c_min=float(c.min()),
                           c_max=float(c.max()), n=len(rc))
    js = dict(rule="log10 C = polyval(coef, log10 c) (highest power first), c = (t - T0) / h_RK3 clamped to [c_min, "
                   "c_max]; e_piece = C (h / h_RK3)^5, ABSOLUTE scheme norm (check 5 REPORT); fit = c_variation.py tfit",
              source=a.src, source_sha256=sha_file(a.src), flows=flows,
              frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(a.out, "w", encoding="utf-8", newline=chr(10)) as fh:
        json.dump(js, fh, indent=1, sort_keys=True)
        fh.write(chr(10))
    say("froze %s sha256 %s" % (a.out, sha_file(a.out)))
    return 0


def tasks(a):
    """the diagnostic job's task list, longest first: '<case> <N> <arm>' per line (the launcher's queue); --job2: job 2's
    list (K.JOB2_TASKS: G1 G2 G3 S2 S1 at the default N, then A / B1 at KH N 100 / 65, TGV N 80 / 50)"""
    if a.job2:
        for case, N, arm in K.JOB2_TASKS:
            print("%s %d %s" % (case, N, arm))
        return 0
    for arm in a.arms.split():
        for case in K.DIAG_ARMS[arm]["cases"]:
            print("%s %d %s" % (case, DEFAULT_N[case], arm))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--case", default="KHr_64", choices=("KHr_64", "TGVL_64"))
    r.add_argument("--N", type=int, default=None)
    r.add_argument("--arm", required=True, choices=tuple(ARMS))
    r.add_argument("--out", default=None)
    r.add_argument("--max-steps", type=int, default=None, help="smoke only: stop after this many formula steps")
    r.add_argument("--toy16", action="store_true", help="CPU dry run on the 16^3 wiring case (no reference)")
    r.add_argument("--force", action="store_true")
    r.add_argument("--save-states", action="store_true", help="C1: also save the whole-step states (A always does)")
    r.add_argument("--no-save", action="store_true", help="never save whole-step states (disk)")
    r.add_argument("--no-eps", action="store_true", help="skip the in-job per-step error sweep (post-run instead)")
    fz = sp.add_parser("freeze-law")
    fz.add_argument("--src", default=PIECE_LAW_SRC)
    fz.add_argument("--out", default=PIECE_LAW)
    tk = sp.add_parser("tasks")
    tk.add_argument("--arms", default=" ".join(K.ARM_ORDER))
    tk.add_argument("--job2", action="store_true", help="diagnostic job 2's task list (nof_core.JOB2_TASKS)")
    c = sp.add_parser("compare")
    c.add_argument("--out", default=None)
    rp = sp.add_parser("reprice")
    rp.add_argument("--out", default=None)
    rp.add_argument("--case", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "freeze-law":
            return freeze_law(a)
        if a.cmd == "tasks":
            return tasks(a)
        return run(a) if a.cmd == "run" else (compare(a) if a.cmd == "compare" else reprice(a))
    except Refused as ex:
        say("REFUSED: %s" % ex)
        return 2
    except Exception as ex:                                    # noqa: BLE001
        say("FAILED %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()))
        return 1


if __name__ == "__main__":
    sys.exit(main())
