"""jx_case.py -- the J1 case of the JAX-Fluids stock-case census (spec JAXFLUIDS_stock_cases_spec_20261120, J1 only):
decaying homogeneous isotropic turbulence, JAX-Fluids 819edcd examples_3D/02_hit (HIT_decay.json + numerical_setup.json)
at 64^3, Prandtl sweep through the PRANDTL conductivity model, built as a lock-stack case (the cs16 sweep's twin recipe)
so that EVERY existing entry (cs_ltj ref, cs_samples, cs_table, bn_lock_run -> hl_job10.run_cs -> cs_solver, cmp20_cmp,
cmp20_table) runs it UNCHANGED.  Additive: cs_case / ljc / ctx16 are imported, never edited.

  register()      the HIT labels added IN MEMORY to cs_case.FLOWS / cs_case.CASES (cs_wire.wire then extends ljc's
                  registries: LABELS, SRC, T_PHYS), so ltj job 'cs' wires them from their setup records.  Pure python.
  hit_setup()     the case + numerical setup dicts: the stock files verbatim except the config's changed keys (pure).
  setup           (jax) the case build, cs_case.setup's recipe with the HIT files: context through ljc._make_ctx
                  (ctx16.make_ctx: linear UPWIND5 swapped in, h_RK3 = 0.9 x 2.51 / |lambda_max|), cs_case's ADAPTIVE
                  RK3 spin-up (production flux, v2 step) to t_s = t0 - 48 h_RK3(t_s) (probe to t0 first, then
                  corrections), h_RK3 at the spun-up start, window W = round(T_window / h_RK3), record in ljc's format.
  rewindow        (no jax) the record's window replaced by round_half_up(T_window' / h_RK3) (the divergence rule),
                  rung table recomputed from the record's own numbers; the old record kept beside it.
    <jax py> -B jx_entry.py jx_case.py setup --case L --root R --config CFG --inputs DIR [--t-window T]
    python -B jx_case.py rewindow --case L --root R --t-window T --why TEXT
    python -B jx_case.py labels --config CFG
Exit 0 ok; 1 failed; 2 refused."""
import argparse
import copy
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "lean_two_jobs", "code"), os.path.join(S5, "nn2_inloop1", "cs16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import cs_case as CC  # noqa: E402  (pure python; puts the tree first on sys.path)
import ljc  # noqa: E402

FLOW = "HIT"
CFG_PATH = os.path.join(CODE, "jx_config.json")
WARM_H = 48                      # sfc.WARM_H (checked equal in setup, where sfc is importable)


def say(m):
    print("[jx_case %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def load_cfg(p=None):
    p = p or os.environ.get("JX_CONFIG") or CFG_PATH
    with open(p) as fh:
        c = json.load(fh)
    with open(p, "rb") as fh:
        c["_sha256"] = hashlib.sha256(fh.read()).hexdigest()
    c["_path"] = os.path.abspath(p)
    return c


def label_of(pr):
    return "HIT%s_64" % ("pr" + repr(float(pr)).replace(".", "p"))


def labels(cfg):
    return [label_of(p) for p in cfg["case"]["prandtl"]]


def pr_of(label, cfg):
    for p in cfg["case"]["prandtl"]:
        if label_of(p) == label:
            return float(p)
    raise KeyError(label)


def register(cfg=None):
    """the HIT labels in cs_case's registries (in memory; cs_case.py unchanged).  T_PHYS = the config window (the
    setup record's window is what every later step reads; ljc.config_of)."""
    cfg = cfg or load_cfg()
    c = cfg["case"]
    if FLOW not in CC.FLOWS:
        CC.FLOWS[FLOW] = dict(rel=("JAXFLUIDS", "examples", "examples_3D", "02_hit"), case="HIT_decay.json",
                              t0=float(c["t0"]), win=1, h_parent=float(c["T_window"]), kappa_parent=0.72,
                              parent="HIT_decay (JAX-Fluids %s examples_3D/02_hit)" % cfg["jaxfluids"]["commit"][:7],
                              kappas=tuple(float(p) for p in c["prandtl"]),
                              words="decaying isotropic turbulence (JAX-Fluids HIT_decay, 64^3, Pr %r)")
    for p in c["prandtl"]:
        CC.CASES[label_of(p)] = dict(flow=FLOW, kappa0=float(p), prandtl=float(p))
    return labels(cfg)


# ------------------------------------------------------------------------------------------------ setup dicts (pure)
def stock_paths(inputs):
    return os.path.join(inputs, "HIT_decay.json"), os.path.join(inputs, "numerical_setup.json")


def hit_setup(cfg, pr, label, save_path, inputs):
    """(case, num, changed): the stock HIT files with ONLY the config's changes (every changed key returned)"""
    pc, pn = stock_paths(inputs)
    with open(pc) as fh:
        stock_case = json.load(fh)
    with open(pn) as fh:
        stock_num = json.load(fh)
    case, num = copy.deepcopy(stock_case), copy.deepcopy(stock_num)
    N = int(cfg["case"]["grid"])
    changed = []
    for ax in ("x", "y", "z"):
        changed.append(dict(key="domain.%s.cells" % ax, stock=case["domain"][ax]["cells"], new=N))
        case["domain"][ax]["cells"] = N
    tc = case["material_properties"]["transport"]["thermal_conductivity"]
    if tc.get("model") != "PRANDTL":
        raise ljc.Refused("stock HIT conductivity model is %r, not PRANDTL" % tc.get("model"))
    changed.append(dict(key="material_properties.transport.thermal_conductivity.prandtl_number",
                        stock=tc["prandtl_number"], new=float(pr)))
    tc["prandtl_number"] = float(pr)
    new_cf = [x for x in cfg["changes"] if x["key"] == "conservatives.convective_fluxes"][0]
    if num["conservatives"]["convective_fluxes"] != new_cf["stock"]:
        raise ljc.Refused("stock convective_fluxes differ from the config's record of the stock block")
    changed.append(dict(key="conservatives.convective_fluxes", stock=num["conservatives"]["convective_fluxes"],
                        new=new_cf["new"]))
    num["conservatives"]["convective_fluxes"] = copy.deepcopy(new_cf["new"])
    pos = [x for x in cfg["changes"] if x["key"] == "conservatives.positivity"]
    if pos:                                  # fix of job 29901775: the lock stack's spos needs the interpolation limiter
        if "positivity" in num["conservatives"]:
            raise ljc.Refused("stock numerical setup already has a positivity block (config expects none)")
        changed.append(dict(key="conservatives.positivity", stock=None, new=pos[0]["new"]))
        num["conservatives"]["positivity"] = copy.deepcopy(pos[0]["new"])
    changed.append(dict(key="general.save_path", stock=case["general"]["save_path"], new=save_path))
    case["general"]["save_path"] = save_path
    changed.append(dict(key="general.case_name", stock=case["general"]["case_name"], new=label))
    case["general"]["case_name"] = label
    return case, num, changed


def diff_keys(a, b, pre=""):
    """pure: every leaf key path where the dicts differ (the provenance check that nothing else changed)"""
    out = []
    for k in sorted(set(a) | set(b)):
        p = "%s.%s" % (pre, k) if pre else k
        if k not in a or k not in b:
            out.append(p)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out += diff_keys(a[k], b[k], p)
        elif a[k] != b[k]:
            out.append(p)
    return out


def ladder(Ns, n, lo, hi):
    """pure: the geometric step-count ladder lo N_s .. hi N_s (n points, round half up, duplicates dropped)"""
    out = []
    for i in range(int(n)):
        v = ljc.round_half_up(lo * Ns * (hi / lo) ** (i / float(n - 1)))
        if v >= 1 and v not in out:
            out.append(v)
    return out


def record_rungs(W, h, rate, kmax_cv, dx):
    """ljc's rung table (record only: the HERM ladder of this job is the config's); ljc's refusal -> a plain
    descending list W, W/2, ... (recorded)"""
    try:
        rg, table = ljc.rung_table(W, h, rate, kmax_cv, dx)
        return list(rg), table, "ljc.rung_table"
    except ljc.Refused as ex:
        rg, n = [], int(W)
        while n >= 3:
            rg.append(n)
            n //= 2
        rg = rg or [3]
        T = W * h
        return rg, [dict(N=N, dt=T / N, dt_over_h_rk3=W / float(N), acoustic_cfl=rate * T / N) for N in rg], \
            "fallback (ljc refused: %s)" % ex


# ------------------------------------------------------------------------------------------------ jax: the build
def check_state(u, g, R, what):
    import numpy as np
    a = np.asarray(u, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ljc.Refused("%s: not finite (STOP)" % what)
    rho = a[0]
    vel = a[1:4] / rho
    p = (g - 1.0) * (a[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
    T = p / (rho * R)
    out = dict(finite=True, rho_min=float(rho.min()), rho_max=float(rho.max()), p_min=float(p.min()),
               p_max=float(p.max()), T_min=float(T.min()), T_max=float(T.max()),
               speed_max=float(np.sqrt(np.sum(vel * vel, axis=0)).max()),
               u_rms=float(np.sqrt(np.mean(np.sum(vel * vel, axis=0)) / 3.0)))
    if not (out["rho_min"] > 0 and out["p_min"] > 0):
        raise ljc.Refused("%s: rho_min %r, p_min %r: not positive (STOP)" % (what, out["rho_min"], out["p_min"]))
    return out


def setup(a):
    cfg = load_cfg(a.config)
    register(cfg)
    label = a.case
    pr = pr_of(label, cfg)
    root = a.root
    CC.extend([label])
    if ljc.record_complete(root, label):
        say("setup %s: complete record exists, skip" % label)
        return 0
    t1 = time.perf_counter()
    L = CC._stack()
    ljc._jax()
    import numpy as np
    sfc = L.S
    if int(sfc.WARM_H) != WARM_H:
        raise ljc.Refused("sfc.WARM_H %r != %d" % (sfc.WARM_H, WARM_H))
    import ctx16
    from ml3d.fields3d import Fields
    T0 = float(cfg["case"]["t0"])
    T_win = float(a.t_window or cfg["case"]["T_window"])
    d = os.path.join(ljc.case_dir(root, label), "setup")
    case, num, changed = hit_setup(cfg, pr, label, os.path.join(d, "results"), a.inputs)
    pc, pn = stock_paths(a.inputs)
    stock_case, stock_num = json.load(open(pc)), json.load(open(pn))
    dk = dict(case=diff_keys(stock_case, case), num=diff_keys(stock_num, num))
    files = ljc.write_setup_files(d, case, num)
    words = CC.FLOWS[FLOW]["words"] % pr
    cx = ljc._make_ctx(label, d, CC.FAMILY, words, heater=False)
    g, R = float(cx.gas[0]), float(cx.gas[1])
    u0 = cx.S.u
    chk0 = check_state(u0, g, R, label + " u(0)")
    u0_sha = hashlib.sha256(np.ascontiguousarray(np.asarray(u0)).tobytes()).hexdigest()
    h0 = float(cx.S.h_rk3)
    say("%s: Pr %r, h_RK3(u(0)) %.6g; spin-up target: window start t0 %r (stored start t_s = t0 - %d h_RK3)" % (
        label, pr, h0, T0, WARM_H))
    # probe: adaptive spin-up to t0 itself (own root), h_RK3 there -> t_s; then corrections
    probe_root = os.path.join(root, "_probe")
    up, spin_p = CC.spinup_adaptive(probe_root, label, cx, pr, T0)
    cxp = ljc._ctx_at(cx, up, T0)
    hp = float(cxp.S.h_rk3)
    del cxp
    gc.collect()
    its = [dict(t_target=T0, h=hp, kind="probe at t0")]
    ts = T0 - WARM_H * hp
    u = cx2 = None
    for it in range(int(cfg["case"]["max_start_iterations"])):
        sroot = root if it == 0 else os.path.join(root, "_start%d" % it)
        u, spin = CC.spinup_adaptive(sroot, label, cx, pr, ts)
        cx2 = ljc._ctx_at(cx, u, ts)
        h = float(cx2.S.h_rk3)
        mis = ts + WARM_H * h - T0
        its.append(dict(t_target=ts, h=h, window_start=ts + WARM_H * h, mismatch=mis, root=sroot))
        say("%s: start iteration %d: t_s %.10g, h_RK3 %.6g -> window start %.10g (mismatch %.3g)" % (
            label, it, ts, h, ts + WARM_H * h, mis))
        if abs(mis) <= 1e-3 * WARM_H * h or it == int(cfg["case"]["max_start_iterations"]) - 1:
            break
        ts = T0 - WARM_H * h
        cx2 = None
        gc.collect()
    chk = check_state(u, g, R, label + " spun-up start")
    h = float(cx2.S.h_rk3)
    smax = float(ctx16.smax_fn(cx2)(u))
    dx = [float(x) for x in cx2.ops.sc.dx]
    rate = smax / min(dx)
    win = ljc.window_rule(T_win, h, cap=True)
    fl = Fields.from_context(cx2, None)
    kmax_cv = float(np.max(np.asarray(fl.kappa(u))))
    rg, table, rg_rule = record_rungs(win["W"], h, rate, kmax_cv, dx)
    st = ljc._stiffness(cx2, u, rate)
    lam_final = ljc._power(cx2.ops._jC, u)
    rec = dict(label=label, flow=FLOW, words=words, kappa0=pr, kappa0_repr=repr(pr), prandtl=pr,
               kappa_parent="PRANDTL 0.72 (stock)", outside_net_training=True,
               h_rk3=h, h_rk3_repr=repr(h), h_rk3_u0=h0, lambda_max=float(cx2.lambda_max),
               lambda_max_final_ops=lam_final, window=win["W"], window_rule=win, T_window_target=T_win,
               rungs=sorted(rg, reverse=True), rung_table=table, rung_rule=rg_rule, t0=ts, t0_repr=repr(ts),
               window_start=ts + WARM_H * h, window_start_target=T0, window_end=ts + (WARM_H + win["W"]) * h,
               start_iterations=its, smax_start=smax, acfl_per_dt=rate, dx=dx, kappa_max_cv_start=kmax_cv,
               stiffness_start=st, spinup=spin, spinup_probe=spin_p,
               ic_checks=dict(start=chk, u0=chk0, u0_sha256=u0_sha,
                              note="JAX-Fluids' turbulent initializer (HIT, seed 0): no numpy IC to compare; u(0) sha "
                                   "recorded (the same for every Pr: checked across the cases by jx_job)"),
               start=ljc._save_start(root, label, u), setup=dict(files=files, parent=dict(case=pc, num=pn,
                                                                                         case_sha256=ljc.sha256_file(pc),
                                                                                         num_sha256=ljc.sha256_file(pn)),
                                                                 recon=cx.recon_info),
               changed_keys=changed, diff_vs_stock=dk, start_rule=ljc.START_RULE,
               rules=dict(case="the JAX-Fluids 819edcd HIT example verbatim except changed_keys",
                          start=("ADAPTIVE RK3 spin-up (cs_case v2 step, production flux) from u(0) to t_s; window start "
                                 "= t_s + %d h_RK3 (the reference's warm-up under the smooth flux)" % WARM_H),
                          window="W = round_half_up(%r / h_RK3)" % T_win,
                          h_rk3="0.9 x 2.51 / |lambda_max(J(u_s))|, 40 power iterations (ljc._ctx_at)"))
    rec.update(ljc._prov(t1))
    rec.update(complete=True, dry=False)
    ljc.wjson(ljc.record_path(root, label), rec)
    say("setup %s: complete, W %d, h_RK3 %.6g, window [%.6g, %.6g]" % (label, win["W"], h, rec["window_start"],
                                                                     rec["window_end"]))
    return 0


# ------------------------------------------------------------------------------------------------ rewindow (no jax)
def rewindow(root, label, T_new, why):
    """the record's window replaced by round_half_up(T_new / h_RK3); old record kept as setup.W<old>.json"""
    p = ljc.record_path(root, label)
    rec = json.load(open(p))
    W0 = int(rec["window"])
    h = float(rec["h_rk3"])
    win = ljc.window_rule(float(T_new), h, cap=True)
    if win["W"] >= W0:
        raise ljc.Refused("rewindow %s: new W %d is not shorter than %d" % (label, win["W"], W0))
    shutil.copyfile(p, p[:-5] + ".W%d.json" % W0)
    rg, table, rr = record_rungs(win["W"], h, float(rec["acfl_per_dt"]), float(rec["kappa_max_cv_start"]), rec["dx"])
    hist = list(rec.get("window_history") or [])
    hist.append(dict(W_old=W0, T_old=rec.get("T_window_target"), W_new=win["W"], T_new=float(T_new), why=why,
                     utc=time.strftime("%FT%TZ", time.gmtime())))
    rec.update(window=win["W"], window_rule=win, T_window_target=float(T_new), rungs=sorted(rg, reverse=True),
               rung_table=table, rung_rule=rr, window_end=float(rec["t0"]) + (WARM_H + win["W"]) * h,
               window_history=hist)
    ljc.wjson(p, rec)
    say("rewindow %s: W %d -> %d (%s)" % (label, W0, win["W"], why))
    return win["W"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("setup")
    s.add_argument("--case", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--config", default=None)
    s.add_argument("--inputs", required=True)
    s.add_argument("--t-window", type=float, default=None)
    r = sp.add_parser("rewindow")
    r.add_argument("--case", required=True)
    r.add_argument("--root", required=True)
    r.add_argument("--t-window", type=float, required=True)
    r.add_argument("--why", default="divergence rule")
    q = sp.add_parser("labels")
    q.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "labels":
            cfg = load_cfg(a.config)
            for lab in register(cfg):
                print(lab, pr_of(lab, cfg))
            return 0
        if a.cmd == "rewindow":
            register()
            rewindow(a.root, a.case, a.t_window, a.why)
            return 0
        CC._peak_at_exit("setup:" + a.case)
        return setup(a)
    except ljc.Refused as ex:
        say("REFUSED: %s" % ex)
        return 2
    except Exception as ex:                                    # noqa: BLE001
        say("FAILED %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()))
        return 1


if __name__ == "__main__":
    sys.exit(main())
