"""p2d.stages -- one function per protocol / converter (the CLI subcommands).  Every stage: refuses on missing or
ambiguous config, records provenance (resolved config, commit, input sha256) in provenance.csv + LOG.md, is
resumable (done markers; parts written atomically) and has a dry-run mode (prints the plan, writes nothing).

Folder of a campaign: <results_root>/partII_<tag>_<yyyymmdd>/
    work/<stage>/{tasks, runs, done, log}     the production runs of a stage (runs/<method>/<case>/N####/<arm>/)
    parts/<stage>/<table>.csv                 the stage's rows (schema), assembled into ./<table>.csv by 'assemble'
    <table>.csv, LOG.md, provenance.csv, validate.txt, NN1_UNAVAILABLE.md, P5_PRECHECK.json"""
import csv
import glob
import json
import os
import sys
import time

from . import converters as CV
from . import envelope as EN
from . import jobs as JB
from . import prov as PV
from . import schema as SC
from .config import Refused

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# protocol -> the hook features it needs (P6 needs u*: P4)
DEPS = {"P1": set(), "P2": {"P2"}, "P3": {"P2", "P3"}, "P4": {"P4"}, "P5": {"P5"}, "P6": {"P4", "P6"}, "P7": {"P7"},
        "P16": {"P16"}}


class Ctx:
    def __init__(self, cfg, dry=False, say=print):
        self.cfg, self.dry, self.say = cfg, dry, say
        self.camp = PV.campaign_dir(cfg)
        self.prov = PV.Prov(self.camp, dry=dry)
        self._fields = None

    def fields(self):
        if self._fields is None:
            from . import wiring
            wiring.setup_paths(self.cfg)
            self._fields = list(wiring.mod(self.cfg, "features").FIELDS)
        return self._fields

    def part(self, stage, table, rows):
        if self.dry:
            self.say("[dry] %s: %d %s rows" % (stage, len(rows), table))
            return 0
        p = os.path.join(self.camp, "parts", stage, table + ".csv")
        n = SC.write(p, table, rows, self.cfg, self.ctx_fields(table))
        self.prov.log("%s: %d rows -> parts/%s/%s.csv" % (stage, n, stage, table), stage)
        return n

    def ctx_fields(self, table):
        cols = SC.tables(self.cfg)[table]
        return self.fields() if any("{field}" in c[0] for c in cols) else None


def _wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def _ids(ctx, case):
    c = ctx.cfg.case(case)
    return dict(campaign=ctx.cfg.get("campaign.tag"), case=case, grid_n=int(c["grid_n"]))


# ------------------------------------------------------------------------------------------------ solver tasks
def method_spec(cfg, method):
    m = cfg.section("solver.methods").get(method)
    if not isinstance(m, dict):
        raise Refused("solver.methods.%s is not defined" % method)
    for k in ("wp_who", "wp_arm"):
        if not m.get(k):
            raise Refused("solver.methods.%s.%s missing" % (method, k))
    return m


def method_env(cfg, m, net_name, run_dir, wp_out):
    env = {k: str(v) for k, v in (cfg.get("solver.run_env", {}) or {}).items()}
    env.update(NOF_OUT=wp_out)
    if m["wp_who"] == "HERMES":
        if not net_name:
            raise Refused("a HERMES-run method needs a net")
        n = cfg.net(net_name)
        env.update(N2D3_NET=n["dir"], N2D3_NET_SHA256=str(n["weights_sha256"]),
                   N2D3_V3_NET_STOP_READS=cfg.get("solver.stop_reads"), IL_DATA_ROOT=os.path.join(run_dir, "no_rec"))
    return env


def solver_task(ctx, stage, method_label, method, case, N, net=None, hook=None, live_variant=None, max_steps=None,
                mem_class=None, extra_env=None, tid=None):
    cfg = ctx.cfg
    m = method_spec(cfg, method)
    work = os.path.join(ctx.camp, "work", stage)
    wp_out = os.path.join(work, "runs", method_label)
    arm = m["wp_arm"] + ("_smoke" if max_steps else "")
    run_dir = os.path.join(wp_out, case, "N%04d" % int(N), arm)
    tid = tid or "%s_%s_%s_N%04d" % (stage, method_label, case, int(N))
    env = method_env(cfg, m, net or m.get("net"), run_dir, wp_out)
    env.update(extra_env or {})
    task = dict(id=tid, config=cfg.resolved(), out=run_dir, wp_out=wp_out, wp_who=m["wp_who"], wp_arm=m["wp_arm"],
                case=case, N=int(N), wp_flags=cfg.get_list("solver.wp_flags"), env=env, hook=hook,
                live_variant=live_variant, method_label=method_label, max_steps=max_steps)
    tp = os.path.join(work, "tasks", tid + ".json")
    if not ctx.dry:
        _wjson(tp, task)
    py = cfg.get("code.python")
    return JB.Task(tid, [py, "-B", "-m", "p2d.solver_entry", "--task", tp], env={}, cwd=PKG,
                   mem_class=mem_class or cfg.case(case).get("mem_class"), gpu=True,
                   done=os.path.join(work, "done", tid + ".ok"), est=float(N) * (3.0 if hook else 1.0))


def run_tasks(ctx, stage, tasks):
    work = os.path.join(ctx.camp, "work", stage)
    nf = JB.run(ctx.cfg, tasks, work, stage, dry=ctx.dry, say=ctx.say)
    if not ctx.dry:
        ctx.prov.log("%s: %d tasks, %d failed (rc files under work/%s/done)" % (stage, len(tasks), nf, stage), stage)
    return nf


# ------------------------------------------------------------------------------------------------ the hook config
def accepted_shell_steps(cfg, N):
    every = int(cfg.get_int("protocols.P2.sdiag.every"))
    cand = [n for n in range(int(N)) if every > 0 and n % every == 0]
    k = cfg.get_int("protocols.P6.accepted_per_run")
    if not cand or k <= 0:
        return []
    if len(cand) <= k:
        return cand
    return sorted(set(cand[int(round(j * (len(cand) - 1) / float(k - 1)))] for j in range(k))) if k > 1 else [cand[0]]


def p5_ready(ctx):
    p = os.path.join(ctx.camp, "P5_PRECHECK.json")
    d = None
    if os.path.exists(p):
        with open(p) as fh:
            d = json.load(fh)
    if d and d.get("reachable"):
        return True, "pre-check: floor reachable"
    if ctx.cfg.get("protocols.P5.proceed_if_unreachable", False) is True:
        return True, "pre-check %s; proceed_if_unreachable set by main (deviation, logged)" % (
            "missing" if d is None else "floor NOT reachable")
    return False, "P5 refused: the one-step floor pre-check has %s" % (
        "not run (p5-precheck)" if d is None else "found 3e-13 nu NOT reachable (report to main)")


def hook_cfg(ctx, case, N, prot):
    cfg = ctx.cfg
    h = dict(carried_state=cfg.get_list("solver.carried_state"),
             norm_identity_tol=cfg.get_float("solver.norm_identity_tol"),
             sdiag=dict(cfg.section("protocols.P2.sdiag")), hash_states=True,
             replay_variant=cfg.get("validate.replay_variant"))
    shadows = []
    if "P2" in prot:
        racc = set(cfg.get_list("protocols.P3.racc_variants")) if "P3" in prot else set()
        for v in cfg.get_list("protocols.P2.variants"):
            shadows.append(dict(variant=v, rule="R-std"))
            if v in racc:
                shadows.append(dict(variant=v, rule="R-acc"))
    if "P5" in prot and int(cfg.case(case)["grid_n"]) in [int(x) for x in cfg.get_list("protocols.P5.grids")]:
        ok, why = p5_ready(ctx)
        if not ok:
            raise Refused(why)
        ctx.prov.log("P5 shadows: %s" % why, "P5")
        for v in cfg.get_list("protocols.P5.variants"):
            shadows.append(dict(variant=v, rule="R-std", stop_mode="floor_only", only="accepted",
                                eps_min=cfg.get_float("protocols.P5.eps_min"), cap=cfg.get_int("protocols.P5.cap")))
    if shadows:
        h["shadows"] = shadows
    if "P4" in prot:
        h["newton"] = dict(cfg.section("protocols.P4.newton"))
        h["halves"] = True
    if "P6" in prot:
        h["shells"] = dict(rejected_every=cfg.get_int("protocols.P6.rejected_every"),
                           accepted_steps=accepted_shell_steps(cfg, N), variants=cfg.get_list("protocols.P6.variants"))
    if "P7" in prot:
        h["svd"] = dict(m_max=cfg.get_int("protocols.P7.m_max"))
    if "P16" in prot:
        h["save_every"] = cfg.get_int("protocols.P16.save_every")
    return h


# ------------------------------------------------------------------------------------------------ same-state campaign
def same_state(ctx, prot, stage):
    """P1 (+ the hook protocols prot) on every case x rung of protocols.P1: the HERM reference carries the hook; the
    HERMES trajectory carries the P16 state saving (and the per-pass record-only extras)"""
    cfg = ctx.cfg
    cfg.need(["protocols.P1.cases", "protocols.P1.methods", "solver.methods", "solver.carried_state",
              "code.python", "resources.peaks_gb"], stage)
    if prot & {"P2", "P3"}:
        cfg.need(["protocols.P2.variants", "protocols.P2.sdiag.every"], stage)
    if "P4" in prot:
        cfg.need(["protocols.P4.newton.tol", "protocols.P4.newton.maxit", "protocols.P4.newton.gmres_rtol",
                  "protocols.P4.newton.flag_above", "protocols.P4.halves_opts"], stage)
    ctx.prov.stage_start(cfg, stage)
    ref = cfg.get("protocols.P1.reference_method")
    tasks = []
    for case in cfg.get_list("protocols.P1.cases"):
        for N in cfg.get_list("cases.%d.ladder_N" % cfg.case_names().index(case)):
            for meth in cfg.get_list("protocols.P1.methods"):
                if meth == ref:
                    hk = hook_cfg(ctx, case, N, prot)
                else:
                    hk = hook_cfg(ctx, case, N, prot & {"P16"}) if "P16" in prot else None
                    if hk is not None:
                        hk.pop("shadows", None)
                mc = cfg.get("protocols.same_state.mem_class_hook") if (hk and (hk.get("shadows") or hk.get(
                    "newton"))) else None
                tasks.append(solver_task(ctx, stage, meth, meth, case, N, hook=hk, mem_class=mc))
    return run_tasks(ctx, stage, tasks)


def p2_selfcheck(ctx):
    """the P2 check, once per campaign: the same reference for `steps` steps with and without the shadow attempts
    (S_diag forced to every step in the 'with' run); the accepted states must agree bit for bit"""
    cfg = ctx.cfg
    st = "p2_selfcheck"
    cfg.need(["protocols.P2.selfcheck.case", "protocols.P2.selfcheck.N", "protocols.P2.selfcheck.steps"], st)
    ctx.prov.stage_start(cfg, st)
    case, N, k = (cfg.get("protocols.P2.selfcheck.case"), cfg.get_int("protocols.P2.selfcheck.N"),
                  cfg.get_int("protocols.P2.selfcheck.steps"))
    ref = cfg.get("protocols.P1.reference_method")
    h_on = hook_cfg(ctx, case, N, {"P2", "P3", "P4"})
    h_on["sdiag"] = dict(h_on["sdiag"], force_all=True)
    h_off = dict(carried_state=h_on["carried_state"], norm_identity_tol=h_on["norm_identity_tol"], hash_states=True,
                 sdiag=dict(h_on["sdiag"], force_all=False, every=0, include_rejected=False))
    mc = cfg.get("protocols.P2.selfcheck.mem_class")
    t_on = solver_task(ctx, st, "with_shadows", ref, case, N, hook=h_on, max_steps=k, mem_class=mc)
    t_off = solver_task(ctx, st, "without_shadows", ref, case, N, hook=h_off, max_steps=k, mem_class=mc)
    nf = run_tasks(ctx, st, [t_on, t_off])
    if ctx.dry:
        return 0
    with open(t_on.cmd[-1]) as fh:
        rw = CV._rjson(os.path.join(json.load(fh)["out"], "row.json"), {}) or {}
    ctx.prov.log("P2 self-check: measured peak of the hooked reference (shadows at every step) %s bytes -> set "
                 "resources.peaks_gb.<protocols.same_state.mem_class_hook> from it (cap = cap_factor x peak)" % (
                     (rw.get("peak_memory") or {}).get("peak_bytes_in_use")), "P2")
    rows = []

    def hashes(t):
        with open(t.cmd[-1]) as fh:
            out = json.load(fh)["out"]
        return CV._rcsv(os.path.join(out, "p2raw", "step_hash.csv"))
    a, b = hashes(t_on), hashes(t_off)
    ok = bool(a) and len(a) == len(b) == k and all(x["sha256"] == y["sha256"] for x, y in zip(a, b))
    for x, y in zip(a, b):
        rows.append(dict(campaign=cfg.get("campaign.tag"), check="p2_bit_identity_step", case=case, N=N,
                         step=int(x["step"]), value="%s|%s" % (x["sha256"][:16], y["sha256"][:16]),
                         passed=x["sha256"] == y["sha256"], source="new"))
    rows.append(dict(campaign=cfg.get("campaign.tag"), check="p2_bit_identity_20", case=case, N=N, step=None,
                     value="%d steps compared, %d with shadows run" % (min(len(a), len(b)), len(a)), passed=ok,
                     source="new"))
    ctx.part(st, "selfcheck", rows)
    ctx.prov.log("P2 bit-identity self-check (%s N %d, %d steps, shadows at every step): %s" % (
        case, N, k, "IDENTICAL" if ok else "NOT identical -- the shadow hook changed the reference"), "P2")
    return nf + (0 if ok else 1)


def p5_precheck(ctx):
    """ruling 2: test the 3e-13 nu floor on ONE step before the campaign: a HERM floor-only shadow attempt (pass cap
    of P5) at the configured step; record the |D_k| / nu reached, the shifted-solve tolerance and the FD J.f accuracy;
    reachable = min |D_k| / nu <= eps_min"""
    cfg = ctx.cfg
    st = "p5_precheck"
    cfg.need(["protocols.P5.precheck.case", "protocols.P5.precheck.N", "protocols.P5.precheck.step",
              "protocols.P5.precheck.variants", "protocols.P5.eps_min", "protocols.P5.cap"], st)
    ctx.prov.stage_start(cfg, st)
    case, N, s = (cfg.get("protocols.P5.precheck.case"), cfg.get_int("protocols.P5.precheck.N"),
                  cfg.get_int("protocols.P5.precheck.step"))
    h = dict(carried_state=cfg.get_list("solver.carried_state"), norm_identity_tol=cfg.get_float(
        "solver.norm_identity_tol"), sdiag=dict(steps=[s]), hash_states=False,
        shadows=[dict(variant=v, rule="R-std", stop_mode="floor_only", eps_min=cfg.get_float("protocols.P5.eps_min"),
                      cap=cfg.get_int("protocols.P5.cap")) for v in cfg.get_list("protocols.P5.precheck.variants")])
    t = solver_task(ctx, st, cfg.get("protocols.P1.reference_method"), cfg.get("protocols.P1.reference_method"), case,
                    N, hook=h, max_steps=s + 1, mem_class=cfg.get("protocols.P2.selfcheck.mem_class"))
    nf = run_tasks(ctx, st, [t])
    if ctx.dry:
        return 0
    with open(t.cmd[-1]) as fh:
        out = json.load(fh)["out"]
    rows = CV._rcsv(os.path.join(out, "p2raw", "shadow_passes.csv"))
    eps = cfg.get_float("protocols.P5.eps_min")
    per = {}
    for r in rows:
        nu, D = CV._f(r.get("nu")), CV._f(r.get("D"))
        if nu and D is not None:
            per.setdefault(r["p2_variant"], []).append(D / nu)
    env = cfg.get("solver.env", {}) or {}
    res = dict(case=case, N=N, step=s, eps_min=eps, min_D_over_nu={k: min(v) for k, v in per.items()},
               n_passes={k: len(v) for k, v in per.items()},
               solve_tol=env.get("S5_SOLVE_TOL"), fd_jf_relative_accuracy="sqrt(eps_mach) ~ 1.5e-8 (rhem3.FD_EPS rule)",
               reachable=bool(per) and all(min(v) <= eps for v in per.values()),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _wjson(os.path.join(ctx.camp, "P5_PRECHECK.json"), res)
    ctx.part(st, "selfcheck", [dict(campaign=cfg.get("campaign.tag"), check="p5_floor_reachable", case=case, N=N,
                                    step=s, value=json.dumps(res["min_D_over_nu"]), passed=res["reachable"],
                                    source="new")])
    ctx.prov.log("P5 pre-check: min |D|/nu %s vs eps_min %g -> reachable %s (solve tol %s). %s" % (
        res["min_D_over_nu"], eps, res["reachable"], res["solve_tol"],
        "" if res["reachable"] else "NOT reachable: report to main before going on (ruling 2)"), "P5")
    return nf + (0 if res["reachable"] else 4)


def p8(ctx):
    """128^3: preflight (the 128^3 reference record and price table exist), then the same-state machinery on the
    128^3 HERM reference (variants of protocols.P8.variants, P4, P6) and one full HERMES trajectory"""
    cfg = ctx.cfg
    st = "p8"
    cfg.need(["protocols.P8.cases", "protocols.P8.variants", "protocols.P8.reference_record_json",
              "protocols.P8.N"], st)
    for p in cfg.get_list("protocols.P8.reference_record_json"):
        if not os.path.isfile(p):
            raise Refused("P8: the 128^3 reference record %s does not exist (hfa.wire_case needs it)" % p)
    ctx.prov.stage_start(cfg, st)
    tasks = []
    for case in cfg.get_list("protocols.P8.cases"):
        if not cfg.case(case).get("price_table", {}).get("main_json"):
            raise Refused("P8: case %s has no price table" % case)
        N = cfg.get_int("protocols.P8.N.%s" % case)
        h = hook_cfg(ctx, case, N, {"P4", "P6"})
        h["shadows"] = [dict(variant=v, rule="R-std") for v in cfg.get_list("protocols.P8.variants")]
        env = {k: str(v) for k, v in (cfg.get("protocols.P8.env", {}) or {}).items()}
        ref = cfg.get("protocols.P1.reference_method")
        tasks.append(solver_task(ctx, st, ref, ref, case, N, hook=h, extra_env=env))
        for meth in cfg.get_list("protocols.P8.trajectory_methods"):
            tasks.append(solver_task(ctx, st, meth, meth, case, N, extra_env=env))
    return run_tasks(ctx, st, tasks)


# ------------------------------------------------------------------------------------------------ P9 / P10
def p9_fit(ctx):
    """omegaML and kNN, on CPU, from the NN2 record sets with the NN2 split (il_train.gather)"""
    cfg = ctx.cfg
    st = "p9_fit"
    cfg.need(["records.roots_out", "records.roots_loop", "records.column", "records.select_every",
              "records.select_offset", "records.ool_filter", "records.q_input", "protocols.P9.deployed_net"], st)
    ctx.prov.stage_start(cfg, st)
    if ctx.dry:
        ctx.say("[dry] p9_fit: omegaML %s, kNN %s" % (cfg.has("protocols.P9.omegaML"), cfg.has("protocols.P9.kNN")))
        return 0
    from . import learners as LE
    from . import wiring
    wiring.setup_paths(cfg)
    os.environ.update({k: str(v) for k, v in (cfg.get("records.env", {}) or {}).items()})
    IT, il_net, TR = wiring.mod(cfg, "il_train"), wiring.mod(cfg, "il_net"), wiring.mod(cfg, "n2v2_train")
    g = IT.gather(cfg.get_list("records.roots_out"), cfg.get_list("records.roots_loop"), cfg.get("records.column"),
                  cfg.get_int("records.select_every"), cfg.get_int("records.select_offset"), cfg.get("records.ool_filter"))
    n = cfg.net(cfg.get("protocols.P9.deployed_net"))
    with open(os.path.join(n["dir"], "manifest.json")) as fh:
        man = json.load(fh)
    consts, ex = man["consts"], man["extra_inputs"]

    def x_of(z, sc):
        return il_net.x_of(z, sc, consts, cfg.get("records.q_input"), ex)
    sw = TR.solver_weights()["w"]
    fields = ctx.fields()
    from . import records as RC
    names = wiring.mod(cfg, "features").N2_CHANNELS
    d_index = RC.channel_index(names, "dup/sd", fields)
    ctx.prov.log("p9_fit: records fit %d / stop %d (il_train.gather)" % (len(g["fit"]), len(g["stop"])), st)
    if cfg.has("protocols.P9.omegaML"):
        o = cfg.section("protocols.P9.omegaML")
        Xf, Yf = LE.omega_dataset(_recs(g["fit"]), x_of, lambda c: sw.get(c), cfg.get("records.column"),
                                  d_index=d_index)
        Xs, Ys = LE.omega_dataset(_recs(g["stop"]), x_of, lambda c: sw.get(c), cfg.get("records.column"),
                                  d_index=d_index)
        m = LE.fit_omega(Xf, Yf, o.get("params"), cfg.get_int("campaign.seed"))
        val = float(((m.predict(Xs) - Ys) ** 2).mean()) if len(Xs) else None
        sha = LE.save_model(m, o["model_path"], dict(kind="omegaML", n_fit=len(Xf), n_stop=len(Xs), val_mse=val,
                                                    params=o.get("params"), seed=cfg.get_int("campaign.seed")))
        ctx.prov.log("omegaML fitted: %d fit / %d stop records, stop MSE %s, model %s sha %s (seed %d)" % (
            len(Xf), len(Xs), val, o["model_path"], sha, cfg.get_int("campaign.seed")), st)
    if cfg.has("protocols.P9.kNN"):
        o = cfg.section("protocols.P9.kNN")
        sig = man["target_norm"]["sigma"]
        X, Y = LE.knn_sample(_recs(g["fit"]), x_of, cfg.get("records.column"), sig, int(float(o["n_points"])),
                             cfg.get_int("campaign.seed"))
        knn = LE.KNN(X, Y, int(o["k"]), int(o["bandwidth_probe"]), cfg.get_int("campaign.seed"))
        sha = LE.save_model(knn, o["model_path"], dict(kind="kNN", n_points=len(X), k=int(o["k"]), bandwidth=knn.bw,
                                                      seed=cfg.get_int("campaign.seed")))
        ctx.prov.log("kNN fitted: %d points, k %d, bandwidth %.6g (median distance to the k-th neighbour), model %s "
                     "sha %s (seed %d)" % (len(X), int(o["k"]), knn.bw, o["model_path"], sha,
                                           cfg.get_int("campaign.seed")), st)
    return 0


def _recs(lst):
    return [(x[0], x[1]) for x in lst]


def p9_retrain(ctx):
    cfg = ctx.cfg
    st = "p9_retrain"
    cfg.need(["retrain.variants", "retrain.entry_role", "retrain.mem_class"], st)
    ctx.prov.stage_start(cfg, st)
    work = os.path.join(ctx.camp, "work", st)
    tasks = []
    for v in cfg.get_list("retrain.variants"):
        cfg.need(["retrain.%s.env" % v], st)
        tp = os.path.join(work, "tasks", v + ".json")
        if not ctx.dry:
            _wjson(tp, dict(config=cfg.resolved(), variant=v))
        tasks.append(JB.Task("retrain_" + v, [cfg.get("code.python"), "-B", "-m", "p2d.retrain", "--task", tp],
                             cwd=PKG, mem_class=cfg.get("retrain.mem_class"), gpu=True,
                             done=os.path.join(work, "done", "retrain_%s.ok" % v), est=1e6))
    return run_tasks(ctx, st, tasks)


def selection(ctx, st, checkpoints, variants_txt):
    """il2_select's target-metric selection, unchanged: per checkpoint + HERM the selection runs (sel rungs) in the
    il2_select layout RUN/sel/<label>/runs, then il2_select.main -> RUN/select/selection.csv"""
    cfg = ctx.cfg
    run = os.path.join(ctx.camp, "work", st, "RUN")
    sel = cfg.get_list("protocols.P15.sel_runs")
    tasks = []
    ref = cfg.get("protocols.P1.reference_method")
    for cn in sel:
        case, N = cn.split(":")
        tasks.append(solver_task(ctx, st, "sel_HERM", ref, case, int(N), tid="%s_HERM_%s_N%s" % (st, case, N)))
    if not ctx.dry:
        _wjson(os.path.join(run, "variants.json"), checkpoints)
        with open(os.path.join(run, "variants.txt"), "w") as fh:
            fh.write(variants_txt)
    for c in checkpoints:
        net = c["net"]
        if not ctx.dry:
            _wjson(os.path.join(run, "train", c["label"], "DONE.json"),
                   dict(model_zm=cfg.net(net)["dir"], val=c.get("val"), weights_sha256_zm=cfg.net(net)["weights_sha256"],
                        source=c.get("source", "config")))
        for cn in sel:
            case, N = cn.split(":")
            tasks.append(solver_task(ctx, st, "sel_" + c["label"], cfg.get("protocols.P15.net_method"), case, int(N),
                                     net=net, tid="%s_%s_%s_N%s" % (st, c["label"], case, N)))
    nf = run_tasks(ctx, st, tasks)
    if ctx.dry:
        return nf, None
    # il2_select reads RUN/sel/<label>/runs/<case>/N####/<arm>/summary.json: link our run folders into that layout
    for t in tasks:
        with open(t.cmd[-1]) as fh:
            tk = json.load(fh)
        lab = "HERM" if tk["method_label"] == "sel_HERM" else tk["method_label"][4:]
        dst = os.path.join(run, "sel", lab, "runs", tk["case"], "N%04d" % tk["N"], tk["wp_arm"])
        if not os.path.exists(os.path.join(dst, "summary.json")) and os.path.exists(os.path.join(tk["out"], "summary.json")):
            os.makedirs(dst, exist_ok=True)
            with open(os.path.join(tk["out"], "summary.json")) as a, open(os.path.join(dst, "summary.json"), "w") as b:
                b.write(a.read())
    from . import wiring
    wiring.setup_paths(cfg)
    S = wiring.mod(cfg, "il2_select")
    argv0 = sys.argv
    sys.argv = ["il2_select.py", "--run", run, "--sel-runs", " ".join(sel), "--parent-zm",
                cfg.net(cfg.get("protocols.P15.parent_net"))["dir"]]
    try:
        rc = S.main()
    finally:
        sys.argv = argv0
    ctx.prov.log("%s: il2_select rc %s -> %s" % (st, rc, os.path.join(run, "select", "selection.csv")), st)
    return nf + int(rc or 0), os.path.join(run, "select", "selection.csv")


def p10(ctx):
    cfg = ctx.cfg
    st = "p10"
    cfg.need(["protocols.P10.cases", "protocols.P10.variants"], st)
    ctx.prov.stage_start(cfg, st)
    tasks = []
    for case in cfg.get_list("protocols.P10.cases"):
        lad = cfg.get_list("cases.%d.ladder_N" % cfg.case_names().index(case))
        for v in cfg.get_list("protocols.P10.variants"):
            from . import variants as VA
            spec = VA.resolve(cfg, v) if v in (cfg.section("variants") or {}) else {}
            meth = spec.get("run_as") or v
            pk = (spec.get("provider") or {}).get("kind", "net")
            live = v if (pk != "net" or spec.get("net_activation") or spec.get("drop_channels")) else None
            for N in lad:
                tasks.append(solver_task(ctx, st, v, meth, case, N, net=spec.get("net"), live_variant=live))
    return run_tasks(ctx, st, tasks)


def p10_envelope(ctx):
    """equal_error from the assembled runs table (new P10 runs + converted runs + configured extra runs tables)"""
    cfg = ctx.cfg
    st = "p10_envelope"
    cfg.need(["protocols.P10.targets", "protocols.P10.norms"], st)
    ctx.prov.stage_start(cfg, st)
    runs = []
    srcs = [os.path.join(ctx.camp, "runs.csv")] + list(cfg.get_list("protocols.P10.extra_runs_csv", []))
    for p in srcs:
        if not os.path.exists(p):
            continue
        h, rows = SC.read(p)
        for r in rows:
            d = dict(zip(h, r))
            d["completed"] = d.get("completed") == "True"
            d["family"] = (cfg.case(d["case"]).get("family") if d["case"] in cfg.case_names() else "")
            runs.append(d)
        ctx.prov.file_row(p, "runs input", st, "equal_error")
    use = set(cfg.get_list("protocols.P10.variants"))
    runs = [r for r in runs if r["variant"] in use]
    norms = [(n["column"], n["label"]) for n in cfg.get_list("protocols.P10.norms")]
    rows = EN.equal_error_rows(runs, [float(x) for x in cfg.get_list("protocols.P10.targets")], norms,
                               cfg.get("campaign.tag"), "new", cost_key="C_total")
    for r in rows:
        r["eps_target"] = float(r["eps_target"])
    return 0 if ctx.part(st, "equal_error", rows) is not None else 1


# ------------------------------------------------------------------------------------------------ P11
def p11(ctx):
    cfg = ctx.cfg
    st = "p11"
    cfg.need(["protocols.P11.tasks", "protocols.P11.warm_start_definition_file", "code.cmp_runner"], st)
    ctx.prov.stage_start(cfg, st)
    with open(cfg.get("protocols.P11.warm_start_definition_file"), encoding="utf-8") as fh:
        ws = fh.read()
    ctx.prov.log("P11 warm start, exact definition (copied from %s):\n\n%s\n" % (
        cfg.get("protocols.P11.warm_start_definition_file"), ws), "P11")
    work = os.path.join(ctx.camp, "work", st)
    plan = dict(cfg.section("protocols.P11.plan_globals"), tasks=[])
    for t in cfg.get_list("protocols.P11.tasks"):
        tid = "%s_%s_%s" % (t["scheme"], t["variant"], t["case"])
        plan["tasks"].append(dict(kind="cmp", scheme=t["scheme"], variant=t["variant"], case=t["case"],
                                  Ns=[int(x) for x in t["Ns"]], id=tid, rule="config protocols.P11.tasks"))
    pp = os.path.join(work, "plan.json")
    if not ctx.dry:
        _wjson(pp, plan)
    runner = os.path.join(cfg.get("code.tree_root"), cfg.get("code.cmp_runner"))
    env = {k: str(v) for k, v in (cfg.get("solver.env", {}) or {}).items()}
    tasks = [JB.Task("p11_" + t["id"], [cfg.get("code.python"), "-B", runner, "run", "--plan", pp, "--task", t["id"],
                                        "--out", os.path.join(work, "out")], env=env, cwd=cfg.get("code.tree_root"),
                     mem_class=cfg.get("protocols.P11.mem_class"), gpu=True,
                     done=os.path.join(work, "done", "p11_%s.ok" % t["id"]), est=sum(t["Ns"]))
             for t in plan["tasks"]]
    return run_tasks(ctx, st, tasks)


# ------------------------------------------------------------------------------------------------ P12 .. P16
def p12(ctx):
    cfg = ctx.cfg
    st = "p12"
    ctx.prov.stage_start(cfg, st)
    if not cfg.has("protocols.P12.nn1_net"):
        txt = cfg.get("protocols.P12.unavailable_note")
        if not ctx.dry:
            with open(os.path.join(ctx.camp, "NN1_UNAVAILABLE.md"), "w", encoding="utf-8") as fh:
                fh.write("# NN1_UNAVAILABLE\n\nNo deployed 3-D NN1 model file is configured (protocols.P12.nn1_net); "
                         "spec P12 is skipped.\n\n%s\n" % txt)
        ctx.prov.log("P12 skipped: NN1_UNAVAILABLE.md written (no deployed NN1 model configured)", st)
        return 0
    cfg.need(["protocols.P12.pred_variant", "protocols.P12.nn1_variant", "protocols.P12.cfl_max", "protocols.P12.cases"],
             st)
    tasks = []
    ref = cfg.get("protocols.P1.reference_method")
    for case in cfg.get_list("protocols.P12.cases"):
        for N in cfg.get_list("cases.%d.ladder_N" % cfg.case_names().index(case)):
            h = hook_cfg(ctx, case, N, {"P4"})
            h["sdiag"] = dict(h["sdiag"], force_all=True)
            h["shadows"] = [dict(variant=cfg.get("protocols.P12.%s" % k), rule="R-std",
                                 cfl_max=cfg.get_float("protocols.P12.cfl_max"), only="accepted_or_rejected")
                            for k in ("pred_variant", "nn1_variant")]
            tasks.append(solver_task(ctx, st, ref, ref, case, N, hook=h))
    return run_tasks(ctx, st, tasks)


def p13(ctx):
    cfg = ctx.cfg
    st = "p13"
    cfg.need(["records.sets", "records.q_in_keys"], st)
    ctx.prov.stage_start(cfg, st)
    if ctx.dry:
        ctx.say("[dry] p13: record sets %s" % [s["name"] for s in cfg.get_list("records.sets")])
        return 0
    from . import records as RC
    from . import wiring
    wiring.setup_paths(cfg)
    IT = wiring.mod(cfg, "il_train")
    rows, probs = RC.record_stats(IT.list_dir_records, cfg.get_list("records.sets"), ctx.fields(),
                                  wiring.mod(cfg, "features").N2_CHANNELS, cfg.get_list("records.q_in_keys"), "path")
    for p in probs[:50]:
        ctx.prov.log("P13 cross-check: %s" % p, st)
    ctx.part(st, "record_stats", rows)
    return 0


def p14(ctx):
    """training_cost rows: each data run (its row.json ledger, start excluded, priced on the configured V2 table at
    the measured net price) and each training stage (n_epochs x n_records x c_fb; c_fb from p14-cfb's cfb.json or the
    config; NA when neither exists)"""
    cfg = ctx.cfg
    st = "p14"
    cfg.need(["protocols.P14.data_runs", "protocols.P14.training_stages"], st)
    ctx.prov.stage_start(cfg, st)
    from .pricing import Pricer
    rows = []
    for dr in cfg.get_list("protocols.P14.data_runs"):
        rw = CV._rjson(dr["row_json"], {}) or {}
        pr = Pricer(cfg, dr["case"])
        led = pr.WR.sub_ledger(rw.get("ledger"), (rw.get("ledger_by_comp") or {}).get("start") or {})
        c = pr.price(led, int(rw.get("N") or dr.get("N")))
        rows.append(dict(row_kind="data_run", name=dr["name"], round=str(dr.get("round")), C=c["C"],
                         price_table=pr.paths.get("main_json"), source="converted:%s" % dr["row_json"]))
        if c["missing"]:
            ctx.prov.log("P14 data run %s: unpriced keys %s" % (dr["name"], c["missing"]), st)
    cfb = None
    p = os.path.join(ctx.camp, "work", "p14_cfb", "out", "cfb.json")
    if os.path.exists(p):
        cfb = json.load(open(p))["c_fb"]
        ctx.prov.file_row(p, "c_fb measurement", st, "training_cost")
    elif cfg.has("protocols.P14.c_fb"):
        cfb = cfg.get_float("protocols.P14.c_fb")
    for s in cfg.get_list("protocols.P14.training_stages"):
        ne, nr = int(s["n_epochs"]), int(s["n_records"])
        rows.append(dict(row_kind="training_stage", name=s["name"], round=str(s.get("round")), n_epochs=ne,
                         n_records=nr, c_fb=cfb, C=(ne * nr * cfb if cfb is not None else None),
                         source=s.get("source", "new")))
    ctx.part(st, "training_cost", rows)
    return 0


def p14_cfb(ctx):
    cfg = ctx.cfg
    st = "p14_cfb"
    cfg.need(["protocols.P14.cfb.case", "protocols.P14.cfb.net", "protocols.P14.cfb.record_path",
              "protocols.P14.cfb.reps", "protocols.P14.cfb.warmup", "protocols.P14.cfb.mem_class"], st)
    ctx.prov.stage_start(cfg, st)
    work = os.path.join(ctx.camp, "work", st)
    tp = os.path.join(work, "task.json")
    if not ctx.dry:
        _wjson(tp, dict(config=cfg.resolved(), out=os.path.join(work, "out")))
    t = JB.Task("cfb", [cfg.get("code.python"), "-B", "-m", "p2d.cfb", "--task", tp], cwd=PKG,
                mem_class=cfg.get("protocols.P14.cfb.mem_class"), done=os.path.join(work, "done", "cfb.ok"))
    return run_tasks(ctx, st, [t])


def p15(ctx):
    """checkpoints: the selection logs that exist (converted), then (optional) the il2_select scoring of the
    configured extra checkpoints (rounds without a target-metric selection)"""
    cfg = ctx.cfg
    st = "p15"
    cfg.need(["protocols.P15.sources"], st)
    ctx.prov.stage_start(cfg, st)
    rows = []
    for s in cfg.get_list("protocols.P15.sources"):
        if s["kind"] == "selection_csv":
            rows += CV.checkpoints_from_selection(s["path"], str(s["round"]), s.get("train_dir"))
        elif s["kind"] == "train_csv":
            rows += CV.checkpoints_from_train_csv(s["path"], str(s["round"]))
        else:
            raise Refused("P15 source kind %r" % s["kind"])
        ctx.prov.file_row(s["path"], "selection log", st, "checkpoints")
    if cfg.has("protocols.P15.score_checkpoints"):
        ck = cfg.get_list("protocols.P15.score_checkpoints")
        vt = "".join("%s base base 0 0 0\n" % c["label"].rsplit("_ep", 1)[0] for c in ck)
        nf, sel = selection(ctx, "p15_score", ck, vt)
        if sel and os.path.exists(sel):
            rows += CV.checkpoints_from_selection(sel, "scored", source="new")
    ctx.part(st, "checkpoints", rows)
    return 0


def p16(ctx):
    """divergence of the paired trajectories from the saved states of the same-state campaign (HERM and HERMES at the
    same case and dt): |u_n^HERMES - u_n^HERM|_S and |u_n^HERM|_S at every saved step (w = the solver's prob.w)"""
    import numpy as np
    cfg = ctx.cfg
    st = "p16"
    cfg.need(["protocols.P16.pairs", "protocols.P16.from_stage"], st)
    ctx.prov.stage_start(cfg, st)
    rows = []
    base = os.path.join(ctx.camp, "work", cfg.get("protocols.P16.from_stage"), "runs")
    for pr in cfg.get_list("protocols.P16.pairs"):
        a_m, b_m = pr["ref"], pr["other"]
        for case in cfg.get_list("protocols.P1.cases"):
            for N in cfg.get_list("cases.%d.ladder_N" % cfg.case_names().index(case)):
                da = glob.glob(os.path.join(base, a_m, case, "N%04d" % int(N), "*", "p2raw", "states"))
                db = glob.glob(os.path.join(base, b_m, case, "N%04d" % int(N), "*", "p2raw", "states"))
                if not (da and db):
                    continue
                w = np.load(os.path.join(da[0], "w.npy"))
                idx = {int(r[0]): (float(r[1]), float(r[2])) for r in csv.reader(open(os.path.join(da[0], "index.csv")))}
                for f in sorted(glob.glob(os.path.join(da[0], "step_*.npy"))):
                    i = int(os.path.basename(f)[5:11])
                    g = os.path.join(db[0], os.path.basename(f))
                    if not os.path.exists(g):
                        continue
                    ua, ub = np.load(f), np.load(g)
                    wb = w.reshape((-1,) + (1,) * (ua.ndim - 1)) if w.ndim == 1 else w
                    rows.append(dict(campaign=cfg.get("campaign.tag"), kind=pr["kind"], case=case,
                                     grid_n=int(cfg.case(case)["grid_n"]), N=int(N), dt=idx.get(i, (None, None))[1],
                                     step=i, t=idx.get(i, (None, None))[0],
                                     diff_S=float(np.sqrt(np.sum((wb * (ub - ua)) ** 2))),
                                     ref_S=float(np.sqrt(np.sum((wb * ua) ** 2))), source="new"))
    ctx.part(st, "divergence", rows)
    return 0


# ------------------------------------------------------------------------------------------------ converters
def convert_wp16(ctx):
    """D1 (HERM / HERMES runs, steps, passes), D10 (comparator runs), D9 (equal_error, Pareto envelope) from the
    16 Nov work-precision folder (complete / convertible / partial per INVENTORY.md)"""
    cfg = ctx.cfg
    st = "convert_wp16"
    cfg.need(["converters.wp16.root", "converters.wp16.runs_all_csv", "converters.wp16.cases",
              "converters.wp16.methods", "converters.wp16.passes_for"], st)
    ctx.prov.stage_start(cfg, st)
    root = cfg.get("converters.wp16.root")
    ra = CV.runs_all_rows(cfg.get("converters.wp16.runs_all_csv"))
    ctx.prov.file_row(cfg.get("converters.wp16.runs_all_csv"), "production report", st, "runs")
    head = {(r["case"], r["arm"], int(r["N"])): CV._f(r.get("C_headline")) for r in ra if r["arm"] in ("HERM", "HERMES")}
    from . import wiring
    from .pricing import Pricer
    wiring.setup_paths(cfg)
    SK = wiring.mod(cfg, "wp_solvek")
    R, S, P = [], [], []
    maxp = cfg.get_int("converters.wp16.max_passes_per_run", None)
    for case in cfg.get_list("converters.wp16.cases"):
        pricer = Pricer(cfg, case)
        ids = _ids(ctx, case)
        for meth, sub in cfg.section("converters.wp16.methods").items():
            for d in sorted(glob.glob(os.path.join(root, "solver", meth, case, "N*", sub))):
                rf = CV.RunFolder(d)
                N = int(rf.row.get("N") or os.path.basename(os.path.dirname(d))[1:])
                src = "converted:%s" % d
                ids_r = dict(ids)
                runs_row, steps_rows, passes_rows = CV.convert_run(
                    rf, ids_r, pricer, meth, meth, SK=SK, headline=head.get((case, meth, N)),
                    max_passes=(maxp if meth in cfg.get_list("converters.wp16.passes_for") else 0), source=src)
                R.append(runs_row)
                S += steps_rows
                P += passes_rows if meth in cfg.get_list("converters.wp16.passes_for") else []
                for f in ("row.json", "passes.csv", "steps.csv", "solves.csv"):
                    if os.path.exists(os.path.join(d, f)):
                        ctx.prov.file_row(os.path.join(d, f), "run record", st, "runs/steps/passes")
        R += CV.comparator_runs(ra, case, ids, root, "converted:%s" % cfg.get("converters.wp16.runs_all_csv"))
    ctx.part(st, "runs", R)
    ctx.part(st, "steps", S)
    ctx.part(st, "passes", P)
    if cfg.has("protocols.P10.targets"):
        for r in R:
            r["family"] = cfg.case(r["case"]).get("family", "")
        rows = EN.equal_error_rows(R, [float(x) for x in cfg.get_list("protocols.P10.targets")],
                                   [(n["column"], n["label"]) for n in cfg.get_list("protocols.P10.norms")],
                                   cfg.get("campaign.tag"), "converted:%s" % cfg.get("converters.wp16.runs_all_csv"),
                                   cost_key="C_total")
        ctx.part(st, "equal_error", rows)
    return 0


def convert_records_ustar(ctx):
    """D3 on the stored records (u* already stored with the NN2 labels): per record |u* - u_k| (2 and S) -> a jsonl
    beside the tables (the passes table needs a run; these are records of other trajectories)"""
    cfg = ctx.cfg
    st = "convert_records_ustar"
    cfg.need(["records.ustar_roots"], st)
    ctx.prov.stage_start(cfg, st)
    if ctx.dry:
        return 0
    from . import records as RC
    from . import wiring
    wiring.setup_paths(cfg)
    os.environ.update({k: str(v) for k, v in (cfg.get("records.env", {}) or {}).items()})
    sw = wiring.mod(cfg, "n2v2_train").solver_weights()["w"]
    rows, probs = RC.ustar_rows(wiring.mod(cfg, "il_train").list_dir_records, cfg.get_list("records.ustar_roots"),
                                lambda c: sw.get(c), ctx.fields(), wiring.mod(cfg, "features").N2_CHANNELS)
    RC.write_jsonl(os.path.join(ctx.camp, "parts", st, "records_ustar.jsonl"), rows)
    for p in probs[:50]:
        ctx.prov.log("D3 records cross-check: %s" % p, st)
    ctx.prov.log("D3 records: %d rows -> parts/%s/records_ustar.jsonl" % (len(rows), st), st)
    return 0


# ------------------------------------------------------------------------------------------------ collect / assemble
def collect(ctx):
    """every production run folder of the campaign's work stages -> runs / steps / passes (+ p2raw: attempts,
    shadow passes, shells, svd, nn1), priced with the production V2 pricing"""
    cfg = ctx.cfg
    st = "collect"
    ctx.prov.stage_start(cfg, st)
    from . import wiring
    from .pricing import Pricer
    wiring.setup_paths(cfg)
    SK = wiring.mod(cfg, "wp_solvek")
    pricers = {}
    R, S, P, A, SH, SV, NN1 = [], [], [], [], [], [], []
    stages = cfg.get_list("collect.stages") if cfg.has("collect.stages") else sorted(
        os.listdir(os.path.join(ctx.camp, "work"))) if os.path.isdir(os.path.join(ctx.camp, "work")) else []
    for stg in stages:
        for sm in sorted(glob.glob(os.path.join(ctx.camp, "work", stg, "runs", "*", "*", "N*", "*", "summary.json"))):
            d = os.path.dirname(sm)
            if d.endswith("_smoke") and not cfg.get("collect.include_smoke", False):
                continue
            parts = d.split(os.sep)
            meth, case = parts[-4], parts[-3]
            if case not in cfg.case_names():
                continue
            pricer = pricers.get(case) or pricers.setdefault(case, Pricer(cfg, case))
            rf = CV.RunFolder(d)
            ids = _ids(ctx, case)
            runs_row, steps_rows, passes_rows = CV.convert_run(rf, ids, pricer, meth, meth, SK=SK, source="new")
            rid = "%s/%s" % (stg, runs_row["run_id"])
            for r in [runs_row] + steps_rows + passes_rows:
                r["run_id"] = rid
            R.append(runs_row)
            S += steps_rows
            P += passes_rows
            if rf.p2:
                a, p, sh, sv, nn = _collect_p2(ctx, rf, ids, rid, meth, pricer, int(runs_row["N"]))
                A += a
                P += p
                SH += sh
                SV += sv
                NN1 += nn
    R += _collect_cmp(ctx, pricers, SK)
    ctx.part(st, "runs", R)
    ctx.part(st, "steps", S)
    ctx.part(st, "passes", P)
    ctx.part(st, "attempts", A)
    ctx.part(st, "shells", SH)
    ctx.part(st, "svd", SV)
    if NN1:
        ctx.part(st, "nn1", NN1)
    return 0


def _collect_p2(ctx, rf, ids, rid, meth, pricer, N):
    base = dict(ids, run_id=rid)
    A, P, SH, SV, NN1 = [], [], [], [], []
    by_step_full = {}
    for s in rf.solves:
        if s["kind"] == "full":
            by_step_full.setdefault(int(s["step"]), []).append(s)
    sp = CV._rcsv(os.path.join(rf.p2, "shadow_passes.csv"))
    cp = {}
    for r in sp:
        c = pricer.price(CV._jl(r.get("ledger")) or {}, N)["C"]
        cp.setdefault(r["p2_attempt_id"], []).append((c, CV._b(r.get("gate_open"))))
        P.append(dict(base, variant=r["p2_variant"], rule=r["p2_rule"], shadow=True, step=int(r["p2_step"]),
                      attempt_id=r["p2_attempt_id"], piece=CV.piece_label(r.get("kind"), 1.0),
                      depth=CV._i(r.get("depth")) or 0, h_over_dt=1.0, k=int(r["k"]), nu=CV._f(r.get("nu")),
                      d_S=CV._f(r.get("d")), D_S=CV._f(r.get("D")), c_S=CV._f(r.get("c")) or 0.0,
                      q_gate=CV._f(r.get("q_phi")), rho=CV._f(r.get("q_D")), h_gain=CV._f(r.get("h_gain")),
                      cos_d_dprev=CV._f(r.get("cos_d_dprev")), gate_open=CV._b(r.get("gate_open")),
                      corr_on=bool(CV._b(r.get("net_on"))), act=r.get("act") or None, test=r.get("test") or None,
                      omega=CV._f(r.get("omega")), aa_cols=CV._i(r.get("aa_cols")), aa_cond=CV._f(r.get("aa_cond")),
                      e_2=CV._f(r.get("e_2")), e_S=CV._f(r.get("e_S")), C_pass=c, source="new"))
    keep = ("variant", "rule", "stop_mode", "eps_min", "shadow", "step", "attempt_id", "t_from", "dt", "nu_n", "eps_n",
            "accepted", "reason", "npass", "n_gated", "n_corr", "q_ref_reject", "cos_ref_reject", "d_over_D_acc",
            "ustar_newton_it", "ustar_res_S", "eps0_2", "eps0_S", "efinal_2", "du_herm_S", "du_halves_S", "theta_e_n",
            "replay_identical")
    raw = [json.loads(ln) for ln in open(os.path.join(rf.p2, "attempts.jsonl"))] if os.path.exists(
        os.path.join(rf.p2, "attempts.jsonl")) else []
    for a in raw:
        row = dict(base, **{k: a.get(k) for k in keep}, source="new")
        if a.get("shadow"):
            row["C_attempt"] = pricer.price(a.get("ledger") or {}, N)["C"]
            vals = cp.get(a["attempt_id"], [])
        else:
            fs = by_step_full.get(int(a["step"]), [])
            row["C_attempt"] = pricer.price(CV._jl(fs[-1].get("ledger")) or {}, N)["C"] if fs else None
            vals = []
        if a.get("accepted") and vals and all(v[0] is not None for v in vals):
            row["C_gated"] = sum(v[0] for v in vals if v[1])
        elif not a.get("accepted"):
            row["C_gated"] = row["C_attempt"]
        A.append(row)
    for r in CV._rcsv(os.path.join(rf.p2, "shells_raw.csv")):
        SH.append(dict(base, variant=meth, step=int(r["step"]), attempt_id=r["attempt_id"], k=int(r["k"]),
                       s=int(r["s"]), E_e=CV._f(r.get("E_e")), E_d=float(r["E_d"]), E_c=float(r["E_c"]), source="new"))
    for r in CV._rcsv(os.path.join(rf.p2, "svd_raw.csv")):
        SV.append(dict(base, variant=meth, step=int(r["step"]), attempt_id=r["attempt_id"], k_reject=int(r["k_reject"]),
                       m=int(r["m"]), index=int(r["index"]), sigma=float(r["sigma"]), source="new"))
    cfg = ctx.cfg
    if cfg.has("protocols.P12.nn1_net"):
        NN1 += _nn1_rows(cfg, base, raw, P)
    return A, P, SH, SV, NN1


def _collect_cmp(ctx, pricers, SK):
    """P11 comparator runs (wp_cmp rows under work/p11/out/cmp) -> runs rows, priced by wp_report.price_run with the
    comparator's own solve family (per-solve k when N#####_solves_k passed its check)"""
    cfg = ctx.cfg
    if not cfg.has("protocols.P11.tasks"):
        return []
    from .pricing import Pricer
    out = []
    root = os.path.join(ctx.camp, "work", "p11", "out", "cmp")
    for t in cfg.get_list("protocols.P11.tasks"):
        d = os.path.join(root, "%s__%s" % (t["scheme"], t["variant"]), t["case"])
        if not os.path.isdir(d):
            continue
        pricer = pricers.get(t["case"]) or pricers.setdefault(t["case"], Pricer(cfg, t["case"]))
        for f in sorted(glob.glob(os.path.join(d, "N[0-9][0-9][0-9][0-9][0-9].json"))):
            rw = CV._rjson(f, {}) or {}
            N = int(rw.get("N") or os.path.basename(f)[1:6])
            chk = ((CV._rjson(os.path.join(d, "N%05d_wp.json" % N), {}) or {}).get("solves_check") or {})
            sol = SK.read(d, "N%05d_solves_k" % N) if chk.get("ok") else None
            if t["scheme"] in ("rk3", "rk4"):
                other, miss, _nn, _ex = pricer.WR.price_other(rw.get("ledger"), pricer.pr)
                C = other if not miss else None
            else:
                C = pricer.price(rw.get("ledger") or {}, N, solves=sol, method=t["scheme"], variant=t["variant"])["C"]
            ids = _ids(ctx, t["case"])
            out.append(dict(ids, run_id="p11/%s_%s_%s_N%05d" % (t["scheme"], t["variant"], t["case"], N),
                            variant="%s %s" % (t["scheme"].upper(), t["variant"]), method=t["scheme"], start=t["variant"],
                            N=N, dt=CV._f(rw.get("dt")), dt_over_h_rk3=CV._f(rw.get("dt_over_h_rk3")),
                            completed=bool(rw.get("completed")), status=rw.get("status"), n_steps=CV._i(rw.get("steps")),
                            n_rejected=CV._i(rw.get("halvings")), C_total=C,
                            eps_T_scheme=CV._f(rw.get("err_T_scheme_norm")), eps_T_rel=CV._f(rw.get("err_T_rel_l2")),
                            code_commit=rw.get("code_commit"), price_table=pricer.paths.get("main_json"),
                            job_id=rw.get("job"), source="new"))
    return out


def _nn1_rows(cfg, base, raw, P):
    pv, nv = cfg.get("protocols.P12.pred_variant"), cfg.get("protocols.P12.nn1_variant")
    bands = [float(x) for x in cfg.get_list("protocols.P12.bands")]
    by = {}
    for a in raw:
        if a.get("shadow") and a["variant"] in (pv, nv):
            by.setdefault(int(a["step"]), {})[a["variant"]] = a
    pp = {}
    for p in P:
        pp.setdefault(p["attempt_id"], []).append(p)
    out = []
    for step, d in sorted(by.items()):
        if pv not in d or nv not in d:
            continue
        r = dict(base, variant=nv, step=step, acoustic_cfl=d[nv].get("acoustic_cfl"), source="new")
        for lab, a in (("pred", d[pv]), ("nn1", d[nv])):
            ps = sorted(pp.get(a["attempt_id"], []), key=lambda x: x["k"])
            r["eps0_%s" % lab] = a.get("eps0_2")
            r["it_%s" % lab] = a.get("npass")
            r["accepted_%s" % lab] = bool(a.get("accepted"))
            en = a.get("eps_n") or 1.0
            x = [p["d_S"] / en for p in ps if p["d_S"] is not None]
            names = ("ge1e6", "1e4_1e6", "1e2_1e4", "1_1e2")
            for j, nm in enumerate(names):
                lo = bands[j]
                hi = bands[j - 1] if j > 0 else float("inf")
                r["band_%s_%s" % (lab, nm)] = sum(1 for v in x if lo <= v < hi)
            if lab == "nn1":
                r["q1"] = ps[1]["rho"] if len(ps) > 1 else None
        out.append(r)
    return out


def assemble(ctx):
    """parts/<stage>/<table>.csv -> <campaign>/<table>.csv (order: the configured stage order; exact duplicate rows
    dropped)"""
    cfg = ctx.cfg
    st = "assemble"
    ctx.prov.stage_start(cfg, st)
    pdir = os.path.join(ctx.camp, "parts")
    order = cfg.get_list("assemble.stage_order")
    for t in SC.TABLES:
        rows, seen, hdr = [], set(), None
        for stg in order:
            p = os.path.join(pdir, stg, t + ".csv")
            if not os.path.exists(p):
                continue
            h, rs = SC.read(p)
            if hdr is None:
                hdr = h
            elif h != hdr:
                raise Refused("assemble %s: header of %s differs" % (t, p))
            for r in rs:
                k = tuple(r)
                if k not in seen:
                    seen.add(k)
                    rows.append(r)
        if hdr is None:
            continue
        if ctx.dry:
            ctx.say("[dry] assemble %s: %d rows" % (t, len(rows)))
            continue
        out = os.path.join(ctx.camp, t + ".csv")
        with open(out + ".tmp", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(hdr)
            w.writerows(rows)
        os.replace(out + ".tmp", out)
        ctx.prov.log("assemble: %s.csv %d rows" % (t, len(rows)), st)
    return 0


def validate(ctx):
    from . import validate as VD
    ctx.prov.stage_start(ctx.cfg, "validate")
    if ctx.dry:
        return 0
    rep = VD.write(ctx.cfg, ctx.camp, ctx.fields())
    ctx.prov.log("validate: %s (validate.txt)" % ("PASS" if rep.ok() else "FAIL"), "validate")
    return 0 if rep.ok() else 1
