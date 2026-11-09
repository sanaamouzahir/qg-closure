"""shc.py -- the constant-density strong heater SHC_64, low q, as a third lean job (Sanaa 8 Nov: "for the low q cases,
let's also add the strong heater (with exactly the same changes and fixes we did for the currently running strong
heater), but with the constant density version"; decisions ../LOG.md).

SHC_64 = the parent H1 strong heater VERBATIM (lean_two_jobs/code/ljc.py: shc_case = deepcopy of case_Q10_64.json;
rho 1, u 0, p = 0.6 (1e-3 + 0.999 (1/2)(1 - tanh(128 (r - 0.08)))), heater Q, kappa 0.216 T^3, mu 1e-6, gamma 5/3,
R 0.6, 64^3 periodic).  Everything else is SHV_64's code path: ljc setup (u(0), t0 0, h_RK3 = 0.9 x 2.51 / |lambda_max|,
window T_PHYS / h_RK3, the TRIMMED rung table, heater buffer check, STOP on a non-finite / non-positive start), ltj.py
(NEVER edited, wrapped in-process): smooth wave-speed flux (sfc, d = 0.1 x mean sound speed at the window start, frozen),
smooth positivity sigma 0.5 in every process, install_flux_verified, the 48 h_RK3 warm-up, the RK3 reference triple
h/4, h/8, h/2 with checkpoints (build_reference_ckpt), record-only pre-science checks, the per-step probe + finiteness
guard, the memory-admission scheduler (ltj_sched.py), the stamped tree first on sys.path, tries counted on rc markers;
g1s.py (imported, never edited): the Monitor.dump fix (first observed state non-finite) and the g10s preset check.

In-process patches (recorded in ../LOG.md D1; applied at import, in EVERY process of this job):
  P1 ltj.JOBS['3'] = SHC_64 only, arms g10 + g10s (plain), new case (ljc setup), identity on the parent H1_64.
  P2 foc.ARMS['lowq'] += 'g10s_plain': the comparator searches (foc.cmp arm_rows) and foc_report target the error
     levels of BOTH arms (hfa ark3: --arm-prefix g10_,g10s_ matches both arm ids by prefix).
  P3 ltj.Monitor.dump -> g1s's fixed dump (import of g1s.py).
  P4 foc_report.ARM_LABEL gains the g10s label (report only).
Commands (LTJ_JOB must be 3 in every jax process):
  python -B shc.py config --py PY --out OUT --work W --stock-work WH --code-root D --price-root P --case-root CR --write F
  <jax py> -B shc.py ident|setup|prices|ref|ark3|cmp ...      ltj.main, unchanged
  <jax py> -B shc.py arms --out O --work W --case SHC_64 --arm g10_plain|g10s_plain --rungs auto --window-h auto
  <jax py> -B shc.py fluxcheck --root R                       (CPU dry run) smooth flux + spos on the REAL f of SHC_64
  python -B shc.py drywindow --case-root CR --window W --rungs a,b   (dry run only, SHC_DRY=1) a tiny window, recorded
  python -B shc.py report --out OUT --price-root P --work W [--sched-state S] [--final]   (no jax) ltj report + both arms
  python -B shc.py checktable --dry-root R --out O --case-root CR --price-root P --require D,E,G   (no jax) dry triple check
Exit 0 ok; 1 failed; 2 refused."""
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                    # the stamped tree FIRST (lean D10), before any import
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "lean_two_jobs", "code"), os.path.join(S5, "g10_stop_fix", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import g1s as G1  # noqa: E402  (imports ltj: sfc -> foc -> lowq -> hfa ... no jax; installs the Monitor.dump fix)

L = G1.L
S, F, H = L.S, L.F, L.H
CAMP = H.CAMPAIGN
JOB = "3"
CASE = "SHC_64"
PARENT_IDENT = "H1_64"
ARMS = {"g10": "g10_plain", "g10s": "g10s_plain"}                # task key -> hfa arm (plain Picard both, no net)
COMPS = L.COMPS                                                  # rk3, rk4, ark3, ark4 (cold)
NORMS = ("rel_l2", "scheme")
ARK3_PREFIX = "g10_,g10s_"                                       # hfa ark3 --arm-prefix: both arms' row ids
DECLARED_MIB = {k: L.DECLARED_MIB[k] for k in ("ident", "ref", "arms_plain", "cmp_rk3", "cmp_rk4", "cmp_ark3",
                                                "cmp_ark4", "setup", "prices")}
DRY_ENV = "SHC_DRY"
PATCHES = []


class Refused(Exception):
    pass


def say(msg):
    print("[shc %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ------------------------------------------------------------------------------------------------ in-process patches
def _patch():
    if JOB not in L.JOBS:                                         # P1
        L.JOBS[JOB] = dict(cases=(CASE,), arms=tuple(ARMS), new=True, ident={CASE: PARENT_IDENT},
                           words="low q: strong heater with CONSTANT density (the H1 parent verbatim), plain Picard g10 "
                                 "and g10s")
        PATCHES.append("ltj.JOBS['3'] registered (cases %s, arms %s, new, ident %s)" % ((CASE,), tuple(ARMS),
                                                                                         {CASE: PARENT_IDENT}))
    lq = tuple(F.ARMS["lowq"])                                    # P2
    if ARMS["g10s"] not in lq:
        F.ARMS["lowq"] = lq + (ARMS["g10s"],)
        PATCHES.append("foc.ARMS['lowq'] %s -> %s" % (lq, F.ARMS["lowq"]))
    if getattr(L.Monitor.dump, "_g1s", None):                     # P3 (installed by the import of g1s)
        PATCHES.append("ltj.Monitor.dump = g1s._dump_fixed")


_patch()


def check_patches():
    """(ok, words): the three number-path patches are active in this process"""
    ok = (JOB in L.JOBS and L.JOBS[JOB]["cases"] == (CASE,) and ARMS["g10"] in F.ARMS["lowq"]
          and ARMS["g10s"] in F.ARMS["lowq"] and getattr(L.Monitor.dump, "_g1s", None) is True)
    return ok, list(PATCHES)


def check_arm(arm):
    """both arms are plain Picard (no net); g10s = rhem3 preset g10s with the unified stop (g1s.check_arm); g10 = the
    production preset g10 (hfa.ARMS['g10_plain'], untouched)"""
    if arm == ARMS["g10s"]:
        return G1.check_arm(arm)
    if arm != ARMS["g10"]:
        raise Refused("arm %r: this job runs %s only" % (arm, sorted(ARMS.values())))
    spec = H.ARMS.get(arm)
    if not spec or (spec.get("opts") or {}).get("preset") != "g10" or spec.get("net") or spec.get("substep_net") != "off":
        raise Refused("hfa.ARMS[%r] is not plain Picard with preset g10 (%s)" % (arm, spec))
    from integrators.scheme import rhem3 as R3
    sw = R3.preset_switches("g10")
    if sw.get("stop_unified") == "on":
        raise Refused("rhem3 preset g10 carries the unified stop (it must be the production g10): %s" % sw)
    return spec


def _need_job():
    if os.environ.get("LTJ_JOB") != JOB:
        raise Refused("LTJ_JOB must be %s in this job (got %r)" % (JOB, os.environ.get("LTJ_JOB")))


# ------------------------------------------------------------------------------------------------ config (no jax)
def task_config(a):
    """ident (parent H1_64, record only) | setup -> prices (exclusive) | setup -> ref (gate) -> arms g10, arms g10s (arms)
    -> cmp rk3 / rk4 / ark3 / ark4 (both norms; deps: ref rc 0 + BOTH arms finished, any rc)"""
    py, me = a.py, os.path.abspath(__file__)
    Lc = lambda *x: [py, "-B", me] + [str(y) for y in x]                     # noqa: E731
    base = ["--out", a.out, "--work", a.work]
    wc = "shared GPU (SHC job: up to %d processes on one L40S, admitted by measured memory)" % a.max_procs
    env = {"FOC_WALL_CONDITION": wc, "LTJ_JOB": JOB}
    if a.case_root:
        env["LTJ_CASE_ROOT"] = a.case_root
    T = []

    def add(tid, typ, deps, cmds, exclusive=False, **kw):
        T.append(dict(id=tid, type=typ, deps=list(deps), cmds=cmds, env=dict(env), cwd=a.code_root,
                      exclusive=bool(exclusive), log=os.path.join(a.out, "log", "task_%s.log" % tid.replace(":", "_")),
                      **kw))
    add("ident:%s" % PARENT_IDENT, "ident", [], [Lc("ident", "--out", a.out, "--case", PARENT_IDENT)])   # record only
    add("setup:%s" % CASE, "setup", [], [Lc("setup", "--case", CASE)])
    add("prices:%s" % CASE, "prices", ["setup:%s" % CASE], [Lc("prices", "--case", CASE, "--price-root", a.price_root)],
        exclusive=True)
    add("ref:%s" % CASE, "ref", ["setup:%s" % CASE], [Lc("ref", *base, "--case", CASE, "--stock-work", a.stock_work)],
        gate=True)
    for k, arm in ARMS.items():
        add("arms:%s:%s" % (CASE, k), "arms_plain", ["ref:%s" % CASE],
            [Lc("arms", *base, "--case", CASE, "--arm", arm, "--rungs", "auto", "--window-h", "auto")], arms=True)
    deps = ["ref:%s" % CASE] + ["~arms:%s:%s" % (CASE, k) for k in ARMS]
    for s in COMPS:
        if s == "ark3":
            cmds = [Lc("ark3", *base, "--case", CASE, "--allow-ark3", "--window-h", "auto", "--norm", n,
                       "--ark3-variant", "cold", "--arm-prefix", ARK3_PREFIX) for n in NORMS]
        else:
            cmds = [Lc("cmp", *base, "--case", CASE, "--scheme", s, "--variant", "cold", "--norm", n) for n in NORMS]
        add("cmp:%s:%s" % (CASE, s), "cmp_%s" % s, deps, cmds)
    return dict(budget=a.budget, margin_mib=a.margin_mib, max_procs=a.max_procs, poll_s=5, settle_s=20, max_tries=2,
                declared_mib=dict(DECLARED_MIB), tasks=T, job="shc", words=L.JOBS[JOB]["words"], patches=list(PATCHES))


def config(a):
    check_arm(ARMS["g10s"])
    check_arm(ARMS["g10"])
    cfg = task_config(a)
    s = json.dumps(cfg, indent=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.write)), exist_ok=True)
    with open(a.write, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(s)
    say("config: %d tasks (%s) -> %s; patches %s" % (len(cfg["tasks"]), cfg["words"], a.write, PATCHES))
    return 0


# ------------------------------------------------------------------------------------------------ fluxcheck (CPU dry run)
def fluxcheck(a):
    """CPU dry run: the REAL JAX-Fluids f of SHC_64 at u(0) (ctx16 heater context, as ljc setup builds it), then
    ltj.install_x(verify=True) exactly as the ref process calls it: smooth flux (install_flux_verified, d by sfc's
    rule at u(0)) + spos sigma 0.5 + the per-step probe.  Prints and writes: changes of f, J f, hvp; f finite; the probe
    at u(0) (finite u, finite f, min rho, min p, faces theta < 1, flux-limiter sum)."""
    import ljc
    jax = ljc._jax()
    import jax.numpy as jnp
    import numpy as np
    parent, num, _src = ljc.load_src(CASE)
    d = ljc.setup_dir(a.root, CASE)
    ljc.write_setup_files(d, ljc.shc_case(parent), num)
    cx = ljc._make_ctx(CASE, d, ljc.SRC[CASE]["family"], "fluxcheck (CPU dry run)", heater=True)
    chk = ljc.check_start(cx.S.u, CASE + " u(0)")
    cs = ljc._case(CASE, cx, np.asarray(cx.S.u), float(cx.S.t), ljc.stock_dir(a.root, CASE),
                   dict(window=1, rungs=[1, 1], words="fluxcheck (CPU dry run)"))
    g = float(cx.gas[0])
    dsoft = S.SOFT_D * S.mean_sound_speed(np.asarray(cs.u0), g, np)
    f0 = np.asarray(cs.prob._f(cs.u0))
    info = L.install_x(cs, jax, jnp, dsoft, cs.u0, verify=True)
    f1 = np.asarray(cs.prob._f(cs.u0))
    pr = [float(x) for x in cs.ltj_probe(cs.u0)]
    out = dict(case=CASE, at="u(0)", d=dsoft, d_repr=repr(dsoft), install=info, start=chk,
               f_finite_stock=bool(np.all(np.isfinite(f0))), f_finite_smooth=bool(np.all(np.isfinite(f1))),
               probe_at_u0=dict(zip(L.PROBE_COLS[1:], pr)), sigma=L.SIGMA, spos=getattr(cs, "spos", None),
               h_rk3=float(cs.h), heater=True)
    H.wjson(os.path.join(a.root, "fluxcheck_%s.json" % CASE), out)
    say("fluxcheck %s: patch %s (rel change of f %.3g, J f %.3g, hvp along f %s; along u %s); f finite stock %s / smooth "
        "%s; probe at u(0): %s" % (CASE, info.get("label"), info["rel_change_of_f"], info["rel_change_of_jv"],
                                   info["rel_change_of_hvp"], info["rel_change_of_hvp_along_u"], out["f_finite_stock"],
                                   out["f_finite_smooth"], out["probe_at_u0"]))
    return 0 if (out["f_finite_smooth"] and pr[0] == 1.0 and pr[1] == 1.0) else 1


# ------------------------------------------------------------------------------------------------ drywindow (dry run only)
def drywindow(a):
    """DRY RUN ONLY (SHC_DRY=1, a case root with a 'dry' path component): the complete (real, non-dry) setup record of
    SHC_64 is given a tiny window and rungs so the REAL ref / arms / comparator entry points run on CPU in minutes.  The
    original window, rungs, rung table and window rule are kept under dry_override (recorded); nothing else changes
    (start state, h_RK3, acfl rate, heater check, IC numbers stay the setup's)."""
    import ljc
    if os.environ.get(DRY_ENV) != "1":
        raise Refused("drywindow is a dry-run step (%s=1)" % DRY_ENV)
    root = os.path.abspath(a.case_root)
    if "dry" not in root.replace("\\", "/").split("/"):
        raise Refused("drywindow: the case root %s has no 'dry' path component (never a real run folder)" % root)
    rec = ljc.load_record(root, CASE)
    if not (rec and rec.get("complete") is True):
        raise Refused("drywindow: no complete setup record under %s" % root)
    W = int(a.window)
    rg = sorted({int(x) for x in str(a.rungs).split(",")}, reverse=True)
    if min(rg) < 3:
        raise Refused("drywindow: hfa refuses a rung below 3 steps (%s)" % rg)
    if "dry_override" not in rec:
        rec["dry_override"] = dict(window=rec["window"], rungs=rec["rungs"], rung_table=rec["rung_table"],
                                   window_rule=rec["window_rule"], utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                   note="DRY RUN ONLY (shc.py drywindow): window and rungs shrunk so the real entry points "
                                        "run on CPU; the original values are kept here")
    h = float(rec["h_rk3"])
    T = W * h
    rows = []
    for N in rg:
        dt = T / N
        rcv, rcp = ljc.heat_number(dt, rec["kappa_max_cv_start"], rec["dx"])
        rows.append(dict(N=N, dt=dt, dt_over_h_rk3=W / float(N), acoustic_cfl=ljc.acfl(rec["acfl_per_dt"], dt),
                         heat_r_cv=rcv, heat_r_cp=rcp))
    rec.update(window=W, rungs=rg, rung_table=rows,
               window_rule=dict(rec["dry_override"]["window_rule"], W=W, T_window=T, ref_steps=4 * W, dry_window=True))
    ljc.wjson(ljc.record_path(root, CASE), rec)
    say("drywindow %s: window %d h_RK3 (was %s), rungs %s (dt/h %s, acfl %s); original kept under dry_override" % (
        CASE, W, rec["dry_override"]["window"], rg, [round(r["dt_over_h_rk3"], 3) for r in rows],
        ["%.3g" % r["acoustic_cfl"] for r in rows]))
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def _ap(argv, spec):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    for k, kw in spec:
        ap.add_argument("--" + k, **kw)
    return ap.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else None
    try:
        if cmd == "config":
            a = _ap(argv, [("py", dict(required=True)), ("out", dict(required=True)), ("work", dict(required=True)),
                           ("stock-work", dict(required=True)), ("code-root", dict(required=True)),
                           ("price-root", dict(required=True)), ("case-root", dict(default=None)),
                           ("write", dict(required=True)), ("budget", dict(type=float, default=0.92)),
                           ("margin-mib", dict(type=int, default=2048)), ("max-procs", dict(type=int, default=8))])
            return config(a)
        if cmd == "drywindow":
            return drywindow(_ap(argv, [("case-root", dict(required=True)), ("window", dict(required=True)),
                                        ("rungs", dict(required=True))]))
        if cmd == "checktable":
            import shc_check as SC
            return SC.main(argv[1:])
        if cmd == "report":
            _need_job()
            import foc_report as FR                      # P4 (report only): the g10s arm's label in foc's tables
            FR.ARM_LABEL.setdefault(ARMS["g10s"], "plain Picard, g10s (unified stop)")
            FR.ARM_LABEL.setdefault(ARMS["g10"], "plain Picard")
            rc = L.main(argv)
            import shc_report as SR
            a = _ap(argv, [("out", dict(required=True)), ("price-root", dict(required=True)), ("work", dict(required=True)),
                           ("sched-state", dict(default=None)), ("final", dict(action="store_true"))])
            rc2 = SR.write(a.out, a.price_root, a.work)
            say("report: ltj report rc %s, both-arms table rc %s" % (rc, rc2))
            return 1 if (rc or rc2) else 0
        _need_job()
        if cmd == "fluxcheck":
            G1.atexit_tree()
            if not os.environ.get(L.CASE_ROOT_ENV):
                raise Refused("fluxcheck needs %s (any folder; the record need not exist)" % L.CASE_ROOT_ENV)
            L.wire(JOB)
            return fluxcheck(_ap(argv, [("root", dict(required=True))]))
        if cmd == "arms":
            arm, c = L._opt(argv, "--arm"), L._opt(argv, "--case")
            if c != CASE:
                raise Refused("arms: case %r (this job: %s only)" % (c, CASE))
            check_arm(arm)
            ok, pw = check_patches()
            if not ok:
                raise Refused("arms: the in-process patches are not active (%s)" % pw)
            say("arms %s %s: patches %s" % (c, arm, pw))
            return L.main(argv)
        if cmd in ("ident", "setup", "prices", "ref", "ark3", "cmp"):
            c = L._opt(argv, "--case")
            if cmd == "ident" and c != PARENT_IDENT:
                raise Refused("ident: %r (this job: the parent %s)" % (c, PARENT_IDENT))
            if cmd != "ident" and c != CASE:
                raise Refused("%s: case %r (this job: %s only)" % (cmd, c, CASE))
            if cmd == "ark3" and L._opt(argv, "--arm-prefix") != ARK3_PREFIX:
                raise Refused("ark3: --arm-prefix must be %r (both arms' rows)" % ARK3_PREFIX)
            return L.main(argv)
        raise Refused("unknown command %r" % cmd)
    except (Refused, G1.Refused, L.Refused, S.Refused, F.Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
