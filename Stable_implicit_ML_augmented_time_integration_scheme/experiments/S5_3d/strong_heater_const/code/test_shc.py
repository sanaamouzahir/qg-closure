"""test_shc.py -- laptop tests of the SHC job (real shc / ltj / g1s / ljc / foc / hfa modules; numpy toys only, no jax, no
simulation).  S5_EXPERIMENTS defaults to the laptop main tree.
    python -B test_shc.py        -> ALL OK (exit 0) or the failures (exit 1)"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
_MAIN = os.path.join("C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure",
                     "Stable_implicit_ML_augmented_time_integration_scheme")
os.environ.setdefault("S5_EXPERIMENTS", os.path.join(_MAIN, "experiments"))
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", os.environ["S5_EXPERIMENTS"])
sys.dont_write_bytecode = True
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_before = set(sys.modules)
import shc as SH  # noqa: E402
import ljc  # noqa: E402
import ltj_sched as LS  # noqa: E402
import shc_report as SR  # noqa: E402
import shc_check as SC  # noqa: E402
L, F, H, G1 = SH.L, SH.F, SH.H, SH.G1
BASE = "36da3db4"                                       # the branch point: ljc.py before the SHC generalisation
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def old_ljc():
    rel = "experiments/S5_3d/lean_two_jobs/code/ljc.py"
    src = subprocess.run(["git", "-C", SI, "show", "%s:./%s" % (BASE, rel)], capture_output=True, check=True).stdout
    m = types.ModuleType("ljc_old")
    m.__file__ = os.path.join(SI, rel.replace("/", os.sep))
    exec(compile(src.decode("utf-8"), "ljc_old", "exec"), m.__dict__)
    return m


def cfg_args(td):
    return types.SimpleNamespace(py="PY", out=os.path.join(td, "out"), work=os.path.join(td, "w"),
                                 stock_work=os.path.join(td, "sw"), code_root=os.path.join(td, "tree"),
                                 price_root=os.path.join(td, "pr"), case_root=os.path.join(td, "cases"),
                                 budget=0.92, margin_mib=2048, max_procs=8, write=os.path.join(td, "cfg.json"))


def t_config():
    check("import shc: no jax", "jax" not in sys.modules)
    with tempfile.TemporaryDirectory() as td:
        a = cfg_args(td)
        check("config rc 0 (both arm checks pass: g10 production preset, g10s unified stop)", SH.config(a) == 0)
        c = json.load(open(a.write))
        T = {t["id"]: t for t in c["tasks"]}
        want = ["ident:H1_64", "setup:SHC_64", "prices:SHC_64", "ref:SHC_64", "arms:SHC_64:g10", "arms:SHC_64:g10s",
                "cmp:SHC_64:rk3", "cmp:SHC_64:rk4", "cmp:SHC_64:ark3", "cmp:SHC_64:ark4"]
        check("tasks %s" % list(T), list(T) == want)
        check("LTJ_JOB 3 + LTJ_CASE_ROOT in every task env", all(t["env"]["LTJ_JOB"] == "3" and t["env"]["LTJ_CASE_ROOT"]
                                                                == a.case_root for t in c["tasks"]))
        me = os.path.abspath(SH.__file__)
        check("every command is shc.py (the in-process patches in every process)", all(
            cmd[:3] == ["PY", "-B", me] for t in c["tasks"] for cmd in t["cmds"]))
        check("ident: parent H1_64, no dependents", T["ident:H1_64"]["cmds"][0][3:] == ["ident", "--out", a.out, "--case", "H1_64"]
              and not any("ident:H1_64" in d for t in c["tasks"] for d in t["deps"]))
        check("prices exclusive after setup", T["prices:SHC_64"]["exclusive"] and T["prices:SHC_64"]["deps"] == ["setup:SHC_64"])
        check("ref gate after setup, stock-work passed", T["ref:SHC_64"].get("gate") and T["ref:SHC_64"]["deps"] == ["setup:SHC_64"]
              and "--stock-work" in T["ref:SHC_64"]["cmds"][0])
        for k, arm in (("g10", "g10_plain"), ("g10s", "g10s_plain")):
            t = T["arms:SHC_64:%s" % k]
            cm = t["cmds"][0]
            check("arms %s: --arm %s, rungs/window auto, deps ref, arms flag, type arms_plain" % (k, arm),
                  cm[cm.index("--arm") + 1] == arm and cm[cm.index("--rungs") + 1] == "auto"
                  and cm[cm.index("--window-h") + 1] == "auto" and t["deps"] == ["ref:SHC_64"] and t.get("arms") is True
                  and t["type"] == "arms_plain")
        for s in ("rk3", "rk4", "ark3", "ark4"):
            t = T["cmp:SHC_64:%s" % s]
            norms = [cm[cm.index("--norm") + 1] for cm in t["cmds"]]
            check("cmp %s: deps ref + BOTH arms finished ('~'), both norms %s" % (s, norms),
                  t["deps"] == ["ref:SHC_64", "~arms:SHC_64:g10", "~arms:SHC_64:g10s"] and norms == ["rel_l2", "scheme"])
            if s == "ark3":
                check("ark3: --arm-prefix g10_,g10s_ and cold, window auto", all(
                    cm[cm.index("--arm-prefix") + 1] == "g10_,g10s_" and cm[cm.index("--ark3-variant") + 1] == "cold"
                    and cm[cm.index("--window-h") + 1] == "auto" for cm in t["cmds"]))
            else:
                check("cmp %s: --scheme %s --variant cold" % (s, s), all(
                    cm[cm.index("--scheme") + 1] == s and cm[cm.index("--variant") + 1] == "cold" for cm in t["cmds"]))
        env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        check("preflight (ltj_sched.check_config) on an L40S card: no refusal %s" % LS.check_config(c, 46068, env=env),
              LS.check_config(c, 46068, env=env) == [])
        c2 = dict(c, budget=0.95)
        check("preflight refuses budget 0.95", any("budget" in b for b in LS.check_config(c2, 46068, env=env)))


def t_patches():
    ok, pw = SH.check_patches()
    check("patches active: %s" % pw, ok and len(pw) == 3)
    check("ltj.JOBS['3']: SHC_64, new, ident H1_64", L.JOBS["3"]["cases"] == ("SHC_64",) and L.JOBS["3"]["new"]
          and L.JOBS["3"]["ident"] == {"SHC_64": "H1_64"} and set(L.JOBS) >= {"1", "2", "3"})
    check("ltj.JOBS 1 / 2 untouched", L.JOBS["1"]["cases"] == ("SHV_64", "TGC_64") and L.JOBS["2"]["cases"] == ("KHr_64", "TGVL_64"))
    check("foc.ARMS lowq = g10_plain + g10s_plain; highq untouched", F.ARMS["lowq"] == ("g10_plain", "g10s_plain")
          and F.ARMS["highq"][0] == "g10_plain" and "g10s_plain" not in F.ARMS["highq"])
    SH._patch()
    check("patches idempotent (a second _patch adds nothing)", F.ARMS["lowq"] == ("g10_plain", "g10s_plain"))
    src = open(H.__file__, encoding="utf-8").read()
    check("hfa ark3 prefix rule: any(arm_id.startswith(x) for x in arm_prefix.split(','))",
          'str(r_.get("arm_id", "")).startswith(x)' in src and 'a.arm_prefix.split(",")' in src)
    pref = SH.ARK3_PREFIX.split(",")
    m = lambda aid: any(aid.startswith(x) for x in pref)          # noqa: E731
    check("prefix matches both arms' row ids (window suffix too), not other families (nn2_halves, bn_B)",
          m("g10_plain__T3393") and m("g10s_plain__T3393") and m("g10_plain") and not m("nn2_halves") and not m("bn_B"))
    # foc.arm_rows with both arms on a synthetic OUT
    with tempfile.TemporaryDirectory() as td:
        saved = {k: dict(getattr(F, k)) for k in ("ALL", "PART_OF")}
        try:
            F.ALL["SHC_64"] = dict(window=8, rungs=(4, 3), words="x")
            F.PART_OF["SHC_64"] = "lowq"
            for arm in ("g10_plain", "g10s_plain", "g10_net"):
                aid = F.aid_of(arm, "SHC_64")
                p = H.run_path(td, aid, "SHC_64", 4)
                H.wjson(p, dict(arm_id=aid, case="SHC_64", N=4, window_h_rk3=8, completed=True))
            got = sorted(r["arm_id"] for r in F.arm_rows(td, "SHC_64"))
            check("foc.arm_rows (the comparators' error levels): both arms %s" % got,
                  got == ["g10_plain__T8", "g10s_plain__T8"])
        finally:
            for k, v in saved.items():
                getattr(F, k).clear()
                getattr(F, k).update(v)
    # Monitor.dump fix
    import numpy as np
    check("Monitor.dump = g1s's fix", getattr(L.Monitor.dump, "_g1s", None) is True)
    with tempfile.TemporaryDirectory() as td:
        M = L.Monitor(lambda u: np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]), np, "t", dump_dir=td)
        try:
            M.observe(0.0, np.zeros(3))
            check("first state non-finite -> GuardAbort", False)
        except L.GuardAbort:
            dm = M.fired["dumps"]
            check("first state non-finite: GuardAbort, last clean recorded as not saved, first bad dumped (no TypeError)",
                  dm["last_clean"]["saved"] is False and dm["first_bad"]["saved"] is True and M.last is None)
    # refusals
    os.environ.pop("LTJ_JOB", None)
    check("arms refused without LTJ_JOB 3", SH.main(["arms", "--case", "SHC_64", "--arm", "g10_plain"]) == 2)
    os.environ["LTJ_JOB"] = "1"
    check("arms refused with LTJ_JOB 1", SH.main(["arms", "--case", "SHC_64", "--arm", "g10_plain"]) == 2)
    os.environ["LTJ_JOB"] = "3"
    check("arms refused for another case", SH.main(["arms", "--case", "SHV_64", "--arm", "g10_plain"]) == 2)
    check("arms refused for a net / tight arm", SH.main(["arms", "--case", "SHC_64", "--arm", "g10_net"]) == 2 and
          SH.main(["arms", "--case", "SHC_64", "--arm", "g10s_tight12_plain"]) == 2)
    check("ark3 refused without the both-arms prefix", SH.main(["ark3", "--case", "SHC_64", "--arm-prefix", "g10_"]) == 2)
    check("cmp refused for another case", SH.main(["cmp", "--case", "TGC_64"]) == 2)
    check("ident refused for another parent", SH.main(["ident", "--case", "TGVL_64"]) == 2)
    os.environ.pop("LTJ_JOB", None)
    # resolve_auto on the registry entry ljc.register writes
    saved = {k: dict(getattr(F, k)) for k in ("ALL",)}
    try:
        F.ALL["SHC_64"] = dict(window=3393, rungs=(212, 4), words="x")
        r = L.resolve_auto(["arms", "--case", "SHC_64", "--rungs", "auto", "--window-h", "auto"])
        check("ltj.resolve_auto: rungs / window from the registry %s" % r[-4:], r[-4:] == ["--rungs", "212,4", "--window-h", "3393"])
    finally:
        F.ALL.clear()
        F.ALL.update(saved["ALL"])


def t_wire_subprocess():
    """ltj.wire('3') + scope in a fresh process (it empties the registries): accepted, SHC wired from a complete record"""
    with tempfile.TemporaryDirectory() as td:
        rec = dict(label="SHC_64", complete=True, window=8, rungs=[4, 3], words="shc", h_rk3=1e-5,
                   rules=dict(rungs=ljc.RUNG_WORDS))
        ljc.wjson(ljc.record_path(td, "SHC_64"), rec)
        code = ("import sys, os; sys.path.insert(0, %r); import shc as SH; SH.L.wire('3'); F = SH.F; "
                "print('WIRED', sorted(F.ALL), F.ALL['SHC_64']['rungs'], F.win_of('SHC_64'), F.PART_OF['SHC_64'], "
                "SH.L.STATE['job'], 'jax' in sys.modules)" % HERE)
        env = dict(os.environ, LTJ_CASE_ROOT=td, LTJ_JOB="3")
        p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, cwd=HERE)
        line = [x for x in p.stdout.splitlines() if x.startswith("WIRED")]
        check("ltj.wire('3') accepted; scope = SHC_64 only, rungs/window from the record, lowq, no jax: %s %s" % (
            line, p.stderr[-300:] if p.returncode else ""),
            p.returncode == 0 and line and line[0] == "WIRED ['SHC_64'] (4, 3) 8 lowq 3 False")


def diff_paths(a, b, path=()):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff_paths(a.get(k, "<missing>"), b.get(k, "<missing>"), path + (k,))
        return out
    return [] if a == b else [path]


def t_ljc():
    import numpy as np
    check("ljc LABELS + HEATERS", ljc.LABELS == ("SHV_64", "TGC_64", "SHC_64") and ljc.HEATERS == ("SHV_64", "SHC_64"))
    parent, num, src = ljc.load_src("SHC_64")
    sc = ljc.shc_case(parent)
    check("shc_case == the parent verbatim (a deep copy)", sc == parent and sc is not parent and diff_paths(parent, sc) == []
          and sc["initial_condition"] is not parent["initial_condition"])
    check("SRC SHC == SHV (parent, family, lam0, heater) and the same parent files", ljc.SRC["SHC_64"] == ljc.SRC["SHV_64"]
          and ljc.src_dir("SHC_64") == ljc.src_dir("SHV_64"))
    check("window T_PHYS SHC == SHV == 3393 x 1.1148977326439335e-05", ljc.T_PHYS["SHC_64"] == ljc.T_PHYS["SHV_64"]
          == 3393 * 1.1148977326439335e-05)
    ic = parent["initial_condition"]
    check("parent IC: rho 1, u v w 0, p = 0.6 (1e-3 + 0.999 (1/2)(1 - tanh((r - 0.08) 128)))", (
        float(ic["rho"]) == 1.0 if not isinstance(ic["rho"], str) else "1" in ic["rho"]) and ic["u"] == 0 and ic["v"] == 0
          and ic["w"] == 0 and "0.999" in ic["p"] and "128" in ic["p"] and "0.08" in ic["p"])
    check("parent: heater 8.36 exp(-|x-1/2|^2/0.005), kappa 0.216 T^3, mu 1e-6, gamma 5/3, R 0.6",
          "8.36" in parent["forcings"]["custom_forcing"]["p"] and "0.005" in parent["forcings"]["custom_forcing"]["p"]
          and parent["material_properties"]["transport"]["thermal_conductivity"]["value"] == "lambda T: 0.216 * T**3"
          and parent["material_properties"]["transport"]["dynamic_viscosity"]["value"] == 1e-6
          and abs(parent["material_properties"]["equation_of_state"]["specific_heat_ratio"] - 5 / 3.) < 1e-15
          and parent["material_properties"]["equation_of_state"]["specific_gas_constant"] == 0.6)
    pr = ljc.eval_ic(sc)
    u = ljc.conserved(pr)
    chk = ljc.check_start(u, "SHC")
    check("SHC IC: check_start passes (rho %.3g, p %.3g..%.3g)" % (chk["rho_min"], chk["p_min"], chk["p_max"]),
          chk["rho_min"] == 1.0 == chk["rho_max"] and chk["p_min"] > 0)
    h = 1.1e-5
    n = ljc.ic_numbers(u, 0.216, h)
    check("IC numbers: background p 6e-4, T 1e-3 (corner); core p ~0.6, T ~1 (%s, %s)" % (n["background"], n["core"]),
          abs(n["background"]["p"] - 6e-4) < 1e-15 and abs(n["background"]["T"] - 1e-3) < 1e-15
          and abs(n["core"]["p"] - 0.6) < 1e-3 and abs(n["core"]["T"] - 1.0) < 2e-3)
    cmin, cmax = (5 / 3. * 6e-4) ** 0.5, (5 / 3. * n["p"]["max"]) ** 0.5
    check("IC numbers: c = sqrt(gamma p / rho) min %.4g max %.4g" % (n["sound_speed"]["min"], n["sound_speed"]["max"]),
          abs(n["sound_speed"]["min"] - cmin) < 1e-14 and abs(n["sound_speed"]["max"] - cmax) < 1e-14)
    check("IC numbers: kappa 0.216 T^3 and diffusivity kappa / (rho c_v), c_v = 0.9",
          abs(n["kappa"]["min"] - 0.216e-9) < 1e-20 and abs(n["thermal_diffusivity"]["max"] - n["kappa"]["max"] / 0.9) < 1e-15)
    check("IC numbers: h ratio vs the stored H1_64 h_rk3", abs(n["h_rk3_over_stored_H1_64"] - h / 1.1148977326439335e-05) < 1e-15)
    # rung table on a synthetic acfl rate (u = 0: smax = max c ~ 1 -> rate 64 / unit dx)
    W, hh, rate = 3393, 1.1148977326439335e-05, 64.0
    rg, tab = ljc.rung_table(W, hh, rate, 0.24, [1 / 64.] * 3)
    Tw = W * hh
    fine, k = [], 0
    while True:
        N = max(1, ljc.round_half_up(W / (16 * 1.4 ** k)))
        if N not in fine:
            fine.append(N)
        if rate * Tw / N >= 0.5:
            break
        k += 1
    coarse = [4]
    while rate * Tw / coarse[-1] > 0.5:
        coarse.append(max(ljc.round_half_up(1.4 * coarse[-1]), coarse[-1] + 1))
    want = tuple(sorted(set(fine) | set(coarse), reverse=True))
    want = tuple(N for N in want if rate * Tw / N <= 1.5)
    check("rung_table (TRIMMED: 16 x 1.4^k union coarse, CFL <= 1.5): %s" % (rg,), rg == want and rg[0] == 212 and rg[-1] == 4)
    check("rung_table rows: dt/h, acoustic CFL", all(abs(r["dt_over_h_rk3"] - W / float(r["N"])) < 1e-12 and
                                                     abs(r["acoustic_cfl"] - rate * Tw / r["N"]) < 1e-12 for r in tab))
    wf = ljc.window_rule(ljc.T_PHYS["SHC_64"], ljc.H1_H)
    check("fixed h = H1_H: window_rule gives W 3393 exactly", wf["W"] == 3393 and ljc.H1_H == 1.1148977326439335e-05)
    w = ljc.window_rule(ljc.T_PHYS["SHC_64"], hh * 1.01)
    check("window follows the recomputed h (W = round(T / h))", w["W"] == ljc.round_half_up(3393 / 1.01) and not w["shortened"])
    xc = (np.arange(64) + 0.5) / 64
    x, y, z = np.meshgrid(xc, xc, xc, indexing="ij")
    buf = np.zeros((5, 64, 64, 64))
    buf[4] = 8.36 * np.exp(-((x - .5) ** 2 + (y - .5) ** 2 + (z - .5) ** 2) / 0.005)
    check("heater buffer check on the Q10 source (label SHC_64)", ljc._heater_check(buf, label="SHC_64")["verified"])
    try:
        ljc._heater_check(buf * 2, label="SHC_64")
        check("heater check refusal names SHC_64", False)
    except ljc.Refused as ex:
        check("heater check refusal names SHC_64", str(ex).startswith("SHC_64:"))
    check("interpretations: SHC case words", "case" in ljc._interp("SHC_64") and "case" not in ljc._interp("SHV_64"))


class _Stub:
    pass


def _mock(mod, u0):
    """the jax side of _setup_heater replaced by deterministic stubs (the record assembly is what is compared)"""
    import numpy as np
    cx = _Stub()
    cx.S = _Stub()
    cx.S.u, cx.S.t, cx.S.h_rk3 = u0, 0.0, 6.7395e-07
    cx.lambda_max = 3.35e6
    cx.recon_info = dict(flag="UPWIND5")
    cx.ops = _Stub()
    cx.ops.RC = _Stub()
    cx.ops.RC.source_array = lambda: "BUF"
    cx.ops._jC = None
    mod.write_setup_files = lambda d, case, num: {"case.json": dict(path=d + "/case.json", sha256=str(hash(json.dumps(
        case, sort_keys=True)) % 997)), "numerical_setup.json": dict(path=d + "/n.json", sha256="n")}
    mod._make_ctx = lambda name, d, fam, words, heater: cx
    mod.ic_rel_diff = lambda u, case: dict(max=0.0)
    mod._heater_check = lambda arr, N=64, label="SHV_64": dict(verified=True, buf=arr)
    mod._numbers = lambda label, cx_, u, lam, W_rule: dict(
        h=float(cx_.S.h_rk3), window=mod.window_rule(mod.T_PHYS[label], float(cx_.S.h_rk3)), rungs=(11, 8),
        table=[dict(N=11), dict(N=8)], smax=1.0, acfl_per_dt=64.0, dx=[1 / 64.] * 3, kappa_max_cv=0.9)

    def rebuild(cx_, h):
        cx_.S.h_rk3 = float(h)
        return cx_
    mod._rebuild_ops = rebuild
    mod._power = lambda jv, u: 1.23e6
    mod._print_numbers = lambda *a, **k: None
    mod._save_start = lambda root, label, u: dict(path="p", sha256="s")
    return np


def t_shv_unchanged():
    import numpy as np
    old = old_ljc()
    check("old ljc (%s) loaded" % BASE, hasattr(old, "_setup_shv") and old.LABELS == ("SHV_64", "TGC_64"))
    parent, num, _src = ljc.load_src("SHV_64")
    check("shv_case unchanged (old vs new, the same json)", json.dumps(old.shv_case(parent), sort_keys=True) ==
          json.dumps(ljc.shv_case(parent), sort_keys=True))
    check("SHV words unchanged", ljc.WORDS["SHV_64"] == "strong heater, variable density (u 0, uniform p 0.6, T 1 -> 4 hot "
                                                       "core, rho = p / (R T), heater Q kept)")
    check("_interp('SHV_64') / '_TGC_64' unchanged", old._interp("SHV_64") == ljc._interp("SHV_64")
          and old._interp("TGC_64") == ljc._interp("TGC_64"))
    check("SRC / T_PHYS of SHV and TGC unchanged", all(old.SRC[k] == ljc.SRC[k] and old.T_PHYS[k] == ljc.T_PHYS[k]
                                                        for k in ("SHV_64", "TGC_64")))
    u0 = ljc.conserved(ljc.eval_ic(ljc.shv_case(parent)))
    keep = {k: getattr(ljc, k) for k in ("write_setup_files", "_make_ctx", "ic_rel_diff", "_heater_check", "_numbers",
                                          "_power", "_print_numbers", "_save_start", "_rebuild_ops")}
    try:
        _mock(old, u0)
        _mock(ljc, u0)
        for dry in (True, False):
            a = old._setup_shv("ROOT", dry)
            b = ljc._setup_shv("ROOT", dry)
            c = ljc._setup_heater("SHV_64", "ROOT", dry)
            ja, jb, jc = (json.dumps(x, sort_keys=True, default=repr) for x in (a, b, c))
            check("SHV setup record (dry %s): old == new byte for byte (%d chars); keys %s" % (dry, len(ja), diff_paths(
                json.loads(ja), json.loads(jb))), ja == jb == jc and list(a) == list(b))
        uc = ljc.conserved(ljc.eval_ic(ljc.shc_case(ljc.load_src("SHC_64")[0])))
        _mock(ljc, uc)
        s = ljc._setup_heater("SHC_64", "ROOT", True)
        H1H = 1.1148977326439335e-05
        check("SHC record (Sanaa 8 Nov): h_rk3 FIXED = H1_64's %r bit for bit (repr round-trips), W 3393, the u(0) "
              "measurement recorded only (h %r, lambda %r), h_rule, rules.h_rk3 words" % (s["h_rk3"], s.get(
                  "h_rk3_measured_u0"), s.get("lambda_max_u0")),
              s["h_rk3"] == H1H and s["h_rk3_repr"] == repr(H1H) and float(s["h_rk3_repr"]) == H1H and s["window"] == 3393
              and s["window_rule"]["W"] == 3393 and s["h_rk3_measured_u0"] == 6.7395e-07 and s["lambda_max_u0"] == 3.35e6
              and s["h_rule"] == "fixed_stored_H1_64" and s["rules"]["h_rk3"].startswith("FIXED to the stored H1_64 h_RK3")
              and s["ic_numbers"]["h_rk3_used"] == H1H and s["ic_numbers"]["h_rk3_measured_u0"] == 6.7395e-07
              and abs(s["ic_numbers"]["h_rk3_over_stored_H1_64"] - 6.7395e-07 / H1H) < 1e-15)
        check("SHC record: SHV's keys + ic_numbers + the fixed-h fields; words / rules.case the constant-density ones; no "
              "start in dry", set(s) == set(a) - {"start"} | {"ic_numbers", "h_rule", "h_rk3_measured_u0",
                                                             "h_rk3_measured_u0_repr", "lambda_max_u0",
                                                             "h_rk3_measured_u0_over_fixed"}
              and s["words"] == ljc.WORDS["SHC_64"]
              and s["rules"]["case"] == ljc.CASE_WORDS["SHC_64"] and s["label"] == "SHC_64"
              and abs(s["ic_numbers"]["background"]["p"] - 6e-4) < 1e-15 and s["heater"]["installed"])
    finally:
        for k, v in keep.items():
            setattr(ljc, k, v)


def t_drywindow():
    with tempfile.TemporaryDirectory() as td:
        root = os.path.join(td, "dry", "cases")
        rec = dict(label="SHC_64", complete=True, window=3400, rungs=[212, 4], rung_table=[dict(N=212), dict(N=4)],
                   window_rule=dict(W=3400, T_phys=0.0378), h_rk3=1.1e-5, acfl_per_dt=64.0, kappa_max_cv_start=0.24,
                   dx=[1 / 64.] * 3, words="shc")
        ljc.wjson(ljc.record_path(root, "SHC_64"), rec)
        os.environ.pop("SHC_DRY", None)
        check("drywindow refused without SHC_DRY=1", SH.main(["drywindow", "--case-root", root, "--window", "8",
                                                              "--rungs", "4,3"]) == 2)
        os.environ["SHC_DRY"] = "1"
        r2 = os.path.join(td, "real", "cases")
        ljc.wjson(ljc.record_path(r2, "SHC_64"), rec)
        check("drywindow refused outside a 'dry' folder", SH.main(["drywindow", "--case-root", r2, "--window", "8",
                                                                   "--rungs", "4,3"]) == 2)
        check("drywindow rc 0", SH.main(["drywindow", "--case-root", root, "--window", "8", "--rungs", "4,3"]) == 0)
        n = ljc.load_record(root, "SHC_64")
        check("drywindow: window 8, rungs [4, 3], table rows, original kept under dry_override",
              n["window"] == 8 and n["rungs"] == [4, 3] and [r["N"] for r in n["rung_table"]] == [4, 3]
              and n["dry_override"]["window"] == 3400 and n["dry_override"]["rungs"] == [212, 4]
              and n["window_rule"]["dry_window"] is True and abs(n["rung_table"][0]["acoustic_cfl"] - 64 * 8 * 1.1e-5 / 4) < 1e-15)
        check("drywindow idempotent (dry_override keeps the ORIGINAL)", SH.main(
            ["drywindow", "--case-root", root, "--window", "6", "--rungs", "3"]) == 0 and
            ljc.load_record(root, "SHC_64")["dry_override"]["window"] == 3400)
        check("drywindow refuses a rung below 3", SH.main(["drywindow", "--case-root", root, "--window", "8", "--rungs", "2"]) == 2)
        os.environ.pop("SHC_DRY", None)


def _row(arm, N, **kw):
    r = dict(arm_id="%s__T8" % arm, case="SHC_64", N=N, dt=8e-5 / N, dt_over_h_rk3=8.0 / N, acoustic_cfl_max=0.1,
             status="ok", completed=True, err_T_rel_l2=1e-9, err_T_scheme_norm=2e-9, passes_per_step=[2, 3, 2],
             nsubfb=0, window_h_rk3=8, scheme_options=dict(preset="g10s" if arm == "g10s_plain" else "g10"),
             steps_detail=[dict(stop="theta", attempts=[dict(e_ref_src="none")], pieces=[]),
                           dict(stop="floor", attempts=[dict(e_ref_src="full_step")], pieces=[])],
             steps_log=[dict(attempt_rates=[0.01, 0.02])], floor_knobs=dict(stop_unified="on", newton_tol=1e-10,
                                                                            piece_floor=1e-10),
             lean_monitor=dict(rho_min=1.0, p_min=6e-4, steps_with_theta_lt_1=0, faces_theta_lt_1_max=0.0,
                               all_finite=True, n_observed=4, series=dict(saved=True)),
             smooth_positivity=dict(installed=0.5), smooth_flux=dict(d_repr="0.01"))
    r.update(kw)
    return r


def t_report_and_check():
    with tempfile.TemporaryDirectory() as td:
        for arm in ("g10_plain", "g10s_plain"):
            for N in (4, 3):
                H.wjson(H.run_path(td, "%s__T8" % arm, "SHC_64", N), _row(arm, N))
        H.wjson(H.run_path(td, "g10s_plain__T8", "SHC_64", 5), _row("g10s_plain", 5, guard_break=True, status="broke:exception",
                                                                    broke_reason="finiteness guard", completed=False))
        os.makedirs(os.path.join(td, "csv"))
        with open(os.path.join(td, "csv", "foc_rows.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["case", "arm_id", "N", "feq_headline", "feq_start", "feq_total",
                                               "rk3_cold_rel_l2_N_star", "rk3_cold_rel_l2_exact", "rk3_cold_rel_l2_verdict",
                                               "rk3_cold_rel_l2_feq_N_star", "ratio_rk3_cold_rel_l2"])
            w.writeheader()
            w.writerow(dict(case="SHC_64", arm_id="g10s_plain", N=4, feq_headline=100.0, feq_start=20.0, feq_total=120.0,
                            rk3_cold_rel_l2_N_star=17, rk3_cold_rel_l2_exact=True, rk3_cold_rel_l2_verdict="exact",
                            rk3_cold_rel_l2_feq_N_star=200.0, ratio_rk3_cold_rel_l2=0.5))
        rc = SR.write(td)
        md = open(os.path.join(td, "md", "SHC_BOTH_ARMS.md"), encoding="utf-8").read()
        check("shc_report: rc 0, both arms' sections, comparator cell from foc_rows.csv, BREAK row, stop / e_ref censuses",
              rc == 0 and "## g10_plain" in md and "## g10s_plain" in md and "17 / 200 / 0.5" in md and "BREAK" in md
              and '"theta": 1' in md and '"full_step": 1' in md and "100 / 20 / 120" in md)
        rows = list(csv.DictReader(open(os.path.join(td, "csv", "shc_both_arms.csv"), encoding="utf-8")))
        check("shc_report csv: 5 rows (2 + 3)", len(rows) == 5)
        # checktable: nothing required -> NOT EXERCISED only, rc 0; G required on this partial output -> ABSENT, rc 1
        check("checktable: no stage required -> rc 0", SC.main(["--dry-root", td, "--out", td, "--case-root", td]) == 0)
        check("checktable: G required, reference / comparators absent -> rc 1",
              SC.main(["--dry-root", td, "--out", td, "--case-root", td, "--require", "G"]) == 1)


def t_review():
    """fresh review of d4b45c8a (8 Nov): lamprobe summary, refusals"""
    S_ = SH.lam_summary([("u0", 1.0e4), ("T", 2.6e4)], 1.9e-4)
    check("lam_summary: ratios to u0, lambda h/k, the 2.51 bound flags", abs(S_[1]["ratio_to_u0"] - 2.6) < 1e-12
          and abs(S_[0]["lam_h_over_2"] - 0.95) < 1e-12 and not S_[0]["h_over_2_exceeds_bound"]
          and S_[1]["h_over_2_exceeds_bound"] is False and abs(S_[1]["lam_h_over_2"] - 2.47) < 1e-12
          and SH.lam_summary([("u0", 3e4)], 1.9e-4)[0]["h_over_2_exceeds_bound"] is True
          and SH.lam_summary([("u0", 3e4)], 1.9e-4)[0]["h_over_4_exceeds_bound"] is False)
    os.environ["LTJ_JOB"] = "3"
    for cmd in ("refresume", "selftest", "armsmoke"):
        check("%s refused (ltj's SHV/TGC branches would build TGC)" % cmd, SH.main([cmd, "--case", "SHC_64"]) == 2)
    check("lamprobe refused for another case", SH.main(["lamprobe", "--case", "SHV_64", "--root", "x"]) == 2)
    os.environ.pop("LTJ_CASE_ROOT", None)
    check("lamprobe refused without LTJ_CASE_ROOT", SH.main(["lamprobe", "--root", "x"]) == 2)
    check("arms refused unless --rungs auto --window-h auto", SH.main(
        ["arms", "--case", "SHC_64", "--arm", "g10_plain", "--rungs", "4,3", "--window-h", "auto"]) == 2 and SH.main(
        ["arms", "--case", "SHC_64", "--arm", "g10_plain", "--rungs", "auto", "--window-h", "8"]) == 2)
    with tempfile.TemporaryDirectory() as td:
        os.environ["SHC_DRY"] = "1"
        check("drywindow without a record under a dry root -> rc 2 (REFUSED, no traceback)",
              SH.main(["drywindow", "--case-root", os.path.join(td, "dry"), "--window", "8", "--rungs", "4,3"]) == 2)
        os.environ.pop("SHC_DRY", None)
    check("ljc.Refused is in shc.main's refusal tuple", "LJ.Refused" in open(SH.__file__, encoding="utf-8").read())
    os.environ.pop("LTJ_JOB", None)


def main():
    for f in (t_review, t_config, t_patches, t_wire_subprocess, t_ljc, t_shv_unchanged, t_drywindow, t_report_and_check):
        try:
            f()
        except Exception as ex:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            check("%s raised %s: %s" % (f.__name__, type(ex).__name__, ex), False)
    check("no jax imported by any test", "jax" not in sys.modules)
    nb = sum(1 for _k, v in OK if not v)
    print("%d/%d OK" % (len(OK) - nb, len(OK)))
    print("ALL OK" if not nb else "FAILED: %d" % nb)
    return 0 if not nb else 1


if __name__ == "__main__":
    sys.exit(main())
