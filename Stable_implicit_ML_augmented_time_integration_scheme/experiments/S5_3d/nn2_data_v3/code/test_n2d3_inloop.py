"""test_n2d3_inloop.py -- laptop tests of the NN2 data v3 generator after the in-loop merge (10 Nov): rhem3 = the v2.1
trainer line + g10p (f8dbba3c) + the nn2_data_v3 pass hook (86eeec09).  numpy toy only, real rhem3 / n2d3_core.
    python -B test_n2d3_inloop.py          (needs git: the reference modules are 86eeec09's, read by git show)
(1) no net: one sampled toy step through run_step with THIS tree's core + rhem3 and with 86eeec09's core + rhem3: the
    same records (every array byte-equal; every scalar equal except the declared new net keys net, net_weights_sha256,
    net_preset, v3_net_stop_reads), the same solves log and targets.
(2) with a tiny dummy v2.1 net (stub evaluation on the toy, full steps and pieces): every record keeps d_k, c_k (zeros
    where the net did not act; c_k = the net's c), the net scalars and the stop-reads switch; the targets' scheme carries
    no net; the Collector's last iterate is u_k + D_k.
(3) the REQUIRED net input: unset / empty refused; 'none' accepted; a checkpoint refused when missing, incomplete, with a
    weights sha mismatch, not v2.1, unlabelled, or labelled with another preset; a g10p v2.1 checkpoint accepted; the
    driver refuses with rc 2 before any scheme runs; run_step refuses a net input that does not match its scheme;
    assemble refuses records of two net inputs."""
import hashlib
import json
import math
import os
import shutil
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
for _d in (os.path.join(S5, "beat_ark3_night", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402
import n2d3_core as K  # noqa: E402
import n2d3_names as NM  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
# 11 Nov (in-loop round line): the no-net reference is the data line's HEAD 09158701 (86eeec09 + the 10 Nov no-polish
# label rule b884e145, which adds target scalars and changes target_route on the toy; rhem3 is unchanged 86eeec09..09158701)
DATA = "09158701"
NEW_KEYS = {"net", "net_weights_sha256", "net_preset", "v3_net_stop_reads"}
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def git_src(rel, rev=DATA):
    return subprocess.run(["git", "-C", SI, "show", "%s:./%s" % (rev, rel)], capture_output=True, check=True).stdout


def in_git():
    try:
        return subprocess.run(["git", "-C", SI, "rev-parse", "--verify", DATA + "^{commit}"], capture_output=True,
                              timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def old_modules(rev=DATA):
    """rev's (default DATA) rhem3, n2d3_names and n2d3_core as separate modules (the core bound to the OLD names)"""
    r3 = types.ModuleType("rhem3_" + rev)
    r3.__file__ = os.path.join(SI, "integrators", "scheme", "rhem3.py")
    exec(compile(git_src("integrators/scheme/rhem3.py", rev).decode("utf-8"), r3.__name__, "exec"), r3.__dict__)
    nm = types.ModuleType("n2d3_names")
    exec(compile(git_src("experiments/S5_3d/nn2_data_v3/code/n2d3_names.py", rev).decode("utf-8"), "n2d3_names_old",
                 "exec"), nm.__dict__)
    keep = sys.modules.get("n2d3_names")
    sys.modules["n2d3_names"] = nm
    try:
        core = types.ModuleType("n2d3_core_" + rev)
        core.__file__ = os.path.join(HERE, "n2d3_core.py")
        exec(compile(git_src("experiments/S5_3d/nn2_data_v3/code/n2d3_core.py", rev).decode("utf-8"), core.__name__,
                     "exec"), core.__dict__)
    finally:
        sys.modules["n2d3_names"] = keep
    return r3, nm, core


def toy_featurize(dup, dup_prev, u, un, kappa, gamma, h, dx, q):
    sd = np.array([max(np.max(np.abs(dup)), 1e-300)])
    su = np.array([max(np.max(np.abs(u - un)), 1e-300)])
    x = np.stack([dup / sd[0], dup_prev / sd[0], (u - un) / su[0]] + [u * 0.0] * 16)
    return x, np.array([math.log10(h), 0.0, 0.0, math.log10(max(q, 1e-3))]), max(q, 1e-3) * sd, sd, su


def toy_levels(prob, dt):
    def rk4(u, h, m=64):
        k = h / m
        for _ in range(m):
            a1 = prob.f(u, 0)
            a2 = prob.f(u + 0.5 * k * a1, 0)
            a3 = prob.f(u + 0.5 * k * a2, 0)
            a4 = prob.f(u + k * a3, 0)
            u = u + k / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        return u
    lev = [TB.u0_of(prob.n)]
    for _ in range(2):
        lev.append(rk4(lev[-1], dt))
    return lev


PLAN = dict(case="KHr_64", N=80, M=0.9, c_start=1.8, c0=0.0, third=0, window=0, split="test_rung", sid="TOY__N001__s000",
            step=0, priority="piece", map_full=0, map_piece=3)


class StubNet:
    """an object rhem3 recognises as an NN2 v2.1 pass net (g7 features + target_norm); its evaluation is stubbed"""

    def __init__(self):
        self.meta = {"features_version": R3.G7_FEATURES_VERSION, "macs_per_point": 0,
                     "target_norm": {"rule": "dmax", "sigma": [1.0]}}


def net_scheme(R3m, prob, o, fac=-0.2):
    sch = R3m.RHEM3(prob, pass_net=StubNet(), **dict(o, substep_net="on"))
    sch._nn2_corr = lambda d, d_prev, u, un, h, q_in: fac * d
    return sch


def no_newton(ts, ctx, key):
    """the toy's FULL-step Newton needs jax (exact J.f): with a net a diverging full attempt gets no label on the laptop
    (its records are dropped and counted); pieces keep the production Newton (numpy)"""
    if ctx.get("kind") == "three":
        return None, dict(converged=False, status="laptop test: no full-step Newton (jax)")
    return K.newton_exact(ts, ctx, key)


def run(Km, R3m, NMm, out, net=None, net_scheme_fn=None, newton_fn=None):
    """one toy step (dt 0.9: full attempt + pieces) with the polish ruling lifted for this toy only (as test_n2d3)"""
    prob = TB.ToyProb()
    lev = toy_levels(prob, 0.9)
    o = dict(R3m.RULES_G7, preset="g10p", warm_start="off", fallback_schedule="halves", substep_net="off")
    keep = NMm.NEWTON_POLISH_REQUIRED
    NMm.NEWTON_POLISH_REQUIRED = False
    try:
        mk = (lambda: net_scheme_fn(R3m, prob, o)) if net_scheme_fn else (lambda: R3m.RHEM3(prob, **o))
        kw = dict(featurize=toy_featurize, diag_both=False, log=lambda m: None, newton_fn=newton_fn)
        if net is not None:
            kw["net"] = net
        return Km.run_step(PLAN, out, mk, lambda: R3m.RHEM3(prob, **o), lev, 0.0, 0.9, 1.0, np.array, np.asarray, None,
                           None, R3m.StepFail, **kw)
    finally:
        NMm.NEWTON_POLISH_REQUIRED = keep


def records(out, dn):
    d = K.step_dir(out, dn["sample"])
    res = []
    for f in dn["records"]:
        with np.load(os.path.join(d, f), allow_pickle=False) as z:
            res.append({k: np.array(z[k]) for k in z.files})
    return res


# ------------------------------------------------------------------------------------------------ (1) no net vs 86eeec09
def no_net_equal():
    R3o, NMo, Ko = old_modules()
    t1, t2 = tempfile.mkdtemp(prefix="n2d3o_"), tempfile.mkdtemp(prefix="n2d3n_")
    try:
        a = run(Ko, R3o, NMo, t1)
        b = run(K, R3, NM, t2, net=K.net_input("none"))
        ra, rb = records(t1, a), records(t2, b)
        check("no net: %s and this tree give the same records (%d vs %d; outcome %s / %s)" % (
            DATA, len(ra), len(rb), a["outcome"], b["outcome"]), len(ra) == len(rb) > 0 and a["outcome"] == b["outcome"])
        arr_ok, sc_ok, why = True, True, []
        for x, y in zip(ra, rb):
            if set(x) != set(y):
                arr_ok = False
                why.append("array keys %s vs %s" % (sorted(x), sorted(y)))
                continue
            for k in x:
                if k == "_scalars":
                    sx, sy = json.loads(str(x[k])), json.loads(str(y[k]))
                    extra = set(sy) - set(sx)
                    if extra != NEW_KEYS or any(sx[kk] != sy[kk] for kk in sx):
                        sc_ok = False
                        why.append("scalars: new keys %s, differing %s" % (
                            sorted(extra), [kk for kk in sx if sx[kk] != sy.get(kk)][:5]))
                    if (sy.get("net"), sy.get("net_weights_sha256"), sy.get("v3_net_stop_reads")) != ("none", None, "D"):
                        sc_ok = False
                        why.append("net scalars %s" % {kk: sy.get(kk) for kk in NEW_KEYS})
                elif x[k].dtype != y[k].dtype or x[k].shape != y[k].shape or x[k].tobytes() != y[k].tobytes():
                    arr_ok = False
                    why.append("array %s" % k)
        check("no net: every record array byte-equal to %s's %s" % (DATA, "; ".join(why[:3])), arr_ok)
        check("no net: every scalar equal to %s's; the only new scalars are %s = ('none', None, None, 'D') %s" % (
            DATA, sorted(NEW_KEYS), "; ".join(why[:3])), sc_ok)

        def strip(sv):                                 # wall times are the only run-to-run differences
            def w(x):
                if isinstance(x, dict):
                    return {k: w(v) for k, v in x.items() if not str(k).startswith("wall")}
                if isinstance(x, list):
                    return [w(v) for v in x]
                return x
            return w(json.loads(json.dumps(sv, default=str)))
        check("no net: the same solves log (every pass row) and targets (walls aside) as %s" % DATA,
              strip(a["solves"]) == strip(b["solves"]) and strip(a["targets"]) == strip(b["targets"]) and
              b["net_input"]["net"] == "none")
    finally:
        shutil.rmtree(t1, ignore_errors=True)
        shutil.rmtree(t2, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (2) with a net
def with_net():
    t = tempfile.mkdtemp(prefix="n2d3net_")
    rec = dict(net="stub-v21 (test)", net_weights_sha256="0" * 64, net_preset="g10p", net_name="stub")
    try:
        dn = run(K, R3, NM, t, net=rec, net_scheme_fn=net_scheme, newton_fn=no_newton)
        d = K.step_dir(t, dn["sample"])
        scs = [K.read_scalars(os.path.join(d, f)) for f in dn["records"]]
        rs = records(t, dn)
        on = [sc for sc in scs if sc["net_on"]]
        npass_on = sum(1 for s in dn["solves"] for p in s["passes"] if p.get("net_on"))
        check("net in the loop (full steps + pieces): %d records (full %d, piece %d), %d with the net on; %d logged net "
              "passes; outcome %s" % (len(scs), dn["kept"]["full"], dn["kept"]["piece"], len(on), npass_on, dn["outcome"]),
              len(scs) > 0 and npass_on > 0)
        keys = {"net", "net_weights_sha256", "v3_net_stop_reads", "net_on", "q_d", "q_D", "q_gate", "q_in_net", "nd_d", "nD"}
        check("every record: the net scalars (net, sha, stop_reads 'D', net_on, q_d, q_D, q_gate, q_in_net, |d|, |D|) and "
              "the arrays d_k, c_k", all(keys <= set(sc) and {"d_k", "c_k"} <= set(sc["_arrays"]) and
                                         sc["net"] == rec["net"] and sc["v3_net_stop_reads"] == "D" for sc in scs))
        cok = all(np.array_equal(r["c_k"], (-0.2 * r["d_k"].astype(np.float64)).astype(np.float32)) or
                  np.allclose(r["c_k"], -0.2 * r["d_k"], rtol=2e-7, atol=0) if sc["net_on"] else not np.any(r["c_k"])
                  for r, sc in zip(rs, scs))
        check("c_k = the net's correction (-0.2 d_k) where net_on, zeros elsewhere; d_k = the plain update", cok)
        qok = all(sc["q_clean"] == sc["q_phi"] == sc["q_gate"] and sc["q_stop"] == sc["q_D"] and
                  sc["select_rate"] == "q_phi" and sc["nd"] == sc["nD"] and NM.Q_LO <= sc["q_phi"] <= NM.Q_HI
                  for sc in scs)
        check("Sanaa 11 Nov: q_clean = q_phi = q_gate (the selection rate, in [0.4, 1]); q_stop = q_D and nd = |D_k| (what "
              "the stop read); select_rate 'q_phi'; q_d, q_in_net, |d_k| kept beside", qok)
        check("DONE.json names the net input and the switch", dn["net_input"] == dict(
            net=rec["net"], net_weights_sha256=rec["net_weights_sha256"], net_preset="g10p", v3_net_stop_reads="D"))
    finally:
        shutil.rmtree(t, ignore_errors=True)
    # the Collector: last iterate u_k + D_k, d_prev = the plain d (the net's own input), c kept
    col = K.Collector(np.array, budget=10 ** 9)
    u0 = np.ones(4)
    col(dict(ev="begin", kind="piece", u0=u0, uP=u0, t0=0.0, h=0.5, nu=2.0, depth=0))
    d0, d1, d2 = np.full(4, 1e-3), np.full(4, 6e-4), np.full(4, 4e-4)
    c2 = -0.1 * d2
    col(dict(ev="pass", kind="piece", k=0, u=u0, d=d0, nd=1.0, nu=2.0, q=None, act=None, test=None, D=d0, c=None,
             nd_d=1.0, nD=1.0, q_d=None, q_D=None, net_on=False, q_gate=None, q_in=None, cross_l=True, stop_reads="D"))
    col(dict(ev="pass", kind="piece", k=1, u=u0 + d0, d=d1, nd=0.6, nu=2.0, q=0.6, act=None, test=None, D=d1, c=None,
             nd_d=0.6, nD=0.6, q_d=0.6, q_D=0.6, net_on=False, q_gate=None, q_in=None, cross_l=True, stop_reads="D"))
    u2 = u0 + d0 + d1
    col(dict(ev="pass", kind="piece", k=2, u=u2, d=d2, nd=0.36, nu=2.0, q=0.6, act=None, test=None, D=d2 + c2, c=c2,
             nd_d=0.4, nD=0.36, q_d=0.667, q_D=0.6, net_on=True, q_gate=0.66, q_in=0.66, cross_l=False, stop_reads="D"))
    s = col.cur
    col(dict(ev="end", kind="piece", ok=False, reason="test", u=None))
    kp = s["keep"]
    check("Collector with a net: the kept pass has c, the net scalars, d_prev = the plain d_(k-1); the solve's last "
          "iterate = u_k + D_k", len(kp) == 1 and np.array_equal(kp[0]["c"], c2) and kp[0]["net"]["net_on"] is True and
          np.array_equal(kp[0]["d_prev"], d1) and np.array_equal(s["_ulast"], u2 + d2 + c2))


# ------------------------------------------------------------------------------------------------ (2b) select on q_Phi
PREV = "47460e5e"                      # the in-loop round's code before Sanaa's 11 Nov selection ruling


def no_net_vs_prev():
    """Sanaa 11 Nov: with no net the selection is unchanged -- this tree's records are byte-identical to PREV's (every
    array AND every scalar, no new key; the record files' payloads): with the net off q_Phi = the plain rate"""
    R3o, NMo, Ko = old_modules(PREV)
    t1, t2 = tempfile.mkdtemp(prefix="n2d3p_"), tempfile.mkdtemp(prefix="n2d3q_")
    try:
        a = run(Ko, R3o, NMo, t1, net=Ko.net_input("none"))
        b = run(K, R3, NM, t2, net=K.net_input("none"))
        ra, rb = records(t1, a), records(t2, b)
        same = len(ra) == len(rb) > 0 and a["outcome"] == b["outcome"] and a["records"] == b["records"]
        for x, y in zip(ra, rb):
            same = same and set(x) == set(y) and all(
                x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and x[k].tobytes() == y[k].tobytes() for k in x)
        check("no net: %d records, every array and every scalar byte-identical to %s's (q_Phi = the plain rate)" % (
            len(rb), PREV), same)
        check("no net: the solves log (every pass row, useful flags) equals %s's" % PREV,
              [[(p_["k"], p_["q"], p_["useful"]) for p_ in s_["passes"]] for s_ in a["solves"]] ==
              [[(p_["k"], p_["q"], p_["useful"]) for p_ in s_["passes"]] for s_ in b["solves"]] and
              all(set(p_) == set(q_) for s1, s2 in zip(a["solves"], b["solves"])
                  for p_, q_ in zip(s1["passes"], s2["passes"])))
    finally:
        shutil.rmtree(t1, ignore_errors=True)
        shutil.rmtree(t2, ignore_errors=True)


def _ev(k, u, d, q_gate, q_D, net_on=False, c=None, D=None):
    D = d if D is None else D
    return dict(ev="pass", kind="piece", k=k, u=u, d=d, nd=float(np.linalg.norm(D)), nu=1.0, q=q_D, act=None, test=None,
                D=D, c=c, nd_d=float(np.linalg.norm(d)), nD=float(np.linalg.norm(D)), q_d=None, q_D=q_D, net_on=net_on,
                q_gate=q_gate, q_in=(q_gate if net_on else None), cross_l=False, stop_reads="D")


def select_qphi():
    """Sanaa 11 Nov: with a net in the loop the useful window [0.4, 1] (k >= 2) is evaluated on q_Phi = q_gate, not on the
    D-rate the stop reads: (a) Collector events: q_D < 0.4 with 0.4 <= q_Phi <= 1 IS selected; q_Phi < 0.4 with
    0.4 <= q_D <= 1 is NOT; q_Phi > 1 with q_D in the window is NOT; (b) a toy net in run_step: every logged pass's
    useful flag = the window on q_sel = q_gate (the recording stop still on the stop's rate)"""
    col = K.Collector(np.array, budget=10 ** 9)
    u0 = np.ones(4)
    col(dict(ev="begin", kind="piece", u0=u0, uP=u0, t0=0.0, h=0.5, nu=1.0, depth=0))
    d = [np.full(4, 1e-2 * 0.5 ** i) for i in range(6)]
    col(_ev(0, u0, d[0], None, None))
    col(_ev(1, u0, d[1], 0.5, 0.5))
    col(_ev(2, u0, d[2], 0.6, 0.3, net_on=True, c=-0.5 * d[2], D=0.5 * d[2]))    # q_D 0.3 < 0.4 <= q_Phi 0.6: IN
    col(_ev(3, u0, d[3], 0.3, 0.6))                                              # q_Phi 0.3 < 0.4 <= q_D 0.6: OUT
    col(_ev(4, u0, d[4], 1.2, 0.7))                                              # q_Phi 1.2 > 1, q_D 0.7: OUT
    col(_ev(5, u0, d[5], 0.9, 0.95))                                             # both in the window: IN
    s = col.cur
    col(dict(ev="end", kind="piece", ok=False, reason="test", u=None))
    flags = [p_["useful"] for p_ in s["passes"]]
    kept = [r["k"] for r in s["keep"]]
    check("Collector, net in the loop: q_D 0.3 / q_Phi 0.6 SELECTED; q_D 0.6 / q_Phi 0.3 NOT; q_D 0.7 / q_Phi 1.2 NOT "
          "(flags %s, kept passes %s)" % (flags, kept), flags == [False, False, True, False, False, True] and
          kept == [2, 5] and [r["q_sel"] for r in s["keep"]] == [0.6, 0.9] and s["rec_stopped_at"] is None)
    t = tempfile.mkdtemp(prefix="n2d3qs_")

    def inq(q_):
        return q_ is not None and NM.Q_LO <= float(q_) <= NM.Q_HI
    try:
        n_disc, n_rev, bad, n_rows = 0, 0, [], 0
        for fac in (-0.2, -0.6):
            dn = run(K, R3, NM, os.path.join(t, "f%g" % fac), net=dict(net="stub", net_weights_sha256="2" * 64,
                                                                        net_preset="g10p"),
                     net_scheme_fn=(lambda R3m, prob, o, f_=fac: net_scheme(R3m, prob, o, f_)), newton_fn=no_newton)
            for s_ in dn["solves"]:
                for p_ in s_["passes"]:
                    n_rows += 1
                    stop_ok = s_["rec_stopped_at"] is None or p_["k"] < s_["rec_stopped_at"]
                    want = bool(K.useful(p_["k"], p_.get("q_gate"), p_["D_over_nu"], 1.0)) and stop_ok
                    if p_.get("q_sel") != p_.get("q_gate") or bool(p_["useful"]) != want:
                        bad.append((fac, s_["id"], p_["k"]))
                    if p_["k"] >= NM.K_MIN and stop_ok:
                        n_disc += int(inq(p_.get("q_gate")) and not inq(p_.get("q_D")) and bool(p_["useful"]))
                        n_rev += int(inq(p_.get("q_D")) and not inq(p_.get("q_gate")) and bool(p_["useful"]))
        check("run_step, toy net (c = -0.2 d and -0.6 d; %d logged passes): every useful flag = [0.4, 1] on q_sel = "
              "q_gate (bad %s); q_D out / q_Phi in selected %d; q_D in / q_Phi out selected %d" % (
                  n_rows, bad[:3], n_disc, n_rev), n_rows > 0 and not bad and n_rev == 0)
    finally:
        shutil.rmtree(t, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (3) the net input
def fake_ckpt(d, **over):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.pkl"), "wb") as fh:
        fh.write(b"tiny dummy weights")
    m = dict(complete=True, weights_sha256=hashlib.sha256(b"tiny dummy weights").hexdigest(),
             target_norm={"rule": "dmax", "sigma": [1.0] * 5}, inputs={"preset": "g10p"}, name=os.path.basename(d))
    for k, v in over.items():
        if v is None:
            m.pop(k, None)
        else:
            m[k] = v
    with open(os.path.join(d, "manifest.json"), "w") as fh:
        json.dump(m, fh)
    return d


def refused(spec):
    try:
        K.net_input(spec)
        return False, ""
    except K.NetRefused as ex:
        return True, str(ex)


def net_input():
    t = tempfile.mkdtemp(prefix="n2d3ni_")
    try:
        for spec, why in ((None, "unset"), ("", "empty"), ("  ", "blank")):
            r, msg = refused(spec)
            check("net input %s: refused (required, no default) %s" % (why, msg[:60]), r and "REQUIRED" in msg)
        check("net input 'none': accepted (plain g10p)", K.net_input("none")["net"] == "none")
        cases = [(os.path.join(t, "missing"), "missing dir"),
                 (fake_ckpt(os.path.join(t, "inc"), complete=False), "incomplete"),
                 (fake_ckpt(os.path.join(t, "sha"), weights_sha256="0" * 64), "weights sha mismatch"),
                 (fake_ckpt(os.path.join(t, "v1"), target_norm=None), "not v2.1 (no target_norm)"),
                 (fake_ckpt(os.path.join(t, "nolab"), inputs={}), "unlabelled"),
                 (fake_ckpt(os.path.join(t, "g10s"), inputs={"preset": "g10s"}), "label g10s")]
        for spec, why in cases:
            r, msg = refused(spec)
            check("net checkpoint %s: refused (%s)" % (why, msg[:90]), r)
        good = K.net_input(fake_ckpt(os.path.join(t, "good")))
        check("a g10p-labelled v2.1 checkpoint: accepted, its weights sha recorded", good["net_preset"] == "g10p" and
              good["net_weights_sha256"] == hashlib.sha256(b"tiny dummy weights").hexdigest())
        # the driver: refused before any scheme or jax (rc 2)
        env = dict(os.environ)
        env.pop("N2D3_NET", None)
        drv = os.path.join(HERE, "n2d3.py")
        p1 = subprocess.run([sys.executable, "-B", drv, "toy16", "--out", os.path.join(t, "o1")], env=env,
                            capture_output=True, text=True, timeout=120)
        env["N2D3_NET"] = os.path.join(t, "g10s")
        p2 = subprocess.run([sys.executable, "-B", drv, "toy16", "--out", os.path.join(t, "o2")], env=env,
                            capture_output=True, text=True, timeout=120)
        check("driver: N2D3_NET unset -> rc 2 (%d), g10s-labelled net -> rc 2 (%d), NET INPUT REFUSED, nothing written" % (
            p1.returncode, p2.returncode), p1.returncode == 2 and p2.returncode == 2 and
            "NET INPUT REFUSED" in p1.stdout + p1.stderr and "NET INPUT REFUSED" in p2.stdout + p2.stderr and
            not os.path.exists(os.path.join(t, "o1")) and not os.path.exists(os.path.join(t, "o2")))
        # run_step: the net input must match the production scheme
        msgs = []
        for net, fn in ((K.net_input("none"), net_scheme), (good, None)):
            try:
                run(K, R3, NM, os.path.join(t, "rs"), net=net, net_scheme_fn=fn)
                msgs.append(None)
            except RuntimeError as ex:
                msgs.append(str(ex))
        check("run_step refuses a net input that does not match its scheme (none + net scheme; checkpoint + plain)",
              all(m is not None and "net input" in m for m in msgs))
        try:
            run(K, R3, NM, os.path.join(t, "rs2"))
            req = False
        except TypeError as ex:
            req = "net" in str(ex)
        check("run_step without the net input: TypeError (keyword 'net' required, no default)", req)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def assemble_mixed():
    t = tempfile.mkdtemp(prefix="n2d3am_")
    try:
        a = run(K, R3, NM, t, net=K.net_input("none"))
        PLAN["sid"] = "TOY__N001__s001"
        try:
            run(K, R3, NM, t, net=dict(net="stub", net_weights_sha256="1" * 64, net_preset="g10p"),
                net_scheme_fn=net_scheme, newton_fn=no_newton)
        finally:
            PLAN["sid"] = "TOY__N001__s000"
        try:
            K.assemble(t, os.path.join(t, "root"), log=lambda m: None)
            ok = False
        except RuntimeError as ex:
            ok = "more than one net input" in str(ex)
        check("assemble refuses records of two net inputs in one output (%d records of 'none' + a net run)" % (
            a["n_records"]), ok)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def pinned_sha():
    """in-loop round (11 Nov): N2D3_NET_SHA256 pins the net's weights sha256 (full 64 hex)"""
    t = tempfile.mkdtemp(prefix="n2d3pin_")
    try:
        d = fake_ckpt(os.path.join(t, "good"))
        sha = hashlib.sha256(b"tiny dummy weights").hexdigest()
        check("pinned sha = the weights sha: accepted", K.net_input(d, expect_sha=sha)["net_weights_sha256"] == sha)
        check("pinned sha upper case: accepted", K.net_input(d, expect_sha=sha.upper())["net_weights_sha256"] == sha)
        for bad, why in (("0" * 64, "another sha"), (sha[:16], "a prefix"), ("zz" * 32, "not hex")):
            try:
                K.net_input(d, expect_sha=bad)
                r = False
            except K.NetRefused:
                r = True
            check("pinned sha %s: refused" % why, r)
        check("no pin (None / ''): unchanged behaviour", K.net_input(d, expect_sha=None)["net_weights_sha256"] == sha and
              K.net_input(d, expect_sha="")["net_weights_sha256"] == sha)
        env = dict(os.environ, N2D3_NET=d, N2D3_NET_SHA256="1" * 64)
        p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "n2d3.py"), "toy16", "--out", os.path.join(t, "o")],
                           env=env, capture_output=True, text=True, timeout=120)
        check("driver: wrong N2D3_NET_SHA256 -> rc 2 (%d), NET INPUT REFUSED, nothing written" % p.returncode,
              p.returncode == 2 and "NET INPUT REFUSED" in p.stdout + p.stderr and not os.path.exists(os.path.join(t, "o")))
        # Sanaa's ruling (11 Nov, settled): stop reads D with the net on; a job input, default D, only D | d accepted
        env = dict(os.environ, N2D3_NET=d, N2D3_NET_SHA256=sha, N2D3_V3_NET_STOP_READS="x")
        p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "n2d3.py"), "toy16", "--out", os.path.join(t, "o3")],
                           env=env, capture_output=True, text=True, timeout=120)
        check("driver: N2D3_V3_NET_STOP_READS=x -> rc 2 (%d), refused before any run" % p.returncode,
              p.returncode == 2 and "N2D3_V3_NET_STOP_READS" in p.stdout + p.stderr and
              not os.path.exists(os.path.join(t, "o3")))
        src = open(os.path.join(HERE, "n2d3.py"), encoding="utf-8").read()
        body = open(os.path.join(HERE, "n2d3_body.sh"), encoding="utf-8").read()
        check("stop reads: driver default 'D' passed to rhem3 as an arm option and asserted; body default D, D | d only",
              'STOP_READS_DEFAULT = "D"' in src and '"v3_net_stop_reads": sr' in src and
              'assert sch.o["v3_net_stop_reads"] == sr' in src and
              "N2D3_V3_NET_STOP_READS=${N2D3_V3_NET_STOP_READS:-D}" in body and
              '"v3_net_stop_reads": "D",' in open(R3.__file__, encoding="utf-8").read())
    finally:
        shutil.rmtree(t, ignore_errors=True)


def loop_layout():
    """in-loop round (11 Nov): a net in the loop labels its records phase 'in', split <base>_loop (the v2.1 trainer's
    in-loop layout); assemble puts them under <root>/in/<split>_loop/...; without a net nothing changes"""
    check("loop_phase_split: no net -> ('out', base)", K.loop_phase_split("train", "none") == ("out", "train") and
          K.loop_phase_split("test_both", None) == ("out", "test_both"))
    check("loop_phase_split: a net -> ('in', base_loop)", K.loop_phase_split("select", "/x/net") == ("in", "select_loop"))
    check("phase_of_split", K.phase_of_split("train_loop") == "in" and K.phase_of_split("train") == "out")
    t = tempfile.mkdtemp(prefix="n2d3ll_")
    try:
        a = run(K, R3, NM, os.path.join(t, "net"), net=dict(net="stub", net_weights_sha256="1" * 64, net_preset="g10p"),
                net_scheme_fn=net_scheme, newton_fn=no_newton)
        b = run(K, R3, NM, os.path.join(t, "plain"), net=K.net_input("none"))
        root = os.path.join(t, "net", "root")
        n, groups = K.assemble(os.path.join(t, "net"), root, log=lambda m: None)
        metas = [os.path.join(dp, "meta.json") for dp, _dn, fn in os.walk(root) if "meta.json" in fn]
        ms = [json.load(open(m_)) for m_ in metas]
        check("net run: %d records assembled, every folder under in/<split>_loop with meta phase 'in' (%d folders)" % (
            n, len(ms)), n == a["n_records"] and n > 0 and ms and
            all(os.path.relpath(m_, root).split(os.sep)[:2] == ["in", PLAN["split"] + "_loop"] for m_ in metas) and
            all(m_["phase"] == "in" and m_["split"] == PLAN["split"] + "_loop" for m_ in ms) and
            not os.path.isdir(os.path.join(root, "out")))
        scs = [sc for _f, sc in K.iter_assembled(root, [PLAN["split"] + "_loop"])]
        check("net run records: scalars phase 'in', split %s_loop, split_base %s; iter_assembled reads all %d" % (
            PLAN["split"], PLAN["split"], len(scs)), len(scs) == n and all(
            sc["phase"] == "in" and sc["split"] == PLAN["split"] + "_loop" and sc["split_base"] == PLAN["split"]
            for sc in scs))
        rootp = os.path.join(t, "plain", "root")
        n2, _g = K.assemble(os.path.join(t, "plain"), rootp, log=lambda m: None)
        scp = [sc for _f, sc in K.iter_assembled(rootp, [PLAN["split"]])]
        check("no net: records under out/%s, scalars phase 'out', no split_base key (unchanged)" % PLAN["split"],
              n2 == b["n_records"] and len(scp) == n2 and all(sc["phase"] == "out" and sc["split"] == PLAN["split"] and
                                                               "split_base" not in sc for sc in scp) and
              not os.path.isdir(os.path.join(rootp, "in")))
        os.makedirs(os.path.join(rootp, "in", "stale"))
        K.assemble(os.path.join(t, "plain"), rootp, log=lambda m: None)
        check("assemble rebuilds from scratch: a stale in/ folder of the root is removed",
              not os.path.isdir(os.path.join(rootp, "in")))
    finally:
        shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    if not in_git():
        print("SKIP test_n2d3_inloop: no git checkout with %s (reference modules read by git show)" % DATA)
        sys.exit(0)
    no_net_equal()
    with_net()
    no_net_vs_prev()
    select_qphi()
    net_input()
    assemble_mixed()
    pinned_sha()
    loop_layout()
    n_ok = sum(1 for _n, v in OK if v)
    print("test_n2d3_inloop: %d / %d OK" % (n_ok, len(OK)))
    sys.exit(0 if n_ok == len(OK) else 1)
