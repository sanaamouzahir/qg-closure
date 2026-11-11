"""test_n2d3_rescue.py -- laptop tests of the RESCUE job option (N2D3_RESCUE, N2D3_RESCUE_M, N2D3_RESCUE_K1; 11 Nov):
records for the full attempts g10p rejects at q > 1.  numpy toy, the real rhem3 (preset g10p), the real n2d3_core.
    python -B test_n2d3_rescue.py
(1) DEFAULT UNCHANGED: options unset (and N2D3_RESCUE=0) -> the toy step equals the f14eb873 generator (loaded from git):
    every record array byte-equal, every scalar equal, DONE.json equal up to walls / times, assemble meta equal;
(2) option parsing (defaults, bounds, malformed values refused; K1 needs RESCUE);
(3) the production scheme with the rescue wrapper: the step's result (state, fallback flag, every piece's passes) is
    bit-identical to the unwrapped scheme; the full attempt is continued M passes past k0 and then rejected with the
    production exception (kind, k0, q0); non-v3 schemes refused;
(4) toy step with rescue on: the production records (pieces) byte-identical to rescue off (names, arrays, scalars), rescue
    records exist past the reject, flagged, finite, with every extra scalar; labelled by the solve's production target
    (solve_target -> Newton from newton_start, the same u* for every record of the solve; the solve file holds it);
    M = 0 records only the rejecting pass; K1 adds pass 1; an accepted full attempt gives no rescue rows; the n2d3.py
    summary shows the rescue table.
The full-step Newton of the toy goes through a dense FD-Jacobian Newton STUB (the laptop has no jax for rhem3's full
Jacobian); the route around it (solve_target, newton_start, ctx) is the production code."""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_n2d3 as TN  # noqa: E402  (paths + toy; runs nothing at import)
import test_n2d3_lowq as TL  # noqa: E402  (env helper, record / DONE comparisons; runs nothing at import)
import numpy as np  # noqa: E402
import n2d3_core as K  # noqa: E402
import n2d3_names as NM  # noqa: E402
R3 = TN.R3

BUILT = "f14eb873"            # the low-q generator branch this option is built on
REL = "experiments/S5_3d/nn2_data_v3/code/n2d3_core.py"
RENV = (K.RESCUE_ENV, K.RESCUE_M_ENV, K.RESCUE_K1_ENV, K.RESCUE_DMAX_ENV)
ALLENV = RENV + TL.ENVS
check = TN.check
env = TL.env


def unset():
    return env(**{k: None for k in ALLENV})


def old_core():
    src = subprocess.run(["git", "-C", TN.SI, "show", "%s:./%s" % (BUILT, REL)], capture_output=True, check=True).stdout
    m = types.ModuleType("n2d3_core_f14")
    m.__file__ = os.path.join(HERE, "n2d3_core_f14.py")
    exec(compile(src.decode("utf-8"), "n2d3_core_f14", "exec"), m.__dict__)
    return m


CALLS = []


def fd_newton(ts, ctx, key):
    """test stub of newton_exact for the toy: pieces -> the real newton_exact (central differences, no jax); the full
    step -> Newton on u = Psi(u) (Psi = phi_increment, L at u) with a dense forward-difference Jacobian, from ctx's start
    (u_pred = newton_start's state), converged at NEWTON_TOL (1 + |u|) as the production rule"""
    CALLS.append(dict(key=key, kind=ctx["kind"], start_name=ctx.get("start_name"), start_k=ctx.get("start_k"),
                      start=np.array(ctx["u_pred"] if ctx["kind"] == "three" else ctx["uP"], dtype=np.float64)))
    if ctx["kind"] != "three":
        return K.newton_exact(ts, ctx, key)
    S = {k: ctx[k] for k in K.HIST_KEYS}
    h = float(ctx["h"])
    u = np.array(ctx["u_pred"], dtype=np.float64)
    keep = (ts._fcache, ts.o.get("jf"))
    ts._fcache, ts.o["jf"] = None, NM.NEWTON_JF        # J.f exact for this solve only, as newton_exact

    def F(v):
        return ts.phi_increment(S, h, v)[0]
    res = float("inf")
    try:
        for it in range(40):
            r = F(u)
            res = float(np.linalg.norm(r)) / (1.0 + float(np.linalg.norm(u)))
            if res <= NM.NEWTON_TOL:
                return u, dict(converged=True, res=res, its=it, jf=NM.NEWTON_JF, start=ctx.get("start_name"),
                               start_k=ctx.get("start_k"), stub="dense central-difference Newton (test)")
            n = u.size
            e = 1e-5 * (1.0 + float(np.abs(u).max()))
            J = np.empty((n, n))
            for i in range(n):
                du = np.zeros(n)
                du[i] = e
                J[:, i] = (F(u + du) - F(u - du)) / (2.0 * e)
            u = u - np.linalg.solve(J, r)             # J = d(Psi(u) - u) / du
    finally:
        ts._fcache, ts.o["jf"] = keep
    return u, dict(converged=False, res=res, stub="dense central-difference Newton (test)")


def toy(core, out, dt, sid="TOY__N001__s000"):
    keep = TN.K
    TN.K = core
    try:
        return TN.toy_step(out, dt=dt, sid=sid, newton_fn=fd_newton)[0]
    finally:
        TN.K = keep


def rd(out, dn, names):
    return [K.read_scalars(os.path.join(K.step_dir(out, dn["sample"]), f)) for f in names]


# ------------------------------------------------------------------------------------------------ (1) default unchanged
def default_unchanged(O):
    keep_req = NM.NEWTON_POLISH_REQUIRED
    try:
        for label, ctx in (("unset", unset()), ("N2D3_RESCUE=0", env(**dict({k: None for k in ALLENV},
                                                                             **{K.RESCUE_ENV: "0"})))):
            with ctx:
                check("%s: rescue_opts() is None" % label, K.rescue_opts() is None)
                for dt in (0.45, 0.9, 2.0):
                    ta, tb = tempfile.mkdtemp(prefix="rs_new_"), tempfile.mkdtemp(prefix="rs_old_")
                    try:
                        da, db = toy(K, ta, dt), toy(O, tb, dt)
                        ok, why = TL.same_records(K.step_dir(ta, da["sample"]), K.step_dir(tb, db["sample"]), da["records"])
                        sa, sb = TL.strip_done(da), TL.strip_done(db)
                        fa = sorted(os.listdir(K.step_dir(ta, da["sample"])))
                        fb = sorted(os.listdir(K.step_dir(tb, db["sample"])))
                        check("%s, toy dt %g (%s, %d records): records = %s's byte for byte (%s); DONE.json equal; same "
                              "files; no rescue key" % (label, dt, da["outcome"], len(da["records"]), BUILT, why),
                              ok and da["records"] == db["records"] and sa == sb and fa == fb and "rescue" not in da
                              and "rescue" not in da["kept"] and all("rescue_k0" not in s for s in da["solves"]))
                        if dt == 0.9:
                            n1, _ = K.assemble(ta, os.path.join(ta, "root"), log=lambda m: None)
                            n2, _ = O.assemble(tb, os.path.join(tb, "root"), log=lambda m: None)
                            mp = os.path.join("root", "out", "test_rung", "KHr_64", "N0080", "meta.json")
                            ma, mb = json.load(open(os.path.join(ta, mp))), json.load(open(os.path.join(tb, mp)))
                            ma.pop("utc"), mb.pop("utc")
                            check("%s: assemble meta.json = %s's" % (label, BUILT), n1 == n2 > 0 and ma == mb)
                    finally:
                        shutil.rmtree(ta, ignore_errors=True)
                        shutil.rmtree(tb, ignore_errors=True)
    finally:
        NM.NEWTON_POLISH_REQUIRED = keep_req


# ------------------------------------------------------------------------------------------------ (2) parsing
def parsing():
    with unset():
        check("unset -> None", K.rescue_opts() is None)
    with env(**{K.RESCUE_ENV: "1", K.RESCUE_M_ENV: None, K.RESCUE_K1_ENV: None, K.RESCUE_DMAX_ENV: None}):
        check("RESCUE=1 -> M 6, k1 off, dmax 1, pre_cap 8: %s" % K.rescue_opts(),
              K.rescue_opts() == dict(M=6, k1=False, dmax=1.0, pre_cap=8))
    for x, want in (("inf", float("inf")), ("0.5", 0.5), ("1e3", 1e3)):
        with env(**{K.RESCUE_ENV: "1", K.RESCUE_DMAX_ENV: x}):
            check("RESCUE_DMAX=%s accepted" % x, K.rescue_opts()["dmax"] == want)
    for m in ("0", "50", "3"):
        with env(**{K.RESCUE_ENV: "1", K.RESCUE_M_ENV: m}):
            check("RESCUE_M=%s accepted" % m, K.rescue_opts()["M"] == int(m))
    bad = []
    for kw in ({K.RESCUE_ENV: "1", K.RESCUE_M_ENV: "-1"}, {K.RESCUE_ENV: "1", K.RESCUE_M_ENV: "51"},
               {K.RESCUE_ENV: "1", K.RESCUE_M_ENV: "x"}, {K.RESCUE_ENV: "2"}, {K.RESCUE_ENV: "yes"},
               {K.RESCUE_ENV: None, K.RESCUE_K1_ENV: "1"}, {K.RESCUE_ENV: "1", K.RESCUE_K1_ENV: "2"},
               {K.RESCUE_ENV: "1", K.RESCUE_DMAX_ENV: "0"}, {K.RESCUE_ENV: "1", K.RESCUE_DMAX_ENV: "-1"},
               {K.RESCUE_ENV: "1", K.RESCUE_DMAX_ENV: "nan"}, {K.RESCUE_ENV: "1", K.RESCUE_DMAX_ENV: "x"}):
        with env(**dict({k: None for k in RENV}, **kw)):
            try:
                K.rescue_opts()
                bad.append(kw)
            except ValueError:
                pass
    check("malformed options refused (ValueError); K1 without RESCUE refused: accepted %s" % bad, not bad)


# ------------------------------------------------------------------------------------------------ (3) the scheme wrapper
def scheme_setup(dt):
    prob = TN.TB.ToyProb()
    lev = [TN.TB.u0_of(prob.n)]

    def rk4(u, h, m=64):
        k = h / m
        for _ in range(m):
            a1 = prob.f(u, 0)
            a2 = prob.f(u + 0.5 * k * a1, 0)
            a3 = prob.f(u + 0.5 * k * a2, 0)
            a4 = prob.f(u + k * a3, 0)
            u = u + k / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        return u
    for _ in range(2):
        lev.append(rk4(lev[-1], dt))
    o = dict(R3.RULES_G7, preset="g10p", warm_start="off", fallback_schedule="halves", substep_net="off")
    return prob, o, lev


def run_scheme(dt, M=None, hook=False, preset="g10p", dmax=float("inf")):
    prob, o, lev = scheme_setup(dt)
    o["preset"] = preset
    sch = R3.RHEM3(prob, **o)
    S, _ = sch.exact_history(lev[0], lev[1], lev[2], 0.0, dt)
    rx = K.install_rescue(sch, M, dmax) if M is not None else None
    col = None
    if hook:
        col = K.Collector(np.array, budget=10 ** 9, rescue=(dict(M=M, k1=True, pre_cap=8, rx=rx) if rx else None))
        sch.pass_hook = col
    err = None
    try:
        S2, rec = sch.step(S, dt)
    except R3.StepFail as ex:
        S2, rec, err = None, None, str(ex)
    if col is not None:
        col.finish()
    return dict(S2=S2, rec=rec, err=err, rx=rx, col=col, sch=sch)


def scheme_wrapper():
    for dt in (0.9, 1.5, 2.0, 3.0):
        a = run_scheme(dt)
        for M in (0, 3, 6):
            b = run_scheme(dt, M=M)
            same = (a["err"] == b["err"] and a["S2"] is not None and b["S2"] is not None and
                    all(np.array_equal(np.asarray(a["S2"][k]), np.asarray(b["S2"][k])) for k in ("u", "f", "Jf")) and
                    a["rec"].get("substep_fallback") == b["rec"].get("substep_fallback"))
            att = b["rx"]["attempts"]
            check("dt %g M %d: the wrapped production step = the unwrapped one bit for bit (u, f, Jf; fallback %s); attempt "
                  "k0 %s, extra passes %s, end '%s'" % (dt, M, b["rec"].get("substep_fallback"),
                                                        [x["k0"] for x in att], [x["n_extra"] for x in att],
                                                        att[0]["end"] if att else None),
                  same and len(att) == 1 and att[0]["k0"] == 2 and att[0]["n_extra"] <= M and att[0]["end"])
        # with the Collector attached (never stopping): every piece's pass log identical, the full attempt longer
        ah, bh = run_scheme(dt, hook=True), run_scheme(dt, M=6, hook=True)
        pa = [(s["kind"], s["status"], s["reason"], [(p["k"], p["q"], p["D_over_nu"]) for p in s["passes"]])
              for s in ah["col"].solves if s["kind"] == "piece"]
        pb = [(s["kind"], s["status"], s["reason"], [(p["k"], p["q"], p["D_over_nu"]) for p in s["passes"]])
              for s in bh["col"].solves if s["kind"] == "piece"]
        fa = [s for s in ah["col"].solves if s["kind"] == "full"][0]
        fb = [s for s in bh["col"].solves if s["kind"] == "full"][0]
        a0 = bh["rx"]["attempts"][0]
        ks = [r["k"] for r in fb["rescue"]]
        check("dt %g with the Collector: %d pieces, every piece's passes / status identical; full attempt %d -> %d passes; "
              "rescue rows k %s (k0 %d, end '%s')" % (dt, len(pa), len(fa["passes"]), len(fb["passes"]), ks, a0["k0"],
                                                      a0["end"]),
              pa == pb and len(pa) > 0 and np.array_equal(ah["S2"]["u"], bh["S2"]["u"]) and
              len(fb["passes"]) == len(fa["passes"]) + a0["n_extra"] and fb["rescue_k0"] == a0["k0"] and
              ks == list(range(1, a0["k0"] + a0["n_extra"] + 1)) and fb["status"] == "diverged")
        # the failure message the fallback sees: production's (kind, k0, q0)
        st = bh["sch"]._last_st["attempts"][-1]
        check("dt %g: the rejected attempt's log reads as production (reason %s, pass k0 test %s; rescue passes flagged)"
              % (dt, st["reason"], st["passes"][a0["k0"]]["test"]),
              st["reason"] == "rate_gt1" and st["passes"][a0["k0"]]["test"] == "rate_gt1" and
              all(e_.get("rescue") for e_ in st["passes"][a0["k0"] + 1:]))
    # the blow-up guard (dmax): the window ends at the first |d_k| / nu > dmax; production unchanged
    for dt, dmax in ((1.5, 1.0), (2.0, 1.0), (0.9, 1e-30)):
        a, b = run_scheme(dt), run_scheme(dt, M=6, hook=True, dmax=dmax)
        a0 = b["rx"]["attempts"][0]
        fb = [s for s in b["col"].solves if s["kind"] == "full"][0]
        dn = [p["D_over_nu"] for p in fb["passes"]]
        check("dmax %g, dt %g: window ends '%s' after %d extra passes; every pass before the last has |d|/nu <= dmax "
              "(%s); step bit-identical" % (dmax, dt, a0["end"], a0["n_extra"], ["%.2g" % x for x in dn]),
              "blow-up guard" in a0["end"] and all(x <= dmax for x in dn[a0["k0"]:-1]) and dn[-1] > dmax and
              np.array_equal(a["S2"]["u"], b["S2"]["u"]) and a0["n_extra"] < 6)
    prob, o, lev = scheme_setup(0.9)
    o["preset"] = "g10"
    try:
        K.install_rescue(R3.RHEM3(prob, **o), 6)
        ok = False
    except ValueError:
        ok = True
    check("install_rescue refuses a scheme without stop rule v3 (preset g10)", ok)
    # the wrapper raises the production exception exactly
    prob, o, lev = scheme_setup(0.9)
    sch = R3.RHEM3(prob, **o)
    rx = K.install_rescue(sch, 4)
    got = {}
    orig = R3.RHEM3._passes_g7

    def spy(self, *a, **kw):
        try:
            return orig(self, *a, **kw)
        except R3._Reject as ex:
            got.update(kind=ex.kind, k=ex.k, rate=ex.rate)
            raise
    R3.RHEM3._passes_g7 = spy
    try:
        S, _ = sch.exact_history(lev[0], lev[1], lev[2], 0.0, 0.9)
        sch.step(S, 0.9)
    finally:
        R3.RHEM3._passes_g7 = orig
    a0 = rx["attempts"][0]
    check("the wrapped attempt raises _Reject(%s, %s, %s) = (kind0, k0, q0) after %d extra passes" % (
        got.get("kind"), got.get("k"), got.get("rate"), a0["n_extra"]),
        got.get("kind") == "rate_gt1" and got.get("k") == a0["k0"] == 2 and got.get("rate") == a0["q0"] and a0["n_extra"] == 4)


# ------------------------------------------------------------------------------------------------ (4) toy end to end
KEYS = ("rescue", "rescue_class", "q_phi", "q_D", "q_d", "pass_index", "attempt_kind", "k_reject", "q_reject",
        "past_production_reject", "at_production_reject", "max_abs_d_f", "max_abs_d_prev_f", "n_fields", "label_route",
        "label_ok", "label_status", "rescue_M", "rescue_end", "rescue_n_extra")


def toy_rescue():
    keep_req = NM.NEWTON_POLISH_REQUIRED
    try:
        for dt in (0.9, 1.5, 2.0, 3.0):
            toff, ton = tempfile.mkdtemp(prefix="rs_off_"), tempfile.mkdtemp(prefix="rs_on_")
            try:
                with unset():
                    doff = toy(K, toff, dt)
                with env(**{K.RESCUE_ENV: "1", K.RESCUE_M_ENV: None, K.RESCUE_K1_ENV: None}):
                    del CALLS[:]
                    don = toy(K, ton, dt)
                    calls = list(CALLS)
                prod = don["records"][:len(doff["records"])]
                ok, why = TL.same_records(K.step_dir(toff, doff["sample"]), K.step_dir(ton, don["sample"]), doff["records"])
                pon = [s for s in don["solves"] if s["kind"] == "piece"]
                poff = [s for s in doff["solves"] if s["kind"] == "piece"]
                check("dt %g: production records (%d, pieces) byte-identical with rescue on (%s); same names first; piece "
                      "solves' logs identical; outcome '%s'" % (dt, len(doff["records"]), why, don["outcome"]),
                      ok and prod == doff["records"] and pon == poff and don["outcome"] == doff["outcome"] and
                      don["kept"]["piece"] == doff["kept"]["piece"] and don["kept"]["full"] == doff["kept"]["full"])
                rz = don["rescue"]
                rr = rd(ton, don, rz["records"])
                if dt >= 2.0:     # the toy's full step has no root reachable from the predictor (iterates blow up)
                    rdp = [x for x in don["dropped"] if x.get("rescue")]
                    check("dt %g: Newton from the predictor does not converge (attempt %s) -> every rescue row dropped "
                          "with the production reason (%s), no rescue record, no non-converged label" % (
                              dt, [(a["k0"], a["n_extra"], a["end"]) for a in rz["attempts"]],
                              [x["reason"][:40] for x in rdp]),
                          rz["n_records"] == 0 and rz["n_rows"] > 0 and len(rdp) == 1 and rdp[0]["n"] == rz["n_rows"] and
                          "not converged" in rdp[0]["reason"] and don["records"] == doff["records"])
                    continue
                past = [r for r in rr if r["past_production_reject"]]
                check("dt %g: rescue records %d (rows %d, dropped %d), past the reject %d, M 6, attempts %s" % (
                    dt, rz["n_records"], rz["n_rows"], rz["n_dropped"], len(past),
                    [(a["k0"], a["n_extra"], a["end"]) for a in rz["attempts"]]),
                    rz["n_records"] > 0 and past and rz["records"] == don["records"][len(doff["records"]):] and
                    rz["n_records"] + rz["n_dropped"] == rz["n_rows"] and rz["M"] == 6)
                check("dt %g: every rescue record flagged, all extra keys, q_phi = q_D = q_d = q_clean, pass_index = k >= 2, "
                      "full attempt, past <=> k > k0 (q_phi %s)" % (dt, ["%.3g" % r["q_phi"] for r in rr]),
                      all(all(k in r for k in KEYS) and r["rescue"] is True and r["attempt_kind"] == "full" and
                          r["kind_v3"] == "full" and r["q_phi"] == r["q_D"] == r["q_d"] == r["q_clean"] and
                          r["pass_index"] == r["k"] >= 2 and r["past_production_reject"] == (r["k"] > r["k_reject"]) and
                          r["at_production_reject"] == (r["k"] == r["k_reject"]) for r in rr))
                check("dt %g: the rejecting pass recorded with q > 1 (k0 %s, q %s)" % (
                    dt, [r["k"] for r in rr if r["at_production_reject"]],
                    [r["q_phi"] for r in rr if r["at_production_reject"]]),
                    any(r["at_production_reject"] and r["q_phi"] > 1.0 and r["rescue_class"] == "reject_pass" for r in rr))
                fin = True
                d = K.step_dir(ton, don["sample"])
                for f in rz["records"]:
                    with np.load(os.path.join(d, f)) as z:
                        fin &= all(np.all(np.isfinite(z[a])) for a in z.files if a != "_scalars")
                        sd = np.asarray(z["sd"], dtype=np.float64).ravel()
                    sc = K.read_scalars(os.path.join(d, f))
                    fin &= np.allclose(sd, sc["max_abs_d_f"], rtol=1e-12, atol=0)
                check("dt %g: every rescue record finite (x19, raw4, sd, su, y_fd, y_fd_tight); max_abs_d_f = sd" % dt, fin)
                # labels: the production route for a diverged solve, from newton_start, one u* per solve
                fsol = [s for s in don["solves"] if s.get("rescue_k0") is not None]
                tg = don["targets"][str(fsol[0]["id"])]
                fc = [c for c in calls if c["kind"] == "three"]
                check("dt %g: the rescued full solve's label = solve_target's diverged route (%s), Newton started from "
                      "newton_start (%s, k %s) as production (no useful pass -> the predictor)" % (
                          dt, tg.get("route"), fc[0]["start_name"] if fc else None, fc[0]["start_k"] if fc else None),
                      len(fsol) == 1 and fsol[0]["status"] == "diverged" and tg["route"].startswith("newton_exact+") and
                      len(fc) == 1 and fc[0]["start_name"] == "predictor" and fc[0]["start_k"] == 0 and
                      all(r["target_route"] == tg["route"] == r["label_route"] and r["label_ok"] for r in rr))
                z = np.load(os.path.join(d, "solve_%03d.npz" % fsol[0]["id"]))
                yok = True
                for f in rz["records"]:
                    with np.load(os.path.join(d, f)) as zz:
                        sc = K.read_scalars(os.path.join(d, f))
                        yok &= sc["solve_id"].endswith("solve%03d" % fsol[0]["id"])
                        yok &= sc["e_k_over_nu"] > 0 and np.isfinite(sc["q_exact"])
                check("dt %g: one solve file (u*) for the rescued solve; every rescue record names that solve; label is a "
                      "fixed point of the scheme map (|Psi(u*) - u*| / nu = %.1e)" % (
                          dt, fixed_point_res(dt, z["ustar"], fsol[0])), yok and fixed_point_res(dt, z["ustar"], fsol[0])
                      < 1e-9)
                K.assemble(ton, os.path.join(ton, "root"), log=lambda m: None)
                n_as = sum(1 for _ in K.iter_assembled(os.path.join(ton, "root"), ("test_rung",)))
                check("dt %g: assemble takes production + rescue records (%d)" % (dt, n_as), n_as == len(don["records"]))
            finally:
                shutil.rmtree(toff, ignore_errors=True)
                shutil.rmtree(ton, ignore_errors=True)
        # M = 0: the rejecting pass only (production untouched); K1: pass 1 too
        t = tempfile.mkdtemp(prefix="rs_m0_")
        try:
            with env(**{K.RESCUE_ENV: "1", K.RESCUE_M_ENV: "0", K.RESCUE_K1_ENV: None}):
                dn = toy(K, os.path.join(t, "a"), 0.9)
            rr = rd(os.path.join(t, "a"), dn, dn["rescue"]["records"])
            check("M 0: rescue records = the rejecting pass only (k %s, past %s)" % (
                [r["k"] for r in rr], [r["past_production_reject"] for r in rr]),
                [r["k"] for r in rr] == [2] and not any(r["past_production_reject"] for r in rr))
            with env(**{K.RESCUE_ENV: "1", K.RESCUE_M_ENV: "3", K.RESCUE_K1_ENV: "1"}):
                dn = toy(K, os.path.join(t, "b"), 0.9)
            rr = rd(os.path.join(t, "b"), dn, dn["rescue"]["records"])
            check("K1, M 3: pass 1 added (class pass1), then k0 .. k0 + 3: k %s, classes %s" % (
                [r["k"] for r in rr], [r["rescue_class"] for r in rr]),
                [r["k"] for r in rr] == [1, 2, 3, 4, 5] and rr[0]["rescue_class"] == "pass1" and
                not rr[0]["past_production_reject"] and all(np.isfinite(r["q_phi"]) for r in rr))
            with env(**{K.RESCUE_ENV: "1", K.RESCUE_M_ENV: None, K.RESCUE_K1_ENV: "1"}):
                dn = toy(K, os.path.join(t, "c"), 0.45)     # the full attempt converges: nothing to rescue
            with unset():
                dn0 = toy(K, os.path.join(t, "d"), 0.45)
            check("an accepted full attempt (dt 0.45, '%s'): no rescue rows, records = rescue off (%d)" % (
                dn["outcome"], len(dn["records"])),
                dn["rescue"]["n_rows"] == 0 and dn["records"] == dn0["records"] and
                TL.same_records(K.step_dir(os.path.join(t, "c"), dn["sample"]),
                                K.step_dir(os.path.join(t, "d"), dn0["sample"]), dn0["records"])[0])
            # the driver's summary (no jax): the rescue table
            import n2d3 as N2
            with env(**{"N2D3_OUT": os.path.join(t, "b")}):
                N2.summary()
            md = open(os.path.join(t, "b", "md", "N2D3_SUMMARY.md"), encoding="utf-8").read()
            check("n2d3.py summary: the rescue table is written for a rescue run", "## Rescue records" in md)
            with env(**{"N2D3_OUT": os.path.join(t, "d")}):
                N2.summary()
            md = open(os.path.join(t, "d", "md", "N2D3_SUMMARY.md"), encoding="utf-8").read()
            check("n2d3.py summary: no rescue table for a production run", "Rescue" not in md)
        finally:
            shutil.rmtree(t, ignore_errors=True)
    finally:
        NM.NEWTON_POLISH_REQUIRED = keep_req


def fixed_point_res(dt, ustar, s):
    prob, o, lev = scheme_setup(dt)
    sch = R3.RHEM3(prob, **o)
    S, _ = sch.exact_history(lev[0], lev[1], lev[2], 0.0, dt)
    d = sch.phi_increment(S, float(s["h"]), np.asarray(ustar, dtype=np.float64))[0]
    return float(prob.norm(d)) / float(s["nu"])


def main():
    O = old_core()
    default_unchanged(O)
    parsing()
    scheme_wrapper()
    toy_rescue()
    n_ok = sum(1 for _n, c in TN.OK if c)
    print("test_n2d3_rescue: %d / %d OK" % (n_ok, len(TN.OK)))
    return 0 if n_ok == len(TN.OK) else 1


if __name__ == "__main__":
    sys.exit(main())
