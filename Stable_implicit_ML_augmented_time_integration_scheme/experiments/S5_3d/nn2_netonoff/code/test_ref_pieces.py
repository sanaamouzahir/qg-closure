"""test_ref_pieces.py -- laptop tests of task R (ref_pieces.py), numpy only (no jax, no solver).
  (1) the reference code path: integrators.baseline.rk3 (the RefSweep step, unjitted) through rk3_reference on a toy ODE
      with a known solution; substep counts / sizes (h_RK3/4 exactly on the quarter grid); RK3 order 3 (h/4 vs h/8 ~ 8)
  (2) the Hermite weights: closed form == the definition (generic solve) for r = 1, 2 (and 0.5, 3, 4); on polynomials
      with a known 4th derivative gamma = h^4 N''''/24 (L = 0 and L != 0), degree 5 gives the node-sum rule; the 1/30:
      the one-step member at x = 0 (2-point Hermite rule) has local error (h/30) gamma exactly on N = t^4
  (3) resumability: the piece loop with a fault after 2 pieces, rerun computes only the rest, markers unchanged; a
      stale .tmp or a broken marker is not 'done'; an error marker is cleared on success
  (4) plan from fake DONE.json + solve files; the h/8 and stored-grid picks; shard balance
  (5) the fitted law and the lagged rule; the previous accepted level of a saved piece; the saved-step reader (the recorder's
      npz + index.csv layout, nof_core.StepSaver)
Run: python -B test_ref_pieces.py   (exit 0 = all passed)"""
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
for _d in (SI, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import ref_pieces as R  # noqa: E402

FAIL = []


def check(name, ok):
    print("%s %s" % ("PASS" if ok else "FAIL", name), flush=True)
    if not ok:
        FAIL.append(name)


def t_reference():
    from integrators.baseline import rk3 as RK
    lam = -0.7
    f = lambda u: lam * u + np.array([0.0, 1.0]) * np.cos(u[0])        # noqa: E731  (2-vector, nonlinear 2nd comp)
    step = RK.make_rk3(f)
    # counts
    hr = 0.01
    n, sub = R.n_substeps(12.5 * hr, hr)
    check("(1) 12.5 h_RK3 -> 50 substeps of exactly h_RK3/4 (%d, %r)" % (n, sub), n == 50 and sub == hr / 4)
    n, sub = R.n_substeps(5.0 * hr, hr, 8)
    check("(1) h/8: 5 h_RK3 -> 40 substeps of h_RK3/8", n == 40 and sub == hr / 8)
    n, sub = R.n_substeps(7.3 * hr, hr)
    check("(1) off-grid size 7.3 -> ceil(29.2) = 30 equal substeps <= h_RK3/4", n == 30 and abs(sub * 30 - 7.3 * hr) < 1e-15
          and sub <= hr / 4)
    # the path vs a closed form: u' = lam u (first component)
    u0 = np.array([1.3, 0.2])
    h = 40 * hr
    ex0 = 1.3 * math.exp(lam * h)
    u4, n4, _ = R.rk3_reference(step, u0, h, hr, 4)
    u8, n8, _ = R.rk3_reference(step, u0, h, hr, 8)
    e4, e8 = abs(u4[0] - ex0), abs(u8[0] - ex0)
    check("(1) rk3_reference = the RefSweep step march: %d / %d substeps, errors %.2e / %.2e, ratio %.2f (RK3: ~8)" % (
        n4, n8, e4, e8, e4 / e8), n4 == 160 and n8 == 320 and 7.0 < e4 / e8 < 9.0)
    um = u0.copy()
    for _ in range(160):
        um = RK.ssp_rk3_step(f, um, hr / 4)
    check("(1) bit-identical to marching the step by hand", np.array_equal(um, u4))


def _gamma_scalar(r, h, t0, N, Nd):
    """gamma from N values (L = 0: f = N, J.f = dN/dt) via hermite_parts with u = 0"""
    w = R.hermite_weights(r)
    fm, f0, f1 = N(t0 - r * h), N(t0), N(t0 + h)
    a_f, a_u = R.hermite_parts(w, h, 0.0, 0.0, 0.0, fm, f0, f1, Nd(t0), Nd(t0 + h))
    return a_f


def t_hermite():
    for r in (1.0, 2.0, 0.5, 3.0, 4.0):
        a, b = R.hermite_weights(r), R.hermite_weights_generic(r)
        check("(2) closed-form weights == definition, r = %g (max diff %.1e)" % (r, max(abs(a[k] - b[k]) for k in a)),
              all(abs(a[k] - b[k]) <= 1e-12 * max(1.0, abs(b[k])) for k in a))
    w1, w2 = R.hermite_weights(1), R.hermite_weights(2)
    check("(2) r = 1: Nm/4 + N0 + D0 - 5/4 N1 + D1/2", all(abs(w1[k] - v) < 1e-15 for k, v in
                                                         dict(Nm=0.25, N0=1.0, D0=1.0, N1=-1.25, D1=0.5).items()))
    check("(2) r = 2: Nm/36 + 3/4 N0 + D0/2 - 7/9 N1 + D1/3", all(abs(w2[k] - v) < 1e-15 for k, v in
                                                                dict(Nm=1 / 36, N0=0.75, D0=0.5, N1=-7 / 9,
                                                                     D1=1 / 3).items()))
    # quartic N(t) with known 4th derivative, arbitrary t0, h
    c = [0.3, -1.1, 0.7, 2.0, -3.5]                      # N = sum c_k (t - 1)^k, N'''' = 24 c_4
    N = lambda t: sum(ck * (t - 1.0) ** k for k, ck in enumerate(c))                      # noqa: E731
    Nd = lambda t: sum(k * ck * (t - 1.0) ** (k - 1) for k, ck in enumerate(c) if k)      # noqa: E731
    for r in (1.0, 2.0):
        for h in (0.1, 0.0123):
            g = _gamma_scalar(r, h, 1.37, N, Nd)
            want = h ** 4 * 24 * c[4] / 24
            check("(2) quartic, r = %g, h = %g: gamma = h^4 N''''/24 (%.6e vs %.6e)" % (r, h, g, want),
                  abs(g - want) <= 1e-9 * abs(want))
    # constants .. cubics give 0
    Nc = lambda t: 2.0 - t + 0.5 * t ** 3                                                 # noqa: E731
    Ncd = lambda t: -1.0 + 1.5 * t ** 2                                                   # noqa: E731
    check("(2) cubic N -> gamma = 0", all(abs(_gamma_scalar(r, 0.05, 0.4, Nc, Ncd)) < 1e-9 for r in (1.0, 2.0)))
    # degree 5 in s: dd of s^5 = sum of nodes = 2 - r
    for r in (1.0, 2.0):
        h = 0.2
        g = _gamma_scalar(r, h, 0.0, lambda t: (t / h) ** 5, lambda t: 5 * (t / h) ** 4 / h)
        check("(2) N = s^5, r = %g: gamma = 2 - r (%.12f)" % (r, g), abs(g - (2.0 - r)) < 1e-10)
    # L != 0 (scalar L = lam): u quartic, f = u', J.f = u''; N = u' - lam u, N'''' = -lam u'''' = -24 lam a4
    lam, a = -3.0, [0.2, 0.5, -0.4, 1.1, 0.8]
    u = lambda t: sum(ak * t ** k for k, ak in enumerate(a))                                         # noqa: E731
    du = lambda t: sum(k * ak * t ** (k - 1) for k, ak in enumerate(a) if k)                          # noqa: E731
    ddu = lambda t: sum(k * (k - 1) * ak * t ** (k - 2) for k, ak in enumerate(a) if k > 1)           # noqa: E731
    for r in (1.0, 2.0):
        h, t0 = 0.07, 0.9
        w = R.hermite_weights(r)
        a_f, a_u = R.hermite_parts(w, h, u(t0 - r * h), u(t0), u(t0 + h), du(t0 - r * h), du(t0), du(t0 + h),
                                   ddu(t0), ddu(t0 + h))
        g = a_f - lam * a_u
        want = h ** 4 * (-24 * lam * a[4]) / 24
        check("(2) L != 0, r = %g: gamma = a_f - L a_u = h^4 N''''/24 (%.6e vs %.6e)" % (r, g, want),
              abs(g - want) <= 1e-9 * abs(want))
    # the 1/30: at x = 0 the one-step member is the 2-point Hermite rule u1 = u0 + h/2 (f0 + f1) + h^2/12 (f0' - f1');
    # on u' = N(t) = t^4 its local error exact - rule = h^5/30 = (h/30) gamma
    h = 0.3
    exact = h ** 5 / 5
    rule = h / 2 * (0.0 + h ** 4) + h * h / 12 * (0.0 - 4 * h ** 3)
    g = _gamma_scalar(1.0, h, 0.0, lambda t: t ** 4, lambda t: 4 * t ** 3)
    e0, e1 = R.hermite_estimate(h, np.array([g]), lambda v: float(np.linalg.norm(v)), einv=lambda v: v)
    check("(2) 1/30: Hermite-rule local error %.6e == (h/30)|gamma| %.6e (E = 1 at x = 0: E-variant equal)" % (
        exact - rule, e0), abs((exact - rule) - e0) < 1e-15 and e1 == e0)


def t_resume():
    d = tempfile.mkdtemp()
    try:
        items = [dict(key="k%d" % i, v=float(i)) for i in range(5)]
        calls = []

        def work_fail(it):
            calls.append(it["key"])
            if len(calls) == 3:
                raise RuntimeError("injected fault")
            return dict(e=it["v"] ** 2)
        rc, cnt = R.run_loop(items, d, "reduced", "KHr_64", work_fail, log=lambda m: None)
        check("(3) first pass: 4 done, 1 failed (rc %d, %s)" % (rc, cnt), rc == 1 and cnt["done"] == 4 and cnt["failed"] == 1)
        errp = R.marker_path(d, "reduced", "KHr_64", "k2").replace(".json", ".err.json")
        check("(3) the failed piece left an err marker, no done marker", os.path.exists(errp) and
              not R.is_done(d, "reduced", "KHr_64", "k2"))
        before = {it["key"]: open(R.marker_path(d, "reduced", "KHr_64", it["key"])).read() for it in items
                  if it["key"] != "k2"}
        calls.clear()
        rc, cnt = R.run_loop(items, d, "reduced", "KHr_64", lambda it: (calls.append(it["key"]), dict(e=it["v"] ** 2))[1],
                             log=lambda m: None)
        check("(3) rerun computes only the missing piece (%s)" % calls, calls == ["k2"] and rc == 0 and cnt["done_before"] == 4)
        check("(3) earlier markers untouched", all(open(R.marker_path(d, "reduced", "KHr_64", k)).read() == v
                                                   for k, v in before.items()))
        check("(3) err marker cleared on success", not os.path.exists(errp) and R.is_done(d, "reduced", "KHr_64", "k2"))
        # a broken marker / a stray tmp is not done
        bp = R.marker_path(d, "reduced", "KHr_64", "k9")
        open(bp, "w").write('{"ok": tr')
        open(bp + ".tmp.123", "w").write("{}")
        check("(3) a truncated marker is not done", not R.is_done(d, "reduced", "KHr_64", "k9"))
        rc, cnt = R.run_loop([dict(key="k9")], d, "reduced", "KHr_64", lambda it: dict(e=float("nan"), finite=False),
                             log=lambda m: None)
        check("(3) a non-finite result -> rc 3, marker written, flagged", rc == 3 and cnt["nonfinite"] == 1)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _fake_run(d):
    """two steps of KH (N 20) and one of TGV with piece solves; one kept piece without a solve file"""
    steps = os.path.join(d, "steps")
    hr = 3.834593551573516e-4
    mk = []
    for sid, case, N, step, cst, pcs in (
            ("KHr_64__N020__s000", "KHr_64", 20, 0, 300.0, [(1, 0, 50, 0.0, "diverged", 1), (2, 1, 25, 0.0, "converged", 2),
                                                             (3, 1, 25, 25.0, "converged", 0)]),
            ("KHr_64__N020__s002", "KHr_64", 20, 2, 500.0, [(1, 0, 50, 0.0, "converged", 3), (2, 0, 50, 50.0, "converged", 1)]),
            ("TGVL_64__N025__s001", "TGVL_64", 25, 1, 400.0, [(1, 0, 40, 0.0, "converged", 2), (2, 0, 40, 40.0, "converged", 1)])):
        sd = os.path.join(steps, sid)
        os.makedirs(sd)
        t_n = 1.6 + cst * hr
        solves = [dict(id=0, kind="full", depth=None, h=100 * hr, t0=None, nu=1.6, status="diverged", kept=2)]
        for (i, dep, size, off, st, kept) in pcs:
            solves.append(dict(id=i, kind="piece", depth=dep, h=size * hr, t0=t_n + off * hr, nu=1.6, status=st,
                               reason=None, npass=4, kept=kept))
            if kept and not (sid.endswith("s002") and i == 2):
                np.savez(os.path.join(sd, "solve_%03d.npz" % i), un=np.zeros(3), ustar=np.ones(3))
        open(os.path.join(sd, "solve_000.npz"), "w").write("full")
        json.dump(dict(sample=sid, plan=dict(case=case, N=N, step=step, c_start=cst, M=2000.0 / N, t_map=str(t_n)),
                       solves=solves), open(os.path.join(sd, "DONE.json"), "w"))
        mk.append(sid)
    return steps


def t_plan():
    d = tempfile.mkdtemp()
    try:
        pl = R.build_plan(_fake_run(d))
        keys = [p["key"] for p in pl["pieces"]]
        check("(4) plan: piece solves with a file only (%d: %s)" % (len(keys), keys), len(keys) == 5 and
              "KHr_64__N020__s000__s003" not in keys and not any(k.endswith("s000") for k in keys))
        check("(4) plan: the kept piece without a file is listed (%s)" % pl["kept_without_file"],
              pl["kept_without_file"] == ["KHr_64__N020__s002__s002"])
        check("(4) check A picks <= 5 per case, sizes spread (%s)" % pl["h8"], 1 <= len(pl["h8"]) <= 10 and
              len(set(pl["h8"])) == len(pl["h8"]))
        check("(4) check B: depth-0 pieces at t_n only (%s)" % pl["refcheck"],
              all(k.endswith("__s001") for k in pl["refcheck"]) and len(pl["refcheck"]) == 3)
        sh = [R.shard_of(pl["pieces"], i, 2, cost=lambda p: p["h"]) for i in range(2)]
        check("(4) shards partition the pieces", sorted(p["key"] for s in sh for p in s) == sorted(keys))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t_law_lag():
    C, src = R.c_law("KHr_64", 1500.0)
    check("(5) law: KH c 1500 median of near triples (%.3g, %s) in the 1.2-1.6k band ~2.2e-15" % (C, src),
          1.8e-15 < C < 2.6e-15 and "within" in src)
    C2, src2 = R.c_law("TGVL_64", 5000.0)
    check("(5) law: no triple near -> case median (%s)" % src2, "case median" in src2)
    rows = [dict(key="a", sid="s0", case="KHr_64", h=2.0, h_rk3=0.1, c_law_at=1500.0, e=3.0),
            dict(key="b", sid="s0", case="KHr_64", h=1.0, h_rk3=0.1, c_law_at=1500.0, e=None),
            dict(key="c", sid="s2", case="KHr_64", h=1.0, h_rk3=0.1, c_law_at=1500.0, e=0.2)]
    R.add_law_lag(rows, "e")
    check("(5) lag: previous piece WITH a value, rescaled (h/h_prev)^5 (%.6g)" % rows[2]["e_lag"],
          abs(rows[2]["e_lag"] - 3.0 / 32) < 1e-15 and rows[2]["lag_src"] == "a" and rows[2]["lag_same_step"] is False)
    check("(5) law: e_law = C (h/h_RK3)^5", abs(rows[0]["e_law"] - rows[0]["C_law"] * 20 ** 5) < 1e-25 and
          rows[0]["e_lag"] is None)
    # previous accepted level
    mac = dict(t_n=1.0, dt=0.4, u_m="U_m")
    acc = [(1.0, 0.1, "P1", "1"), (1.1, 0.1, "P2", "2")]
    u, t, s = R.prev_level(1.0, 0.2, mac, acc)
    check("(5) piece at t_n -> macro u_(n-1), r = dt/h (%s)" % s, u == "U_m" and abs((1.0 - t) / 0.2 - 2.0) < 1e-12)
    u, t, s = R.prev_level(1.2, 0.1, mac, acc)
    check("(5) piece at 1.2 -> start of the accepted piece ending there (P2, r = 1)", u == "P2" and abs(t - 1.1) < 1e-15)
    u, t, s = R.prev_level(1.35, 0.05, mac, acc)
    check("(5) no accepted level ends at t0 -> none", u is None)


# index.csv exactly as nof_core.StepSaver.end writes it (header = its 'cols'; None -> ''; floats by repr), typed by hand
_INDEX_TXT = """step,t,file,name,role,solve,j,kind,attempt,depth,h,t0,parent,ok,accepted,npass,reason,shape,dtype
7,1.0,step_0007.npz,S_u,macro history S['u'],,,,,,,,,,,,,[4],float64
7,1.0,step_0007.npz,S_um,macro history S['um'],,,,,,,,,,,,,[4],float64
7,1.0,step_0007.npz,out_u,accepted output state of the step,,,,,,,,,,,,,[4],float64
7,1.0,step_0007.npz,s00_u0,initial iterate (full attempt: the predictor; its start state is S_u),41,0,full,main,0,0.4,,,0,0,6,rate_gt1,[4],float64
7,1.0,step_0007.npz,s00_last,last iterate u_k + D_k (failed solve),41,0,full,main,0,0.4,,,0,0,6,rate_gt1,[4],float64
7,1.0,step_0007.npz,s01_u0,piece start state u0,42,1,piece,,0,0.2,1.0,41,0,0,5,piece: pass rate 1.03 > 1,[4],float64
7,1.0,step_0007.npz,s01_uP,piece initial iterate uP,42,1,piece,,0,0.2,1.0,41,0,0,5,piece: pass rate 1.03 > 1,[4],float64
7,1.0,step_0007.npz,s01_last,last iterate u_k + D_k (failed solve),42,1,piece,,0,0.2,1.0,41,0,0,5,piece: pass rate 1.03 > 1,[4],float64
7,1.0,step_0007.npz,s02_u0,piece start state u0,43,2,piece,,1,0.1,1.0,42,1,1,4,floor,[4],float64
7,1.0,step_0007.npz,s02_uP,piece initial iterate uP,43,2,piece,,1,0.1,1.0,42,1,1,4,floor,[4],float64
7,1.0,step_0007.npz,s02_last,last iterate (returned state),43,2,piece,,1,0.1,1.0,42,1,1,4,floor,[4],float64
"""


def t_saved_adapter():
    """the recorder's layout <case>/N<NNNN>/<arm>/saved_states/{step_XXXX.npz, index.csv} (nof_core.StepSaver)"""
    d = tempfile.mkdtemp()
    try:
        for arm in ("A", "A_smoke", "C1"):
            sd = os.path.join(d, "KHr_64", "N0080", arm, "saved_states")
            os.makedirs(sd)
            with open(os.path.join(sd, "index.csv"), "w", newline="", encoding="utf-8") as fh:
                fh.write(_INDEX_TXT.replace("\n", "\r\n"))          # csv.DictWriter writes CRLF
            arrs = dict(S_u=np.ones(4), S_um=np.zeros(4), out_u=3 * np.ones(4), s00_u0=np.ones(4), s00_last=np.ones(4),
                        s01_u0=np.ones(4), s01_uP=2 * np.ones(4), s01_last=np.ones(4), s02_u0=np.ones(4),
                        s02_uP=np.ones(4), s02_last=3 * np.ones(4))
            np.savez(os.path.join(sd, "step_0007.npz"), **arrs)
        it = R.saved_items(d, "KHr_64", "A")
        check("(5) saved adapter: pieces of (case, arm) only, keyed by the recorder's solve id (%s)" % [x["key"] for x in it],
              [x["key"] for x in it] == ["N0080__step_0007__s00042", "N0080__step_0007__s00043"] and
              [x["solve"] for x in it] == [42, 43] and R.saved_items(d, "TGVL_64", "A") == [] and
              len(R.saved_items(d, "KHr_64", "C1")) == 2 and R.saved_items(d, "KHr_64", "B1") == [])
        lay = R.saved_layout(it[0]["sdir"])
        st = lay[7]
        p1, p2, f0 = st["solves"][42], st["solves"][43], st["solves"][41]
        check("(5) saved adapter: typed index (ints, floats, text, empty -> None)",
              st["t"] == 1.0 and st["macro"] == {"u": "S_u", "um": "S_um"} and st["out"] == "out_u" and
              f0["kind"] == "full" and f0["t0"] is None and f0["parent"] is None and f0["attempt"] == "main" and
              p1["parent"] == 41 and p1["accepted"] == 0 and p1["reason"] == "piece: pass rate 1.03 > 1" and
              p2["depth"] == 1 and p2["accepted"] == 1 and p2["h"] == 0.1 and p2["npass"] == 4 and
              p1["arrays"] == {"u0": "s01_u0", "uP": "s01_uP", "last": "s01_last"} and f0["arrays"] == {
                  "u0": "s00_u0", "last": "s00_last"})
        check("(5) saved adapter: step dt = the full attempt's h", R.step_dt(st) == 0.4)
        bad = os.path.join(d, "bad")
        os.makedirs(bad)
        with open(os.path.join(bad, "index.csv"), "w", encoding="utf-8") as fh:
            fh.write(_INDEX_TXT.replace("dtype\n", "dtype,nu\n", 1))
        try:
            R.saved_layout(bad)
            refused = False
        except ValueError:
            refused = True
        check("(5) saved adapter: an index header other than the recorder's columns is refused", refused)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t_report():
    d = tempfile.mkdtemp()
    try:
        steps = _fake_run(d)
        out = os.path.join(d, "out")
        R.wjson(R.refdir(out, "plan_reduced.json"), R.build_plan(steps))
        pl = R.rjson(R.refdir(out, "plan_reduced.json"))
        for p in pl["pieces"]:
            R.wjson(R.marker_path(out, "reduced", p["case"], p["key"]),
                    dict(p, ok=True, h_rk3=3.8e-4, size=p["h"] / 3.8e-4, e_piece=1e-9 * (p["h"] / 3.8e-4 / 25) ** 5,
                         e_over_nu=1e-9, finite=True))
        rc = R.main(["report", "--out", out])
        md = open(R.refdir(out, "report", "REF_PIECES.md"), encoding="utf-8").read()
        check("(4) report (no jax) runs on markers, writes csv + md", rc == 0 and "| KHr_64 | 20 |" in md and
              os.path.exists(R.refdir(out, "report", "reduced_pieces.csv")))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t_check_failures():
    """review F2 / F3: a failed check A (h/4 vs h/8) or a check B mismatch (not bit-exact) -> report rc 5 and a WARNING
    line per failure at the top of REF_PIECES.md; a skipped check B and OK checks -> rc 0, no WARNING"""
    d = tempfile.mkdtemp()
    try:
        out = os.path.join(d, "out")

        def mk(case, key, **kw):
            R.wjson(R.marker_path(out, "checks", case, key), dict(kw, case=case, key=key, ok=True))
        mk("KHr_64", "h8_a", stage="h8", size=10.0, n4=40, n8=80, e8=1e-9, e4=1e-9, d48=1e-11, d48_over_e4=0.01, verdict="OK")
        mk("KHr_64", "refcheck_a", stage="refcheck", u0_bit_exact=True, uref_bit_exact=True)
        mk("TGVL_64", "refcheck_s", stage="refcheck", skipped="size 3.3 not on the quarter-h_RK3 grid")
        rc = R.main(["report", "--out", out])
        md = open(R.refdir(out, "report", "REF_PIECES.md"), encoding="utf-8").read()
        check("(6) checks OK / skipped: report rc 0, no WARNING (rc %d)" % rc, rc == 0 and "WARNING" not in md)
        mk("KHr_64", "h8_b", stage="h8", size=20.0, n4=80, n8=160, e8=1e-9, e4=1e-9, d48=5e-10, d48_over_e4=0.5, verdict="REFERENCE NOT CONVERGED ENOUGH")
        mk("TGVL_64", "refcheck_b", stage="refcheck", u0_bit_exact=True, uref_bit_exact=False, uref_vs_sweep_maxabs=3e-15)
        rc = R.main(["report", "--out", out])
        md = open(R.refdir(out, "report", "REF_PIECES.md"), encoding="utf-8").read().splitlines()
        w = [x for x in md if x.startswith("WARNING:")]
        check("(6) failed check A + check B mismatch: report rc %d (5), WARNING lines at the top %s" % (rc, w),
              rc == R.RC_CHECK == 5 and len(w) == 2 and md.index(w[0]) == 2 and "h8_b" in w[0] + w[1] and
              "refcheck_b" in w[0] + w[1])
        check("(6) per-case failures (the run's rc): KH 1, TGV 1, all 2",
              len(R.check_failures(out, "KHr_64")) == 1 and len(R.check_failures(out, "TGVL_64")) == 1 and
              len(R.check_failures(out)) == 2)
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for t in (t_reference, t_hermite, t_resume, t_plan, t_law_lag, t_saved_adapter, t_report, t_check_failures):
        try:
            t()
        except Exception as ex:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            check("%s raised %s" % (t.__name__, ex), False)
    print("ALL PASSED" if not FAIL else "FAILED: %d (%s)" % (len(FAIL), "; ".join(FAIL)), flush=True)
    sys.exit(1 if FAIL else 0)
