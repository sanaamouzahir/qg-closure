"""replay_o4.py -- READ-ONLY replay of the full-dt attempts of the NN2 data v3 reduced set (CHECK1 O4, 12 Nov 2026).

For every sampled step of run_reduced whose FULL-dt attempt has records (v2kind 'att'), net OFF:
  1. the exact history u_(n-2), u_(n-1), u_n by the builder's own RefSweep (n2d3.CaseCtx / prepare, unchanged) and
     rhem3.exact_history (f at the three levels, J.f at u_n);
  2. the full-dt attempt of the production scheme (the builder's make_scheme_net with net 'none' = g10p.make_scheme)
     under a NEW record-only pass hook (KeepAll) that keeps EVERY iterate u_k (float64, device refs); the step is
     stopped at the first fallback piece (n2d3_core.StopStep, as the builder's Collector does);
  3. at each pass k: |d_k| and q_k (the event values), the estimate (3/10) h |alpha(u_k)| with the solver's own code
     (rhem3 alpha_parts kernel + ALPHA3 + HEM3 EWom[0], f / jvp (FD J.f, as production) / ft / Lap, p.norm; L formed
     at u_k = the L of pass k), and the true leftover |u_k - u*| in the solver norm (u* = the stored target root,
     solve_<id>.npz 'ustar');
  4. at the root: (3/10) h |alpha(u*)| with L formed at u*.
Self-check (binding, STOP = rc 9): u_n vs solve_<id>.npz 'un'; |d_k| / nu and q_k at EVERY pass vs the step's DONE.json
pass log; nd and q_clean at the recorded passes vs the records' scalars.  Accepted full attempts (if any) also check the
replayed estimate at the accepted state against the production e_bound (the same code path, so they must agree).
Nothing is written outside --out.  No existing file is changed; nothing here feeds back into the scheme.

  <jax py> -B replay_o4.py run --case KHr_64|TGVL_64 --src <run_reduced> --out <dir> [--limit n]
  <jax py> -B replay_o4.py dry --src <run_reduced> --out <dir>    CPU: DONE.json inventory + groups, the real path up to
                                                                  the GPU check, and the 16^3 wiring case end to end
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
CODE = os.path.join(S5, "nn2_data_v3", "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import n2d3 as DRV  # noqa: E402  (sets the stamped tree first on sys.path; no jax at import)
import n2d3_core as K  # noqa: E402
import n2d3_names as NM  # noqa: E402

TOL_ND_REL = 1.0e-6        # |d_k| / nu, replay vs DONE.json / record (relative)
TOL_Q_ABS = 1.0e-6         # q_k, replay vs DONE.json / record (absolute)
TOL_UN_REL = 1.0e-12       # max |u_n(replay) - u_n(stored)| / max |u_n(stored)|
TOL_EB_REL = 1.0e-9        # accepted attempts: replayed estimate vs production e_bound

PASS_COLS = ("case", "N", "step", "sid", "c0", "M", "dt", "solve_id", "k", "npass", "attempt_status", "attempt_reason",
             "nu", "nd", "q", "act", "test", "D_over_nu_done", "q_done", "nd_reldiff_done", "q_absdiff_done",
             "is_record", "rec_nd", "rec_q_clean", "rec_e_k", "nd_reldiff_rec", "q_absdiff_rec", "e_k_reldiff_rec",
             "est_k", "err_k", "est_star", "est_k_over_est_star")
STEP_COLS = ("case", "N", "step", "sid", "c0", "M", "dt", "outcome", "npass", "npass_done", "n_records_full",
             "un_maxabs_diff", "un_maxabs", "un_bit_exact", "est_star", "err_star_vs_last", "est_acc", "e_bound_prod",
             "max_nd_reldiff", "max_q_absdiff", "check", "wall_levels_s", "wall_attempt_s", "wall_est_s")


def say(msg):
    print("[replay_o4 %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


class KeepAll:
    """record-only pass_hook: keeps EVERY pass of the full-dt attempt (u_k, |d_k|, q, nu, act, test); raises
    n2d3_core.StopStep at the first fallback piece (the full attempt is over; the pieces are not part of O4)"""

    def __init__(self):
        self.begin, self.passes, self.end = None, [], None

    def __call__(self, ev):
        e = ev.get("ev")
        if e == "begin":
            if ev["kind"] == "piece":
                raise K.StopStep("replay_o4: the full attempt is over (first fallback piece)")
            if self.begin is not None:
                raise RuntimeError("replay_o4: a second full attempt in one step")
            self.begin = dict(h=float(ev["h"]), t1=float(ev["t1"]), nu=float(ev["nu"]), u0=ev["u0"])
            return
        if ev.get("kind") != "full":
            return
        if e == "pass":
            if "D" in ev:
                raise RuntimeError("replay_o4: a net acted (net must be off)")
            q = ev.get("q")
            self.passes.append(dict(k=int(ev["k"]), u=ev["u"], nd=float(ev["nd"]), nu=float(ev["nu"]),
                                    q=(None if q is None else float(q)), act=ev.get("act"), test=ev.get("test")))
        elif e == "end":
            self.end = dict(ok=bool(ev.get("ok")), reason=str(ev.get("reason")), u=ev.get("u"))


def est_bound(R3, sch, S, u, Lpt, tn1, h):
    """(3/10) h |alpha(u)|: rhem3 _step_body's embedded estimate (alpha_parts kernel, ALPHA3, EWom[0], p.norm), with
    the scheme's own f / jvp / ft / Lap; L formed at Lpt (production: L of the stopping pass)"""
    sch.setL(Lpt)
    with sch.led.component("est"):
        fu = sch.f(u, tn1)
        Jfu = sch.jvp(u, fu, tn1) + sch.ft(u, tn1)
        a_f, a_u = sch._kern["alpha_parts"](S["fq"], S["fm"], S["f"], S["Jf"], fu, Jfu, S["uq"], S["um"], S["u"], u, h,
                                            R3.ALPHA3)
        alpha = a_f - sch.Lap(a_u)
        return float(R3.HEM3["EWom"][0] * h * sch.p.norm(alpha))


def replay_attempt(sch, hist, t_q, dt, dev, StepFail):
    """exact_history + the step under KeepAll; returns (S, hook, step record or None, outcome)"""
    S, _ = sch.exact_history(dev(hist[0]), dev(hist[1]), dev(hist[2]), float(t_q), float(dt))
    hk = KeepAll()
    sch.pass_hook = hk
    srec = None
    try:
        _S2, srec = sch.step(S, dt)
        outcome = "accepted (fallback)" if srec.get("substep_fallback") else "accepted (full dt)"
    except K.StopStep:
        outcome = "full attempt rejected (replay stopped at the first fallback piece)"
    except StepFail as ex:
        outcome = "step failed: %s" % str(ex)[:200]
    finally:
        sch.pass_hook = None
    return S, hk, srec, outcome


def reldiff(a, b):
    if a is None or b is None:
        return None
    return abs(float(a) - float(b)) / max(abs(float(b)), 1e-300)


def absdiff(a, b):
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return float("inf")
    return abs(float(a) - float(b))


# ------------------------------------------------------------------------------------------------ inventory (no jax)
def full_steps(src, case):
    """[(DONE dict, full solve dict, [record scalars of the full solve])] of the case's steps with full-step records"""
    out = []
    for p in sorted(glob.glob(os.path.join(src, "steps", case + "__*", "DONE.json"))):
        with open(p) as fh:
            dn = json.load(fh)
        if int((dn.get("kept") or {}).get("full", 0)) <= 0:
            continue
        fs = [s for s in dn["solves"] if s["kind"] == "full"]
        if len(fs) != 1:
            raise RuntimeError("%s: %d full solves" % (dn["sample"], len(fs)))
        recs = []
        for rf in dn["records"]:
            sc = K.read_scalars(os.path.join(os.path.dirname(p), rf))
            if sc.get("v2kind") == "att":
                if sc["solve_id"] != "%s/solve%03d" % (dn["sample"], fs[0]["id"]):
                    raise RuntimeError("%s: record %s names solve %s" % (dn["sample"], rf, sc["solve_id"]))
                sc["_file"] = rf
                recs.append(sc)
        if len(recs) != int(dn["kept"]["full"]):
            raise RuntimeError("%s: %d att records, DONE says %d" % (dn["sample"], len(recs), dn["kept"]["full"]))
        out.append((dn, fs[0], recs))
    return out


# ------------------------------------------------------------------------------------------------ one real step
def do_step(cx, dn, fs, recs, R3, wp, ws):
    """replay one step; writes its pass rows and step row; returns True when every binding check passed"""
    np, jnp = cx.np, cx.jnp
    pr = dn["plan"]
    case, sid = cx.case, dn["sample"]
    M, hrk = float(pr["M"]), case.h
    t1 = time.perf_counter()
    hist = []
    for c in (pr["c0"], pr["c0"] + M, pr["c0"] + 2.0 * M):
        u, _src = cx.levels[float(c)] if float(c) in cx.levels else cx.grid.at(c)
        hist.append(u)
    w_lev = time.perf_counter() - t1
    t_q, dt = case.t0 + pr["c0"] * hrk, M * hrk
    sch = DRV.make_scheme_net(cx.G1, cx.H, cx.NJ, case, NM.PRESET, K.net_input("none", NM.PRESET))
    if sch.pass_net is not None:
        raise RuntimeError("replay_o4: the scheme carries a net")
    t1 = time.perf_counter()
    S, hk, srec, outcome = replay_attempt(sch, hist, t_q, dt, jnp.asarray, R3.StepFail)
    w_att = time.perf_counter() - t1
    # ---- stored state of the full solve
    z = np.load(os.path.join(cx.src_steps, sid, "solve_%03d.npz" % fs["id"]))
    un_st, us = np.asarray(z["un"], dtype=np.float64), np.asarray(z["ustar"], dtype=np.float64)
    un_rp = np.array(S["u"], dtype=np.float64)
    un_d = float(np.max(np.abs(un_rp - un_st)))
    un_m = float(np.max(np.abs(un_st)))
    # ---- estimates and true leftover per pass
    t1 = time.perf_counter()
    norm = sch.p.norm
    h, tn1 = hk.begin["h"], hk.begin["t1"]
    us_d = jnp.asarray(us)
    est_star = est_bound(R3, sch, S, us_d, us_d, tn1, h)
    est_acc = None
    if hk.end is not None and hk.end["ok"] and hk.end["u"] is not None:
        est_acc = est_bound(R3, sch, S, hk.end["u"], hk.passes[-1]["u"], tn1, h)
    rows = []
    for ps in hk.passes:
        ps["est"] = est_bound(R3, sch, S, ps["u"], ps["u"], tn1, h)
        ps["err"] = float(norm(ps["u"] - us_d))
    err_last = float(norm(hk.end["u"] - us_d)) if (hk.end and hk.end["u"] is not None) else None
    w_est = time.perf_counter() - t1
    # ---- checks
    done_p = {int(r["k"]): r for r in fs["passes"]}
    rec_k = {int(r["k"]): r for r in recs}
    bad = []
    if un_d > TOL_UN_REL * un_m:
        bad.append("u_n differs: max %.3g (max|u_n| %.3g)" % (un_d, un_m))
    if len(hk.passes) != len(fs["passes"]):
        bad.append("passes: replay %d, DONE %d" % (len(hk.passes), len(fs["passes"])))
    if abs(hk.begin["nu"] - float(fs["nu"])) > TOL_ND_REL * float(fs["nu"]):
        bad.append("nu: replay %.17g, DONE %.17g" % (hk.begin["nu"], fs["nu"]))
    mx_nd, mx_q = 0.0, 0.0
    for ps in hk.passes:
        k = ps["k"]
        dp = done_p.get(k)
        rr = rec_k.get(k)
        nd_rd = reldiff(ps["nd"] / ps["nu"], dp["D_over_nu"]) if dp else None
        q_ad = absdiff(ps["q"], dp["q"]) if dp else None
        if dp is None:
            bad.append("pass %d not in DONE" % k)
        else:
            mx_nd, mx_q = max(mx_nd, nd_rd), max(mx_q, q_ad)
            if not (nd_rd <= TOL_ND_REL and q_ad <= TOL_Q_ABS):
                bad.append("pass %d: |d|/nu %.17g vs %.17g, q %s vs %s" % (k, ps["nd"] / ps["nu"], dp["D_over_nu"],
                                                                         ps["q"], dp["q"]))
        rnd = rq = rek = None
        if rr is not None:
            rnd, rq = reldiff(ps["nd"], rr["nd"]), absdiff(ps["q"], rr["q_clean"])
            rek = reldiff(ps["err"], float(rr["e_k_over_nu"]) * float(rr["nu"]))
            mx_nd, mx_q = max(mx_nd, rnd), max(mx_q, rq)
            if not (rnd <= TOL_ND_REL and rq <= TOL_Q_ABS):
                bad.append("record pass %d: nd %.17g vs %.17g, q %s vs %s" % (k, ps["nd"], rr["nd"], ps["q"],
                                                                             rr["q_clean"]))
        rows.append(dict(case=pr["case"], N=pr["N"], step=pr["step"], sid=sid, c0=pr["c0"], M=M, dt=dt, solve_id=fs["id"],
                         k=k, npass=len(hk.passes), attempt_status=("accepted" if hk.end and hk.end["ok"] else "rejected"),
                         attempt_reason=(hk.end or {}).get("reason"), nu=ps["nu"], nd=ps["nd"], q=ps["q"], act=ps["act"],
                         test=ps["test"], D_over_nu_done=(dp or {}).get("D_over_nu"), q_done=(dp or {}).get("q"),
                         nd_reldiff_done=nd_rd, q_absdiff_done=q_ad, is_record=int(rr is not None),
                         rec_nd=(rr or {}).get("nd"), rec_q_clean=(rr or {}).get("q_clean"),
                         rec_e_k=(float(rr["e_k_over_nu"]) * float(rr["nu"]) if rr else None), nd_reldiff_rec=rnd,
                         q_absdiff_rec=rq, e_k_reldiff_rec=rek, est_k=ps["est"], err_k=ps["err"], est_star=est_star,
                         est_k_over_est_star=ps["est"] / est_star if est_star > 0 else None))
    for k in rec_k:
        if k not in set(ps["k"] for ps in hk.passes):
            bad.append("record pass %d not replayed" % k)
    eb = srec.get("e_bound") if (srec and not srec.get("substep_fallback")) else None
    if est_acc is not None and eb is not None and reldiff(est_acc, eb) > TOL_EB_REL:
        bad.append("accepted: replayed estimate %.17g vs production e_bound %.17g" % (est_acc, eb))
    for r in rows:
        wp.writerow(r)
    ws.writerow(dict(case=pr["case"], N=pr["N"], step=pr["step"], sid=sid, c0=pr["c0"], M=M, dt=dt, outcome=outcome,
                     npass=len(hk.passes), npass_done=len(fs["passes"]), n_records_full=len(recs), un_maxabs_diff=un_d,
                     un_maxabs=un_m, un_bit_exact=int(un_d == 0.0), est_star=est_star, err_star_vs_last=err_last,
                     est_acc=est_acc, e_bound_prod=eb, max_nd_reldiff=mx_nd, max_q_absdiff=mx_q,
                     check=("OK" if not bad else "MISMATCH: " + " | ".join(bad)[:2000]), wall_levels_s=w_lev,
                     wall_attempt_s=w_att, wall_est_s=w_est))
    for ps in hk.passes:
        ps["u"] = None
    del sch
    say("%s: %s; passes %d (DONE %d), records %d, u_n diff %.3g, est* %.4g, max |d| rel diff %.3g, max q diff %.3g, "
        "walls %.1f / %.1f / %.1f s -> %s" % (sid, outcome, len(hk.passes), len(fs["passes"]), len(recs), un_d, est_star,
                                             mx_nd, mx_q, w_lev, w_att, w_est, "OK" if not bad else "MISMATCH " + str(bad)))
    return not bad


def run(a):
    os.environ.setdefault("N2D3_NET", "none")
    os.makedirs(a.out, exist_ok=True)
    steps = full_steps(a.src, a.case)
    say("%s: %d steps with full-step records, %d records" % (a.case, len(steps), sum(len(r) for _d, _f, r in steps)))
    if a.limit:
        steps = sorted(steps, key=lambda x: (float(x[0]["plan"]["c0"]) % 100.0 + 2.0 * float(x[0]["plan"]["M"])))[:a.limit]
    by = {d["sample"]: (d, f, r) for d, f, r in steps}
    rows = [d["plan"] for d, _f, _r in steps]
    groups = K.group_rows(rows)
    cx = DRV.CaseCtx(a.case, a.out)
    cx.src_steps = os.path.join(a.src, "steps")
    R3 = cx.R3
    say("rhem3 %s sha256 %s" % (R3.__file__, DRV.sha_file(R3.__file__)))
    fp = open(os.path.join(a.out, "replay_passes_%s.csv" % a.case), "w", newline="")
    fsx = open(os.path.join(a.out, "replay_steps_%s.csv" % a.case), "w", newline="")
    wp, ws = csv.DictWriter(fp, fieldnames=PASS_COLS), csv.DictWriter(fsx, fieldnames=STEP_COLS)
    wp.writeheader()
    ws.writeheader()
    rc, n = 0, 0
    try:
        for g in groups:
            cx.prepare(g["rows"])
            for pr in g["rows"]:
                d, f, r = by[pr["sid"]]
                ok = do_step(cx, d, f, r, R3, wp, ws)
                fp.flush()
                fsx.flush()
                n += 1
                if not ok:
                    say("STOP: self-check mismatch at %s (see replay_steps_%s.csv)" % (pr["sid"], a.case))
                    with open(os.path.join(a.out, "STOP_%s.txt" % a.case), "w") as fh:
                        fh.write("self-check mismatch at %s\n" % pr["sid"])
                    return 9
            cx.levels = {}
    finally:
        fp.close()
        fsx.close()
    say("%s: %d steps replayed, all self-checks OK" % (a.case, n))
    with open(os.path.join(a.out, "DONE_%s.txt" % a.case), "w") as fh:
        fh.write("%d steps OK\n" % n)
    return rc


# ------------------------------------------------------------------------------------------------ CPU dry run
def dry(a):
    os.environ.setdefault("N2D3_NET", "none")
    os.makedirs(a.out, exist_ok=True)
    w = 0
    tot = {}
    for case in NM.CASES:
        st = full_steps(a.src, case)
        nrec = sum(len(r) for _d, _f, r in st)
        tot[case] = (len(st), nrec)
        g = K.group_rows([d["plan"] for d, _f, _r in st])
        st_c = sorted(st, key=lambda x: (float(x[0]["plan"]["c0"]) % 100.0 + 2.0 * float(x[0]["plan"]["M"])))
        say("inventory %s: %d steps, %d full-step records, %d groups; cheapest step %s; outcomes %s" % (
            case, len(st), nrec, len(g), st_c[0][0]["sample"] if st_c else None,
            sorted(set(f["status"] + "/" + str(f["reason"]) for _d, f, _r in st))))
        for d, f, r in st:                                   # every record pass must be in the DONE pass log
            ks = set(int(p["k"]) for p in f["passes"])
            for sc in r:
                if int(sc["k"]) not in ks:
                    say("DRY FAIL: %s record k %s not in the pass log" % (d["sample"], sc["k"]))
                    w = 1
                pp = [p for p in f["passes"] if int(p["k"]) == int(sc["k"])][0]
                if reldiff(pp["D_over_nu"], float(sc["nd"]) / float(sc["nu"])) > 1e-12 or absdiff(pp["q"], sc["q_clean"]) > 1e-12:
                    say("DRY FAIL: %s record k %s: DONE pass log and record disagree" % (d["sample"], sc["k"]))
                    w = 1
            if not os.path.exists(os.path.join(a.src, "steps", d["sample"], "solve_%03d.npz" % f["id"])):
                say("DRY FAIL: %s has no solve_%03d.npz" % (d["sample"], f["id"]))
                w = 1
    want = {"KHr_64": (151, 334), "TGVL_64": (122, 517)}
    for c, v in want.items():
        say("inventory check %s: %s vs CHECK1 %s -> %s" % (c, tot.get(c), v, "OK" if tot.get(c) == v else "DIFFERENT"))
        if tot.get(c) != v:
            w = 1
    # the real path up to the GPU check (expected stop on CPU)
    try:
        DRV.CaseCtx("KHr_64", a.out)
        say("DRY: the real path did not stop at the GPU check on CPU (unexpected)")
        w = 1
    except AssertionError as ex:
        ok = "no GPU visible to JAX" in str(ex)
        say("DRY: real KH path reached the GPU check: %s (%s)" % ("OK" if ok else "FAIL", ex))
        w = max(w, 0 if ok else 1)
    except Exception as ex:                                  # noqa: BLE001
        say("DRY: real KH path FAILED before the GPU check: %s\n%s" % (ex, traceback.format_exc()))
        w = 1
    return w


def toy(a):
    """CPU, the 16^3 wiring case: (i) the KeepAll replay of the full attempt reads exactly the pass log the builder's
    Collector reads on the same attempt (|d_k| / nu, q bit for bit); (ii) an accepted full attempt's replayed estimate
    equals the production e_bound (same code path); (iii) estimates finite and positive"""
    os.environ.setdefault("N2D3_NET", "none")
    G1, H, NJ, np, jax, jnp, R3 = DRV.jax_side(toy=True)
    from integrators.baseline import rk3 as RK
    case = NJ.case_of("TGV16", 12)
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    rec = K.net_input("none", NM.PRESET)
    w = 0
    for M in (1, 6):
        lev = [case.u0]
        u = case.u0
        for _c in range(2 * M):
            for _ in range(4):
                u = step(u, case.h / 4)
            lev.append(u)
        hist = (lev[0], lev[M], lev[2 * M])
        # (a) the builder's Collector on the attempt
        sch = DRV.make_scheme_net(G1, H, NJ, case, NM.PRESET, rec)
        S, _ = sch.exact_history(jnp.asarray(hist[0]), jnp.asarray(hist[1]), jnp.asarray(hist[2]), float(case.t0),
                                 float(M * case.h))
        col = K.Collector(lambda x: np.array(x, dtype=np.float64), budget=10 ** 6)
        sch.pass_hook = col
        try:
            sch.step(S, M * case.h)
        except (K.StopStep, R3.StepFail):
            pass
        finally:
            sch.pass_hook = None
        full = [s for s in col.finish() if s["kind"] == "full"][0]
        # (b) the replay
        sch2 = DRV.make_scheme_net(G1, H, NJ, case, NM.PRESET, rec)
        S2, hk, srec, outcome = replay_attempt(sch2, hist, case.t0, M * case.h, jnp.asarray, R3.StepFail)
        same = (len(hk.passes) == len(full["passes"]) and all(
            ps["nd"] / ps["nu"] == pc["D_over_nu"] and ps["q"] == pc["q"] for ps, pc in zip(hk.passes, full["passes"])))
        say("TOY M %d: %s; passes replay %d, Collector %d; identical pass log: %s" % (
            M, outcome, len(hk.passes), len(full["passes"]), same))
        w = max(w, 0 if same else 1)
        h, tn1 = hk.begin["h"], hk.begin["t1"]
        ests = [est_bound(R3, sch2, S2, ps["u"], ps["u"], tn1, h) for ps in hk.passes]
        say("TOY M %d: estimates per pass %s" % (M, ["%.4g" % e for e in ests]))
        if not all(math.isfinite(e) and e > 0 for e in ests):
            w = 1
        if hk.end and hk.end["ok"]:
            ea = est_bound(R3, sch2, S2, hk.end["u"], hk.passes[-1]["u"], tn1, h)
            eb = srec.get("e_bound") if srec else None
            okb = eb is not None and reldiff(ea, eb) <= TOL_EB_REL
            say("TOY M %d: accepted; replayed estimate %.17g vs production e_bound %s -> %s" % (
                M, ea, eb, "OK" if okb else "FAIL"))
            w = max(w, 0 if okb else 1)
        else:
            say("TOY M %d: full attempt not accepted (no e_bound comparison on this one)" % M)
    say("TOY worst rc %d" % w)
    return w


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "dry", "toy"))
    ap.add_argument("--case", default=None, choices=NM.CASES)
    ap.add_argument("--src", default="/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        return dry(a)
    if a.cmd == "toy":
        return toy(a)
    if a.case is None:
        raise SystemExit("replay_o4 run --case KHr_64|TGVL_64")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
