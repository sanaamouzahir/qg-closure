"""g10p.py -- the driver of the stop-rule v3 TEST, phase 1 (spec experiments/S5_3d/spec/G10_STOP_FIX_v3_TEST_spec.md).
Three plain-Picard schemes on IDENTICAL steps: V4 = preset g10 (old rule, as job 28251823), V5 = preset g10s (Part 2's rule),
V9 = preset g10p (the proposed rule).  No net anywhere.  Thin: the case, the smooth flux + smooth positivity, the scheme
wiring are the lean job-2 / Part 2 path (ltj.wire -> sfc.patch -> nnj.case_of; hfa.wire_scheme with the arm options
{'preset': P}, substep_net off), the reference = run_ltj2's smooth-flux reference record (READ ONLY), extended by its own
step (RK3 at h_RK3/4) from a stored grid state.  All numerics of the test: g10p_core.py.
Commands
  python -B g10p.py plan                                   the sample list (no jax)
  <jax py> -B g10p.py lane --case C                        every phase-1 (rung, state) of case C, all 3 schemes each
  <jax py> -B g10p.py smoke                                KH N 100, state c 1000, V9, ONE step + truth + tight tree
  <jax py> -B g10p.py toy16 --out O                        CPU dry run: the 16^3 wiring case through the same path
  python -B g10p.py summary                                tables + pass criteria (no jax)
Environment: G10P_OUT (results), G10P_POOL (reference-state cache), G10P_SRC_OUT / G10P_SRC_WORK (run_ltj2 OUT / WORK,
read only), G10P_PRICE_ROOT (job 27564772's locked price tables).  Exit 0 ok, 1 a sample failed, 2 refused."""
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
while SI in sys.path:                                          # the stamped tree FIRST (ltj.py, fb21a303)
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "lean_two_jobs", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
os.environ["LTJ_JOB"] = "2"
import g10p_core as K  # noqa: E402  (no jax)

SCHEMES = (("V4", "g10", "old g10 (job 28251823's rule)"), ("V5", "g10s", "g10s (Part 2's rule, spec v2.3)"),
           ("V9", "g10p", "g10p (proposed stop rule v3)"))
WINDOW = 2000
PHASE1 = {"KHr_64": dict(rungs=(100, 80), alternating=(100,)), "TGVL_64": dict(rungs=(50, 40), alternating=(50,))}
STATES = (1000, 1500)                                          # c0 (h_RK3) on the reference grid: middle, late
NSTEPS = 8
SMOKE = dict(case="KHr_64", N=100, c0=1000, scheme="V9", nsteps=1)


def say(msg):
    print("[g10p %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def env(k):
    v = os.environ.get(k)
    if not v:
        raise SystemExit("g10p: %s is not set" % k)
    return v


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sample_id(case, N, c0, scheme):
    return "%s__N%03d__c%04d__%s" % (case, int(N), int(c0), scheme)


def sample_path(out, sid):
    return os.path.join(out, "samples", sid + ".json")


def plan_list():
    out = []
    for case, d in PHASE1.items():
        for c0 in STATES:
            for N in d["rungs"]:
                for v, _p, _w in SCHEMES:
                    out.append(dict(case=case, N=N, c0=c0, scheme=v, M=WINDOW // N,
                                    alternating=N in d["alternating"]))
    return out


def plan(_a=None):
    pl = plan_list()
    for x in pl:
        print(json.dumps(x))
    say("%d samples (%d full-dt production steps), %d (case, rung, state) tasks" % (
        len(pl), len(pl) * NSTEPS, len(pl) // len(SCHEMES)))
    return 0


# ------------------------------------------------------------------------------------------------ wiring (jax side)
def wire(toy=False):
    import ltj as L
    H, Sf = L.H, L.S
    if not toy:
        L.wire("2")
        Sf.patch(env("G10P_SRC_OUT"))                          # sfc reads the reference record from run_ltj2 (READ ONLY)
    H.wire_scheme()
    H._CUR.update(steps=None, substep_net="off", arm_opts={})
    return L, H


def make_scheme(H, NJ, case, preset):
    H._CUR.update(steps=None, substep_net="off", arm_opts={"preset": preset})
    sch = NJ.scheme(case, opts={})
    assert sch.o["preset"] == preset and sch.pass_net is None and sch.o["substep_net"] == "off", (sch.o["preset"],)
    return sch


class RefTraj:
    """the common reference at c0 + k M (k = 0..10): the stored grid state at c0 (run_ltj2's record), then RK3 at
    h_RK3/4 (the reference's own step on this process's f = smooth flux + smooth positivity), cached on the pool;
    record-only check: the continuation reproduces the stored grid state at c0 + 100 bit for bit"""

    def __init__(self, case, rf_state, c0, M, cache, jax, jnp, np, kmax=10, grid_check=True):
        from integrators.baseline import rk3 as RK
        self.c = [c0 + k * M for k in range(kmax + 1)]
        self.u, self.info = {}, dict(c0=c0, M=M, cache=cache, files={})
        os.makedirs(cache, exist_ok=True)
        need = [c for c in self.c if c != c0 and not os.path.exists(os.path.join(cache, "h4_%06d.npy" % c))]
        u0 = rf_state(c0)
        if u0 is None:
            raise SystemExit("g10p: no stored reference state at c %d" % c0)
        if need or grid_check:
            step = RK.make_rk3(case.prob._f, jit=jax.jit)
            u = u0
            last = max(self.c + ([c0 + 100] if grid_check else []))
            for c in range(c0 + 1, last + 1):
                for _ in range(4):
                    u = step(u, case.h / 4)
                if c in self.c and c in need:
                    p = os.path.join(cache, "h4_%06d.npy" % c)
                    tmp = p[:-4] + ".tmp.%d.npy" % os.getpid()
                    np.save(tmp, np.asarray(u))
                    os.replace(tmp, p)
                if grid_check and c == c0 + 100:
                    us = rf_state(c)
                    if us is not None:
                        d = float(np.max(np.abs(np.asarray(u) - np.asarray(us))))
                        self.info["continuation_check"] = dict(c=c, max_abs_diff=d, bit_exact=bool(d == 0.0),
                                                               rule="record only")
        for c in self.c:
            p = os.path.join(cache, "h4_%06d.npy" % c) if c != c0 else None
            a = np.asarray(u0) if c == c0 else np.load(p)
            self.u[c] = jnp.asarray(a)
            if p:
                self.info["files"][str(c)] = dict(path=p, sha256=sha_file(p))

    def at_level(self, k):
        return self.u.get(self.c[k]) if 0 <= k < len(self.c) else None


def run_sample(H, NJ, R3, case, rf_norm, ref, c0, N, M, scheme, preset, out, provenance, nsteps, jax, jnp, np, FT):
    sid = sample_id(case.name, N, c0, scheme)
    dt = M * case.h
    t_q = case.t0 + c0 * case.h
    hist = (ref.at_level(0), ref.at_level(1), ref.at_level(2))

    def norms(u, ur):
        return dict(rel_l2=float(FT.rel_l2(u, ur)), scheme_norm=float(rf_norm(ur)(u - ur)))

    def finite(u):
        return bool(jnp.all(jnp.isfinite(u)))
    sch = make_scheme(H, NJ, case, preset)
    t1 = time.perf_counter()
    say("%s: production (%d steps, dt %.6g = %d h_RK3)" % (sid, nsteps, dt, M))
    rec, ev, _u = K.run_stretch(sch, hist, t_q, dt, nsteps, lambda k: ref.at_level(2 + k), norms, np.asarray,
                                block=jax.block_until_ready, rule=preset, StepFail=R3.StepFail,
                                on_step=lambda r: say("%s step %d: fell back %s, pieces %d, wall %.1f s, err %s" % (
                                    sid, r["i"] + 1, r["fell_back"], len(r["pieces"]), r["wall_s"],
                                    (r.get("err") or {}).get("rel_l2"))))
    wall_prod = time.perf_counter() - t1
    so = {k: (v if not callable(v) else "callable") for k, v in sorted(sch.o.items())}
    del sch
    tsch = make_scheme(H, NJ, case, preset)
    t2 = time.perf_counter()
    floor = float(tsch.floor_knobs["piece_floor"])
    truth = K.truth_leaves(tsch, ev, jnp.asarray, tsch.p.norm, finite, floor=floor,
                           floor_full=float(tsch.floor_knobs["newton_tol"]))
    say("%s: truth (a) on %d leaves, %.1f s" % (sid, len(truth), time.perf_counter() - t2))
    t3 = time.perf_counter()
    tree = K.tight_tree(tsch, hist, t_q, dt, rec["steps"], ev, jnp.asarray, tsch.p.norm, finite,
                        lambda k: ref.at_level(2 + k), norms, np.asarray)
    say("%s: tight tree %s, %.1f s; end err prod %s tight %s" % (sid, tree["status"], time.perf_counter() - t3,
                                                                rec["err_end"], tree["err_end"]))
    row = dict(sample=sid, case=case.name, N=N, M=M, dt=dt, c0=c0, scheme=scheme, preset=preset, nsteps=nsteps,
               provenance=provenance, scheme_options=so, production=rec, truth_leaves=truth, tight_tree=tree,
               wall_production_s=wall_prod, wall_truth_s=time.perf_counter() - t2, device=H.C.device(),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"),
               restart=os.environ.get("SLURM_RESTART_COUNT"), complete=True)
    wjson(sample_path(out, sid), row)
    return row


def summarize_sample(row):
    pr, tr, tt = row["production"], row["truth_leaves"], row["tight_tree"]
    led = pr.get("ledger") or {}
    nf = sum(n for k, n in led.items() if k.split("|", 1)[1] in ("f", "f_fd", "f_fd_base"))
    lo = [t["leftover_over_nu"] for t in tr]
    ep, et = (pr.get("err_end") or {}), (tt.get("err_end") or {})
    return dict(sample=row["sample"], status=pr["status"], steps=pr["nsteps_done"],
                fell_back=sum(1 for s in pr["steps"] if s.get("fell_back")), leaves=len(tr),
                err_rel=ep.get("rel_l2"), err_sch=ep.get("scheme_norm"), tight_rel=et.get("rel_l2"),
                tight_sch=et.get("scheme_norm"), max_leftover_over_nu=max(lo) if lo else None, n_f_incl_fd=nf,
                wall_s=pr.get("wall_s"))


def lane(a):
    L, H = wire()                                              # ltj (no jax) sets the paths; then nnj before any jax
    import nnj as NJ
    import numpy as np
    import jax
    import jax.numpy as jnp
    import ft3d as FT
    from integrators.scheme import rhem3 as R3
    out, pool = env("G10P_OUT"), env("G10P_POOL")
    name = a.case
    smoke = a.cmd == "smoke"
    if smoke:
        name = SMOKE["case"]
    case = NJ.case_of(name, WINDOW)
    if getattr(case, "sfc", None) is None:
        raise SystemExit("g10p: the case is not on the smooth flux")
    ns = argparse.Namespace(out=env("G10P_SRC_OUT"), work=env("G10P_SRC_WORK"))
    rf, rrec = H.load_ref(ns, case)
    say("%s: h_RK3 %r, t0 %r (record t0 %r), d %s, reference record %s" % (
        name, case.h, case.t0, rrec.get("t0"), case.sfc.get("d_repr"), H.ref_json(ns.out, name)))
    if smoke:
        tasks = [(SMOKE["N"], SMOKE["c0"])]
        schemes = [s for s in SCHEMES if s[0] == SMOKE["scheme"]]
        nsteps, out_ = SMOKE["nsteps"], os.path.join(out, "smoke")
    else:
        d = PHASE1[name]
        tasks = [(N, c0) for c0 in STATES for N in d["rungs"]]
        schemes, nsteps, out_ = SCHEMES, NSTEPS, out
    rc = 0
    for N, c0 in tasks:
        M = WINDOW // N
        todo = [s for s in schemes if not (os.path.exists(sample_path(out_, sample_id(name, N, c0, s[0]))) and
                                           json.load(open(sample_path(out_, sample_id(name, N, c0, s[0])))).get("complete"))]
        if not todo:
            say("%s N %d c %d: done" % (name, N, c0))
            continue
        try:
            t1 = time.perf_counter()
            ref = RefTraj(case, rf.state, c0, M, os.path.join(pool, "refcache", name, "c%04d" % c0), jax, jnp, np,
                          kmax=2 + nsteps)
            say("%s N %d c %d: reference levels ready (%.1f s), continuation check %s" % (
                name, N, c0, time.perf_counter() - t1, ref.info.get("continuation_check")))
            gp = rf.path(c0)
            prov = dict(state_path=gp, state_sha256=sha_file(gp), c0=c0, t_state=case.t0 + c0 * case.h,
                        t_history_end=case.t0 + (c0 + 2 * M) * case.h, history="exact reference levels c0, c0 + M, "
                        "c0 + 2M (RK3 h_RK3/4 continuation of the stored grid state)", ref=ref.info,
                        reference_record=H.ref_json(ns.out, name), reference_record_sha256=sha_file(H.ref_json(ns.out, name)),
                        reference_own_err_h4_vs_h8=(rrec.get("own_error_h4_vs_h8") or {}).get(str(c0)),
                        smooth_flux=dict((k, case.sfc.get(k)) for k in ("d_repr", "record_sha256", "start_sha256")),
                        tree=SI, tree_commit=open(os.path.join(SI, "DEPLOY_COMMIT.txt")).read().split()[1]
                        if os.path.exists(os.path.join(SI, "DEPLOY_COMMIT.txt")) else None,
                        rhem3_sha256=sha_file(R3.__file__), core_sha256=sha_file(K.__file__),
                        driver_sha256=sha_file(os.path.abspath(__file__)))
        except Exception as ex:                                # noqa: BLE001
            rc = 1
            say("%s N %d c %d: REFERENCE FAILED %s\n%s" % (name, N, c0, ex, traceback.format_exc()))
            continue
        rows = []
        for v, preset, _w in todo:
            sid = sample_id(name, N, c0, v)
            try:
                rows.append(run_sample(H, NJ, R3, case, rf.Norm, ref, c0, N, M, v, preset, out_, prov, nsteps, jax, jnp,
                                       np, FT))
            except Exception as ex:                            # noqa: BLE001
                rc = 1
                wjson(os.path.join(out_, "samples", sid + ".error.json"), dict(sample=sid, error="%s: %s" % (
                    type(ex).__name__, ex), tb=traceback.format_exc()))
                say("%s: FAILED %s\n%s" % (sid, ex, traceback.format_exc()))
        done = []
        for v, _p, _w in schemes:
            p = sample_path(out_, sample_id(name, N, c0, v))
            if os.path.exists(p):
                done.append(summarize_sample(json.load(open(p))))
        wjson(os.path.join(out_, "summary", "%s__N%03d__c%04d.json" % (name, N, c0)), dict(task=[name, N, c0], rows=done))
        for r in done:
            say("SUMMARY %s" % json.dumps(r))
    if smoke:
        return rc or smoke_verify(out_)
    return rc


def smoke_verify(out_):
    p = sample_path(out_, sample_id(SMOKE["case"], SMOKE["N"], SMOKE["c0"], SMOKE["scheme"]))
    ok = []
    if not os.path.exists(p):
        say("SMOKE FAIL: no sample json %s" % p)
        return 5
    r = json.load(open(p))
    pr = r["production"]
    rows = [x for s in pr["steps"] for a in s["attempts"] for x in a["pass_rows"]] + \
           [x for s in pr["steps"] for pc in s["pieces"] for x in pc["pass_rows"]]
    ok.append(("one step done", pr["nsteps_done"] == 1))
    ok.append(("v3 rule in the pass log (clean / raw rates, tests)", bool(rows) and any(x.get("test") for x in rows)))
    ok.append(("preset g10p effective", r["scheme_options"].get("stop_v3") == "on"))
    ok.append(("error finite", K.clean((pr.get("err_end") or {}).get("rel_l2")) is not None and
               isinstance((pr.get("err_end") or {}).get("rel_l2"), float)))
    ok.append(("truth rows = leaves (%d)" % len(r["truth_leaves"]), len(r["truth_leaves"]) == pr["n_leaves"] > 0))
    ok.append(("tight tree complete", r["tight_tree"]["complete"]))
    for k, v in ok:
        say("smoke: %s %s" % ("OK  " if v else "FAIL", k))
    return 0 if all(v for _k, v in ok) else 5


def toy16(a):
    """CPU dry run: the 16^3 wiring case (no smooth-flux record) through the same wiring, 2 steps x 3 schemes, M 1"""
    L, H = wire(toy=True)
    import nnj as NJ
    import numpy as np
    import jax
    import jax.numpy as jnp
    import ft3d as FT
    from integrators.scheme import rhem3 as R3
    from integrators.baseline import rk3 as RK
    case = NJ.case_of("TGV16", 12)
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    lev = {0: case.u0}
    u = case.u0
    for c in range(1, 5):
        for _ in range(4):
            u = step(u, case.h / 4)
        lev[c] = u

    class R:
        c = [0, 1, 2, 3, 4]

        def at_level(self, k):
            return lev.get(k)
    Norm = case.cx.S6.Norm
    rc = 0
    for v, preset, _w in SCHEMES:
        try:
            r = run_sample(H, NJ, R3, case, Norm, R(), 0, 12, 1, v, preset, a.out, dict(toy="TGV16 in-process RK3 h/4"), 2,
                           jax, jnp, np, FT)
            s = summarize_sample(r)
            say("TOY16 %s" % json.dumps(s))
            rc |= int(not (r["production"]["nsteps_done"] == 2 and r["tight_tree"]["complete"]))
        except Exception as ex:                                # noqa: BLE001
            rc = 1
            say("TOY16 %s FAILED %s\n%s" % (v, ex, traceback.format_exc()))
    return rc


# ------------------------------------------------------------------------------------------------ summary (no jax)
def fmt(x, f="%.3g"):
    return (f % x) if isinstance(x, (int, float)) and math.isfinite(x) else "-"


def price(row, ck):
    try:
        sys.path.insert(1, os.path.join(S5, "halves_fullT_vs_ark3", "code"))
        import hfa_report as HR
        return HR.price_ckeys(ck, {"case": row["case"], "device": row.get("device")}, env("G10P_PRICE_ROOT"))
    except Exception as ex:                                    # noqa: BLE001
        return "unpriced (%s: %s)" % (type(ex).__name__, str(ex)[:80])


def summary(_a=None):
    out = env("G10P_OUT")
    rows = {}
    for p in sorted(glob.glob(os.path.join(out, "samples", "*.json"))):
        if p.endswith(".error.json"):
            continue
        r = json.load(open(p))
        rows[(r["case"], r["N"], r["c0"], r["scheme"])] = r
    L = ["# Stop rule v3 TEST, phase 1 (spec G10_STOP_FIX_v3_TEST)", "",
         "Per sample (case, N, state c0, scheme): 8 consecutive full-dt steps from exact reference history. Errors at the "
         "end of step 8 against the common smooth-flux reference (rel l2 / scheme norm). tight = the same leaf tree solved "
         "tightly. Cost = f-eq of the production steps (hfa_report pricing; f includes the FD J.f evaluations); wall = side "
         "column.", "",
         "| case | N | c0 | scheme | status | fell back | leaves | err rel | err sch | tight rel | prod-tight rel | "
         "max leftover/nu | f (incl FD) | f-eq | wall s |", "|" + "---|" * 15]
    P2rows, P3, v5p1, stall = [], [], [], {}
    for key in sorted(rows):
        r = rows[key]
        s = summarize_sample(r)
        fe = price(r, r["production"]["ledger"])
        d = (s["err_rel"] - s["tight_rel"]) if (isinstance(s["err_rel"], float) and isinstance(s["tight_rel"], float)) else None
        L.append("| %s | %d | %d | %s | %s | %d | %d | %s | %s | %s | %s | %s | %d | %s | %s |" % (
            key[0], key[1], key[2], key[3], s["status"], s["fell_back"], s["leaves"], fmt(s["err_rel"]), fmt(s["err_sch"]),
            fmt(s["tight_rel"]), fmt(d), fmt(s["max_leftover_over_nu"]), s["n_f_incl_fd"],
            fmt(fe, "%.0f") if isinstance(fe, float) else fe, fmt(s["wall_s"], "%.0f")))
        for t in r["truth_leaves"]:
            sz = "%s h=%.4g h_RK3" % (t["kind"], t["h"] / (r["dt"] / r["M"]))
            stall.setdefault((key[0], sz), []).append(t["tight"].get("min"))
            if key[3] == "V9" and t["bound"] is not None:
                P2rows.append((key, t))
            if key[3] == "V5" and t["kind"] == "piece" and t.get("npass") == 2:
                v5p1.append((key, t))
    L += ["", "## P1 (code test): no leaf accepted on the pass-0 -> 1 ratio", ""]
    p1bad = [(k, t) for (k, t) in P2rows if t.get("npass") == 2 and t.get("stop_kind") != "floor"]
    L.append("Code test test_g10p.py (synthetic series + toy). Data check: V9 leaves stopped at pass 1 other than by the "
             "plain floor: %d -> %s" % (len(p1bad), "PASS" if not p1bad else "FAIL"))
    L += ["", "## P2: V9 true leftover <= 3 x claim (floor: 9e-10 nu; relative full step: 3 theta e_ref)", "",
          "| case | N | c0 | leaves | max leftover/bound | worst (step, kind, h, depth) | truth limited | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    byk = {}
    for k, t in P2rows:
        byk.setdefault(k[:3], []).append(t)
    for k in sorted(byk):
        ts = byk[k]
        w = max(ts, key=lambda t: t["leftover"] / t["bound"])
        lim = sum(1 for t in ts if t["tight"].get("limited"))
        L.append("| %s | %d | %d | %d | %s | step %d, %s, h %.4g, depth %s | %d | %s |" % (
            k[0], k[1], k[2], len(ts), fmt(w["leftover"] / w["bound"]), w["step"] + 1, w["kind"], w["h"], w["depth"], lim,
            "PASS" if all(t["p2_ok"] for t in ts) else "FAIL"))
    L += ["", "## P3: alternating rungs, V9 8-step end error <= 1.1 x V4 and <= 0.5 x V5 (rel l2)", "",
          "| case | N | c0 | V4 | V5 | V9 | V9/V4 | V9/V5 | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for case, d in PHASE1.items():
        for N in d["alternating"]:
            for c0 in STATES:
                e = {v: ((rows.get((case, N, c0, v)) or {}).get("production") or {}).get("err_end") or {} for v in
                     ("V4", "V5", "V9")}
                x4, x5, x9 = (e[v].get("rel_l2") for v in ("V4", "V5", "V9"))
                ok = all(isinstance(x, float) for x in (x4, x5, x9))
                L.append("| %s | %d | %d | %s | %s | %s | %s | %s | %s |" % (
                    case, N, c0, fmt(x4), fmt(x5), fmt(x9), fmt(x9 / x4) if ok else "-", fmt(x9 / x5) if ok else "-",
                    ("PASS" if (x9 <= 1.1 * x4 and x9 <= 0.5 * x5) else "FAIL") if ok else "incomplete"))
    L += ["", "## V5 pieces accepted at pass 1 and their true leftover", "",
          "| case | N | c0 | n | median leftover/nu | max leftover/nu |", "|---|---|---|---|---|---|"]
    byv5 = {}
    for k, t in v5p1:
        byv5.setdefault(k[:3], []).append(t["leftover_over_nu"])
    for k in sorted(byv5):
        xs = sorted(byv5[k])
        L.append("| %s | %d | %d | %d | %s | %s |" % (k[0], k[1], k[2], len(xs), fmt(xs[len(xs) // 2]), fmt(xs[-1])))
    L += ["", "## Tight-solve stall level (min |D|/nu reached) per case and leaf size", "",
          "| case | leaf | n | median | max |", "|---|---|---|---|---|"]
    for k in sorted(stall):
        xs = sorted(x for x in stall[k] if isinstance(x, float))
        if xs:
            L.append("| %s | %s | %d | %s | %s |" % (k[0], k[1], len(xs), fmt(xs[len(xs) // 2]), fmt(xs[-1])))
    os.makedirs(os.path.join(out, "md"), exist_ok=True)
    with open(os.path.join(out, "md", "G10P_PHASE1.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    say("summary: %d samples -> md/G10P_PHASE1.md" % len(rows))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "lane", "smoke", "toy16", "summary"))
    ap.add_argument("--case", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        return plan(a)
    if a.cmd == "summary":
        return summary(a)
    if a.cmd == "toy16":
        return toy16(a)
    if a.cmd == "lane" and a.case not in PHASE1:
        raise SystemExit("g10p lane --case %s" % "|".join(PHASE1))
    return lane(a)


if __name__ == "__main__":
    sys.exit(main())
