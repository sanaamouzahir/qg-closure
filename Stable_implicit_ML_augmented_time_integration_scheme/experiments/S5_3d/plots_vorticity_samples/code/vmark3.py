"""vmark3.py -- the two movie runs from t = 0 that need a GPU (Sanaa, final movie spec, 10 Nov): ARK3 (ARS(3,4,3),
linearly implicit in the heat term; integrators/baseline/ark3.py, unchanged) at a large STABLE step, landing EXACTLY on
the movie's frame times.

  KHr_64  Kelvin-Helmholtz, ONE solver for the whole movie (11 Nov fix; incident: no join onto frames of another
          solver): ARK3 runs t = 0 -> 16.93873044013181 (= the stored long window's end) without stopping, writing a
          movie frame at t = k frame_dt for k frame_dt < t0 = 1.6003562338377446 (frame_dt = 0.01917296775786758 =
          50 h_RK3) and then at EXACTLY the stored long window's frame times (run_lrf/KHr_64 scalars t at steps 0, 200,
          ..., 160000: 801 times from t0).  The stored window frames are never shown.  Case: the E31 context
          (s5_run.Case, the long run's numerics: UPWIND5 linear weights, HLLC / positivity lane); u(0) = ic_t0.build
          (= the archived t = 0 snapshot).  dt_max = 10 h_RK3 (KH) = 3.8346e-3: 5 equal steps per frame interval.  Known
          ARK3 limit 25 h_RK3 at the window state (smax 1.99); at t = 0 smax = 2.50 -> the same acoustic CFL is reached at
          ~19.9 h: margin ~2; the long window's max(|u| + c) peaks at 2.26 (< 2.50).  Record only (not a join, never
          rendered): the ARK3 state at t0 and at the end vs the stored window's frames there.
  TGC_64  Taylor-Green low q (conduction, lambda = 1.242 T^3), t = 0 -> 11.400378187155598 at EXACTLY the frame times of
          the high-q Taylor-Green movie: its pre-run frames (s dt_TGVL, s = 0, 200, ..., < 11765) and its long run's frames
          (run_lrf/TGVL_64 scalars t at steps 0, 200, ..., 100000).  Plus t = 1.2 (record only, not a movie frame): the
          state vs the lean-jobs RK3 spin-up to 1.2 (spinup/k1.242/final.npy).  Case: ctx16.make_ctx on the lean-jobs
          TGC setup files (UPWIND5 linear weights, production flux, no smooth flux) at u(0).  dt_max = 12.5 h_RK3(TGVL) =
          5.1002e-3 = frame_dt / 4: 4 equal steps per frame interval; acoustic CFL ~0.46 vs TGVL's ARK3 limit 30.77 h
          (CFL 1.09): margin ~2.4 on the acoustic limit; the heat term is implicit (TGC's own ARK3 limit is not measured).
Between two consecutive target times ta < tb: n = ceil((tb - ta) / dt_max) equal steps of (tb - ta) / n; the last step
ends exactly on tb.  Guard after EVERY step: non-finite norm, blow-up (> 1e6 (1 + |u0|)) or an inadmissible state ->
the interval is retried from ta with 2x, 4x, ... steps (at most MAX_HALVINGS); still bad -> FAILED.json, exit 3.  Every
retry is recorded.  Per target time: the state (frames/u_#####.npy), a records.jsonl line (t, movie flag, dt, steps,
retries, acoustic CFL = smax dt / dx at the step used, peak GPU memory, wall).  Resume: from the last record whose state
file exists (requeue-safe).  DONE.json = the done marker.

    <jax python> -B vmark3.py run --case KHr_64|TGC_64 --out OUT [--lrf RUN_LRF] [--pre PRE_ROOT] [--tgc-setup DIR]
                                  [--max-targets K]     (smoke: stop after K targets, no DONE.json)
    python -B vmark3.py plan --case C [--lrf ..] [--pre ..]        (no jax: the target times and step counts)
"""
import argparse
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "code"), CODE, SI):
    if _d not in sys.path:
        sys.path.insert(0, _d)

LRF_DEF = "/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf"
PRE_DEF = "/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/pre_runs"
TGC_SETUP = "/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/cases/run_ltj1t/TGC_64/setup"
TGC_SPINUP = "/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/cases/run_ltj1t/TGC_64/spinup/k1.242/final.npy"
TGC_KAPPA = "1.242"
H_KH, H_TGVL = 0.0003834593551573516, 0.00040801502738578
DT_MAX = {"KHr_64": 10 * H_KH, "TGC_64": 12.5 * H_TGVL}
MAX_HALVINGS = 5
GUARD = 1e6


def say(msg):
    print("[vmark3 %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def rjson(p):
    with open(p) as f:
        return json.load(f)


def wjson(p, obj):
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, p)


def scalar_times(path, steps):
    want, out = set(steps), {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            s = int(d["step"])
            if s in want:
                out[s] = float(d["t"])
    return [out[s] for s in steps]


def targets(case, lrf, pre):
    """[(t, movie, tag)] strictly increasing, starting at t = 0 (the start state, a movie frame)"""
    if case == "KHr_64":
        m = rjson(os.path.join(lrf, case, "meta.json"))
        fd, t0 = float(m["frame_dt"]), float(m["t0"])
        k = 0
        out = []
        while k * fd < t0 - 1e-9 * fd:
            out.append((k * fd, True, "frame"))
            k += 1
        steps = list(range(0, int(m["nsteps"]) + 1, int(m["frame_every"])))
        out += [(t, True, "window_frame") for t in scalar_times(os.path.join(lrf, case, "scalars.jsonl"), steps)]
        return out
    if case == "TGC_64":
        pm = rjson(os.path.join(pre, "TGVL_64", "meta.json"))
        pdone = rjson(os.path.join(pre, "TGVL_64", "DONE.json"))
        dtp, fe, ns = float(pm["dt"]), int(pm["frame_every"]), int(pdone["nsteps"])
        out = [(s * dtp, True, "pre_frame") for s in range(0, ns, fe)]       # the movie's pre-run frames (< t0)
        lm = rjson(os.path.join(lrf, "TGVL_64", "meta.json"))
        steps = list(range(0, int(lm["nsteps"]) + 1, int(lm["frame_every"])))
        out += [(t, True, "long_frame") for t in scalar_times(os.path.join(lrf, "TGVL_64", "scalars.jsonl"), steps)]
        out.append((1.2, False, "spinup_compare"))
        out.sort(key=lambda x: x[0])
        return out
    raise SystemExit("unknown case %s" % case)


def check_targets(tt):
    ts = [t for t, _, _ in tt]
    assert ts[0] == 0.0 and tt[0][1], "the first target must be the t = 0 movie frame"
    assert all(b > a for a, b in zip(ts, ts[1:])), "target times not strictly increasing"


def n_steps(ta, tb, dt_max):
    n = max(1, int(math.ceil((tb - ta) / dt_max - 1e-9)))
    while (tb - ta) / n > dt_max * (1 + 1e-12):
        n += 1
    return n


def plan(a):
    tt = targets(a.case, a.lrf, a.pre)
    check_targets(tt)
    dm = DT_MAX[a.case]
    n = [n_steps(tt[i - 1][0], tt[i][0], dm) for i in range(1, len(tt))]
    print(json.dumps(dict(case=a.case, targets=len(tt), movie_frames=sum(1 for x in tt if x[1]), t_end=tt[-1][0],
                          dt_max=dm, steps=sum(n), steps_per_interval=sorted(set(n)))))
    return 0


def run(a):
    import numpy as np
    import s5_run as S5R                                   # FIRST: the E31 runner is imported before jax
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from integrators.baseline import ark3 as A3
    from integrators.rhs import jaxfluids_heat as JH
    import ic_t0
    cdir = os.path.join(a.out, a.case)
    fdir = os.path.join(cdir, "frames")
    os.makedirs(fdir, exist_ok=True)
    if os.path.exists(os.path.join(cdir, "DONE.json")):
        say("%s: DONE.json present, nothing to do" % a.case)
        return 0
    if os.path.exists(os.path.join(cdir, "FAILED.json")):
        say("%s: FAILED.json present, not rerun" % a.case)
        return 3
    tt = targets(a.case, a.lrf, a.pre)
    check_targets(tt)
    dm = DT_MAX[a.case]
    if a.case == "KHr_64":
        case = S5R.Case("KHr_64", refs=False)
        prob, smax, dx = case.prob, case.smax, float(min(case.dx))
        U0, icinfo = ic_t0.build("KHr_64")
        u0 = jnp.asarray(U0)
        h_case = float(case.h)
        ctx_words = "E31 context (s5_run.Case KHr_64: UPWIND5 linear weights, HLLC / positivity lane)"
    else:
        import ctx16
        cj = rjson(os.path.join(a.tgc_setup, "case.json"))
        lam = cj["material_properties"]["transport"]["thermal_conductivity"]["value"]
        if TGC_KAPPA not in lam:
            say("refused: TGC case.json conductivity %r is not %s T^3" % (lam, TGC_KAPPA))
            return 2
        ctx16.CASES16["TGC_64"] = {"dir": a.tgc_setup, "case": "case.json", "family": "taylor_green",
                                   "name": "Taylor-Green low q (lambda %s T^3)" % TGC_KAPPA}
        cx = ctx16.make_ctx("TGC_64", N=64, npower=40)
        prob = JH.Prob3D(cx, cx.norm_weights)
        smax = ctx16.smax_fn(cx)
        dx = float(min(cx.ops.sc.dx))
        u0 = cx.S.u
        h_case = float(cx.S.h_rk3)
        icinfo = dict(source="ctx16.make_ctx: the JAX-Fluids initial condition of %s/case.json" % a.tgc_setup,
                      conductivity=lam)
        ctx_words = "ctx16.make_ctx on the lean-jobs TGC setup (UPWIND5 linear weights, production flux)"
    assert u0.shape == (5, 64, 64, 64) and u0.dtype == jnp.float64
    sch = A3.ARK3(prob)
    n0 = float(prob.norm(u0))
    take = getattr(prob, "take", None)
    dev = jax.devices()[0]

    def peak_mib():
        try:
            return float(dev.memory_stats().get("peak_bytes_in_use", 0)) / 2 ** 20
        except Exception:                                    # noqa: BLE001
            return None

    rp = os.path.join(cdir, "records.jsonl")
    recs = []
    if os.path.exists(rp):
        with open(rp) as f:
            for line in f:
                r = json.loads(line)
                if os.path.exists(os.path.join(fdir, "u_%05d.npy" % r["i"])):
                    recs.append(r)
                else:
                    break
    meta = dict(case=a.case, scheme="ARK3 (integrators/baseline/ark3.py, ARS(3,4,3), linearly implicit heat)",
                context=ctx_words, ic=icinfo, h_rk3_case=h_case, dt_max=dm, dt_max_over_h_case=dm / h_case,
                dx=dx, targets=len(tt), movie_frames=sum(1 for x in tt if x[1]), t_end=tt[-1][0],
                max_halvings=MAX_HALVINGS, guard=GUARD, device="%s:%s" % (dev.platform, dev.device_kind),
                xla_flags=os.environ.get("XLA_FLAGS"), prealloc=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
                job=os.environ.get("SLURM_JOB_ID"))
    wjson(os.path.join(cdir, "meta.json"), meta)
    if recs:
        i0 = recs[-1]["i"]
        u = jnp.asarray(np.load(os.path.join(fdir, "u_%05d.npy" % i0)))
        nstep = recs[-1]["steps_total"]
        with open(rp, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        say("%s: resume after target %d (t %.6g)" % (a.case, i0, recs[-1]["t"]))
    else:
        i0, u, nstep = 0, u0, 0
        np.save(os.path.join(fdir, "u_%05d.npy" % 0), np.asarray(u0))
        r = dict(i=0, t=0.0, movie=True, tag=tt[0][2], dt=None, n=0, halvings=0, steps_total=0,
                 smax=float(smax(u0)), acfl=None, peak_mib=peak_mib(), wall_s=0.0)
        with open(rp, "w") as f:
            f.write(json.dumps(r) + "\n")
    say("%s: %s; dt_max %.6g (%.4g h_case); %d targets to t %.10g" % (a.case, ctx_words, dm, dm / h_case, len(tt),
                                                                       tt[-1][0]))
    tw = time.perf_counter()
    for i in range(i0 + 1, len(tt)):
        ta, tb = tt[i - 1][0], tt[i][0]
        n = n_steps(ta, tb, dm)
        ok, why = False, None
        for hv in range(MAX_HALVINGS + 1):
            nn = n * 2 ** hv
            h = (tb - ta) / nn
            uu = u
            ok = True
            for j in range(nn):
                uu = sch.step(uu, ta + j * h, h)
                if take is not None:
                    take()
                nu = float(prob.norm(uu))
                if not math.isfinite(nu):
                    ok, why = False, "nonfinite at step %d of %d (h %.4g)" % (j + 1, nn, h)
                elif nu > GUARD * (1.0 + n0):
                    ok, why = False, "blowup at step %d of %d (h %.4g)" % (j + 1, nn, h)
                elif not prob.admissible(uu):
                    ok, why = False, "inadmissible at step %d of %d (h %.4g)" % (j + 1, nn, h)
                if not ok:
                    break
            if ok:
                break
            say("%s: target %d (t %.6g -> %.6g): %s; retry with %d steps" % (a.case, i, ta, tb, why, n * 2 ** (hv + 1)))
        if not ok:
            wjson(os.path.join(cdir, "FAILED.json"), dict(target=i, ta=ta, tb=tb, reason=why, halvings=MAX_HALVINGS,
                                                          job=os.environ.get("SLURM_JOB_ID")))
            say("%s: FAILED at target %d: %s" % (a.case, i, why))
            return 3
        u = uu
        nstep += nn
        np.save(os.path.join(fdir, "u_%05d.npy" % i), np.asarray(u))
        s = float(smax(u))
        r = dict(i=i, t=tb, movie=tt[i][1], tag=tt[i][2], dt=h, n=nn, halvings=hv, steps_total=nstep, smax=s,
                 acfl=s * h / dx, peak_mib=peak_mib(), wall_s=time.perf_counter() - tw)
        with open(rp, "a") as f:
            f.write(json.dumps(r) + "\n")
        if a.max_targets and i >= a.max_targets:
            say("%s: SMOKE stop after target %d (t %.6g, dt %.4g x %d, acfl %.3g, wall %.1f s); no DONE.json" % (
                a.case, i, tb, h, nn, r["acfl"], r["wall_s"]))
            return 0
        if i % 20 == 0 or not tt[i][1] or i == len(tt) - 1:
            say("%s: target %d / %d t %.6g dt %.4g x %d (halvings %d) acfl %.3g steps %d peak %.0f MiB wall %.0f s" % (
                a.case, i, len(tt) - 1, tb, h, nn, hv, r["acfl"], nstep, r["peak_mib"] or -1, r["wall_s"]))
    # ---- record-only comparisons
    import ic_t0 as IC
    cmp = {}
    if a.case == "KHr_64":                                 # record only: no movie frame comes from the stored run
        lm = rjson(os.path.join(a.lrf, "KHr_64", "meta.json"))
        kw = [i for i, x in enumerate(tt) if x[2] == "window_frame"]
        for lab, i, s in (("t0", kw[0], 0), ("end", kw[-1], int(lm["nsteps"]))):
            st = np.load(os.path.join(a.lrf, "KHr_64", "frames", "u_%07d.npy" % s))
            cmp["record_only_ark3_vs_stored_window_%s" % lab] = IC.compare(np.load(os.path.join(fdir, "u_%05d.npy" % i)),
                                                                           st)
        cmp["note"] = ("record only: the movie is ARK3 from t = 0 to the end, one solver; the stored window (RK3 h/4 "
                       "from the archived WENO5-Z state at t0) is not joined and not shown")
    else:
        k12 = [i for i, x in enumerate(tt) if x[2] == "spinup_compare"][0]
        if os.path.exists(TGC_SPINUP):
            cmp["t1.2_vs_rk3_spinup"] = IC.compare(np.load(os.path.join(fdir, "u_%05d.npy" % k12)), np.load(TGC_SPINUP))
            cmp["spinup_file"] = TGC_SPINUP
    rows = [json.loads(x) for x in open(rp)]
    done = dict(case=a.case, targets=len(tt), steps_total=nstep, max_halvings_used=max(r["halvings"] for r in rows),
                acfl_max=max(r["acfl"] or 0 for r in rows), dt_min=min(r["dt"] for r in rows if r["dt"]),
                dt_max_used=max(r["dt"] for r in rows if r["dt"]), peak_mib=max(r["peak_mib"] or 0 for r in rows),
                wall_s=time.perf_counter() - tw, compare=cmp, job=os.environ.get("SLURM_JOB_ID"),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    wjson(os.path.join(cdir, "DONE.json"), done)
    say("%s: DONE %s" % (a.case, json.dumps({k: v for k, v in done.items() if k != "compare"})))
    for k, v in cmp.items():
        if isinstance(v, dict) and "all" in v:
            say("%s: %s rel l2 %.4g" % (a.case, k, v["all"]["rel_l2"]))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("plan", "run"))
    p.add_argument("--case", required=True, choices=("KHr_64", "TGC_64"))
    p.add_argument("--out")
    p.add_argument("--lrf", default=LRF_DEF)
    p.add_argument("--pre", default=PRE_DEF)
    p.add_argument("--tgc-setup", default=TGC_SETUP)
    p.add_argument("--max-targets", type=int, default=0, help="smoke: stop after this many targets (no DONE.json)")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        return plan(a)
    if not a.out:
        print("run needs --out")
        return 2
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
