"""Laptop / CPU-dry-run tests of the from-t0 movie job (no jax, no GPU).

    python -B test_vortfull.py [--stored-t0 KH_NPY TGV_NPY] [--render]

1. ic_t0: the rebuilt u(0) of all three cases is finite, positive, (5, 64, 64, 64) float64; heater: rho = 1, u = 0,
   p(centre) = 0.6 (1e-3 + 0.999 (1 - tanh(-0.08 * 128 + ...)) / 2); with --stored-t0, Kelvin-Helmholtz / Taylor-Green
   equal the archived t = 0 snapshots to rel l2 <= 1e-14 per field.
2. vortpre.schedule: n_full dt + dt_last == t0 to roundoff, 0 < dt_last <= dt, dt = the long run's dt.
2b. the sub-step rule (10 Nov, job 28546431 KH NaN): on each case's t = 0 state (numpy, no simulation), h_RK3/4 has the
   logged diffusion number (KH 4.021 > the RK3 limit), and the chosen sub-step keeps the diffusion number <= DN_CAP and
   the JAX-Fluids CFL 0.5 rule; max kappa/(rho c_v) = ml3d.Fields.kappa (the pipeline's own code path).
3. --render: vortfull_movies end to end on synthetic states in a temp dir (a stub ffmpeg), checks frame order, segment
   canvas numbers (t0 = 0 / window start), the 4 stills, vmax over all frames, resume skip.  Deletes its temp dir.
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ic_t0  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def t_ic(stored):
    for c in ("KHr_64", "TGVL_64", "Q1a_64"):
        U, info = ic_t0.build(c)
        check(U.shape == (5, 64, 64, 64) and U.dtype == np.float64 and np.isfinite(U).all() and (U[0] > 0).all(),
              "%s u(0) shape / dtype / finite / rho > 0" % c)
    U, _ = ic_t0.build("Q1a_64")
    p = (5.0 / 3.0 - 1.0) * U[4]
    check(np.all(U[0] == 1.0) and np.all(U[1:4] == 0.0), "heater rho = 1, u = 0")
    r = np.sqrt(3 * (0.5 / 64) ** 2)                       # cell (31, 31, 31) centre at 0.5 - 1/128 on each axis
    want = 0.6 * (1.0e-3 + 0.999 * 0.5 * (1.0 - np.tanh((r - 0.08) * 128.0)))
    check(abs(p[31, 31, 31] / want - 1) < 1e-14, "heater p at the centre cell %.6g vs %.6g" % (p[31, 31, 31], want))
    check(abs(p.min() / (0.6 * 1.0e-3) - 1) < 1e-6, "heater ambient p = 0.6e-3 (T = 1e-3)")
    for c, f in stored.items():
        U, _ = ic_t0.build(c)
        cmp = ic_t0.compare(U, np.load(f))
        worst = max(v["rel_l2"] for k, v in cmp.items() if k != "all" and v["rel_l2"] is not None)
        check(worst <= 1e-14 and cmp["rho_w"]["max_abs"] == 0.0,
              "%s rebuilt u(0) vs the stored t = 0 snapshot: worst field rel l2 %.3g, all %.3g" % (
                  c, worst, cmp["all"]["rel_l2"]))


def t_schedule():
    import vortpre as VP
    for c, s in VP.CASES.items():
        dt, n, dl, te = VP.schedule(c, VP.H_RK3[c])
        check(dt == VP.H_RK3[c] / 4 and 0 < dl <= dt and abs(n * dt + dl - te) <= 4e-16 * te,
              "%s schedule: %d steps + %.4g dt -> %.12g" % (c, n, dl / dt, n * dt + dl))
        nf = n // s["fe"] + 2
        check(nf <= 3000, "%s pre-run saved states %d <= 3000" % (c, nf))
    import vorticity_samples as vs
    import vorticity_movies as vm
    for c in VP.CASES:
        b = vs.RUNS_LATE[vm.CASES[c][0]]
        check(abs(b["t0"] - VP.CASES[c]["t0"]) < 1e-15 and abs(b["dt"] - VP.H_RK3[c] / 4) < 1e-20,
              "%s window start / dt = the existing movie's" % c)


def t_substep():
    import vortpre as VP
    sys.path.insert(0, VP.SI)
    from ml3d.fields3d import Fields
    from ml3d.features3d import sigma_sum
    logged = {"KHr_64": 4.021, "TGVL_64": None, "Q1a_64": 0.2733}       # job 28546431, frame step 0
    for c in VP.CASES:
        U, _ = ic_t0.build(c)
        d = ic_t0.load_setup(c)
        eos = d["material_properties"]["equation_of_state"]
        g, R = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
        kappa_fn = eval(d["material_properties"]["transport"]["thermal_conductivity"]["value"], {"jnp": np, "np": np})
        dx = (1.0 / 64,) * 3
        F = Fields.from_constants(g, R, kappa_fn, dx)
        lim = VP.stab_limits(U, g, R, kappa_fn, VP.case_mu(c), dx, np)
        kmax = float(np.max(F.kappa(U)))
        check(abs(float(lim[3]) / kmax - 1) < 1e-13, "%s max kappa/(rho c_v) %.6g = Fields.kappa" % (c, kmax))
        sig = sigma_sum(dx)
        H = VP.H_RK3[c] / 4
        dn_old = H * kmax * sig
        if logged[c] is not None:
            check(abs(dn_old - logged[c]) < 5e-4, "%s diffusion number at h_RK3/4 = %.4f (job log %.4g)" % (c, dn_old,
                                                                                                     logged[c]))
        dts = VP.stable_dt(lim, dx)
        dt_n, n, dl, te = VP.schedule(c, VP.H_RK3[c])
        for HH, tag in ((dt_n, "full"), (dl, "last")):
            m = VP.n_sub(HH, dts)
            sub = HH / m
            dn = sub * kmax * sig
            jxf = VP.CFL_JXF * min(float(x) for x in lim[:3])
            check(dn <= VP.DN_CAP * (1 + 1e-12) and sub <= jxf * (1 + 1e-12) and abs(m * sub / HH - 1) < 1e-14
                  and (m == 1 or HH / (m - 1) > dts),
                  "%s %s step %.4g: %d sub-steps of %.4g, diffusion number %.4f <= %.2g, <= JAX-Fluids CFL 0.5 dt %.4g"
                  % (c, tag, HH, m, sub, dn, VP.DN_CAP, jxf))
    check(dn_old > 0 and VP.n_sub(VP.H_RK3["KHr_64"] / 4, 1.0) == 1, "n_sub = 1 when the outer step is already stable")


def t_render():
    import vortfull_movies as VF
    import vorticity_samples as vs
    tmp = tempfile.mkdtemp(prefix="vft_", dir=os.environ.get("VFT_TMP") or None)
    try:
        b = vs.RUNS_LATE[0]                                   # Kelvin-Helmholtz
        dt, t0 = b["dt"], b["t0"]
        lrf, pre, out = (os.path.join(tmp, d) for d in ("lrf", "pre", "out"))
        x = (np.arange(64) + 0.5) / 64
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

        def state(a):
            U = np.zeros((5, 64, 64, 64))
            U[0] = 1.0
            U[1] = a * np.sin(2 * np.pi * Y)
            U[2] = a * np.sin(2 * np.pi * X)
            U[4] = 1.0
            return U
        os.makedirs(os.path.join(lrf, "KHr_64", "frames"))
        with open(os.path.join(lrf, "KHr_64", "scalars.jsonl"), "w") as f:
            for s, a in ((0, 1.0), (b["N"], 2.0)):
                np.save(os.path.join(lrf, "KHr_64", "frames", "u_%07d.npy" % s), state(a))
                f.write(json.dumps(dict(step=s, t=t0 + s * dt)) + "\n")
        json.dump(dict(dt=dt, t0=t0, frame_dt=200 * dt, frame_every=200), open(os.path.join(lrf, "KHr_64", "meta.json"), "w"))
        os.makedirs(os.path.join(pre, "KHr_64", "frames"))
        n_full = int(t0 // dt)
        fe = 8000
        with open(os.path.join(pre, "KHr_64", "scalars.jsonl"), "w") as f:
            for s, a in ((0, 0.5), (8000, 3.0), (16000, 0.7), (n_full + 1, 0.9)):
                np.save(os.path.join(pre, "KHr_64", "frames", "u_%07d.npy" % s), state(a))
                f.write(json.dumps(dict(step=s, t=(s * dt if s <= n_full else t0), acfl_wave=0.01 + 1e-6 * s)) + "\n")
        json.dump(dict(dt=dt, frame_every=fe, frame_dt=fe * dt), open(os.path.join(pre, "KHr_64", "meta.json"), "w"))
        json.dump(dict(nsteps=n_full + 1, t_end=t0), open(os.path.join(pre, "KHr_64", "DONE.json"), "w"))
        json.dump(dict(new_vs_stored={"all": {"rel_l2": 0.0}}), open(os.path.join(pre, "KHr_64", "continuity.json"), "w"))
        stub = os.path.join(tmp, "bin")
        os.makedirs(stub)
        if os.name == "nt":
            with open(os.path.join(stub, "ffmpeg.bat"), "w") as f:
                f.write('@echo off\r\nset "last="\r\nfor %%a in (%*) do set "last=%%~a"\r\ntype nul > "%last%"\r\n')
        else:
            p = os.path.join(stub, "ffmpeg")
            with open(p, "w") as f:
                f.write('#!/bin/sh\nfor a in "$@"; do last="$a"; done\n: > "$last"\n')
            os.chmod(p, 0o755)
        os.environ["PATH"] = stub + os.pathsep + os.environ["PATH"]
        seen = []
        orig = vs.render_slices

        def spy(run, sx, sy, sz, outp, vmax=None):
            seen.append((os.path.basename(outp), run["t"], run["t0"], run["N"], run["acfl"], vmax))
            return orig(run, sx, sy, sz, outp, vmax=vmax)
        vs.render_slices = spy

        class InProc:                                         # the spy must see the calls: map in this process
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def map(self, f, it, chunksize=None):
                return list(map(f, it))
        VF.mp.Pool = InProc
        sys.argv = ["vortfull_movies.py", lrf, pre, out, "--workers", "1", "--cases", "KHr_64"]
        rc = VF.main()
        check(rc == 0, "render rc 0")
        seen.sort()
        ts = [s[1] for s in seen]
        check(len(seen) == 5 and ts == sorted(ts) and ts[0] == 0.0 and abs(ts[3] - t0) < 1e-12,
              "5 frames (3 pre + 2 long), increasing t, from 0, window start 4th: %s" % ["%.4g" % t for t in ts])
        check([s[2] for s in seen] == [0.0, 0.0, 0.0, t0, t0], "canvas t0 per segment")
        check(seen[0][4] == 0.01 + 1e-6 * (n_full + 1) and seen[3][4] == b["acfl"], "canvas CFL per segment")
        U3 = state(3.0)
        vmax_want = float(np.abs(vs.mid_slices(U3)[2]).max())
        check(all(abs(s[5] - vmax_want) < 1e-12 for s in seen), "vmax = max over all frames (%.4g)" % vmax_want)
        summ = json.load(open(os.path.join(out, "final", "summary_KHr_64.json")))
        check([s["tag"] for s in summ["stills"]] == ["t0", "window_start", "middle", "end"] and
              summ["stills"][1]["t"] == t0, "4 stills: t0, window start, middle, end")
        fin = os.path.join(out, "final", "Kelvin-Helmholtz")
        check(sorted(os.listdir(fin)) == ["Kelvin-Helmholtz_vorticity_slices_and_box_movie_from_t0_RK3.mp4", "stills"]
              and all(f.endswith(".png") for f in os.listdir(os.path.join(fin, "stills"))),
              "final folder: the mp4 + PNG-only stills")
        n0 = len(seen)
        rc = VF.main()
        check(rc == 0 and len(seen) == n0, "second call: skipped by the marker")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    st = {}
    if "--stored-t0" in sys.argv:
        i = sys.argv.index("--stored-t0")
        st = {"KHr_64": sys.argv[i + 1], "TGVL_64": sys.argv[i + 2]}
    t_ic(st)
    if "--no-schedule" not in sys.argv:
        t_schedule()
        t_substep()
    if "--render" in sys.argv:
        t_render()
    print("== %s (%d failures)" % ("ALL OK" if not FAILS else "FAILED", len(FAILS)))
    sys.exit(1 if FAILS else 0)
