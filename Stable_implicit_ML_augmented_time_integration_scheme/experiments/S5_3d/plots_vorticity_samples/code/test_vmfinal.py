"""Laptop tests (no jax) of the final-movie job (10 Nov): vmark3's target times / step plan and vortfinal end to end.

    python -B test_vmfinal.py

0. (11 Nov, one solver per movie) seam_gate: identical join -> ratio 0, passes; 9x / 11x the one-frame change -> pass /
   refuse; time mismatch / zero one-frame change -> refuse; the recorded production numbers: weak heater (pre-run vs the
   stored window, rho_u 0.2207 vs 9.9e-4) REFUSED, high-q Taylor-Green (worst rho_w 2.26e-3 vs 2.18e-2) passes.
   vwin.grid: the window re-run starts from the pre-run's own landing file, on the stored window's grid; t mismatch ->
   refused.
1. vmark3.targets on synthetic run folders: KH = 0, fd, 2 fd, ... < t0, then EXACTLY the stored window's frame times (all
   movie frames, ARK3 to the end); TGC = EXACTLY the high-q
   movie's times (pre-run s dt for s < nsteps by frame_every, then the long run's scalars t) plus 1.2 (record only),
   strictly increasing.  n_steps: (tb - ta) / n <= dt_max, n minimal, n equal steps land on tb; the production numbers:
   KH 5 steps per frame interval (10 h of 50 h), TGC 4 per interval.
2. vortfinal on synthetic folders for all 7 cases: every movie and field rendered (vorticity everywhere, temperature for
   the four heat cases), stills, captions naming solver / step / span; NO 'CFL' on any canvas; KH and the low-q
   Taylor-Green take their frames from the ARK3 records (movie frames only; the record-only landings excluded); the
   KH movie is ARK3 only (no stored frame); the weak heater = pre-run + the window re-run (never the stored window), its
   join gated (passes, bit-equal start) and its caption without 'jump'; a missing ARK3 run / window re-run -> that movie
   is not rendered (rc 1); a join over 10x the one-frame change -> not rendered, FAILED json, rc 3.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vorticity_samples as vs  # noqa: E402
import vmark3 as V  # noqa: E402
import test_renderer_spec as TR  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FAILS = []


def check(cond, msg):
    print((("ok   " if cond else "FAIL ") + msg).encode("ascii", "backslashreplace").decode(), flush=True)
    if not cond:
        FAILS.append(msg)


def wj(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(o, open(p, "w"))


def mk_lrf(root, case, t0, dt, fe, nframes, seed):
    d = os.path.join(root, case)
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    rows = []
    for k in range(nframes):
        s = k * fe
        np.save(os.path.join(d, "frames", "u_%07d.npy" % s), TR.state(seed + k, amp=0.1 + 0.05 * k))
        rows.append(dict(step=s, t=t0 + s * dt, acfl_wave=0.01))
    wj(os.path.join(d, "meta.json"), dict(t0=t0, dt=dt, frame_every=fe, nsteps=(nframes - 1) * fe, frame_dt=fe * dt,
                                          gas=dict(gamma=vs.GAMMA, R=vs.R_GAS)))
    with open(os.path.join(d, "scalars.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def mk_pre(root, case, dt, fe, nsteps, seed):
    d = os.path.join(root, case)
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    fx, rows = [], []
    for s in list(range(0, nsteps, fe)) + [nsteps]:
        np.save(os.path.join(d, "frames", "u_%07d.npy" % s), TR.state(seed + s, amp=0.2))
        fx.append(dict(step=s, dt=dt))
        rows.append(dict(step=s, t=s * dt, acfl_wave=0.01))
    wj(os.path.join(d, "meta.json"), dict(dt=dt, frame_every=fe, frame_extras=fx))
    wj(os.path.join(d, "DONE.json"), dict(nsteps=nsteps))
    with open(os.path.join(d, "scalars.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def mk_ark3(root, case, tt, h_case, dt_max, seed):
    d = os.path.join(root, case)
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    rows, tot = [], 0
    for i, (t, movie, tag) in enumerate(tt):
        np.save(os.path.join(d, "frames", "u_%05d.npy" % i), TR.state(seed + i, amp=0.3))
        if i == 0:
            rows.append(dict(i=0, t=0.0, movie=True, tag=tag, dt=None, n=0, halvings=0, steps_total=0))
            continue
        n = V.n_steps(tt[i - 1][0], t, dt_max)
        tot += n
        rows.append(dict(i=i, t=t, movie=movie, tag=tag, dt=(t - tt[i - 1][0]) / n, n=n, halvings=0, steps_total=tot))
    with open(os.path.join(d, "records.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    wj(os.path.join(d, "DONE.json"), dict(targets=len(tt)))
    wj(os.path.join(d, "meta.json"), dict(h_rk3_case=h_case))


def t_targets(tmp):
    lrf, pre = os.path.join(tmp, "lrf"), os.path.join(tmp, "pre")
    hk, ht = V.H_KH, V.H_TGVL
    mk_lrf(lrf, "KHr_64", 1.6003562338377446, hk / 4, 200, 3, 100)
    mk_lrf(lrf, "TGVL_64", 1.200002502511097, ht / 4, 200, 4, 200)
    mk_pre(pre, "TGVL_64", ht / 4, 200, 11765, 300)
    tk = V.targets("KHr_64", lrf, pre)
    V.check_targets(tk)
    fd = 200 * hk / 4
    win = [1.6003562338377446 + s * hk / 4 for s in (0, 200, 400)]
    check(len(tk) == 87 and all(m for _, m, _ in tk) and [t for t, _, _ in tk[84:]] == win and
          all(abs(tk[k][0] - k * fd) < 1e-15 for k in range(84)),
          "KH targets: 84 frames every frame_dt, then EXACTLY the stored window's frame times, all movie (%d)" % len(tk))
    tg = V.targets("TGC_64", lrf, pre)
    V.check_targets(tg)
    movie = [t for t, m, _ in tg if m]
    want = [s * ht / 4 for s in range(0, 11765, 200)] + [1.200002502511097 + s * ht / 4 for s in (0, 200, 400, 600)]
    check(movie == want, "TGC movie times = the high-q movie's (pre + long) exactly (%d)" % len(movie))
    check([x for x in tg if not x[1]] == [(1.2, False, "spinup_compare")], "TGC: t = 1.2 record-only target")
    for case, tt, per in (("KHr_64", tk, 5), ("TGC_64", tg, 4)):
        dm = V.DT_MAX[case]
        ns = [V.n_steps(tt[i - 1][0], tt[i][0], dm) for i in range(1, len(tt))]
        ok = all((tt[i][0] - tt[i - 1][0]) / n <= dm * (1 + 1e-12) and
                 (n == 1 or (tt[i][0] - tt[i - 1][0]) / (n - 1) > dm * (1 + 1e-12))
                 for i, n in zip(range(1, len(tt)), ns))
        land = max(abs(tt[i - 1][0] + n * ((tt[i][0] - tt[i - 1][0]) / n) - tt[i][0]) for i, n in zip(range(1, len(tt)), ns))
        full = [n for i, n in zip(range(1, len(tt)), ns) if abs((tt[i][0] - tt[i - 1][0]) - 200 * (hk if case == "KHr_64"
                                                                                                    else ht) / 4) < 1e-12]
        check(ok and land < 1e-14 and set(full) == {per}, "%s: n minimal, dt <= dt_max, lands (%.2g); %d steps per full "
              "frame interval" % (case, land, per))
    return lrf, pre, tk, tg


def t_final(tmp, lrf, pre, tk, tg):
    import vortfinal as VF
    mk_lrf(lrf, "H1_64", 1.1000093072655746, 2.787244331609834e-06, 12, 3, 400)
    mk_lrf(lrf, "Q1a_64", 0.6000233500242771, 2.316931590076185e-05, 4, 3, 500)     # the stored window: never shown
    q_dt = 2.316931590076185e-05
    q_t0 = 0.6000233500242771
    mk_pre(pre, "Q1a_64", q_dt, 12, 36, 600)
    wj(os.path.join(pre, "Q1a_64", "DONE.json"), dict(nsteps=36, t_end=q_t0))
    # the window re-run (vwin.py layout = run_lrf's): frame 0 IS the pre-run's landing file (its DONE t_end = t0)
    qwin = os.path.join(tmp, "qwin")
    mk_lrf(qwin, "Q1a_64", q_t0, q_dt, 4, 3, 550)
    shutil.copyfile(os.path.join(pre, "Q1a_64", "frames", "u_%07d.npy" % 36),
                    os.path.join(qwin, "Q1a_64", "frames", "u_%07d.npy" % 0))         # = vwin: starts from the landing
    wj(os.path.join(qwin, "Q1a_64", "DONE.json"), dict(nsteps=8))
    # high-q Taylor-Green: the stored window start = the pre-run landing (a passing join, as in production: ratio 0.10)
    shutil.copyfile(os.path.join(lrf, "TGVL_64", "frames", "u_%07d.npy" % 0),
                    os.path.join(pre, "TGVL_64", "frames", "u_%07d.npy" % 11765))
    wj(os.path.join(pre, "TGVL_64", "DONE.json"), dict(nsteps=11765, t_end=1.200002502511097))
    mk_lrf(lrf, "HOT_64", 0.0, 8.076197536638303e-09, 300, 3, 700)
    ark = os.path.join(tmp, "ark3")
    mk_ark3(ark, "KHr_64", tk[:3] + tk[-2:], V.H_KH, V.DT_MAX["KHr_64"], 800)
    tgs = [x for x in tg if x[0] < 0.1] + [x for x in tg if not x[1]] + [x for x in tg if x[0] > 1.2][:2]
    tgs.sort(key=lambda x: x[0])
    mk_ark3(ark, "TGC_64", tgs, 2.8013269939293653e-05, V.DT_MAX["TGC_64"], 900)
    refs = {}
    for nm, h in (("shc", VF.H1_H), ("shv", VF.SHV_H)):
        rd, sd = os.path.join(tmp, nm, "ref"), os.path.join(tmp, nm, "start")
        os.makedirs(rd), os.makedirs(sd)
        np.save(os.path.join(sd, "h4_000000.npy"), TR.state(1000, amp=0.05))
        for c in (100, 200, 250):
            np.save(os.path.join(rd, "h4_%06d.npy" % c), TR.state(1000 + c, amp=0.05))
        st = os.path.join(tmp, nm, "stock.npy")
        np.save(st, TR.state(999, amp=0.0))
        refs[nm] = (rd, sd, st)
    out = os.path.join(tmp, "final")
    args = [sys.executable, "-B", os.path.join(HERE, "vortfinal.py"), out, "--lrf", lrf, "--pre", pre, "--ark3", ark,
            "--q1a-window", qwin, "--shc-ref", refs["shc"][0], "--shc-start", refs["shc"][1], "--shc-stock", refs["shc"][2],
            "--shv-ref", refs["shv"][0], "--shv-start", refs["shv"][1], "--shv-stock", refs["shv"][2], "--workers", "4"]
    env = dict(os.environ, PATH=os.path.dirname(stub_ffmpeg(tmp)) + os.pathsep + os.environ.get("PATH", ""))
    r = subprocess.run(args, capture_output=True, text=True, env=env)
    print(r.stdout[-3000:], r.stderr[-3000:])
    check(r.returncode == 0, "vortfinal rc 0")
    sm = json.load(open(os.path.join(out, "summary_final.json")))
    keys = sorted(sm)
    want = {("Kelvin-Helmholtz", "vorticity"), ("Taylor-Green_high-q", "vorticity"), ("Taylor-Green_low-q", "vorticity"),
            ("Strong-heater_constant-density", "vorticity"), ("Strong-heater_constant-density", "temperature"),
            ("Strong-heater_variable-density", "vorticity"), ("Strong-heater_variable-density", "temperature"),
            ("Weak-heater", "vorticity"), ("Weak-heater", "temperature"), ("Hot-bump", "vorticity"),
            ("Hot-bump", "temperature")}
    got = {(k.split("|")[0], k.split("|")[2]) for k in keys}
    check(got == want, "all 7 cases, vorticity everywhere, temperature for the 4 heat cases (%d movies)" % len(keys))
    check(sum(1 for k in keys if k.startswith("Strong-heater_constant-density")) == 4,
          "constant-density strong heater: 2 movies (reference 0 -> 48h + c h, stored window) x 2 fields")
    kh = [v for k, v in sm.items() if k.startswith("Kelvin-Helmholtz|")][0]
    check(kh["frames"] == 5 and kh["t_first"] == 0.0 and abs(kh["t_last"] - (1.6003562338377446 + 400 * V.H_KH / 4))
          < 1e-12, "KH: ARK3 frames only, from t = 0 to the window end (%d frames)" % kh["frames"])
    import argparse
    ns = argparse.Namespace(lrf=lrf, pre=pre, ark3=ark, q1a_window=qwin, shc_ref=refs["shc"][0],
                            shc_start=refs["shc"][1], shc_stock=refs["shc"][2], shv_ref=refs["shv"][0],
                            shv_start=refs["shv"][1], shv_stock=refs["shv"][2])
    mv = {(m[1], m[2]): m[5] for m in VF.movies(ns)}
    khp = [f["path"] for f in mv[("Kelvin-Helmholtz", "from_t0")]]
    check(all(p.startswith(ark) for p in khp) and len(VF.joins(mv[("Kelvin-Helmholtz", "from_t0")])) == 0,
          "KH: every frame from the ARK3 run, no join")
    wh = mv[("Weak-heater", "from_t0")]
    check(not any(p["path"].startswith(lrf) for p in wh) and len(VF.joins(wh)) == 1 and
          sum(1 for p in wh if p["path"].startswith(qwin)) == 3,
          "weak heater: pre-run + window re-run frames, none from the stored window, one join")
    cw = json.load(open(os.path.join(out, "continuity", "Weak-heater_from_t0.json")))
    ct = json.load(open(os.path.join(out, "continuity", "Taylor-Green_high-q_from_t0.json")))
    check(cw["ok"] and cw["joins"][0]["bit_equal"] and cw["joins"][0]["max_ratio"] == 0.0 and ct["ok"],
          "continuity.json: weak-heater join bit-equal (ratio 0), Taylor-Green join gated and passed")
    wcap = " ".join(open(os.path.join(out, "Weak heater", f)).read() for f in os.listdir(os.path.join(out, "Weak heater"))
                    if f.startswith("caption_"))
    check("jump" not in wcap.lower() and "continuity gate passed" in wcap and "own state" in wcap and
          "stored" not in wcap, "weak-heater captions: gate passed, continues from its own state, no 'jump' / 'stored'")
    check(not [f for f in os.listdir(out) if f.startswith("FAILED_")], "no FAILED json when every join passes")
    lo = [v for k, v in sm.items() if k.startswith("Taylor-Green_low-q|")][0]
    check(lo["frames"] == sum(1 for x in tgs if x[1]), "low-q TG: only movie targets (t = 1.2 record excluded)")
    for folder in {v["folder"] for v in sm.values()}:
        caps = [f for f in os.listdir(os.path.join(out, folder)) if f.startswith("caption_")]
        txt = " ".join(open(os.path.join(out, folder, f)).read() for f in caps)
        check(caps and "t = " in txt and ("ARK3" in txt or "SSP-RK3" in txt) and "dt" in txt,
              "%s: captions name solver, step and span" % folder)
    shc = open(os.path.join(out, "Strong heater, constant density", [f for f in os.listdir(os.path.join(
        out, "Strong heater, constant density")) if f.startswith("caption_vorticity_t0")][0])).read()
    check("smooth Rusanov" in shc and "%.6g" % (48 * VF.H1_H) in shc, "reference caption: smooth flux, warm-up 48 h")
    # no CFL on any canvas: render one frame directly with the production run dict and read its texts
    U = TR.state(5)
    mids, faces = vs.views(U, "T")
    run = dict(vs.RUNS_LATE[3], name="Weak heater", N=1, t=0.1, t0=0.0, dt=1e-5, M=0.25, h=4e-5, method=VF.RK3,
               cfl_mode="none", acfl=0.0)
    fig = TR.capture(lambda: vs.render_slices(run, *mids, os.path.join(tmp, "nocfl.png"), faces=faces, field="T"))
    check(not [t.get_text() for t in fig.texts if "CFL" in t.get_text()], "cfl_mode none: no CFL text on the canvas")
    # every movie's first and last frame, both fields, rendered in-process from vortfinal's own run dicts
    bad, n = [], 0
    for folder, slug, part, base, name, fr, fields, fps in VF.movies(ns):
        runs = VF.run_dicts(base, name, slug, fr)
        for k in (0, len(fr) - 1):
            U = np.load(fr[k]["path"])
            for f in fields:
                mids, faces = vs.views(U, f)
                fig = TR.capture(lambda: vs.render_slices(runs[k], *mids, os.path.join(tmp, "chk.png"), faces=faces,
                                                          field=f, lim=vs.scale_of(list(mids) + list(faces), f)))
                n += 1
                txt = [t.get_text() for t in fig.texts] + [x for ax in fig.axes for x in (
                    ax.get_title(), ax.get_xlabel(), ax.get_ylabel())]
                ims = [im for ax in fig.axes for im in ax.get_images()]
                has3d = any(ax.name == "3d" for ax in fig.axes)
                W, H = fig.get_size_inches()
                sq = [abs(ax.get_position().width * W - ax.get_position().height * H) < 1e-9
                      for ax in fig.axes if ax.get_images()]
                if any("CFL" in t for t in txt):
                    bad.append((slug, f, "CFL text"))
                if len(ims) != 3 or any(im.get_interpolation() != "gaussian" for im in ims):
                    bad.append((slug, f, "interpolation", [im.get_interpolation() for im in ims]))
                if has3d != (slug in VF.BOX_SLUGS):
                    bad.append((slug, f, "box panel", has3d))
                if not (len(sq) == 3 and all(sq)):
                    bad.append((slug, f, "slice panels not square", sq))
                if any(ax.get_position().x0 < 0 or ax.get_position().x1 > 1 for ax in fig.axes):
                    bad.append((slug, f, "panel outside the canvas"))
                plt.close("all")
    check(not bad and n >= 26, "%d frames of all movies: no CFL text, 3 gaussian imshows, box only for KH / both "
          "Taylor-Greens, square unstretched slice panels inside the canvas (%s)" % (n, bad[:3]))
    # a missing ARK3 run: KH not rendered, rc 1
    shutil.rmtree(os.path.join(ark, "KHr_64"))
    r = subprocess.run(args[:3] + [os.path.join(tmp, "final2")] + args[4:] + ["--only", "Kelvin-Helmholtz"],
                       capture_output=True, text=True, env=env)
    check(r.returncode == 1 and "NO FRAMES" in r.stdout, "KH without its ARK3 run: not rendered, rc 1")
    # the weak heater without its window re-run: not rendered (never the stored window), rc 1
    a2 = list(args)
    a2[a2.index("--q1a-window") + 1] = os.path.join(tmp, "no_such_window")
    r = subprocess.run(a2[:3] + [os.path.join(tmp, "final3")] + a2[4:] + ["--only", "Weak-heater"], capture_output=True,
                       text=True, env=env)
    check(r.returncode == 1 and "NO FRAMES" in r.stdout, "weak heater without its window re-run: not rendered, rc 1")
    # a join from another solver's state (the incident): window frame 0 != the pre-run landing, one-frame change small
    bw = os.path.join(tmp, "qwin_bad")
    shutil.copytree(qwin, bw)
    f0 = TR.state(4242, amp=0.2)
    np.save(os.path.join(bw, "Q1a_64", "frames", "u_%07d.npy" % 0), f0)
    np.save(os.path.join(bw, "Q1a_64", "frames", "u_%07d.npy" % 4), f0 * (1.0 + 1e-4))
    a3 = list(args)
    a3[a3.index("--q1a-window") + 1] = bw
    o4 = os.path.join(tmp, "final4")
    r = subprocess.run(a3[:3] + [o4] + a3[4:] + ["--only", "Weak-heater"], capture_output=True, text=True, env=env)
    fj = os.path.join(o4, "FAILED_Weak-heater_from_t0.json")
    check(r.returncode == 3 and "CONTINUITY GATE REFUSED" in r.stdout and os.path.exists(fj) and
          not os.path.exists(os.path.join(o4, "Weak heater")) and
          json.load(open(os.path.join(o4, "continuity", "Weak-heater_from_t0.json")))["ok"] is False,
          "a seam > 10x the one-frame change: refused, not rendered, FAILED json, continuity.json, rc 3")


def t_gate(tmp):
    import seam_gate as SG
    a = TR.state(11, amp=0.2)
    d = TR.state(12, amp=0.2) - a
    ok, rec = SG.gate(a, a, a + 1e-3 * d, t_landing=0.5, t_first=0.5)
    check(ok and rec["max_ratio"] == 0.0 and rec["bit_equal"], "gate: identical join -> ratio 0, passes")
    ok9, r9 = SG.gate(a + 9e-3 * d, a, a + 1e-3 * d)
    ok11, r11 = SG.gate(a + 11e-3 * d, a, a + 1e-3 * d)
    check(ok9 and not ok11 and abs(r9["max_ratio"] - 9) < 1e-9 and abs(r11["max_ratio"] - 11) < 1e-9,
          "gate: 9x passes, 11x refused (%.6g, %.6g)" % (r9["max_ratio"], r11["max_ratio"]))
    okt, _ = SG.gate(a, a, a + 1e-3 * d, t_landing=0.5, t_first=0.5 + 1e-6)
    okz, rz = SG.gate(a + 1e-3 * d, a, a)
    check(not okt and not okz and rz["max_ratio"] == float("inf"), "gate: time mismatch / zero one-frame change refused")
    # the recorded production numbers (pre_runs/<case>/continuity.json, seam rel l2 vs one-frame rel l2 per field)
    q = dict(rho=(0.05279, 2.593e-4), rho_u=(0.22069, 9.904e-4), E=(0.19816, 8.037e-4))
    t = dict(rho=(4.866e-5, 2.729e-3), rho_u=(8.185e-4, 1.5685e-2), rho_w=(2.2577e-3, 2.1810e-2), E=(5.924e-5, 4.024e-3))
    rq = max(s / c for s, c in q.values())
    rt = max(s / c for s, c in t.values())
    check(rq > SG.FACTOR and rt <= SG.FACTOR, "production: weak-heater stored join ratio %.0f REFUSED, high-q "
          "Taylor-Green ratio %.3f passes" % (rq, rt))
    # vwin.grid on synthetic folders
    import vwin
    pre, lrf = os.path.join(tmp, "g_pre"), os.path.join(tmp, "g_lrf")
    h = 9.26772636030474e-05
    wj(os.path.join(lrf, "Q1a_64", "meta.json"), dict(t0=0.6000233500242771, dt=h / 4, h_rk3=h, frame_every=4,
                                                      scalar_every=4, nsteps=4040, T_end=0.693627386263355))
    wj(os.path.join(pre, "Q1a_64", "DONE.json"), dict(nsteps=25898, t_end=0.6000233500242771))
    g = vwin.grid(pre, lrf)
    check(g["start"] == os.path.join(pre, "Q1a_64", "frames", "u_0025898.npy") and g["nsteps"] == 4040 and
          g["fe"] == 4 and g["dt"] == h / 4, "vwin.grid: starts from the pre-run's landing file, on the stored grid")
    wj(os.path.join(pre, "Q1a_64", "DONE.json"), dict(nsteps=25898, t_end=0.6))
    try:
        vwin.grid(pre, lrf)
        refused = False
    except SystemExit:
        refused = True
    check(refused, "vwin.grid: pre-run t_end != window t0 -> refused")


def stub_ffmpeg(tmp):
    d = os.path.join(tmp, "bin")
    os.makedirs(d, exist_ok=True)
    if os.name == "nt":
        p = os.path.join(d, "ffmpeg.bat")
        open(p, "w").write("@echo off\r\nfor %%a in (%*) do set last=%%a\r\ntype nul > %last%\r\n")
    else:
        p = os.path.join(d, "ffmpeg")
        open(p, "w").write('#!/bin/sh\nfor a; do last=$a; done\n: > "$last"\n')
        os.chmod(p, 0o755)
    return p


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="vmfinal_")
    try:
        t_gate(tmp)
        lrf, pre, tk, tg = t_targets(tmp)
        t_final(tmp, lrf, pre, tk, tg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("== %s (%d failures)" % ("ALL OK" if not FAILS else "FAILED", len(FAILS)))
    sys.exit(1 if FAILS else 0)
