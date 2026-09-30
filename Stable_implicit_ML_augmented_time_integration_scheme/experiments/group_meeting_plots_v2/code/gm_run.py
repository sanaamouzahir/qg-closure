"""All group-meeting animations of ONE run (group_meeting_plots_v2, 2026-09-29), per animation_plots_instructions.md sec. 5.

    python gm_run.py <data_run_dir> <gm_name> [--only 2d 3d surf collapse] [--serial]

<data_run_dir>: the run root whose outputs are animated (the denser-save re-run under reruns/, or the archived run when
its save cadence is kept).  <gm_name>: <case>__<run> (the experiments/videos_group_meeting folder name).
Writes $GM_OUT_BASE/<gm_name>/ : frames*/ (PNG only), animation*.mp4 (plotstyle.FPS = 4.5 fps since 2026-09-30), json/.
The animation set follows the run's initial-condition kind (run.json ic.kind), all-folder conventions 2026-09-30 (A):
  ball, shock (max rho >= 1.5 rho0)  surface p = 2 p0 coloured by v_r
  ball, kappa0 > 0                   surface T = T0 + (Tmax(t) - T0)/2 coloured by v_r (heat front)
  ball                               anim3d; anim2d; collapse
  blobs (P1 hot spots)               anim3d; heat front (as above); anim2d at the hot-spot plane z nearest 0.5
  tgv                                anim3d; surface |omega| = max|omega|(t)/2 coloured by T; anim2d
  kh                                 anim3d; surface T = 2.5 coloured by T; anim2d (normal z)
  slab                               anim3d; surface p = 2 p0 (p0 = p_bg) coloured by v_r; heat front; anim2d --plane y
  shock_blobs (clouds)               anim3d; surface p = 2 p0 (p0 = p_1) coloured by v_r; surface T = 0.6 coloured by T; anim2d
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme")
GM = os.path.join(HOME, "experiments", "group_meeting_plots_v2")
GM_OUT = os.environ.get("GM_OUT_BASE", GM)      # pilot 2026-09-30: output base override (pilot_conventions/), code_pilot/
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HOME, "tools"))


def max_rho(run, outputs):
    from animplots import loaders
    m = 0.0
    for t, p in outputs:
        m = max(m, float(np.max(run["rp"]._read(p, "rho"))))
    return m


def plan(run_dir):
    from animplots import loaders
    run = loaders.load_run(run_dir)
    raw = run["raw"]; kind = raw["ic"]["kind"]
    outputs = loaders.list_outputs(run)
    jobs, notes = [], {}
    A = lambda *x: list(x)
    # all-folder conventions (Sanaa 2026-09-30, A): one surface per animation, title = surface + level + colouring field
    #   shock front p = 2 p0 coloured by v_r   : blasts that form a shock (max rho >= 1.5 rho0), SLAB, clouds (BLOBS)
    #   heat front T = T0 + (Tmax(t) - T0)/2   : conduction cases (blasts with kappa0 > 0, hot spots, SLAB), coloured by v_r
    #   clouds T = 0.6 coloured by T;  KH interface T = 2.5 coloured by T;  TGV |omega| = max|omega|(t)/2 coloured by T
    if kind == "ball":
        mr = max_rho(run, outputs); rho0 = float(raw["ic"].get("rho", 1.0))
        shock = mr >= 1.5 * rho0
        notes.update(max_rho=mr, shock_formed=bool(shock), shock_rule="max rho >= 1.5 rho0 over the run")
        jobs += [("3d", A("anim3d"))]
        if shock:
            notes["p_level"] = "2 p0"
            jobs += [("surf_p", A("anim3d_surface", "--surface", "p", "--level", "2p0", "--color", "vr"))]
        if float(raw["kappa0"]) > 0:
            notes["T_level"] = "halfmax: T0 + (max T(t) - T0)/2"
            jobs += [("surf_T", A("anim3d_surface", "--surface", "T", "--level", "halfmax", "--color", "vr"))]
        jobs += [("2d", A("anim2d")), ("collapse", A("anim_collapse"))]
    elif kind == "blobs":
        zs = [float(c[2]) for c in raw["ic"]["centres"]]
        z = min(zs, key=lambda v: abs(v - 0.5)); notes["plane_z"] = z
        notes["T_level"] = "halfmax: T0 + (max T(t) - T0)/2"
        jobs += [("3d", A("anim3d")), ("surf_T", A("anim3d_surface", "--surface", "T", "--level", "halfmax", "--color", "vr")),
                 ("2d", A("anim2d", "--plane", "z", "--at", "%.6g" % z))]
    elif kind == "tgv":
        notes["omega_level"] = "halfmax: max|omega|(t)/2"
        jobs += [("3d", A("anim3d")), ("surf_omega", A("anim3d_surface", "--surface", "omega", "--level", "halfmax", "--color", "T")),
                 ("2d", A("anim2d", "--plane", "z"))]
    elif kind == "kh":
        notes["T_level"] = 2.5
        jobs += [("3d", A("anim3d")), ("surf_T", A("anim3d_surface", "--surface", "T", "--level", "2.5", "--color", "T")),
                 ("2d", A("anim2d", "--plane", "z"))]
    elif kind == "slab":
        from runplots.conventions import slab_p_bg
        pbg = slab_p_bg(raw)
        if abs(pbg / float(run["p0"]) - 1) > 1e-12:
            raise SystemExit("slab: p_bg %r != R rho0 T0 %r" % (pbg, run["p0"]))
        notes.update(p_level="2 p0", p0=pbg, T_level="halfmax: T0 + (max T(t) - T0)/2")
        jobs += [("3d", A("anim3d")), ("surf_p", A("anim3d_surface", "--surface", "p", "--level", "2p0", "--color", "vr")),
                 ("surf_T", A("anim3d_surface", "--surface", "T", "--level", "halfmax", "--color", "vr")),
                 ("2d", A("anim2d", "--plane", "y"))]
    elif kind == "shock_blobs":
        p1 = float(raw["ic"]["p1"])
        notes.update(p_level="2 p0", p0=p1, T_level=0.6)
        jobs += [("3d", A("anim3d")),
                 ("surf_p", A("anim3d_surface", "--surface", "p", "--level", "2p0", "--color", "vr", "--p0", repr(p1),
                              "--p0-def", r"$p_0=p_1=%s$ (pressure of the unshocked gas)" % ("%.4g" % p1))),
                 ("surf_T", A("anim3d_surface", "--surface", "T", "--level", "0.6", "--color", "T")),
                 ("2d", A("anim2d"))]
    else:
        raise SystemExit(f"unknown ic kind {kind}")
    return run, outputs, jobs, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("gm_name")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    out = os.path.join(GM_OUT, a.gm_name)
    os.makedirs(os.path.join(out, "json"), exist_ok=True)
    os.makedirs(os.path.join(GM_OUT, "logs", a.gm_name), exist_ok=True)
    run, outputs, jobs, notes = plan(a.run_dir)
    if a.only:
        jobs = [j for j in jobs if j[0] in a.only]
    rec = dict(data_run_dir=os.path.abspath(a.run_dir), gm_name=a.gm_name, n_outputs=len(outputs),
               t_first=outputs[0][0], t_last=outputs[-1][0], jobs=[j[0] for j in jobs], notes=notes,
               dropped_duplicate_files=len(run.get("dropped_duplicates", [])), started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(json.dumps(rec), flush=True)
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.path.join(HOME, "tools") + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    procs = []
    for name, args in jobs:
        cmd = [sys.executable, "-m", "animplots.%s" % args[0], a.run_dir, "--out", out, "--every", str(a.every)] + args[1:]
        log = open(os.path.join(GM_OUT, "logs", a.gm_name, name + ".log"), "w")
        log.write(" ".join(cmd) + "\n"); log.flush()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
        procs.append((name, p, log))
        if a.serial:
            p.wait()
    rc = {}
    for name, p, log in procs:
        rc[name] = p.wait(); log.close()
    rec.update(returncodes=rc, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    jp = os.path.join(out, "json", "gm_run.json")
    if a.only and os.path.exists(jp):                        # partial redo: merge into the full record
        full = json.load(open(jp))
        full.setdefault("redo", []).append(rec)
        full["returncodes"] = dict(full.get("returncodes", {}), **rc)
        rec = full
    json.dump(rec, open(jp, "w"), indent=1)
    print(json.dumps(rc), flush=True)
    sys.exit(0 if all(v == 0 for v in rc.values()) else 1)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
