"""jx_s0.py -- S0 of the JAX-Fluids census (spec section 3), J1: the UNCHANGED stock example (examples_3D/02_hit,
HIT_decay.json + numerical_setup.json, staged sha-checked copies) run by JAX-Fluids' own SimulationManager.simulate (its own
RK3 at CFL 0.9, ALDM, 32^3, to the stock end time 5.0, saved every 0.1), then the density rms over the cells at every
saved time against the shipped Spyropoulos & Blaisdell (1996) data of the stock Mach number (config s0: case 2,
tau = 0.85 as run.py).  Difference = max over the reference points (tau t_ref <= end time) of |rms_JXF(tau t_ref) -
rms_DNS| (linear interpolation of the JAX-Fluids series), reported absolute and over max rms_DNS; reproduces iff the
latter <= config s0.tol_max_abs_over_ref_peak (else exit 3: STOP J1).  Writes OUT/s0.json, OUT/s0_series.csv.
    <jax py> -B jx_s0.py run --config CFG --inputs DIR --out OUT
    python -B jx_s0.py compare --config CFG --inputs DIR --series CSV      (pure: the comparison on a stored series)
Exit 0 reproduces; 3 does not reproduce (STOP); 1 failed."""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))


def say(m):
    print("[jx_s0 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def load_ref(path):
    """[(t_over_tau, rms)] of a Spyropoulos file (3 comment lines, two columns)"""
    out = []
    with open(path) as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            a, b = s.split()[:2]
            out.append((float(a), float(b)))
    return out


def interp(ts, ys, t):
    """linear interpolation on an ascending series; None outside it"""
    if not ts or t < ts[0] - 1e-12 or t > ts[-1] + 1e-12:
        return None
    for i in range(1, len(ts)):
        if t <= ts[i] + 1e-15:
            t0, t1 = ts[i - 1], ts[i]
            w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return ys[i - 1] + w * (ys[i] - ys[i - 1])
    return ys[-1]


def compare(series, ref, tau, t_end, tol):
    """pure: the S0 difference record"""
    ts = [t for t, _ in series]
    ys = [y for _, y in series]
    pts = []
    for tr, yr in ref:
        t = tau * tr
        if t > t_end + 1e-12:
            continue
        y = interp(ts, ys, t)
        if y is None:
            continue
        pts.append(dict(t_over_tau=tr, t=t, rms_dns=yr, rms_jxf=y, diff=y - yr))
    if not pts:
        return dict(ok=False, why="no reference point inside the series", points=[])
    peak = max(abs(p["rms_dns"]) for p in pts)
    mx = max(abs(p["diff"]) for p in pts)
    mean = sum(abs(p["diff"]) for p in pts) / len(pts)
    return dict(ok=bool(mx <= tol * peak), max_abs_diff=mx, mean_abs_diff=mean, ref_peak=peak,
                max_abs_over_ref_peak=mx / peak, tol=tol, n_points=len(pts), points=pts)


def read_series(domain_dir):
    """[(t, density rms)] from JAX-Fluids' h5 files (datasets 'time' and 'primitives/density')"""
    import h5py
    import numpy as np
    out = []
    for p in glob.glob(os.path.join(domain_dir, "data_*.h5")):
        with h5py.File(p, "r") as f:
            t = float(np.asarray(f["time"][()]))
            rho = np.asarray(f["primitives/density"][()], dtype=np.float64)
        out.append((t, float(np.std(rho))))
    return sorted(out)


def run(a):
    cfg = json.load(open(a.config))
    s0 = cfg["s0"]
    os.makedirs(a.out, exist_ok=True)
    work = os.path.join(a.out, "work")
    os.makedirs(work, exist_ok=True)
    pc, pn = os.path.join(a.inputs, "HIT_decay.json"), os.path.join(a.inputs, "numerical_setup.json")
    pref = os.path.join(a.inputs, "reference_data", "spyropoulos_case%d.txt" % int(s0["spyropoulos_case"]))
    shas = {}
    for p in (pc, pn, pref):
        shas[os.path.relpath(p, a.inputs).replace(os.sep, "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    for k, v in shas.items():
        if cfg["jaxfluids"]["files_sha256"].get(k) != v:
            raise SystemExit("jx_s0: staged %s sha %s != pinned" % (k, v))
    os.chdir(work)                                     # the stock save_path './results' lands here
    import jax
    jax.config.update("jax_enable_x64", True)
    from jaxfluids import InputManager, InitializationManager, SimulationManager
    t1 = time.time()
    im = InputManager(json.load(open(pc)), pn)
    init = InitializationManager(im)
    sm = SimulationManager(im)
    buf = init.initialization()
    sm.simulate(buf)
    wall = time.time() - t1
    dom = getattr(sm.output_writer, "save_path_domain", None)
    if not dom or not glob.glob(os.path.join(dom, "data_*.h5")):
        hits = sorted(set(os.path.dirname(p) for p in glob.glob(os.path.join(work, "**", "data_*.h5"), recursive=True)))
        if len(hits) != 1:
            raise SystemExit("jx_s0: the h5 output folder is ambiguous or missing: %s" % hits)
        dom = hits[0]
    series = read_series(dom)
    with open(os.path.join(a.out, "s0_series.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("t", "density_rms"))
        w.writerows(series)
    res = compare(series, load_ref(pref), float(s0["tau_ref"]), float(s0["end_time"]),
                  float(s0["tol_max_abs_over_ref_peak"]))
    res.update(rule=s0["rule"], tol_doc=s0["tol_doc"], inputs_sha256=shas, domain_dir=dom, n_saved=len(series),
               t_last=series[-1][0] if series else None, wall_s=wall, jax=jax.__version__,
               device=str(jax.devices()[0]), job=os.environ.get("SLURM_JOB_ID"),
               utc=time.strftime("%FT%TZ", time.gmtime()), verdict="reproduces" if res.get("ok") else "STOP")
    with open(os.path.join(a.out, "s0.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    say("S0: %d saved states to t %s; max |rms diff| %s (%.3g of the DNS peak, tol %g) -> %s" % (
        len(series), res["t_last"], res.get("max_abs_diff"), res.get("max_abs_over_ref_peak", float("nan")),
        res["tol"], res["verdict"]))
    return 0 if res.get("ok") else 3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "compare"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--series", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "compare":
            cfg = json.load(open(a.config))["s0"]
            ser = [(float(r["t"]), float(r["density_rms"])) for r in csv.DictReader(open(a.series))]
            r = compare(ser, load_ref(os.path.join(a.inputs, "reference_data", "spyropoulos_case%d.txt" %
                                                   int(cfg["spyropoulos_case"]))), float(cfg["tau_ref"]),
                        float(cfg["end_time"]), float(cfg["tol_max_abs_over_ref_peak"]))
            print(json.dumps({k: v for k, v in r.items() if k != "points"}))
            return 0 if r["ok"] else 3
        return run(a)
    except Exception as ex:                                    # noqa: BLE001
        say("FAILED %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()))
        return 1


if __name__ == "__main__":
    sys.exit(main())
