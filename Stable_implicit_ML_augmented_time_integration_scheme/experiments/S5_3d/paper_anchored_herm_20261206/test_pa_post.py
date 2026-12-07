"""test_pa_post.py -- pa_anchor_post on REAL saved states (no synthetic fields):
  A  smoke 32010511's A1 coarsest-rung state_t0.npy (64^3, written by pa_run.save_state on the GPU; sha-checked copy):
     KE0 = 1/8 and Z0 = 3/8 (the TGV's analytic values at rho = 1) -- spectral to round-off, c4 to its truncation
  B  u(0) built by the REAL context builder (pa_ctx.make_ctx('B0'), JAX-Fluids, laptop CPU at 32^3) and written by
     pa_run.save_state: rms against the numpy formula of the same state (the post's own definitions), t-0 norms = 1
  C  the C0 rung-0 state_t0.npy of the cancelled job 32017670 (256 x 512, GPU-written): the Fig. 8 layout renders the
     t = 0 row; dye in [0, 1] within 1e-12; the PNG exists
    <py> -B test_pa_post.py --states DIR --out DIR [--with-jax]"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-10s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def post(run, fam, out, extra=()):
    r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "pa_anchor_post.py"), "--run", run, "--family", fam,
                        "--out", out] + list(extra), capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
    return r.returncode, json.load(open(os.path.join(out, "anchor_%s.json" % fam))) if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-jax", action="store_true")
    a = ap.parse_args()
    run = os.path.join(a.out, "RUN")
    # A
    d = os.path.join(run, "runs", "A1", "rung0")
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(a.states, "smoke", "resume", "plain", "runs", "A1", "rung0", "state_t0.npy"), d)
    rc, res = post(run, "A", os.path.join(a.out, "A"), ["--case", "A1"])
    v = res["rows"][0]["values"]["0.0"] if res else {}
    check("A_t0", rc == 0 and abs(v["KE"] - 0.125) < 1e-12 and abs(v["Z_spec"] - 0.375) < 1e-10
          and abs(v["Z_c4"] / 0.375 - 1) < 1e-3, KE=v.get("KE"), Z_spec=v.get("Z_spec"), Z_c4=v.get("Z_c4"))
    # C
    d = os.path.join(run, "runs", "C0", "rung0")
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(a.states, "runs", "C0", "rung0", "state_t0.npy"), d)
    rc, res = post(run, "C", os.path.join(a.out, "C"), ["--case", "C0", "--times", "0"])
    pan = (res or {}).get("panels", {}).get("rung0_t0", {})
    check("C_fig8", rc == 0 and os.path.isfile(res["png"]) and pan.get("c_min", -1) > -1e-12
          and pan.get("c_max", 2) < 1 + 1e-12, png=(res or {}).get("png"), panel=pan)
    # B (real builder; needs the jax env)
    if a.with_jax:
        code = ("import sys, numpy as np; sys.path.insert(0, %r); import pa_ctx as X, pa_run as R; "
                "cx = X.make_ctx('B0', 0.0, n_scale=0.25); import os; d = %r; os.makedirs(d, exist_ok=True); "
                "R.save_state(np, d, 0.0, cx.S.u); R.save_state(np, d, 1.0, cx.S.u)"
                % (HERE, os.path.join(run, "runs", "B0", "ref_h2")))
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-1500:])
        rc, res = post(run, "B", os.path.join(a.out, "B"), ["--case", "B0"])
        U = np.load(os.path.join(run, "runs", "B0", "ref_h2", "state_t0.npy"))
        u, v, w = U[1] / U[0], U[2] / U[0], U[3] / U[0]
        want = float(np.sqrt(np.mean(u * u + v * v + w * w)))
        s = res["rows"][0]["series"]["0.0"] if res else {}
        pngs = sorted(f for f in os.listdir(os.path.join(a.out, "B")) if f.endswith(".png"))
        check("B_rms", rc == 0 and abs(s["rms"] - want) < 1e-14 and abs(s["rms"] - np.sqrt(0.2501)) < 1e-12
              and s["rms_norm"] == 1.0 and pngs, rms=s.get("rms"), rms_fluct=s.get("rms_fluct"), pngs=pngs)
    json.dump(RES, open(os.path.join(a.out, "test_pa_post.json"), "w"), indent=1)
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_pa_post: %d/%d ok%s" % (len(RES) - len(bad), len(RES), (" FAILED " + ",".join(bad)) if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
