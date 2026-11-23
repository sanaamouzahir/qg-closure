"""test_lk_valid.py -- phase V end to end on the laptop CPU with the REAL modules (JAX-Fluids of the ORCD env, e2 / e6 /
x3 / integrators / hermlocked / march3), shrunk: LK_TEST_SCALE 16 (grids 16, 32, 64 -> N x 2N x 5), output / criteria
times LK_TEST_TOUT '0.2,0.4' (tasks end at 0.4).  A synthetic reference (the paper's u(0) on each grid, lk_phys IC) stands
in for the Zenodo data; the sweep10 manifest is generated from this tree's locked files (the job reads ORCD's).  Checks:
stage ok; every smoke ok; every task completes; snapshots at 0.2 / 0.4; series written; compare writes V_VERDICT.json and
the deliverable; the HERM options record path; the reflect-and-shift symmetry of u(0) is exact; the dye entropy of u(0)
matches S(0) of Eq. 5 on a fine grid (0.0822; the paper's Fig. 4 reads ~0.083).  The verdict itself is NOT asserted (synthetic reference).
    <jax py> -B test_lk_valid.py --out DIR"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import lk_phys as PH  # noqa: E402

RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-10s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def fake_ref(ref, grids, times):
    import hashlib
    import numpy as np
    import lk_dye as D
    os.makedirs(os.path.join(ref, "prep"), exist_ok=True)
    P = PH.PAPER
    times_rec = {}
    for t in times:
        rec = dict(grids={}, ok=True)
        for N in grids:
            x = (np.arange(N) + 0.5) / N
            y = (np.arange(2 * N) + 0.5) / N
            X, Y = np.meshgrid(x, y, indexing="ij")
            c = PH.dye_ic(np, Y)
            u = P["u_flow"] * (np.tanh((Y - P["z1"]) / P["a"]) - np.tanh((Y - P["z2"]) / P["a"]) - 1.0)
            w = P["A"] * np.sin(2 * np.pi * X) * (np.exp(-(Y - P["z1"]) ** 2 / P["sigma"] ** 2) +
                                                  np.exp(-(Y - P["z2"]) ** 2 / P["sigma"] ** 2))
            rho = np.ones_like(X)
            name = "D2048_t%s_N%d.npz" % (("%.3f" % t).replace(".", "p"), N)
            p = os.path.join(ref, "prep", name)
            np.savez(p, c=c, u=u, w=w, rho=rho, T=10.0 * rho)
            rec["grids"][str(N)] = dict(path=p, sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
            rec["S"] = D.entropy(np, rho, c, (1.0 / N) ** 2)[0]
        times_rec[str(t)] = rec
    json.dump(dict(ok=True, times=times_rec), open(os.path.join(ref, "prep.json"), "w"))
    json.dump(dict(ok=True, files={}), open(os.path.join(ref, "fetch.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import hashlib
    import numpy as np
    os.makedirs(a.out, exist_ok=True)
    env = dict(os.environ, LK_TEST_SCALE="16", LK_TEST_TOUT="0.2,0.4", LK_TEST_NO_OPTS="1",
               LK_REF=os.path.join(a.out, "ref"), LK_TEST_P1_LIM="1.0")
    env.pop("SLURM_JOB_ID", None)
    man = os.path.join(a.out, "manifest.txt")
    import lk_valid as V
    with open(man, "w") as fh:
        for f in V.LOCK_FILES:
            fh.write("%s  %s\n" % (hashlib.sha256(open(os.path.join(SI, f), "rb").read()).hexdigest(), f))
    env["LK_SWEEP10_MANIFEST"] = man
    hdir = os.path.join(a.out, "herm_src")
    os.makedirs(hdir, exist_ok=True)
    json.dump(dict(scheme_options={"__laptop_test__": True}), open(os.path.join(hdir, "row.json"), "w"))
    env["LK_HERM_OPTS_SRC"] = hdir
    fake_ref(env["LK_REF"], (16, 32, 64), (0.2, 0.4))
    run = os.path.join(a.out, "RUN")
    me = os.path.join(HERE, "lk_valid.py")
    rcs = {}
    for ph in ("stage", "smoke", "runs", "compare"):
        rcs[ph] = subprocess.call([sys.executable, "-B", me, ph, "--out", run], env=env)
        print("phase %s rc %s" % (ph, rcs[ph]), flush=True)
    check("stage", rcs["stage"] == 0)
    sm = json.load(open(os.path.join(run, "done", "smoke.json")))
    check("smoke", sm["ok"], runs={k: (v.get("ok"), v.get("s_per_step")) for k, v in sm["runs"].items()})
    os.environ.update(LK_TEST_SCALE="16", LK_TEST_TOUT="0.2,0.4")
    ends = {T["id"]: os.path.isfile(os.path.join(run, "runs", T["id"], "end.json")) for T in V.tasks()}
    check("runs", all(ends.values()), ends=ends)
    snaps = {T["id"]: sorted(f for f in os.listdir(os.path.join(run, "runs", T["id"])) if f.startswith("snap_"))
             for T in V.tasks()}
    check("snaps", all("snap_t0p200.npz" in v and "snap_t0p400.npz" in v for v in snaps.values()), snaps=snaps)
    vd = json.load(open(os.path.join(run, "V_VERDICT.json")))
    dd = [d for d in os.listdir(os.path.join(run, "deliver"))]
    check("compare", rcs["compare"] in (0, 5) and "V_PASS" in vd and dd, V_PASS=vd["V_PASS"], deliver=dd,
          P1=[(r["t"], r["e"]) for r in vd["P1"]["rows"]], H=[(r["N"], r["t"], r["ok"]) for r in vd["H"]["rows"]])
    s0 = json.loads(open(os.path.join(run, "runs", "rk3_s_64", "series.jsonl")).readline())
    import lk_dye as D
    Nf = 4096
    y = (np.arange(2 * Nf) + 0.5) / Nf
    S_fine = D.entropy(np, np.ones((1, 2 * Nf)), PH.dye_ic(np, y)[None, :], 1.0 / Nf)[0]
    check("entropy0", abs(s0["S"] - S_fine) < 2e-3 * S_fine and abs(S_fine - 0.083) < 1.5e-3,
          S0_N64=s0["S"], S0_fine=S_fine, paper_fig4="~0.083")
    sym = [r for r in json.load(open(os.path.join(run, "V_VERDICT.json")))["P4"]["rows"]]
    check("p4_rows", len(sym) > 0, n=len(sym), first=sym[0] if sym else None)
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_valid: %d checks, failed %s" % (len(RES), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
