"""lk_sweep.py -- parts B (conduction sweep) and C (grid sweep) of the Lecoanet 2-D KH lane: the PLAN and the GATE.
Pure python (no jax): laptop / login node safe.  The sweep may not run before phase V passed (Sanaa's binding order,
rulings file 23 Nov): gate() refuses unless RUN_V/V_VERDICT.json says V_PASS true (its sha recorded in the sweep's
provenance).  Execution (case build -> reference -> V2 table alone -> HERM ladder -> comparators -> pricing -> delivery)
reuses the TGV / six-KH machinery unchanged (cs_case / cs16 build + cs_ltj ref + cs_table V2; bn_lock_run for locked HERM;
cmp20_cmp / cmp20_plan / cmp20_table for RK3 / RK4 / ARK3 / ARK4; hl_price10i / hl_price10kb; kc_tables' delivery), with
the slab registered IN MEMORY by a child import hook (as bn_khk registers its six KH labels) that routes the LKH labels'
contexts to lk_ctx.make_ctx (anisotropic grid, lk_patch: K = chi rho, mu = nu rho, x-y MG, smooth flux) and swaps
cost3d.grid_of / cs_case.hf_fraction for lk_patch's -- that wiring is built AFTER V passes (its numbers set t0 / window
and confirm the smooth flux); this file fixes what the sweep IS.
  cases      grids 128, 256, 512 (N x 2N x 5) x chi in CHIS (one set for every grid, so the grid sweep compares the
             same physics): 18 cases, labels lk_phys.label(N, chi)
  chi rule   cell Peclet Pe = (|u| + c) dx / chi, |u| + c = 1 + sqrt(gamma P0 / rho0) = 5.08: the published chi 2e-5
             gives Pe 1984 / 992 / 496 at 128 / 256 / 512 (~1000 at 256); the set reaches Pe ~1 at 128 (chi 4e-2),
             0.5 at 256 and 0.25 at 512 -- every grid spans >= 500 down to <= 1.  Pr = nu / chi = 1 ... 5e-4 (nu fixed)
  window     start t0 = 2.0 (the paper: "strong nonlinearity begins at t ~ 2"), each case spun up from the paper's u(0)
             by RK3 on its own f; window T_phys = 1.0 (one turnover); W = round(T_phys / h_RK3), h_RK3 = 0.9 x 2.51 /
             |lambda_max| at the start (ljc's window rule), estimated here from the measured V slope and the conduction
             spectral radius (dry); the job records the measured W
  per case   reference RK3 at h/4 (+ h/8 self-convergence, h/2 leg; the RK3 largest stable step by bisection reported);
             locked HERM at hl_job10.LADDER_KH (19 rungs); RK3 / RK4 stability search + band + ladder, ARK3 / ARK4 warm
             ladders (cmp20_plan's KH rule); V2 table alone; hl_price10i per solve (decisions 13-15) + hl_price10kb
    python -B lk_sweep.py plan|dry --out DIR [--v-run RUN_V]      python -B lk_sweep.py gate --v-run RUN_V"""
import argparse
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_phys as PH  # noqa: E402

T0, T_PHYS = 2.0, 1.0
LADDER_KH = (6, 8, 10, 14, 20, 24, 28, 34, 40, 57, 70, 80, 90, 113, 160, 320, 640, 1280, 1810)   # hl_job10.LADDER_KH
LAM_SLOPE = 349.97894641073145 / 32.0          # |lambda_max| per x cell at u(0), measured (laptop, N 32, HLLC)
H_FAC = 0.9 * 2.51


def say(m):
    print("[lk_sweep] %s" % m, flush=True)


def gate(v_run):
    p = os.path.join(v_run or "", "V_VERDICT.json")
    try:
        v = json.load(open(p))
    except (OSError, ValueError):
        return dict(ok=False, why="no V verdict at %s" % p)
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return dict(ok=bool(v.get("V_PASS") is True), why=None if v.get("V_PASS") is True else "V did not pass", file=p,
                sha256=sha, criteria={k: (v.get(k) or {}).get("ok") for k in ("P1", "P2", "P3", "H")})


def lam_est(N, chi):
    """|lambda_max| estimate: the acoustic part from the measured slope (linear in 1/dx) plus the conduction spectral
    radius of K = chi rho with D = rho c_v: (chi / c_v) (27/24) 4 sum_d 1/dx_d^2 (the 4th-order face stencil's bound)"""
    dx = PH.dx_of(N)
    cv = PH.PAPER["R"] / (PH.PAPER["gamma"] - 1.0)
    heat = (chi / cv) * (27.0 / 24.0) * 4.0 * sum(1.0 / d ** 2 for d in dx)
    return LAM_SLOPE * N + heat, heat


def plan():
    cases = []
    for N in PH.GRIDS_SWEEP:
        for chi in PH.CHIS:
            lam, heat = lam_est(N, chi)
            h = H_FAC / lam
            W = int(round(T_PHYS / h))
            cases.append(dict(case=PH.label(N, chi), N=N, chi=chi, Pr=PH.prandtl(chi), Pe=PH.peclet(N, chi),
                              cells=N * 2 * N * PH.NZ, h_rk3_est=h, W_est=W, lam_est=lam, heat_share=heat / lam,
                              ref_steps_h4=4 * W, ref_steps_h8=8 * W, herm_rungs=list(LADDER_KH)))
    return dict(cases=cases, t0=T0, T_phys=T_PHYS, chis=list(PH.CHIS), grids=list(PH.GRIDS_SWEEP), chi_table=PH.chi_table(),
                z_stiffness=PH.z_stiffness(),
                rule=("one chi set for every grid; window t0 2 -> 3; W = round(1 / h_RK3); per case: reference RK3 h/4 "
                      "(+ h/8, h/2), locked HERM at LADDER_KH, RK3 / RK4 / ARK3 / ARK4 by cmp20_plan's KH rule"))


def dry(a):
    P = plan()
    # wall model: RK3 GPU s/step = C x cells (C from cmp20 RK3 64^3 alone ~0.11/4 s); HERM / ARK s/step ~6x / 10x RK3's
    C = (0.11 / 4.0) / 64 ** 3
    tot = dict(ref=0.0, herm=0.0, cmp=0.0)
    n_runs = 0
    for c in P["cases"]:
        s = C * c["cells"]
        c["est_ref_h"] = (4 + 8 + 2) * c["W_est"] * s / 3600.0
        c["est_herm_h"] = sum(min(n, c["W_est"]) for n in LADDER_KH) * 6 * s / 3600.0
        c["est_cmp_h"] = (2 * 3 * c["W_est"] / 0.9 + 2 * 6 * 400 * 10) * s / 3600.0
        tot["ref"] += c["est_ref_h"]
        tot["herm"] += c["est_herm_h"]
        tot["cmp"] += c["est_cmp_h"]
        n_runs += 1 + len(LADDER_KH) + 2 * 8 + 2 * 8
        say("%-18s Pe %7.1f Pr %8.2e W ~%6d (heat %4.0f%% of lambda) ref ~%5.1f h HERM ~%5.1f h cmp ~%5.1f h" % (
            c["case"], c["Pe"], c["Pr"], c["W_est"], 100 * c["heat_share"], c["est_ref_h"], c["est_herm_h"],
            c["est_cmp_h"]))
    jobs = {}
    for N in PH.GRIDS_SWEEP:                         # ruling (23 Nov evening): ONE JOB PER GRID
        cs = [c for c in P["cases"] if c["N"] == N]
        ph = sum(c["est_ref_h"] + c["est_herm_h"] + c["est_cmp_h"] for c in cs)
        longest = max(c["est_ref_h"] for c in cs)
        jobs["lk_sweep_%d" % N] = dict(cases=[c["case"] for c in cs], process_hours=ph,
                                       longest_reference_h=longest, segments_6h_at_9=math.ceil(max(ph / 9.0, longest) / 5.5),
                                       note=("the (512, chi 4e-2) reference runs in its own requeued segments (the "
                                             "resumable sfc/cs_ltj reference, checkpointed) while the rest of the "
                                             "grid's tasks pack around it" if N == 512 else None))
    P["jobs"] = jobs
    for k, v in jobs.items():
        say("%s: %d cases, ~%.0f process-h, longest reference ~%.1f h -> ~%d six-hour segments" % (
            k, len(v["cases"]), v["process_hours"], v["longest_reference_h"], v["segments_6h_at_9"]))
    P["estimate"] = dict(process_hours=tot, runs=n_runs, pool_wall_h_at_9=sum(tot.values()) / 9.0,
                         rule="RK3 s/step ~ 1.05e-7 x cells (cmp20 64^3 alone); HERM step ~6 RK3 steps; comparator "
                              "searches ~3 W / 0.9 RK steps, ARK ~6 rungs x ~400 steps x 10 RK3-step equivalents")
    say("estimate: %s" % json.dumps(P["estimate"]))
    if a.v_run:
        P["gate"] = gate(a.v_run)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "sweep_plan.json"), "w") as fh:
        json.dump(P, fh, indent=1)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "dry", "gate"))
    ap.add_argument("--out", default=".")
    ap.add_argument("--v-run")
    a = ap.parse_args(argv)
    if a.cmd == "gate":
        g = gate(a.v_run)
        say("gate: %s" % g)
        return 0 if g["ok"] else 5
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
        return 0
    return dry(a)


if __name__ == "__main__":
    sys.exit(main())
