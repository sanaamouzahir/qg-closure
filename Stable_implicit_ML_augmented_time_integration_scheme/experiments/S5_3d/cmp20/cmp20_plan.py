"""cmp20_plan.py -- the comparator plan of the conduction-sweep cost-at-target job (20 Nov; Sanaa: "info about the order,
then jobs to run the comparators so we can do cost-at-equal-error plots ... no matching ... just set target errors";
scope widened the same day to ALL conduction cases).  Pure python (no jax).

Targets: 1e-6, 1e-7, 1e-8, 1e-9 in both norms (scheme norm, relative l2), against each case's own RK3 time-truth at
h_RK3/4; a target below the case's reference floor is dropped (none is: the floors are 7e-12 .. 1.5e-10).
Comparators: RK3, RK4 (explicit), ARK3, ARK4 (IMEX, conduction implicit).  Cost at a target = the method's Pareto lower
envelope read at the target (log-log between consecutive envelope points; never beyond a bracketing pair) -- the ladder
only has to BRACKET every target, nothing is matched.

Cases (9):
  group cs16  (the conduction sweep, wired by cs_wire; reference + V2 table = cs16 run_1, read only)
      TGVk0p1_64 TGVk0p2_64 TGVk0p252_64 TGVk0p317_64 TGVk0p4_64 TGVk0p8_64 KHk0p0336_64   -> all four comparators NEW
  group wp16  (the trained conductions, ltj job 2 wiring; reference = run_ltj2 stage_pool copy; tables = the WP tables)
      TGVL_64 (TGV kappa0 0.05), KHr_64 (KH kappa0 0.003)   -> stored wp16 comparators; NEW rungs only where a target is
                                                                not bracketed
  group tgc   (the Part I case, ltj job 1 wiring on hermLOCKED campaign 7's staged copies, read only)
      TGC_64 (TGV kappa0 1.242)   -> stored lean-job-1 comparators; NEW rungs only where a target is not bracketed

Ladders (NEW comparator rungs):
  RK3 / RK4   stability search (stab_search below; foc's stability record rule: finite at T with rel l2 <= 0.1), then
              the near-limit band N_s x (1.01, 1.03) and the order ladder N_s x 1.5^k (k = 1, 2) until both norms <= 5e-10.
              Never a rung past the stability limit: every rung is >= the smallest stable N found.
  ARK3 / ARK4 6 rungs, geometric from the coarse end Nc = max(1.1 x the estimated coarsest stable N, N(1e-6) / 1.6) to the
              fine end Nf = 1.3 x N(1e-9); N(eps) from the order model err = E0 (N0 / N)^p (kappa / kappa_ref)^s fitted on
              the stored comparator runs of the nearest stored cases (TGV: TGVL_64 kappa0 0.05 and TGC_64 kappa0 1.242;
              KH: KHr_64 kappa0 0.003, with the TGV kappa exponent).  Then an extension task per (case, method): finer
              rungs x 1.4 (max 2) while a target is not reached at the fine end; coarser rungs / 1.3 (max 2) while the
              coarsest COMPLETED rung is already below 1e-6 and no coarser rung broke (stability-bound otherwise).
    python -B cmp20_plan.py --out plan.json [--csv plan.csv]"""
import argparse
import csv
import json
import math
import os

TARGETS = (1e-6, 1e-7, 1e-8, 1e-9)
FLOOR_STOP = 5e-10                     # explicit order ladder stops when both norms are <= this (brackets 1e-9)
VARIANT_NEW = "warm"                   # new ARK3 / ARK4 rungs on the cs16 cases: warm-started GMRES (the wp16 headline
                                       # comparator; HERM is warm-started too).  TGC extension: cold (its stored ladder).

# case: group, flow, kappa0, window W (h_RK3 units), h_RK3, reference floor (scheme, at T)
CASES = {
    "TGVk0p1_64": dict(group="cs16", flow="TGV", kappa0=0.1, W=2059, h=0.00039636251566130997, floor=4.29e-12),
    "TGVk0p2_64": dict(group="cs16", flow="TGV", kappa0=0.2, W=4270, h=0.00019112007561223164, floor=2.03e-11),
    "TGVk0p252_64": dict(group="cs16", flow="TGV", kappa0=0.252, W=5479, h=0.00014895003672444007, floor=1.97e-11),
    "TGVk0p317_64": dict(group="cs16", flow="TGV", kappa0=0.317, W=7010, h=0.00011640355929482334, floor=1.84e-11),
    "TGVk0p4_64": dict(group="cs16", flow="TGV", kappa0=0.4, W=8974, h=9.093229155220568e-05, floor=1.55e-11),
    "TGVk0p8_64": dict(group="cs16", flow="TGV", kappa0=0.8, W=18472, h=4.417677549554212e-05, floor=6.36e-12),
    "KHk0p0336_64": dict(group="cs16", flow="KH", kappa0=0.0336, W=6732, h=0.00011391856016490714, floor=1.51e-10),
    "TGVL_64": dict(group="wp16", flow="TGV", kappa0=0.05, W=2000, h=4.0801502738578e-04, floor=None),
    "KHr_64": dict(group="wp16", flow="KH", kappa0=0.003, W=2000, h=3.834593551573516e-4, floor=None),
    "TGC_64": dict(group="tgc", flow="TGV", kappa0=1.242, W=29130, h=0.816033 / 29130, floor=3.08e-12),
}
WORDS = {"TGV": "Taylor-Green vortex", "KH": "Kelvin-Helmholtz"}

# ---- the order models (stored runs; scheme norm).  TGV: TGVL_64 ARK3 warm N 746 1.05e-9, ARK4 warm N 318 7.77e-10;
# kappa exponents from TGVL_64 vs TGC_64 at N 663 (ARK3 1.5e-9 vs 8.1e-7 -> 1.93; ARK4 6.4e-11 vs 2.3e-7 -> 2.55).
# KH: KHr_64 ARK3 warm N 100 1.78e-6 (order 3.0), ARK4 warm N 347 8.48e-10 (order 3.9), TGV's kappa exponents.
# Coarsest stable N: TGVL_64 ARK3 65 / ARK4 50, TGC_64 ARK3 157 (123 broke) -> N_min ~ kappa^0.274; KHr_64 ARK3 100 / ARK4 65.
MODEL = {
    ("TGV", "ark3"): dict(E0=1.05e-9, N0=746, p=3.0, kref=0.05, s=1.93, Nmin0=65),
    ("TGV", "ark4"): dict(E0=7.77e-10, N0=318, p=3.2, kref=0.05, s=2.55, Nmin0=50),
    ("KH", "ark3"): dict(E0=1.78e-6, N0=100, p=3.0, kref=0.003, s=1.93, Nmin0=100),
    ("KH", "ark4"): dict(E0=8.48e-10, N0=347, p=3.9, kref=0.003, s=2.55, Nmin0=65),
}
NMIN_EXP = 0.274
# explicit: the expected stability limit dt / h_RK3 (h_RK3 = 0.9 x 2.51 / |lambda_max| at the start: TGC_64 measured
# RK3 1.0006, RK4 1.1095) -> the first probe of the search
DT_LIM_GUESS = {"rk3": 1.0, "rk4": 1.11}
# shared-GPU wall per step (s) at ~10 processes on one L40S (wp16 dry, 16 Nov), ARK x KAPPA_WALL for kappa0 >= 0.2 (more
# GMRES iterations at stiffer conduction; a margin, not a measurement)
STEP_S = {("TGV", "rk3"): 0.018, ("TGV", "rk4"): 0.040, ("KH", "rk3"): 0.020, ("KH", "rk4"): 0.034,
          ("TGV", "ark3"): 0.53, ("TGV", "ark4"): 0.31, ("KH", "ark3"): 0.64, ("KH", "ark4"): 0.37}
KAPPA_WALL = 1.5
NCAP = {"ark3": 6000, "ark4": 4000}

# ---- stored-case additions (wp16 runs_all.csv and the lean-job-1 run folders, read 20 Nov; the reasons are the
# bracketing check of every target in both norms)
ADD = [
    dict(case="TGVL_64", scheme="ark3", variant="warm", Ns=[900, 1100],
         why="finest stored ARK3 warm N 746: scheme 1.05e-9 > 1e-9 (relative l2 7.5e-10 brackets); order 2.9 -> 1.0e-9 "
             "at N ~ 760, 5e-10 at N ~ 960"),
    dict(case="TGVL_64", scheme="ark4", variant="warm", Ns=[44, 47],
         why="coarsest completed ARK4 warm N 50 is already 3.3e-7 / 3.9e-7 < 1e-6 and N 40 broke: the band 41..49 is "
             "untested (1e-6 stability-bound unless one of them completes above 1e-6)"),
    dict(case="KHr_64", scheme="ark3", variant="warm", Ns=[1150, 1600],
         why="finest stored ARK3 warm N 731: 4.3e-9 / 3.2e-9 > 1e-9; order 3.0 -> 1e-9 at N ~ 1190, 5e-10 at N ~ 1500"),
    dict(case="KHr_64", scheme="ark4", variant="warm", Ns=[55, 60],
         why="coarsest completed ARK4 warm N 65 is 6.2e-7 / 5.3e-7 < 1e-6 and N 50 was inadmissible: band 51..64 untested"),
    dict(case="TGC_64", scheme="ark4", variant="cold", Ns=[300, 420],
         why="coarsest stored ARK4 cold N 663 is 2.3e-7 / 4.4e-7 < 1e-6 and nothing coarser was run (ARK3 is stable down "
             "to N 157); order 3.1 -> 1e-6 (scheme) at N ~ 410"),
]
STORED_OK = {
    "TGVL_64": "ARK3 (1e-6 .. 1e-8; 1e-9 rel l2), ARK4 (1e-7 .. 1e-9), RK3, RK4 bracket every other target (wp16 job 29362856)",
    "KHr_64": "ARK3 (1e-6 .. 1e-8), ARK4 (1e-7 .. 1e-9), RK3 (ltj2 census rows, explicit: V2 price exact), RK4 bracket",
    "TGC_64": "ARK3 cold (N 157 .. 9906), RK3 (184 runs), RK4 (146 runs) bracket every target in both norms",
}


def n_of(model, kappa0, eps):
    m = model
    return m["N0"] * (m["E0"] * (kappa0 / m["kref"]) ** m["s"] / eps) ** (1.0 / m["p"])


def ark_ladder(flow, scheme, kappa0, n=6):
    m = MODEL[(flow, scheme)]
    nmin = m["Nmin0"] * (kappa0 / m["kref"]) ** NMIN_EXP
    n6, n9 = n_of(m, kappa0, 1e-6), n_of(m, kappa0, 1e-9)
    nc = max(1.1 * nmin, n6 / 1.6)
    nf = min(1.3 * n9, NCAP[scheme])
    r = (nf / nc) ** (1.0 / (n - 1))
    Ns = sorted(set(int(math.ceil(nc * r ** k)) for k in range(n)))
    return Ns, dict(N_min_est=nmin, N_1e6_est=n6, N_1e9_est=n9, ratio=r, capped=(1.3 * n9 > NCAP[scheme]))


def est_wall(flow, scheme, kappa0, steps):
    return steps * STEP_S[(flow, scheme)] * (KAPPA_WALL if (kappa0 >= 0.2 and scheme.startswith("ark")) else 1.0)


def explicit_steps(W, scheme):
    """expected steps of the search + band + ladder: ~6 probes near N_s, 2 band rungs, 2 ladder rungs (1.5, 2.25)"""
    ns = W / DT_LIM_GUESS[scheme]
    return ns * (6 + 1.01 + 1.03 + 1.5 + 2.25)


def build():
    tasks = []
    for c, v in CASES.items():
        if v["group"] != "cs16":
            continue
        for sch in ("rk3", "rk4"):
            st = explicit_steps(v["W"], sch)
            tasks.append(dict(id="%s__%s" % (sch, c), kind="explicit", case=c, scheme=sch, variant="cold",
                              N_first=int(math.ceil(v["W"] / DT_LIM_GUESS[sch])), est_steps=st,
                              est_wall_s=est_wall(v["flow"], sch, v["kappa0"], st),
                              rule="stability search from N = W / %.2f, band x1.01 x1.03, ladder x1.5^k until both norms "
                                   "<= %g" % (DT_LIM_GUESS[sch], FLOOR_STOP)))
        for sch in ("ark3", "ark4"):
            Ns, info = ark_ladder(v["flow"], sch, v["kappa0"])
            for N in Ns:
                tasks.append(dict(id="%s_%s__%s__N%05d" % (sch, VARIANT_NEW, c, N), kind="rung", case=c, scheme=sch,
                                  variant=VARIANT_NEW, N=N, est_steps=N,
                                  est_wall_s=est_wall(v["flow"], sch, v["kappa0"], N), model=info))
            tasks.append(dict(id="ext_%s_%s__%s" % (sch, VARIANT_NEW, c), kind="extend", case=c, scheme=sch,
                              variant=VARIANT_NEW, deps=["%s_%s__%s__N%05d" % (sch, VARIANT_NEW, c, N) for N in Ns],
                              est_steps=0, est_wall_s=0.0, ncap=NCAP[sch],
                              rule="finer x1.4 (max 2) while a target is unreached at the fine end; coarser /1.3 (max 2) "
                                   "while the coarsest completed rung is below 1e-6 and no coarser rung broke"))
    for ad in ADD:
        v = CASES[ad["case"]]
        for N in ad["Ns"]:
            tasks.append(dict(id="%s_%s__%s__N%05d" % (ad["scheme"], ad["variant"], ad["case"], N), kind="rung",
                              case=ad["case"], scheme=ad["scheme"], variant=ad["variant"], N=N, est_steps=N,
                              est_wall_s=est_wall(v["flow"], ad["scheme"], v["kappa0"], N) * (1.6 if ad["case"] == "TGC_64"
                                                                                             else 1.0),
                              why=ad["why"]))
    P = dict(targets=list(TARGETS), floor_stop=FLOOR_STOP, variant_new=VARIANT_NEW, cases=CASES,
             model={"%s/%s" % k: v for k, v in MODEL.items()}, dt_lim_guess=DT_LIM_GUESS,
             step_s={"%s/%s" % k: v for k, v in STEP_S.items()}, kappa_wall=KAPPA_WALL, ncap=NCAP, add=ADD, stored_ok=STORED_OK,
             tasks=tasks)
    tot = sum(t["est_wall_s"] for t in tasks)
    crit = max(t["est_wall_s"] for t in tasks)
    P["estimate"] = dict(process_hours=tot / 3600.0, longest_task_hours=crit / 3600.0,
                         n_tasks=len(tasks), n_rungs_fixed=sum(1 for t in tasks if t["kind"] == "rung"),
                         n_explicit_tasks=sum(1 for t in tasks if t["kind"] == "explicit"),
                         rule="shared-GPU step walls (~10 processes) x steps; GPU wall of the runs phase ~ process hours / "
                              "10 or the longest task, whichever is larger")
    return P


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan.json"))
    ap.add_argument("--csv", default=None)
    a = ap.parse_args(argv)
    P = build()
    with open(a.out, "w", newline="\n") as fh:
        json.dump(P, fh, indent=1, sort_keys=True)
        fh.write("\n")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(("id", "kind", "case", "scheme", "variant", "N", "est_steps", "est_wall_h"))
            for t in P["tasks"]:
                w.writerow((t["id"], t["kind"], t["case"], t["scheme"], t["variant"], t.get("N", t.get("N_first", "")),
                            int(t["est_steps"]), round(t["est_wall_s"] / 3600.0, 3)))
    print(json.dumps(P["estimate"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
