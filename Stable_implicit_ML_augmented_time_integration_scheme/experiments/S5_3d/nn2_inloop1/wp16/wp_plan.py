"""wp_plan.py -- the frozen run plan of the work-precision job (KH + TGV, high q; Sanaa's rulings 16 Nov, spec
coord/wp_job_spec.md + RULING (3)).  Pure python, no jax.  Writes plan.json (committed beside it; the job reads it and
never re-derives it, so a requeue cannot change the plan).

Arms (all on the smooth flux of run_ltj2, window 2000 h_RK3, the in-loop reference):
  HERM       nof.py --arm plain                        KH N 20 40 80 160 320 640 1280; TGV N 20 33 65 130 260 520 1040
  HERMES     il_gen_nocap.py --arm IL2, the ROUND-5 champion (zm 6ae0b75c..., fixed by Sanaa 16 Nov), same N
  RK4        foc's explicit stability record (hfa.search, rel l2 <= 0.1, start N = window/2, cap N = 4 window), then the
             ladder N_lim x LADDER_FACTOR^k until eps_scheme <= the arm-range floor of the flow (EPS_FLOOR) or N > cap
  RK3 (TGV)  the same rule as RK4 (stability limit, then the ladder toward the fine end)
  ARK3 warm, ARK4 warm   the cold rows' N ladder (census), thinned: foc's standard rungs + the other cold N kept when
             N >= THIN x the last kept N (ascending), + the largest cold N
  ARK4 cold extension    KH past N 347 to N 750, TGV past N 318 to N 600: geometric, ratio EXT_RATIO, last N = the end
Reused as stored (no rerun): ARK3 / ARK4 / RK3 cold rows of ltj2 (census CSV).
    python -B wp_plan.py --census CENSUS_CSV --out plan.json"""
import argparse
import csv
import json
import math
import sys

FLOWS = ("KHr_64", "TGVL_64")
WINDOW = 2000
HERM_N = {"KHr_64": (20, 40, 80, 160, 320, 640, 1280), "TGVL_64": (20, 33, 65, 130, 260, 520, 1040)}
STD_RUNGS = {"KHr_64": (100, 80, 65, 50, 40, 33, 25, 20), "TGVL_64": (80, 65, 50, 40, 33, 25, 20)}   # foc.HIGHQ
EXT = {"KHr_64": (347, 750), "TGVL_64": (318, 600)}           # ARK4 cold: past the last cold N, to about N 750 / 600
EPS_FLOOR = {"KHr_64": 4.0e-11, "TGVL_64": 6.5e-11}           # the arms' error-range floor (Sanaa: the ARK4 ext ends)
THIN = 1.15
EXT_RATIO = 1.15
LADDER_FACTOR = 1.5
N_CAP = 4 * WINDOW                                            # dt = h_RK3 / 4 = the reference's own step
CHAMP = dict(dir_rel="stage/champ_r5_b8x64", unmarked_sha256="01cd5f9e70d8c396268ed91718fab7001b83976528a4ab25e9d713a11bc87a0f",
             zm_sha256="6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364",
             ruling="Sanaa 16 Nov: the round-5 champion, fixed; round 6 does not enter this job")


def thin(ns, std, ratio=THIN):
    ns = sorted(set(int(n) for n in ns))
    keep = sorted(set(int(n) for n in std if n in ns))
    last = None
    for n in ns:
        if n in keep:
            last = n if last is None or n > last else last
            continue
        if last is None or n >= ratio * last:
            keep.append(n)
            last = n
    if ns and ns[-1] not in keep:
        keep.append(ns[-1])
    return sorted(set(keep))


def ext_ladder(n0, n1, ratio=EXT_RATIO):
    out, n = [], n0
    while True:
        n = int(math.ceil(n * ratio))
        if n >= n1 * 0.97:
            break
        out.append(n)
    out.append(int(n1))
    return out


def build(census):
    rows = list(csv.DictReader(open(census, newline="")))
    cold = {}
    for r in rows:
        if r.get("variant") != "cold":
            continue
        cold.setdefault((r["case"], r["scheme"]), set()).add(int(r["N"]))
    tasks = []
    for c in FLOWS:
        for arm in ("HERM", "HERMES"):
            for N in HERM_N[c]:
                tasks.append(dict(kind="solver", arm=arm, case=c, N=N))
        for sch in ("ark3", "ark4"):
            ns = cold.get((c, sch))
            if not ns:
                raise SystemExit("no cold %s rows for %s in the census" % (sch, c))
            tasks.append(dict(kind="cmp", scheme=sch, variant="warm", case=c, Ns=thin(ns, STD_RUNGS[c]),
                              rule="the cold rows' N ladder (census) thinned: standard rungs + N >= %.2f x last kept + the "
                                   "largest cold N" % THIN, cold_Ns=len(ns)))
        n0, n1 = EXT[c]
        if max(cold[(c, "ark4")]) != n0:
            raise SystemExit("%s: the last cold ARK4 N is %d, the ruling says %d" % (c, max(cold[(c, "ark4")]), n0))
        tasks.append(dict(kind="cmp", scheme="ark4", variant="cold", case=c, Ns=ext_ladder(n0, n1),
                          rule="ARK4 cold extension past N %d to N %d, ratio %.2f" % (n0, n1, EXT_RATIO)))
        tasks.append(dict(kind="cmp", scheme="rk4", variant="cold", case=c, Ns=[], search=True,
                          rule="stability record (foc: rel l2 <= 0.1, hfa.search from N %d, cap %d), then N_lim x %.1f^k "
                               "until eps_scheme <= %g or N > %d" % (WINDOW // 2, N_CAP, LADDER_FACTOR, EPS_FLOOR[c], N_CAP)))
        if c == "TGVL_64":
            tasks.append(dict(kind="cmp", scheme="rk3", variant="cold", case=c, Ns=[], search=True,
                              rule="as RK4 (stability limit, then the ladder toward the fine end)"))
    for i, t in enumerate(tasks):
        t["id"] = ("%s_%s_N%04d" % (t["arm"], t["case"], t["N"])) if t["kind"] == "solver" else \
            "%s_%s_%s" % (t["scheme"], t["variant"], t["case"])
    return dict(window=WINDOW, flows=list(FLOWS), herm_N={k: list(v) for k, v in HERM_N.items()}, eps_floor=EPS_FLOOR,
                ladder_factor=LADDER_FACTOR, n_cap=N_CAP, champion=CHAMP, tasks=tasks,
                reused_old_rows="ltj2 cold ARK3 / ARK4 / RK3 rows of the census CSV: stored f-eq kept AS IS (pre-recost "
                                "straight-line table); V2 lower bound reported apart (information only)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    P = build(a.census)
    with open(a.out, "w", newline="\n") as fh:
        json.dump(P, fh, indent=1)
        fh.write("\n")
    n = 0
    for t in P["tasks"]:
        k = 1 if t["kind"] == "solver" else len(t["Ns"])
        n += k
        if t["kind"] == "cmp":
            print("%-24s %3d N %s%s" % (t["id"], len(t["Ns"]), t["Ns"], " + search" if t.get("search") else ""))
    print("solver runs %d; fixed comparator runs %d; + the RK searches / ladders" % (
        sum(1 for t in P["tasks"] if t["kind"] == "solver"), n - sum(1 for t in P["tasks"] if t["kind"] == "solver")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
