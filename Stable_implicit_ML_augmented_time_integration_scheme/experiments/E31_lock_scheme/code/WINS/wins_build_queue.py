"""Builds code/queue_R_wins.txt (ASCII, LF) -- E31 WINS lane, Sanaa rulings 19-25 (2026-10-14).
Exact-product base (+e36), ramp start, linear upwind-5 on every case (ruling 13; '+lin' where E36 1.1 would otherwise put
WENO5-Z: slab, weak heater, cloud, blast).  Arms per rung: base (the existing exact-base id, skip-if-done), +e1f1,
+e1f03, +fftpc.  Rungs: low / mid / ceiling of the exact-base Table A (E36 report/tables_e36.md, entries in
results/R/entries), with the window token (base / ext) of the existing base id so the base cell is reused.
Ruling 26 (14 Oct, late): pre-Stage-1 runs are linear on every case; the WENO5-Z versions of the cloud, blast, slab and
weak heater get the same add-ons once the WENO fix is approved -> HELD file code/queue_R_wins_weno_held.txt (rungs of
the WENO5-Z exact-base ladders; regenerate with --weno-fix <approved WRES token> before launching it).
    python wins_build_queue.py [--weno-fix TOKEN]        (pure python)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "queue_R_wins.txt")
ARMS = ("e1f1", "e1f03", "fftpc")
IDENT = "SMOKE|TGVm_64|x10|n21"      # fresh (n8 = WRES, n16-n20 = Stage-1 per-case queues)
COMBO = "e1f1+fftpc"                  # composability (coordinator 2026-10-14 night): one cell per case, mid rung
COMBO_TIER = 1

# case: [(M, base-id mode), low, mid, ceiling]; why in RUNGS_WHY
RUNGS = {
    "TGVm_64":    [(10, "base+e36"), (50, "ext+e36"), (150, "ext+e36")],
    "TGVL_64":    [(10, "ext+e36"), (40, "ext+e36"), (98, "ext+e36")],
    "KHr_64":     [(5, "base+e36"), (20, "base+e36"), (61, "base+e36")],
    "KHm_64":     [(5, "base+e36"), (50, "ext+e36"), (173, "ext+e36")],
    "SLABprm_64": [(2, "base+e36+lin"), (5, "base+e36+lin"), (20, "base+e36+lin")],
    "BLOBcm_64":  [(5, "base+e36+lin"), (20, "base+e36+lin"), (62, "base+e36+lin")],
    "B2_64":      [(1, "base+e36+lin"), (5, "base+e36+lin"), (20, "base+e36+lin")],
    "HOT_64":     [(100, "base+e36"), (500, "base+e36"), (2000, "base+e36"), (2450, "base+e36")],
    "H1_128":     [(90, "base+e36"), (450, "base+e36"), (2250, "ext+e36")],
    "Q1a_128":    [(50, "base+e36+lin"), (90, "base+e36+lin"), (400, "ext+e36+lin")],
    "TGVL_128":   [(20, "ext+e36"), (80, "ext+e36"), (200, "ext+e36")],
}
RUNGS_WHY = {
    "TGVm_64": "ceiling 150 (exact base); 10 = the X1 e1f cell; 50 mid (log-middle)",
    "TGVL_64": "ceiling 98; 10 = the X1 fftpc cell; 40 mid",
    "KHr_64": "ceiling 61 (75 has 4 steps); 5 low (1-2x: E1 accepts at S0, no arm can act); 20 mid",
    "KHm_64": "ceiling 173; 5 = the X1 what-if's -18% cell; 50 mid",
    "SLABprm_64": "ceiling 20 (linear + exact); 2 low; 5 mid",
    "BLOBcm_64": "ceiling 62 (linear + exact); 5 low; 20 mid",
    "B2_64": "no admissible rung on the exact base (every rung fails); 1 / 5 / 20 recorded as ordered",
    "HOT_64": "ceiling 2450 (no reference error at 2450: not a reference rung) + 2000 (largest with an error); 100, 500",
    "H1_128": "ceiling 2250 (2600 has 4 steps); 450 = the X1 what-if's -17% cell; 90 low",
    "Q1a_128": "linear + exact admissible 50-400 only (10x / 20x fail); 50 low, 90 mid, 400 ceiling",
    "TGVL_128": "ceiling 200 (= Stage-1 cost cell); 20 low (half the steps of 10); 80 mid",
}
TIERS = ("low", "mid", "ceiling", "extra")
OUT_WENO = os.path.join(os.path.dirname(HERE), "queue_R_wins_weno_held.txt")
RUNGS_WENO = {   # WENO5-Z + exact base (E36 tables): slab ceiling 5; weak heater 300; cloud and blast fail every rung
    "SLABprm_64": [(1, "base+weno5z+e36"), (2, "base+weno5z+e36"), (5, "base+weno5z+e36")],
    "Q1a_128":    [(50, "base+weno5z+e36"), (90, "base+weno5z+e36"), (300, "base+weno5z+e36")],
    "BLOBcm_64":  [(1, "base+weno5z+e36"), (2, "base+weno5z+e36"), (5, "base+weno5z+e36")],
    "B2_64":      [(1, "base+weno5z+e36"), (5, "base+weno5z+e36"), (20, "base+weno5z+e36")],
}


def ids(rungs=None, fix=None):
    rungs = RUNGS if rungs is None else rungs
    out = []
    for ti in range(4):
        for case, rr in rungs.items():
            if ti >= len(rr):
                continue
            M, mode = rr[ti]
            base = "OURS|%s|x%d|%s" % (case, M, mode) + ("+%s" % fix if fix else "")
            out.append(("# %s %s" % (TIERS[ti], case), None))
            out.append((base, "base"))
            out += [("%s+%s" % (base, a), a) for a in ARMS]
            if ti == COMBO_TIER:
                out.append(("%s+%s" % (base, COMBO), COMBO))
    return out


def main():
    L = ["# E31 WINS - cheap wins across every case before Stage 1 (Sanaa rulings 19-25, 14 Oct; spec/E31_rulings.md).",
         "# Exact-product base +e36, ramp start, linear upwind-5 everywhere (+lin on slab, weak heater, cloud, blast).",
         "# Arms (one change each vs the base id): +e1f1 (E1 factor 1.0), +e1f03 (0.3), +fftpc (FFT heat preconditioner);",
         "# imported from X1 code/x1_run.py by code/WINS/wins_arms.py. Base ids already recorded are skipped (skip-if-done).",
         "# Combined cell per case (mid rung): +e1f1+fftpc, so the combination is measured before it can be locked.",
         "# Order: identity, then low rungs of every case, then mid, then ceilings (HOT_64 2450 last). Built by",
         "# code/WINS/wins_build_queue.py; ASCII only.",
         "# (0) switch-off identity, fresh id: MUST read 5.2186e-9 / 5.3447e-9 / 5.4845e-9 at units 10/20/30, else STOP.",
         IDENT]
    for e, _ in ids():
        L.append(e)
    txt = "\n".join(L) + "\n"
    txt.encode("ascii")
    with open(OUT, "w", newline="\n") as fh:
        fh.write(txt)
    n = sum(1 for e, a in ids() if a)
    print("wrote %s: %d ids (+ identity), %d arm cells" % (OUT, n, sum(1 for e, a in ids() if a and a != "base")))
    fix = sys.argv[sys.argv.index("--weno-fix") + 1] if "--weno-fix" in sys.argv else None
    H = ["# E31 WINS - WENO5-Z versions of cloud, blast, slab, weak heater (Sanaa ruling 26, 14 Oct late).",
         ("# WENO fix token: +%s. Launch only after Sanaa approves this fix." % fix) if fix else
         "# HELD - DO NOT LAUNCH: regenerate with `python WINS/wins_build_queue.py --weno-fix <approved WRES token>` once",
         "# the WENO fix is approved. Same arms as queue_R_wins.txt (+e1f1, +e1f03, +fftpc) on the WENO5-Z exact base.",
         IDENT]
    for e, _ in ids(RUNGS_WENO, fix):
        H.append(e)
    txt = "\n".join(H) + "\n"
    txt.encode("ascii")
    with open(OUT_WENO, "w", newline="\n") as fh:
        fh.write(txt)
    print("wrote %s (%s)" % (OUT_WENO, "fix +%s" % fix if fix else "HELD, no fix token"))


if __name__ == "__main__":
    main()
