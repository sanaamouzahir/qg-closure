"""E31 v2.4 section 5.0 (Sanaa's ruling of 14 Oct, E31_rulings.md ruling 18): build the trimmed Stage-1 queue and
stop the full exact-base Stage-1 chain inside queue_R.txt.  Pure python, no jax; idempotent on its own outputs.

  python s1t_build_queues.py            writes code/queue_R_stage1_trim.txt; rewrites code/queue_R.txt without the
                                        exact-base Stage-1 sections (H, lane S, lane K); writes the removed ids to
                                        code/queue_R_removed_stage1_20261014.txt.  ASCII-only check on every file.

Exact-product base (E36 v1.3 section 1): '+e36' on every cell; reconstruction per case (section 1.1): the slab with
'+weno5z', Taylor-Green P3, the hot bump, Taylor-Green 128^3 and Kelvin-Helmholtz linear.  Candidate ids reuse the
option order of the withdrawn exact-base Stage-1 queues wherever the same cell was queued there, so cells already
recorded (the oracle cells in particular) are skipped by --next (skip-if-done) and kept.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
QR = os.path.join(HERE, "queue_R.txt")
QT = os.path.join(HERE, "queue_R_stage1_trim.txt")
QX = os.path.join(HERE, "queue_R_removed_stage1_20261014.txt")
QR_SHA_IN = "adf0ad4a87652a3d3d16e4d30e8e7d2710098a430ef93a34764f5eed59e9e103"

# ---------------------------------------------------------------- the trimmed Stage-1 queue
TGVM = [("base", 1), ("base", 2), ("base", 5), ("base", 10), ("base", 20),
        ("ext", 50), ("ext", 100), ("ext", 122), ("ext", 150), ("ext", 200)]       # = the E36 batch-2 ramp cells
HOT = [("base", m) for m in (50, 100, 200, 500, 1000, 2000, 2450, 3000)]           # = the E36 batch-2 ramp cells
SLAB = [("base", m) for m in (1, 2, 3, 5, 10, 20, 32, 50)]                         # = the E36 batch-1 ramp cells
COST = [("TGVL_128", "ext", 120), ("TGVL_128", "ext", 200), ("KHm_64", "ext", 100), ("KHm_64", "ext", 173)]
CANDS = ("herm2", "hermite", "ts2")


def pid(case, M, mode, opts):
    return "OURS|%s|x%s|%s" % (case, M, "+".join([mode] + opts))


def prod(case, mode, M, start):
    """Production cell: option order of the withdrawn queues (lane S: base+e36+<start>[+weno5z]; lane R H:
    base+e36+<start>); the ramp counterpart = the E36 batch cell (base+e36, slab base+weno5z+e36)."""
    if case == "SLABprm_64":
        return pid(case, M, mode, ["weno5z", "e36"] if start == "ramp" else ["e36", start, "weno5z"])
    return pid(case, M, mode, ["e36"] if start == "ramp" else ["e36", start])


def conv(case, M, start):
    if case == "SLABprm_64":
        return pid(case, M, "base", ["weno5z", "e36", "conv"] if start == "ramp" else ["conv", "e36", start, "weno5z"])
    return pid(case, M, "base", ["e36", "conv"] if start == "ramp" else ["conv", "e36", start])


def trimmed():
    L = ["# E31 Stage 1 as TRIMMED (spec v2.4 section 5.0; Sanaa 14 Oct = E31_rulings.md ruling 18), EXACT-PRODUCT base",
         "# (E36 v1.3 section 1: +e36 = chord tangent x2 + exact slope; slab +weno5z per section 1.1, the rest linear).",
         "# Candidates: ramp (default; its cells = the E36 batch-1/2 cells, listed last in each block, skip-if-done),",
         "# Hermite one-step + ramp fallback (+hermite), ts2 (+ts2), two Hermite half-steps (+herm2, new arm), oracle",
         "# comparator (+oracle; cells already recorded are skipped by --next and kept).  Lane R results.",
         "# Built by code/s1t_build_queues.py; ASCII only.",
         "# --- (0) identity first: switch-off cell, fresh id (n5 = n4 + one interval). MUST read at units 10/20/30",
         "#     5.2186e-9 / 5.3447e-9 / 5.4845e-9 (40: 5.6084e-9) as SMOKE|TGVm_64|x10|n4 did, else STOP this chain.",
         "SMOKE|TGVm_64|x10|n5",
         "# --- (0b) GPU smoke of the new arm (interval 1 by the two half-steps, then 2 steps); a crash is a STOP",
         "SMOKE|TGVm_64|x10|n3+e36+herm2",
         "# --- (1) accuracy block, converged solve at 2/5/10 (Table B scheme-order columns; oracle first, E31 5.2a)"]
    for case in ("TGVm_64", "SLABprm_64"):
        for start in ("oracle",) + CANDS + ("ramp",):
            L += [conv(case, M, start) for M in (2, 5, 10)]
    L.append("# --- (2) accuracy block, production solve, full ladders (Taylor-Green P3 64^3, hot bump 64^3, slab 64^3)")
    for case, rungs in (("TGVm_64", TGVM), ("HOT_64", HOT), ("SLABprm_64", SLAB)):
        L.append("# %s: oracle, herm2, hermite, ts2, ramp counterpart" % case)
        for start in ("oracle",) + CANDS + ("ramp",):
            L += [prod(case, mode, M, start) for mode, M in rungs]
    L.append("# --- (3) cost block: the start's f at the ceilings (Taylor-Green 128^3 120x / 200x; Kelvin-Helmholtz "
             "largest Mach 100x / 173x), extended window as the ramp cells")
    for start in ("oracle",) + CANDS + ("ramp",):
        L += [prod(case, mode, M, start) for case, mode, M in COST]
    return L


# ---------------------------------------------------------------- queue_R.txt without the exact-base Stage-1 sections
CUTS = [("# ===== CHAINED (2026-10-13, coordinator / Sanaa: ORCD runs on without the laptop): exact-base Stage 1 H (lane R),",
         "# ----- lane S exact-base Stage 2 (code/S/queue_S_e36_stage2.txt)"),
        ("# ----- lane K exact-base Stage 1 (code/queue_K_e36_stage1.txt)",
         "# ----- lane K exact-base Stage 2 (code/queue_K_e36_stage2.txt)")]
NOTE = ["# ===== 2026-10-14 (E31 v2.4 section 5.0; E31_rulings.md ruling 18): the exact-base full Stage-1 sections (H, lane S,",
        "#       lane K) are REMOVED from this queue (ids listed in code/queue_R_removed_stage1_20261014.txt; results kept).",
        "#       Stage 1 runs as trimmed from code/queue_R_stage1_trim.txt (chain e31_S1T).  Stage 2 on the exact base",
        "#       (lane S, lane K sections below) stays queued and runs after E36 Stop 2, per the ruling."]


def ids(lines):
    return [x.strip() for x in lines if x.strip() and not x.strip().startswith("#")]


def ascii_check(path):
    b = open(path, "rb").read()
    bad = [i for i, c in enumerate(b) if c > 127]
    assert not bad, (path, "non-ASCII bytes at", bad[:5])
    assert b"\r" not in b, (path, "CR byte")
    return len(b)


def main():
    import hashlib
    raw = open(QR, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("ascii").split("\n")
    if sha == QR_SHA_IN:
        keep, removed = [], []
        i = 0
        cuts = [(lines.index(a), lines.index(b)) for a, b in CUTS]
        for a, b in CUTS:
            assert lines.count(a) == 1 and lines.count(b) == 1, (a, b)
        (a1, b1), (a2, b2) = cuts
        assert a1 < b1 < a2 < b2
        keep = lines[:a1] + NOTE + lines[b1:a2] + lines[b2:]
        removed = lines[a1:b1] + lines[a2:b2]
        open(QR, "w", newline="\n").write("\n".join(keep))
        open(QX, "w", newline="\n").write("\n".join(
            ["# ids REMOVED from code/queue_R.txt on 2026-10-14 (E31 v2.4 5.0, ruling 18): exact-base full Stage 1",
             "# (H section, lane S Stage 1, lane K Stage 1).  Input queue_R.txt sha256 %s." % QR_SHA_IN,
             "# Results of any of these cells already recorded are KEPT; ids re-queued in queue_R_stage1_trim.txt are",
             "# marked '  # requeued in S1T'.  Not a queue (every line is a comment or a tagged id)."]
            + ["%s%s" % (x, "  # requeued in S1T" if x in set(ids(trimmed())) else "") for x in ids(removed)]) + "\n")
    else:
        print("queue_R.txt sha %s != input %s: assumed already rewritten (idempotent run); left as is" % (sha, QR_SHA_IN))
    T = trimmed()
    open(QT, "w", newline="\n").write("\n".join(T) + "\n")
    for p in (QR, QT, QX):
        ascii_check(p)
    tid, rid = ids(T), ids(open(QR).read().split("\n"))
    xid = [x.split("  #")[0] for x in ids(open(QX).read().split("\n"))]
    assert len(tid) == len(set(tid)), "duplicate id in the trimmed queue"
    assert len(rid) == len(set(rid)), "duplicate id in queue_R.txt"
    assert not (set(xid) & set(rid)), "a removed id is still in queue_R.txt"
    print("trimmed queue: %d ids; queue_R.txt: %d ids; removed: %d ids (%d requeued in S1T)" % (
        len(tid), len(rid), len(xid), sum(1 for x in xid if x in set(tid))))
    for p in (QR, QT, QX):
        print(hashlib.sha256(open(p, "rb").read()).hexdigest(), os.path.basename(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
