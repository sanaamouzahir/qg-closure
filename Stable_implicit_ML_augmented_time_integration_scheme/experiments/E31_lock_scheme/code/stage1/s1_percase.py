"""E31 Stage 1 per case on the NEW base (overnight orders 2026-10-14; spec v2.4 section 5.0; rulings 18, 23, 25, 26).

One queue per Stage-1 case, launchable the moment that case's pre-Stage-1 items pass (results/preS1_verdicts.json,
written by code/stage1/preS1_judge.py):
    accuracy block  TGVm_64 (Taylor-Green P3), HOT_64 (hot bump), SLABprm_64 (slab)  -- full ladders
    cost block      TGVL_128 (Taylor-Green 128^3, 120x / 200x), KHm_64 (Kelvin-Helmholtz largest Mach, 100x / 173x)
New base = exact products (+e36), ramp default start, linear upwind-5 (+lin on the slab: an E36 WENO case, ruling 26),
plus the LOCKED wins (switch tokens appended, e.g. +e1f1, +fftpc) once WINS locks them.  The slab's WENO5-Z version
(queue_S1_SLABprm_64_weno.txt) is written only when a WENO fix token is given / approved; until then it is HELD.
Candidates and rungs are IMPORTED from code/s1t_build_queues.py (the held S1T design, READY 1a160054), never
re-typed (L011).  Option order: the held design's ids (so recorded cells are skipped by --next) + [WENO fix] + [wins],
the same suffix order as code/WINS/wins_build_queue.py (base + fix + arm), so a WINS cell IS the ramp counterpart.

    python stage1/s1_percase.py                        linear queues, no wins (today's base)
    python stage1/s1_percase.py --from-verdicts        wins / WENO fix read from results/preS1_verdicts.json
    python stage1/s1_percase.py --wins e1f1,fftpc --weno-fix fwr_p       explicit tokens
    python stage1/s1_percase.py --no-dryrun            skip the run_entry dry-run (not for hand-over)
Run from code/.  Pure python (the dry-run imports e31_run, which is pure python at import; no jax).
Every queue: a FRESH switch-off identity cell first (never used by any other queue or entry: identity at the head of
every new chain), then the +herm2 GPU smoke (skip-if-done across chains), then the cells.  If a queue file already
exists with the same cells, its identity id is kept (idempotent).  ASCII + LF checked; dry-run through
S/s_dryrun_ids.py (run_entry's own validation); sha256 and the launch line per case printed.
"""
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import s1t_build_queues as T  # noqa: E402  (pure python; main() guarded)

VERDICTS = os.path.join(E31, "results", "preS1_verdicts.json")
CASES = ("TGVm_64", "HOT_64", "SLABprm_64", "TGVL_128", "KHm_64")
BLOCK = {"TGVm_64": "accuracy", "HOT_64": "accuracy", "SLABprm_64": "accuracy", "TGVL_128": "cost", "KHm_64": "cost"}
RUNGS = {"TGVm_64": T.TGVM, "HOT_64": T.HOT, "SLABprm_64": T.SLAB}
CONV_CASES = ("TGVm_64", "SLABprm_64")                # converged 2/5/10 block of the held design
WINS_KNOWN = ("e1f1", "e1f03", "fftpc")               # code/WINS/wins_arms.py ARMS
WENO_FIX_RE = re.compile(r"^(fwr_p|fwr_n|fwr_fix|sweno([1-9]|1[0-2]))$")   # e31_run FWR_ARMS / sweno_k
HERM2_SMOKE = "SMOKE|TGVm_64|x10|n3+e36+herm2"
IDENT_RE = re.compile(r"SMOKE\|TGVm_64\|x10\|n(\d+)$")


def pid(case, M, mode, opts):
    return T.pid(case, M, mode, opts)


def base_ids(case, weno):
    """The cells of one case, in the held design's order, WITHOUT the suffix (fix / wins).
    weno=False: linear (slab +lin); weno=True: the slab's WENO5-Z ids exactly as the held design wrote them."""
    starts = ("oracle",) + T.CANDS + ("ramp",)
    out = []
    if case == "SLABprm_64" and not weno:
        def prod(c, mode, M, s):
            return pid(c, M, mode, ["e36", "lin"] if s == "ramp" else ["e36", "lin", s])

        def conv(c, M, s):
            return pid(c, M, "base", ["e36", "lin", "conv"] if s == "ramp" else ["conv", "e36", "lin", s])
    else:
        prod, conv = T.prod, T.conv
    if case in CONV_CASES:
        out.append("# converged solve at 2/5/10 (Table B scheme-order columns; oracle first, E31 5.2a)")
        for s in starts:
            out += [conv(case, M, s) for M in (2, 5, 10)]
    if case in RUNGS:
        out.append("# production solve, full ladder: oracle, herm2, hermite, ts2, ramp counterpart")
        for s in starts:
            out += [prod(case, mode, M, s) for mode, M in RUNGS[case]]
    else:
        out.append("# cost block: the start's f at the ceilings (extended window as the ramp cells): oracle, herm2, "
                   "hermite, ts2, ramp")
        for s in starts:
            out += [prod(c, mode, M, s) for c, mode, M in T.COST if c == case]
    return out


def suffixed(lines, fix, wins):
    suf = "".join("+" + x for x in ([fix] if fix else []) + list(wins))
    return [x if x.startswith("#") else x + suf for x in lines]


def used_identities(skip_paths=()):
    used = set()
    for p in glob.glob(os.path.join(CODE, "*.txt")) + glob.glob(os.path.join(CODE, "*", "*.txt")):
        if os.path.abspath(p) in skip_paths:
            continue
        for line in open(p, encoding="ascii", errors="replace"):
            m = IDENT_RE.match(line.strip())
            if m:
                used.add(int(m.group(1)))
    for p in glob.glob(os.path.join(E31, "results", "*", "entries", "SMOKE__TGVm_64__x10__n*.json")):
        m = re.match(r"SMOKE__TGVm_64__x10__n(\d+)", os.path.basename(p))
        if m:
            used.add(int(m.group(1)))
    return used


def existing_identity(path, cells):
    if not os.path.exists(path):
        return None
    lines = [x.strip() for x in open(path, encoding="ascii").read().split("\n")]
    ids_ = [x for x in lines if x and not x.startswith("#")]
    if len(ids_) < 2 or not IDENT_RE.match(ids_[0]):
        return None
    if [x for x in ids_[1:] if x != HERM2_SMOKE] == [x for x in cells if not x.startswith("#")]:
        return ids_[0]
    return None


def tokens_from_verdicts():
    v = json.load(open(VERDICTS))
    g = v.get("global") or {}
    wins = g.get("locked_wins") or []
    sl = ((v.get("cases") or {}).get("SLABprm_64") or {}).get("weno") or {}
    fix = sl.get("approved_arm") if str(sl.get("status", "")).startswith("approved") else None
    return list(wins), fix


def header(case, fix, wins, weno, ident):
    tag = "WENO5-Z + exact products + WENO fix +%s" % fix if weno else (
        "linear upwind-5 + exact products" + (" (+lin: E36 WENO case, ruling 26)" if case == "SLABprm_64" else ""))
    return ["# E31 Stage 1 per case, NEW base -- %s, %s block (spec v2.4 5.0, rulings 18 / 23 / 26; overnight orders "
            "2026-10-14)." % (case, BLOCK[case]),
            "# Base: %s, ramp default start, pe_pfloor; locked wins: %s." % (tag, ("+" + " +".join(wins)) if wins
                                                                             else "none yet (WINS pending)"),
            "# Candidates: oracle (comparator), +herm2 (two Hermite half-steps), +hermite (one-step, ramp fallback), "
            "+ts2, ramp. Reading rule 5.4.",
            "# Launch only when results/preS1_verdicts.json says stage1_ready%s for this case." % (
                "_weno" if weno else ""),
            "# Built by code/stage1/s1_percase.py (regenerate there; do not hand-edit). ASCII only.",
            "# (0) switch-off identity, FRESH id: MUST read 5.2186e-9 / 5.3447e-9 / 5.4845e-9 at units 10/20/30, "
            "else STOP this chain.",
            ident,
            "# (0b) GPU smoke of the +herm2 arm (skip-if-done across chains; a crash is a STOP)",
            HERM2_SMOKE]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(argv):
    wins, fix = [], None
    if "--from-verdicts" in argv:
        wins, fix = tokens_from_verdicts()
    if "--wins" in argv:
        wins = [x for x in argv[argv.index("--wins") + 1].split(",") if x]
    if "--weno-fix" in argv:
        fix = argv[argv.index("--weno-fix") + 1]
    for w in wins:
        assert w in WINS_KNOWN, ("unknown win token", w)
    assert len([w for w in wins if w.startswith("e1f")]) <= 1, ("one E1 factor only", wins)
    assert fix is None or WENO_FIX_RE.match(fix), ("unknown WENO fix token", fix)
    os.makedirs(HERE, exist_ok=True)
    plan = [(c, False) for c in CASES] + ([("SLABprm_64", True)] if fix else [])
    paths = {(c, w): os.path.join(HERE, "queue_S1_%s%s.txt" % (c, "_weno" if w else "")) for c, w in plan}
    held = os.path.join(HERE, "queue_S1_SLABprm_64_weno.txt")
    skip = set(os.path.abspath(p) for p in paths.values())
    used = used_identities(skip)
    nxt = max(used | {9}) + 1
    written = []
    for c, w in plan:
        cells = suffixed(base_ids(c, w), fix if w else None, wins)
        p = paths[(c, w)]
        ident = existing_identity(p, cells)
        if ident is None or int(IDENT_RE.match(ident).group(1)) in used:
            ident = "SMOKE|TGVm_64|x10|n%d" % nxt
            nxt += 1
        used.add(int(IDENT_RE.match(ident).group(1)))
        L = header(c, fix, wins, w, ident) + cells
        idl = [x for x in L if x and not x.startswith("#")]
        assert len(idl) == len(set(idl)), ("duplicate id", c)
        with open(p, "w", newline="\n", encoding="ascii") as fh:
            fh.write("\n".join(L) + "\n")
        T.ascii_check(p)
        written.append((c, w, p, len(idl), ident))
    if not fix:                                       # HELD stub: no ids, so a stale WENO queue can never be launched
        with open(held, "w", newline="\n", encoding="ascii") as fh:
            fh.write("# HELD: slab WENO5-Z Stage-1 queue. No WENO fix approved (results/preS1_verdicts.json).\n"
                     "# Regenerate with: python stage1/s1_percase.py --from-verdicts   (or --weno-fix <token>).\n"
                     "# This file intentionally holds no ids.\n")
        T.ascii_check(held)
        print("slab WENO5-Z queue: HELD stub written (no ids); regenerate with --weno-fix <token> / --from-verdicts")
    rc = 0
    if "--no-dryrun" not in argv:
        for c, w, p, n, _ in written:
            r = subprocess.run([sys.executable, os.path.join(CODE, "S", "s_dryrun_ids.py"), p], cwd=CODE,
                               capture_output=True, text=True, env=dict(os.environ, E31_LANE="R"))
            tail = (r.stdout.strip().split("\n") or [""])[-1]
            print("dry-run %s: %s" % (os.path.basename(p), tail))
            if r.returncode != 0:
                rc = 1
                print(r.stdout[-3000:], r.stderr[-2000:])
    print("tokens: wins=%s weno_fix=%s" % (wins or "none", fix or "none"))
    for c, w, p, n, ident in written:
        rel = os.path.relpath(p, CODE).replace(os.sep, "/")
        print("%s  %s  %d ids  identity %s" % (sha(p), rel, n, ident))
        print("   launch (from code/, only when stage1_ready%s): sbatch -J e31_S1_%s%s --export=ALL,E31_LANE=R,"
              "E31_QUEUE=%s e31_job.slurm" % ("_weno" if w else "", c, "w" if w else "", rel))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
