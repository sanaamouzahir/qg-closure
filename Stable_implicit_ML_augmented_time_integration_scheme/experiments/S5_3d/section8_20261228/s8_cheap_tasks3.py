"""s8_cheap_tasks3.py -- task lists of SPEC_3_rev2 blocks G1, G2, G3 (HERM_partI_cheaper_20261229/SPEC_3_rev2.md, section 3) in
the combo TASKLIST_FORMAT (section8_combo_20261229/TASKLIST_FORMAT.md), entry s8_cheap.py grid-ladder / grid-test.
    python -B s8_cheap_tasks3.py --root grid [--outdir DIR] [--width 12]
(ROOT = the combo grid root 'grid' = $OUTG, shared with gridprep and the locked lane: K4 ladders come AFTER gridprep's
case_K4 / ref_K4_h / ref_K4_h2, which write cases/K4.json and ref/K4_h* there)
writes DIR/tasks_15_herm-tests.txt (prices + tests), tasks_20_herm-g12-k2k1.txt, tasks_30_herm-g12-k4k3.txt,
tasks_40_herm-g3.txt and prints the size (ladders, rungs, EST).  One line = one ladder (rungs + stop rule inside the entry).
EST (alone on the L40S, s) per rung = A + B N with the laptop fits of the cheaper runs (REPORT, SPEC 3 section; laptop CPU
walls ~ L40S walls for these 64^2 FFT runs, REPORT section 6), summed over the ladder's rungs with N >= 8 (upper bound:
a ladder that stops early costs less).  Only lines change when the syntax changes: edit fmt_line()."""
import argparse
import math
import os

ENTRY = "experiments/S5_3d/section8_20261228/s8_cheap.py"
MEMBERS = ("HERM31", "HERM33", "HERM44", "HERM71", "HERM62")          # HERM62: SPEC_4
COMPS = ("SBDF4", "SBDF5", "AdamsPade5_i", "ARK4", "ARK5", "ETDRK4")
RULES = ("RL", "R1", "R2")
LINS = ("Lref", "LD")
K_D = {"K1": 89.39, "K2": 17.88, "K3": 3.576, "K4": 17.88}          # t_f smax(u0) / dx_min
B12 = (0.16, 0.32, 0.45, 0.6, 0.9, 1.2, 1.8, 2.4, 3.6, 4.8, 7.2, 9.6)
C18 = tuple(sorted({0.6, 0.45, 0.3165, 0.22, 0.158, 0.11, 0.079, 0.056, 0.04, 0.028, 9.6, 7.2, 4.8, 3.6, 2.4, 1.8, 1.2,
                    0.9}))
# laptop walls (one run inside a ladder process: compile shared; s): HERM(3,1) locked 66 + 0.25 N, members 45 + 0.45 N
# (HERM(7,1) 50 + 0.55 N), comparators 35 + 0.25 N (ARK5 x 1.3)
COST = {"HERM31": (66.0, 0.25), "HERM33": (45.0, 0.45), "HERM44": (45.0, 0.45), "HERM71": (50.0, 0.55), "HERM62": (50.0, 0.5),
        "SBDF4": (35.0, 0.25), "SBDF5": (35.0, 0.25), "AdamsPade5_i": (35.0, 0.3), "ARK4": (35.0, 0.25),
        "ARK5": (35.0, 0.33), "ETDRK4": (35.0, 0.22)}
CAP = 1200.0


def rungs(case, rs):
    out = []
    for C in (B12 if rs == "B12" else C18):
        N = int(math.ceil(K_D[case] / C - 1e-9))
        if N >= 8:
            out.append((C, N))
    return out


def est(scheme, case, rs):
    a, b = COST[scheme]
    w = [a + b * N for _, N in rungs(case, rs)]
    return int(round(sum(x for x in w if x <= CAP))), len(w)


def fmt_line(name, keys, args):
    return " ".join([name] + ["%s=%s" % kv for kv in keys] + [ENTRY] + list(args))


def ladder(block, case, scheme, lin, rules, tol, rs, after, gates):
    name = "%s_%s_%s_%s_%s_t%s" % (block, case, scheme, lin, rules, ("%g" % tol).replace("-", "m"))
    e, nr = est(scheme, case, rs)
    keys = [("OUT", "ladders"), ("DONE", name + ".json"), ("EST", e), ("LANE", "2d")]
    if case == "K4":                         # cases/K4.json and ref/K4_h, ref/K4_h2 come from the combo's gridprep list
        after = list(after) + ["gridprep:case_K4", "gridprep:ref_K4_h", "gridprep:ref_K4_h2"]
    if after:
        keys.append(("AFTER", ";".join(after)))
    args = ["grid-ladder", "--name", name, "--case", case, "--scheme", scheme, "--lin", lin, "--rules", rules,
            "--tol", "%g" % tol, "--budget", "19", "--rungs", rs, "--out", "{ROOT}"]
    if gates:
        args += ["--gates", ",".join(gates)]
    return fmt_line(name, keys, args), e, nr


def gates_for(lin, scheme):
    g = ["spec"]
    if lin == "LD":
        g.append("a4_LD")
    if scheme == "HERM31":
        g.append("rl_coef")
    return g


def build(root):
    T = "herm-tests:"
    hdr = ["#@ ROOT %s" % root,
           "#@ ENV S8_CHEAP=on S8_PRICE_FPAIR=on S8_CHEAP_PRICES={ROOT}/prices/prices S8_COMBO_GATES={ROOT}/tests "
           "S8_BLOCK_ALG=auto_min S8_BLOCK_CHOICE={ROOT}/block_choice.json S8_CHEAP_MAX_RUN_S=1200"]
    files = {}
    t = hdr + ["# prices (alone, job start and end) and the tests (SPEC.md, SPEC_2 Part A, SPEC_2 Part B A4 on L_D, "
               "SPEC_3_rev2 2.2 RL coefficients)"]
    t.append(fmt_line("price_K2", [("OUT", "prices"), ("DONE", "prices/prices.json"), ("PHASE", "price"), ("EST", 300)],
                      ["price", "--case", "K2", "--out", "{PRICES}"]))
    for tn, e in (("rl_coef", 5), ("partA", 4200), ("a4_LD", 300), ("spec", 400)):
        t.append(fmt_line("test_" + tn, [("OUT", "tests/" + tn), ("DONE", "test.json"), ("EST", e), ("LANE", "2d")],
                          ["grid-test", "--test", tn, "--out", "{OUT}"]))
    t.append(fmt_line("test_block_choice", [("OUT", "tests/block_choice"), ("DONE", "test.json"),
                                            ("AFTER", "price_K2;test_partA"), ("EST", 2100), ("LANE", "2d")],
                      ["grid-test", "--test", "block_choice", "--out", "{OUT}"]))
    files["tasks_15_herm-tests.txt"] = t
    size = dict(ladders=0, rungs=0, est_s=0)

    def add(lines, args):
        ln, e, nr = ladder(*args)
        lines.append(ln)
        size["ladders"] += 1
        size["rungs"] += nr
        size["est_s"] += e

    for fn, cases in (("tasks_20_herm-g12-k2k1.txt", ("K2", "K1")), ("tasks_30_herm-g12-k4k3.txt", ("K4", "K3"))):
        L = hdr + ["# G1 (members x RL/R1/R2, tol 3e-10, rungs B12) and G2 (comparators, rungs C18) on L_ref and L_D"]
        for case in cases:
            for lin in LINS:
                for s in MEMBERS:
                    for r in RULES:
                        g = gates_for(lin, s)
                        add(L, ("G1", case, s, lin, r, 3e-10, "B12", [T + "test_" + x for x in g + ["block_choice"]], g))
                for s in COMPS:
                    add(L, ("G2", case, s, lin, "none", 0, "C18", [T + "test_block_choice"], []))
        files[fn] = L
    L = hdr + ["# G3: members, rule set R1, full-step tolerance 3e-9 / 3e-8 / 3e-7 (piece and start unchanged), B12"]
    for case in ("K2", "K1", "K4", "K3"):
        for lin in LINS:
            for s in MEMBERS:
                for tol in (3e-9, 3e-8, 3e-7):
                    g = gates_for(lin, s)
                    add(L, ("G3", case, s, lin, "R1", tol, "B12", [T + "test_" + x for x in g + ["block_choice"]], g))
    files["tasks_40_herm-g3.txt"] = L
    return files, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "section8_combo_20261229", "tasks"))
    ap.add_argument("--width", type=int, default=12)
    a = ap.parse_args()
    files, size = build(a.root)
    os.makedirs(a.outdir, exist_ok=True)
    for fn, lines in files.items():
        p = os.path.join(a.outdir, fn)
        if os.path.isfile(p) and open(p).read() == "\n".join(lines) + "\n":
            continue
        with open(p, "w", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
    tests_s = 300 + 5 + 1500 + 300 + 400
    print("ladders %d, rungs (N >= 8) %d, EST alone %.1f GPU-h (+ tests/prices %.1f h); at width %d about %.1f h wall "
          "(shared-card slow-down not included)" % (size["ladders"], size["rungs"], size["est_s"] / 3600.0,
                                                    tests_s / 3600.0, a.width, size["est_s"] / 3600.0 / a.width))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
