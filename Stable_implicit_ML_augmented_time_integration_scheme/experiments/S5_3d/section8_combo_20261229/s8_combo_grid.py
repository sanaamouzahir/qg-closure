"""s8_combo_grid.py -- task lists of the SPEC_3_rev2 grid (HERM_partI_cheaper_20261229/SPEC_3_rev2.md, section 3) in the
TASKLIST_FORMAT of this folder, the order of its section 4 as NN groups, and the size of the job (count + estimate).
ADDITIVE (new file); writes list files only.  The ladder / test ENTRY is written by the member / rule-set agents to the
contract GRID_CONTRACT below (also in TASKLIST_FORMAT.md section 8).
    python -B s8_combo_grid.py lists --root ROOT [--grid-root GROOT] [--phaseb-root OUTB]   (writes ROOT/tasks/tasks_NN_*.txt)
    python -B s8_combo_grid.py size  [--width 12] [--json out.json]                          (counts + GPU-h + wall)
NN groups (section 4): 20 G1+G2 on K2 then K1 / 30 G1+G2 on K4 then K3 / 40 G3 / 50 G4+G5 HERM(3,1) and G6 /
60 G4+G5 new members / 70 Phase B B1 (R3b), B2, (B3: D = 0.01, dropped by principle 5 unless S8_COMBO_DROP_D="") /
80 re-pricing (s8_combo.py list) / 95 budget reruns (appended by 'budget' after the pool).  Prices (PHASE=price) and the
tests (PHASE=alone, GATE=1) run in Phase 0, alone on the card; a failed gate skips every task that comes AFTER it."""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REL8 = "experiments/S5_3d/section8_20261228/"
ENTRY = os.environ.get("S8_GRID_ENTRY", REL8 + "s8_cheap.py")    # the grid ladder / test entry (contract below)
GRID_CONTRACT = """
<ENTRY> grid-ladder --name NAME --case K1|K2|K3|K4 --scheme S --lin Lref|LD|Llock|Lfrozen --rules RL|R1|R2|none
                    --tol TOL --budget B --rungs B12|C18|S3 --out ROOT
  rungs in order, stop rule of SPEC.md section 4; every rung -> ROOT/runs/NAME_C<courant>/end.json (terminal, never
  overwritten); a rung whose run would pass the 20-min cap (S8_CHEAP_MAX_RUN_S) is skipped and recorded; when the ladder
  stops -> ROOT/ladders/NAME.json with 'rungs' [{courant, status, budget_rejections, ...}] (the budget post-step reads
  'budget_rejections').  Exit 0 = stopped (done), 4 = deadline (resume), other = failure.
<ENTRY> grid-test --test T --out DIR     -> DIR/test.json {"ok": true|false, ...}
  T: spec (SPEC.md tests on the card), partA (SPEC_2 A-T1..A-T4; decides S8_BLOCK_ALG pre|off), a4_LD (SPEC_2 Part B A4
  on L_D, HERM(3,1) and HERM(4,4)), pf (SPEC_3 2.5: partial fractions to 1e-13 + A4 on L_lock, new members), frozen
  (SPEC_3 G4: L_frozen predictor == locked predictor bit for bit), rl_coef (2.2: RL predictor coefficients of HERM(3,1)
  == the locked ones).
Env the driver gives every grid task: S8_CHEAP=on S8_PRICE_FPAIR=on S8_CHEAP_PRICES={ROOT}/prices S8_CHEAP_MAX_RUN_S=1200
S8_BLOCK_ALG=auto_min (s8_cheap block_choice; was auto: pre iff S8_COMBO_GATES/partA/test.json ok, else off) S8_COMBO_GATES=<grid root>/tests
"""
MEMBERS = ("HERM31", "HERM33", "HERM44", "HERM71", "HERM62")                  # HERM(6,2): SPEC_4
NEW = ("HERM33", "HERM44", "HERM71", "HERM62")
COMPS = ("SBDF4", "SBDF5", "AdamsPade5_i", "ARK4", "ARK5", "ETDRK4")
RULES = ("RL", "R1", "R2")
CASES = ("K1", "K2", "K3", "K4")
K_D = {"K1": 89.39, "K2": 17.88, "K3": 3.576, "K4": 17.88}      # t_f smax(u0) / dx (K4: K2's t_f and grid)
B12 = (0.16, 0.32, 0.45, 0.6, 0.9, 1.2, 1.8, 2.4, 3.6, 4.8, 7.2, 9.6)            # Phase B rungs, N >= 8
S3R = (0.6, 0.45, 0.3165, 0.22, 0.158, 0.11, 0.079, 0.056, 0.04, 0.028)           # Stage 3 rungs, N >= 20
C18 = tuple(sorted(set(S3R) | {9.6, 7.2, 4.8, 3.6, 2.4, 1.8, 1.2, 0.9}))          # Phase C rungs, N >= 8
RUNGS = {"B12": (B12, 8), "C18": (C18, 8), "S3": (S3R, 20)}
CAP_S = 1200.0
# alone wall per run (s) = a + b N, reconciled 29 Dec with the cheaper agent's s8_cheap_tasks3.py (ef01e586).  FFT linear
# parts (L_ref, L_D), laptop CPU walls ~ L40S for 64^2 (cheaper REPORT 6), one run inside a ladder process (compile
# shared): members HERM(3,3), HERM(4,4) 45 + 0.45 N, HERM(7,1) 50 + 0.55 N, HERM(6,2) 50 + 0.5 N; comparators 35 + 0.25 N
# (Adams-Pade 0.30, ARK5 0.33, ETDRK4 0.22) -- checked against the measured cheaper runs (members 62-80 s at N = 14-35
# incl. start, comparators 59-77 s at N = 112).  HERM(3,1): 90 + 0.32 N (Phase B laptop runs at N = 945-1889; the cheaper
# fit 66 + 0.25 N is from N <= 35 only) -- the conservative one.  L_lock / L_frozen: the arms job 35142046 (L40S, 12 in
# parallel; a_cache_L0mu fit 89 + 0.638 N, 26 runs): HERM(3,1) 89 + 0.64 N (a SHARED wall, used as the alone upper bound);
# new members x 2.5 on the per-step part (2-3 shifted solves and more passes, ASSUMED); comparators x 1.5 (ASSUMED).
FFT_COST = {"HERM31": (90.0, 0.32), "HERM33": (45.0, 0.45), "HERM44": (45.0, 0.45), "HERM71": (50.0, 0.55),
            "HERM62": (50.0, 0.5), "SBDF4": (35.0, 0.25), "SBDF5": (35.0, 0.25), "AdamsPade5_i": (35.0, 0.3),
            "ARK4": (35.0, 0.25), "ARK5": (35.0, 0.33), "ETDRK4": (35.0, 0.22)}
COST = {("LOCK", "HERM31"): (89.0, 0.64), ("LOCK", "member"): (89.0, 1.6), ("LOCK", "comp"): (89.0, 0.96)}
SHARE_FFT = 1.5            # shared / alone on the card for FFT runs (ASSUMED); L_lock fit is already shared
N_EFF = 10.9               # arms job: 31.0 h of shared run walls in 2.85 h at width 12


def dropped(D):
    return any(abs(float(D) - float(x)) < 1e-12 for x in os.environ.get("S8_COMBO_DROP_D", "0.01").replace(";", " ").split())


def rungs(case, rs):
    cs, nmin = RUNGS[rs]
    k = K_D["K2" if (rs == "S3" and case == "K4") else case]
    out = []
    for C in sorted(cs):
        N = int(math.ceil(k / C - 1e-9))
        if N >= nmin:
            out.append((C, N))
    return out


def run_cost(lin, scheme, N):
    if lin in ("Lref", "LD"):
        a, b = FFT_COST[scheme]
        return a + b * N
    kind = "HERM31" if scheme == "HERM31" else ("member" if scheme in MEMBERS else "comp")
    a, b = COST[("LOCK", kind)]
    return a + b * N


def ladder(block, case, scheme, lin, rules, tol, rs, nn, gates):
    name = "%s_%s_%s_%s_%s_t%s" % (block, case, scheme, lin, rules, ("%g" % tol).replace("-", "m"))
    rr = rungs(case, rs)
    est = [run_cost(lin, scheme, N) for _, N in rr]
    kept = [e for e in est if e <= CAP_S]                        # cap on the alone estimate (= s8_cheap_tasks3.py)
    return dict(name=name, block=block, case=case, scheme=scheme, lin=lin, rules=rules, tol=tol, rs=rs, nn=nn, gates=gates,
                n_rungs=len(rr), n_rungs_cap=len(kept), n_capped=len(rr) - len(kept), est_alone_s=sum(kept),
                est_shared_s=sum(kept) * (1.0 if lin in ("Llock", "Lfrozen") else SHARE_FFT),
                longest_s=max(kept) if kept else 0.0)


def grid():
    L = []
    g_fft = lambda s, lin: ["spec", "partA"] + (["a4_LD"] if lin == "LD" else []) + (["rl_coef"] if s == "HERM31" else [])  # noqa: E731
    for nn, cases in ((20, ("K2", "K1")), (30, ("K4", "K3"))):
        for case in cases:
            for lin in ("Lref", "LD"):
                for s in MEMBERS:
                    for r in RULES:
                        L.append(ladder("G1", case, s, lin, r, 3e-10, "B12", nn, g_fft(s, lin)))
                for s in COMPS:
                    L.append(ladder("G2", case, s, lin, "none", 0, "C18", nn, ["partA"]))
    for case in ("K2", "K1", "K4", "K3"):
        for lin in ("Lref", "LD"):
            for s in MEMBERS:
                for tol in (3e-9, 3e-8, 3e-7):
                    L.append(ladder("G3", case, s, lin, "R1", tol, "B12", 40, g_fft(s, lin)))
    for case in ("K2", "K1", "K4", "K3"):
        for s in MEMBERS:
            nn = 50 if s == "HERM31" else 60
            for lin, blk in (("Lfrozen", "G4"), ("Llock", "G5")):
                for r in RULES:
                    if blk == "G5" and s == "HERM31" and r == "RL" and case != "K4":
                        continue                       # = the arms job's set-up reuse arm (3.1): not rerun
                    gt = ["spec"] + (["frozen"] if lin == "Lfrozen" else []) + (["pf"] if s in NEW else []) + \
                         (["rl_coef"] if s == "HERM31" else [])
                    L.append(ladder(blk, case, s, lin, r, 3e-10, "S3", nn, gt))
    for s in COMPS:
        if s != "ETDRK4":
            L.append(ladder("G6", "K4", s, "Llock", "none", 0, "S3", 50, []))
    return L


def phaseb():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "section8_20261228"))
    import s8_lref_phase as LP
    out = []
    for line in LP.tasks():
        f = line.split()
        s, n, args = f[0], f[1], f[2:]
        a = dict(zip(args[0::2], args[1::2]))
        if s == "B1" and a["--arm"] != "R3b":
            continue                                    # SPEC_3 1: B1 R2 / R3a are grid cells
        if dropped(a["--D"]):
            continue
        D, C = float(a["--D"]), float(a["--courant"])
        k = {2.0: 89.39, 10.0: 17.88, 50.0: 3.576, 0.01: 1133.3}[D]
        if "--mach" in a:
            k *= (1.0 + float(a["--mach"])) / 1.0845
        N = int(math.ceil(k / C - 1e-9))
        out.append(dict(set=s, name=n, args=args, N=N, est_alone_s=(30.0 if N < 8 else 90.0 + 0.32 * N)))
    return out


def gate_tasks(groot):
    T = []
    for t, est in (("spec", 600), ("partA", 900), ("rl_coef", 60), ("a4_LD", 300), ("frozen", 300), ("pf", 900)):
        T.append("test_%s OUT=tests/%s DONE=test.json PHASE=alone GATE=1 EST=%d %s grid-test --test %s --out {OUT}"
                 % (t, t, est, ENTRY, t))
    return T


def grid_on(root):
    """the grid groups switched on: ROOT/GRID_ON (written by main after the block's code is merged, its tests passed on
    the merged tree and the tree is deployed + tree-checked); tokens 20 30 40 50 60 (15 gridprep comes with any of them)"""
    p = os.path.join(root, "GRID_ON")
    if not os.path.isfile(p):
        return set()
    with open(p) as fh:
        return set(int(x) for x in fh.read().replace(",", " ").split() if x.isdigit())


def write_lists(root, groot, outb, provided=None):
    td = os.path.join(root, "tasks")
    os.makedirs(td, exist_ok=True)
    on = grid_on(root)
    G = grid()
    hdr = ["#@ ROOT %s" % groot,
           "#@ ENV S8_CHEAP=on S8_PRICE_FPAIR=on S8_CHEAP_PRICES={ROOT}/prices S8_CHEAP_MAX_RUN_S=1200 S8_BLOCK_ALG=auto_min "
           "S8_BLOCK_CHOICE={ROOT}/block_choice.json S8_COMBO_GATES={ROOT}/tests"]
    files = {}
    prep = ["# SPEC_3_rev2 section 4 items 1-2: prices (start + end, alone), K4 case data + reference, the tests (gates)"] + hdr
    names = {15: "gridprep", 20: "gridK2K1", 30: "gridK4K3", 40: "gridG3", 50: "gridH31G6", 60: "gridnew"}
    if provided is None:                                        # the code folder's lists (tests pass their own set)
        provided = set(int(os.path.basename(f)[6:8]) for f in os.listdir(os.path.join(HERE, "tasks"))
                       if f.startswith("tasks_") and f.endswith(".txt")) if os.path.isdir(os.path.join(HERE, "tasks")) else set()
    gen = sorted((on & {20, 30, 40, 50, 60}) - provided)        # grid groups this file generates itself
    if gen or 15 not in provided:                               # the lanes' group-15 list (herm-tests) has its own price + gates
        prep += ["price_K2 OUT=prices DONE=prices.json PHASE=price EST=240 %s price --case K2 --out {PROOT}" % ENTRY]
    prep += ["case_K4 OUT=cases DONE=K4.json PHASE=alone EST=300 %s case --case K4 --out {ROOT}" % ENTRY,
             "ref_K4_h OUT=ref/K4_h PHASE=alone AFTER=case_K4 EST=150 %s ref --case K4 --leg h --out {ROOT}" % ENTRY,
             "ref_K4_h2 OUT=ref/K4_h2 PHASE=alone AFTER=case_K4 EST=250 %s ref --case K4 --leg h2 --out {ROOT}" % ENTRY]
    if gen or 15 not in provided:
        prep += gate_tasks(groot)
    if on:
        files["tasks_15_gridprep.txt"] = prep                   # K4 case + references: always (the lanes' K4 ladders need them)
    for nn in gen:                                              # a group with a code-provided list is not generated
        L = ["# SPEC_3_rev2 grid, section 4 group %d" % nn] + hdr
        for x in G:
            if x["nn"] != nn:
                continue
            aft = ["gridprep:test_%s" % g for g in x["gates"]]
            if x["case"] == "K4":
                aft += ["gridprep:case_K4", "gridprep:ref_K4_h", "gridprep:ref_K4_h2"]
            L.append("%s OUT=ladders DONE=%s.json%s EST=%.0f %s grid-ladder --name %s --case %s --scheme %s --lin %s "
                     "--rules %s --tol %s --budget 19 --rungs %s --out {ROOT}"
                     % (x["name"], x["name"], (" AFTER=" + ";".join(aft)) if aft else "", x["est_alone_s"], ENTRY,
                        x["name"], x["case"], x["scheme"], x["lin"], x["rules"], "%g" % x["tol"], x["rs"]))
        files["tasks_%d_%s.txt" % (nn, names[nn])] = L
    e = REL8 + "s8_lref_phase.py"
    pb = ["# L_ref Phase B leftovers (SPEC_3_rev2 1): B1 R3b, B2 (R3a, R3b), B3 unless D = 0.01 dropped",
          "#@ ROOT %s" % outb, "#@ ENV S8_PRICES_DIR={ROOT}/prices S8_PRICE_FPAIR=1"]
    for arm in ("R1", "R2", "R3a", "R3b"):
        pb.append("price_%s OUT=prices DONE=prices_%s.json PHASE=price EST=240 %s price --arm %s --D 10 --out {OUT}"
                  % (arm, arm, e, arm))
    pb.append("A12 OUT=case DONE=A12_D10_gpu.json PHASE=alone EST=120 %stest_s8_lref_A12.py 10 {OUT}/A12_D10_gpu.json" % REL8)
    for D in (2, 10, 50, 0.01):                                 # the Phase B job's case data (4.1), alone
        if dropped(D):
            continue
        for arm in ("R2", "R3a", "R3b"):
            pb.append("case_%s_D%g OUT=case/%s_D%g DONE=case.json PHASE=alone EST=120 %s case --arm %s --D %g --out {OUT}"
                      % (arm, D, arm, D, e, arm, D))
    for M in (0.05, 0.1, 0.2):
        for arm in ("R3a", "R3b"):
            pb.append("case_%s_D2_M%g OUT=case/%s_D2_M%g DONE=case.json PHASE=alone EST=120 %s case --arm %s --D 2 --mach %g "
                      "--out {OUT}" % (arm, M, arm, M, e, arm, M))
    for x in sorted(phaseb(), key=lambda x: -x["est_alone_s"]):
        pb.append("%s_%s OUT=%s/%s EST=%.0f %s run %s --out {OUT}" % (x["set"], x["name"], x["set"], x["name"],
                                                                      x["est_alone_s"], e, " ".join(x["args"])))
    files["tasks_70_phaseB.txt"] = pb
    for f, L in files.items():
        p = os.path.join(td, f)
        if os.path.isfile(p):
            print("kept %s" % p)
            continue
        with open(p, "w", newline="\n") as fh:
            fh.write("\n".join(L) + "\n")
        print("wrote %s (%d lines)" % (p, len(L)))
    return 0


def size(width, jpath=None):
    G = grid()
    rows = {}
    for x in G:
        k = (x["block"], "new" if (x["block"] in ("G4", "G5") and x["scheme"] in NEW) else "")
        r = rows.setdefault(k, dict(ladders=0, rungs_max=0, rungs_capped=0, alone_h=0.0, shared_h=0.0, longest_s=0.0))
        r["ladders"] += 1
        r["rungs_max"] += x["n_rungs_cap"]
        r["rungs_capped"] += x["n_capped"]
        r["alone_h"] += x["est_alone_s"] / 3600
        r["shared_h"] += x["est_shared_s"] / 3600
        r["longest_s"] = max(r["longest_s"], x["longest_s"])
    pb = phaseb()
    rows[("PhaseB", "")] = dict(ladders=0, rungs_max=sum(1 for x in pb if x["N"] >= 8), rungs_capped=0,
                                alone_h=sum(x["est_alone_s"] for x in pb) / 3600,
                                shared_h=SHARE_FFT * sum(x["est_alone_s"] for x in pb) / 3600,
                                longest_s=max(x["est_alone_s"] for x in pb))
    tot = lambda f: sum(f(r) for r in rows.values())                                               # noqa: E731
    now = {k: v for k, v in rows.items() if k[1] != "new"}
    p0 = (240 + 3 * 240 + 12 * 330) / 3600.0                                                      # prices (one set)
    alone0 = (300 + 400 + 600 + 900 + 60 + 300 + 300 + 900 + 120) / 3600.0                         # case K4, refs, tests
    res = dict(blocks={"%s%s" % (k[0], " new members" if k[1] else ""): {kk: (round(vv, 2) if isinstance(vv, float) else vv)
                                                                         for kk, vv in v.items()} for k, v in rows.items()},
               total=dict(ladders=tot(lambda r: r["ladders"]), rungs_max=tot(lambda r: r["rungs_max"]),
                          alone_gpu_h=round(tot(lambda r: r["alone_h"]), 1), shared_run_h=round(tot(lambda r: r["shared_h"]), 1)),
               now_without_new_members=dict(ladders=sum(r["ladders"] for r in now.values()),
                                            alone_gpu_h=round(sum(r["alone_h"] for r in now.values()), 1),
                                            shared_run_h=round(sum(r["shared_h"] for r in now.values()), 1)),
               phase0_h=dict(prices_one_set=round(p0, 2), alone_tasks=round(alone0, 2)),
               width=width, n_eff=round(N_EFF * width / 12.0, 1))
    ne = res["n_eff"]
    res["wall_h_upper"] = round(res["total"]["shared_run_h"] / ne + 2 * p0 + alone0, 1)
    res["wall_h_upper_now"] = round(res["now_without_new_members"]["shared_run_h"] / ne + 2 * p0 + alone0, 1)
    res["follow_on_new_members_wall_h"] = round(sum(r["shared_h"] for k, r in rows.items() if k[1] == "new") / ne, 1)
    print(json.dumps(res, indent=1))
    if jpath:
        with open(jpath, "w") as fh:
            json.dump(res, fh, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("lists", "size", "contract"))
    ap.add_argument("--root")
    ap.add_argument("--grid-root")
    ap.add_argument("--phaseb-root")
    ap.add_argument("--width", type=int, default=12)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "contract":
        print(GRID_CONTRACT)
        return 0
    if a.cmd == "size":
        size(a.width, a.json)
        return 0
    return write_lists(a.root, a.grid_root, a.phaseb_root)


if __name__ == "__main__":
    sys.exit(main())
