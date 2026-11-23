"""test_alt_job.py -- laptop tests of the alternatives job's wiring on the REAL modules (hl_job / hl_job8 / hl_job10 /
eq_job / v2_budget / eq_tables imported as the job imports them; no solver run, no jax).  python -B test_alt_job.py
 (a) the plan: 64 hybrid runs + 19 record runs, every case FIT or SELECT (never TEST), every variant parses, record
     strides spread the cap over the run; tracks 'H+F' / 'H' / 'F'
 (b) with a decoy 'integrators' earlier on the path, alt_job binds integrators / hermlocked / ml3d to THIS tree
 (c) alt_job.wrap_lock_patch on the toy: the variant inside, the lock (exit rule) outside; run summary written
 (d) choose(): per kind the seed with the lowest SELECT loss, a killed kind gets no run, 'best' = the lowest loss alive;
     plan2 = one ladder per kind alive + two Anderson hybrids of the best
 (e) the byte budget stops the recorder before it writes (v2_budget), nothing deleted
 (f) the job script: mit_normal_gpu, one L40S, the 14-node exclude list, requeue, no afterok; every file of the code
     list exists; every local module the job imports is in the list
 (g) alt_tables on the DELIVERED 22 Nov files: Anderson depth 1 rows relabelled as a variant reproduce
     anderson_baseline.csv (0.908890) against HERM and give exactly 1 against Anderson depth 1 (skipped if the
     delivered folder is not on this machine)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
sys.path.insert(0, os.path.join(SI, "integrators", "tests"))
import test_rhem3_phi_pretest as TP  # noqa: E402  (sets sys.path: SI first; the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402

sys.path.insert(1, HERE)
import alt_job as AJ  # noqa: E402
import alt_passes as AP  # noqa: E402
import alt_rec as AR  # noqa: E402

NF = [0]
DL = os.path.join(os.path.expanduser("~"), "Downloads")
EXCL = ("node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,"
        "node3505,node3512")
TEST_CASES = ("TGVk0p317_64", "TGVk0p4_64", "KHk0p0101_64")


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def main():
    tmp = tempfile.mkdtemp(prefix="alt_j_")
    try:
        # (a)
        P = AJ.plan1()
        H = [p for p in P if p[0] == "H"]
        G = [p for p in P if p[0] == "Fgen"]
        bad = [p for p in P if AP.parse(p[3])[0] is None and AJ.EJ.EP.parse(p[3])[0] is None]
        sys.path.insert(1, os.path.join(S5, "eqerr_20261122"))
        import eq_common as EC
        splits = {p[2]: EC.split_of(p[2]) for p in P}
        check("(a) plan: %d hybrid + %d record runs; cases %s; no TEST case; every variant parses" % (
            len(H), len(G), splits), len(H) == 64 and len(G) == 19 and not bad
              and all(v in ("FIT", "SELECT") for v in splits.values()) and not set(splits) & set(TEST_CASES)
              and all((p[1] == "fit") == (splits[p[2]] == "FIT") for p in G)
              and all(c in AJ.J10.CASES10 for c in splits))
        st = [(p[4], AP.parse(p[3])[1]) for p in G]
        check("(a) record strides: stride x cap <= counted steps < (stride + 1) x cap + cap (cap %d / %d)" % (
            AJ.REC_FIT, AJ.REC_SEL), all(a["stride"] * a["cap"] <= N - 3 or a["stride"] == 1 for N, a in st)
              and all(a["cap"] in (AJ.REC_FIT, AJ.REC_SEL) for _, a in st))
        check("(a) tracks: H only %d runs, F only %d runs, plan2 of nothing alive %d" % (
            len(AJ.plan1(("H",))), len(AJ.plan1(("F",))), len(AJ.plan2({}))),
              len(AJ.plan1(("H",))) == 64 and len(AJ.plan1(("F",))) == 19 and AJ.plan2({}) == [])
        r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "alt_job.py"), "plan", "--tracks", "H+F"],
                           capture_output=True, text=True, timeout=300)
        check("(a) command line 'plan --tracks H+F': %s" % r.stdout.strip().splitlines()[-1:],
              not r.returncode and r.stdout.strip().endswith("83 runs before training; 32 at most after it"))
        # (b)
        td = os.path.join(tmp, "decoy")
        os.makedirs(os.path.join(td, "integrators", "scheme"))
        os.makedirs(os.path.join(td, "ml3d"))
        for f in ("integrators/__init__.py", "integrators/scheme/__init__.py", "ml3d/__init__.py"):
            open(os.path.join(td, f), "w").close()
        code = ("import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); import alt_job, alt_train, integrators, ml3d;"
                "from integrators.scheme import hermlocked as HL; from ml3d import features3d as F3;"
                "print(integrators.__file__); print(HL.__file__); print(F3.__file__); print(ml3d.__file__)") % (td, HERE)
        r = subprocess.run([sys.executable, "-B", "-c", code], env=dict(os.environ, PYTHONPATH=td), capture_output=True,
                           text=True, timeout=300)
        out = r.stdout.strip().splitlines()
        check("(b) alt_job / alt_train bind integrators and ml3d to this tree over a decoy: %s %s" % (
            len(out), r.stderr[-300:]), not r.returncode and len(out) == 4 and all(
                os.path.normcase(os.path.abspath(x)).startswith(os.path.normcase(os.path.abspath(SI))) for x in out))
        # (c)
        built = []
        hl0 = AJ.wrap_lock_patch("aa_u0mem:2", built)
        try:
            K = types.SimpleNamespace(build_scheme_class=lambda orig, cls, R3m, prob, **o: R3.RHEM3(
                prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o)))
            HL.patch_nof_core(K, HL.FLAGS_LOCK6)

            class F(object):
                def __new__(cls, prob, **o):
                    return K.build_scheme_class(None, None, R3, prob, **o)
            ns = types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
            sch = TP.march(ns, dict(preset="g10p"), 0.15)[0]
            sm = AP.summary(sch)
            check("(c) wrap_lock_patch: built %d, kind %s, lock installed %s, exit tests %d, start used %d, summary json ok"
                  % (len(built), sch.alt_variant["kind"], getattr(sch, "hl_installed", False),
                     sch.v3cnt.get("r4_exit_tests", 0), sm["cnt"]["used"]),
                  len(built) == 1 and built[0] is sch and sch.alt_variant["kind"] == "aa_u0mem"
                  and sch.eq_variant["kind"] == "aa_u0mem" and getattr(sch, "hl_installed", False)
                  and sch.v3cnt.get("r4_exit_tests", 0) > 0 and sm["cnt"]["used"] > 0 and bool(json.dumps(sm)))
        finally:
            HL.patch_nof_core = hl0
        # (c2) job 30222448: the Anderson-based kinds declare aa_depth / aa_mix to nof's option check; the others nothing
        got = {}
        for v in ("aa_u0mem:2", "aa_u0:2:4", "aa_nn1:1:Fm", "aa:3", "u0mem:1", "rec:1:3", "nn1:F"):
            K = types.SimpleNamespace(declared_overrides=lambda arm, net: {"start_tol"}, build_scheme_class=None,
                                      arm_expect_check=lambda arm, sch: {})
            AP.patch_nof_core(K, v)
            got[v] = sorted(K.declared_overrides("a", 0))
        check("(c2) declared option overrides: %s" % got,
              all(got[v] == ["aa_depth", "aa_mix", "start_tol"] for v in ("aa_u0mem:2", "aa_u0:2:4", "aa_nn1:1:Fm", "aa:3"))
              and all(got[v] == ["start_tol"] for v in ("u0mem:1", "rec:1:3", "nn1:F")))
        ra = dict(a=1)
        idr = AJ.EJ.smoke_errT_absent(dict(ok=False, passes=dict(identical=True), err_T_rel_l2=dict(identical=False),
                                           err_T_scheme_norm=dict(identical=False)), ra, ra)
        check("(c2) step-limited identity: error at T absent in both rows counts as identical (%s); AJ smoke steps %d" % (
            idr["ok"], AJ.SMOKE_STEPS), idr["ok"] and AJ.SMOKE_STEPS == AJ.J.SMOKE_STEPS)
        # (d)
        mod = os.path.join(tmp, "models")
        res = {("F", 0): dict(ok=True, select_loss=-0.2, killed=True, f=dict(median=1.2)),
               ("F", 1): dict(ok=True, select_loss=-0.1, killed=True, f=dict(median=1.1)),
               ("Fm", 0): dict(ok=True, select_loss=-0.9, killed=False, f=dict(median=2.5)),
               ("Fm", 1): dict(ok=False)}
        for (k, s), v in res.items():
            os.makedirs(os.path.join(mod, "%s_s%d" % (k, s)))
            json.dump(v, open(os.path.join(mod, "%s_s%d" % (k, s), "result.json"), "w"))
        ch = AJ.choose(mod)
        p2 = AJ.plan2(ch)
        check("(d) choose: F killed -> no run; Fm seed 0 kept; best %s; plan2 %d runs %s" % (
            ch["best"], len(p2), sorted({p[3] for p in p2})),
              ch["F"] is None and ch["Fm"].endswith("Fm_s0") and ch["best"] == "Fm" and len(p2) == 24
              and {p[3] for p in p2} == {"nn1:Fm", "aa_nn1:1:Fm", "aa_nn1:2:Fm"} and len(ch["table"]) == 4
              and AJ.net_env(ch) == {"ALT_NN1_Fm": ch["Fm"]})
        json.dump(dict(ok=True, select_loss=-1.5, killed=False), open(os.path.join(mod, "F_s1", "result.json"), "w"))
        ch = AJ.choose(mod)
        check("(d) both alive: best = the lowest SELECT loss (%s), plan2 %d runs" % (ch["best"], len(AJ.plan2(ch))),
              ch["best"] == "F" and ch["F"].endswith("F_s1") and len(AJ.plan2(ch)) == 32)
        hl = os.path.join(tmp, "hlp")
        os.makedirs(os.path.join(hl, "done"))
        sm = dict(ok=True, train=dict(F=dict(ok=True, cap_fraction=0.2), Fm=dict(ok=True, cap_fraction=0.2)))
        json.dump(sm, open(os.path.join(hl, "done", "smoke_alt.json"), "w"))
        n4 = AJ.trainers_at_once(hl)
        sm["train"]["Fm"]["cap_fraction"] = 0.45
        json.dump(sm, open(os.path.join(hl, "done", "smoke_alt.json"), "w"))
        check("(d) trainers packed by the smoke's measurement: %d at once when every kind trained inside 0.20 of the card, "
              "%d when one was only measured at 0.45" % (n4, AJ.trainers_at_once(hl)),
              n4 == 4 and AJ.trainers_at_once(hl) == 1 and float(AJ.TRAIN_FRACTION) * 4 <= 0.9)
        # (e)
        import v2_budget as VB
        run = os.path.join(tmp, "hl")
        os.makedirs(os.path.join(run, "data_f"))
        VB.set_budget(run, 1e-6, 0.0)                    # 1 kB of room
        sch = types.SimpleNamespace(fields=None, p=types.SimpleNamespace(norm=lambda a: float(np.linalg.norm(a)), w=None),
                                    led=types.SimpleNamespace(suppress=lambda: __import__("contextlib").nullcontext()))
        rc = AP.Recorder(sch, 1, 5, out=os.path.join(run, "data_f", "fit", "C", "N0100"), budget_run=run,
                         featfn=lambda s_, st: (np.zeros((32, 64)), np.zeros(7), np.ones(1)))
        s = dict(uQ=np.zeros(64), h=0.1)
        got = rc.write(sch, s, np.ones(64), dict(passes=3, nd_last=1e-13), None, 0.1)
        check("(e) budget: the record is not written (%s), the recorder stops, later attempts are not wanted" % (
            (rc.stopped or {}).get("why")), got is None and rc.stopped is not None and rc.n == 0 and not rc.want()
              and not os.path.isdir(os.path.join(run, "data_f", "fit")))
        # (f)
        sl = open(os.path.join(HERE, "alt_gpu.slurm"), encoding="utf-8").read()
        files = [x.strip() for x in open(os.path.join(HERE, "alt_code_files.txt"), encoding="utf-8")
                 if x.strip() and not x.startswith("#")]
        miss = [f for f in files if not os.path.isfile(os.path.join(SI, f))]
        need = ["experiments/S5_3d/alt_arms_20261123/" + f for f in ("alt_job.py", "alt_passes.py", "alt_rec.py",
                                                                      "alt_train.py", "alt_gpu.slurm")] + [
            "experiments/S5_3d/eqerr_20261122/eq_job.py", "experiments/S5_3d/eqerr_20261122/eq_passes.py",
            "experiments/S5_3d/v2_trainer_20261122/v2_budget.py", "ml3d/features3d.py", "ml3d/g7/models.py",
            "integrators/scheme/rhem3.py", "integrators/scheme/hermlocked.py", "experiments/S5_3d/hermlocked/hl_job10.py"]
        check("(f) job script: partition, one L40S, 14-node exclude, requeue, no afterok, alt_job all; code list %d files, "
              "%d missing, %d needed files not listed" % (len(files), len(miss), len([n for n in need if n not in files])),
              "#SBATCH -p mit_normal_gpu" in sl and "#SBATCH --gres=gpu:l40s:1" in sl
              and ("#SBATCH --exclude=" + EXCL + "\n") in sl and "#SBATCH --requeue" in sl and "afterok" not in
              sl.replace("No afterok chains", "") and "alt_job.py all --hl $HL" in sl and "/orcd/pool" not in sl
              and not miss and all(n in files for n in need))
        # (g)
        eqr = os.path.join(DL, "hermes_equal_error_investigation_20261122", "t1d", "eq_runs_merged.csv")
        j5 = os.path.join(DL, "PartII_data_J5_20261120")
        if os.path.isfile(eqr) and os.path.isdir(j5):
            import pandas as pd
            import alt_tables as AT
            e = pd.read_csv(eqr)
            a1 = e[(e.variant == "aa:1") & (e.arm == "herm_lock6")].copy()
            a1["variant"], a1["track"], a1["case"] = "u0mem:1", "H", "TGVk0p2_64"
            g = e[(e.variant == "herm") & (e.arm == "herm_lock6") & (e.N == 260)].copy()
            g["variant"], g["track"], g["case"], g["alt_records"] = "rec:10:24", "Fgen", "TGVk0p2_64", 24
            f = os.path.join(tmp, "alt_runs.csv")
            pd.concat([a1, g], ignore_index=True).to_csv(f, index=False)
            sc, gen = AT.tables(f, eqr, j5)
            x = sc[(sc.variant == "u0mem:1") & (sc.norm == "relative l2")].set_index("against")
            check("(g) tables on the delivered files: against HERM S_eq %.6f (delivered 0.908890), S_acc %.6f; against "
                  "Anderson depth 1 %.6f; %d per-rung rows; record run at 260 identical to HERM %s" % (
                      x.loc["HERM", "S_eq"], x.loc["HERM", "S_acc"], x.loc["Anderson depth 1", "S_eq"],
                      int((sc.norm == "per rung").sum()), bool(gen.identical.all())),
                  abs(x.loc["HERM", "S_eq"] - 0.9088899309408713) < 1e-12 and abs(x.loc["Anderson depth 1", "S_eq"] - 1.0)
                  < 1e-12 and int((sc.norm == "per rung").sum()) == len(a1) and len(gen) == 1 and bool(gen.identical.all()))
        else:
            print("SKIP (g) the delivered 22 Nov folder is not on this machine", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_alt_job: %d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
