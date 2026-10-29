"""g7_stamp.py -- write the sha256 gate lines (between #SHA-BEGIN and #SHA-END) of the job slurms (SLURMS) and
from the files as they are now (L017: the run refuses any deployed file whose bytes differ).  Run after
any change to a gated file, before the commit / deploy:   python -B experiments/S5_3d/g7port/job/g7_stamp.py
--check: verify instead of writing (exit 1 on a mismatch or a CR byte).
--only <slurm> (repeatable; 28 Oct): stamp / check only these slurms -- the Job 2 fixes restamp g7port_job2_train.slurm
and leave g7port_job1_data.slurm (and the smokes) byte-identical: they are the gates of the code ORCD Job 1 runs (48ad6384).
29 Oct (FD rule v2): restamp with --only g7port_job2_train.slurm --only g7port_job1_regate.slurm; g7port_job1_data.slurm
keeps its 48ad6384 pins (the historical Job 1 record: it is stale against HEAD by design)."""
import hashlib
import os
import sys

JOB = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(JOB))))
SLURMS = ["g7port_job1_data.slurm", "g7port_job2_train.slurm", "g7port_smoke_cpu.slurm", "g7port_smoke_gpu.slurm",
          "g7port_job1_regate.slurm"]      # 29 Oct: the CPU re-gate of Job 1 under FD rule v2 (LOG.md section 32)
GATED = ["experiments/S5_3d/g7port/job/g7port_stages.sh",
         "ml3d/g7/__init__.py", "ml3d/g7/features.py", "ml3d/g7/models.py", "ml3d/g7/data.py", "ml3d/g7/train.py",
         "ml3d/g7/validate.py", "ml3d/g7/init_dil2t_c23_o5_d3_seed0.npz", "ml3d/__init__.py", "ml3d/fields3d.py", "ml3d/features3d.py", "ml3d/toy3d.py",
         "integrators/scheme/rhem3.py", "integrators/scheme/rhem2.py", "integrators/scheme/march3.py",
         "integrators/tools/ledger3d.py", "integrators/rhs/jaxfluids_heat.py",
         "integrators/weights/rhem3_Q23.json", "integrators/weights/rhem2_E3.json", "integrators/weights/SHA256.txt",
         "experiments/S5_3d/code/s5_run.py", "experiments/S5_3d/code/e31ctx.py", "experiments/S5_3d/code/kcache.py",
         # the families (Sanaa 27 Oct, ruling 1(a)): the builder, the separable init, the context builder, RK3, the base cases
         "ml3d/g7/families.py", "ml3d/g7/init_dil2t_sep_c23_o5_seed0.npz", "experiments/S5_3d/code/ctx16.py",
         "integrators/baseline/rk3.py", "experiments/P3_physics_variety/shared_code/p3_cases.py"] + [
    "experiments/%s/cases/%s/runs/%s/setup/%s" % (lane, case, run, f)
    for lane, case, run, cj in (
        ("P3_physics_variety", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "N64_t2.0", "case_KH_k2_64.json"),
        ("P3_physics_variety", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "N64_t4.5", "case_TGV_k2_64.json"),
        ("P3_physics_variety", "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6", "N64_t0.72", "case_SLABp_k2_64.json"),
        ("P1_hotspots_thermal_wave", "hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7", "N64_t2.0",
         "case_10k0_64.json"))
    for f in (cj, "numerical_setup.json")]
BEGIN = "#SHA-BEGIN (g7port/job/g7_stamp.py)"


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def lines_now():
    return ["chk $D/%s %s" % (g, sha(os.path.join(ROOT, g))) for g in GATED]


def main(check=False, only=None):
    bad = 0
    slurms = SLURMS if not only else [s for s in SLURMS if s in only]
    if only and len(slurms) != len(set(only)):
        raise SystemExit('--only: unknown slurm in %s (offered: %s)' % (only, SLURMS))
    for g in GATED + ["experiments/S5_3d/g7port/job/" + s for s in SLURMS]:
        with open(os.path.join(ROOT, g), "rb") as fh:
            if g.endswith((".py", ".sh", ".slurm")) and b"\r" in fh.read():     # scripts only (data files: bytes as committed)
                print("CR byte in", g)
                bad += 1
    want = lines_now()
    for s in slurms:
        p = os.path.join(JOB, s)
        with open(p, encoding="utf-8") as fh:
            L = fh.read().split("\n")
        i, j = L.index(BEGIN), L.index("#SHA-END")
        if check:
            if L[i + 1:j] != want:
                print("STALE gates in", s)
                bad += 1
            continue
        L[i + 1:j] = want
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(L))
        print("stamped %d gates into %s" % (len(want), s))
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main("--check" in a, [a[i + 1] for i, x in enumerate(a) if x == "--only"]))
