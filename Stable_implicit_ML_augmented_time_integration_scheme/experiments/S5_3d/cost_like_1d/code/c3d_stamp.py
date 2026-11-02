"""c3d_stamp.py -- write the sha256 gate lines (between '#SHA-BEGIN (cost_like_1d/code/c3d_stamp.py)' and '#SHA-END') of
c3d.slurm and c3d_smoke_cpu.slurm from the files as they are now (L017: every file the job runs or reads is gated).
    python -B c3d_stamp.py            restamp
    python -B c3d_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
SLURMS = ("c3d.slurm", "c3d_smoke_cpu.slurm", "c3d_reuse.slurm", "c3d_highq.slurm")
BEGIN, END = "#SHA-BEGIN (cost_like_1d/code/c3d_stamp.py)", "#SHA-END"
GATED = [
    "experiments/S5_3d/cost_like_1d/code/c3d.py", "experiments/S5_3d/cost_like_1d/code/c3d_report.py",
    "experiments/S5_3d/cost_like_1d/code/breakeven_core.py", "experiments/S5_3d/cost_like_1d/code/c3d_stages.sh",
    "experiments/S5_3d/cost_like_1d/code/c3d_gaps.py", "experiments/S5_3d/cost_like_1d/code/c3d_recost.py",
    "experiments/S5_3d/cost_like_1d/code/c3d_reuse_stages.sh", "experiments/S5_3d/cost_like_1d/code/c3d_highq_stages.sh",
    "experiments/S5_3d/nn12_job/code/nnj.py",
    "ml3d/nnprice.py", "ml3d/models3d.py",
    "integrators/scheme/rhem3.py", "integrators/scheme/rhem2.py", "integrators/scheme/march3.py",
    "integrators/tools/ledger3d.py", "integrators/tools/cost3d.py", "integrators/tools/prices3d.py",
    "integrators/baseline/rk3.py", "integrators/baseline/ark3.py", "integrators/rhs/jaxfluids_heat.py",
    "integrators/weights/rhem3_Q23.json", "integrators/weights/rhem2_E3.json", "integrators/weights/SHA256.txt",
    "ml3d/__init__.py", "ml3d/fields3d.py", "ml3d/features3d.py", "ml3d/g7/__init__.py", "ml3d/g7/models.py", "ml3d/g7/features.py",
    "ml3d/g7/data.py", "ml3d/g7/families.py",
    "experiments/S5_3d/code/s5_run.py", "experiments/S5_3d/code/e31ctx.py", "experiments/S5_3d/code/kcache.py",
    "experiments/S5_3d/code/ctx16.py",
    # the families' base-case setups (deploy_extra.txt ships them; gated as in the g7port jobs)
    "experiments/P3_physics_variety/shared_code/p3_cases.py",
    "experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/case_KH_k2_64.json",
    "experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/numerical_setup.json",
    "experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/case_TGV_k2_64.json",
    "experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/numerical_setup.json",
    "experiments/P3_physics_variety/cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72/setup/case_SLABp_k2_64.json",
    "experiments/P3_physics_variety/cases/SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6/runs/N64_t0.72/setup/numerical_setup.json",
    "experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/setup/case_10k0_64.json",
    "experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/setup/numerical_setup.json",
]


def sha(rel):
    with open(os.path.join(SI, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def lines():
    return ["chk $D/%s %s" % (g, sha(g)) for g in GATED]


def main(argv):
    check = "--check" in argv
    want = lines()
    bad = 0
    for s in SLURMS:
        p = os.path.join(STUDY, s)
        L = open(p, encoding="utf-8").read().split("\n")
        i, j = L.index(BEGIN), L.index(END)
        if check:
            if L[i + 1:j] != want:
                print("== %s: gates differ from the files" % s)
                bad = 1
            else:
                print("== %s: %d gates ok" % (s, len(want)))
            continue
        L[i + 1:j] = want
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(L))
        print("== %s: %d gated files stamped" % (s, len(want)))
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
