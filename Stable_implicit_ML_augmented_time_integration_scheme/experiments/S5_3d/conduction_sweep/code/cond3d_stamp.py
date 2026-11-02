"""cond3d_stamp.py -- write the sha256 gate lines of cond3d.slurm (between '#SHA-BEGIN (conduction_sweep/code/cond3d_stamp.py)'
and '#SHA-END') from the files as they are now (L017: every file the job runs, imports or reads is gated).
    python -B cond3d_stamp.py            restamp
    python -B cond3d_stamp.py --check    exit 1 when a gate line differs from the file on disk"""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(STUDY)))
SLURM = os.path.join(STUDY, "cond3d.slurm")
BEGIN, END = "#SHA-BEGIN (conduction_sweep/code/cond3d_stamp.py)", "#SHA-END"
KH = "experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/setup/"
TGV = "experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/"
GATED = [
    # this study
    "experiments/S5_3d/conduction_sweep/code/cond3d.py", "experiments/S5_3d/conduction_sweep/code/cond3d_report.py",
    "experiments/S5_3d/conduction_sweep/code/cond3d_stages.sh",
    # the reused cost machinery (branch cost3d-like-1d, e358c11c) and what it imports
    "experiments/S5_3d/cost_like_1d/code/c3d.py", "experiments/S5_3d/cost_like_1d/code/breakeven_core.py",
    "experiments/S5_3d/code/s5_run.py", "experiments/S5_3d/code/e31ctx.py", "experiments/S5_3d/code/kcache.py",
    "experiments/S5_3d/code/ctx16.py",
    "integrators/scheme/rhem3.py", "integrators/scheme/rhem2.py", "integrators/scheme/march3.py",
    "integrators/tools/ledger3d.py", "integrators/tools/cost3d.py", "integrators/tools/prices3d.py",
    "integrators/baseline/rk3.py", "integrators/rhs/jaxfluids_heat.py",
    "integrators/weights/rhem3_Q23.json", "integrators/weights/rhem2_E3.json", "integrators/weights/SHA256.txt",
    "ml3d/__init__.py", "ml3d/fields3d.py", "ml3d/features3d.py", "ml3d/g7/__init__.py", "ml3d/g7/models.py",
    "ml3d/g7/features.py", "ml3d/g7/data.py", "ml3d/g7/families.py",
    # the case builders' inputs (deploy_extra.txt ships them)
    "experiments/P3_physics_variety/shared_code/p3_cases.py",
    KH + "case_KH_k2_64.json", KH + "numerical_setup.json", TGV + "case_TGV_k2_64.json", TGV + "numerical_setup.json",
    # package markers of the imported packages
    "integrators/__init__.py", "integrators/scheme/__init__.py", "integrators/rhs/__init__.py",
    "integrators/baseline/__init__.py",
]
# files the job imports from the MAIN experiments tree on ORCD ($MAIN/experiments = INTEGRATORS_EXPERIMENTS; not in the deploy
# payload): the operators of the 3-D context (ctx16._paths: E6 / E17 code) and the heat preconditioner (jaxfluids_heat ->
# x3_heatpc).  Gated against the laptop main tree's bytes (C3D_MAIN_EXPERIMENTS or the default path below).  Their deeper
# transitive imports (E2 / E3 / KB helpers loaded by e6_core) are not gated (as in every earlier S5 job).
MAIN_GATED = ["E6_scheme_ml_free/code/e6_core.py", "E6_scheme_ml_free/code/e6_scheme.py",
              "E17_tgv_linear_weights/code/e17_gpu.py", "X3_numerics_lane/code/item1_heatpc/x3_heatpc.py"]
MAIN_EXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))


def sha(rel):
    with open(os.path.join(SI, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# the ORCD main tree's bytes where they differ from the laptop main tree (read on ORCD 1 Nov, dry run of 8fbb5afd): e17_gpu.py
# there is NEWER (record-only additions: the E17 job-order fix of 9 Oct and the poly_tests gate of 8 Oct); its
# register_upwind5, the only function ctx16 uses, is the same.  The job gates the bytes it actually imports.
ORCD_SHA = {"E17_tgv_linear_weights/code/e17_gpu.py": "662573612bdbb87dc62da00dd1624fddec4eb3e49b0e329553e12efbd78da524"}


def lines():
    out = ["chk $D/%s %s" % (g, sha(g)) for g in GATED]
    for g in MAIN_GATED:
        if g in ORCD_SHA:
            out.append("chk $MAIN/experiments/%s %s" % (g, ORCD_SHA[g]))
            continue
        with open(os.path.join(MAIN_EXP, g), "rb") as fh:
            out.append("chk $MAIN/experiments/%s %s" % (g, hashlib.sha256(fh.read()).hexdigest()))
    return out


def main(argv):
    want = lines()
    L = open(SLURM, encoding="utf-8").read().split("\n")
    i, j = L.index(BEGIN), L.index(END)
    if "--check" in argv:
        ok = L[i + 1:j] == want
        print("== cond3d.slurm: %s" % ("%d gates ok" % len(want) if ok else "gates differ from the files"))
        return 0 if ok else 1
    L[i + 1:j] = want
    with open(SLURM, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("== cond3d.slurm: %d gated files stamped" % len(want))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
