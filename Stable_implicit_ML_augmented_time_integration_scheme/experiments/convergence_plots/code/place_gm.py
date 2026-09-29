"""Copy the convergence PNGs into the group-meeting folders (part C of the 2026-09-28 request).

experiments/videos_group_meeting/<case>__<run>/convergence/  (PNG only; the mp4 files are not touched)
  grid plots  -> the finest-grid run folder of the case (N128, Q10 N128_t1.1, BLOBc N256_t0.6)
  step plots  -> the N64 run folder of the case E3 ran (C3b/C3bp -> the baseline blast N64 folder)
  T1 (HIT), K0 (no group-meeting folder) and the B2 summary -> videos_group_meeting/_step_size_summary/
Every copy is sha256-checked; the manifest (dst relative path -> sha256) is written to
experiments/convergence_plots/gm_manifest.json (NOT into a PNG folder).  mp4 count/bytes are checked unchanged.
"""
import glob
import hashlib
import json
import os
import shutil
import sys

BASE = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme")
EXP = os.path.join(BASE, "experiments")
GM = os.path.join(EXP, "videos_group_meeting")
CP = os.path.join(EXP, "convergence_plots")

GRID = {  # case -> finest run folder
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2": "N128_t1.1",
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3": "N128_t1.2",
    "blast_g1.667_kappa0.216T1_mu1e-6_T01e-3": "N128_t1.2",
    "blast_g1.25_kappa0.216T3_mu1e-6_T01e-3": "N128_t1.2",
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3": "N128_t1.2",
    "blast_g1.667_kappa0_mu1e-6_T01e-3": "N128_t1.2",
    "hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7": "N128_t2.0",
    "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6": "N128_t4.5",
    "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6": "N128_t2.0",
    "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6": "N128_t0.72",
    "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6": "N256_t0.6",
}
STEP = {  # step_size/<sub> -> group-meeting folder name (None = _step_size_summary)
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3": "N64_t1.2",
    "blast_g1.667_kappa0.216T1_mu1e-6_T01e-3": "N64_t1.2",
    "blast_g1.25_kappa0.216T3_mu1e-6_T01e-3": "N64_t1.2",
    "blast_g1.667_kappa0_mu1e-6_T01e-3": "N64_t1.2",
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3": "N64_t1.2",
    "blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3": "N64_t1.2",
    "hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7": "N64_t2.0",
    "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6": "N64_t4.5",
    "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6": "N64_t2.0",
    "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6": "N64_t0.72",
    "blast_g1.667_kappa0.216const_mu1e-6_T01e-3": None,   # K0: no group-meeting folder
    "T1_HIT": None,
    "_summary": None,
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def mp4_state():
    fs = sorted(glob.glob(os.path.join(GM, "**", "*.mp4"), recursive=True))
    return len(fs), sum(os.path.getsize(f) for f in fs)


def main():
    before = mp4_state()
    jobs = []
    for case, run in GRID.items():
        dst = os.path.join(GM, f"{case}__{run}")
        if not os.path.isdir(dst):
            raise SystemExit(f"missing group-meeting folder {dst}")
        pngs = sorted(glob.glob(os.path.join(CP, "grid", case, "png", "*.png")))
        if not pngs:
            raise SystemExit(f"no grid PNGs for {case}")
        jobs += [(p, dst) for p in pngs]
    for sub, run in STEP.items():
        if run is None:
            dst = os.path.join(GM, "_step_size_summary")
        else:
            dst = os.path.join(GM, f"{sub}__{run}")
            if not os.path.isdir(dst):
                raise SystemExit(f"missing group-meeting folder {dst}")
        pngs = sorted(glob.glob(os.path.join(CP, "step_size", sub, "png", "*.png")))
        if not pngs:
            raise SystemExit(f"no step PNGs for {sub}")
        jobs += [(p, dst) for p in pngs]
    man = {}
    for src, dst in jobs:
        d = os.path.join(dst, "convergence") if not dst.endswith("_step_size_summary") else dst
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, os.path.basename(src))
        if os.path.exists(out) and sha(out) != sha(src):
            print("overwrite (changed)", out)
        shutil.copyfile(src, out)
        a, b = sha(src), sha(out)
        if a != b:
            raise SystemExit(f"sha mismatch {out}")
        man[os.path.relpath(out, GM)] = a
    # PNG-only check of every folder written
    for d in {os.path.dirname(os.path.join(GM, k)) for k in man}:
        bad = [f for f in os.listdir(d) if not f.endswith(".png")]
        if bad:
            raise SystemExit(f"non-PNG files in {d}: {bad}")
    after = mp4_state()
    if before != after:
        raise SystemExit(f"mp4 state changed {before} -> {after}")
    per = {}
    for k in man:
        per.setdefault(os.path.dirname(k), 0)
        per[os.path.dirname(k)] += 1
    json.dump(dict(files=man, per_folder=per, mp4_before=before, mp4_after=after),
              open(os.path.join(CP, "gm_manifest.json"), "w"), indent=1)
    for k, v in sorted(per.items()):
        print(f"{v:3d}  {k}")
    print(f"TOTAL {len(man)} PNG in {len(per)} folders; mp4 unchanged {after}")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
