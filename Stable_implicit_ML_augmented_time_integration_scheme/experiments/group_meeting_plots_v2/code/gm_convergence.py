"""Convergence figures of the group-meeting set (RK3 only, Sanaa 2026-09-29) -> group_meeting_plots_v2/<case>__<run>/convergence/.

1. grid convergence 64^3 vs 128^3 (RK3 adaptive runs): the existing experiments/convergence_plots/grid/<case>/png/*.png
   (made by convergence_plots/code/grid_plots.py, runplots conventions) copied, sha256-verified, into the finest-grid
   folder of the case (mapping of convergence_plots/code/place_gm.py).
2. step-size convergence, E3 fixed-step RK3 ladders: the existing convergence_plots/step_size/<case>/png/*.png (B1,
   step_plots.py: RK3 ladder errors, RK3 h_RK3 and RK3_top3 h_acc marks) copied into the N64 folder of the case.  The
   B2 summary (it carries the BDF4 gain) and T1_HIT (no group-meeting run folder) are NOT copied (RK3 only).
3. the animplots convergence figure (error vs h with the slope-3 triangle) from E3 results/ladder.csv, one per E3 case
   and ladder spec, population "full", into the same N64 folder: convergence_RK3_<E3 case>_sKK.png.
Every folder written holds PNG only; the manifest goes to group_meeting_plots_v2/json/convergence_manifest.json.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

HOME = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme")
EXP = os.path.join(HOME, "experiments")
GM = os.path.join(EXP, "group_meeting_plots_v2")
CP = os.path.join(EXP, "convergence_plots")
HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = os.path.join(EXP, "E3_step_size_resolution", "results", "ladder.csv")

GRID = {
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
GRID_ALSO = {   # grid PNGs also into other run folders of the case that would otherwise get no convergence figure (2026-09-30)
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2": ["N64_t1.2"],           # Q10: not in E3 CASEMAP
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3": ["N64_t2.5"],                             # C3 long run (archived)
    "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6": ["N64_t1.0", "N128_t1.0"],   # BLOBc: not in E3
}
STEP = {   # convergence_plots/step_size/<case> -> N64 run folder
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3": "N64_t1.2",
    "blast_g1.667_kappa0.216T1_mu1e-6_T01e-3": "N64_t1.2",
    "blast_g1.25_kappa0.216T3_mu1e-6_T01e-3": "N64_t1.2",
    "blast_g1.667_kappa0_mu1e-6_T01e-3": "N64_t1.2",
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3": "N64_t1.2",
    "blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3": "N64_t1.2",
    "blast_g1.667_kappa0.216const_mu1e-6_T01e-3": "N64_t1.2",
    "hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7": "N64_t2.0",
    "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6": "N64_t4.5",
    "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6": "N64_t2.0",
    "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6": "N64_t0.72",
}
E3CASE = {   # E3 case id -> (family, case, N64 run)   (convergence_plots/code/step_plots.py CASEMAP)
    "Q1": ("P2_point_explosion", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3", "N64_t1.2"),
    "K1": ("P2_point_explosion", "blast_g1.667_kappa0.216T1_mu1e-6_T01e-3", "N64_t1.2"),
    "G125": ("P2_point_explosion", "blast_g1.25_kappa0.216T3_mu1e-6_T01e-3", "N64_t1.2"),
    "S": ("P2_point_explosion", "blast_g1.667_kappa0_mu1e-6_T01e-3", "N64_t1.2"),
    "C3b": ("P2_point_explosion", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", "N64_t1.2"),
    "C3bp": ("P2_point_explosion", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3", "N64_t1.2"),
    "K0": ("P2_point_explosion", "blast_g1.667_kappa0.216const_mu1e-6_T01e-3", "N64_t1.2"),
    "C3v": ("P2_point_explosion", "blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3", "N64_t1.2"),
    "P1": ("P1_hotspots_thermal_wave", "hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7", "N64_t2.0"),
    "TGV": ("P3_physics_variety", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "N64_t4.5"),
    "KH": ("P3_physics_variety", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "N64_t2.0"),
    "SLAB": ("P3_physics_variety", "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6", "N64_t0.72"),
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    man = {}
    for table, sub in ((GRID, "grid"), (GRID_ALSO, "grid"), (STEP, "step_size")):
        for case, run in [(c, r) for c, rr in table.items() for r in (rr if isinstance(rr, list) else [rr])]:
            dst = os.path.join(GM, f"{case}__{run}", "convergence")
            os.makedirs(dst, exist_ok=True)
            pngs = sorted(glob.glob(os.path.join(CP, sub, case, "png", "*.png")))
            if not pngs:
                raise SystemExit(f"no {sub} PNGs for {case}")
            for p in pngs:
                out = os.path.join(dst, os.path.basename(p))
                shutil.copyfile(p, out)
                if sha(p) != sha(out):
                    raise SystemExit(f"sha mismatch {out}")
                man[os.path.relpath(out, GM)] = dict(sha256=sha(out), source=os.path.relpath(p, EXP))
    import csv
    cases = sorted({r["case"] for r in csv.DictReader(open(LADDER))})
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.path.join(HOME, "tools"), PYTHONDONTWRITEBYTECODE="1")
    for cid in cases:
        if cid not in E3CASE:
            print("E3 case without a group-meeting run folder, skipped:", cid)
            continue
        fam, case, run = E3CASE[cid]
        dst = os.path.join(GM, f"{case}__{run}", "convergence")
        os.makedirs(dst, exist_ok=True)
        out = os.path.join(dst, f"convergence_RK3_{cid}.png")
        r = subprocess.run([sys.executable, "-m", "animplots.convergence", "--ladder", LADDER, "--case", cid,
                            "--run-dir", os.path.join(EXP, fam, "cases", case, "runs", run), "--out", out, "--orders", "3"],
                           cwd=HERE, env=env, capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr.strip()[-2000:])
        if r.returncode != 0:
            raise SystemExit(f"convergence figure failed for {cid}")
        for ln in r.stdout.split():
            if ln.endswith(".png") and os.path.exists(ln):
                man[os.path.relpath(ln, GM)] = dict(sha256=sha(ln), source="E3 results/ladder.csv (animplots.convergence)")
    for d in {os.path.dirname(os.path.join(GM, k)) for k in man}:
        bad = [f for f in os.listdir(d) if not f.endswith(".png")]
        if bad:
            raise SystemExit(f"non-PNG files in {d}: {bad}")
    os.makedirs(os.path.join(GM, "json"), exist_ok=True)
    json.dump(man, open(os.path.join(GM, "json", "convergence_manifest.json"), "w"), indent=1)
    print("TOTAL", len(man), "convergence PNG")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
