"""Write experiments/group_meeting_plots_v2/STATUS.md from what is on disk (and the Slurm queue).

    python gm_status.py [--print]

Per run: priority, data source (archived outputs kept / denser-save re-run), outputs available, animations present with
frame counts and mp4, convergence PNG count, state (done / in progress / re-run needed / plots pending).
"""
import glob
import json
import os
import subprocess
import sys
import time

HOME = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme")
EXP = os.path.join(HOME, "experiments")
GM = os.path.join(EXP, "group_meeting_plots_v2")
RR = os.path.join(GM, "reruns", "cases")
sys.path.insert(0, os.path.join(HOME, "tools"))

P1 = ["TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6",
      "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2",
      "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3"]
P2 = ["SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6", "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6",
      "blast_g1.667_kappa0.216T1_mu1e-6_T01e-3", "blast_g1.25_kappa0.216T3_mu1e-6_T01e-3", "blast_g1.667_kappa0_mu1e-6_T01e-3"]
SHORT = {"TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6": "TGV_k2", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6": "KH_k2",
         "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3": "Q1", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2": "Q10",
         "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3": "baseline blast (C3)", "SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6": "SLABp_k2",
         "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6": "BLOBc_k1", "blast_g1.667_kappa0.216T1_mu1e-6_T01e-3": "K1",
         "blast_g1.25_kappa0.216T3_mu1e-6_T01e-3": "G125", "blast_g1.667_kappa0_mu1e-6_T01e-3": "S (no conduction)",
         "blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3": "C3v", "blast_g1.667_kappa0.0216T3_mu1.008e-2_T01e-3": "C03",
         "blast_g1.667_kappa0.0216T3_mu1e-6_T01e-3": "C03m", "blast_g1.4_kappa0.216T3_mu1e-6_T01e-3": "G140",
         "blast_g1.25_kappa0.768T3_mu1e-6_T01e-3": "G125_b3", "blast_g1.667_kappa0.216const_mu1e-6_T01e-3": "K0",
         "blast_g1.667_kappa0.216T3_mu1e-6_T01e-4": "C3_T0", "blast_g1.667_kappa2.16T1_mu1e-6_T01e-3": "K1_30",
         "blast_g1.667_kappa2.16T3_mu1e-6_T01e-3": "C30",
         "hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7": "P1 10k0",
         "hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7": "P1 k0"}
KEEP = {  # archived cadence kept (Sanaa 2026-09-29: prefer existing fields where the cadence is reasonable)
    "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6__N64_t2.0", "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6__N128_t2.0",
    "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6__N64_t1.0",
    "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6__N128_t1.0",
    "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3__N64_t2.5"}


def n_h5(d):
    fs = glob.glob(os.path.join(d, "output", "**", "domain", "data_*.h5"), recursive=True)
    return len({os.path.basename(f) for f in fs})


def src_dir(gm):
    c, r = gm.split("__")
    s = [p for p in glob.glob(os.path.join(EXP, "*", "cases", c, "runs", r)) if "group_meeting_plots_v2" not in p]
    return s[0] if s else None


def queue():
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", "sanaamz"), "-h", "-o", "%i %j %T"], capture_output=True, text=True).stdout
        return [l.split() for l in out.strip().splitlines() if l.strip()]
    except Exception:
        return []


def main():
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(EXP, "videos_group_meeting", "*__*")))
    q = queue()
    rows = []
    for gm in names:
        case, run = gm.split("__")
        prio = 1 if case in P1 else (2 if case in P2 else 3)
        src = src_dir(gm); n_src = n_h5(src) if src else 0
        rr = os.path.join(RR, case, "runs", run)
        rr_state = "-"
        n_rr = 0
        if gm in KEEP:
            plan = "archived outputs kept (%d)" % n_src
        else:
            plan = "denser-save re-run"
            if os.path.isdir(rr):
                n_rr = n_h5(rr)
                meta = os.path.join(rr, "setup", "run_meta.json")
                st = None
                if os.path.exists(meta):
                    try:
                        st = json.load(open(meta)).get("status")
                    except Exception:
                        st = None
                cs = os.path.join(rr, "setup", "chain_state.json")
                if os.path.exists(cs):
                    try:
                        s = json.load(open(cs)); st = "complete" if s.get("complete") else "chain segment %d" % len(s.get("segments", []))
                    except Exception:
                        pass
                rr_state = (st or "prepared") + ", %d outputs" % n_rr
            else:
                rr_state = "not yet prepared"
        out = os.path.join(GM, gm)
        anims = []
        for mp4 in sorted(glob.glob(os.path.join(out, "animation*.mp4"))):
            tag = os.path.basename(mp4)[len("animation"):-4]
            fr = {"2d": "frames2d", "3d": "frames3d", "_collapse": "frames_collapse"}.get(tag, "frames" + tag)
            nfr = len(glob.glob(os.path.join(out, fr, "*.png")))
            anims.append("%s (%d)" % (tag.strip("_"), nfr))
        nconv = len(glob.glob(os.path.join(out, "convergence", "*.png")))
        gmj = os.path.join(out, "json", "gm_run.json")
        data = "-"
        if os.path.exists(gmj):
            j = json.load(open(gmj)); data = ("re-run" if "/reruns/" in j["data_run_dir"] else "archived") + " %d outputs" % j["n_outputs"]
            if any(v != 0 for v in j.get("returncodes", {}).values()):
                data += " (errors: %s)" % ",".join(k for k, v in j["returncodes"].items() if v)
        running = [x for x in q if gm in " ".join(x)]
        if anims and data.startswith(("re-run", "archived")) and "errors" not in data and (gm in KEEP or data.startswith("re-run")):
            state = "done"
        elif anims:
            state = "interim plots (%s); final pending" % data
        elif gm not in KEEP and n_rr < 60:
            state = "re-run in progress" if os.path.isdir(rr) else "re-run needed"
        else:
            state = "plots pending"
        rows.append((prio, SHORT.get(case, case), gm, plan, rr_state, data, ", ".join(anims) or "-", nconv, state))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    L = ["# group_meeting_plots_v2 — STATUS", "",
         "Updated %s (ORCD).  Folders: `<case>__<run>/` = frames*/ (PNG only), animation*.mp4 (2 fps), convergence/ (PNG), json/." % time.strftime("%Y-%m-%d %H:%M"),
         "Frame count per animation in parentheses.  Data: 're-run' = denser-save re-run (save_dt = t_end/60, same set-up), 'archived' = the run's own outputs.", "",
         "| prio | run | folder | plan | re-run state | data used | animations (frames) | conv. PNG | state |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %d | %s | `%s` | %s | %s | %s | %s | %d | %s |" % r)
    L += ["", "Queue (%d jobs): " % len(q) + ", ".join("%s %s %s" % tuple(x) for x in q[:40])]
    open(os.path.join(GM, "STATUS.md"), "w").write("\n".join(L) + "\n")
    if "--print" in sys.argv:
        print("\n".join(L))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
