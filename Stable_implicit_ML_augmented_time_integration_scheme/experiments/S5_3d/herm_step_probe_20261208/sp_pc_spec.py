"""sp_pc_spec.py -- HERM step probe, former Part C (PROBE_SPEC 8 Dec, section 5 Part C; measurement only): the
paper-anchored campaign cases above their largest campaign step, from a STORED developed state.  PURE PYTHON.

Cases (spec table, Part C):
  3-D Johnsen TGV A1..A5 (64^3), start = the campaign's stored state at t = 2, span 0.5, dt 2.5e-3 / 2.8e-3 / 3.1e-3
      -> whole step counts N = 200 / 179 / 161 (dt = 0.5 / N = 2.5000e-3 / 2.7933e-3 / 3.1056e-3; declared change from
      the spec's values: 0 %, -0.24 %, +0.18 %).
  2-D Lecoanet drho/rho0 = 1, C0 and C1 (256 x 512 x 5), start = the stored state at t = 4, span 0.2,
      dt 4.2e-4 / 4.6e-4 / 5.0e-4 -> N = 476 / 435 / 400 (dt = 0.2 / N = 4.2017e-4 / 4.5977e-4 / 5.0000e-4;
      +0.04 %, -0.05 %, 0 %).
Start state (lead's rule): the reference leg's state at the start time if present, else the finest HERM rung's.
  A1..A5: ref_h2 (SSP-RK3 at h/2, the most accurate stored state) state_t2.npy.
  C0: ref_h2 state_t4.npy.   C1: ref_h2 reached only t = 2 at pin time (8 Dec 17:20 EST) -> HERM rung2 (CFL 0.25)
      state_t4.npy (HERM lock6, exit rule ON: every seg start.json live.ok, flags_are_lock6, budget 19).
  Every pin is the file's sha256 taken on ORCD 8 Dec; the stage refuses any other bytes.
Scheme context of a probe run = the SOURCE run's meta (coef, nu, K, h_rk3, flux_d, lambda_max) and norm_w.npy (sha) --
identical to every campaign HERM rung of the case (checked for A1..A5 and C0: same flux_d, h_rk3, norm_w sha) -- so a
probe run is pa_run's own RESUME path from that state, at the probe's dt.
Order within a case (spec): the three dt from the SMALLEST; if more than half of the steps of the first (smallest dt)
fall back, the case stops there.  Reference: HERM at dt_min / 4 (N_ref = 4 N_max), same start, same span; second leg
at dt_min / 8 for A3 and C0."""
import os

ORCD_PA = "/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm"
SRC_ROOT = {3: os.environ.get("PC_SRC_3D", ORCD_PA + "/campaign_3d_2"),
            2: os.environ.get("PC_SRC_2D", ORCD_PA + "/campaign_2d_2")}
SRC_TREE = "c74a35ca75d8945260efd3e1dbde9576bb353f07"           # TREE_pa.txt of both campaign RUNs
SCALED_SHA = "5b0352a9ee3cc0e28ca735a5180cfe1e736188c38bd415e990ef7eb03d2a46b0"   # campaign_{2d,3d}_2/scaled.json

FAM = {3: dict(t0=2.0, span=0.5, N=(200, 179, 161), dt_spec=(2.5e-3, 2.8e-3, 3.1e-3)),
       2: dict(t0=4.0, span=0.2, N=(476, 435, 400), dt_spec=(4.2e-4, 4.6e-4, 5.0e-4))}

# (case, dim, source run, state file, sha256, why)
START = {
    "A1": (3, "ref_h2", "state_t2.npy", "fad9d6eefca3948cacb73ebff456fdb7751f8357d1b6bb8b16c608d7bbb551b9", "ref leg h/2"),
    "A2": (3, "ref_h2", "state_t2.npy", "d4d2f0245421414ef3f4aa4c3543bc885c60b176e39eb90a500185556b2939b9", "ref leg h/2"),
    "A3": (3, "ref_h2", "state_t2.npy", "c3c5772f6eaf4ba6a84d43c7635a077ea6cc0f6442b60aafb599ae8ed6612d4b", "ref leg h/2"),
    "A4": (3, "ref_h2", "state_t2.npy", "777efeb999ed48699b32a226cacf2e2d4ed648dea069bf2330c2417c2a808c06", "ref leg h/2"),
    "A5": (3, "ref_h2", "state_t2.npy", "154d02145d8336d57314d4025c35723ecff3a20636c6146f4aaddc3d299db4e4", "ref leg h/2"),
    "C0": (2, "ref_h2", "state_t4.npy", "6b732020e22f72042335c0caf0396f06374d6c49bdcffcd31360e33da5b85283", "ref leg h/2"),
    "C1": (2, "rung2", "state_t4.npy", "56ee63dbe9bfeb9acc4e54fcd6fdaa5f63d684fbfea5074259fd58421f00d6db",
           "ref_h2 had no t = 4 state at pin time; finest HERM rung with one = rung2 (CFL 0.25), exit rule ON"),
}
REF2 = ("A3", "C0")                         # the second reference leg (dt_min / 8), one case per dimension
ORDER = ("C0", "C1", "A3", "A1", "A2", "A4", "A5")
FALLBACK_STOP = 0.5                         # more than half of the steps fall back at the first dt -> the case stops


def cases():
    keep = [c for c in os.environ.get("PC_CASES", "").split(",") if c]
    bad = [c for c in keep if c not in ORDER]
    if bad:
        raise SystemExit("sp_pc_spec: PC_CASES %s not in %s" % (bad, ORDER))
    return tuple(c for c in ORDER if not keep or c in keep)


def dim(cid):
    return START[cid][0]


def fam(cid):
    return FAM[dim(cid)]


def src_dir(cid):
    return os.path.join(SRC_ROOT[dim(cid)], "runs", cid, START[cid][1])


def probe_N(cid):
    """the probe step counts, smallest dt first"""
    return tuple(sorted(fam(cid)["N"], reverse=True))


def runs(cid):
    """[(N, leg)]: probes (smallest dt first), the reference at dt_min/4, the second leg at dt_min/8 (A3, C0)"""
    nmax = max(fam(cid)["N"])
    out = [(n, "probe") for n in probe_N(cid)] + [(4 * nmax, "ref")]
    if cid in REF2:
        out.append((8 * nmax, "ref2"))
    return out


def n_out(N, cid):
    """the checkpoint cadence (steps): the largest divisor of the end's global step index K_end = (t0 + span) / dt that
    is <= N / 10, so pa_run's outputs() lands a checkpoint (and the end-state save) exactly on the span's end"""
    f = fam(cid)
    k_end = int(round((f["t0"] + f["span"]) * N / f["span"]))
    best = 1
    for d in range(1, max(1, N // 10) + 1):
        if k_end % d == 0:
            best = d
    return best


def task(cid, N):
    return "pc:%s:%d" % (cid, N)


def tparse(t):
    _, cid, n = t.split(":")
    return cid, int(n)


def tdir(out, t):
    cid, n = tparse(t)
    return os.path.join(out, "runs", cid, "N%d" % n)


def leg_of(cid, N):
    return dict((n, lg) for n, lg in runs(cid))[N]
