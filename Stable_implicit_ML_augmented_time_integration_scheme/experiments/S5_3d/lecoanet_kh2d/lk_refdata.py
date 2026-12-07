"""lk_refdata.py -- the paper's reference for phase V, GIVEN to the job (never downloaded at run time).
Sanaa 24 Nov: no download by the job; main's ruling 24 Nov: main puts the four Zenodo files on ORCD scratch ONCE
(LK_ZENODO_DIR); lk_valid's stage phase verifies each file's md5 against REF_MD5 below and reduces them
(lk_refreduce.py) into RUN/ref/D2048_dye_N256_N512.npz + .json on the compute node, offline (lk_valid's socket guard is
active), and logs the npz sha256 and the entropy values in RUN/checks/refdata.json; every later segment re-checks the
npz against that logged sha256.
Source: Lecoanet et al. 2016 (MNRAS 455:4274), reference solution, Zenodo record 5803759 (doi 10.5281/zenodo.5803759),
files 5_2048_1_<t>.h5 = Re 1e5, drho / rho0 0, Dedalus 2048 x 4096 modes (stored on 3072 x 6144); md5 from the record's
metadata (read 23 Nov 2026).  P1 bars: lk_phys.P1_BAR (the paper's Fig. 3, digitised).  P3: S_D2048(t) from the reduction
(paper Eq. 5 on the native grid)."""
import hashlib
import json
import os

REF_MD5 = {"5_2048_1_2.h5": "dbf3049e5cb9212cca873c66ccfb576a",
           "5_2048_1_4.h5": "c8673489df4f00da8d5ebb2934d5c494",
           "5_2048_1_6.h5": "5ccb78fe1b98b9c1ddd1911208f14d2c",
           "5_2048_1_8.h5": "04ae3d414f935bc0dd03e38e19a53c7f"}
REF_SIZE = 1511380032
NAME = "D2048_dye_N256_N512"
GRIDS = (256, 512)
TIMES = (2, 4, 6, 8)


def ref_dir():
    """RUN/ref, set by lk_valid (LK_REFDATA_DIR); LK_TEST_REFDATA (laptop tests only, refused in Slurm) = a stand-in npz"""
    t = os.environ.get("LK_TEST_REFDATA")
    if t:
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("lk_refdata: LK_TEST_REFDATA is a laptop-test switch; refused inside Slurm")
        return None
    return os.environ.get("LK_REFDATA_DIR")


def paths():
    t = os.environ.get("LK_TEST_REFDATA")
    if t and not os.environ.get("SLURM_JOB_ID"):
        return t, t + ".json"
    d = ref_dir() or ""
    return os.path.join(d, NAME + ".npz"), os.path.join(d, NAME + ".json")


def check(pinned_sha=None):
    """the reduced file exists, its record says ok, its sha256 equals the record's (and the logged pin when given)"""
    p, j = paths()
    if not os.path.isfile(p):
        return dict(ok=False, why="missing %s" % p)
    got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if os.environ.get("LK_TEST_REFDATA") and not os.environ.get("SLURM_JOB_ID"):
        return dict(ok=True, file=p, sha256=got, test_standin=True)
    try:
        rec = json.load(open(j))
    except (OSError, ValueError):
        return dict(ok=False, why="no record %s" % j)
    want = (rec.get("npz") or {}).get("sha256")
    ok = bool(rec.get("ok") and got == want and (pinned_sha is None or got == pinned_sha))
    return dict(ok=ok, file=p, sha256=got, record_sha256=want, pinned_sha256=pinned_sha, S=rec.get("S"),
                md5=rec.get("md5"))


def load(N, t):
    import numpy as np
    p, _j = paths()
    key = "c_t%s_N%d" % (("%d" % int(round(t))) if abs(t - round(t)) < 1e-9 else ("%.3f" % t).replace(".", "p"), int(N))
    return {"c": np.asarray(np.load(p)[key], dtype=np.float64)}


def S_ref(t):
    _p, j = paths()
    try:
        S = json.load(open(j)).get("S") or {}
    except (OSError, ValueError):
        return None
    return S.get(str(float(t)))
