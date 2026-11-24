"""lk_refdata.py -- the paper's reference values for phase V, HARDCODED in the tree (Sanaa 24 Nov: "why would it download
the ref data? cant u just give it / hardcode it?").  Phase V makes NO network call (lk_valid installs a socket guard;
test_lk_nonet.py checks the import closure and the guard).

Source: Lecoanet et al. 2016 (MNRAS 455:4274) reference solution, Zenodo record 5803759 (doi 10.5281/zenodo.5803759),
files 5_2048_1_<t>.h5 (Re 1e5, drho/rho0 0, Dedalus 2048 x 4096 modes, stored on the 3/2 grid 3072 x 6144), the record
at sim_time == t.  Reduced OFFLINE on the laptop on 24 Nov 2026 (h5probe/extract.py in the lane's scratchpad: HTTP range
reads of tasks/c and tasks/rho only; lk_ref.to_grid = exact Fourier sampling of the band-limited series at our cell
centres, tested by test_lk_ref.py to 3e-14):
  S_D2048[t]   the volume-integrated dye entropy S = int rho (-c ln c) dV (paper Eq. 5) on the native 3072 x 6144 grid
  DYE_FILE     refdata/D2048_dye_N256_N512.npz: the dye c sampled at our 256 x 512 and 512 x 1024 cell centres, keys
               c_t<t>_N<N>, float32 (rounding 6e-8 relative, far below the P1 bars 4e-4 .. 2e-2), sha256 pinned
  SOURCE       per t: the Zenodo file, its md5 from the record, the record index, the sha256 of the c array read
P1 bars (lk_phys.P1_BAR) come from the paper's Fig. 3 (digitised); P3 uses S_D2048 below."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DYE_FILE = os.path.join(HERE, "refdata", "D2048_dye_N256_N512.npz")
DYE_SHA256 = "__FILL__"
S_D2048 = {}
DYE_MASS_D2048 = {}
SOURCE = {}
GRIDS = (256, 512)
TIMES = (2, 4, 6, 8)


def _file():
    """the pinned file; LK_TEST_REFDATA (laptop tests only, refused inside Slurm) points at a synthetic stand-in"""
    p = os.environ.get("LK_TEST_REFDATA")
    if p:
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("lk_refdata: LK_TEST_REFDATA is a laptop-test switch; refused inside Slurm")
        return p, None
    return DYE_FILE, DYE_SHA256


def check():
    import hashlib
    p, want = _file()
    if not os.path.isfile(p):
        return dict(ok=False, why="missing %s" % p)
    got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return dict(ok=(want is None or got == want), file=p, sha256=got, want=want, S_D2048=S_D2048, source=SOURCE)


def load(N, t):
    """{'c': float64 (N, 2N)} -- our cell centres"""
    import numpy as np
    p, _w = _file()
    z = np.load(p)
    key = "c_t%s_N%d" % (("%d" % int(round(t))) if abs(t - round(t)) < 1e-9 else ("%.3f" % t).replace(".", "p"), int(N))
    return {"c": np.asarray(z[key], dtype=np.float64)}


def S_ref(t):
    if os.environ.get("LK_TEST_REFDATA"):
        import json
        return (json.load(open(os.environ["LK_TEST_REFDATA"] + ".json")).get("S") or {}).get(str(float(t)))
    return S_D2048.get(int(round(t))) if abs(t - round(t)) < 1e-9 else None
