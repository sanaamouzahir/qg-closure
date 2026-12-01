"""lk_mg.py -- the x-y multigrid preconditioner (ruling 1, 23 Nov): the locked heat-solve preconditioner of
experiments/X3_numerics_lane/code/item1_heatpc/x3_heatpc.py with SEMI-coarsening in x and y only (z kept at every level),
so it accepts the thin periodic slab Nx x 2Nx x 5.  Everything else is x3's, by reference (not copied): the level
operator A2 (7-point flux form), its diagonal, damped Jacobi (MG_OMEGA, MG_NU), the coarsest-level sweeps
(MG_COARSE_SWEEPS), MG_FINE_OP 'S2', the per-axis transfer kernels restrict1 / prolong1, the face average MG_FACE_AVG,
the coarsest size MG_NC (now on min(Nx, Ny)), GMRES (rhs/jaxfluids_heat._gmres_right) and its stop rule.
Changed, and only these: build_levels (x, y halved; z faces averaged over the 2 x 2 x-y fine faces, x / y faces over
their 2 transverse fine faces in the other coarsened axis), restrict / prolong (axes 0 and 1 only).
install() swaps the three names in the x3_heatpc module object (the GPU kernel jax_kernels.mg_M and vcycle read them as
module globals at trace time) and clears x3's kernel cache; the file x3_heatpc.py is unchanged (sha 3151edd6...).
It is installed identically for HERM, ARK3 and ARK4 (all three reach the solves through rhs/jaxfluids_heat.L3D).
Backend-generic (numpy / jax.numpy via xp); pure python at import."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
# the SAME x3_heatpc that rhs/jaxfluids_heat.L3D imports: experiments_dir() = env INTEGRATORS_EXPERIMENTS (the ORCD jobs'
# experiments overlay), else this tree's experiments/
X3D = os.path.join(os.environ.get("INTEGRATORS_EXPERIMENTS") or os.path.join(SI, "experiments"), "X3_numerics_lane",
                   "code", "item1_heatpc")
X3_SHA = "3151edd6f28a0f2089dc71e6e0de1c55f87f0435c17d8a2d6275a65d6dafd15f"
AXES = (0, 1)
STATE = {"installed": False, "orig": None}


def x3():
    if X3D not in sys.path:
        sys.path.append(X3D)
    import x3_heatpc as X
    assert os.path.realpath(os.path.dirname(X.__file__)) == os.path.realpath(X3D), (X.__file__, X3D)
    return X


def restrict_xy(xp, f):
    X = x3()
    for a in AXES:
        f = X.restrict1(xp, f, a)
    return f


def prolong_xy(xp, c):
    X = x3()
    for a in AXES:
        c = X.prolong1(xp, c, a)
    return c


def coarsen_cell_xy(xp, D):
    n = D.shape
    return D.reshape(n[0] // 2, 2, n[1] // 2, 2, n[2]).mean(axis=(1, 3))


def coarsen_face_xy(xp, k, a, avg):
    """coarse face I+1/2 of axis a: for a in (x, y) the fine face 2I+1 of that axis; then the fine faces on it are
    combined pairwise along every OTHER coarsened axis (x / y faces: 2 fine faces; z faces: the 2 x 2 x-y fine faces)"""
    X = x3()
    if a in AXES:
        k = k[X._sl(a, 1)]
    for b in AXES:
        if b != a:
            k0, k1 = k[X._sl(b, 0)], k[X._sl(b, 1)]
            k = 0.5 * (k0 + k1) if avg == "arith" else 2.0 * k0 * k1 / (k0 + k1)
    return k


def nlev_xy(shape, nc=None):
    X = x3()
    nc = X.MG_NC if nc is None else nc
    m, k = min(int(shape[0]), int(shape[1])), 1
    while m > nc:
        m //= 2
        k += 1
    return k


def build_levels_xy(xp, kf, D, dx, nc=None, avg=None):
    X = x3()
    nc = X.MG_NC if nc is None else nc
    avg = X.MG_FACE_AVG if avg is None else avg
    assert avg in ("arith", "harm"), avg
    n = tuple(D.shape)
    assert len(n) == 3, ("lk MG: 3-D array required", n)
    m = min(n[0], n[1])
    assert max(n[0], n[1]) % m == 0, ("lk MG: Nx, Ny must be multiples of min(Nx, Ny)", n)
    while m > nc:
        assert n[0] % 2 == 0 and n[1] % 2 == 0 and m % 2 == 0, ("lk MG: Nx, Ny must halve down to MG_NC", n, nc)
        m //= 2
    assert m == nc, ("lk MG: min(Nx, Ny) / 2^k must equal MG_NC", n, nc)
    levs = [{"kf": tuple(kf), "D": D, "dx": tuple(float(d) for d in dx)}]
    while min(levs[-1]["D"].shape[0], levs[-1]["D"].shape[1]) > nc:
        L = levs[-1]
        levs.append({"kf": tuple(coarsen_face_xy(xp, L["kf"][a], a, avg) for a in range(3)),
                     "D": coarsen_cell_xy(xp, L["D"]),
                     "dx": (2.0 * L["dx"][0], 2.0 * L["dx"][1], L["dx"][2])})
    return levs


def vcycle_level_apps_xy(shape):
    """level-operator applications of ONE V-cycle per level (x3.vcycle_level_apps on the x-y hierarchy) and the cells
    per level (the fine-matvec equivalent weights are cells_l / cells_0 = 4^-l here, 8^-l in the locked cube)"""
    X = x3()
    nl = nlev_xy(shape)
    apps = X.vcycle_level_apps(nl)
    cells = [int(shape[0]) // 2 ** l * (int(shape[1]) // 2 ** l) * int(shape[2]) for l in range(nl)]
    return dict(nlev=nl, apps=apps, cells=cells, fine_eq=sum(a * c / cells[0] for a, c in zip(apps, cells)))


def install():
    """swap build_levels / restrict / prolong in the x3_heatpc module object (x-y MG); idempotent; records the swap"""
    X = x3()
    if STATE["installed"]:
        return STATE
    import hashlib
    sha = hashlib.sha256(open(X.__file__, "rb").read()).hexdigest()
    STATE["orig"] = dict(build_levels=X.build_levels, restrict=X.restrict, prolong=X.prolong)
    X.build_levels, X.restrict, X.prolong = build_levels_xy, restrict_xy, prolong_xy
    X._JK.clear()
    STATE.update(installed=True, x3_sha=sha, x3_sha_ok=(sha == X3_SHA), mode="xy")
    return STATE


def uninstall():
    """back to the locked cubic MG (tests only: the cube check runs both in one process)"""
    X = x3()
    if not STATE["installed"]:
        return STATE
    o = STATE["orig"]
    X.build_levels, X.restrict, X.prolong = o["build_levels"], o["restrict"], o["prolong"]
    X._JK.clear()
    STATE.update(installed=False, mode="locked")
    return STATE
