"""sp1d_cases.py -- the 1-D cases of the HERM step probe (TRAINING_DATA_SPEC 8 Dec 2026 sections 2b / 3c, which replaces
PROBE_SPEC where they differ).  Part A (the 5 present cases): ladders LOCKED (Sanaa's ruling), NO search; only the census identity
rungs (IDENTITY_RUNGS) are rerun to prove the driver.  Part B (the 3 additions): probed with sp_search.drive_new_case.

Settings are NOT re-typed: Part A takes (family, kwargs) from ml/big1_rec1d/b1_cases.ROWS (the settings the rec1d census and the
training records used), with M = 512, 1024, 2048; Part B changes ONE thing from its matched Part A row:
    F3_sindecay_n0_k0p075   F3_sindecay_n0 with kappa0 0.075                         start ladder as F3_sindecay_n0
    F6_n3_k0p05             F6_n3 with kappa0 0.05                                   start ladder as F6_n3
    RD_two_front_n1         F4_two_front with the transport term removed (sp1d_eq, family key F4RD, transport=False):
                            r 8, a 1.5, eps 0.05, kappa0 0.05, n 1, T 2, two-front start fw 0.25   start ladder as F4_two_front
Span = the equation's own T (eq.T): F3 / F6 1, F4 perturbation 5, F4 two-front 2.  dt = T / N.
Part A case ids are the census ids '<key>__M<M>' (so a rerun's row.json equals the census's)."""
import os
import sys

GRIDS = (512, 1024, 2048)
# (key, part, base row key in b1_cases.ROWS, kwargs changed vs the base row, family override, start ladder N, law words)
CASES = (
    ('F3_sindecay_n0', 'A', 'F3_sindecay_n0', {}, None, (12, 16, 24, 32, 48)),
    ('F3_sindecay_n1', 'A', 'F3_sindecay_n1', {}, None, (12, 16)),
    ('F4_pert_k0p04_n1', 'A', 'F4_pert_k0p04_n1', {}, None, (48, 64, 80, 96, 128, 160, 192)),
    ('F4_two_front', 'A', 'F4_two_front', {}, None, (48, 64, 80, 96)),
    ('F6_n3', 'A', 'F6_n3', {}, None, (12, 16, 24, 32)),
    ('F3_sindecay_n0_k0p075', 'B', 'F3_sindecay_n0', dict(kappa0=0.075), None, (12, 16, 24, 32, 48)),
    ('F6_n3_k0p05', 'B', 'F6_n3', dict(kappa0=0.05), None, (12, 16, 24, 32)),
    ('RD_two_front_n1', 'B', 'F4_two_front', dict(transport=False), 'F4RD', (48, 64, 80, 96)),
)
REF_FACTOR = 4                          # reference: HERM at dt_min / 4, i.e. N_ref = 4 x the largest N probed (spec 3d)
SECOND_LEG = (('RD_two_front_n1', 1024),)  # the one 1-D case with the 8 x N_max check leg (lead's order of 8 Dec, scope change)
IDENTITY_RUNGS = (('F4_two_front__M512', 80), ('F3_sindecay_n0__M512', 48))   # Part A: census rungs rerun bit for bit
SECOND_FACTOR = 8
WORDS = {'F3': 'viscous Burgers', 'F4': 'bistable Burgers', 'F4RD': 'reaction-diffusion (bistable, no transport)',
         'F6': 'advection-diffusion'}


def hoi_ml_dir():
    import HighOrderIntegration as HOI
    return os.path.join(os.path.dirname(os.path.abspath(HOI.__file__)), 'ml')


def b1_path():
    """ml/big1_rec1d of the IMPORTED package on sys.path (b1_cases / b1_rec: the census path, imported, never copied)"""
    d = os.path.join(hoi_ml_dir(), 'big1_rec1d')
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


_ORIG_MAKE_EQ = None


def install_make_eq():
    """b1_cases.make_eq wrapped in THIS process: the family key F4RD -> sp1d_eq.BistableTransportSwitch1D; every other family
    goes to the original b1_cases.make_eq unchanged (so b1_rec.run, the census's own run function, serves every case)."""
    global _ORIG_MAKE_EQ
    b1_path()
    import b1_cases as C
    if _ORIG_MAKE_EQ is None:
        _ORIG_MAKE_EQ = C.make_eq

        def make_eq(family, kw):
            if family == 'F4RD':
                from sp1d_eq import BistableTransportSwitch1D
                return BistableTransportSwitch1D(**dict(kw))
            return _ORIG_MAKE_EQ(family, kw)
        C.make_eq = make_eq
    return C.make_eq


def rows_by_key():
    b1_path()
    import b1_cases as C
    return {r[0]: r for r in C.ROWS}


def configs(parts='AB', keys=None, grids=GRIDS):
    """[dict(case (id), key, part, family, kw (with M), M, start_N, law, kappa0, n_exp, base)]"""
    base = rows_by_key()
    out = []
    for key, part, bkey, chg, fam_over, start in CASES:
        if part not in parts or (keys and key not in keys):
            continue
        _k, _role, _words, fam, kw0, _ck, _lf = base[bkey]
        kw = dict(kw0)
        kw.update(chg)
        fam = fam_over or fam
        for M in grids:
            k = dict(kw, M=int(M))
            out.append(dict(case='%s__M%d' % (key, M), key=key, part=part, family=fam, kw=k, M=int(M), start_N=tuple(start),
                            law='kappa0 u^n', kappa0=float(k['kappa0']), n_exp=float(k['n_exp']), base=bkey,
                            words=WORDS.get(fam, fam), second_leg=(key, int(M)) in SECOND_LEG))
    return out


def make_eq(cfg):
    install_make_eq()
    import b1_cases as C
    return C.make_eq(cfg['family'], cfg['kw'])


def cfl(eq, dt):
    """(CFL, definition): advective max|speed(u0)| dt / dx with the case's own transport speed"""
    import numpy as np
    u0 = np.asarray(eq.u0(), float)
    if hasattr(eq, 'a_face'):
        s = float(np.max(np.abs(eq.a_face(0.0))))
        return s * dt / eq.dx, 'max|a_face(x, t=0)| dt / dx (prescribed transport speed A sin(x) e^(-nu t) at t = 0)'
    if getattr(eq, 'transport', True) is False:
        return 0.0, 'no transport term (reaction-diffusion): CFL = 0'
    return float(np.max(np.abs(u0))) * dt / eq.dx, 'max|u0| dt / dx (Burgers flux u^2/2: speed u, at the start state)'
