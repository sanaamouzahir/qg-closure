"""b1_cases.py -- the 33 one-dimensional configurations of the big-training stage-1 order (TO_LANE_BIG_TRAINING_STAGE1_20261203.md
sections 5.1 / 5.2), mapped to HOI settings.  No physics is invented: every setting below is a (family, kwargs) that already
exists in the code (ml/hermes_1d_rerun/hermes_cases.py = the hermLOCKED 1-D campaign cells, or ml/training/splits.py for the
two rows the campaign never ran); only M changes across the three grids, as hermes_cases did.

Ladder = the hermLOCKED campaign's rungs (hl_driver.rungs_for: the stored rungs + the fill-in rungs strictly between the smallest
and the largest).  A configuration that is not a campaign cell (KIND 'not_in_campaign') takes the campaign ladder of the
setting named in LADDER_FROM (the same setting at another M, or the order row's sibling setting); this is reported per row.

Order rows -> settings:
  TRAIN  heater kappa0 1.1 n 1, 3            F1  S 55, tau 0.055, width 0.45          campaign cells F1_n1, F1_n3
         viscous Burgers kappa0 0.15 n 0     F3  sindecay mean 2.2 amp 1.1             campaign cell F3_sindecay_n0
         viscous Burgers kappa0 0.15 n 1     F3  sindecay mean 2.2 amp 1.1 n 1         splits T1 (M 128 / 256 only): NOT a campaign cell
         bistable Burgers kappa0 0.04 n 1    F4  perturbation r 5 a 1.35 eps 0.04     splits T1 (M 128 / 256 only): NOT a campaign cell
         bistable Burgers kappa0 0.05 n 1    F4  two fronts r 8 a 1.5 eps 0.05 fw 0.25 T 2   campaign cell F4_two_front at M 1024 only
         advection-diffusion kappa0 0.1 n 3  F6  A 1.5 nu 0.3 b 0.4                    campaign cell F6_n3
  VAL    heater kappa0 1.1 n 0.7             F1                                         campaign cell F1_n0p7
         viscous Burgers kappa0 0.1 n 0      F3  steep mean 1.1 amp 0.9 steep 3        campaign cell F3_steep_shock
         bistable Burgers kappa0 0.1 n 0     F4  two fronts r 8 a 1.5 eps 0.05 fw 0.35 T 2   campaign cell F4_two_front_diffusive at M 1024 only
         advection-diffusion kappa0 0.1 n 0.7 F6                                        campaign cell F6_n0p7
All families are periodic (equations/operators.py: periodic cell-centred stencils on [0, 2 pi)); `periodic_check` verifies the
shift-equivariance of the right-hand side for the translation-invariant families and records the source-term families."""
import json
import os
import sys

ORDER_MS = (512, 1024, 2048)
FIT, VAL = 'FIT', 'SELECT'          # census split labels (bn_select: FIT runs -> FIT + SELECT tail; SELECT case -> SELECT)

# (key, role, order row words, family, kwargs without M, campaign key of the setting (None: not in hermes_cases), ladder-from key)
ROWS = (
    ('F1_n1', FIT, 'nonlinear heat with steady heater, kappa0 1.1, n 1', 'F1',
     dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=1.0), 'F1_n1', 'F1_n1'),
    ('F1_n3', FIT, 'nonlinear heat with steady heater, kappa0 1.1, n 3', 'F1',
     dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=3.0), 'F1_n3', 'F1_n3'),
    ('F3_sindecay_n0', FIT, 'viscous Burgers, kappa0 0.15, n 0', 'F3',
     dict(case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=0.0), 'F3_sindecay_n0', 'F3_sindecay_n0'),
    ('F3_sindecay_n1', FIT, 'viscous Burgers, kappa0 0.15, n 1', 'F3',
     dict(case='sindecay', mean=2.2, amp=1.1, kappa0=0.15, n_exp=1.0), None, 'F3_sindecay_n0'),
    ('F4_pert_k0p04_n1', FIT, 'bistable Burgers, kappa0 0.04, n 1', 'F4',
     dict(r=5.0, a=1.35, eps=0.04, kappa0=0.04, n_exp=1.0), None, 'F4_two_front'),
    ('F4_two_front', FIT, 'bistable Burgers, kappa0 0.05, n 1', 'F4',
     dict(r=8.0, a=1.5, eps=0.05, kappa0=0.05, n_exp=1.0, T=2.0, ic='fronts', fw=0.25), 'F4_two_front', 'F4_two_front'),
    ('F6_n3', FIT, 'advection-diffusion of a passive scalar, kappa0 0.1, n 3', 'F6',
     dict(A=1.5, nu=0.3, b=0.4, kappa0=0.1, n_exp=3.0), 'F6_n3', 'F6_n3'),
    ('F1_n0p7', VAL, 'nonlinear heat with steady heater, kappa0 1.1, n 0.7', 'F1',
     dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=0.7), 'F1_n0p7', 'F1_n0p7'),
    ('F3_steep_shock', VAL, 'viscous Burgers, kappa0 0.1, n 0', 'F3',
     dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.1, n_exp=0.0), 'F3_steep_shock', 'F3_steep_shock'),
    ('F4_two_front_diffusive', VAL, 'bistable Burgers, kappa0 0.1, n 0', 'F4',
     dict(r=8.0, a=1.5, eps=0.05, kappa0=0.1, n_exp=0.0, T=2.0, ic='fronts', fw=0.35), 'F4_two_front_diffusive', 'F4_two_front_diffusive'),
    ('F6_n0p7', VAL, 'advection-diffusion of a passive scalar, kappa0 0.1, n 0.7', 'F6',
     dict(A=1.5, nu=0.3, b=0.4, kappa0=0.1, n_exp=0.7), 'F6_n0p7', 'F6_n0p7'),
)
SOURCE_FAMILIES = ('F1', 'F6')      # x-dependent terms (F1 fixed heater, F6 velocity a(x)): not translation invariant, periodic all the same


def hl_modules():
    """(hl_driver, hermes_cases) of the IMPORTED HighOrderIntegration package (never a sibling working tree)"""
    import HighOrderIntegration as HOI
    hl = os.path.join(os.path.dirname(os.path.abspath(HOI.__file__)), 'ml', 'hermlocked_1d')
    if hl not in sys.path:
        sys.path.insert(0, hl)
    import hl_driver as D
    import hermes_cases as HC
    return D, HC


def configs(roles=(FIT, VAL), only=None):
    """[dict(case, key, role, words, family, kw (with M), M, T, rungs, stored_rungs, fill_rungs, kind, ladder_from, campaign_case)]"""
    D, HC = hl_modules()
    camp = {c['case_id']: c for c in D.all_cases()}
    hc_rows = {k: (fam, kw0, Ms, lad) for tab in (HC.PART1, HC.PART2) for k, _g, fam, kw0, Ms, lad in tab}
    out = []
    for key, role, words, fam, kw0, ckey, lfrom in ROWS:
        if role not in roles:
            continue
        for M in ORDER_MS:
            cid = '%s__M%d' % (key, M)
            if only and cid not in only and key not in only:
                continue
            kw = dict(kw0, M=int(M))
            cc = camp.get(cid) if ckey else None
            if cc is not None:
                if cc['family'] != fam or dict(cc['kw']) != kw:
                    raise SystemExit('b1_cases: %s differs from the campaign cell: %s %s vs %s %s' % (cid, cc['family'], cc['kw'], fam, kw))
                lad, kind, src = cc['ladder'], 'campaign_cell', 'job %s' % cc['job']
            else:
                if lfrom not in hc_rows:
                    raise SystemExit('b1_cases: ladder source %s missing' % lfrom)
                lad = hc_rows[lfrom][3]
                kind = 'not_in_campaign'
                src = 'ladder of campaign setting %s (hermes_cases)' % lfrom
            st, fill = D.rungs_for(lad)
            eq = make_eq(fam, kw)
            out.append(dict(case=cid, key=key, role=role, words=words, family=fam, kw=kw, M=int(M), T=float(eq.T),
                            rungs=sorted(st + fill), stored_rungs=st, fill_rungs=fill, kind=kind, ladder_from=lfrom, ladder_source=src,
                            campaign_case=(cid if cc is not None else ''), kappa0=float(kw['kappa0']), n_exp=float(kw['n_exp'])))
    return out


def make_eq(family, kw):
    from HighOrderIntegration.ml.training import splits
    return splits.make_equation(family, dict(kw))


def case_dict(cfg):
    """the hermes_cases-form dict hl_driver.run_one / hermes_cases.make_eq take"""
    return dict(case_id=cfg['case'], key=cfg['key'], family=cfg['family'], kw=dict(cfg['kw']), M=cfg['M'], ladder=tuple(cfg['rungs']))


def periodic_check(cfg, seed=0):
    """(periodic, how): translation-invariant families: f(roll(u)) == roll(f(u)) to 1e-12 relative on a random admissible state
    near u0; x-dependent families (F1 heater, F6 velocity a(x)): the operator stencils are the periodic ones of equations/operators.py"""
    import numpy as np
    eq = make_eq(cfg['family'], cfg['kw'])
    from HighOrderIntegration.equations import operators as OP
    if not callable(getattr(OP, 'roll', None)):
        return False, 'equations/operators.py has no periodic roll'
    if cfg['family'] in SOURCE_FAMILIES:
        return True, 'periodic stencils (equations/operators.py); x-dependent coefficient (heater or velocity), so no shift test'
    u0 = np.asarray(eq.u0(), float)
    rng = np.random.default_rng(seed)
    u = u0 * (1.0 + 1e-3 * rng.standard_normal(u0.shape))
    t = 0.0
    f1 = np.roll(eq.f(u, t), 7)
    f2 = eq.f(np.roll(u, 7), t)
    rel = float(np.linalg.norm(f1 - f2) / max(np.linalg.norm(f1), 1e-300))
    return rel <= 1e-12, 'shift-equivariance |f(roll u) - roll f(u)| / |f| = %.1e' % rel


def table(cfgs):
    return [dict(case=c['case'], role=c['role'], order_row=c['words'], family=c['family'], setting=json.dumps(c['kw'], sort_keys=True),
                 T=c['T'], rungs=' '.join(str(n) for n in c['rungs']), kind=c['kind'], ladder_source=c['ladder_source'])
            for c in cfgs]
