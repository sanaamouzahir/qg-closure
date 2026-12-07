"""ht1d_cases.py -- the 1-D cells of the HERMES-vs-HERM test on unseen equations (Sanaa, 7 Dec 2026; PLAN.md, FINAL PLAN,
JOB 1, the 1-D rows are binding).  No physics is invented: every setting is a (family, kwargs) that already exists in the code.

  F5   low-Mach heated gas S 10, kappa0 0.02, n 1 and 0.7     M 256 / 512 / 1024 / 2048   T 0.5    13 rungs
  F9   Zeldovich (class defaults, r 20)                        M 256 / 512 / 1024 / 2048   T 0.5    11 rungs
  F9   Zeldovich stiff r 40                                    M 256                       T 0.5     5 rungs
  F7   Fisher-KPP (class defaults)                             M 256 / 512 / 1024 / 2048   T 0.5    11 rungs
  F8   Buckley-Leverett (class defaults)                       M 256 / 1024                T 0.25   15 rungs
  F8   Buckley-Leverett T 0.5 window                           M 1024                      T 0.5     6 rungs
  F8   Buckley-Leverett sharp (kappa0 0.02, k 12)              M 1024                      T 0.25    5 rungs
  F10  traffic LWR (class defaults V 1.25, eps 0.5, kappa0 0.04) NEW cell: M 256 / 512 / 1024 / 2048, T 0.25, the 11 rungs of F7 / F9

Settings and ladders: ml/hermes_1d_rerun/hermes_cases.py PART1 / PART2 (the 1-D campaign cells; the rows are read from that file,
never retyped), rungs = hl_driver.rungs_for(ladder) (stored + FILL_RUNGS strictly inside), dt = T / N.  F7 and F9 r 20 take all four
M (the campaign ran 256 / 1024 in job 1904765 and 512 / 2048 in the missing-M job 1906611).  F10: ml/training/splits.GEN_CASES
row 'GTRAF' (class defaults, GEN_LADDER) -> the same 11 rungs as F7 / F9.  Per arm: 282 runs; 3 arms: 846.
Layout of the network view (ht_n2): 'd1_p0slot' for F5 (state [T_0..T_(M-1), p0]: the p0 slot gets c = 0), 'd1' otherwise."""
import os
import sys

FULL_M = (256, 512, 1024, 2048)
# (key, the campaign row key in hermes_cases (None = new), family, grids) -- kwargs and ladder come from the campaign row
ROWS = (
    ('F5_S10_k0p02_n1', 'F5_S10_k0p02_n1', 'F5', FULL_M),
    ('F5_S10_k0p02_n0p7', 'F5_S10_k0p02_n0p7', 'F5', FULL_M),
    ('F9_zeldovich', 'F9_zeldovich', 'F9', FULL_M),
    ('F9_zeldovich_stiff_r40', 'F9_zeldovich_stiff_r40', 'F9', (256,)),
    ('F7_fisher_kpp', 'F7_fisher_kpp', 'F7', FULL_M),
    ('F8_buckley_leverett', 'F8_buckley_leverett', 'F8', (256, 1024)),
    ('F8_buckley_leverett_T0p5', 'F8_buckley_leverett_T0p5', 'F8', (1024,)),
    ('F8_buckley_leverett_sharp', 'F8_buckley_leverett_sharp', 'F8', (1024,)),
    ('F10_traffic_lwr', None, 'F10', FULL_M),
)
EXPECTED_RUNGS = {'F5_S10_k0p02_n1': 13, 'F5_S10_k0p02_n0p7': 13, 'F9_zeldovich': 11, 'F9_zeldovich_stiff_r40': 5, 'F7_fisher_kpp': 11,
                  'F8_buckley_leverett': 15, 'F8_buckley_leverett_T0p5': 6, 'F8_buckley_leverett_sharp': 5, 'F10_traffic_lwr': 11}
EXPECTED_T = {'F5': 0.5, 'F9': 0.5, 'F7': 0.5, 'F10': 0.25}
RUNS_PER_ARM = 282
FAMILY_WORDS = {'F5': 'low-Mach heated gas', 'F7': 'Fisher-KPP front', 'F8': 'Buckley-Leverett', 'F9': 'Zeldovich combustion front',
                'F10': 'traffic flow (LWR)'}


def hl_modules():
    """(hl_driver, hermes_cases, hl_records) of the IMPORTED HighOrderIntegration package (never a sibling working tree)"""
    import HighOrderIntegration as HOI
    hl = os.path.join(os.path.dirname(os.path.abspath(HOI.__file__)), 'ml', 'hermlocked_1d')
    if hl not in sys.path:
        sys.path.insert(0, hl)
    import hl_driver as D
    import hermes_cases as HC
    import hl_records as R
    return D, HC, R


def layout_of(family):
    return 'd1_p0slot' if family == 'F5' else 'd1'


def all_cases():
    """[case dict]: case_id, key, family, kw (with M), M, T, ladder (all rungs, sorted), stored_rungs, fill_rungs, layout, source"""
    D, HC, _R = hl_modules()
    from HighOrderIntegration.ml.training import splits
    camp = {k: (fam, kw0, lad) for tab in (HC.PART1, HC.PART2) for k, _g, fam, kw0, _Ms, lad in tab}
    gwords = {k: g for tab in (HC.PART1, HC.PART2) for k, g, _f, _kw, _Ms, _l in tab}
    gen = {g: (fam, kw, lad) for g, fam, kw, lad in splits.GEN_CASES}
    cells = {c['case_id']: c for c in D.all_cases()}
    out = []
    for key, ckey, fam, Ms in ROWS:
        if ckey is not None:
            f0, kw0, lad = camp[ckey]
            src = 'hermes_1d_rerun/hermes_cases.py row %s' % ckey
        else:
            f0, kw0, lad = gen['GTRAF']
            src = 'ml/training/splits.py GEN_CASES row GTRAF (class defaults; NEW 1-D cell)'
        if f0 != fam:
            raise SystemExit('ht1d_cases: %s family %s != %s' % (key, f0, fam))
        st, fill = D.rungs_for(lad)
        rungs = sorted(st + fill)
        if len(rungs) != EXPECTED_RUNGS[key]:
            raise SystemExit('ht1d_cases: %s has %d rungs, the plan says %d' % (key, len(rungs), EXPECTED_RUNGS[key]))
        for M in Ms:
            kw = dict(kw0, M=int(M))
            cid = '%s__M%d' % (key, M)
            cc = cells.get(cid)
            if cc is not None and (cc['family'] != fam or dict(cc['kw']) != kw):
                raise SystemExit('ht1d_cases: %s differs from the campaign cell %s %s' % (cid, cc['family'], cc['kw']))
            eq = splits.make_equation(fam, dict(kw))
            T = float(eq.T)
            if fam in EXPECTED_T and T != EXPECTED_T[fam]:
                raise SystemExit('ht1d_cases: %s T = %r, the plan says %r' % (cid, T, EXPECTED_T[fam]))
            out.append(dict(case_id=cid, key=key, family=fam, kw=kw, M=int(M), T=T, ladder=tuple(rungs), stored_rungs=tuple(st),
                            fill_rungs=tuple(fill), layout=layout_of(fam), source=src,
                            group_words=(gwords[ckey] if ckey else 'traffic_flow_lwr'),
                            campaign_cell=(cc['job'] if cc is not None else 'new')))
    n = sum(len(c['ladder']) for c in out)
    if n != RUNS_PER_ARM:
        raise SystemExit('ht1d_cases: %d runs per arm, the plan says %d' % (n, RUNS_PER_ARM))
    return out


def case_words(c):
    kw = {k: v for k, v in c['kw'].items() if k != 'M'}
    return FAMILY_WORDS[c['family']] + (' (' + ', '.join('%s=%s' % (k, kw[k]) for k in sorted(kw)) + ')' if kw else ' (class defaults)') \
        + ', M = %d, T = %g' % (c['M'], c['T'])


def save_steps(N):
    """the step indices of the field saves t = 0, T/4, T/2, 3T/4, T: nearest step (floor(x + 0.5): ties go up)"""
    return [0] + [int((N * j) // 4) if (N * j) % 4 == 0 else int(N * j / 4.0 + 0.5) for j in (1, 2, 3)] + [int(N)]
