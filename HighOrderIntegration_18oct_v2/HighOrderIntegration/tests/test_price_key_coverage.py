"""cost lane machine check (job 1903655 class, 21 Oct): every ledger key a comparator scheme emits on a T1hiM / T5hiM physics
(or on a family default constructor) must be in the shared (family, M) price table, which is measured on the family DEFAULT
constructor (benchmark/prices.py). 1903655 failed 38 pairs with `PricingError: no price for counted key` because the table
lacked parametrised keys the schemes emit (EXPRB43 augmented wood_*[s=S_J+1], F5 dense augmented dense_*[n=n+1], ARK3-NI
gmres_small[m > gmres_m_max]). This test runs EVERY scheme of comparators.COMP on EVERY distinct physics of T1hiM / T5hiM and
on each default constructor at a tiny M and asserts coverage; a small gmres_m_max is used on purpose so the gmres_small
fit / extrapolation path (gmres_m_cap='auto' = n + 1) must cover every Krylov dimension a scheme emits.
Structural checks: gmres_small[m] for m = 1..n+1, extrapolated rows tagged and linear, augmented wood_* / dense_* keys."""
import json, os, re
import numpy as np, pytest
from HighOrderIntegration.benchmark import prices, protocols as PR
from HighOrderIntegration.integrators import registry
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators import COMP

M = 24                                        # tiny: F5 n = M + 1 = 25
GM_MAX = 8                                    # small on purpose: gmres_small m > 8 must come from the anchor fit
FAST = dict(n_warm=0, n_trials=1, min_batch_s=1e-5)
FAMS = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6')
GROUPS = ('T1hiM', 'T5hiM')
# laptop-only marker: solvers.py charges GMRES_COUNTS_UNVERIFIED[scipy=...,derived=1.13.1] when the installed scipy is not the
# version the gmres counts were derived on (1.13.1, the mseas version: never emitted there). It is a provenance flag, not a
# priced primitive, so it is the ONE key excluded from the coverage assertion.
UNVERIFIED_PREFIX = 'GMRES_COUNTS_UNVERIFIED'

_TABLES = {}

def _table(tmp_root, fam):
    """one price table per (family, M) for the session, measured on the DEFAULT constructor: (rows, prov, csv root)"""
    if fam not in _TABLES:
        root = os.path.join(tmp_root, f'{fam}_M{M}')
        rows, prov = prices.measure_prices(fam, M, root, state='u0', gmres_m_max=GM_MAX, gmres_m_cap='auto', protocol=FAST)
        _TABLES[fam] = (rows, prov, root)
    return _TABLES[fam]

@pytest.fixture(scope='session')
def price_root(tmp_path_factory):
    return str(tmp_path_factory.mktemp('price_cov'))

def _physics(fam):
    """distinct physics of T1hiM + T5hiM of this family (dedupe on kwargs without M) + the default constructor, at M"""
    out = [('default', {})]; seen = {json.dumps({}, sort_keys=True)}
    for g in GROUPS:
        for f, kw, _ in splits.settings(g):
            if f != fam: continue
            p = {k: v for k, v in kw.items() if k != 'M'}; lab = json.dumps(p, sort_keys=True)
            if lab in seen: continue
            seen.add(lab); out.append((g, p))
    return [(g, dict(p, M=M)) for g, p in out]

def _emitted(eq, scheme):
    """keys charged by one short advance (8 steps over T); a raise mid-run is fine: the keys charged so far still count"""
    s = registry.REGISTRY[scheme](eq, backend=PR.BACKEND); err = None
    try: s.advance(eq.u0(), eq.T / 8, eq.T, start=PR.START)
    except Exception as e:
        err = f'{type(e).__name__}: {str(e)[:120]}'
    return {k for (_, k) in s.c.led.counts}, err

_EMITTED = {}

def _emitted_family(fam):
    """[(scheme, setting label, keys, err)] for every (physics of _physics(fam)) x (scheme of COMP); cached per family"""
    if fam not in _EMITTED:
        out = []
        for grp, kw in _physics(fam):
            eq = splits.make_equation(fam, kw)
            for scheme in COMP:
                keys, err = _emitted(eq, scheme)
                if err: print(f'RUNERR {fam} {grp} {kw} {scheme}: {err}')
                out.append((scheme, f'{grp} {fam} {json.dumps(kw, sort_keys=True)}', keys, err))
        _EMITTED[fam] = out
    return _EMITTED[fam]

@pytest.mark.parametrize('fam', FAMS)
def test_every_emitted_key_is_priced(price_root, fam):
    rows, prov, _ = _table(price_root, fam); have = set(rows)
    runs = _emitted_family(fam); missing = []
    assert len(runs) == len(_physics(fam)) * len(COMP) and all(keys for _, _, keys, _ in runs)
    for scheme, st, keys, _ in runs:
        for k in sorted(keys):
            if k.startswith(UNVERIFIED_PREFIX): continue
            if k not in have: missing.append((scheme, st, k))
    assert not missing, (f'{len(missing)} emitted key(s) not in the {fam} M={M} price table (default constructor):\n'
                         + '\n'.join(f'  {s:10s} | {st} | {k}' for s, st, k in missing))

def test_check_has_teeth(price_root):
    """the runs above DO emit the three 1903655 key classes at this tiny M, so the coverage check exercises them:
    gmres_small beyond gmres_m_max (fit-priced), the augmented Woodbury s = S + 1 (F1, F6), the F5 dense augmented n + 1"""
    def union(fam): return set().union(*(keys for _, _, keys, _ in _emitted_family(fam)))
    big = [k for fam in FAMS for k in union(fam) if k.startswith('gmres_small[m=') and _m(k) > GM_MAX]
    assert big, 'no scheme emitted gmres_small[m > gmres_m_max]: the extrapolation path is not exercised'
    for fam in ('F1', 'F6'):
        rows = _table(price_root, fam)[0]; jbw = int(prices.build_problem(fam, M).jac_bw)
        s0 = _s_of(set(rows), 'wood_apply', jbw)[0]
        assert any(re.match(rf'wood_(setup|apply)\[bw={jbw},s={s0 + 1},[rc]\]$', k) for k in union(fam)), (fam, sorted(union(fam)))
    n5 = M + 1
    assert any(k.startswith(f'dense_lu[n={n5 + 1},') or k.startswith(f'dense_solve[n={n5 + 1},') for k in union('F5')), sorted(union('F5'))

def _m(key): return int(key[len('gmres_small[m='):-1])

@pytest.mark.parametrize('fam', FAMS)
def test_gmres_small_covered_to_krylov_bound(price_root, fam):
    rows, prov, _ = _table(price_root, fam)
    n = int(prov['n']); cap = int(prov['gmres_m_cap']); assert cap == max(n, M) + 1
    for m in range(1, n + 2): assert f'gmres_small[m={m}]' in rows, (fam, m)
    fit = prov['gmres_fit']; assert fit is not None and fit['b'] > 0
    anchors = set(fit['anchors']); assert cap in anchors and GM_MAX in anchors
    a, b = float(fit['a']), float(fit['b'])
    gm = {k: r for k, r in rows.items() if k.startswith('gmres_small[m=')}
    assert max(_m(k) for k in gm) == cap
    n_ex = 0
    for k, r in gm.items():
        m = _m(k)
        if m <= GM_MAX or m in anchors:                       # measured rows (1..gmres_m_max, and anchors beyond it)
            assert r['warning'] == '' and r['K_per_batch'] > 0 and r['n_trials'] == FAST['n_trials'], (k, r)
        else:                                                 # priced by the fit a + b m
            assert str(r['warning']).startswith(prices.EXTRAP_TAG), (k, r)
            assert r['K_per_batch'] == 0 and r['n_trials'] == 0 and r['n_warm'] == 0, (k, r)
            assert r['median_s'] > 0 and r['median_s'] == pytest.approx(a + b * m, rel=1e-12, abs=0), (k, r, a, b)
            assert r['min_s'] == r['max_s'] == r['median_s']
            n_ex += 1
    assert n_ex == fit['n_extrapolated'] == cap - GM_MAX - len([m for m in anchors if m > GM_MAX])
    assert n_ex > 0                                            # the extrapolation path is exercised

def _s_of(keys, prefix, bw):
    return sorted({int(re.match(rf'{re.escape(prefix)}\[bw={bw},s=(\d+),[rc]\]$', k).group(1)) for k in keys
                   if re.match(rf'{re.escape(prefix)}\[bw={bw},s=\d+,[rc]\]$', k)})

@pytest.mark.parametrize('fam', ('F1', 'F6'))
def test_augmented_woodbury_keys(price_root, fam):
    """EXPRB43 augmented Jacobian: the f_t column is one more corner column -> wood_*[bw=B, s=S+1] beside the plain s=S of h J"""
    rows, prov, _ = _table(price_root, fam); keys = set(rows)
    jbw = int(prices.build_problem(fam, M).jac_bw)
    for pre in ('wood_setup', 'wood_apply'):
        ss = _s_of(keys, pre, jbw); assert ss, (fam, pre, jbw, sorted(k for k in keys if k.startswith('wood')))
        s0 = ss[0]                                            # the plain h J (or h L) factor: smallest corner count
        assert s0 + 1 in ss, (fam, pre, ss)
        for rc in ('r', 'c'):
            assert f'{pre}[bw={jbw},s={s0},{rc}]' in keys and f'{pre}[bw={jbw},s={s0 + 1},{rc}]' in keys, (fam, pre, rc, ss)

def test_dense_augmented_keys_F5(price_root):
    """F5 (dense J, n = M + 1): the EXPRB43 dense augmented factor at n + 1 beside the plain one at n"""
    rows, prov, _ = _table(price_root, 'F5'); n = int(prov['n']); assert n == M + 1
    for pre in ('dense_lu', 'dense_solve'):
        for rc in ('r', 'c'):
            assert f'{pre}[n={n},{rc}]' in rows and f'{pre}[n={n + 1},{rc}]' in rows, (pre, rc)
