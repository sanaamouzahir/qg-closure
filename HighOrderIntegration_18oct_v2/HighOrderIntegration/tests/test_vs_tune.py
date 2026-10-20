"""tests/test_vs_tune.py — ML-2 lane VS: the step-size controller option (ctrl), the tuned arms and the tuning harness.
1. The default controller is BIT-IDENTICAL in every counter to the code before the option (golden rows recorded on the v5
   base 1bab4e3 with BLAS threads = 1, the ORCD setting); err to rtol 1e-8 (BLAS summation order differs with the thread
   count, ~5e-10). Checked with no ctrl, ctrl={}, ctrl = the explicit defaults, and the tuned arm reading a defaults ctrl.json.
2. A non-default ctrl changes the run; unknown / inadmissible / malformed ctrl raises, a malformed ctrl.json at CONSTRUCTION.
3. Arms: SANAA5-VS-v2 = the SANAA5-ML-v2 options + varstep; the tuned arms add only ctrl.
4. Harness: task counts, deterministic admissible candidates, in-sample by label (20 T1 rows equal T7 cells), select's
   constraint / scores / refusal on missing rows, ctrl.json + manifest."""
import os, csv, json, math, tempfile, shutil
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.benchmark.protocols import run_adaptive
from HighOrderIntegration.integrators.base import ADAPT_CTRL_DEFAULTS, adapt_ctrl
from HighOrderIntegration import paths

F1_32 = dict(M=32, S=55.0, tau=0.055, width=0.45, kappa0=1.1)
# golden: v5 base 1bab4e3 (before the ctrl option), banded back-end, OMP/OPENBLAS/MKL threads = 1, run_adaptive on F1 M=32
GOLD = {('SANAA5-VS', 1e-6): dict(err=1.4381716979861935e-07, nsteps=48, nrej=7, nstartrej=0, nf=196, nft=196, nJ=196, nL=830, nS=498,
                                  nphi=0, nMAC=167168, nNN=55, nfft=56, nrfft=28, nfeat=55, nvarstep=27, nregrid=0, nsubfb=0),
        ('SANAA5-VS', 1e-3): dict(err=7.997261980526371e-05, nsteps=8, nrej=0, nstartrej=0, nf=70, nft=70, nJ=70, nL=391, nS=192, nphi=0,
                                  nMAC=18944, nNN=7, nfft=8, nrfft=4, nfeat=7, nvarstep=4, nregrid=0, nsubfb=0),
        ('ARK3', 1e-5): dict(err=1.0764832451774916e-06, nsteps=131, nrej=2, nstartrej=0, nf=532, nft=0, nJ=0, nL=1064, nS=399, nphi=0,
                             nMAC=0, nNN=0, nfft=0, nrfft=0, nfeat=0, nvarstep=0, nregrid=0, nsubfb=0)}

def _check(r, g, what):
    for k, v in g.items():
        if k == 'err': assert math.isclose(r[k], v, rel_tol=1e-8), f'{what}: err {r[k]!r} vs golden {v!r}'
        else: assert r[k] == v, f'{what}: {k} = {r[k]!r}, golden {v!r} (default controller no longer bit-identical)'

def _models_copy(nets=('estimator3', 'predictor3_small_h3')):
    tmp = tempfile.mkdtemp()
    for net in nets: shutil.copytree(os.path.join(paths.MODELS, net), os.path.join(tmp, net))
    return tmp

def _write_ctrl(models, base, ctrl):
    d = os.path.join(models, f'controller_vs_tuned_{base}'); os.makedirs(d, exist_ok=True)
    json.dump(dict(ctrl=ctrl), open(os.path.join(d, 'ctrl.json'), 'w'))

def test_default_controller_bit_identical():
    eq = splits.make_equation('F1', F1_32)
    _check(run_adaptive(eq, 'ARK3', 1e-5), GOLD[('ARK3', 1e-5)], 'ARK3 no ctrl')
    _check(run_adaptive(eq, 'SANAA5-VS', 1e-3), GOLD[('SANAA5-VS', 1e-3)], 'SANAA5-VS 1e-3 no ctrl')
    g = GOLD[('SANAA5-VS', 1e-6)]
    _check(run_adaptive(eq, 'SANAA5-VS', 1e-6), g, 'SANAA5-VS no ctrl')
    _check(run_adaptive(eq, 'SANAA5-VS', 1e-6, opts={'ctrl': {}}), g, 'SANAA5-VS ctrl={}')
    _check(run_adaptive(eq, 'SANAA5-VS', 1e-6, opts={'ctrl': dict(ADAPT_CTRL_DEFAULTS)}), g, 'SANAA5-VS ctrl=defaults')
    old = paths.MODELS; tmp = _models_copy()
    try:                                                            # the tuned arm reading a ctrl.json that holds the defaults
        _write_ctrl(tmp, 'SANAA5-VS', {k: (list(v) if k == 'dead' else v) for k, v in ADAPT_CTRL_DEFAULTS.items()})
        paths.MODELS = tmp
        _check(run_adaptive(eq, 'SANAA5-VS-tuned', 1e-6), g, 'SANAA5-VS-tuned with default ctrl.json')
    finally: paths.MODELS = old
    r = run_adaptive(eq, 'SANAA5-VS', 1e-6, opts={'ctrl': dict(fac_max=1.5, safety=0.8)})       # the option is wired
    assert (r['nsteps'], r['nrej']) != (g['nsteps'], g['nrej']) and r['stable']

def test_ctrl_validation_and_malformed_file():
    from HighOrderIntegration.integrators.registry import REGISTRY
    assert adapt_ctrl({}, 0.9, 3.0, 0.2, (0.85, 1.4)) == ADAPT_CTRL_DEFAULTS
    for bad in (dict(gian=1.0), dict(fac_max=0.9), dict(fac_min=0.6), dict(safety=1.2), dict(dead=(1.1, 1.4)), dict(gain=0.0),
                dict(gain='x'), dict(dead=3.0), dict(safety=float('nan'))):
        try: adapt_ctrl({'ctrl': bad}, 0.9, 3.0, 0.2, (0.85, 1.4)); raise AssertionError(f'{bad} must raise')
        except ValueError: pass
    old = paths.MODELS; tmp = _models_copy(); eq = splits.make_equation('F1', F1_32)
    try:
        paths.MODELS = tmp
        for arm in ('SANAA5-VS-tuned', 'SANAA5-VS-ctrlv2'):        # missing file: raises at construction
            try: REGISTRY[arm](eq); raise AssertionError(f'{arm}: missing ctrl.json must raise')
            except FileNotFoundError: pass
        for bad in (dict(gian=1.0), dict(fac_max=0.5), dict(dead='x')):            # malformed: raises at construction, never a silent unstable row
            _write_ctrl(tmp, 'SANAA5-VS', bad)
            try: REGISTRY['SANAA5-VS-tuned'](eq); raise AssertionError(f'malformed ctrl.json {bad} must raise')
            except ValueError: pass
        _write_ctrl(tmp, 'SANAA5-VS-v2', dict(fac_max=2.0))
        assert REGISTRY['SANAA5-VS-ctrlv2'](eq).opts['ctrl'] == dict(fac_max=2.0)
    finally: paths.MODELS = old

def test_v2_arms_are_the_ml_v2_options_plus_varstep():
    from HighOrderIntegration.integrators import registry as R
    rec = []; real = R.RHEM3
    R.RHEM3 = lambda p, **kw: rec.append(kw) or kw
    tmp = tempfile.mkdtemp(); old = paths.MODELS
    try:
        a = R.REGISTRY['SANAA5-ML-v2'](None); b = R.REGISTRY['SANAA5-VS-v2'](None)
        assert b == dict(a, varstep=True)
        paths.MODELS = tmp; _write_ctrl(tmp, 'SANAA5-VS-v2', dict(safety=0.8))
        c = R.REGISTRY['SANAA5-VS-v2-tuned'](None); assert c == dict(b, ctrl=dict(safety=0.8))
    finally: R.RHEM3 = real; paths.MODELS = old

def test_vs_tune_tasks_candidates_and_in_sample_labels():
    from HighOrderIntegration.benchmark import vs_tune as v
    from HighOrderIntegration.io.naming import run_label
    for k in ('VS_M', 'VS_NCFG', 'VS_BLOCK', 'VS_TOLS', 'VS_BASE'): os.environ.pop(k, None)
    assert len(v.tune_units()) == 9 and len(v.tasks('tune')) == 9 * 16 and v.tasks('tune')[32][1] == (0, 1024) and v.tasks('tune')[128][1] == (2, 1024)
    assert len(v.check_units('check')) == len(v.check_units('check18')) == 2 * (9 + len(splits.settings('T1')) + len(splits.settings('T2')))
    assert v.arms('check') == ('SANAA5-VS-v2', 'SANAA5-VS-v2-tuned') and v.arms('check18') == ('SANAA5-VS', 'SANAA5-VS-ctrlv2')
    C = v.candidates_stage1(); assert C[0] == dict(id='c000', ctrl={}) and len(C) == 128 and C == v.candidates_stage1()
    for c in C[1:]: adapt_ctrl({'ctrl': c['ctrl']}, 0.9, 3.0, 0.2, (0.85, 1.4))
    st = splits.settings('T7')
    assert v.tols_of(st[0], 'T7') == (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9) and min(v.tols_of(st[2], 'T7')) == 1e-8
    cells = v.tuning_cells(); n = 0
    for g in ('T1', 'T2'):
        for i, s in enumerate(splits.settings(g)):
            eq, _ = v._make(g, i, s[1].get('M', 128)); n += sum(run_label(eq, tol=t) in cells for t in v.tols_of(s, g))
    assert n == 20                                            # F1 M=128 n=3, F2 M=256 n=3 (7 tols each), F4 M=128 (6 tols): in-sample

def test_vs_tune_select_constraint_scores_and_refusal():
    from HighOrderIntegration.benchmark import vs_tune as v
    env = dict(VS_BASE='SANAA5-VS', VS_NCFG='3', VS_M='32', VS_TOLS='1e-6'); saved = {k: os.environ.get(k) for k in list(env) + ['VS_RHO']}
    os.environ.update(env); os.environ.pop('VS_RHO', None)
    tmp = tempfile.mkdtemp(); oldR, oldM = paths.RESULTS, paths.MODELS; paths.RESULTS = os.path.join(tmp, 'results'); paths.MODELS = _models_copy()
    try:
        cells = v.tuning_cells(); assert len(cells) == 3
        C = v.candidates_stage1(); ids = [c['id'] for c in C]
        def row(cfg, lab, fam, err, cost, cost5=None):
            r = dict(stage=1, cfg=cfg, ctrl=json.dumps(next(c['ctrl'] for c in C if c['id'] == cfg)), base='SANAA5-VS', group='T7', family=fam, label=lab,
                     M=32, tol=1e-6, err=err, stable=True, costm_own=cost, cost=cost if cost5 is None else cost5, cost1d=cost, nsteps=10, nrej=1,
                     nstartrej=0, nsubfb=0, nvarstep=3, nfail=0, wall=1.0, fail='', n=32, w_ft=0.0)
            r.update({k: 0 for k in v.COUNTERS}); r['nf'] = cost if cost5 is None else cost5; r.update({k: 0.0 for k in v.WEIGHTS}); return r
        rows = []
        for lab, (fam, M, tol) in cells.items():
            rows += [row(ids[0], lab, fam, 1e-6, 100.0), row(ids[1], lab, fam, 3e-6, 50.0),      # c001 cheaper but 3x error: infeasible (rho 2)
                     row(ids[2], lab, fam, 1.5e-6, 80.0)]                                         # c002 cheaper within 2x error: the winner
        p = v.tune_file(1, 0)
        def write(rs, trunc=False):
            with open(p, 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=v.FIELDS); w.writeheader(); w.writerows(rs)
                if trunc: fh.write('1,c002,{}\n')                 # a truncated last line (killed mid-write): dropped
        write(rows[:-1], trunc=True)
        try: v.select(); raise AssertionError('select must refuse on a missing (candidate, cell) row')
        except SystemExit as ex: assert 'missing' in str(ex)
        write(rows, trunc=True); m = v.select()
        assert m['winner'] == 'c002' and abs(m['cost_ratio_geo'] - 0.8) < 1e-12 and abs(m['score_fam'] - math.log(0.8)) < 1e-12
        assert m['currency'] == 'costm@c000' and m['nets']['est_model']['name'] == 'estimator3' and len(m['nets']['est_model']['sha256']) == 64
        d = json.load(open(os.path.join(paths.MODELS, 'controller_vs_tuned_SANAA5-VS', 'ctrl.json')))
        assert d['ctrl']['fac_max'] == C[2]['ctrl']['fac_max'] and d['manifest']['tuning_set'] == 'T7' and 'in-sample' in d['manifest']['in_sample_note']
        rank = {r['cfg']: r for r in json.load(open(v.rank_path(make=False)))['rank']}
        assert not rank['c001']['feasible'] and rank['c002']['feasible'] and os.path.exists(v.rank_path(stage1=True, make=False))
        # c002 still cheaper in costm (its network priced by c000's measured w_NN = 0) but +40 f in C_5 (MACs at 30 flops/point): no winner
        rows2 = [dict(r, nMAC=(19200 if r['cfg'] == 'c002' else 0)) for r in rows]
        write(rows2); m = v.select(); assert m['winner'] == 'c000' and 'default' in m['verdict']
    finally:
        paths.RESULTS, paths.MODELS = oldR, oldM
        for k, x in saved.items():
            if x is None: os.environ.pop(k, None)
            else: os.environ[k] = x
