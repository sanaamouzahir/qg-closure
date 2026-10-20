"""R20a golden bytes (supervisor ruling 2026-10-20): a short fixed-seed float64 training run of the estimator and the
predictor on a small synthetic fixture, every option at its DEFAULT, through the trainers' own constants and
models_jax.arch / init / fit. The stored file r20a_673d8444.json was produced by running THIS script against the
673d8444 code in a SEPARATE clone (L008: the two operands of the comparison are produced independently):

    python tests/golden/r20a_golden.py <package root of the 673d8444 clone> tests/golden/r20a_673d8444.json

tests/test_resume_d53.py::test_default_path_bit_identical_to_673d8444_golden recomputes the same runs with THIS tree's
code (with and without a resume state, as the trainers call fit) and compares every loss and every parameter bit for
bit. The script uses only the API that exists at 673d8444 (no state_path, no ML2 options)."""
import sys, os, numpy as np

RUNS = ('est_a', 'est_b', 'pred_a', 'pred_b')

def fixtures():
    rng = np.random.default_rng(20261020)
    X = rng.standard_normal((300, 9)); Y = np.tanh(X[:, :1]) * 0.3 + 0.05 * rng.standard_normal((300, 1))
    Xv = rng.standard_normal((60, 9)); Yv = np.tanh(Xv[:, :1]) * 0.3
    mu, sd = X.mean(0), X.std(0) + 1e-12                        # the estimator trainer's standardisation
    est = ([((X - mu) / sd, Y)], [((Xv - mu) / sd, Yv)])
    G = [(rng.standard_normal((27, 10, 24)), 0.1 * rng.standard_normal((27, 1, 24))), (rng.standard_normal((25, 10, 16)), 0.1 * rng.standard_normal((25, 1, 16)))]
    Gv = [(rng.standard_normal((3, 10, 16)), 0.1 * rng.standard_normal((3, 1, 16))), (rng.standard_normal((11, 10, 24)), 0.1 * rng.standard_normal((11, 1, 24)))]
    return est, (G, Gv)

def runs(fit_kw=lambda run: {}, init_map=None):
    """-> {run: (params list, info)}. fit_kw(run) adds keyword arguments to fit (the new tree's resume state); empty at
    673d8444. init_map (None at 673d8444 / in the comparison): applied to the init params (the sensitivity check of R20b).
    est_a / pred_a: the trainers' constants exactly (few epochs). est_b / pred_b: same code path with a large lr,
    short patience and an early lr drop so the patience counter, early stop and lr drop branches are exercised."""
    from HighOrderIntegration.ml import models_jax as mj
    from HighOrderIntegration.ml.training import train_estimator_jax as E, train_predictor_jax as P
    (G, Gv), (H, Hv) = fixtures(); out = {}
    spec = mj.arch('estimator')
    for run, c in (('est_a', dict(epochs=6, lr=E.LR, wd=E.WD, patience=E.PATIENCE, lr_drop_epoch=E.LR_DROP_EPOCH)),
                   ('est_b', dict(epochs=20, lr=3e-2, wd=E.WD, patience=3, lr_drop_epoch=3))):
        seed = 0; perm_seed = 0                                  # trainer: init default_rng(seed), permutations default_rng(perm_seed)
        p0 = mj.init(spec, np.random.default_rng(seed)); p0 = init_map(p0) if init_map else p0
        out[run] = mj.fit(p0, spec, G, Gv, np.random.default_rng(perm_seed), E.BATCH, **c, **fit_kw(run))
    spec = mj.arch('small', H[0][0].shape[1])
    for run, c in (('pred_a', dict(epochs=4, lr=P.LR, wd=P.WD, patience=P.PATIENCE, lr_drop_epoch=P.LR_DROP_EPOCH)),
                   ('pred_b', dict(epochs=6, lr=P.LR, wd=P.WD, patience=P.PATIENCE, lr_drop_epoch=2))):
        rng = np.random.default_rng(0)                           # trainer: ONE Generator for the init and every permutation
        p0 = mj.init(spec, rng); p0 = init_map(p0) if init_map else p0
        out[run] = mj.fit(p0, spec, H, Hv, rng, P.BATCH, **c, **fit_kw(run))
    return out

def to_arrays(res):
    a = {}
    for run, (params, info) in res.items():
        a[f'{run}/history'] = np.array(info['history'], dtype=np.float64)
        a[f'{run}/scalars'] = np.array([info['best_epoch'], info['epochs_run'], info['steps']], dtype=np.int64)
        a[f'{run}/best_val'] = np.array([info['best_val']], dtype=np.float64)
        for i, q in enumerate(params): a[f'{run}/param{i}'] = np.asarray(q, dtype=np.float64)
    return a

MAX_ULP_R20B = 4      # R20b (Sanaa 2026-10-20): cross-host tolerance, at most 4 ulp per float64 value

def ulp_gap(a, b):
    """per-value distance in units in the last place of two float64 arrays (0 = bit-identical; +-0 count as 0 apart).
    Non-finite on either side -> inf unless both bit-identical."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64)); b = np.ascontiguousarray(np.asarray(b, dtype=np.float64))
    def ordered(x):                                                # monotone map float64 -> int (lexicographic order of floats)
        i = x.view(np.int64).astype(object)
        return np.where(i < 0, -(i & 0x7FFFFFFFFFFFFFFF), i)
    g = np.abs(ordered(a) - ordered(b)).astype(np.float64)
    same = a.view(np.uint64) == b.view(np.uint64)
    g[~(np.isfinite(a) & np.isfinite(b)) & ~same] = np.inf
    return g

def compare(gold, new, max_ulp=0):
    """-> (problems, max ulp gap over every float64 value). Keys, shapes, dtypes and int64 values must be EXACTLY equal;
    float64 values within max_ulp ulp (0 = bit for bit, R20a; MAX_ULP_R20B = the R20b cross-host tolerance)."""
    probs, worst = [], 0.0
    if sorted(gold) != sorted(new): return [f'keys differ: {sorted(set(gold) ^ set(new))}'], np.inf
    for k in sorted(gold):
        a, b = gold[k], new[k]
        if a.shape != b.shape or a.dtype != b.dtype: probs.append(f'{k}: shape/dtype {a.shape} {a.dtype} vs {b.shape} {b.dtype}'); continue
        if a.dtype == np.int64:
            if not np.array_equal(a, b): probs.append(f'{k}: int values differ {a} vs {b}')
            continue
        g = float(np.max(ulp_gap(a, b))) if a.size else 0.0; worst = max(worst, g)
        if not g <= max_ulp: probs.append(f'{k}: {g:g} ulp > {max_ulp} (max |diff| {float(np.max(np.abs(a - b)))})')
    return probs, worst

def encode(arrays):
    """{key: array} -> JSON-safe {key: {dtype, shape, values}}: float64 as float.hex() (exact bytes), int64 as ints"""
    return {k: dict(dtype=str(a.dtype), shape=list(a.shape),
                    values=[float(x).hex() for x in a.ravel()] if a.dtype == np.float64 else [int(x) for x in a.ravel()]) for k, a in arrays.items()}

def decode(enc):
    """inverse of encode (bit-exact)"""
    out = {}
    for k, e in enc.items():
        v = [float.fromhex(x) for x in e['values']] if e['dtype'] == 'float64' else e['values']
        out[k] = np.array(v, dtype=e['dtype']).reshape(e['shape'])
    return out

if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    sys.path.insert(0, root)
    import HighOrderIntegration.ml.models_jax as mj
    assert os.path.abspath(mj.__file__).startswith(os.path.abspath(root)), mj.__file__
    import hashlib, subprocess
    ml = os.path.dirname(os.path.abspath(mj.__file__))
    shas = {k: hashlib.sha256(open(os.path.join(ml, k), 'rb').read()).hexdigest()
            for k in ('models_jax.py', 'training/train_estimator_jax.py', 'training/train_predictor_jax.py')}
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True).stdout.strip()
    import json
    with open(out, 'w', newline=chr(10)) as fh:
        json.dump(dict(source_commit=commit, source_sha256=shas, arrays=encode(to_arrays(runs()))), fh, indent=0, sort_keys=True)
    print('commit', commit, shas)
    print('wrote', out, 'from', mj.__file__)
