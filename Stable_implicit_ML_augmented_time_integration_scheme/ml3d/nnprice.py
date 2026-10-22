"""ml3d/nnprice.py -- the per-key price hook of the 3-D nets and feature builders, so Cmeas can price them (3-D analogue of
HOI benchmark/group.price_arm_nets + the net / feature rows of benchmark/prices.py).

Keys (the ledger keys the scheme charges, integrators/tools/ledger3d.py): nn[<net name>] for one forward pass of a net
(net.infer on one sample: the scheme's call), feat[<builder>] for one whole feature build (the scheme times each build as
ONE key, the builders charge nothing inside).
Protocol (the _unit_costs / prices protocol): one warm call (compile), then 3 interleaved rounds of N_UNIT = 11 timed calls of
every key; every timer stops after jax.block_until_ready on the output (asynchronous dispatch); median_s = median over the
three round medians; min / max / q25 / q75 over all 33 timings; compile seconds of the warm call reported apart.
Rows: the HOI price-table COLUMNS (key, median_s, min_s, max_s, q25_s, q75_s, K_per_batch, n_trials, n_warm, node,
warning), written / appended to <out>.csv (append refuses a duplicate key or other columns).  Run on the GPU node of the
price job, at the realistic state of the price table (plan section 5.4), never on a login node."""
import csv
import os
import socket
import time

import numpy as np

COLUMNS = ('key', 'median_s', 'min_s', 'max_s', 'q25_s', 'q75_s', 'K_per_batch', 'n_trials', 'n_warm', 'node', 'warning')
N_UNIT = 11
ROUNDS = 3


def _sync(out):
    try:
        import jax
        jax.block_until_ready(out)
    except ImportError:
        pass
    return out


def net_key(net):
    try:
        from integrators.tools import ledger3d as LG
        return LG.net_key(net)
    except Exception:                                    # noqa: BLE001  ledger3d absent: the same rule on meta['name']
        return 'nn[%s]' % net.meta.get('name', type(net).__name__)


def feat_key(name):
    return 'feat[%s]' % name


def price_calls(calls, n_unit=N_UNIT, rounds=ROUNDS, node=None):
    """calls: {key: zero-argument callable}.  Returns ({key: row}, {key: compile/warm seconds})"""
    node = node or socket.gethostname()
    warm = {}
    for k, fn in calls.items():
        t1 = time.perf_counter()
        _sync(fn())
        warm[k] = time.perf_counter() - t1
    per = {k: [] for k in calls}
    allt = {k: [] for k in calls}
    for _ in range(rounds):                              # interleaved: a drift hits every key alike
        for k, fn in calls.items():
            ts = []
            for _ in range(n_unit):
                t1 = time.perf_counter()
                _sync(fn())
                ts.append(time.perf_counter() - t1)
            per[k].append(float(np.median(ts)))
            allt[k] += ts
    rows = {}
    for k in calls:
        a = np.array(allt[k])
        rows[k] = dict(key=k, median_s=float(np.median(per[k])), min_s=float(a.min()), max_s=float(a.max()),
                       q25_s=float(np.quantile(a, 0.25)), q75_s=float(np.quantile(a, 0.75)), K_per_batch=1,
                       n_trials=int(a.size), n_warm=1, node=node, warning='')
    return rows, warm


def net_calls(nets_inputs):
    """[(net, args tuple)] -> {nn[<name>]: callable}: one net.infer(*args) per call (the scheme's call)"""
    out = {}
    for net, args in nets_inputs:
        out[net_key(net)] = (lambda n=net, a=args: n.infer(*a))
    return out


def feature_calls(builders):
    """{builder name: zero-argument callable building the features on the realistic state} -> {feat[name]: callable}"""
    return {feat_key(k): fn for k, fn in builders.items()}


def scheme_feature_builders(F3, state, fields, h):
    """the three run-time builders of the scheme on a realistic state dict (u, un, um, uq, f, fm, fq, dup, dup_prev,
    alpha) with the run's Fields: feat[pass_channels], feat[est_features], feat[pred_channels3].
    Single source of every price (no double pricing): the scheme charges the kappa and speed fields as their own keys
    ('kappa', 'speed', integrators/scheme/rhem3.RHEM3.kappa / .speed) and hands the builder the precomputed fields, so
    the fields are computed HERE, outside the timed callables; a feat[...] price is the builder alone."""
    u, un = state['u'], state['un']
    kap, spd = fields.kappa(u), fields.speed(u)               # the pass net's fields (at the iterate)
    kap_n, spd_n = fields.kappa(un), fields.speed(un)         # the estimator's / predictor's fields (at u_n)
    return {
        'pass_channels': lambda: F3.pass_channels(state['dup'], state.get('dup_prev'), u, un, kap, spd, h, fields.dx,
                                                  rate=0.1),
        'est_features': lambda: F3.est_features(state['alpha'], h, kap_n, fields.dx, fields.w, ewom=F3.EWOM_RHEM3),
        'pred_channels3': lambda: F3.pred_channels3(state['uq'], state['um'], un, state['fq'], state['fm'], state['f'], h,
                                                    kap_n, spd_n, fields.dx),
    }


def write_rows(path, rows, append=True):
    """write / append rows (dict key -> row) to a price CSV; refuses duplicate keys and foreign columns"""
    have = {}
    if append and os.path.exists(path):
        with open(path, newline='') as fh:
            r = csv.DictReader(fh)
            if tuple(r.fieldnames or ()) != COLUMNS:
                raise ValueError('%s: columns %s != %s' % (path, r.fieldnames, COLUMNS))
            for row in r:
                have[row['key']] = row
    dup = sorted(set(have) & set(rows))
    if dup:
        raise ValueError('%s: keys already priced: %s' % (path, dup))
    for k, r in rows.items():
        if not (np.isfinite(r['median_s']) and r['median_s'] > 0 and r['min_s'] <= r['median_s'] <= r['max_s']):
            raise ValueError('price %s: bad row %s' % (k, r))
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS))
        w.writeheader()
        for row in have.values():
            w.writerow(row)
        for k in rows:
            w.writerow({c: (repr(rows[k][c]) if isinstance(rows[k][c], float) else rows[k][c]) for c in COLUMNS})
    os.replace(tmp, path)
    return path


DEFAULT_NETS = (('N2', 'dil4', 'full'), ('N2', 'dil4', 'sep'), ('N2', 'dil2t', 'full'), ('N2', 'dil2t', 'sep'),
                ('P1', 'small', 'full'), ('P1', 'small', 'sep'), ('N3', None, None))


def realistic_state(prob, u0, h):
    """a state dict for the feature builders at u0 (the price table's state): f0 = f(u0); a Picard increment and an alpha
    of the scheme's typical size (1e-3 h f0; the price of a build does not depend on the values)"""
    f0 = prob.f(u0, 0.0)
    return dict(u=u0 + h * f0, un=u0, um=u0 - h * f0, uq=u0 - 2.0 * h * f0, f=f0, fm=f0, fq=f0, dup=1e-3 * h * f0,
                dup_prev=5e-4 * h * f0, alpha=1e-3 * h * f0)


def _context(prob, u0, h, fields):
    from ml3d import features3d as F3
    from ml3d.fields3d import Fields
    fields = fields if fields is not None else Fields.from_context(prob.cx, prob.w)
    if h is None:
        h = float(getattr(prob.cx.S, 'h_rk3', 1e-4))
    st = realistic_state(prob, u0, h)
    return F3, fields, h, scheme_feature_builders(F3, st, fields, h)


def feature_price_calls(prob, u0, h=None, fields=None):
    """{feat[pass_channels], feat[est_features], feat[pred_channels3]: callable}: one build each on precomputed kappa /
    speed fields (the builders' own cost, net of the fields, which have their own keys)"""
    _, _, _, b = _context(prob, u0, h, fields)
    return feature_calls(b)


def net_price_calls(prob, u0, nets, h=None, fields=None):
    """{nn[<net name>]: callable}: one net.infer per call on the inputs the scheme gives that kind of net (N2: the pass
    channels + constants, P1: the predictor channels + constants, N3: the 9 standardised features).  nets: models3d.Net3D
    objects -- for the ARMS' prices, the TRAINED nets loaded from their manifests (load_trained), whose meta['name'] is the
    key the arms charge"""
    _, _, _, b = _context(prob, u0, h, fields)
    x2, c2, _ = b['pass_channels']()
    xp1, cp1, _ = b['pred_channels3']()
    f9, _, _ = b['est_features']()
    import numpy as _np
    z = _np.asarray(f9, dtype=_np.float64)
    args = {'N2': (x2, c2), 'P1': (xp1, cp1), 'N3': (z,)}
    return net_calls([(n, args[n.kind]) for n in nets])


def load_trained(model_dirs):
    """the trained nets of the arms from their model folders (manifest + weights; models3d.load_net)"""
    from ml3d import models3d
    return [models3d.load_net(d) for d in model_dirs]


def untrained_default_nets():
    """UNTRAINED nets of every default architecture (a forward's cost depends on the architecture only): the scaling
    study and the key-coverage test; never the arms' prices (their keys are the trained nets' names)"""
    from ml3d import models3d
    return [models3d.build(k, a, variant=v or 'full', name='%s_%s_%s' % (k, a, v) if k != 'N3' else 'N3_mlp')
            for k, a, v in DEFAULT_NETS]


def price_callables(prob, u0, nets=None, h=None, fields=None):
    """{key: zero-argument callable} for integrators/tools/prices3d (extra=...): the three feature builds (net of kappa /
    speed) and one net.infer of each net.  nets: a list of models3d.Net3D; None -> the model folders in env
    ML3D_PRICE_NETS (comma-separated), else untrained_default_nets()."""
    calls = feature_price_calls(prob, u0, h=h, fields=fields)
    if nets is None:
        env = os.environ.get('ML3D_PRICE_NETS')
        nets = load_trained([p.strip() for p in env.split(',') if p.strip()]) if env else untrained_default_nets()
    calls.update(net_price_calls(prob, u0, nets, h=h, fields=fields))
    return calls
