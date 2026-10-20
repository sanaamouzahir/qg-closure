"""benchmark/cost.py — the cost model (counted, never wall time) and cost-at-target-error.
    C = w_f (n_f + w_ft n_ft) + w_J n_J + w_L n_L + r_heat n_S + w_phi n_phi + [network]
        + (fft_flops n_fft + rfft_flops n_rfft) log2(n) / flops_per_f_point
    [network] = 2 MAC / (n * flops_per_f_point) (price nn = 'macs', declared)  or  w_NN n_NN (nn = 'measured', R13)
R13 (Sanaa, 19 Oct night): count the REQUEST exactly, price it by MEASUREMENT. The phi-action is its own primitive n_phi
(exact count of requests), priced w_phi: in the measured currency 'costm' w_phi = mean t_phi / mean t_f of the run (row
field); in C_5 / C_1 / C_5^3D the declared comparability weight d_phi (r_heat + w_L), d_phi = 5 (the 18 Oct charge: 5
solves + 5 L-applications). n_kryphi (the Krylov vectors) is RECORDED ONLY, never priced. The network: n_MAC and n_NN
(forward passes) exact; w_NN = mean t_NN / mean t_f measured per run (row field), priced in 'costm'.
n_f: right-hand sides, n_J: tangents, n_L: applications of L, n_S: shifted solves (I - g dt L) x = b, MAC: multiply-
accumulates of the learned components, n_ft: evaluations of f_t (priced w_ft = Equation.ft_cost f per evaluation, a row
field; 0.1 for a prescribed source, 1 for a complex-step f). THE COUNTS ARE EXACT INTEGERS MEASURED IN THE RUN (every primitive call increments
one counter, integrators/base.py: _f, _jvp, _jac (the tangents actually evaluated: p of a comb-probed stencil Jacobian,
n of a dense one), _Lv, heat_solve, phi_apply = the shifted solves its Krylov basis actually performs, nfft / nrfft = the length-n FFTs of the ML features). A CURRENCY is the declared price of
each primitive in f-units on the target machine/dimension (PRICES below); it is applied to the stored counts and any row
can be re-priced later from them (reprice) without rerunning anything (v5, 19 Oct). Every price key is explicit and
reprice() raises on a missing counter or price key: nothing is defaulted (merge rule, 19 Oct).
Counted currencies on every row (names fixed by Sanaa, 18 Oct evening; weights explicit 19 Oct):
  'cost'   C_5: w_f = 1, w_J = 1, w_L = 1/2, r_heat = 5 (solve = 5 f), ML at 30 flops per f-point;
  'cost1d' C_1: the same with r_heat = 1 (a 1-D tridiagonal solve costs about one f);
  'cost3d' C_5 with ML at 3000 flops per f-point (the declared 3-D right-hand side).
The start's cost in each currency (START_KEY) is reprice() of the start's own counters (row fields nf_start, nft_start, nJ_start,
nL_start, nS_start, nMAC_start, written by protocols.run_one from Counters.start_counts).
'wall' is the measured wall time (one run, one core) and is reported beside the counts, never alone.
WALL_REPORTED = False (Sanaa R6, 19 Oct): until the v5 banded solver lands, wall stays in the rows but goes into NO table or
figure (compare.py, figures.py read this one constant).
dt_max(): the ONE reader of the bisected stability limit (results/limits/<group>/, written by protocols.save_limit through
benchmark/group.py); compare.py and figures.py both use it (review M1, 19 Oct)."""
import os, json, math
from .. import paths
from ..io.naming import parse_label
WALL_REPORTED = False
PRICE_KEYS = ('w_f', 'w_J', 'w_L', 'r_heat', 'w_phi', 'nn', 'flops_per_f_point', 'fft_flops', 'rfft_flops', 'fft', 'w_feat', 'w_Jrem')
# follow-up (20 Oct): fft = 'flops' (declared fft_flops / rfft_flops n log2 n per transform) | 'measured' (w_fft per transform,
# the run's row field); w_feat = price of one run-time feature construction (FFTs excluded): 0.0 in the declared currencies
# (as before), 'measured' (row field w_feat) in costm
# w_Jrem (ML-3, 20 Oct): price of one exact remainder tangent (J - L) f (row counter nJrem, the ndot='analytic' arms).
# Declared currencies: w_Jrem = 1.0, a DECLARED price of one tangent-equivalent (the remainder tangent is the tangent of a
# part of f, charged like a full tangent: no saving is claimed in the declared currencies on F3/F4/F6). costm: MEASURED
# (row field w_Jrem = mean t_Jrem / mean t_f). Rows written before the nJrem counter existed made no such request: nJrem 0.
D_PHI = 5      # R13: kept ONLY as the declared comparability weight of one phi-action (d_phi solves + d_phi L-applications)
MEASURED = 'measured'      # a price taken from the row's own measured weight (w_phi, w_NN)
# fft_flops / rfft_flops: flops of one length-n complex / real FFT per n log2 n (Cooley-Tukey radix-2 counts, Van Loan 1992:
# 5 n log2 n complex, 2.5 n log2 n real); the transforms themselves are COUNTED (nfft, nrfft) where the ML features do them
PRICES = {
    'cost':   dict(w_f=1.0, w_J=1.0, w_L=0.5, r_heat=5.0, w_phi=D_PHI * (5.0 + 0.5), nn='macs', flops_per_f_point=30.0, fft_flops=5.0, rfft_flops=2.5, fft='flops', w_feat=0.0, w_Jrem=1.0),
    'cost1d': dict(w_f=1.0, w_J=1.0, w_L=0.5, r_heat=1.0, w_phi=D_PHI * (1.0 + 0.5), nn='macs', flops_per_f_point=30.0, fft_flops=5.0, rfft_flops=2.5, fft='flops', w_feat=0.0, w_Jrem=1.0),
    'cost3d': dict(w_f=1.0, w_J=1.0, w_L=0.5, r_heat=5.0, w_phi=D_PHI * (5.0 + 0.5), nn='macs', flops_per_f_point=3000.0, fft_flops=5.0, rfft_flops=2.5, fft='flops', w_feat=0.0, w_Jrem=1.0),
    # R13: C_5 with the phi-action and the network priced by the run's MEASURED weights (row fields w_phi, w_NN)
    'costm':  dict(w_f=1.0, w_J=1.0, w_L=0.5, r_heat=5.0, w_phi=MEASURED, nn=MEASURED, flops_per_f_point=30.0, fft_flops=5.0, rfft_flops=2.5, fft=MEASURED, w_feat=MEASURED, w_Jrem=MEASURED),
}
CURRENCIES = {'cost': 'C_5', 'cost1d': 'C_1', 'cost3d': 'C_5^{3\\mathrm{D}}', 'costm': 'C_5^{\\mathrm{meas}}', 'wall': 't_{\\mathrm{wall}}'}
COUNTED = ('cost', 'cost1d', 'cost3d', 'costm')
START_KEY = {'cost': 'cost_start', 'cost1d': 'cost_start1d', 'cost3d': 'cost_start3d', 'costm': 'cost_startm'}     # the start's cost per currency
COUNTERS = ('nf', 'nft', 'nJ', 'nL', 'nS', 'nphi', 'nNN', 'nMAC', 'nfft', 'nrfft', 'nfeat')   # the priced counters (row also needs n: the problem size,
                                                                # w_ft: the equation's declared price of one f_t, Equation.ft_cost; the
                                                                # measured currency also w_phi, w_NN). nkryphi: recorded, never priced
assert set(PRICES) == set(COUNTED) and all(set(p) == set(PRICE_KEYS) for p in PRICES.values())

def reprice(row, price, suffix=''):
    """the cost of a stored row under a price dict, from its exact counters row[k + suffix] (k in COUNTERS) and row['n'].
    Same arithmetic, in the same order, as Counters.cost (bit-identical to the stored currencies). Raises KeyError on a
    missing counter or price key and ValueError on a non-finite counter: a cost is never defaulted or guessed."""
    miss = [k for k in PRICE_KEYS if k not in price]
    if miss: raise KeyError(f'reprice: price lacks {miss}')
    if price['nn'] not in ('macs', MEASURED): raise ValueError(f"reprice: price nn must be 'macs' or {MEASURED!r}, got {price['nn']!r}")
    if price['fft'] not in ('flops', MEASURED): raise ValueError(f"reprice: price fft must be 'flops' or {MEASURED!r}, got {price['fft']!r}")
    meas = [k for k, on in (('w_phi', price['w_phi'] == MEASURED), ('w_NN', price['nn'] == MEASURED), ('w_fft', price['fft'] == MEASURED),
                             ('w_feat', price['w_feat'] == MEASURED)) if on]
    need = [k + suffix for k in COUNTERS] + ['n', 'w_ft'] + meas
    miss = [k for k in need if k not in row or row[k] is None or row[k] == '']
    if miss: raise KeyError(f'reprice: row lacks counters {miss}')
    v = {k: float(row[k + suffix]) for k in COUNTERS}; n = float(row['n']); w_ft = float(row['w_ft'])
    if not all(math.isfinite(x) for x in list(v.values()) + [n, w_ft]): raise ValueError(f'reprice: non-finite counter in {v}, n={n}, w_ft={w_ft}')
    w_phi = float(row['w_phi']) if price['w_phi'] == MEASURED else float(price['w_phi'])
    c = price['w_f'] * (v['nf'] + w_ft * v['nft']) + price['w_J'] * v['nJ'] + price['w_L'] * v['nL'] + price['r_heat'] * v['nS']
    if v['nphi']:                                   # the phi-action: its own primitive (R13), never expanded into solves
        if not math.isfinite(w_phi): raise ValueError(f'reprice: phi-actions made but w_phi = {w_phi} (not measured)')
        c += w_phi * v['nphi']
    if price['nn'] == MEASURED:
        w_NN = float(row['w_NN'])
        if v['nNN']:
            if not math.isfinite(w_NN): raise ValueError(f'reprice: network evaluated but w_NN = {w_NN} (not measured)')
            c += w_NN * v['nNN']
    elif v['nMAC'] and n:
        c += 2.0 * v['nMAC'] / (n * price['flops_per_f_point'])
    nrem = float(row.get('nJrem' + suffix) or 0.0)          # counter added 20 Oct: a row written before it made no such request
    if nrem:
        w_rem = float(row['w_Jrem']) if price['w_Jrem'] == MEASURED else float(price['w_Jrem'])
        if not math.isfinite(w_rem): raise ValueError(f'reprice: remainder tangents made but w_Jrem = {w_rem} (not measured)')
        c += w_rem * nrem
    if price['fft'] == MEASURED:
        nt = v['nfft'] + v['nrfft']
        if nt:
            w_fft = float(row['w_fft'])
            if not math.isfinite(w_fft): raise ValueError(f'reprice: FFTs made but w_fft = {w_fft} (not measured)')
            c += w_fft * nt
    elif (v['nfft'] or v['nrfft']) and n:
        c += (price['fft_flops'] * v['nfft'] + price['rfft_flops'] * v['nrfft']) * math.log2(n) / price['flops_per_f_point']
    if v['nfeat']:
        w_feat = float(row['w_feat']) if price['w_feat'] == MEASURED else float(price['w_feat'])
        if not math.isfinite(w_feat): raise ValueError(f'reprice: features built but w_feat = {w_feat} (not measured)')
        if w_feat: c += w_feat * v['nfeat']
    return c

def _fin(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def cost_at(rows, target, key='cost'):
    """the cheapest stable run meeting the target, capped by the log-log interpolation at the first crossing of the
    ladder; 'stability-limited' when the coarsest stable step already beats the target. A non-finite or non-positive
    value of `key` on a stable run gives (None, 'invalid') — never a guessed number."""
    st = sorted([r for r in rows if r['stable'] and not r.get('rejected_regime') and r['err'] > 0], key=lambda r: r['dt'], reverse=True)
    if not st: return None, 'unstable'
    if not all(_fin(r.get(key)) and r[key] > 0 for r in st): return None, 'invalid'
    met = [r[key] for r in st if r['err'] <= target]
    if st[0]['err'] <= target:
        v = min(met); return v, ('stability-limited' if v == st[0][key] else 'interp')
    for a, b in zip(st[:-1], st[1:]):
        if a['err'] > target >= b['err']:
            la, lb = math.log(a['err']), math.log(b['err']); w = (la - math.log(target)) / (la - lb)
            v = math.exp((1 - w) * math.log(a[key]) + w * math.log(b[key]))
            return (min(v, min(met)) if met else v), 'interp'
    return None, 'not reached'

def steady_rows(rows, key='cost'):
    """rows with the counted start-up removed from `key` and the remainder scaled to the whole interval (what a long
    run pays). Exact in every currency: the start's cost is the row field START_KEY[key] (protocols.run_one: reprice of
    the start's counters), else reprice of the row's *_start counters; without either the row is dropped (the table cell
    reads '—'). No currency is derived from another and no start is assumed to be zero (merge rule, 19 Oct)."""
    out = []
    for r in rows:
        cs = r.get(START_KEY[key], None)
        if cs in (None, '') and all(r.get(k + '_start') not in (None, '') for k in COUNTERS):
            cs = reprice(r, PRICES[key], suffix='_start')      # the start's cost from its own counters (no assumed value)
        if not _fin(cs): continue                              # start unknown / failed before it ended: dropped, never guessed
        ns = int(r.get('nsteps', 0) or 0); N = int(r['N']); r2 = dict(r)
        if cs > 0 and ns > 0 and _fin(r.get(key)): r2[key] = max(float(r[key]) - cs, 1.0) * N / ns
        out.append(r2)
    return out

def limit_path(group, physics, M, scheme):
    """results/limits/<group>/<physics>__N<M>__<scheme>.json — the name protocols.save_limit writes"""
    return os.path.join(paths.results_dir('testing', 'json', 'limits', group), f'{physics}__N{int(M)}__{scheme}.json')

def dt_max(group, rows, scheme, missing='raise'):
    """(dt_max, capped) of one (setting, M, scheme) from the bisection file; rows = that pair's rows. (None, False) when no
    stable row exists or the stored value is not finite and positive. A missing file raises FileNotFoundError
    (missing='raise') or gives (None, False) (missing='none'); the coarsest stable rung is never substituted for it."""
    st = [r for r in rows if r['scheme'] == scheme and r['stable'] and not r.get('rejected_regime') and r['err'] > 0]
    if not st: return None, False
    fn = limit_path(group, parse_label(st[0]['label'])['physics'], st[0]['M'], scheme)
    if not os.path.exists(fn):
        if missing == 'raise': raise FileNotFoundError(f'no stability limit {fn} (run the ladder through benchmark/group.py or run.py ladder)')
        return None, False
    with open(fn) as fh: d = json.load(fh)
    tl = parse_label(d['label']).get('t') if d.get('label') else None; tr = float(st[0]['T'])
    if tl is None or abs(tl - tr) > 1e-12 * max(1.0, abs(tr)):       # the limit file name has no T: a limit bisected at another T is stale
        raise ValueError(f'stability limit {fn} is for T = {tl}, the rows are at T = {tr} (rerun the ladder; F4 default T changed 2 -> 5 on 19 Oct)')
    v = float(d['dt_max'])
    if not (math.isfinite(v) and v > 0): return None, False
    return v, bool(d.get('capped', False))
