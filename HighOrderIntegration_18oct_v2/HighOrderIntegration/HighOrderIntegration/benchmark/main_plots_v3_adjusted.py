"""benchmark/main_plots_v3_adjusted.py -- the 1-D v3 main plots with the ADJUSTED cost of the SANAA ML variants (5 with the NN2-only run)
(Sanaa's ruling, 22 Oct). Nothing is rerun: the adjustment is deduced from what the fullT job already measured.

  C_adj = C_meas - C_start - C_refresh - C_rerun                          (ML variants only; comparators keep C_meas)
  C_rerun   = n_refresh_net_rerun x pi_rerun / pi_f  (pass_stop='corrected_rate' arms: the pass net re-run after an in-pass refresh
              belongs to the refresh -- coordinator ruling 22 Oct). pi_rerun = RERUN_MULTISET below + the arm's pass-net nn key
              (cost convention group.COST_CONVENTION = nofeat_nobk_arith_v1: no feat key, no bookkeeping norms / secant; the nn
              key at its arithmetic price from the ledger json's price_overrides). Rows of an older convention: FAILED (re-run). Column missing: 0 for any other pass_stop, FAILED for corrected_rate.
  C_start   = the run's 'start' ledger component priced with the run's own price table (the recorded start part of C_meas)
  C_refresh = n_refresh x pi_refresh / pi_f
     n_refresh  = the slow-pass L refreshes of the main steps (rhem3.py corrections(): rate > picard_rate -> refreshed += 1,
                  nLrefresh += 1, S[0] = setup(L(u)), g = G(u)); the source is written per row (column n_refresh_source)
     pi_refresh = the price of the work one such refresh redoes, from the run's own ledger keys and price table:
                  L_form x1 | E^-1 set-up: every gbtrf / wood_setup key of the run x1 and 'scale[n]' x n_diag (the h L scaling)
                  | r = P(X) u_n + ... : 2 L_apply, 3 scale, 13 axpy | one G(u): f, jv, f_t (non-autonomous only), 3 L_apply,
                  15 axpy, 4 scale, every gbtrs / wood_apply key x1, 1 caxpy | dup = -g: 1 scale (its norm |dup| is
                  bookkeeping, component 'bk': not in C_meas, not deducted) (REFRESH_MULTISET below; the counts are those
                  rhem3.py / rhem2.py / banded.py charge on that path)
  Comparators: no SANAA start ramp and no slow-pass refresh: unchanged (BDF4's start is already free).

  cost_vs_error/<group>_M<M>/<setting>.png  error at T vs cost, 2 x 2 panels = the comparator pairs (as main_plots_v3)
  cost_vs_M/<case>/<setting>.png            rows = the 4 comparator pairs, columns = |e(T)| = 1e-3, 1e-6, 1e-8; each panel =
                                            the cost to reach that error vs M (log axes): the ML variants (C_adj) + the pair (C_meas).
                                            Read-off = benchmark/cost.cost_at (the F-M rule of perf_plots): log-log interpolation
                                            between the bracketing stable rungs, never extrapolated; open marker = the coarsest
                                            stable rung already beats the target (cost_at 'stability-limited': an upper bound)
  case = T1 + T1hiM (M = 256 and 512..2048) etc.; order/ and max_dt/ are not touched.
  csv  <T>/csv/<PKG>_main_plots/adjusted_cost.csv (one line per ML row: the deduction) + cost_at_levels.csv (every read-off)
  md   <T>/md/<PKG>_main_plots/captions_adjusted.md

  python -m HighOrderIntegration.benchmark.main_plots_v3_adjusted --root $R --dry-run
  python -m HighOrderIntegration.benchmark.main_plots_v3_adjusted --root $R
Exit 2: no test stem; 3: stems but 0 PNG written; 4: an ML row failed the checks (C_adj <= 0, C_adj > C_meas, non-finite,
ledger C_meas != table C_meas, price-table sha mismatch, missing refresh count): every failure is in adjusted_cost.csv."""
import os, re, sys, csv, json, math, argparse, hashlib, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from . import main_plots_v3 as MP
from . import ledger as LG
from . import group as BG
from .cost import cost_at
from .figures import equation_title

PKG = MP.PKG
PAIRS, ML_ARMS, ML_HUE, COMP_HUE, HUE = MP.PAIRS, MP.ML_ARMS, MP.ML_HUE, MP.COMP_HUE, MP.HUE
LEVELS = (1e-3, 1e-6, 1e-8)
YC = r'$C$: $C_{\mathrm{adj}}=C_{\mathrm{meas}}-C_{\mathrm{start}}-C_{\mathrm{refresh}}-C_{\mathrm{rerun}}$ (SANAA + NN), $C_{\mathrm{meas}}$ (comparators)'
CMEAS_RTOL = 1e-9

# ---------------------------------------------------------------- the refresh multiset (code facts, one place)
# per slow-pass refresh, fform path, banded back-end (rhem3.py setup() / G_(); rhem2.py _comb / _horner; banded.py inv_op):
#   setup:  L_form 1; _opscale: scale[n] x n_diag (einv); inv_op(E): one factor per partial-fraction term of E (deg 3: one real
#           pole + one complex pair: gbtrf[r], gbtrf[c] (+ wood_setup[r], wood_setup[c] with periodic corners));
#           r: _comb of 7 terms (deg 2, 14 entries, 3 slots -> 3 scale + 11 axpy) + Horner deg 2 (2 L_apply + 2 axpy)
#   G(u):   f 1, jv 1, f_t 1 (non-autonomous), axpy 1 + 2, _comb of 4 terms (deg 3, 12 entries, 4 slots -> 4 scale + 8 axpy),
#           Horner deg 3 (3 L_apply + 3 axpy), E^-1 apply: gbtrs[r] + gbtrs[c] (+ wood_apply[r], wood_apply[c]) + 1 axpy + 1 caxpy
#   after:  dup = -g: 1 scale; ndp = |dup|: 1 norm
REFRESH_MULTISET = dict(L_form=1, L_apply=2 + 3, f=1, jv=1, f_t=1, scale_fixed=3 + 4 + 1, axpy=11 + 2 + 3 + 8 + 3 + 1, caxpy=1, norm=0)   # norm 0: |dup| after the refresh is bookkeeping (nobk)   # last +1: the E^-1 apply's real partial-fraction term (pf_combination_charge)
FACTOR_SETUP = ('gbtrf[', 'wood_setup[')
# per pass-net re-run after an in-pass refresh (rhem3.py corrections(), pass_stop='corrected_rate', the `continue` branch then _run = 1):
#   net block: feat[pass builder] 1 + nn[pass net] 1, corr = sc * net: scale 1, du = dup + corr: axpy 1, |corr|: norm 1;
#   the secant recomputed after the refresh: axpy 2, norm 2 (rate = |dup - dup_prev + dl| / |dl|)
#   (the refresh's own setup / G / dup = -g / |dup| are REFRESH_MULTISET; the builder's inner charges -- component 'feat' -- are NOT deducted)
#   cost convention nofeat_v1 (Sanaa ruling 22 Oct): no feature-build cost anywhere, so the re-run deducts NO feat key (the feat
#   key is only used to identify the pass-net nn key by its count)
RERUN_MULTISET = dict(scale=1, axpy=1, norm=0)   # nobk: |corr| (1 norm) and the secant (2 axpy + 2 norm) are bookkeeping, not in Cmeas
PASS_FEAT_KEYS = ('feat[_pc_v3]', 'feat[pass_channels]')     # ledger.feat_key of the v3 / v2 pass-net builders (rhem3.py lambda: _pc_v3 / pass_channels)
RERUN_COL = 'n_refresh_net_rerun'
FACTOR_APPLY = ('gbtrs[', 'wood_apply[')

class Bad(ValueError):
    """an ML row whose adjusted cost cannot be deduced exactly (logged, never guessed)"""

# ---------------------------------------------------------------- inputs
def mapped(p, pmap):
    for a, b in pmap:
        if p.startswith(a):
            q = b + p[len(a):]
            return q.replace('/', '\\') if q.startswith('\\\\?\\') else q     # Windows long-path prefix (local samples only)
    return p

def load_json(p):
    with open(p, encoding='utf-8') as fh: return json.load(fh)

_PT = {}
def price_table(doc, pmap):
    """{key: s} of the table the run was priced with (the path and sha256 recorded in its ledger json: single source)"""
    p = mapped(str(doc.get('price_table', '')), pmap)
    if p not in _PT:
        if not os.path.isfile(p): raise Bad(f'price table missing: {p}')
        h = hashlib.sha256()
        with open(p, 'rb') as fh: h.update(fh.read())
        out = {}
        with open(p, newline='') as fh:
            for r in csv.DictReader(fh): out[r['key']] = float(r['median_s'])
        _PT[p] = (out, h.hexdigest())
    pr, sha = _PT[p]
    if doc.get('price_table_sha256') and sha != doc['price_table_sha256']:
        raise Bad(f"price table {os.path.basename(p)}: sha256 {sha[:12]} != the ledger's {str(doc['price_table_sha256'])[:12]}")
    if not pr.get('f', 0) > 0: raise Bad(f'price table {os.path.basename(p)}: no positive price of f')
    return pr

def priced(counts, pr):
    """sum n_k pi_k / pi_f (ledger.price_run's Cmeas) of {key: n}"""
    t = 0.0
    for k, n in counts.items():
        if k not in pr: raise Bad(f'unpriced key {k!r}')
        t += float(n) * pr[k]
    return t / pr['f']

def refresh_counts(doc, M):
    """{key: n} of one slow-pass refresh, with the run's own key names (bandwidth, corners, n) taken from its ledger"""
    tot = doc.get('totals_by_key') or {}
    einv = (doc.get('counts_by_component') or {}).get('einv', {})
    # n = the state length of the run's vector keys (F5: n = M + 1, the p0 slot), taken from its norm[n=..] keys; M if none
    ns = {int(k[len('norm[n='):-1]) for k in tot if k.startswith('norm[n=') and k.endswith(']')}
    if len(ns) > 1: raise Bad(f'norm keys of several lengths {sorted(ns)}: the refresh vector length is ambiguous')
    n = ns.pop() if ns else int(M); vk = lambda kind: f'{kind}[n={n}]'
    lf = [k for k in tot if k.startswith('L_form[')]
    if len(lf) != 1: raise Bad(f'expected one L_form key, found {lf}')
    fs = sorted(k for k in tot if k.startswith(FACTOR_SETUP)); fa = sorted(k for k in tot if k.startswith(FACTOR_APPLY))
    if any(k.startswith('dense_') for k in tot): raise Bad('dense factor keys in the ledger: the refresh price is defined for the banded back-end only')
    g_r = [k for k in fs if k.startswith('gbtrf[') and k.endswith(',r]')]; g_c = [k for k in fs if k.startswith('gbtrf[') and k.endswith(',c]')]
    if len(g_r) != 1 or len(g_c) != 1: raise Bad(f'expected one real and one complex gbtrf key (E of degree 3), found {fs}')
    nset = tot[g_r[0]]
    if not nset or tot[g_c[0]] != nset: raise Bad(f'gbtrf real/complex counts differ: {tot[g_r[0]]} / {tot[g_c[0]]}')
    nsc = einv.get(vk('scale'), 0)
    bw = int(lf[0][len('L_form[bw='):-1]) if lf[0].startswith('L_form[bw=') else None
    if nsc % nset == 0: ndiag = nsc // nset
    elif bw is not None and nsc > (2 * bw + 1) * nset: ndiag = 2 * bw + 1     # a few extra einv scales (e.g. M = 2048, Nt = 8): the full band
    else: raise Bad(f"einv scale[n] {nsc} not a multiple of the set-ups {nset}: n_diag undefined")
    c = collections.Counter({lf[0]: REFRESH_MULTISET['L_form'], 'L_apply': REFRESH_MULTISET['L_apply'], 'f': 1, 'jv': 1,
                             vk('scale'): REFRESH_MULTISET['scale_fixed'] + ndiag, vk('axpy'): REFRESH_MULTISET['axpy'],
                             vk('caxpy'): REFRESH_MULTISET['caxpy'], vk('norm'): REFRESH_MULTISET['norm']})
    if tot.get('f_t', 0) > 0: c['f_t'] += 1
    for k in fs + fa: c[k] += 1
    return {k: v for k, v in c.items() if v}, ndiag            # zero entries (nobk: the refresh norm) dropped

def arm_pass_stop(*rows):
    """pass_stop of the arm (its arm_opts JSON in the run row / cell; None when absent)"""
    for r in rows:
        ao = (r or {}).get('arm_opts')
        if ao in (None, ''): continue
        try: d = json.loads(ao) if isinstance(ao, str) else dict(ao)
        except (ValueError, TypeError): raise Bad(f'arm_opts not JSON: {ao!r}')
        return d.get('pass_stop')
    return None

def n_rerun(row, cell=None):
    """(n, source) of the pass-net re-runs after an in-pass refresh: column n_refresh_net_rerun of the run row (else the cell);
    missing -> 0 unless pass_stop == 'corrected_rate' (then Bad: never guessed)"""
    for r in (row, cell):
        v = (r or {}).get(RERUN_COL)
        if v not in (None, ''):
            n = MP.f(v)
            if not (math.isfinite(n) and n >= 0 and n == int(n)): raise Bad(f'{RERUN_COL} = {v!r}: not a count')
            return int(n), 'column ' + RERUN_COL
    if arm_pass_stop(row, cell) == 'corrected_rate': raise Bad(f"{RERUN_COL} missing on a pass_stop='corrected_rate' row: the net re-runs cannot be deduced")
    return 0, f'column {RERUN_COL} absent (pass_stop not corrected_rate): 0'

def rerun_counts(doc):
    """{key: n} of one pass-net re-run, with the run's own keys: the pass builder's feat key (PASS_FEAT_KEYS), the nn key charged
    exactly as often as that feat key (one feat build per pass-net call; the estimator's nn key is told apart by its count), the
    vector ops at the run's state length"""
    tot = doc.get('totals_by_key') or {}
    fk = [k for k in PASS_FEAT_KEYS if tot.get(k, 0) > 0]
    if len(fk) != 1: raise Bad(f'expected one pass-net feat key of {PASS_FEAT_KEYS} in the ledger, found {fk}')
    nfeat = tot[fk[0]]; nk = [k for k in tot if k.startswith('nn[') and tot[k] == nfeat]
    if len(nk) != 1: raise Bad(f'pass-net nn key ambiguous: nn keys with count {nfeat} (= {fk[0]}): {nk}')
    ns = {int(k[len('norm[n='):-1]) for k in tot if k.startswith('norm[n=') and k.endswith(']')}
    if len(ns) != 1: raise Bad(f'norm keys of lengths {sorted(ns)}: the re-run vector length is ambiguous')
    n = ns.pop()
    return {nk[0]: 1, **{f'{kind}[n={n}]': c for kind, c in RERUN_MULTISET.items() if c}}      # no feat key, no bookkeeping

def deduce(cell, doc, M, n_ref, pmap, row=None, n_rr=0):
    """the adjusted cost of one ML row -> dict (raises Bad)"""
    pr = price_table(doc, pmap)
    cbc = doc.get('counts_by_component') or {}
    allc = collections.Counter(); keep = collections.Counter(); fx = collections.Counter(); bk = collections.Counter()
    for comp, d in cbc.items():
        allc.update(d)
        for k, n in d.items(): (bk if LG.is_bk_charge(comp, k) else fx if LG.is_feat_charge(comp, k) else keep)[k] += n
    conv = doc.get('cost_convention') or ''; c_cell = MP.f(cell.get('Cmeas'))
    # cost convention group.COST_CONVENTION (nofeat_nobk_arith_v1, Sanaa rulings 22 Oct): no feature-build cost, no bookkeeping
    # (ledger component 'bk', tagged at the scheme's charge sites), the N_2 forward at arithmetic cost (price_overrides in the
    # ledger json). A row priced under an older convention has no bookkeeping tags in its ledger: it cannot be re-costed
    # (its bookkeeping is mixed into the solution keys) -> Bad (re-run it), never a mixed-convention C_adj.
    if conv != BG.COST_CONVENTION:
        raise Bad(f"row priced under cost_convention {conv or 'none'!r}, not {BG.COST_CONVENTION!r}: no bookkeeping tags in its ledger, "
                  f"cannot be re-costed (re-run the arm)")
    ov = {k: float(v) for k, v in (doc.get('price_overrides') or {}).items()}
    pa = dict(pr); pa.update(ov)
    c_led = priced(keep, pa); c_fx = priced(fx, pr); c_bk = priced(bk, pa)
    if not (math.isfinite(c_cell) and abs(c_led / c_cell - 1) <= CMEAS_RTOL):
        raise Bad(f'ledger Cmeas {c_led:.6g} != table Cmeas {c_cell:.6g} (cost_convention {conv})')
    c_nn_timed = sum(keep.get(k, 0) * pr[k] for k in ov if k in pr) / pa['f'] if ov else 0.0
    c_tab = c_led; pr = pa              # every term below priced under the same convention as c_tab
    c_comp = priced({k: n for k, n in cbc.get('start', {}).items() if not LG.is_feat_charge('start', k)}, pr)   # the start part OF C_meas (a feat[...] key booked in 'start' is not in it)
    rc, ndiag = refresh_counts(doc, M); c_unit = priced(rc, pr)
    c_start = c_comp
    rr = rerun_counts(doc) if n_rr else {}; c_rr_unit = priced(rr, pr) if rr else 0.0; c_rr = n_rr * c_rr_unit
    c_ref = n_ref * c_unit; c_adj = c_tab - c_start - c_ref - c_rr
    if not math.isfinite(c_adj): raise Bad('C_adj not finite')
    if c_adj <= 0: raise Bad(f'C_adj {c_adj:.6g} <= 0 (start {c_start:.6g}, refresh {c_ref:.6g}, net re-run {c_rr:.6g})')
    if c_adj > c_tab: raise Bad(f'C_adj {c_adj:.6g} > C_meas {c_tab:.6g}')
    return dict(Cmeas_ledger=c_led, C_feat_excluded=c_fx, C_bookkeeping_excluded=c_bk, cost_convention=BG.COST_CONVENTION, C_nn_timed=c_nn_timed, C_start=c_start, C_start_component=c_comp, n_diag=ndiag, C_refresh_unit=c_unit, C_refresh=c_ref, C_adj=c_adj,
                start_share=c_start / c_tab, refresh_share=c_ref / c_tab, refresh_keys=json.dumps(rc, sort_keys=True),
                C_rerun_unit=c_rr_unit, C_rerun=c_rr, rerun_keys=json.dumps(rr, sort_keys=True))

# ---------------------------------------------------------------- n_refresh (the main-step slow-pass refreshes of a row)
def refresh_lookup(rows_dirs):
    """{(label, legend name): row} of the v3 arm rows (<T>/<PKG>/csv/rows_<group>_M<M>.csv: nsteps, nnewton, nnewton_start,
    nLrefresh, nrampsteps, nsubfb, ...)"""
    out = {}
    for d in rows_dirs:
        if not os.path.isdir(d): continue
        for fn in sorted(os.listdir(d)):
            if not (fn.startswith('rows_') and fn.endswith('.csv')): continue
            for r in MP.read_csv(os.path.join(d, fn)):
                a = r.get('arm')
                if a in MP.ARM_LABELS and MP.ARM_LABELS[a] in ML_HUE: out[(r.get('label'), MP.ARM_LABELS[a])] = r
    return out

def n_refresh(row, doc):
    """(n, source, cross-check) of the slow-pass refreshes of the MAIN steps. nLrefresh alone cannot be used: it also counts the
    start ramp's one-step refreshes (rhem2.py _one_step_solve, refresh_first) and the substep-fallback ones. Ledger identity
    of the main steps (rhem3.py; L_at = 'iterate'): every step forms L at u_n and at the predictor (2), every correction pass
    that does not stop forms L at the iterate (passes - 1), every slow-pass refresh forms it once more, so
        n = L_form['main'] - nsteps - (nnewton - nnewton_start)
    exact when no substep fallback ran (nsubfb = 0); cross-check: nLrefresh - (L_form['start'] - nrampsteps) (equal unless a
    start substep was halved). With a substep fallback the one-step re-solves enter both counts: n is not separable -> 0
    (nothing deducted) and said in the source column."""
    cbc = doc.get('counts_by_component') or {}
    lf = lambda comp: sum(v for k, v in cbc.get(comp, {}).items() if k.startswith('L_form['))
    i = lambda k: int(float(row.get(k) or 0))
    alt = i('nLrefresh') - (lf('start') - i('nrampsteps'))
    if i('nsubfb') > 0:
        return 0, f"not separable: {i('nsubfb')} substep fallback(s) in the run: no refresh deducted", alt
    n = lf('main') - i('nsteps') - (i('nnewton') - i('nnewton_start'))
    if n < 0: raise Bad(f"main-step identity gives n_refresh = {n} < 0 (L_form main {lf('main')}, nsteps {i('nsteps')}, passes {i('nnewton') - i('nnewton_start')})")
    return n, 'ledger identity L_form[main] - nsteps - main passes', alt

# ---------------------------------------------------------------- table assembly
CSV_COLS = ('stem', 'group', 'M', 'setting', 'method', 'Nt', 'dt', 'err', 'stable', 'rejected_regime', 'Cmeas', 'Cmeas_ledger', 'C_feat_excluded', 'C_bookkeeping_excluded', 'C_nn_timed', 'cost_convention', 'C_start',
            'C_start_component', 'C_start_row', 'nLrefresh', 'nsubfb', 'n_refresh', 'n_refresh_source', 'n_refresh_check', 'n_diag', 'C_refresh_unit', 'C_refresh', 'n_refresh_net_rerun', 'n_rerun_source', 'C_rerun_unit', 'C_rerun', 'C_adj', 'start_share', 'refresh_share', 'status',
            'ledger_json', 'refresh_keys', 'rerun_keys')

def plottable(r): return MP.tb(r.get('stable')) and not MP.tb(r.get('rejected_regime')) and MP.f(r.get('err')) > 0

def adjusted_cells(S, cost_root, pmap, nref, extra=()):
    """every cell of every stem with 'C' = C_adj (ML) / C_meas (comparators) -> (cells, log rows, failures)"""
    cells, log, bad = [], [], 0
    for stem, group, M in S:
        for r in MP.cost_table(stem, cost_root, 'cells', extra):
            m = r.get('method'); x = dict(r, stem=stem, group=group, M=M, C=math.nan)
            if m in COMP_HUE: x['C'] = MP.f(r.get('Cmeas')); cells.append(x); continue
            if m not in ML_HUE: continue
            row = {k: r.get(k, '') for k in ('setting', 'method', 'Nt', 'dt', 'err', 'stable', 'rejected_regime', 'Cmeas', 'ledger_json')}
            row.update(stem=stem, group=group, M=M)
            if not plottable(r): row['status'] = 'not drawn (unstable / rejected / no error): no deduction'; log.append(row); cells.append(x); continue
            try:
                lj = mapped(str(r.get('ledger_json') or ''), pmap)
                if not lj or not os.path.isfile(lj): raise Bad(f'ledger json missing: {lj or "(empty column)"}')
                rw = nref.get((r.get('label'), m))
                if rw is None: raise Bad('no run row (rows_<group>_M<M>.csv) for this cell')
                doc = load_json(lj)
                row['n_refresh'], row['n_refresh_source'], row['n_refresh_check'] = n_refresh(rw, doc)
                row['nLrefresh'] = rw.get('nLrefresh'); row['nsubfb'] = rw.get('nsubfb'); row['C_start_row'] = rw.get('C_start')
                row['n_refresh_net_rerun'], row['n_rerun_source'] = n_rerun(rw, r)
                d = deduce(r, doc, M, row['n_refresh'], pmap, rw, row['n_refresh_net_rerun']); row.update(d)
                cs = MP.f(rw.get('C_start'))
                if math.isfinite(cs) and abs(cs - d['C_start_component']) > 1e-9 * max(1.0, cs): raise Bad(f"start component {d['C_start_component']:.6g} != row C_start {cs:.6g}")
                row['status'] = 'ok'; x['C'] = d['C_adj']
            except (Bad, OSError, ValueError, KeyError) as e:
                row['status'] = f'FAILED: {e}'; bad += 1
            log.append(row); cells.append(x)
    return cells, log, bad

def write_csv(p, cols, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, '') for k in cols})

# ---------------------------------------------------------------- 1. cost vs error
def pts(rows):
    st = sorted([r for r in rows if plottable(r) and MP.f(r['C']) > 0], key=lambda r: MP.f(r['Nt']))
    return [MP.f(r['err']) for r in st], [MP.f(r['C']) for r in st]

def costerr_figs(cells, out):
    by = collections.defaultdict(list)
    for r in cells: by[(r['group'], r['M'], MP.physics_of(r['setting']))].append(r)
    files = []
    for (group, M, phys), rs in sorted(by.items()):
        fig, axes = MP.frame(); drawn = []
        for ax, pair in zip(axes, PAIRS):
            for n in ML_ARMS + list(pair):
                xs, ys = pts([r for r in rs if r['method'] == n])
                if not xs: continue
                MP.draw_line(ax, xs, ys, n)
                if n not in drawn: drawn.append(n)
            MP.square_log(ax); ax.set_xlabel(MP.XERR); ax.set_ylabel(r'$C$', fontsize=9); ax.invert_xaxis()
        if not any(n in ML_HUE for n in drawn): plt.close(fig); print(f'adjusted: cost_vs_error {group} M{M} {phys}: no ML point: not written', flush=True); continue
        names = [n for n in ML_ARMS if n in drawn] + [c for p in PAIRS for c in p if c in drawn]
        files.append(MP.finish(fig, MP.title(group, phys, M), MP.proxies(names), os.path.join(out, 'cost_vs_error', f'{group}_M{M}', f'{phys}.png')))
    return files

# ---------------------------------------------------------------- 2. cost vs M at fixed errors
def read_off(rows, level):
    """benchmark/cost.cost_at on one (scheme, M) ladder with key 'C' -> (value or nan, how)"""
    rr = [dict(stable=MP.tb(r.get('stable')), rejected_regime=MP.tb(r.get('rejected_regime')), err=MP.f(r.get('err')) if MP.f(r.get('err')) > 0 else math.inf,
               dt=MP.f(r.get('dt')), C=MP.f(r.get('C'))) for r in rows]
    rr = [r for r in rr if math.isfinite(r['dt'])]
    if not rr: return math.nan, 'no rows'
    v, how = cost_at(rr, level, key='C')
    return (float(v) if v is not None else math.nan), how

def costM_figs(cells, out):
    data = collections.defaultdict(lambda: collections.defaultdict(list)); seen = {}
    for r in cells:
        case = (MP.case_group(r['group']), MP.physics_of(r['setting'])); k = (case, r['M'], r['method'])
        if seen.setdefault(k, r['stem']) != r['stem']:
            print(f"adjusted: {case[1]} M{r['M']} {r['method']}: rows in {seen[k]} and {r['stem']}: {seen[k]} kept", flush=True); continue
        data[case][(r['M'], r['method'])].append(r)
    files, tab = [], []
    for (cg, phys), d in sorted(data.items()):
        Ms = sorted({M for M, _ in d}); grp = next(r['group'] for v in d.values() for r in v)
        val = {}
        for (M, m), rows in d.items():
            for lev in LEVELS:
                v, how = read_off(rows, lev); val[(M, m, lev)] = (v, how)
                tab.append(dict(case=cg, setting=phys, M=M, method=m, level=lev, C=v if math.isfinite(v) else '', how=how,
                                cost='C_adj' if m in ML_HUE else 'C_meas'))
        if not any(math.isfinite(val[(M, m, l)][0]) for (M, m) in d for l in LEVELS if m in ML_HUE): continue
        plt.rcParams.update(MP.STYLE)
        fig, axes = plt.subplots(len(PAIRS), len(LEVELS), figsize=(9.6, 13.0), squeeze=False); drawn = set(); hollow = False
        for i, pair in enumerate(PAIRS):
            for j, lev in enumerate(LEVELS):
                ax = axes[i, j]; got = []
                for n in ML_ARMS + list(pair):
                    xs = [M for M in Ms if (M, n) in d]; ys = [val[(M, n, lev)][0] for M in xs]; hw = [val[(M, n, lev)][1] for M in xs]
                    if not any(math.isfinite(y) for y in ys): continue
                    ml = n in ML_HUE; lw, mk, ms = ML_STYLE_OF(n)
                    for k in range(len(xs) - 1):
                        if math.isfinite(ys[k]) and math.isfinite(ys[k + 1]):
                            ax.plot(xs[k:k + 2], ys[k:k + 2], color=HUE[n], lw=lw, ls='-' if ml else '--', zorder=3 if ml else 2)
                    for x, y, h in zip(xs, ys, hw):
                        if not math.isfinite(y): continue
                        op = h == 'stability-limited'; hollow = hollow or op
                        ax.plot([x], [y], ls='none', marker=mk, ms=ms + 1, color=HUE[n], mfc='white' if op else HUE[n], mew=1.3, zorder=4 if ml else 3)
                        got.append(y)
                    drawn.add(n)
                ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.minorticks_off()
                ax.set_xlim(min(Ms) / 1.3, max(Ms) * 1.3); ax.grid(True, which='major', lw=0.3, alpha=0.5); ax.set_box_aspect(1)
                if got and min(got) > 0: ax.set_ylim(min(got) / 1.6, max(got) * 1.6)
                if i == len(PAIRS) - 1: ax.set_xlabel(r'$M$')
                if i == 0: ax.set_title(rf'$\|e(T)\|=10^{{{int(round(math.log10(lev)))}}}$', fontsize=9)
                if j == 0: ax.set_ylabel(r'$C$ at fixed $\|e(T)\|$', fontsize=8)
        names = [n for n in ML_ARMS if n in drawn] + [c for p in PAIRS for c in p if c in drawn]
        hs = MP.proxies(names)
        if hollow: hs.append(Line2D([0], [0], ls='none', marker='o', ms=5, color='0.3', mfc='white', label='open: coarsest stable rung already below the error'))
        fp = MP.equations(grp).get(phys)
        if fp: fig.suptitle(equation_title(fp[0], fp[1]), fontsize=8.5)
        fig.legend(handles=hs, loc='lower center', ncol=2, frameon=False, fontsize=7.5)
        fig.tight_layout(rect=(0, 0.085, 1, 0.97 if fp else 1), h_pad=1.2)
        p = os.path.join(out, 'cost_vs_M', cg, f'{phys}.png'); os.makedirs(os.path.dirname(p), exist_ok=True); fig.savefig(p, dpi=150); plt.close(fig)
        files.append(p)
    return files, tab

def ML_STYLE_OF(n): return MP.ML_STYLE[n] if n in ML_HUE else (1.2, 's', 3.0)

# ---------------------------------------------------------------- driver
CAPTIONS = """# Main plots with the adjusted ML cost, 1-D full-T results ({pkg})

Cost of the SANAA ML variants (SANAA + NN3; SANAA + NN2 + NN3, out-of-loop / in-loop training; SANAA + NN2 only, exact step 3,
out-of-loop / in-loop training, from the NN2-only run{nn2}):

    C_adj = C_meas - C_start - C_refresh - C_rerun,   C_refresh = n_refresh * pi_refresh / pi_f,   C_rerun = n_rerun * pi_rerun / pi_f

- C_meas: the fullT C_meas (sum_k n_k pi_k / pi_f over the run's exact ledger counts, the run's own price table).
- C_start: the run's 'start' ledger component with the same prices (the start-up ramp; it will change, so it is not counted).
- n_rerun (stop on the corrected rate only): the NN correction evaluated again after an in-pass refresh; it belongs to the refresh,
  so it is deducted: one net call (the arm's pass-net key, at its arithmetic price), 1 scale, 1 axpy (the feature build, the
  norms and the secant are not in C_meas under this cost convention, so they are not deducted).
- n_refresh: the slow-pass refreshes of the main steps (a correction whose rate exceeds picard_rate refreshes L at the iterate:
  a new L, a new E^-1 set-up and G evaluated again at the same iterate). Source per row: column n_refresh_source.
- pi_refresh: the work of one refresh, priced key by key from the run's own ledger key names and price table: one L formation;
  the E^-1 set-up (real and complex banded factorisations, their Woodbury set-ups, the h L scaling); the right-hand side r;
  one G evaluation (f, its tangent, f_t when the equation is non-autonomous, the L-applications, the E^-1 application).
- Cost convention {conv}: C_meas excludes the feature builds and the bookkeeping (stop / rate tests, secants, the error estimate,
  guards); the NN forward is priced at its arithmetic cost. C_start, pi_refresh and pi_rerun are priced under the same convention,
  so nothing excluded from C_meas is subtracted again.
- Comparators: unchanged C_meas (no SANAA start ramp, no slow-pass refresh; BDF4's start is already free).
Checks on every ML row: the ledger reproduces the table C_meas, 0 < C_adj <= C_meas, finite. Per-row deduction:
{csv} ({nok} rows deduced, {nbad} failed).

- cost_vs_error/<group>_M<M>/<setting>.png: error at T vs C (ML: C_adj, comparators: C_meas); 2 x 2 panels, one per comparator
  pair {pairs}. {n1} PNG.
- cost_vs_M/<case>/<setting>.png: rows = the comparator pairs, columns = |e(T)| = 1e-3, 1e-6, 1e-8; the cost to reach that error vs
  M, every M of the case (M = 256 from the base group, 512..2048 from the hiM group). Read-off = benchmark/cost.cost_at, the
  rule of the F-M plots: log-log interpolation between the two stable rungs that bracket the error, never extrapolated; no
  bracket = missing; an open marker = the coarsest stable rung already beats the error (cost_at 'stability-limited', the F-M
  dashed case: an upper bound of the cost). Every read-off: {tab}. {n2} PNG.
"""

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root'); ap.add_argument('--cost-root'); ap.add_argument('--rows-root', action='append', help='dir of rows_<group>_M<M>.csv (default <T>/<PKG>/csv)')
    ap.add_argument('--out'); ap.add_argument('--csv-dir'); ap.add_argument('--md-dir')
    ap.add_argument('--path-map', action='append', default=[], help='OLD=NEW prefix rewrite of the ledger / price-table paths (local samples)')
    ap.add_argument('--extra-cost-root', action='append', help='another cost root whose arms the main one lacks (default with --root: the NN2-only run, if present)')
    ap.add_argument('--keep-old', action='store_true', help='do not delete the old PNGs of cost_vs_error/ and cost_vs_M/ first')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    T = os.path.join(a.root, 'data', 'comparators', 'testing') if a.root else None
    cost_root = a.cost_root or (T and os.path.join(T, 'png', PKG))
    out = a.out or (T and os.path.join(T, 'png', f'{PKG}_main_plots'))
    csv_dir = a.csv_dir or (T and os.path.join(T, 'csv', f'{PKG}_main_plots'))
    md_dir = a.md_dir or (T and os.path.join(T, 'md', f'{PKG}_main_plots'))
    dc, _, dr = MP.nn2_defaults(T); xc = a.extra_cost_root if a.extra_cost_root is not None else dc
    rows_roots = a.rows_root or ([os.path.join(T, PKG, 'csv')] + dr if T else [])
    if not (cost_root and out and csv_dir): ap.error('--root, or --cost-root --out --csv-dir')
    pmap = [tuple(x.split('=', 1)) for x in a.path_map]
    S = MP.stems(cost_root)
    print(f'adjusted: {len(S)} test stems under {cost_root}: ' + ', '.join(s for s, _, _ in S), flush=True)
    print(f'adjusted: extra arms (NN2 only) from {xc or "none"}; rows from {rows_roots}', flush=True)
    if not S:
        print(f'adjusted: ERROR: no compare_<group>_M<M> folder under {cost_root}', file=sys.stderr, flush=True); return 2
    old = [os.path.join(dp, x) for k in ('cost_vs_error', 'cost_vs_M') for dp, _, fs in os.walk(os.path.join(out, k)) for x in fs if x.endswith('.png')]
    if a.dry_run:
        for s, g, M in S: print(f"  {s}: cells {os.path.isfile(os.path.join(cost_root, s, 'csv', 'cost_v1_cells.csv'))}", flush=True)
        print(f'(dry run) {len(old)} old PNG in cost_vs_error/ + cost_vs_M/ would be {"kept" if a.keep_old else "deleted"}; '
              f'output -> {out}; csv -> {csv_dir}; md -> {md_dir}', flush=True)
    nref = refresh_lookup(rows_roots)
    cells, log, bad = adjusted_cells(S, cost_root, pmap, nref, xc)
    nok = sum(1 for r in log if r.get('status') == 'ok')
    print(f'adjusted: ML rows: {nok} deduced, {bad} FAILED, {len(log) - nok - bad} not drawn', flush=True)
    for r in [r for r in log if str(r.get('status', '')).startswith('FAILED')][:10]:
        print(f"  FAILED {r['stem']} {r['method']} Nt={r['Nt']}: {r['status']}", flush=True)
    if a.dry_run: return 4 if bad else 0
    if not a.keep_old:
        for p in old: os.remove(p)
        print(f'adjusted: {len(old)} old PNG removed from cost_vs_error/ and cost_vs_M/', flush=True)
    write_csv(os.path.join(csv_dir, 'adjusted_cost.csv'), CSV_COLS, log)
    f1 = costerr_figs(cells, out); f2, tab = costM_figs(cells, out)
    write_csv(os.path.join(csv_dir, 'cost_at_levels.csv'), ('case', 'setting', 'M', 'method', 'level', 'cost', 'C', 'how'), tab)
    if md_dir:
        os.makedirs(md_dir, exist_ok=True)
        with open(os.path.join(md_dir, 'captions_adjusted.md'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(CAPTIONS.format(pkg=PKG, conv=BG.COST_CONVENTION, csv=os.path.join(csv_dir, 'adjusted_cost.csv'), tab=os.path.join(csv_dir, 'cost_at_levels.csv'),
                                     nok=nok, nbad=bad, nn2=(' (' + ', '.join(xc) + ')') if xc else ': not found', pairs=', '.join(f'({x}, {y})' for x, y in PAIRS), n1=len(f1), n2=len(f2)))
    print(f'adjusted: PNG written: cost_vs_error {len(f1)}, cost_vs_M {len(f2)} -> {out}; csv -> {csv_dir}', flush=True)
    if not (f1 or f2):
        print('adjusted: ERROR: 0 PNG written', file=sys.stderr, flush=True); return 3
    if bad:
        print(f'adjusted: ERROR: {bad} ML row(s) failed the checks (adjusted_cost.csv, status column); their points are not drawn',
              file=sys.stderr, flush=True); return 4
    return 0

if __name__ == '__main__':
    sys.exit(main())
