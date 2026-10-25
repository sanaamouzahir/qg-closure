"""benchmark/group.py — the benchmark of one group (splits.py setting list x a list of schemes), one (setting, scheme) pair
per array task. Replaces the heredoc of scripts/orcd_benchmark.sbatch and scripts/run_group.sh.

  python -m HighOrderIntegration.benchmark.group count <group> "<scheme> <scheme> ..."      -> number of pairs (the array size)
  python -m HighOrderIntegration.benchmark.group list  <group> "<schemes>"                  -> index, scheme, setting, ladder
  python -m HighOrderIntegration.benchmark.group run   <group> "<schemes>" <index>          -> rows of pair <index>
  python -m HighOrderIntegration.benchmark.group all   <group> "<schemes>"                  -> every pair, serially
  per-setting mode (Sanaa, 20 Oct; one task = one setting, ALL its schemes in one process, one reference; see run_setting):
  python -m HighOrderIntegration.benchmark.group count-settings <group> "<schemes>" [Mmax]   -> number of setting tasks
  python -m HighOrderIntegration.benchmark.group list-settings  <group> "<schemes>" [Mmax]   -> task, setting index, setting, schemes
  python -m HighOrderIntegration.benchmark.group run-setting    <group> "<schemes>" <index> [Mmax]   -> rows of every scheme

Ladder (Sanaa ruling, 18 Oct evening; supersedes the 18:30 splits-ladder ruling): every constant-step benchmark runs the
CAMPAIGN ladder Nt = Nmin, 2 Nmin, ... <= Nmax with (Nmin, Nmax) = splits.CAMPAIGN_LADDER = (4, 2^15), whatever ladder the
splits.py setting carries (splits ladders are for data generation and validation only; no benchmark table is built from
them). Each Nt is one protocols.run_one (frozen rules: ramp start, Radau reference, counted cost); the protocol's stop rule
is kept: stop once err <= FLOOR at two stable points. After the ladder the largest stable step is bisected
(protocols.stability_limit) and stored by protocols.save_limit in results/testing/json/limits/<group>/ (read by figures.fig_D).
Adaptive settings ('tol', ...) run protocols.run_adaptive per tolerance. Resumable: an Nt whose row file already exists is
read, not rerun, and when every rung was read and the limits file exists the bisection is not redone (review L2).
Forced rerun (Sanaa R6: wall rows at M >= 512 are redone after the v5 banded solver): HOI_RERUN_MMIN=<M> reruns and
overwrites every rung of settings with M >= <M> (and redoes the bisection); unset = resume as above.
References (comparator-lane spec §1, R13): refcache.prepare installs the setting's reference before the ladder - the cache file
at M >= 512 (orcd_refcache.sbatch; missing = error), else Radau computed in the task (banded Jacobian; dense on F5) with the
floor solve at rtol 1e-10; F3 sindecay n = 0 too (Sanaa ruling 2026-10-20, option A: Radau error reference; the Cole-Hopf series is
recorded beside it as err_coleHopf / ref_coleHopf_dist). Its provenance goes on every row.
Measurements (comparator-lane spec §0/§2/§3; benchmark/instrument.py): every row = the minimum-wall run of REPEATS timed runs
after WARMUP discarded ones (counts identical across runs, checked), with the per-primitive timers t_*, the measured weights,
the timer overhead, the start-up wall, q_loc, the environment and the net manifest; the final state .npz under
results/testing/npz/states/<group>/ (snapshots, 65 frames, on T0campaign M <= 512 only). Each saved row passes
instrument.check_row (the §0 checklist) or the task stops with RowCheckError. Unstable rungs are rows (stable=False, reason).
Ladder stop: two stable rungs with err <= FLOOR (1e-9). T0 (= T0campaign) is not paired; T3 pairs only its settings that are
not in T3sweep (DUPLICATE_OF).
v5 (Sanaa, 19 Oct): phi-actions are sparse (shift-and-invert Arnoldi on banded solves) and every local family has a stencil
Jacobian, so ETDRK4 and EXPRB43 run the full ladder; only EXPRB43 on F5 (dense Jacobian: global coupling) stays at M <= 512.

Start fields (v5 merge, 19 Oct): every constant-step row carries the start's own measured counters nf_start, nft_start, nJ_start,
nL_start, nS_start, nMAC_start (Counters.start_counts, snapshotted by Integrator.advance at the end of the start) and
cost_start / cost_start1d / cost_start3d = cost.reprice of them (protocols.start_fields); no start cost is derived from
another currency or assumed. With them cost.steady_rows forms the steady cost exactly in every currency."""
import os, sys, csv, math, json, time, numpy as np
from ..ml.training import splits
from ..integrators import registry
from .protocols import run_one, run_adaptive, save_row, save_limit, stability_limit, FLOOR
from ..io.naming import run_label
from .. import paths
from . import refcache, instrument
from .cost import limit_path
from ..io.naming import physics_label

# ---------------- cost lane (Ledger API v1, Sanaa 21 Oct): the NEW-definition cost columns of every row ----------------
# Cmeas = sum_k n_k pi_k / pi_f from the run's exact ledger counts (Counters.led) and the shared (family, M) price table
# <price dir>/csv/prices_<table>_M<M>.csv (benchmark/prices.py, stage 0 of the job); T_model = sum_k n_k pi_k (s); coverage =
# T_model / wall (wall = today's definition, unchanged; the ledger also counts during that run: dict increments only);
# T_<comp> / C_<comp>, C_gmres_bookkeeping, C_phi_internal; price_table + price_table_sha256; the per-(component, key) counts go
# to a sidecar json (ledger_json column), never into columns. Unpriced key / non-finite count -> PricingError (price_run).
# Channel to worker processes: HOI_PRICE_DIR (price dir) and HOI_PRICE_FAMILY_KEY ('F6=F1,...': family -> table name).
LEDGER_DEF = 'ledger_v1'
CMEAS_SOURCE_LEDGER = 'ledger.price_run(exact ledger counts, shared price table)'
OLD_DEF = 'old definition'
DECLARED = ('C_5', 'C_1', 'costm', 'cost', 'cost1d', 'cost3d', 'cost_meas_noNN')     # never in v3 outputs (Sanaa's rule)
_PRICE_CACHE = {}

class PricingError(RuntimeError):
    """a row cannot be priced (missing table, unpriced key, non-finite count): never a silent failure row"""

def parse_family_key(spec):
    """'F6=F1,F5=F5d' -> {'F6': 'F1', 'F5': 'F5d'} (family -> price-table name); '' / None -> {} (identity)"""
    out = {}
    for item in [x.strip() for x in str(spec or '').split(',') if x.strip()]:
        if '=' not in item: raise ValueError(f'--price-family-key: {item!r} is not family=table')
        k, v = item.split('=', 1); out[k.strip()] = v.strip()
    return out

def price_table_name(family, mapping=None):
    m = parse_family_key(os.environ.get('HOI_PRICE_FAMILY_KEY', '')) if mapping is None else mapping
    return m.get(family, family)

def price_table_path(price_dir, family, M, mapping=None):
    return os.path.join(price_dir, 'csv', f'prices_{price_table_name(family, mapping)}_M{int(M)}.csv')

def _file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def load_price_table(price_dir, family, M, mapping=None):
    """(prices {key: s}, csv path, sha256) of (family, M); PricingError when the table is missing"""
    from . import ledger as LG
    p = price_table_path(price_dir, family, M, mapping)
    if not os.path.isfile(p): raise PricingError(f'price table missing for family {family} M={M}: {p} (run stage 0: --stage prices)')
    sha = _file_sha256(p); hit = _PRICE_CACHE.get(p)
    if hit is None or hit[1] != sha:
        hit = (LG.load_prices(price_table_name(family, mapping), int(M), price_dir), sha); _PRICE_CACHE[p] = hit
    return hit[0], p, sha

# ---- THE cost convention of every Cmeas this module writes (Sanaa rulings 22 Oct), one constant (the job script reads it):
#   nofeat : no feature-build cost (ledger component 'feat' + feat[...] keys) -> C_feat_excluded
#   nobk   : no bookkeeping (every charge booked under ledger.BK_COMPONENT by ledger.bookkeeping(): stop / rate tests, secants,
#            the error estimate, guards; tagged at the scheme's charge sites) -> C_bookkeeping_excluded
#   arith  : the v3 N_2 forward at pure arithmetic cost (below) -> the timed price only in C_nn_timed
COST_CONVENTION = 'nofeat_nobk_arith_v1'
# ---- nn forward at PURE ARITHMETIC cost (Sanaa ruling 22 Oct) ---------------------------------------------------------------
# price of one nn[ConvNet:...] call = (MAC/point + tanh/point) x n x b, b = the marginal per-point price of one axpy: the
# least-squares slope of axpy[n] vs n over EVERY axpy[n=*] row of the row family's tables (all M) in the SAME price dir (one
# table alone has only n and n + 1: no slope). 1 MAC = 1 axpy-point (one multiply-add); the tables have no tanh key, so each
# tanh counts as one axpy-point. No fixed per-call part (dispatch, casts, padding copies). MAC/point and tanh/point come from
# the architecture of the v3 N_2 manifests (models/<name>/manifest.json: arch, cin, cout), asserted against macs_per_point.
# The timed price stays only in C_nn_timed. Other nn keys (MLP N_3, v2 nets) keep the timed table price (nn_arith_keys lists
# which keys were re-priced). A counted ConvNet key with no v3 manifest -> PricingError (never a silent timed fallback).
COST_CONVENTION_ARITH = COST_CONVENTION     # alias (older name)
NN_ARITH_MODELS = ('n2_v3', 'n2_v3_loop1')
NN_ARITH_RULE = '(MAC/pt + tanh/pt) * n * b_axpy; b_axpy = LSQ slope of axpy[n] vs n over the family tables; tanh = 1 axpy-point'
_ARITH_SPECS = {}

def nn_arith_specs(models_dir=None, names=NN_ARITH_MODELS):
    """{nn key: dict(macs_per_point, tanh_per_point, models)} of the v3 ConvNet manifests found under models_dir (default
    paths.MODELS); the key is ledger.net_key of the net built from the manifest (shapes only, no weights); MAC/point computed
    from the layers (cin * cout * kernel) and asserted equal to the manifest's macs_per_point"""
    from . import ledger as LG
    from .. import paths
    d0 = models_dir or paths.MODELS; ck = (os.path.abspath(d0), tuple(names))
    if ck in _ARITH_SPECS: return _ARITH_SPECS[ck]
    out = {}
    for name in names:
        mp = os.path.join(d0, name, 'manifest.json')
        if not os.path.isfile(mp): continue
        with open(mp) as fh: meta = json.load(fh)
        if meta.get('kind') != 'N2': continue
        from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as MD
        net = MD.build('N2', meta.get('arch'), int(meta['cin']), int(meta.get('cout', 1)))
        convs = list(net.layers)
        macs = int(sum(l.in_channels * l.out_channels * l.kernel_size[0] for l in convs))
        if 'macs_per_point' in meta and int(meta['macs_per_point']) != macs:
            raise PricingError(f'nn_arith_specs: {name}: MAC/point from the architecture {macs} != manifest macs_per_point {meta["macs_per_point"]}')
        tanh = int(sum(l.out_channels for l in convs[:-1]))
        k = LG.net_key(net); sp = dict(macs_per_point=macs, tanh_per_point=tanh, arch=meta.get('arch'), models=[name])
        if k in out:
            if (out[k]['macs_per_point'], out[k]['tanh_per_point']) != (macs, tanh): raise PricingError(f'nn_arith_specs: {k}: two manifests disagree')
            out[k]['models'].append(name)
        else: out[k] = sp
    _ARITH_SPECS[ck] = out; return out

def axpy_slope(price_dir, table):
    """(b s per point, a s, points) = least-squares a + b n over every axpy[n=*] row of <price_dir>/csv/prices_<table>_M*.csv"""
    import glob, re as _re
    from . import ledger as LG
    pts = []
    for fp in sorted(glob.glob(os.path.join(price_dir, 'csv', f'prices_{table}_M*.csv'))):
        m = _re.match(r'^prices_' + _re.escape(table) + r'_M(\d+)\.csv$', os.path.basename(fp))
        if not m: continue
        Mt = int(m.group(1)); own = {Mt, Mt + 1, Mt + 2}      # a table's own vector lengths: n = M (M + 1 for F5), n + 1, M
        for k, v in LG.load_prices(table, Mt, price_dir).items():
            mm = _re.match(r'^axpy\[n=(\d+)\]$', k)
            if not mm: continue
            if int(mm.group(1)) not in own: raise PricingError(f'axpy_slope: {os.path.basename(fp)}: row {k} is not at the table own n {sorted(own)}: refused')
            pts.append((int(mm.group(1)), float(v)))
    ns = sorted({n for n, _ in pts})
    if len(ns) < 3 or max(ns) < 2 * min(ns): raise PricingError(f'axpy_slope: {table}: axpy rows at n = {ns} in {price_dir}: no slope (need several M)')
    x = [n for n, _ in pts]; y = [v for _, v in pts]; mx = sum(x) / len(x); my = sum(y) / len(y)
    b = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sum((xi - mx) ** 2 for xi in x); a = my - b * mx
    if not (math.isfinite(b) and b > 0): raise PricingError(f'axpy_slope: {table}: non-positive slope {b}')
    return b, a, sorted(pts)

def state_length(counts, M):
    """the run's vector length n from its norm[n=..] keys (F5: M + 1); M when it has none; PricingError when ambiguous"""
    import re as _re
    ns = set()
    for ck in counts:
        key = ck[1] if isinstance(ck, tuple) else ck; m = _re.match(r'^norm\[n=(\d+)\]$', key)
        if m: ns.add(int(m.group(1)))
    if len(ns) > 1: raise PricingError(f'state_length: norm keys of several lengths {sorted(ns)}')
    return ns.pop() if ns else int(M)

NN2_KEY_PREFIX = 'nn[NN2:'      # ml/nn2 nets (rhem3 _nn2_load: net.name = 'NN2:<model>'), 24 Oct

def nn2_arith_specs(models_dir=None):
    """{nn[NN2:<name>]: dict(macs_per_point, tanh_per_point, models)} of every models/<name>/manifest.json with kind 'nn2'
    (ml/nn2/train.py); MAC / tanh per point from the rebuilt layers (train.layer_counts), asserted against the manifest"""
    from .. import paths
    d0 = models_dir or paths.MODELS; out = {}
    if not os.path.isdir(d0): return out
    for name in sorted(os.listdir(d0)):
        mp = os.path.join(d0, name, 'manifest.json')
        if not os.path.isfile(mp): continue
        with open(mp) as fh: meta = json.load(fh)
        if meta.get('kind') != 'nn2': continue
        from ..ml.nn2.train import layer_counts
        macs, tanh = layer_counts(int(meta['cin']), int(meta['width']))
        if int(meta['macs_per_point']) != macs or int(meta.get('tanh_per_point', tanh)) != tanh:
            raise PricingError(f'nn2_arith_specs: {name}: MAC/tanh per point from the architecture ({macs}, {tanh}) != manifest ({meta["macs_per_point"]}, {meta.get("tanh_per_point")})')
        out[f'{NN2_KEY_PREFIX}{name}]'] = dict(macs_per_point=macs, tanh_per_point=tanh, arch=f'nn2 dil2t width {meta["width"]}', models=[name])
    return out

def nn_arith_overrides(counts, price_dir, table, M, models_dir=None):
    """({nn key: arithmetic price s} for every counted ConvNet key and every NN2 key, provenance dict); ({}, {}) when the run has none"""
    keys = sorted({(ck[1] if isinstance(ck, tuple) else ck) for ck in counts})
    conv = [k for k in keys if k.startswith('nn[ConvNet')]
    nn2 = [k for k in keys if k.startswith(NN2_KEY_PREFIX)]
    if not conv and not nn2: return {}, {}
    specs = nn_arith_specs(models_dir) if conv else {}
    miss = [k for k in conv if k not in specs]
    if miss: raise PricingError(f'nn arithmetic price: counted key(s) {miss} have no v3 N_2 manifest among {NN_ARITH_MODELS} (HOI_MODELS); found {sorted(specs)}')
    if nn2:
        s2 = nn2_arith_specs(models_dir); miss = [k for k in nn2 if k not in s2]
        if miss: raise PricingError(f'nn arithmetic price: counted NN2 key(s) {miss} have no kind-nn2 manifest (HOI_MODELS); found {sorted(s2)}')
        specs = dict(specs, **{k: s2[k] for k in nn2}); conv = conv + nn2
    b, a, pts = axpy_slope(price_dir, table); n = state_length(counts, M); ov = {}; det = {}
    for k in conv:
        sp = specs[k]; ov[k] = (sp['macs_per_point'] + sp['tanh_per_point']) * n * b
        det[k] = dict(sp, n=n, b_axpy_s=b, a_axpy_s=a, price_s=ov[k])
    return ov, dict(rule=NN_ARITH_RULE, keys=det, axpy_points=len(pts))

def ledger_cost_fields(led, family, M, wall, run_id, sidecar_dir, price_dir=None, mapping=None, extra=None, bk_kinds=None, subsets=None):
    """the new-definition cost columns of one run from its Ledger (or {(comp, key): n}); writes the sidecar json
    <sidecar_dir>/ledger_<run_id>.json (counts per component and per key, price table, sha). Raises PricingError.
    subsets (23 Oct, run_metrics): {name: {(comp, key): n}} count subsets of the run (rhem3: 'fallback', 'retry') priced under the
    SAME convention (bk and feat charges dropped, nets at the arithmetic price) as C_<name>_work; C_L_form = the kept L_form[...]
    charges. counts_bk_by_kind is ALWAYS written to the sidecar (None only when the counts carry no kind split and no bk charge)."""
    from . import ledger as LG
    price_dir = price_dir or os.environ.get('HOI_PRICE_DIR', '').strip()
    if not price_dir: raise PricingError('no price dir (--price-dir / HOI_PRICE_DIR unset): the new-definition Cmeas cannot be computed')
    prices, p, sha = load_price_table(price_dir, family, M, mapping)
    counts = led.counts if isinstance(led, LG.Ledger) else dict(led)
    kept, excl, bkc = LG.split_cost(counts)     # COST_CONVENTION: feature builds and bookkeeping excluded from every cost
    ov, ovp = nn_arith_overrides(kept, price_dir, price_table_name(family, mapping), M)    # nn forward at arithmetic cost
    pz = dict(prices); pz.update(ov)
    try: pr = LG.price_run(kept, pz)
    except ValueError as e: raise PricingError(f'{run_id}: {e} (price table {p})') from e
    c_fx, fx_miss = LG.feat_excluded_cost(excl, prices)
    c_bk, bk_miss = LG.feat_excluded_cost(bkc, pz)                 # same pricing (arith nn), never part of Cmeas
    # the bookkeeping split by kind (ledger.BK_KINDS): from the Ledger's bk_kinds, or bk_kinds={(kind, key): n} given (a re-cost
    # from a sidecar: its counts_bk_by_kind); none available while the ledger has bk charges -> the split is NaN (said)
    bkk = led.bk_kinds if isinstance(led, LG.Ledger) else bk_kinds
    if bkk is not None and not isinstance(next(iter(bkk), ('', '')), tuple):
        bkk = {(kd, k): n for kd, d in bkk.items() for k, n in d.items()}       # {kind: {key: n}} (sidecar form)
    bk_tot = {}
    for (_, k), n in bkc.items(): bk_tot[k] = bk_tot.get(k, 0) + n
    if bkk is not None:
        chk = {}
        for (kd, k), n in bkk.items():
            if kd not in LG.BK_KINDS: raise PricingError(f'{run_id}: bookkeeping kind {kd!r} not in {LG.BK_KINDS}')
            chk[k] = chk.get(k, 0) + n
        if chk != bk_tot: raise PricingError(f'{run_id}: bookkeeping kinds do not sum to the bk counts ({chk} != {bk_tot})')
        c_bkk = {kd: sum(n * float(pz[k]) for (kd2, k), n in bkk.items() if kd2 == kd and k in pz) / float(prices['f']) for kd in LG.BK_KINDS}
    else: c_bkk = {kd: (0.0 if not bk_tot else float('nan')) for kd in LG.BK_KINDS}
    tot_k = {}
    for ck, n in LG._counts_by_comp(kept).items(): tot_k[ck[1]] = tot_k.get(ck[1], 0) + n
    pf = float(prices['f'])
    c_nn_timed = sum(tot_k.get(k, 0) * float(prices[k]) for k in ov) / pf
    c_nn_arith = sum(tot_k.get(k, 0) * ov[k] for k in ov) / pf
    out = {k: v for k, v in pr.items() if not k.startswith('n_')}
    out['C_L_form'] = sum(n * float(pz[k]) for (c_, k), n in kept.items() if str(k).startswith('L_form[')) / float(prices['f'])
    sub_counts = {}
    for nm in sorted(subsets or {}):
        kp, _, _ = LG.split_cost(subsets[nm]); sub_counts[nm] = kp
        miss = sorted({k for (c_, k) in kp if k not in pz})
        if miss: raise PricingError(f'{run_id}: subset {nm!r}: unpriced keys {miss}')
        out[f'C_{nm}_work'] = sum(n * float(pz[k]) for (c_, k), n in kp.items()) / float(prices['f'])
    out['coverage'] = LG.coverage(out['T_model'], wall) if wall is not None else float('nan')
    out.update(Cmeas_def=LEDGER_DEF, Cmeas_source=CMEAS_SOURCE_LEDGER, price_table=os.path.basename(p), price_table_sha256=sha,
               cost_convention=COST_CONVENTION, C_feat_excluded=c_fx, C_feat_excluded_unpriced=' '.join(fx_miss),
               C_bookkeeping_excluded=c_bk, C_bookkeeping_excluded_unpriced=' '.join(bk_miss),
               **{f'C_bk_{kd}': c_bkk[kd] for kd in LG.BK_KINDS},
               C_nn_timed=c_nn_timed, C_nn_arith=c_nn_arith, nn_arith_keys=' '.join(sorted(ov)))
    bad = [k for k in out if k in DECLARED]
    if bad: raise PricingError(f'internal: declared-currency column(s) {bad} in the new-definition cost fields')
    by_comp = {}
    for ck, n in counts.items():
        comp, key = ck if isinstance(ck, tuple) else ('main', ck); by_comp.setdefault(comp, {})[key] = int(n)
    tot = {}
    for d in by_comp.values():
        for k, n in d.items(): tot[k] = tot.get(k, 0) + n
    doc = dict(run_id=str(run_id), family=family, M=int(M), definition=LEDGER_DEF, price_table=p, price_table_sha256=sha,
               counts_by_component=by_comp, totals_by_key=tot, Cmeas=out['Cmeas'], T_model=out['T_model'], wall=wall, coverage=out['coverage'],
               cost_convention=COST_CONVENTION, excluded_components=[LG.FEAT_COMPONENT, LG.BK_COMPONENT], C_feat_excluded=c_fx,   # counts stay complete (transparency)
               C_bookkeeping_excluded=c_bk, C_bk_by_kind=c_bkk,
               counts_bk_by_kind=({kd: {k: n for (kd2, k), n in bkk.items() if kd2 == kd} for kd in LG.BK_KINDS} if bkk is not None
                                  else ({kd: {} for kd in LG.BK_KINDS} if not bk_tot else None)),
               C_L_form=out['C_L_form'], subset_counts={nm: {f'{c_}|{k}': n for (c_, k), n in d.items()} for nm, d in sub_counts.items()},
               **{f'C_{nm}_work': out[f'C_{nm}_work'] for nm in sub_counts},
               price_overrides=ov, nn_arith=ovp, C_nn_timed=c_nn_timed, C_nn_arith=c_nn_arith)
    doc.update(extra or {})
    os.makedirs(sidecar_dir, exist_ok=True)
    safe = ''.join(ch if (ch.isalnum() or ch in '._-') else '_' for ch in str(run_id))
    sp = os.path.join(sidecar_dir, f'ledger_{safe}.json'); tmp = f'{sp}.tmp{os.getpid()}'
    with open(tmp, 'w') as fh: json.dump(doc, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, sp); out['ledger_json'] = sp
    return out

def torch_threads1():
    """torch.set_num_threads(1) when torch is already imported (lazy: never imports it); torch's thread count, or None"""
    t = sys.modules.get('torch')
    if t is None: return None
    if t.get_num_threads() != 1: t.set_num_threads(1)
    return int(t.get_num_threads())

def price_needs(settings_list):
    """sorted unique (family, M) of a [(family, kwargs, ladder)] list"""
    return sorted({(f, int(kw.get('M', 128))) for f, kw, _ in settings_list})

PRICE_CLI_PROTOCOL = ('--state', 'u0', '--gmres-m-max', '1000')   # the SAME protocol as the combined job's stage 0 (scripts/submit_cost_v1_comparators_and_v2.sh)
PRICE_THREAD_ENV = {'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}

PRICE_SILENCE_ENV = 'HOI_PRICE_SILENCE_S'; RC_WATCHDOG = 124
import re as _re_hb
_HB_START = _re_hb.compile(r'^prices \S+ M=-?\d+: (.+) \.\.\.$')            # prices.KeyWatchdog.step heartbeat lines
_HB_DONE = _re_hb.compile(r'^prices \S+ M=-?\d+: (.+) \.\.\. done in ')

def price_silence_s(env=None):
    """the parent's silence limit (s): HOI_PRICE_SILENCE_S, else the child's per-key timeout (prices.key_timeout_s; KEY_TIMEOUT_S
    when that is disabled) + 300"""
    from . import prices as PZ
    e = os.environ if env is None else env
    v = str(e.get(PRICE_SILENCE_ENV, '') or '').strip()
    if v: return float(v)
    kt = PZ.key_timeout_s(e)
    return (kt if kt > 0 else PZ.KEY_TIMEOUT_S) + 300.0

def run_watched(argv, env=None, silence_s=None, label='', poll_s=0.5, kill_wait_s=10.0):
    """run argv with stdout+stderr merged into a pipe; a reader thread forwards every line to sys.stdout (flushed) and records
    the time of the last line and the last STARTED heartbeat key (a 'prices <F> M=<M>: <key> ...' line whose '... done in' was
    not seen). No output for > silence_s (default price_silence_s(env)) -> the child is killed (SIGKILL on POSIX, terminate on
    Windows), rc 124. Child rc 75 (prices per-key timeout) is reported with the stuck key. Returns (rc, last started key or None)."""
    import subprocess, threading
    from . import prices as PZ
    silence_s = price_silence_s(env) if silence_s is None else float(silence_s)
    p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace')
    st = dict(last=time.monotonic(), key=None); lock = threading.Lock()
    def reader():
        for line in p.stdout:
            try: sys.stdout.write(line); sys.stdout.flush()
            except Exception: pass
            s = line.rstrip('\r\n'); md = _HB_DONE.match(s); ms = None if md else _HB_START.match(s)
            with lock:
                st['last'] = time.monotonic()
                if ms: st['key'] = ms.group(1)
                elif md and md.group(1) == st['key']: st['key'] = None
    th = threading.Thread(target=reader, daemon=True); th.start()
    while p.poll() is None:
        time.sleep(poll_s)
        with lock: quiet = time.monotonic() - st['last']; key = st['key']
        if quiet > silence_s and p.poll() is None:
            try:
                if os.name == 'posix': p.kill()                        # SIGKILL
                else: p.terminate()
            except OSError: pass
            try: p.wait(timeout=kill_wait_s)
            except subprocess.TimeoutExpired: pass                     # D state: SIGKILL pending until the syscall returns
            print(f'stage 0 (prices): WATCHDOG {label}: no output for {quiet:.0f}s; stuck key: {key or "(none started)"}; child killed', flush=True)
            return RC_WATCHDOG, key
    th.join(5.0)                                                       # drain the pipe (bounded: a grandchild may hold it)
    with lock: key = st['key']
    rc = p.returncode
    if rc == PZ.EXIT_KEY_TIMEOUT:
        print(f'stage 0 (prices): {label}: per-key timeout in the child (rc {rc}); stuck key: {key or "(none started)"}', flush=True)
    return rc, key

def measure_prices_stage0(needs, price_dir, mapping=None, python=None, dry_run=False, echo=print, runner=None):
    """stage 0: for every (family, M) of needs whose table is missing, run benchmark/prices.py's CLI ALONE (sequential, one
    process at a time, single-threaded env) -> <price_dir>/csv/prices_<table>_M<M>.csv; tables present are reused (same
    protocol). runner(argv, env) -> rc or (rc, stuck key); default run_watched (silence watchdog). Returns
    [(table, M, status)]; SystemExit (naming the rc and the stuck key) on a failed measurement."""
    py = python or os.environ.get('PYTHON') or sys.executable; seen = set(); out = []
    env = dict(os.environ); env.update(PRICE_THREAD_ENV)
    for fam, M in needs:
        t = price_table_name(fam, mapping)
        if (t, M) in seen: continue
        seen.add((t, M)); p = price_table_path(price_dir, fam, M, mapping)
        if os.path.isfile(p): out.append((t, M, 'present')); echo(f'  prices {t} M={M}: present {p}', flush=True); continue
        argv = [py, '-m', 'HighOrderIntegration.benchmark.prices', '--family', t, '--M', str(int(M)), '--out', price_dir] + list(PRICE_CLI_PROTOCOL)
        if dry_run: out.append((t, M, 'to measure')); echo(f'  prices {t} M={M}: to measure: {" ".join(argv)}', flush=True); continue
        echo(f'  prices {t} M={M}: measuring (alone, single thread): {" ".join(argv)}', flush=True); t0 = time.perf_counter()
        res = (runner or (lambda a, e, lab=f'{t} M={M}': run_watched(a, e, label=lab)))(argv, env)
        rc, key = (res[0], res[1]) if isinstance(res, tuple) else (res, None)
        if rc != 0 or not os.path.isfile(p):
            raise SystemExit(f'stage 0 (prices): {t} M={M} failed (rc {rc}); stuck key: {key or "(unknown: no heartbeat started)"}; no table at {p}')
        echo(f'  prices {t} M={M}: measured in {time.perf_counter() - t0:.1f} s -> {p}', flush=True)
        out.append((t, M, 'measured'))
    return out

ML_SCHEME_TOKENS = ('-ML', 'mlEst', 'mlPred', '-est', 'NN')     # scheme names whose registry builder may load nets / feature builders
ML_OPT_KEYS = ('est', 'est_model', 'pred', 'pred_model', 'pass_net', 'ndot', 'ndot_model', 'ndot_path')   # arm options that can load a net
_ML_ATTR_NOT_NET = ('_ml_diag', '_ml_off')                      # '_ml_*' scheme attributes that are bookkeeping, not (net, meta)

def is_ml_scheme(name):
    return any(t in str(name) for t in ML_SCHEME_TOKENS)

# ---- static enumeration of an arm's nn[...] / feat[...] keys (netprices fix lane, 22 Oct; job 1903678) ----
# The keys come ONLY from ledger.net_key(<the loaded net object>) and ledger.feat_key(<the builder the call site passes to
# Integrator._feat>). For a call site that passes the builder itself (self._feat(est_features, ...)) that is feat_key(fn); for a
# site that passes a lambda (self._feat(lambda: _pc_v3(...))) it is feat_key of THAT lambda's code object, found in the
# scheme class's own bytecode: every '<lambda>' code nested in the class's methods whose first loaded name (feat_key's rule)
# is an alias bound by an `from X import Y as alias` that resolves to the builder object. No key name is written here.
def _code_tree(co, aliases=None):
    """yield (code, alias map {name: (module, level, attr)} visible in it) for co and every code nested in it (inner imports
    shadow outer ones)"""
    import dis
    amap = dict(aliases or {}); ins = list(dis.get_instructions(co)); mod = None; lev = 0
    for i, x in enumerate(ins):
        if x.opname == 'IMPORT_NAME':
            mod = x.argval; lev = next((y.argval for y in reversed(ins[max(0, i - 2):i]) if y.opname == 'LOAD_CONST' and isinstance(y.argval, int)), 0)
        elif x.opname == 'IMPORT_FROM' and mod is not None and i + 1 < len(ins) and ins[i + 1].opname.startswith('STORE_'):
            amap[ins[i + 1].argval] = (mod, lev, x.argval)
    yield co, amap
    for c in co.co_consts:
        if hasattr(c, 'co_code'): yield from _code_tree(c, amap)

def _resolve_alias(entry, package):
    import importlib
    mod, lev, attr = entry
    try: m = importlib.import_module(('.' * lev) + mod if lev else mod, package=package if lev else None)
    except ImportError: return None
    return getattr(m, attr, None)

def _lambda_feat_keys(cls, fn):
    """feat_key of every '<lambda>' code in cls's methods (whole MRO) whose first loaded name resolves to the builder fn"""
    from types import SimpleNamespace
    from . import ledger as LG
    out = set(); seen = set()
    for k in cls.__mro__:
        pkg = (k.__module__ or '').rpartition('.')[0]
        for v in vars(k).values():
            co = getattr(getattr(v, '__func__', v), '__code__', None)
            if co is None or id(co) in seen: continue
            seen.add(id(co))
            for c, amap in _code_tree(co):
                if c.co_name != '<lambda>': continue
                key = LG.feat_key(SimpleNamespace(__name__='<lambda>', __code__=c)); alias = key[len('feat['):-1]
                ent = amap.get(alias)
                if ent is None or ent[2] != getattr(fn, '__name__', None): continue
                if _resolve_alias(ent, pkg) is fn: out.add(key)
    return out

def _ml_sites(s):
    """[(net, [(form, builder)], what)] of the ML call sites a built scheme CAN reach (form 'direct' | 'lambda'), from its loaded
    nets and options exactly as rhem2.py / rhem3.py branch: est -> est_features (v2 ml.features direct; the v3 package's via lambda);
    pred ml3 -> pred_channels3 (pred_inputs3 lambda for a REG_FEATURES predictor); RHEM2 pred ml / auto -> pred_channels2,
    ml1 -> pred_channels; pass_net -> pass_channels lambda (v2, or the v3 package's); pred ml-np -> np_channels lambda;
    ndot ml -> ndot_inputs. ValueError on an '_ml_*' net attribute this table does not know (a new ML site: extend it)."""
    from ..integrators.sanaa.rhem3 import RHEM3
    out = []; d = vars(s)
    def v2f():
        from ..ml import features as F2; return F2
    def v3f():
        from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import features as F3; return F3
    known = {'_ml_est', '_ml_pred', '_ml_pass', '_ml_np'} | set(_ML_ATTR_NOT_NET)
    unk = [a for a in d if a.startswith('_ml_') and a not in known]
    if unk: raise ValueError(f'arm_price_keys: {type(s).__name__} has ML attribute(s) {unk} not in group._ml_sites (a new ML call site: add it)')
    if d.get('_ml_est') is not None:
        out.append((d['_ml_est'][0], [('lambda', v3f().est_features) if d.get('_v3_est') else ('direct', v2f().est_features)], 'estimator'))
    if d.get('_ml_pred') is not None:
        net, meta = d['_ml_pred']; F2 = v2f()
        if isinstance(s, RHEM3): b = [('lambda', F2.pred_inputs3)] if meta.get('features') == F2.REG_FEATURES else [('direct', F2.pred_channels3)]
        else: b = [('direct', F2.pred_channels2 if s.opts.get('pred') in ('ml', 'auto') else F2.pred_channels)]
        out.append((net, b, 'predictor'))
    if d.get('_ml_pass') is not None:
        if d.get('_nn2_pass'):     # 25 Oct: the NN2 pass branch of rhem3 (ml/nn2) builds its channels with features.runtime_channels
            from ..ml.nn2 import features as N2F                 # (lambda key feat[_nn2_ch]), never the v2 / v3 pass_channels
            out.append((d['_ml_pass'][0], [('lambda', N2F.runtime_channels)], 'pass net'))
        else:
            out.append((d['_ml_pass'][0], [('lambda', (v3f() if d.get('_v3_pass') else v2f()).pass_channels)], 'pass net'))
    if d.get('_ml_np') is not None:
        out.append((d['_ml_np'][0], [('lambda', v2f().np_channels)], 'N-predictor net'))
    if d.get('_ndot') is not None:
        out.append((d['_ndot'], [('direct', v2f().ndot_inputs)], 'Ndot net'))
    return out

def static_arm_sites(s):
    """{key: sorted list of what produces it} for a BUILT scheme's reachable ML call sites (no step taken): an nn key -> the
    site ('estimator', ...), a feat key -> '<module>.<builder>' of the builder object. ValueError when a lambda site of the
    _ml_sites table is not found in the scheme's bytecode (table stale)."""
    from . import ledger as LG
    out = {}
    for net, builders, what in _ml_sites(s):
        out.setdefault(LG.net_key(net), set()).add(what)
        for form, fn in builders:
            src = f'{fn.__module__}.{fn.__name__}'
            if form == 'direct': out.setdefault(LG.feat_key(fn), set()).add(src); continue
            lk = _lambda_feat_keys(type(s), fn)
            if not lk: raise ValueError(f'arm_price_keys: {type(s).__name__}: no lambda call site of {src} ({what}) in the scheme bytecode')
            for k in lk: out.setdefault(k, set()).add(src)
    return {k: sorted(v) for k, v in out.items()}

def static_arm_keys(s):
    """the sorted nn[...] / feat[...] keys of a BUILT scheme's reachable ML call sites (static_arm_sites' keys)"""
    return sorted(static_arm_sites(s))

def arm_static_sites(scheme_name, problem, opts=None):
    """static_arm_sites of the arm built through the registry on problem (no step); {} for a non-ML arm"""
    if not _needs_build(scheme_name, opts): return {}
    return static_arm_sites(_build_arm(scheme_name, problem, opts))

def _needs_build(scheme_name, opts):
    return is_ml_scheme(scheme_name) or any(k in (opts or {}) for k in ML_OPT_KEYS)

def _build_arm(scheme_name, problem, opts):
    from . import protocols as PRO
    s = registry.REGISTRY[scheme_name](problem, backend=PRO.BACKEND, **(opts or {})); torch_threads1(); return s

# capture drives: (nsteps, dt = T / div). D1 is the b5777177 capture (8 steps of T/256). A key enumerated statically but not
# met in D1 (a conditional branch: pass net only on a Picard pass, ...) is driven by the next drives: longer runs and larger
# steps (more corrections per step, more Picard passes). Every price is still timed on a REAL input of that call site (the
# captured net input / builder arguments). A key no drive reaches -> PricingError naming it (never priced on a made-up input).
CAPTURE_DRIVES = ((8, 256), (32, 64), (32, 16))

def _capture(s, problem, nsteps, div, nets, feats, keep_failure=False):
    """wrap s._nn / _nn_infer / _feat to record the FIRST call of every key not yet in nets / feats (the net + a copy of its
    real input; the builder + copies of its real arguments + its inner ledger counts), advance nsteps steps of T/div from
    problem.u0(). keep_failure: an exception / None of the advance is tolerated (the captures made before it are kept)."""
    import copy
    from . import ledger as LG, protocols as PRO
    o_nn, o_feat, o_inf = s._nn, s._feat, getattr(s, '_nn_infer', None)
    def nn(net, x):
        k = LG.net_key(net)
        if k not in nets: nets[k] = (lambda xx, net=net: net.forward(xx), copy.deepcopy(x))
        return o_nn(net, x)
    def nn_inf(net, x):
        k = LG.net_key(net)
        if k not in nets: nets[k] = (lambda xx, net=net: net.infer(xx), copy.deepcopy(x))     # RHEM3._nn_infer's forward exactly
        return o_inf(net, x)
    def feat(fn, *a, **kw):
        k = LG.feat_key(fn); before = s.c.led.totals_by_key(); out = o_feat(fn, *a, **kw)
        if k not in feats:
            after = s.c.led.totals_by_key(); inner = {kk: after.get(kk, 0) - before.get(kk, 0) for kk in after}
            inner[k] = inner.get(k, 0) - 1; inner = {kk: v for kk, v in inner.items() if v > 0}
            aa = copy.deepcopy(a); kk_ = copy.deepcopy(kw)
            feats[k] = (lambda *args, fn=fn, kk_=kk_: fn(*args, **kk_), aa, inner)
        return out
    s._nn, s._feat = nn, feat
    if o_inf is not None: s._nn_infer = nn_inf
    # rhem3 rules_v g6 (23 Oct): Phi-first / floor-first can stop every pass before the net (F2: linear), hiding the pass-net call
    # site from every drive; a capture only needs a REAL input of each reachable site, so both pre-net tests are off while capturing
    # (the test hook rhem3 reads; the captured run is never a reported run)
    s._no_prestop = True
    dt = float(problem.T) / float(div)
    try: u = s.advance(problem.u0(), dt, nsteps * dt, start=PRO.START)
    except Exception:
        if not keep_failure: raise
        u = None
    if u is None and not keep_failure: raise RuntimeError(f'capture: advance returned None ({nsteps} steps of T/{div})')
    return nets, feats

def _arm_keys(scheme_name, problem, opts=None, step=None, label='', drives=None, want_all=False, nets=None, feats=None, first=1):
    """(static keys, captured nets, captured feats): build through the registry, enumerate statically, run the first drive;
    with want_all, the further drives until every static key is captured (or the drives are exhausted). nets / feats: dicts
    to add to (captures already made are kept); first: the number of the first drive (drives after D1 tolerate a failed advance)"""
    from contextlib import nullcontext
    step = step or (lambda _l: nullcontext({})); nets = {} if nets is None else nets; feats = {} if feats is None else feats
    if not _needs_build(scheme_name, opts): return [], nets, feats
    with step(f'{label} registry build'): s = _build_arm(scheme_name, problem, opts)
    static = static_arm_keys(s)                     # empty for a capture-only arm (no _ml_* site): D1 still runs
    for i, (n, div) in enumerate(CAPTURE_DRIVES if drives is None else drives):    # () = static only, no step
        if i > 0:
            if not want_all or all(k in nets or k in feats for k in static): break
            with step(f'{label} registry build (drive {first + i})'): s = _build_arm(scheme_name, problem, opts)
        j = first + i
        with step(f'{label} capture advance {int(n)} steps' + ('' if j == 1 else f' of T/{int(div)} (drive {j})')): _capture(s, problem, n, div, nets, feats, keep_failure=j > 1)
    return static, nets, feats

def arm_price_keys(scheme_name, problem, opts=None, nsteps=8, capture=True):
    """sorted list of every nn[...] / feat[...] key the arm (scheme_name + opts, built through registry.REGISTRY exactly as
    the run builds it) CAN emit on problem: static enumeration of the scheme's reachable ML call sites (static_arm_keys:
    ledger.net_key of the loaded nets, ledger.feat_key of the builders the call sites pass, conditional branches included)
    UNION the keys captured by a short advance (capture=True: nsteps steps of T/256 from u0, the b5777177 capture).
    [] for a non-ML arm (not group.is_ml_scheme and no ML option: not even built)."""
    static, nets, feats = _arm_keys(scheme_name, problem, opts, drives=((int(nsteps), 256),) if capture else ())
    return sorted(set(static) | set(nets) | set(feats))

def price_arm_nets(scheme_name, problem, out_table, opts=None, nsteps=8, protocol=None):
    """the nn[<net_key>] / feat[<feat_key>] prices of one arm, APPENDED to the (family, M) price table out_table
    (<dir>/csv/prices_<table>_M<M>.csv): EVERY key of arm_price_keys (static enumeration UNION capture) that the table lacks.
    The arm is built through the registry as the run builds it (opts = its arm options) and advanced from problem.u0() with
    Integrator._nn / _nn_infer / _feat wrapped to CAPTURE the first call of every key (the net + its real input; the builder +
    its real arguments + its inner ledger counts): drive D1 = nsteps steps of T/256; a key enumerated statically but not met in
    D1 (a conditional branch) is driven by CAPTURE_DRIVES' further drives (longer runs, larger steps); a key that no drive
    reaches -> PricingError naming it (every price is timed on a real input of its call site, never a made-up one).
    prices.time_call times them with the shared protocol (single thread; feat residual = build - inner counts x out_table
    prices; an inner key missing from out_table -> PricingError). Key names: ledger.net_key(net) / ledger.feat_key(fn), the
    run's own. Returns the list of appended keys ([] when every key is already priced; D1 still runs, its keys are checked).
    Hang guard (job 1903677): heartbeat + prices.KeyWatchdog around the registry build, every capture advance, every nn / feat
    timing and the table write. Race guard: the csv write is APPEND-ONLY (old bytes verbatim, same line terminator, prefix
    sha256 verified) and is refused with RuntimeError when the csv or the json changed between their read and the write."""
    import io, re as _re
    from . import ledger as LG, prices as PZ
    m = _re.match(r'^prices_(.+)_M(\d+)\.csv$', os.path.basename(out_table))
    if not m: raise ValueError(f'price_arm_nets: {out_table!r} is not .../csv/prices_<table>_M<M>.csv')
    table, M = m.group(1), int(m.group(2)); root = os.path.dirname(os.path.dirname(os.path.abspath(out_table)))
    jp = os.path.join(root, 'json', f'prices_{table}_M{M}.json')
    wd = PZ.KeyWatchdog(table, M); step = wd.step; arm = f'arm {scheme_name}'
    have = set(); old_csv = None; old_json = None
    with step(f'{arm} read table'):
        if os.path.isfile(out_table):
            with open(out_table, 'rb') as fh: old_csv = fh.read()
            have = {r['key'] for r in csv.DictReader(io.StringIO(old_csv.decode('utf-8'), newline=''))}
        if os.path.isfile(jp):
            with open(jp, 'rb') as fh: old_json = fh.read()
    drives = ((int(nsteps), CAPTURE_DRIVES[0][1]),) + tuple(CAPTURE_DRIVES[1:])
    static, nets, feats = _arm_keys(scheme_name, problem, opts, step=step, label=arm, drives=drives[:1])
    if all(k in have for k in set(static) | set(nets) | set(feats)): return []
    if any(k not in have and k not in nets and k not in feats for k in static):    # a missing static key not met in D1
        _arm_keys(scheme_name, problem, opts, step=step, label=arm, drives=drives[1:], want_all=True, nets=nets, feats=feats, first=2)
    allk = set(static) | set(nets) | set(feats)
    want = sorted(k for k in allk if k not in have)
    if not want: return []
    unmet = [k for k in want if k not in nets and k not in feats]
    if unmet: raise PricingError(f'price_arm_nets: {scheme_name} {opts or {}}: key(s) {unmet} enumerated statically but not reached by any capture drive {drives} on {table} M={M}: no real input to time them')
    inner_keys = sorted({kk for k, (_, _, inner) in feats.items() if k in want for kk in inner})
    # B7 fix (21 Oct): time directly with the shared protocol. The old path re-ran measure_prices in a scratch dir, which (a) took
    # the 'ref' state (inline Radau / FileNotFoundError at M >= 512 without a refcache) and (b) subtracted SCRATCH inner prices,
    # not the out_table ones the runs are priced with. Inner prices now come from out_table (PricingError when one is missing).
    proto = dict(n_warm=PZ.N_WARM, n_trials=PZ.N_TRIALS, min_batch_s=PZ.MIN_BATCH_S); proto.update(protocol or {})
    tab = LG.load_prices(table, M, root) if old_csv is not None else {}
    lack = [kk for kk in inner_keys if kk not in tab]
    if lack: raise PricingError(f'price_arm_nets: {scheme_name}: feature inner keys not in {out_table}: {lack}')
    with step('provenance'): fsp = PZ.fs_provenance()               # FS-touching part once, under the watchdog
    import socket; node = socket.gethostname(); Q = ('median_s', 'min_s', 'max_s', 'q25_s', 'q75_s'); rows = {}; warns = {}
    for k in want:
        with step(k) as info:
            if k in nets:
                fwd, xin = nets[k]; torch_threads1(); fwd(xin); r = PZ.time_call(lambda: fwd(xin), **proto); warn = ''
                if not (math.isfinite(r['median_s']) and r['median_s'] > 0): raise PricingError(f'price_arm_nets: {k}: bad price {r}')
            else:
                build, args, inner = feats[k]; build(*args); r = PZ.time_call(lambda: build(*args), **proto)
                inner_s = sum(float(c) * tab[kk] for kk, c in inner.items()); warn = ''
                for q in Q: r[q] = r[q] - inner_s
                if r['median_s'] < 0: warn = f'negative residual {r["median_s"]:.3e} s clipped to 0'; warns[k] = warn
                for q in Q: r[q] = max(r[q], 0.0)
                if not all(math.isfinite(r[q]) for q in Q): raise PricingError(f'price_arm_nets: {k}: non-finite residual')
            r.update(key=k, node=node, warning=warn); rows[k] = r; info['tail'] = PZ._key_tail(r)
    prov = PZ.provenance(dict(family=table, M=M, protocol=proto, warnings=warns, torch_threads1=torch_threads1(),
                              inner={k: dict(feats[k][2]) for k in want if k in feats}), fs=fsp)
    with step('write_table'): _append_arm_rows(out_table, jp, old_csv, old_json, [rows[k] for k in want],
                                               dict(scheme=scheme_name, opts=opts or {}, keys=want, inner=inner_keys, static=sorted(static), provenance=prov))
    return want

def _append_arm_rows(out_table, jp, old_csv, old_json, add, entry):
    """price_arm_nets' write: APPEND-ONLY csv (old bytes verbatim, new rows with the old line terminator; a new table gets the
    header + CRLF rows as prices.write_table) + the json 'arm_nets' entry. RuntimeError, nothing written, when the csv or the
    json bytes differ from the ones read at the start (another writer, e.g. prices.append_missing on the shared table)."""
    import io
    from . import prices as PZ
    def now(path):
        if not os.path.isfile(path): return None
        with open(path, 'rb') as fh: return fh.read()
    if now(out_table) != old_csv: raise RuntimeError(f'price_arm_nets: {out_table} changed during the measurement (another writer): nothing written')
    if now(jp) != old_json: raise RuntimeError(f'price_arm_nets: {jp} changed during the measurement (another writer): nothing written')
    cols = list(PZ.COLUMNS)
    if old_csv is not None:
        text = old_csv.decode('utf-8'); eol = '\r\n' if '\r\n' in text else '\n'
        if not old_csv.endswith(eol.encode()): raise ValueError(f'price_arm_nets: {out_table} does not end with a line terminator')
        hdr = next(csv.reader(io.StringIO(text, newline='')), [])
        if tuple(hdr) != PZ.COLUMNS: raise ValueError(f'price_arm_nets: {out_table} columns {hdr} != {PZ.COLUMNS}: append-only write refused')
    else: eol = '\r\n'
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=cols, restval='', lineterminator=eol)
    if old_csv is None: w.writeheader()
    for r in add: w.writerow({c: (repr(r[c]) if isinstance(r.get(c), float) else r.get(c, '')) for c in cols})
    prefix = old_csv or b''; blob = prefix + buf.getvalue().encode('utf-8')
    PZ._atomic_write_bytes(out_table, blob)
    chk = now(out_table)
    if chk is None or PZ._sha256_bytes(chk[:len(prefix)]) != PZ._sha256_bytes(prefix):
        raise AssertionError(f'price_arm_nets: {out_table}: old rows changed after the write')
    doc = json.loads(old_json.decode('utf-8')) if old_json is not None else {}
    doc.setdefault('arm_nets', []).append(entry)
    PZ._atomic_write(jp, lambda fh: json.dump(doc, fh, indent=1, default=str))

DENSE_CAP = {'EXPRB43': ('F5',)}; DENSE_CAP_MAX_M = 512      # (scheme, families) with a dense n x n object left: only to M = 512 (v5, 19 Oct)

def campaign_ladder():
    """the benchmark ladder: Nmin, 2 Nmin, ... <= Nmax with (Nmin, Nmax) = splits.CAMPAIGN_LADDER"""
    nmin, nmax = splits.CAMPAIGN_LADDER; out = []; N = int(nmin)
    while N <= nmax: out.append(N); N *= 2
    return out

DUPLICATE_OF = {'T3': 'T3sweep', 'T0': 'T0campaign'}     # R13: T0 dropped (= T0campaign); T3 = its settings not already in T3sweep

def _dup_labels(group):
    other = DUPLICATE_OF.get(group)
    if not other: return set()
    return {f"{physics_label(splits.make_equation(f, kw))}__N{kw.get('M', 128)}" for f, kw, _ in splits.settings(other)}

def pairs(group, schemes):
    """[(setting index, (family, kwargs, ladder), scheme)] in a fixed order: settings outer, schemes inner; dense-phi
    EXPRB43 is not paired with F5 settings of M > 512 (its dense Jacobian; v5); a setting that already belongs to the group
    named in DUPLICATE_OF is not paired (the same rows would be computed twice; R13)"""
    S = splits.settings(group); dup = _dup_labels(group)
    keep = [(i, st) for i, st in enumerate(S) if f"{physics_label(splits.make_equation(st[0], st[1]))}__N{st[1].get('M', 128)}" not in dup]
    return [(i, st, s) for i, st in keep for s in schemes if not (st[0] in DENSE_CAP.get(s, ()) and int(st[1].get('M', 128)) > DENSE_CAP_MAX_M)]

def _row_path(label, scheme, group):
    return os.path.join(paths.rows_dir(group), f'{label}__{scheme}.csv')

def _read_row(path):
    with open(path, newline='') as fh: r = next(csv.DictReader(fh))
    err = float(r['err']); return dict(err=err, N=int(r['N']), dt=float(r['dt']), stable=r['stable'] == 'True', rejected_regime=r.get('rejected_regime') == 'True')

REPEATS = int(os.environ.get('HOI_TIMING_REPEATS', 3)); WARMUP = int(os.environ.get('HOI_TIMING_WARMUP', 1))   # Sanaa ruling 21 Oct: 1 warm-up discarded, 3 timed repeats, MEDIAN wall
WALL_RULE = f'warmup{WARMUP}_median{max(REPEATS, 1)}'
SNAPSHOT_GROUPS = ('T0campaign',); SNAPSHOT_MMAX = 512; NSNAP = 65                                            # spec §2: snapshots on T0campaign, M <= 512 only
_TIMING_EXCLUDE = ('wall', 'w_ft')

def _instrumented(scheme, run, snapshot_times=None):
    """run() (a protocols call that builds the integrator through the registry) with the integrator instrumented:
    timers on the counted primitives, the wall split, the nets it loads -> (row, integrator, timers, loaded model files)"""
    from ..integrators.sanaa import rhem2, rhem3
    make = registry.REGISTRY[scheme]; box = {}; loaded = []; orig = (rhem2.model_path, rhem3.model_path)
    def mp(name):
        p = paths.model_path(name); loaded.append(p); return p
    def factory(p, **kw):
        rhem2.model_path = rhem3.model_path = mp
        try: s = make(p, **kw)
        finally: rhem2.model_path, rhem3.model_path = orig
        torch_threads1()                            # lazy: torch is imported by the net load inside make (v3 nets) -> 1 thread
        T = instrument.Timers(); instrument.install(s, T); instrument.hook_wall(s, snapshot_times); box.update(s=s, T=T); return s
    registry.REGISTRY[scheme] = factory
    try: row = run()
    finally: registry.REGISTRY[scheme] = make
    return row, box['s'], box['T'], loaded

def _counts_equal(a, b):
    from ..integrators.base import Counters
    same = lambda x, y: (x == y) or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
    return all(same(a.get(k), b.get(k)) for k in Counters.FIELDS if k not in _TIMING_EXCLUDE) and same(a['err'], b['err'])

def measured_row(eq, scheme, run, group=None, refprov=None, adaptive=False):
    """one benchmark row with the comparator-lane measurements: WARMUP discarded runs + REPEATS timed runs (the MEDIAN-wall
    run is reported, its timers / weights with it -- for an odd REPEATS its wall IS the median; even: upper-middle run; the counts must agree across all runs), the reference provenance,
    the environment, the net manifest, the final state (.npz) and on T0campaign M <= 512 the 65 snapshots (q_loc / dt_cap /
    reason come from protocols.run_one, v5 core)"""
    M = int(getattr(eq, 'M', eq.n)); snap = (not adaptive) and group in SNAPSHOT_GROUPS and M <= SNAPSHOT_MMAX
    times = np.linspace(0.0, eq.T, NSNAP) if snap else None; runs = []; nrun = WARMUP + max(REPEATS, 1)
    for k in range(nrun):
        runs.append(_instrumented(scheme, run, times if k == nrun - 1 else None))
    timed = runs[WARMUP:]
    order = sorted(range(len(timed)), key=lambda i: float(timed[i][0]['wall'])); best = timed[order[len(order) // 2]]   # median-wall run
    row, s, T, loaded = best; row = dict(row)
    row.update(instrument.timing_fields(s, T, row))
    row['wall_reps'] = json.dumps([float(x[0]['wall']) for x in timed]); row['wall_warmup'] = float(runs[0][0]['wall']) if WARMUP else math.nan
    row['n_repeats'] = len(timed); row['wall_rule'] = f'warmup{WARMUP}_median{len(timed)}'; row['repeat_counts_identical'] = all(_counts_equal(runs[0][0], x[0]) for x in runs)
    row.update(instrument.env_fields()); row['net_manifest'] = instrument.manifest_hash(loaded); row.update(refprov or {})
    tth = torch_threads1(); row['threads_torch'] = '-' if tth is None else tth
    # new-definition cost (cost lane): the reported run's exact ledger priced with the shared (family, M) table (HOI_PRICE_DIR);
    # wall stays Counters.wall of the reported instrumented repeat (today's definition)
    if os.environ.get('HOI_PRICE_DIR', '').strip():
        same_led = all(x[1].c.led.counts == runs[0][1].c.led.counts for x in runs)
        rid = f"{row['label']}__{scheme}"; sd = paths.results_dir('testing', 'json', 'ledger', group or 'nogroup')
        row.update(ledger_cost_fields(s.c.led, eq.family, M, float(row['wall']), rid, sd,
                                      extra=dict(scheme=scheme, group=group, ledger_repeats_identical=same_led)))
        row['ledger_repeats_identical'] = same_led
    else:
        row.update(Cmeas=math.nan, Cmeas_def='', Cmeas_source='not computed: HOI_PRICE_DIR unset (no price table)')
    row.setdefault('q_loc', None); row.setdefault('dt_cap', None)             # adaptive rows: no envelope (core: constant-step rows)
    if 'rejected_regime' not in row:               # adaptive rows (protocols.run_adaptive sets none; check_row requires it, 20 Oct):
        row['rejected_regime'] = bool(float(row.get('nsubfb') or 0) > 0.5 * max(int(row.get('nsteps') or 0), 1))   # run_one's definition
    bw = getattr(eq, 'jac_bw', None); row['jac_bw'] = -1 if bw is None else int(bw)
    ns = int(row.get('nsteps') or 0); nJs = row.get('nJ_start')
    row['nJ_per_step'] = (float(row['nJ']) - float(nJs)) / ns if (ns > 0 and nJs is not None and np.isfinite(float(nJs))) else math.nan
    if scheme == 'EXPRB43' and not adaptive:
        from ..equations import operators as op
        row['nJ_per_step_expected'] = float(op.comb_period(eq.n, bw) if bw is not None else eq.n)
    if group:
        snap_s = runs[-1][1]                        # the run that recorded the snapshots (the counts are identical across runs)
        u = getattr(s, '_u_final', None); d = paths.results_dir('testing', 'npz', 'states', group); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{row['label']}__{scheme}.npz")
        np.savez_compressed(p, u=np.asarray(u) if u is not None else np.zeros(0), err=row['err'], T=eq.T, Nt=row.get('Nt', 0), stable=row['stable'])
        row['state_path'] = p
        if snap:
            d = paths.results_dir('testing', 'npz', 'snapshots', group); os.makedirs(d, exist_ok=True); sn = getattr(snap_s, '_snaps', {})
            ts = sorted(sn); p = os.path.join(d, f"{row['label']}__{scheme}.npz")
            np.savez_compressed(p, t=np.array(ts), u=np.array([sn[t] for t in ts]) if ts else np.zeros((0, eq.n)))
            row['snapshot_path'] = p; row['n_snapshots'] = len(ts)
    return row

def run_one_counted(eq, scheme, Nt, group=None, refprov=None):
    """protocols.run_one (frozen rules) under the comparator-lane measurements (measured_row)"""
    return measured_row(eq, scheme, lambda: run_one(eq, scheme, Nt), group=group, refprov=refprov)

def run_adaptive_counted(eq, scheme, tol, group=None, refprov=None):
    return measured_row(eq, scheme, lambda: run_adaptive(eq, scheme, tol), group=group, refprov=refprov, adaptive=True)

def _save_checked(r, group):
    p = save_row(r, group); instrument.check_row(r); return p      # the row is on disk first; a failed checklist then stops the task loudly

def run_pair(group, setting, scheme, verbose=True, floor=None):
    fam, kw, lad = setting; eq = splits.make_equation(fam, kw)
    refprov = refcache.prepare(eq)                                   # cache at M >= 512 (else computed here), floor + provenance
    if verbose: print(f"  reference {refprov['ref_kind']} {refprov['ref_path']} floor {refprov['ref_floor']:.2e}", flush=True)
    _scheme_ladder(group, eq, lad, scheme, refprov, verbose=verbose, floor=floor)

def _scheme_ladder(group, eq, lad, scheme, refprov, verbose=True, floor=None):
    """the rows of one scheme on one setting whose reference is installed in eq (refprov = refcache.prepare(eq)): the CAMPAIGN
    ladder + the bisection, or the tolerances of an adaptive setting. Shared by run_pair (per-pair mode) and run_setting
    (per-setting mode), so both write the same rows, states, snapshots and limits."""
    floor = FLOOR if floor is None else floor
    os.makedirs(paths.rows_dir(group), exist_ok=True)
    if lad and lad[0] == 'tol':
        for tol in lad[1:]:
            r = run_adaptive_counted(eq, scheme, tol, group=group, refprov=refprov); p = _save_checked(r, group)
            if verbose: print(f'  {scheme} tol={tol:g} err={r["err"]:.2e} C={r["cost"]:.0f} -> {os.path.basename(p)}', flush=True)
        return
    M = int(getattr(eq, 'M', eq.n)); rerun = _rerun(M)
    nbelow = 0; rows = []; all_kept = True
    for Nt in campaign_ladder():
        path = _row_path(run_label(eq, Nt=Nt), scheme, group)
        if os.path.exists(path) and not rerun: r = _read_row(path); how = 'kept'
        else: r = run_one_counted(eq, scheme, Nt, group=group, refprov=refprov); _save_checked(r, group); how = 'rerun' if rerun else 'run'; all_kept = False
        rows.append(r)                                               # unstable rungs are rows too (stable=False, q_loc, reason; v5 core): never dropped
        if verbose: print(f'  {scheme:16s} Nt={Nt:5d} err={r["err"]:.2e} ({how})', flush=True)
        if r['stable'] and not r['rejected_regime'] and r['err'] <= floor:
            nbelow += 1
            if nbelow >= 2: break                                    # spec §1: stop at two stable rungs below the floor
    lp = limit_path(group, physics_label(eq), M, scheme)
    if all_kept and _limit_ok(lp):
        if verbose: print(f'  {scheme:16s} limit kept -> {os.path.basename(lp)}', flush=True)
        return
    lim = stability_limit(eq, scheme, rows); p = save_limit(lim, eq, scheme, group)
    if verbose: print(f'  {scheme:16s} dt_max={lim["dt_max"]:.4e} capped={lim["capped"]} -> {os.path.basename(p)}', flush=True)

def _limit_ok(lp):
    """a limits file that exists AND parses (a killed / preempted task may have left a truncated one: then the bisection is redone)"""
    if not os.path.exists(lp): return False
    try:
        with open(lp) as fh: return 'dt_max' in json.load(fh)
    except (ValueError, OSError): return False

def _rerun(M):
    mmin = os.environ.get('HOI_RERUN_MMIN', '').strip()
    return bool(mmin) and M >= int(mmin)

# ---------------- per-setting mode (Sanaa, 20 Oct): one task = one setting x ALL its schemes, one process ----------------
# Spec §3 "one process, one back-end, one build for all schemes": the equation is built once and its reference (refcache.prepare:
# the cache at M >= 512, else Radau + the floor solve in the process) is installed ONCE and shared by every scheme; each scheme
# then runs _scheme_ladder, the per-pair code path, so the rows / states / snapshots / limits are the same files with the same
# non-timing values as the per-pair mode. A scheme that raises is recorded as a failure row (results/testing/csv/failures/
# <group>/, NOT in the rows folder, so no table reads it) and the task goes on with the next scheme; the command exits 1 at the
# end when any scheme failed. A scheme that finished gets a done marker (results/testing/json/done/<group>/; a failure row of
# the same scheme is then superseded: the marker names it); a resubmitted task skips the marked schemes (and builds no
# reference when all are marked), the others resume rung by rung as in the per-pair mode. HOI_RERUN_MMIN forces a rerun
# regardless of the marker, as it does for the rungs.
def setting_tasks(group, schemes, mmax=None):
    """[(setting index, setting, [schemes])]: the settings of pairs(group, schemes) (same exclusions) in splits order, each with
    its paired schemes in the given order; mmax keeps only the settings with M <= mmax (e.g. 256: no reference cache needed)"""
    out = {}; order = []
    for i, st, s in pairs(group, schemes):
        if mmax is not None and int(st[1].get('M', 128)) > int(mmax): continue
        if i not in out: out[i] = (st, []); order.append(i)
        out[i][1].append(s)
    return [(i, out[i][0], out[i][1]) for i in order]

def _setting_file(kind, group, eq, scheme):
    ext, sub = {'done': ('json', 'done'), 'failure': ('csv', 'failures')}[kind]
    return os.path.join(paths.results_dir('testing', ext, sub, group), f"{physics_label(eq)}__N{int(getattr(eq, 'M', eq.n))}__{scheme}.{ext}")

def done_path(group, eq, scheme): return _setting_file('done', group, eq, scheme)
def failure_path(group, eq, scheme): return _setting_file('failure', group, eq, scheme)

def _write_failure(group, eq, scheme, index, exc, tb):
    from ..io.records import write_row
    row = dict(group=group, setting_index=index, label=physics_label(eq), family=eq.family, M=int(getattr(eq, 'M', eq.n)), scheme=scheme,
               error_type=type(exc).__name__, error=str(exc)[:2000], traceback=tb[-4000:], time=time.strftime('%Y-%m-%d %H:%M:%S'))
    row.update(instrument.env_fields()); p = failure_path(group, eq, scheme); write_row(p, row); return p

def run_setting(group, setting, schemes, verbose=True, floor=None, index=None):
    """every scheme of one setting in this process (per-setting mode); returns [(scheme, failure-row path)] of the failed ones"""
    import traceback
    fam, kw, lad = setting; eq = splits.make_equation(fam, kw); M = int(getattr(eq, 'M', eq.n)); rerun = _rerun(M)
    todo = [s for s in schemes if rerun or not os.path.exists(done_path(group, eq, s))]
    for s in schemes:
        if s not in todo and verbose: print(f'  {s:16s} done (marker kept) -> skipped', flush=True)
    if not todo: return []
    failed = []
    try: refprov = refcache.prepare(eq)                              # ONE reference for all schemes of the setting
    except Exception as e:
        tb = traceback.format_exc(); print(tb, file=sys.stderr, flush=True)
        return [(s, _write_failure(group, eq, s, index, e, tb)) for s in todo]
    if verbose: print(f"  reference {refprov['ref_kind']} {refprov['ref_path']} floor {refprov['ref_floor']:.2e}", flush=True)
    for s in todo:
        t0 = time.perf_counter()
        try: _scheme_ladder(group, eq, lad, s, refprov, verbose=verbose, floor=floor)
        except Exception as e:
            tb = traceback.format_exc(); print(f'  {s:16s} FAILED: {type(e).__name__}: {e}\n{tb}', file=sys.stderr, flush=True)
            failed.append((s, _write_failure(group, eq, s, index, e, tb))); continue
        fp = failure_path(group, eq, s); dp = done_path(group, eq, s); os.makedirs(os.path.dirname(dp), exist_ok=True)
        tmp = f'{dp}.tmp{os.getpid()}'
        with open(tmp, 'w') as fh:
            json.dump(dict(group=group, setting_index=index, label=physics_label(eq), M=M, scheme=s, wall_s=time.perf_counter() - t0,
                           git_hash=instrument.git_hash(), time=time.strftime('%Y-%m-%d %H:%M:%S'),
                           supersedes_failure=fp if os.path.exists(fp) else '', node=instrument.env_fields()['node'], cpu_model=instrument.cpu_model()), fh)
        os.replace(tmp, dp)                                          # atomic: a marker exists only for a finished scheme
        if verbose: print(f'  {s:16s} done in {time.perf_counter() - t0:.0f} s', flush=True)
    return failed

def _mmax(argv, k):
    return int(argv[k]) if len(argv) > k and argv[k] not in ('', 'all') else None

def main(argv):
    cmd, group, schemes = argv[0], argv[1], argv[2].split()
    for s in schemes:
        if s not in registry.REGISTRY: raise SystemExit(f'unknown scheme {s!r} (not in integrators/registry.py)')
    if cmd in ('count-settings', 'list-settings', 'run-setting'):     # per-setting mode: <index> = setting task, optional [Mmax]
        S = setting_tasks(group, schemes, _mmax(argv, 4 if cmd == 'run-setting' else 3))
        if cmd == 'count-settings': print(len(S)); return
        if cmd == 'list-settings':
            for k, (i, (fam, kw, lad), ss) in enumerate(S): print(k, i, fam, kw, ' '.join(ss))
            return
        k = int(argv[3])
        if not 0 <= k < len(S): raise SystemExit(f'index {k} out of range: group {group} has {len(S)} settings with these schemes')
        i, st, ss = S[k]; print(f'setting task {k}/{len(S)}: setting {i} {st[0]} {st[1]} schemes [{" ".join(ss)}]', flush=True)
        failed = run_setting(group, st, ss, index=i)
        if failed:
            print(f'setting task {k}: {len(failed)} of {len(ss)} schemes FAILED: ' + ', '.join(f'{s} -> {p}' for s, p in failed), file=sys.stderr, flush=True)
            raise SystemExit(1)
        return
    P = pairs(group, schemes)
    if cmd == 'count': print(len(P))
    elif cmd == 'list':
        for k, (i, (fam, kw, lad), s) in enumerate(P): print(k, s, i, fam, kw, lad)
    elif cmd == 'run':
        k = int(argv[3])
        if not 0 <= k < len(P): raise SystemExit(f'index {k} out of range: group {group} x {len(schemes)} schemes has {len(P)} pairs')
        i, st, s = P[k]; print(f'pair {k}/{len(P)}: setting {i} {st[0]} {st[1]} scheme {s}', flush=True); run_pair(group, st, s)
    elif cmd == 'all':
        for k, (i, st, s) in enumerate(P): print(f'pair {k}/{len(P)}', flush=True); run_pair(group, st, s)
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv[1:])
