"""benchmark/recost_rows.py -- re-price stored full-T rows from their ledger sidecars (Sanaa, 23 Oct; job 1903709 recost).

Job 1903709 (NN2-only full-T, 15 arms x 234 cells = 3510 runs) ran with a STALE benchmark/group.py (0c39176f): every row's
Cmeas / C_* is on the old pricing (feature builds + bookkeeping counted, NN2 forward at the timed table price). The scheme
code was current, so the exact integer ledger counts in the sidecars json/ledger/ledger_<arm>__<label>.json are valid. This
module re-prices every row from those counts with group.ledger_cost_fields (THE pipeline cost code, never re-implemented)
under group.COST_CONVENTION, and writes the re-priced rows to a NEW run folder. No simulation, no timing.

  python -m HighOrderIntegration.benchmark.recost_rows --src OLD_RUN_DIR --dst NEW_RUN_DIR --price-dir PRICE_DIR
         [--price-family-key F6=F1,...] [--expect-rows 3510] [--dry-run]

Per row (rows_<group>_M<M>.csv of OLD/csv): the sidecar (OLD/json/ledger/<basename of ledger_json>, else ledger_json) must
exist, name the row (run_id = <arm>__<label>, family, M, wall), and carry the price-table sha of the row AND of the table in
PRICE_DIR now (the prices are the original ones, never re-timed). The old cost columns are kept as <col>_ledgerv1.
Hard checks (exit 3, named, nothing written to NEW/csv):
  (a) group.COST_CONVENTION == REQUIRED_CONVENTION, and every output row carries cost_convention == it;
  (b) identity: Cmeas_ledgerv1 == Cmeas + C_feat_excluded + C_bookkeeping_excluded + (C_nn_timed - C_nn_arith) (rel 1e-9):
      the old Cmeas was computed AT RUN TIME by the old code from the same counts, so this ties the new split to it;
  (c) independent re-computation (L008: not the same code path): Cmeas from the sidecar counts, the price CSV read here
      with the csv module, nn[ConvNet...] at (macs_per_point + tanh/point) x n x b, b = numpy.polyfit slope of axpy[n=*]
      over the family's tables, macs from the manifests' macs_per_point, tanh from models.ARCHS (rel 1e-9), every row.
The bookkeeping split by kind (C_bk_est / secant / guess / tests) is NOT in the 0c39176f sidecars (no counts_bk_by_kind):
those columns are NaN on every re-priced row (ledger_cost_fields' own rule); C_bookkeeping_excluded (the total) is exact.
Writes NEW/csv/rows_*.csv, NEW/json/ledger/ledger_<arm>__<label>.json (new sidecars), NEW/json/recost_check.json.
Refuses when NEW/csv already holds rows_*.csv. --dry-run: every check, sidecars to a temp dir, NEW untouched.
RE-PRICE ON OTHER TABLES (26 Oct, --reprice-from-price-dir OWN_DIR; job 1904010: the unseen-equation rows of g7 / g8 were priced on
freshly measured tables, g6's on its own): the row is moved from its OWN tables (OWN_DIR: the row's price-table sha must be the
sha of OWN_DIR's table and of the sidecar) to PRICE_DIR's tables. Check (b) is replaced by (b'): group.ledger_cost_fields on OWN_DIR
reproduces the row's Cmeas (rel 1e-9), so the counts and the original pricing are tied; (a) and (c) run on PRICE_DIR as above. The
old cost columns are kept as <col>_ownprice; columns price_dir_own / price_table_sha256_own record the source tables.
Exit 0 ok; 2 input missing / refused; 3 a check failed."""
import os, sys, csv, json, math, glob, re, argparse, tempfile, hashlib

REQUIRED_CONVENTION = 'nofeat_nobk_arith_v1'
RTOL = 1e-9

class Fail(Exception):
    def __init__(self, code, msg): super().__init__(msg); self.code = code

def _f(v):
    try: return float(v)
    except (TypeError, ValueError): return math.nan

def _close(a, b, rtol=RTOL):
    return a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= rtol * max(abs(a), abs(b)))

def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def convention_guard():
    """group (the cost code) importable and on the required convention, else Fail 3"""
    try:
        from . import group as G
    except Exception as e:
        raise Fail(3, f'benchmark.group cannot be imported ({type(e).__name__}: {e}): no re-pricing')
    c = getattr(G, 'COST_CONVENTION', None)
    if c != REQUIRED_CONVENTION:
        raise Fail(3, f'group.COST_CONVENTION = {c!r} != {REQUIRED_CONVENTION!r}: stale group.py, no re-pricing')
    return G

# ---------------- independent re-computation (check (c)): shares NO pricing code with group / ledger ----------------
class Independent:
    def __init__(self, price_dir, models_dir):
        self.price_dir, self.models_dir = price_dir, models_dir; self._tab = {}; self._b = {}; self._nn = None

    def table(self, name, M):
        k = (name, int(M))
        if k not in self._tab:
            p = os.path.join(self.price_dir, 'csv', f'prices_{name}_M{int(M)}.csv')
            with open(p, newline='') as fh: self._tab[k] = {r['key']: float(r['median_s']) for r in csv.DictReader(fh)}
        return self._tab[k]

    def slope(self, name):
        if name not in self._b:
            import numpy as np
            x, y = [], []
            for p in sorted(glob.glob(os.path.join(self.price_dir, 'csv', f'prices_{name}_M*.csv'))):
                m = re.match(r'^prices_' + re.escape(name) + r'_M(\d+)\.csv$', os.path.basename(p))
                if not m: continue
                for k, v in self.table(name, int(m.group(1))).items():
                    mm = re.match(r'^axpy\[n=(\d+)\]$', k)
                    if mm: x.append(float(mm.group(1))); y.append(v)
            self._b[name] = float(np.polyfit(np.array(x), np.array(y), 1)[0])
        return self._b[name]

    def nn_points(self):
        """(MAC + tanh) per point of the N2 ConvNet: one value over every N2 manifest (they must agree)"""
        if self._nn is None:
            from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.models import ARCHS
            vals = set()
            for d in sorted(glob.glob(os.path.join(self.models_dir, '*', 'manifest.json'))):
                with open(d) as fh: m = json.load(fh)
                if m.get('kind') != 'N2' or 'macs_per_point' not in m: continue
                tanh = sum((m.get('cout', 1) if co is None else co) for co, _ in ARCHS[m.get('arch') or 'dil2t'][:-1])
                vals.add(int(m['macs_per_point']) + int(tanh))
            if len(vals) != 1: raise Fail(3, f'independent check: N2 manifests under {self.models_dir} give MAC+tanh per point {sorted(vals)} (need one value)')
            self._nn = vals.pop()
        return self._nn

    def cmeas(self, counts, table, M):
        pr = self.table(table, M); pf = pr['f']; n = None; t = 0.0
        for (_, key) in counts:
            mm = re.match(r'^norm\[n=(\d+)\]$', key)
            if mm: n = int(mm.group(1))
        n = int(M) if n is None else n
        for (comp, key), c in counts.items():
            if comp in ('feat', 'bk') or key.startswith('feat['): continue
            p = self.nn_points() * n * self.slope(table) if key.startswith('nn[ConvNet') else pr[key]
            t += c * p
        return t / pf

# ---------------- the re-pricing ----------------
COST_KEEP_SUFFIX = '_ledgerv1'

def sidecar_of(row, src):
    lj = row.get('ledger_json') or ''
    cand = ([os.path.join(src, 'json', 'ledger', os.path.basename(lj))] if lj else []) + ([lj] if lj else [])
    p = next((c for c in cand if c and os.path.isfile(c)), None)
    if p is None: raise Fail(2, f"{row.get('arm')} {row.get('label')}: ledger sidecar not found ({cand})")
    with open(p) as fh: return p, json.load(fh)

def recost_row(G, row, src, sidecar_dir, price_dir, mapping, ind, group, own_dir=None):
    arm, label = row.get('arm'), row.get('label')
    p, doc = sidecar_of(row, src)
    rid = f'{arm}__{label}'
    if doc.get('run_id') != rid: raise Fail(3, f'{p}: run_id {doc.get("run_id")!r} != row {rid!r}')
    fam, M = row.get('family'), int(float(row.get('M')))
    if doc.get('family') != fam or int(doc.get('M')) != M: raise Fail(3, f'{rid}: sidecar family/M {doc.get("family")}/{doc.get("M")} != row {fam}/{M}')
    wall = _f(row.get('wall')); dw = _f(doc.get('wall'))
    if not _close(wall, dw, 1e-12): raise Fail(3, f'{rid}: row wall {wall!r} != sidecar wall {dw!r}')
    counts = {(comp, key): int(n) for comp, d in doc['counts_by_component'].items() for key, n in d.items()}
    if own_dir is not None:          # re-price on other tables: (b') the row's own tables reproduce its Cmeas
        _, op, osha = G.load_price_table(own_dir, fam, M, mapping)
        if not (doc.get('price_table_sha256') == osha == row.get('price_table_sha256')):
            raise Fail(3, f'{rid}: the row / sidecar price-table sha ({row.get("price_table_sha256")} / {doc.get("price_table_sha256")}) is not the sha of {op} ({osha}): wrong --reprice-from-price-dir')
        with tempfile.TemporaryDirectory(prefix='recost_own_') as td:
            sub = {nm: {tuple(ck.split('|', 1)): int(n) for ck, n in d.items()} for nm, d in (doc.get('subset_counts') or {}).items()}
            own = G.ledger_cost_fields(counts, fam, M, wall, rid, td, price_dir=own_dir, mapping=mapping, bk_kinds=doc.get('counts_bk_by_kind'), subsets=sub)
        for k in [c for c in own if c.startswith('C_') and c.endswith('_work')]:     # the subset costs are reproduced too
            if k in row and not _close(_f(row.get(k)), float(own[k])):
                raise Fail(3, f'{rid}: identity (b-own) broken on {k}: own tables {own[k]!r}, row {row.get(k)!r}')
        if not _close(_f(row.get('Cmeas')), float(own['Cmeas'])):
            raise Fail(3, f'{rid}: identity (b-own) broken: the own tables give Cmeas {own["Cmeas"]!r}, the row holds {row.get("Cmeas")!r}')
    _, tp, tsha = G.load_price_table(price_dir, fam, M, mapping)
    if own_dir is None and not (doc.get('price_table_sha256') == tsha == row.get('price_table_sha256')):
        raise Fail(3, f'{rid}: price table sha differs (sidecar {doc.get("price_table_sha256")}, row {row.get("price_table_sha256")}, '
                      f'now {tsha} {tp}): the prices are not the original ones')
    new = G.ledger_cost_fields(counts, fam, M, wall, rid, sidecar_dir, price_dir=price_dir, mapping=mapping,
                               extra=dict(arm=arm, scheme=doc.get('scheme'), group=group, mode=doc.get('mode'), recost_of=p,
                                          recost_from_definition=doc.get('definition'), recost_note='re-priced from the sidecar counts (recost_rows)'),
                               bk_kinds=doc.get('counts_bk_by_kind'),
                               subsets=({nm: {tuple(ck.split('|', 1)): int(n) for ck, n in d.items()} for nm, d in (doc.get('subset_counts') or {}).items()}
                                        if own_dir is not None else None))   # re-price: C_fallback_work / C_retry_work on the new tables too
    if new.get('cost_convention') != REQUIRED_CONVENTION: raise Fail(3, f'{rid}: cost_convention {new.get("cost_convention")!r}')
    old = _f(row.get('Cmeas')); c4 = float(new['Cmeas'])
    rebuilt = c4 + float(new['C_feat_excluded']) + float(new['C_bookkeeping_excluded']) + (float(new['C_nn_timed']) - float(new['C_nn_arith']))
    if own_dir is None and not _close(old, rebuilt): raise Fail(3, f'{rid}: identity (b) broken: old Cmeas {old!r} != new split sum {rebuilt!r}')
    if own_dir is not None: rebuilt = float(own['Cmeas'])     # (b-own): the own tables' Cmeas, checked against the row above
    ci = ind.cmeas(counts, G.price_table_name(fam, mapping), M)
    if not _close(ci, c4): raise Fail(3, f'{rid}: independent Cmeas (c) {ci!r} != group.ledger_cost_fields Cmeas {c4!r}')
    out = dict(row); sfx = COST_KEEP_SUFFIX if own_dir is None else '_ownprice'
    for k in new:
        # re-price mode: old copies of the COST columns only (Cmeas, C_*, the table identity); an old T_<c> copy would give the old
        # C_<c>_ownprice a T_ partner and arm_plots.components would count it as a component (sum != Cmeas, L003 refusal)
        if k in row and (own_dir is None or k == 'Cmeas' or k.startswith('C_') or k.startswith('price_table')): out[k + sfx] = row[k]
    if own_dir is not None: out.update(price_dir_own=own_dir, price_table_sha256_own=row.get('price_table_sha256'))
    out.update({k: ('' if v is None else v) for k, v in new.items()})
    out.update(recost='sidecar', recost_source_ledger_json=p, price_dir=price_dir)
    return out, dict(rid=rid, old=old, new=c4, rel_b=abs(old - rebuilt) / max(abs(old), 1e-300), rel_c=abs(ci - c4) / max(abs(c4), 1e-300))

def run(src, dst, price_dir, pfk='', expect_rows=None, dry_run=False, models_dir=None, echo=print, own_dir=None):
    G = convention_guard()
    from .. import paths
    sd = os.path.join(src, 'csv'); files = sorted(fn for fn in (os.listdir(sd) if os.path.isdir(sd) else []) if re.match(r'^rows_[A-Za-z0-9]+_M\d+\.csv$', fn))
    if not files: raise Fail(2, f'no rows_<group>_M<M>.csv under {sd}')
    if not os.path.isdir(os.path.join(price_dir, 'csv')): raise Fail(2, f'price dir {price_dir}/csv missing')
    dd = os.path.join(dst, 'csv')
    if not dry_run and glob.glob(os.path.join(dd, 'rows_*.csv')): raise Fail(2, f'{dd} already holds rows_*.csv: a new tag is required, nothing is overwritten')
    if os.path.abspath(src) == os.path.abspath(dst): raise Fail(2, '--dst must differ from --src')
    mapping = G.parse_family_key(pfk)
    ind = Independent(price_dir, models_dir or paths.MODELS)
    sidecar_dir = tempfile.mkdtemp(prefix='recost_dry_') if dry_run else os.path.join(dst, 'json', 'ledger')
    outs, stats = {}, []
    for fn in files:
        group = re.match(r'^rows_([A-Za-z0-9]+)_M\d+\.csv$', fn).group(1)
        with open(os.path.join(sd, fn), newline='') as fh: r = csv.DictReader(fh); hdr = list(r.fieldnames or []); rows = list(r)
        seen = set(); res = []
        for row in rows:
            if not row.get('arm') and not row.get('label'): raise Fail(3, f'{fn}: a row with no arm / label (truncated file?)')
            k = (row.get('arm'), row.get('label'))
            if k in seen: raise Fail(3, f'{fn}: duplicate row {k}')
            seen.add(k)
            o, s = recost_row(G, row, src, sidecar_dir, price_dir, mapping, ind, group, own_dir=own_dir); res.append(o); stats.append(s)
        h = list(hdr)
        for o in res:
            for k in o:
                if k not in h: h.append(k)
        outs[fn] = (h, res); echo(f'recost: {fn}: {len(res)} rows re-priced')
    n = sum(len(v[1]) for v in outs.values())
    if expect_rows is not None and n != int(expect_rows): raise Fail(3, f'{n} rows re-priced, expected {expect_rows}')
    off = [(fn, o.get('arm'), o.get('label')) for fn, (_, res) in outs.items() for o in res if o.get('cost_convention') != REQUIRED_CONVENTION]
    if off: raise Fail(3, f'{len(off)} output row(s) not on {REQUIRED_CONVENTION}, e.g. {off[:3]}')
    gsha = _sha(G.__file__)
    summ = dict(src=src, dst=dst, price_dir=price_dir, reprice_from_price_dir=own_dir, price_family_key=pfk, rows=n, files={fn: len(v[1]) for fn, v in outs.items()},
                cost_convention=REQUIRED_CONVENTION, group_py=G.__file__, group_py_sha256=gsha,
                **({'identity_b_max_rel': max(s['rel_b'] for s in stats)} if own_dir is None else
                   {'own_tables_reproduce_row_cmeas_max_rel': max(s['rel_b'] for s in stats)}),
                independent_c_max_rel=max(s['rel_c'] for s in stats), rtol=RTOL,
                cmeas_ratio_new_over_old_min=min(s['new'] / s['old'] for s in stats if s['old'] > 0),
                cmeas_ratio_new_over_old_max=max(s['new'] / s['old'] for s in stats if s['old'] > 0),
                bk_kind_split='NaN: the 0c39176f sidecars carry no counts_bk_by_kind', dry_run=bool(dry_run))
    bl, bk = ('identity (b)', 'identity_b_max_rel') if own_dir is None else ('own tables reproduce the rows', 'own_tables_reproduce_row_cmeas_max_rel')
    echo(f"recost: {n} rows on {REQUIRED_CONVENTION}; {bl} max rel {summ[bk]:.2e}, independent (c) max rel "
         f"{summ['independent_c_max_rel']:.2e} (tol {RTOL}); new/old Cmeas in [{summ['cmeas_ratio_new_over_old_min']:.4g}, {summ['cmeas_ratio_new_over_old_max']:.4g}]")
    if dry_run:
        import shutil
        shutil.rmtree(sidecar_dir, ignore_errors=True)
        echo(f'recost: DRY RUN: nothing written under {dst} (temporary sidecars removed)'); return summ
    os.makedirs(dd, exist_ok=True); os.makedirs(os.path.join(dst, 'json'), exist_ok=True)
    for fn, (h, res) in outs.items():
        p = os.path.join(dd, fn); tmp = p + '.tmp_recost'
        with open(tmp, 'w', newline='') as fh: w = csv.DictWriter(fh, fieldnames=h, restval=''); w.writeheader(); w.writerows(res)
        os.replace(tmp, p)
    with open(os.path.join(dst, 'json', 'recost_check.json'), 'w') as fh: json.dump(summ, fh, indent=1)
    echo(f'recost: {len(outs)} rows files -> {dd}; check -> {os.path.join(dst, "json", "recost_check.json")}')
    return summ

def verify(dst, echo=print):
    """post-check of a written run folder: every rows_*.csv row carries cost_convention == REQUIRED_CONVENTION (Fail 3)"""
    convention_guard()
    files = sorted(glob.glob(os.path.join(dst, 'csv', 'rows_*.csv')))
    if not files: raise Fail(2, f'no rows_*.csv under {dst}/csv')
    n = bad = 0
    for p in files:
        with open(p, newline='') as fh:
            for r in csv.DictReader(fh): n += 1; bad += int(r.get('cost_convention') != REQUIRED_CONVENTION)
    if bad: raise Fail(3, f'{bad} of {n} rows under {dst}/csv are not on {REQUIRED_CONVENTION}')
    echo(f'verify: {n} rows in {len(files)} files, all on {REQUIRED_CONVENTION}'); return n

def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m HighOrderIntegration.benchmark.recost_rows', description=__doc__.split('\n')[0])
    ap.add_argument('--src'); ap.add_argument('--dst', required=True); ap.add_argument('--price-dir')
    ap.add_argument('--price-family-key', default=''); ap.add_argument('--expect-rows', type=int, default=None)
    ap.add_argument('--models-dir', default=None); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--verify-only', action='store_true', help='only check that every row under --dst is on the required convention')
    ap.add_argument('--reprice-from-price-dir', default=None, help="the rows' OWN price dir: move the rows from it to --price-dir (check (b') replaces (b))")
    a = ap.parse_args(argv)
    try:
        if a.verify_only: verify(a.dst); return 0
        if not (a.src and a.price_dir): raise Fail(2, '--src and --price-dir are required')
        run(a.src, a.dst, a.price_dir, a.price_family_key, a.expect_rows, a.dry_run, a.models_dir, own_dir=a.reprice_from_price_dir)
    except Fail as e:
        print(f'recost_rows: FAILED (exit {e.code}): {e}', flush=True); return e.code
    return 0

if __name__ == '__main__': sys.exit(main())
