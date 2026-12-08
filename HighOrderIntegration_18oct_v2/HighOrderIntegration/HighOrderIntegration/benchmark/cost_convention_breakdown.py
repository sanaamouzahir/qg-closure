"""benchmark/cost_convention_breakdown.py — the effect of each cost-convention change, one at a time (Sanaa, 22 Oct).

Reads the run rows <rows>/rows_*.csv (evaluate / fullT rows, priced by group.ledger_cost_fields under group.COST_CONVENTION =
nofeat_nobk_arith_v1) and reports, per arm x family x M, the cost ratio arm / base (same rows file, same label: the same cell)
under five conventions, rebuilt from the row's own columns (nothing re-priced):
  (0) old       C0 = Cmeas + C_feat_excluded + C_bookkeeping_excluded + (C_nn_timed - C_nn_arith)
  (1) nofeat    C0 - C_feat_excluded                    (only the feature builds excluded)
  (2) nobk      C0 - C_bookkeeping_excluded             (only the bookkeeping excluded)
  (3) arith     C0 - (C_nn_timed - C_nn_arith)          (only the N_2 forward at arithmetic cost)
  (4) final     Cmeas                                   (all three: nofeat_nobk_arith_v1)
Exact because the three parts are disjoint by construction: feat = ledger component 'feat' + feat[...] keys, bk = component
'bk', C_nn_* = the ConvNet charges outside both. Two statistics per convention: ratio_<conv>_median = median over cells of
arm/base, ratio_<conv>_pooled = sum(arm) / sum(base) over the same cells.
The bookkeeping parts C_bk_est / C_bk_secant / C_bk_guess / C_bk_tests (they must sum to C_bookkeeping_excluded, rel 1e-9) are
reported per part as: bk_<p>_arm_f_median and bk_<p>_base_f_median (absolute, in f units like Cmeas), bk_<p>_ratio_pooled
(sum arm / sum base; NaN when the base sum is 0) and bk_<p>_share_of_old_median (arm part / arm C0).

Cells: arm and base row both eligible (the predicate of evaluate.py:568 _below without the error floor: stable and not
rejected_regime, CSV cells parsed like evaluate._parse), and all five costs of both rows finite and > 0 (other eligible pairs
are counted in n_dropped_nonfinite). The base arm is 'base' (--base).

  python -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows DIR [--base base] [--out FILE.csv] [--bk-parts-optional]
  (--out also writes FILE.md, same stem; --bk-parts-optional: rows re-priced by recost_rows from sidecars with no bk kind
  split, the C_bk_* columns NaN everywhere: the five ratios are reported, the kind table is NaN and said so)
Exit 0 ok; 2 no rows file / no paired cell; 3 a contract violation, named: a row of another cost convention, a required
column missing or empty on an eligible row, a required column all-NaN over the eligible rows, bk parts not summing to
C_bookkeeping_excluded, a duplicate (file, label, arm) row."""
import os, sys, csv, glob, math, statistics, argparse

# ---- the ONE column-name mapping (logical name -> CSV column written by group.ledger_cost_fields / evaluate rows)
COL = dict(arm='arm', label='label', family='family', M='M', stable='stable', rejected='rejected_regime',
           final='Cmeas', feat='C_feat_excluded', bk='C_bookkeeping_excluded', nn_timed='C_nn_timed', nn_arith='C_nn_arith',
           convention='cost_convention', bk_est='C_bk_est', bk_secant='C_bk_secant', bk_guess='C_bk_guess', bk_tests='C_bk_tests')
CONVS = ('old', 'nofeat', 'nobk', 'arith', 'final')
PARTS = ('est', 'secant', 'guess', 'tests')
NUM = ('final', 'feat', 'bk', 'nn_timed', 'nn_arith') + tuple(f'bk_{p}' for p in PARTS)     # numeric required columns
NEED = ('arm', 'label', 'family', 'M', 'stable', 'convention') + NUM                         # rejected_regime optional (absent = no)
BK_SUM_RTOL = 1e-9

class Fail(Exception):
    def __init__(self, code, msg): super().__init__(msg); self.code = code

def _f(v):
    try: return float(v)
    except (TypeError, ValueError): return math.nan

def _parse_flag(v):
    """truth of one CSV cell as evaluate._parse + bool(): '' / None -> False, 'True'/'False', numbers, else non-empty string"""
    if v is None or v == '': return False
    if v in ('True', 'False'): return v == 'True'
    try: return bool(float(v))
    except ValueError: return bool(v)

def eligible(r):
    """mirror of evaluate.py:568 (_below) without the err floor: bool(stable) and not bool(rejected_regime)"""
    return _parse_flag(r.get(COL['stable'])) and not _parse_flag(r.get(COL['rejected']))

def costs(r):
    """{convention: cost} of one row (raises Fail 3 on a missing / empty column)"""
    miss = [COL[k] for k in NEED if r.get(COL[k]) in (None, '')]
    if miss: raise Fail(3, f"row {r.get(COL['arm'])} {r.get(COL['label'])}: missing column(s) {miss}")
    c4, F, B, T, A = (_f(r[COL[k]]) for k in ('final', 'feat', 'bk', 'nn_timed', 'nn_arith'))
    c0 = c4 + F + B + (T - A)
    return dict(old=c0, nofeat=c0 - F, nobk=c0 - B, arith=c0 - (T - A), final=c4)

def bk_parts(r):
    return {p: _f(r.get(COL[f'bk_{p}'])) for p in PARTS}

def load(rows_dir):
    files = sorted(glob.glob(os.path.join(rows_dir, 'rows_*.csv')))
    if not files: raise Fail(2, f'no rows_*.csv in {rows_dir}')
    out = []
    for fp in files:
        with open(fp, newline='') as fh:
            for r in csv.DictReader(fh): r['_file'] = os.path.basename(fp); out.append(r)
    return out

def check(rows, convention, bk_optional=False):
    """the contract checks (Fail 3, named) on the eligible rows; duplicates and convention on every row. bk_optional: the
    bookkeeping parts C_bk_* may be NaN on every row (rows re-priced from sidecars without the kind split, recost_rows)"""
    seen = {}
    for r in rows:
        k = (r['_file'], r.get(COL['label']), r.get(COL['arm']))
        if k in seen: raise Fail(3, f'duplicate row (file, label, arm) = {k}')
        seen[k] = r
    bad = sorted({str(r.get(COL['convention'])) for r in rows
                  if r.get(COL['convention']) not in (None, '') and r.get(COL['convention']) != convention})
    if bad: raise Fail(3, f'rows of cost convention(s) {bad}, not {convention!r}: re-price them first')
    el = [r for r in rows if eligible(r)]
    for r in el:
        miss = [COL[k] for k in NEED if r.get(COL[k]) in (None, '')]
        if miss: raise Fail(3, f"{r['_file']} row {r.get(COL['arm'])} {r.get(COL['label'])}: missing column(s) {miss}")
        if r[COL['convention']] != convention: raise Fail(3, f"{r['_file']} row {r.get(COL['label'])}: cost convention {r[COL['convention']]!r} != {convention!r}")
    if el:
        allnan = [COL[k] for k in NUM if not (bk_optional and k.startswith('bk_')) and not any(math.isfinite(_f(r[COL[k]])) for r in el)]
        if allnan: raise Fail(3, f'required column(s) all-NaN over the {len(el)} eligible rows: {allnan}')
    for r in el:
        B = _f(r[COL['bk']]); s = bk_parts(r)
        if not (math.isfinite(B) and all(math.isfinite(v) for v in s.values())): continue      # NaN split: nothing to check
        tot = math.fsum(s.values())
        if not (tot == B or abs(tot - B) <= BK_SUM_RTOL * max(abs(tot), abs(B))):
            raise Fail(3, f"{r['_file']} row {r.get(COL['arm'])} {r.get(COL['label'])}: sum C_bk_* = {tot!r} != "
                          f"C_bookkeeping_excluded = {B!r} (rel tol {BK_SUM_RTOL})")
    return el

def _med(v):
    v = [x for x in v if math.isfinite(x)]
    return statistics.median(v) if v else math.nan

def _ratio(a, b):
    return a / b if (math.isfinite(a) and math.isfinite(b) and b != 0) else math.nan

def breakdown(rows, base='base', convention=None, bk_optional=False):
    """[dict(arm, family, M, n_cells, n_dropped_nonfinite, ratio_<conv>_median, ratio_<conv>_pooled, bk_<p>_...)] sorted"""
    if convention is None:
        from .group import COST_CONVENTION as convention
    el = check(rows, convention, bk_optional)
    idx = {(r['_file'], r[COL['label']], r[COL['arm']]): r for r in el}
    cells, dropped = {}, {}
    for (fl, lab, arm), r in idx.items():
        if arm == base: continue
        b = idx.get((fl, lab, base))
        if b is None: continue
        key = (arm, r[COL['family']], int(float(r[COL['M']])))
        ca, cb = costs(r), costs(b)
        if not all(math.isfinite(v) and v > 0 for v in list(ca.values()) + list(cb.values())):
            dropped[key] = dropped.get(key, 0) + 1; continue
        cells.setdefault(key, []).append((ca, cb, bk_parts(r), bk_parts(b)))
    if not cells: raise Fail(2, f'no paired (arm, {base}) cell with finite positive costs')
    out = []
    for key in sorted(cells):
        v = cells[key]; arm, fam, M = key
        d = dict(arm=arm, family=fam, M=M, n_cells=len(v), n_dropped_nonfinite=dropped.get(key, 0))
        for k in CONVS:
            d[f'ratio_{k}_median'] = _med([ca[k] / cb[k] for ca, cb, _, _ in v])
            d[f'ratio_{k}_pooled'] = _ratio(math.fsum(ca[k] for ca, _, _, _ in v), math.fsum(cb[k] for _, cb, _, _ in v))
        for p in PARTS:
            pa = [sa[p] for _, _, sa, sb in v if math.isfinite(sa[p]) and math.isfinite(sb[p])]
            pb = [sb[p] for _, _, sa, sb in v if math.isfinite(sa[p]) and math.isfinite(sb[p])]
            d[f'bk_{p}_arm_f_median'] = _med([sa[p] for _, _, sa, _ in v])
            d[f'bk_{p}_base_f_median'] = _med([sb[p] for _, _, _, sb in v])
            d[f'bk_{p}_ratio_pooled'] = _ratio(math.fsum(pa), math.fsum(pb)) if pa else math.nan
            d[f'bk_{p}_share_of_old_median'] = _med([sa[p] / ca['old'] for ca, _, sa, _ in v])
        out.append(d)
    return out

def header():
    return (['arm', 'family', 'M', 'n_cells', 'n_dropped_nonfinite'] + [f'ratio_{k}_{s}' for k in CONVS for s in ('median', 'pooled')]
            + [f'bk_{p}_{s}' for p in PARTS for s in ('arm_f_median', 'base_f_median', 'ratio_pooled', 'share_of_old_median')])

def _fmt(v):
    return f'{v:.4g}' if isinstance(v, float) else str(v)

def write_md(path, res, base, rows_dir, bk_note=''):
    L = [f'# Cost-convention breakdown (arm / {base})', '',
         f'Rows: `{rows_dir}`. Per arm x family x M; cells = same rows file and label, both rows stable and not rejected, all costs finite > 0.', '',
         'Conventions: (0) old = Cmeas + C_feat_excluded + C_bookkeeping_excluded + (C_nn_timed - C_nn_arith); '
         '(1) nofeat = old - C_feat_excluded; (2) nobk = old - C_bookkeeping_excluded; (3) arith = old - (C_nn_timed - C_nn_arith); '
         '(4) final = Cmeas. median = median over cells of arm/base; pooled = sum(arm)/sum(base).', '',
         '## Cost ratio arm / base', '']
    h = ['arm', 'family', 'M', 'n_cells', 'n_dropped_nonfinite'] + [f'ratio_{k}_{s}' for k in CONVS for s in ('median', 'pooled')]
    L += ['| ' + ' | '.join(h) + ' |', '|' + '---|' * len(h)] + ['| ' + ' | '.join(_fmt(d[c]) for c in h) + ' |' for d in res]
    L += ['', '## Bookkeeping parts (f units, like Cmeas; ratio = sum arm / sum base; share = arm part / arm old cost)', '']
    if bk_note: L += [bk_note, '']
    h2 = ['arm', 'family', 'M'] + [c for c in header() if c.startswith('bk_')]
    L += ['| ' + ' | '.join(h2) + ' |', '|' + '---|' * len(h2)] + ['| ' + ' | '.join(_fmt(d[c]) for c in h2) + ' |' for d in res]
    with open(path, 'w', encoding='utf-8') as fh: fh.write('\n'.join(L) + '\n')

def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m HighOrderIntegration.benchmark.cost_convention_breakdown', description=__doc__.split('\n')[0])
    ap.add_argument('--rows', required=True); ap.add_argument('--base', default='base')
    ap.add_argument('--out', default=None, help='output csv (a .md with the same stem is written next to it)')
    ap.add_argument('--bk-parts-optional', action='store_true',
                    help='accept rows whose C_bk_* kind split is NaN everywhere (re-priced from sidecars without counts_bk_by_kind); the five convention ratios are unaffected')
    a = ap.parse_args(argv)
    try:
        res = breakdown(load(a.rows), a.base, bk_optional=a.bk_parts_optional)
    except Fail as e:
        print(f'cost_convention_breakdown: FAILED (exit {e.code}): {e}', flush=True); return e.code
    hdr = header()
    print(f'cost ratio arm/{a.base} per arm x family x M; (0) old (1) nofeat only (2) nobk only (3) arith only (4) final', flush=True)
    short = ['arm', 'family', 'M', 'n_cells'] + [f'ratio_{k}_{s}' for k in CONVS for s in ('median', 'pooled')]
    print('  ' + ' '.join(f'{h:>14}' for h in short), flush=True)
    for d in res: print('  ' + ' '.join(f'{_fmt(d[c]):>14}' for c in short), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(hdr); w.writerows([[d[c] for c in hdr] for d in res])
        nan_bk = all(not math.isfinite(d[f'bk_{p}_arm_f_median']) for d in res for p in PARTS)
        note = ('Bookkeeping split by kind NOT AVAILABLE: the rows were re-priced from ledger sidecars that carry no '
                'counts_bk_by_kind (total C_bookkeeping_excluded is exact; the kind columns are NaN).') if nan_bk else ''
        if note: print('cost_convention_breakdown: ' + note, flush=True)
        md = os.path.splitext(a.out)[0] + '.md'; write_md(md, res, a.base, a.rows, note)
        print(f'cost_convention_breakdown: {len(res)} (arm, family, M) lines -> {a.out} + {md}', flush=True)
    return 0

if __name__ == '__main__': sys.exit(main())
