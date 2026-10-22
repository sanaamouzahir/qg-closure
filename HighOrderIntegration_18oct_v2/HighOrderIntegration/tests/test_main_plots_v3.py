"""benchmark/main_plots_v3 (Sanaa 22 Oct; job 1903698 found 0 stems and exited 0): the default cost root is
<R>/data/comparators/testing/png/<PKG>/<stem>/csv/, and the script exits non-zero when it finds no stem (2) or writes no PNG (3).
Synthetic tables only."""
import csv, os, shutil, tempfile
from HighOrderIntegration.benchmark import main_plots_v3 as MP

PHYS = 'F1_heater_S55_tau0.055_w0.45_kappa1.1T0_diff2_arith_Lexact'
CELL_COLS = ('family', 'setting', 'M', 'Nt', 'dt', 'method', 'kind', 'label', 'err', 'stable', 'rejected_regime', 'Cmeas')

def _write(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)

def _tables(stem_dir, methods):
    st = f'{PHYS}__N512_t0.3'; cells, order, stab = [], [], []
    for m in methods:
        for k, Nt in enumerate((4, 8, 16, 32)):
            cells.append(dict(family='F1', setting=st, M=512, Nt=Nt, dt=0.3 / Nt, method=m, kind='arm', label=f'{PHYS}__N512_Nt{Nt}_t0.3',
                              err=10.0 ** (-3 - 2 * k), stable='True', rejected_regime='False', Cmeas=100.0 * Nt))
        order.append(dict(family='F1', setting=st, order=4.0, method=m, M=512))
        stab.append(dict(family='F1', setting=st, dt_max_stable=0.075, unstable=0, method=m, M=512))
    _write(os.path.join(stem_dir, 'csv', 'cost_v1_cells.csv'), CELL_COLS, cells)
    _write(os.path.join(stem_dir, 'csv', 'cost_v1_order.csv'), ('family', 'setting', 'order', 'method', 'M'), order)
    _write(os.path.join(stem_dir, 'csv', 'cost_v1_stability.csv'), ('family', 'setting', 'dt_max_stable', 'unstable', 'method', 'M'), stab)

def _T(root): return os.path.join(root, 'data', 'comparators', 'testing')

def test_no_stem_exits_nonzero(tmp_path):
    os.makedirs(os.path.join(_T(str(tmp_path)), MP.PKG, 'cost_v1', 'compare_T1hiM_M512'))   # the OLD default location: must not be read
    assert MP.main(['--root', str(tmp_path)]) == 2
    assert MP.main(['--root', str(tmp_path), '--dry-run']) == 2

def test_zero_png_exits_nonzero(tmp_path):
    stem = os.path.join(_T(str(tmp_path)), 'png', MP.PKG, 'compare_T1hiM_M512')
    _tables(stem, ['SANAA exact', 'ARK3'])                                  # no ML arm -> nothing to draw
    assert MP.main(['--root', str(tmp_path)]) == 3

def test_default_cost_root_png_pkg(tmp_path):
    stem = os.path.join(_T(str(tmp_path)), 'png', MP.PKG, 'compare_T1hiM_M512')
    _tables(stem, list(MP.ML_ARMS) + ['ARK3'])
    out = tempfile.mkdtemp(prefix='mp')            # short output path (Windows MAX_PATH); the cost root is the --root default
    try: rc = MP.main(['--root', str(tmp_path), '--out', out, '--md-dir', os.path.join(out, '..', os.path.basename(out) + '_md')])
    except Exception: shutil.rmtree(out, ignore_errors=True); raise
    assert rc == 0
    for kind in ('cost_vs_error', 'order', 'max_dt'):
        assert os.path.isfile(os.path.join(out, kind, 'T1hiM_M512', f'{PHYS}.png')), kind
    files = [f for _, _, fs in os.walk(out) for f in fs]
    assert files and all(f.endswith('.png') for f in files)                 # PNG-only tree
    shutil.rmtree(out, ignore_errors=True); shutil.rmtree(out + '_md', ignore_errors=True)
