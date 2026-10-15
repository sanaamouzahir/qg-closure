"""Tests for tools/lesson_rules/check_lessons.py rules L022 (blind float cast
of every field of a loaded mixed-type table) and L016 (NaN through a builtin
min/max/sorted reducer or a truthiness check; second occurrence 2026-10-15,
e36_wres_lap.py).

    python -m pytest tools/lesson_rules/test_check_lessons.py -q

Positives reproduce both incidents: 2026-08-06 nr_common.py (npz key loop,
JSON 'meta' string) and 2026-09-26 compare_centre.py (DictReader row with a
boolean column).  Negatives are the guarded forms the rule must accept.
"""
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_lessons as cl  # noqa: E402


def l022(src):
    return cl.scan_l022(textwrap.dedent(src))


POSITIVE = {
    # 2026-08-06 nr_common.py, verbatim shape of the pre-fix loop: the key
    # DENYLIST (`if _k == 't': continue`) did not save it
    'incident1_npz_key_loop': '''
        import numpy as np
        _z = np.load(tp, allow_pickle=False)
        _out = {}
        for _k in _z.files:
            if _k == 't':
                continue
            _v = np.asarray(_z[_k], dtype=np.float64)
            _out[_k] = _v
    ''',
    # 2026-09-26 compare_centre.py class, generalized: every csv column of a
    # DictReader row to float (the verbatim pre-fix line cast an explicit
    # allowlist that wrongly contained a bool column -- see the xfail below)
    'incident2_dictreader_comprehension': '''
        import csv
        out = {}
        with open(p) as fh:
            for r in csv.DictReader(fh):
                out[float(r["t"])] = {k: float(v) for k, v in r.items()}
    ''',
    'npz_dictcomp_files': '''
        import numpy as np
        d = np.load(p)
        tab = {k: np.asarray(d[k], float) for k in d.files}
    ''',
    'npz_dictcomp_iter_direct': '''
        import numpy as np
        d = np.load(p)
        tab = {k: np.asarray(d[k], dtype="f8") for k in d}
    ''',
    'npz_with_as': '''
        import numpy as np
        with np.load(p) as z:
            tab = {k: z[k].astype(np.float64) for k in z.keys()}
    ''',
    'rows_list_then_loop': '''
        import csv
        rows = list(csv.DictReader(open(p)))
        for row in rows:
            for k in row:
                row[k] = float(row[k])
    ''',
    'reader_var_enumerate_values': '''
        import csv
        rd = csv.DictReader(fh)
        for i, row in enumerate(rd):
            vals = [float(x) for x in row.values()]
    ''',
    'pandas_whole_frame_astype': '''
        import pandas as pd
        df = pd.read_csv(p)
        arr = df.astype(float)
    ''',
    'pandas_values_astype': '''
        import pandas as pd
        df = pd.read_csv(p)
        arr = df.values.astype(np.float64)
    ''',
    'pandas_read_csv_dtype_float': '''
        import pandas as pd
        df = pd.read_csv(p, dtype=float)
    ''',
    'pandas_columns_loop': '''
        import pandas as pd
        df = pd.read_csv(p)
        cols = {c: df[c].to_numpy().astype(float) for c in df.columns}
    ''',
    'genfromtxt_names': '''
        import numpy as np
        d = np.genfromtxt(p, names=True, dtype=None, delimiter=",")
        tab = {n: np.asarray(d[n], dtype=float) for n in d.dtype.names}
    ''',
    # progress.csv readers found in the sgs tree (all columns of rows[0])
    'rows0_all_columns': '''
        import csv
        rows = list(csv.DictReader(open(p)))
        out = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    ''',
    # a name-pattern DENYLIST excludes some keys and casts the rest
    'pattern_denylist_continue': '''
        import numpy as np
        z = np.load(p)
        for k in z.files:
            if k.startswith('meta'):
                continue
            v = np.asarray(z[k], dtype=np.float64)
    ''',
}

NEGATIVE = {
    # 2026-08-06 fix as merged in nr_common.py: dtype.kind branch
    'incident1_fixed_dtype_kind': '''
        import numpy as np
        _z = np.load(tp, allow_pickle=False)
        _out = {}
        for _k in _z.files:
            if _k == 't':
                continue
            _raw = _z[_k]
            if _raw.dtype.kind in ('U', 'S', 'O'):
                _out[_k] = _raw
                continue
            _v = np.asarray(_raw, dtype=np.float64)
            _out[_k] = _v
    ''',
    # 2026-09-26 fix in compare_centre.py: explicit column allowlist
    'incident2_fixed_allowlist': '''
        import csv
        DIAG_COLS = ("max_mach", "stiffness")
        out = {}
        with open(p) as fh:
            for r in csv.DictReader(fh):
                out[float(r["t"])] = {k: (float(r[k]) if r[k] != "" else
                                          float("nan")) for k in DIAG_COLS}
    ''',
    'isinstance_ifexp': '''
        import numpy as np
        d = np.load(p)
        tab = {k: (np.asarray(d[k], float) if isinstance(d[k], np.ndarray)
                   and d[k].dtype.kind in "fiu" else d[k]) for k in d.files}
    ''',
    'comprehension_dtype_filter': '''
        import numpy as np
        d = np.load(p)
        tab = {k: np.asarray(d[k], float) for k in d.files
               if d[k].dtype.kind in "fiub"}
    ''',
    'comprehension_allowlist_filter': '''
        import csv
        for r in csv.DictReader(fh):
            x = {k: float(v) for k, v in r.items() if k in NUMERIC}
    ''',
    'try_except_in_loop': '''
        import csv
        for r in csv.DictReader(fh):
            for k, v in r.items():
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    ''',
    'try_except_around_comprehension': '''
        import csv
        def to_num(r):
            try:
                return {k: float(v) for k, v in r.items()}
            except (TypeError, ValueError):
                return None
        for r in csv.DictReader(fh):
            pass
    ''',
    'pandas_select_dtypes': '''
        import pandas as pd
        df = pd.read_csv(p)
        arr = df.select_dtypes("number").astype(float)
    ''',
    'pandas_single_column': '''
        import pandas as pd
        df = pd.read_csv(p)
        t = df["t"].astype(float)
    ''',
    'not_a_loaded_table': '''
        cfg = {"a": "1.0", "b": "2"}
        vals = {k: float(v) for k, v in cfg.items()}
    ''',
    'json_load_not_table': '''
        import json
        meta = json.load(open(p))
        vals = {k: float(v) for k, v in meta.items()}
    ''',
    'npy_array_astype': '''
        import numpy as np
        a = np.load("x.npy")
        b = a.astype(np.float64)
    ''',
    'genfromtxt_plain_numeric': '''
        import numpy as np
        d = np.genfromtxt(p, delimiter=",")
        b = d.astype(float)
    ''',
    'key_only_use': '''
        import numpy as np
        d = np.load(p)
        for k in d.files:
            print(k, float(len(k)))
    ''',
    'syntax_error_is_skipped': '''
        print "py2"
    ''',
    'name_pattern_selection': '''
        import numpy as np
        z = np.load(p)
        fr = sorted([(k[:-2], float(z[k])) for k in z.files
                     if k.endswith('_t') and k.startswith('frame')])
    ''',
    'negated_pattern_continue_is_selection': '''
        import csv
        rr = list(csv.DictReader(open(p)))
        for k in rr[0]:
            if not k.startswith('E_'):
                continue
            E = np.array([float(x[k]) for x in rr])
    ''',
    'rows_slice_is_not_a_row': '''
        import csv
        evs = list(csv.DictReader(f))[:10]
        re = [float(run.Re_snap[int(ev['frame'])]) for ev in evs]
    ''',
}

# The VERBATIM 2026-09-26 pre-fix line (git c297374): an explicit column
# allowlist that wrongly contained the bool column max_T_at_centre.  Which
# columns are non-numeric is a property of the DATA, not the code, so no
# static rule can see this; the allowlist form is accepted by design.
INCIDENT2_VERBATIM = '''
    import csv
    DIAG_COLS = ("max_mach", "max_T", "max_T_at_centre", "cum_steps")
    out = {}
    with open(p) as fh:
        for r in csv.DictReader(fh):
            out[float(r["t"])] = {k: float(r[k]) for k in DIAG_COLS}
'''


@pytest.mark.xfail(strict=True, reason='wrong allowlist is data-dependent; '
                   'not statically detectable (documented limit of L022)')
def test_l022_incident2_verbatim_limit():
    assert l022(INCIDENT2_VERBATIM)


@pytest.mark.parametrize('name', sorted(POSITIVE))
def test_l022_flags(name):
    hits = l022(POSITIVE[name])
    assert len(hits) == 1, (name, hits)


@pytest.mark.parametrize('name', sorted(NEGATIVE))
def test_l022_accepts_guarded(name):
    assert l022(NEGATIVE[name]) == [], name


def test_l022_through_scan_file_and_waiver(tmp_path):
    f = tmp_path / 'bad.py'
    f.write_text(textwrap.dedent(POSITIVE['npz_dictcomp_files']))
    assert [r for r, _, _ in cl.scan_file(f) if r == 'L022'] == ['L022']
    waived = textwrap.dedent(POSITIVE['npz_dictcomp_files']).replace(
        'for k in d.files}',
        'for k in d.files}  # convention-ok: file written by us, all float')
    f.write_text(waived)
    assert [r for r, _, _ in cl.scan_file(f) if r == 'L022'] == []


def test_l022_real_fixed_compare_centre():
    """the fixed 2026-09-26 script must pass (when the tree is present)."""
    root = Path(__file__).resolve().parents[2]
    hits = []
    for base in (root, root.parent.parent):   # repo root or main checkout
        p = (base / 'Stable_implicit_ML_augmented_time_integration_scheme'
             / 'experiments' / 'P2_point_explosion' / 'cases'
             / 'blast_g1.667_kappa0.216T1_mu1e-6_T01e-3' / 'runs'
             / 'N128_t1.2' / 'code' / 'compare_centre.py')
        if p.exists():
            hits = cl.scan_l022(p.read_text(encoding='utf-8'))
            break
    else:
        pytest.skip('compare_centre.py not in this checkout')
    assert hits == []


# ---------------------------------------------------------------------------
# L016: NaN through a builtin reducer / truthiness check.  Second occurrence
# 2026-10-15 (e36_wres_lap.py `"frozen_best": min(tab.values())` returned the
# leading NaN as the best FD error); first 2026-08-04 C3 (NaN-truthy guard).
# ---------------------------------------------------------------------------
def l016(src):
    return cl.scan_l016(textwrap.dedent(src))


L016_POSITIVE = {
    # verbatim shape of e36_wres_lap.py job_fdreal BEFORE commit 3ebd5aec
    'e36_wres_lap_prefix': '''
        def job_fdreal(case, outp):
            tab = {}
            for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
                fd = (R31.FWR["f"](u0 + h * v, W) - R31.FWR["f"](u0 - h * v, W)) / (2 * h)
                tab["%.0e" % h] = float(nrm(fd - jv)) / nj
            jl = cx.ops._jC(u0, v)
            tabl = {}
            for h in (1e-4, 1e-6, 1e-8):
                fd = (cx.ops._f(u0 + h * v) - cx.ops._f(u0 - h * v)) / (2 * h)
                tabl["%.0e" % h] = float(nrm(fd - jl)) / float(nrm(jl))
            out["tests"][tag] = {"frozen_fd_rel_err_by_h": tab, "frozen_best": min(tab.values()),
                                 "live_fd_rel_err_by_h": tabl, "live_best": min(tabl.values()),
                                 "note": "real f also has HLLC / positivity-limiter kinks"}
    ''',
    'max_errs_list': '''
        errs = [run(c) for c in cases]
        worst = max(errs)
    ''',
    'sorted_residuals': '''
        r = sorted(residuals)
    ''',
    'genexp_over_rows': '''
        lo = min(x["stable_rel_err"] for x in rows)
    ''',
    'min_key_get': '''
        best_h = min(tab, key=tab.get)
    ''',
    'sorted_items_by_value': '''
        ranked = sorted(scores.items(), key=lambda kv: kv[1])
    ''',
    'sorted_key_err': '''
        ranked = sorted(pts, key=lambda p: p["err"])
    ''',
    'list_literal_of_errs': '''
        worst = max([err_a, err_b, err_c])
    ''',
    'if_err_truthy': '''
        err = float(np.linalg.norm(a - b))
        if err:
            report(err)
    ''',
    'if_not_rho': '''
        if not rho:
            raise RuntimeError("rho")
    ''',
    'ifexp_best': '''
        s = "%.2e" % best if best else "-"
    ''',
    'while_res_and': '''
        while res and it < 50:
            res = step()
    ''',
    'capital_G': '''
        if G:
            print(G)
    ''',
    'attr_norm': '''
        if self.norm:
            pass
    ''',
}

L016_NEGATIVE = {
    # e36_wres_lap.py AFTER commit 3ebd5aec (finite-only reducer)
    'e36_wres_lap_fixed': '''
        def _finite_min(tab, what):
            import numpy as np
            fin = [x for x in tab.values() if np.isfinite(x)]
            if not fin:
                raise RuntimeError("fdreal %s: no finite FD error in %r" % (what, tab))
            return min(fin)

        def job_fdreal(case, outp):
            out["tests"][tag] = {"frozen_fd_rel_err_by_h": tab,
                                 "frozen_best": _finite_min(tab, "frozen " + tag),
                                 "live_fd_rel_err_by_h": tabl,
                                 "live_best": _finite_min(tabl, "live " + tag)}
    ''',
    'isfinite_in_expression': '''
        best = min(x for x in tab.values() if math.isfinite(x))
    ''',
    'isfinite_preceding_lines': '''
        errs = np.asarray(errs)
        errs = errs[np.isfinite(errs)]
        worst = max(errs)
    ''',
    'np_reducers_not_builtin': '''
        a = np.min(errs); b = np.nanmax(errs); c = errs.max()
    ''',
    'two_arg_scalar_min': '''
        n = min(n_steps, 10)
    ''',
    'non_metric_collection': '''
        last = max(files)
        k = sorted(names)
    ''',
    'sorted_items_by_key': '''
        for k, v in sorted(d.items(), key=lambda kv: int(kv[0])):
            pass
    ''',
    'shadowed_min': '''
        def min(xs):
            return xs[0]
        b = min(errs)
    ''',
    'explicit_float_tests': '''
        if err is not None and np.isfinite(err) and err > 0:
            pass
        if not np.isfinite(rho):
            raise RuntimeError
    ''',
    'container_bound_name': '''
        res = {}
        if res:
            pass
    ''',
    'plural_emptiness': '''
        if errs:
            pass
    ''',
    'boolean_flag_names': '''
        if keep_best or err_ok or out["C1_residual_jit_bitwise"]:
            pass
    ''',
    'subscript_unknown_element': '''
        x = float(np.nanmin(G["P_" + pop])) if G["P_" + pop] else None
    ''',
    'opt_out_comment': '''
        worst = max(errs)  # lesson-ok: L016
        if err:  # lesson-ok: L016, L022
            pass
    ''',
}


@pytest.mark.parametrize('name', sorted(L016_POSITIVE))
def test_l016_flags(name):
    assert l016(L016_POSITIVE[name]), name


@pytest.mark.parametrize('name', sorted(L016_NEGATIVE))
def test_l016_accepts(name):
    assert l016(L016_NEGATIVE[name]) == [], (name,
                                            l016(L016_NEGATIVE[name]))


def test_l016_incident_lines():
    """both NaN-first reducers of the pre-fix e36 code are reported."""
    hits = l016(L016_POSITIVE['e36_wres_lap_prefix'])
    assert len(hits) == 2 and all('min()' in m for _, m in hits)


def test_l016_through_scan_file_and_waivers(tmp_path):
    f = tmp_path / 'x.py'
    f.write_text('tab = {}\nbest = min(tab.values())\n')
    assert [(r, i) for r, i, _ in cl.scan_file(f) if r == 'L016'] == \
        [('L016', 2)]
    f.write_text('tab = {}\nbest = min(tab.values())  # lesson-ok: L016\n')
    assert [r for r, _, _ in cl.scan_file(f) if r == 'L016'] == []
    f.write_text('tab = {}\nbest = min(tab.values())  '
                 '# convention-ok: values are ints, never NaN\n')
    assert [r for r, _, _ in cl.scan_file(f) if r == 'L016'] == []
    f.write_text('tab = {}\nbest = min(tab.values())  # lesson-ok: L022\n')
    assert [r for r, _, _ in cl.scan_file(f) if r == 'L016'] == ['L016']


def test_l016_real_e36_fixed():
    """the fixed e36_wres_lap.py must pass (when the tree is present)."""
    root = Path(__file__).resolve().parents[2]
    for base in (root, root.parent.parent):
        p = (base / 'Stable_implicit_ML_augmented_time_integration_scheme'
             / 'experiments' / 'E36_exact_product_variant' / 'code'
             / 'e36_wres_lap.py')
        if p.exists():
            break
    else:
        pytest.skip('e36_wres_lap.py not in this checkout')
    assert cl.scan_l016(p.read_text(encoding='utf-8')) == []
