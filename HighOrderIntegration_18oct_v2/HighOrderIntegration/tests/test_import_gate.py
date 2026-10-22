"""stage(-1) import gate (cost lane v1b, 21 Oct): MODULES covers the static import closure of the job entry points, the gate
imports them all, it fails (exit 2, naming the module) on a bundle that lacks one, prices._parse_spec == run.parse_spec; and
the syntax pass (22 Oct) compiles every bundle .py and, with --target 3.11, rejects 3.12-only (PEP 701 / PEP 695) syntax: the
pre-fix recost_old_bigM.py line 334 fails."""
import os
import pytest
import shutil
import subprocess
import sys

T = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, T)

from HighOrderIntegration.benchmark import import_gate as ig   # noqa: E402


def test_modules_cover_static_closure():
    closure, missing = ig.static_closure()
    assert not missing, missing
    assert set(closure) <= set(ig.MODULES), sorted(set(closure) - set(ig.MODULES))
    assert 'HighOrderIntegration.benchmark.run' not in closure      # prices.py no longer imports run.py


def test_gate_imports_everything():
    assert ig.main(['--torch-optional']) == 0


def test_gate_fails_on_missing_module(tmp_path):
    shutil.copytree(os.path.join(T, 'HighOrderIntegration'), tmp_path / 'HighOrderIntegration',
                    ignore=shutil.ignore_patterns('__pycache__'))
    os.remove(tmp_path / 'HighOrderIntegration' / 'benchmark' / 'refcache.py')
    r = subprocess.run([sys.executable, '-m', 'HighOrderIntegration.benchmark.import_gate', '--torch-optional'],
                       cwd=str(tmp_path), capture_output=True, text=True)
    assert r.returncode == 2, r.stdout + r.stderr
    assert 'IMPORT GATE FAILED' in r.stderr and 'refcache' in r.stderr


# ------------------------------------------------------------------ syntax pass (22 Oct) ---------------------------------------
# the pre-fix line 334 of benchmark/recost_old_bigM.py (b5777177; fixed by 8191f4fc): valid 3.12, SyntaxError on mseas 3.11.5
PREFIX_334 = (
    "def stage0(log, ml, fails, before):\n"
    "    print(f'== stage 0 done: {len(log)} tables ({\", \".join(f\"{a} {sum(1 for e in log if e[\"action\"] == a)}\" "
    "for a in (\"kept\", \"copy\", \"measure\"))}), '\n"
    "          f'{len(ml)} nn/feat appends ({len(fails)} failed, non-fatal); shared dir unchanged ({len(before)} files checked)', "
    "flush=True)\n"
    "    return 0\n")
FIXED_334 = PREFIX_334.replace('f\"{a} {sum(1 for e in log if e[\"action\"] == a)}\"',
                               'a + \" \" + str(sum(1 for e in log if e[\"action\"] == a))')


def _errs(tmp_path, name, src, target=(3, 11)):
    p = tmp_path / name
    p.write_text(src, encoding='utf-8', newline='\n')
    return ig.syntax_errors(files=[str(p)], target=target)[0]


def test_prefix_recost_line_fails_under_target_311(tmp_path):
    assert 'e["action"]' in PREFIX_334 and FIXED_334 != PREFIX_334
    errs = _errs(tmp_path, 'prefix_recost.py', PREFIX_334)
    assert errs and all(ln == 2 for _, ln, _ in errs), errs          # line 2 of the excerpt = line 334 of the file
    assert _errs(tmp_path, 'fixed_recost.py', FIXED_334) == []


def test_prefix_recost_from_git_if_available(tmp_path):
    """the actual b5777177 file, when this checkout has the commit: flagged at line 334 only."""
    root = os.path.abspath(os.path.join(T, '..', '..'))
    rel = 'HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/benchmark/recost_old_bigM.py'
    try:
        r = subprocess.run(['git', 'show', f'b5777177:{rel}'], cwd=root, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return
    if r.returncode:
        return   # not this repo (mseas bundle): the inline excerpt test above covers it
    errs = _errs(tmp_path, 'recost_old_bigM_b5777177.py', r.stdout)
    assert [ln for _, ln, _ in errs] == [334], errs


def test_pep701_scanner_cases():
    if not hasattr(ig.tokenize, 'FSTRING_START'):
        return   # python < 3.12: compile() is the exact check, the scanner is inert
    ok = ['f"{x[\'a\']}"', 'f\'{"a"}\'', 'f"""{"a"}"""', 'f"{x:>{w}} {{lit}} \\n"', 'f"{x!r:{w}.{p}f}"',
          'f"{ {1: 2}[1] }"', 'f\'{f"{x}"}\'', "f'{x}' \"#\"  # comment"]
    bad = ['f"{"a"}"', 'f"{f"{x}"}"', 'f"{"\\n".join(y)}"', 'f\'{"\\n".join(y)}\'', 'f\'{"#"}\'',
           "f'{x # c\n}'", 'f"""{"""a"""}"""']
    for s in ok:
        assert ig.pep701_findings(f'y = {s}\n') == [], s
    for s in bad:
        assert ig.pep701_findings(f'y = {s}\n'), s


def test_target_none_is_interpreter_only(tmp_path):
    errs = _errs(tmp_path, 'p.py', PREFIX_334, target=None)
    assert bool(errs) == (sys.version_info < (3, 12)), errs


def test_pep695_rejected_under_target_311(tmp_path):
    if sys.version_info < (3, 12):
        return
    assert _errs(tmp_path, 't.py', 'type X = int\n')
    assert _errs(tmp_path, 'g.py', 'def f[T](x): return x\n')


def test_current_tree_passes_syntax_target_311():
    errs, n = ig.syntax_errors(target=(3, 11))
    assert n > 50 and not errs, errs                      # repo ~175 files, the mseas bundle ~95
    files = ig.py_files()
    assert not any('__pycache__' in f for f in files)
    assert any(os.sep + 'tests' + os.sep in f for f in files)
    assert ig.main(['--syntax-only', '--target', '3.11']) == 0


def _copy_tree(tmp_path):
    shutil.copytree(os.path.join(T, 'HighOrderIntegration'), tmp_path / 'HighOrderIntegration',
                    ignore=shutil.ignore_patterns('__pycache__'))


def test_gate_catches_syntax_error_outside_modules(tmp_path):
    _copy_tree(tmp_path)
    bad = tmp_path / 'HighOrderIntegration' / 'ml' / 'zz_synthetic_broken.py'    # in no import closure
    bad.write_text('x = 1\n\ndef f(:\n    pass\n', encoding='utf-8', newline='\n')
    assert 'HighOrderIntegration.ml.zz_synthetic_broken' not in ig.MODULES
    for mod in ('import_gate', 'vis_import_gate'):
        r = subprocess.run([sys.executable, '-m', f'HighOrderIntegration.benchmark.{mod}', '--torch-optional'],
                           cwd=str(tmp_path), capture_output=True, text=True)
        assert r.returncode == 2, r.stdout + r.stderr
        assert 'FAILED (syntax)' in r.stderr and 'zz_synthetic_broken.py:3:' in r.stderr, r.stderr
        assert not list(tmp_path.rglob('__pycache__/zz_synthetic_broken*')), 'no .pyc may be written'


def test_gate_target_311_catches_prefix_line_in_tree(tmp_path):
    _copy_tree(tmp_path)
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts' / 'prefix_recost.py').write_text(PREFIX_334, encoding='utf-8', newline='\n')
    env = dict(os.environ, HOI_PY_TARGET='3.11')
    r = subprocess.run([sys.executable, '-m', 'HighOrderIntegration.benchmark.import_gate', '--syntax-only'],
                       cwd=str(tmp_path), capture_output=True, text=True, env=env)
    assert r.returncode == 2, r.stdout + r.stderr
    assert os.path.join('scripts', 'prefix_recost.py') + ':2:' in r.stderr, r.stderr


def test_parse_spec_identical_to_run():
    pytest.importorskip('HighOrderIntegration.benchmark.run')    # the deployed cost bundle ships no benchmark/run.py
    from HighOrderIntegration.benchmark import prices, run
    for spec in ('F1:M=64', 'F1:M=64,S=50,kappa0=1', 'F3:M=64,case=steep,kappa0=0.2', 'F5:M=64,S=5'):
        a, b = prices._parse_spec(spec), run.parse_spec(spec)
        assert type(a) is type(b) and vars(a).keys() == vars(b).keys(), spec
        for k in vars(a):
            va, vb = getattr(a, k), getattr(b, k)
            if hasattr(va, 'shape'):
                import numpy as np
                assert np.array_equal(np.asarray(va), np.asarray(vb)), (spec, k)
            elif isinstance(va, (int, float, str, bool, type(None))):
                assert va == vb, (spec, k)
