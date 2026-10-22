"""shared test helpers of ml3d/tests: paths, the 1-D reference package (read-only), the jax guard, a tiny runner.
No __pycache__ is written (the 1-D reference lives in the main working tree)."""
import importlib.util
import os
import sys
import tempfile
import traceback

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)
HOI_DEFAULT = r'C:\Users\mouza\Downloads\qg-closure\HighOrderIntegration_18oct_v2\HighOrderIntegration\HighOrderIntegration'


class Skip(Exception):
    pass


def skip(msg):
    """pytest.skip under pytest, else the runner's Skip"""
    if 'pytest' in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def has_jax():
    return importlib.util.find_spec('jax') is not None and importlib.util.find_spec('flax') is not None


def need_jax():
    if not has_jax():
        skip('jax / flax not installed (runs in the ORCD GPU job)')
    import jax
    jax.config.update('jax_enable_x64', True)


def hoi_root():
    """the 1-D package directory (env HOI_ROOT, else the laptop default); Skip when absent"""
    r = os.environ.get('HOI_ROOT', HOI_DEFAULT)
    if not os.path.isdir(r):
        skip('1-D reference package not found (set HOI_ROOT): %s' % r)
    return r


def hoi(modname):
    """import HighOrderIntegration.<modname> from the 1-D tree (read-only, no bytecode)"""
    r = hoi_root()
    parent = os.path.dirname(r)
    if parent not in sys.path:
        sys.path.append(parent)
    return importlib.import_module('HighOrderIntegration.' + modname)


def tmpdir():
    base = os.environ.get('ML3D_TEST_TMP') or None
    return tempfile.mkdtemp(prefix='ml3d_t_', dir=base)


def run(mod):
    """run every test_* of a module: PASS / SKIP / FAIL lines; exit code 1 on any FAIL"""
    names = sorted(k for k in vars(mod) if k.startswith('test_') and callable(getattr(mod, k)))
    bad = 0
    for k in names:
        try:
            getattr(mod, k)()
            print('PASS', k, flush=True)
        except Skip as ex:
            print('SKIP', k, '-', ex, flush=True)
        except Exception:                                # noqa: BLE001
            bad += 1
            print('FAIL', k, flush=True)
            traceback.print_exc()
    print('%s: %d tests, %d failed' % (mod.__name__, len(names), bad), flush=True)
    return 1 if bad else 0
