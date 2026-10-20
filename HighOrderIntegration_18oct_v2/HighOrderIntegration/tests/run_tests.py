"""tests/run_tests.py — runs the test suite with pytest when it is installed, else with a minimal built-in runner
(supports pytest.mark.parametrize). Usage: python tests/run_tests.py [-k substring]"""
import sys, os, importlib, types, traceback, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
try:
    import pytest; sys.exit(pytest.main(['-q', HERE] + sys.argv[1:]))
except ImportError: pass
shim = types.ModuleType('pytest')
class _Mark:
    def parametrize(self, names, values, ids=None):
        def deco(fn): fn._params = (names.split(','), values, ids); return fn
        return deco
shim.mark = _Mark(); sys.modules['pytest'] = shim
sel = sys.argv[sys.argv.index('-k') + 1] if '-k' in sys.argv else ''
passed = failed = 0; t0 = time.time()
for fn in sorted(os.listdir(HERE)):
    if not (fn.startswith('test_') and fn.endswith('.py')): continue
    mod = importlib.import_module(fn[:-3])
    for name in dir(mod):
        f = getattr(mod, name)
        if not (callable(f) and name.startswith('test_')): continue
        cases = [((), name)]
        if hasattr(f, '_params'):
            names, values, ids = f._params
            cases = [((v if isinstance(v, tuple) else (v,)), f"{name}[{ids[i] if ids else i}]") for i, v in enumerate(values)]
        for args, label in cases:
            if sel and sel not in label and sel not in fn: continue
            try: f(*args); passed += 1; print(f'  ok   {fn}::{label}')
            except Exception: failed += 1; print(f'  FAIL {fn}::{label}\n' + traceback.format_exc())
print(f'{passed} passed, {failed} failed ({time.time() - t0:.0f}s)'); sys.exit(1 if failed else 0)
