"""hang guard of the cost lane's stage 0 (job 1903677, 22 Oct: the price child sat in uninterruptible FS sleep after
gmres_small[m=1000], no output, the parent waiting forever). Child level: prices.KeyWatchdog exits 75 with a TIMEOUT line naming
the stuck key (a hanging net / featureset). Parent level: group.run_watched kills a silent child (rc 124) and names the last
started heartbeat key; measure_prices_stage0's SystemExit names it. Heartbeat completeness of measure_prices. price_arm_nets
writes append-only and refuses when the table / json changed under it. Tiny synthetic problems only (F1, M = 16)."""
import csv, hashlib, io, json, os, subprocess, sys, time, types
import numpy as np, pytest
from HighOrderIntegration.benchmark import prices, group as G, ledger as LG
from HighOrderIntegration.integrators import registry

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))          # bundle root (PYTHONPATH for the children)
FAST = dict(n_warm=1, n_trials=3, min_batch_s=2e-4)
PFX = 'prices F1 M=16: '

def _sha(b): return hashlib.sha256(b).hexdigest()

def _env(**kw):
    e = dict(os.environ); pp = e.get('PYTHONPATH', '')
    e['PYTHONPATH'] = ROOT + (os.pathsep + pp if pp else ''); e['HOI_GIT_HASH'] = 'test'; e.update(kw); return e

# ---------------------------------------------------------------- child level: per-key timeout -> rc 75 -----------------------
CHILD = r'''
import sys, time
from HighOrderIntegration.benchmark import prices
prices.fs_provenance()                    # warm the cached provenance + imports: the 2 s limit is for the hanging key, not imports
from HighOrderIntegration import equations
import scipy.linalg
FAST = dict(n_warm=1, n_trials=3, min_batch_s=2e-4)
kind, out = sys.argv[1], sys.argv[2]
if kind == 'nn':
    prices.measure_prices('F1', 16, out, keys=['f', 'nn'], state='u0', gmres_m_max=0, gmres_m_cap=0, protocol=FAST,
                          nets={'hang': (lambda x: time.sleep(3600), None)})
else:
    prices.measure_prices('F1', 16, out, keys=['f', 'feat'], state='u0', gmres_m_max=0, gmres_m_cap=0, protocol=FAST,
                          featuresets={'hang': (lambda: time.sleep(3600), (), {})})
print('NOT REACHED', flush=True)
'''

@pytest.mark.parametrize('kind,key', [('nn', 'nn[hang]'), ('feat', 'feat[hang]')])
def test_child_key_timeout_exit75(tmp_path, kind, key):
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, '-c', CHILD, kind, str(tmp_path)], env=_env(HOI_PRICE_KEY_TIMEOUT_S='2'), cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    out = p.stdout + p.stderr
    assert p.returncode == prices.EXIT_KEY_TIMEOUT == 75, out
    assert time.monotonic() - t0 < 60
    assert f'{PFX}f ... done in' in p.stdout, out
    assert f'{PFX}{key} ...' in p.stdout, out
    line = f'{PFX}TIMEOUT {key} after '
    assert line in p.stdout and line in p.stderr and '(limit 2s): exit 75' in p.stdout, out     # fd 1 AND fd 2
    assert 'NOT REACHED' not in out and not (tmp_path / 'csv').exists()

def test_watchdog_disabled_and_env():
    assert prices.key_timeout_s({}) == prices.KEY_TIMEOUT_S == 900.0
    assert prices.key_timeout_s({prices.KEY_TIMEOUT_ENV: '12.5'}) == 12.5
    fired = []
    wd = prices.KeyWatchdog('F1', 16, timeout_s=0, exit_fn=fired.append)            # <= 0: disabled, no thread
    with wd.key('x'): time.sleep(0.3)
    assert wd._thread is None and not fired
    wd = prices.KeyWatchdog('F1', 16, timeout_s=0.3, exit_fn=fired.append)          # in-process: exit_fn instead of os._exit
    with wd.key('slow'): time.sleep(1.5)
    assert fired == [75]

# ---------------------------------------------------------------- parent level: silence watchdog -> rc 124 --------------------
HANG = ("import sys, time, threading\n"
        "tick = sys.argv[1]\n"
        "def t():\n"
        "    while True:\n"
        "        with open(tick, 'a') as fh: fh.write('x')\n"
        "        time.sleep(0.1)\n"
        "threading.Thread(target=t, daemon=True).start()\n"
        "print('prices F1 M=16: f ...', flush=True)\n"
        "print('prices F1 M=16: f ... done in 0.001s  median 1.000e-06 s  K=8', flush=True)\n"
        "print('prices F1 M=16: gmres_small[m=3] ...', flush=True)\n"
        "time.sleep(600)\n")

def _dead(tick):
    time.sleep(0.5); n0 = os.path.getsize(tick); time.sleep(1.0); return os.path.getsize(tick) == n0

def test_run_watched_kills_silent_child(tmp_path, capsys):
    tick = str(tmp_path / 'tick'); t0 = time.monotonic()
    rc, key = G.run_watched([sys.executable, '-c', HANG, tick], env=None, silence_s=2, label='F1 M=16')
    assert rc == G.RC_WATCHDOG == 124 and key == 'gmres_small[m=3]' and time.monotonic() - t0 < 30
    txt = capsys.readouterr().out
    assert 'prices F1 M=16: gmres_small[m=3] ...' in txt                             # child lines forwarded
    assert 'stage 0 (prices): WATCHDOG F1 M=16: no output for' in txt and 'stuck key: gmres_small[m=3]; child killed' in txt
    assert _dead(tick), 'child still running after the watchdog'

def test_run_watched_passes_rc_and_reports_75(tmp_path, capsys):
    rc, key = G.run_watched([sys.executable, '-c', "print('prices F1 M=16: f ...'); print('prices F1 M=16: f ... done in 0.1s')"],
                            silence_s=30, label='x')
    assert rc == 0 and key is None
    rc, key = G.run_watched([sys.executable, '-c', CHILD, 'feat', str(tmp_path)], env=_env(HOI_PRICE_KEY_TIMEOUT_S='2'),
                            silence_s=30, label='F1 M=16')
    txt = capsys.readouterr().out
    assert rc == 75 and key == 'feat[hang]', txt
    assert 'stage 0 (prices): F1 M=16: per-key timeout in the child (rc 75); stuck key: feat[hang]' in txt

def test_stage0_names_stuck_key(tmp_path, monkeypatch):
    tick = str(tmp_path / 'tick'); pd = str(tmp_path / 'p')
    runner = lambda a, e: G.run_watched([sys.executable, '-c', HANG, tick], e, silence_s=2, label='F1 M=16')
    with pytest.raises(SystemExit, match=r'rc 124.*stuck key: gmres_small\[m=3\]'):
        G.measure_prices_stage0([('F1', 16)], pd, runner=runner, echo=lambda *a, **k: None)
    assert _dead(tick)
    # the DEFAULT runner (run_watched, silence limit from HOI_PRICE_SILENCE_S in the child env)
    real = G.run_watched; seen = {}
    def fake(argv, env=None, silence_s=None, label=''):
        seen.update(argv=argv, silence=G.price_silence_s(env), label=label)
        return real([sys.executable, '-c', HANG, tick + '2'], env, silence_s=silence_s, label=label)
    monkeypatch.setattr(G, 'run_watched', fake); monkeypatch.setenv('HOI_PRICE_SILENCE_S', '2')
    with pytest.raises(SystemExit, match=r'F1 M=16 failed \(rc 124\); stuck key: gmres_small\[m=3\]'):
        G.measure_prices_stage0([('F1', 16)], pd, echo=lambda *a, **k: None)
    assert seen['silence'] == 2.0 and seen['label'] == 'F1 M=16' and 'HighOrderIntegration.benchmark.prices' in seen['argv']
    assert _dead(tick + '2')
    monkeypatch.delenv('HOI_PRICE_SILENCE_S')
    assert G.price_silence_s({}) == prices.KEY_TIMEOUT_S + 300 and G.price_silence_s({prices.KEY_TIMEOUT_ENV: '60'}) == 360.0

# ---------------------------------------------------------------- heartbeat completeness -------------------------------------
def test_heartbeat_every_key(tmp_path, capsys):
    rows, prov = prices.measure_prices('F1', 16, str(tmp_path), state='u0', expm_m_max=4, kmax_set=(1, 2), gmres_m_max=4, protocol=FAST)
    lines = capsys.readouterr().out.splitlines()
    starts = {l[len(PFX):-4] for l in lines if l.startswith(PFX) and l.endswith(' ...')}
    dones = {l[len(PFX):].split(' ... done in ')[0] for l in lines if l.startswith(PFX) and ' ... done in ' in l}
    for ph in ('provenance', 'build_problem', 'realistic_state', 'si_hessenberg', 'write_table'):
        assert ph in starts and ph in dones, ph
    fit = [k for k, r in rows.items() if str(r['warning']).startswith(prices.EXTRAP_TAG)]
    assert fit and any(l.startswith(f'{PFX}gmres_small[m=5..17] fit-priced: {len(fit)} extrapolated rows') for l in lines), lines[-5:]
    for k in rows:
        if k in fit: continue
        assert k in starts and k in dones, k
    for l in lines:                                                                  # key done lines carry median + K
        if ' ... done in ' in l and l[len(PFX):].split(' ... ')[0] in rows: assert '  median ' in l and '  K=' in l, l
    assert prov['git_hash'] and 'torch' in prov and 'scipy' in prov

# ---------------------------------------------------------------- price_arm_nets: append-only + race refusal ------------------
class _ToyNet:
    name = 'toynet'
    def forward(self, x): return 2.0 * x

def toyfeat(u): return np.asarray(u) * 1.5 + 1.0

class _FakeArm:
    def __init__(self, p, backend=None, **kw): self.c = types.SimpleNamespace(led=LG.Ledger()); self.net = _ToyNet()
    def _nn(self, net, x): return net.forward(x)
    def _feat(self, fn, *a, **kw): return fn(*a, **kw)
    def advance(self, u0, dt, T, start=None): return self._nn(self.net, self._feat(toyfeat, np.asarray(u0)))

def _base(tmp_path, eol):
    prices.measure_prices('F1', 16, str(tmp_path), keys=['f'], state='u0', gmres_m_max=0, gmres_m_cap=0, protocol=FAST)
    tab = os.path.join(str(tmp_path), 'csv', 'prices_F1_M16.csv')
    if eol == '\n':
        with open(tab, 'rb') as fh: b = fh.read()
        with open(tab, 'wb') as fh: fh.write(b.replace(b'\r\n', b'\n'))
    return tab, os.path.join(str(tmp_path), 'json', 'prices_F1_M16.json')

@pytest.mark.parametrize('eol', ['\r\n', '\n'])
def test_price_arm_nets_append_only(tmp_path, monkeypatch, capsys, eol):
    monkeypatch.setitem(registry.REGISTRY, 'FAKE-ML', _FakeArm)
    tab, jp = _base(tmp_path, eol)
    with open(tab, 'rb') as fh: old = fh.read()
    keys = G.price_arm_nets('FAKE-ML', prices.build_problem('F1', 16), tab, protocol=FAST)
    assert keys == ['feat[toyfeat]', 'nn[toynet]']
    with open(tab, 'rb') as fh: new = fh.read()
    assert new.startswith(old) and _sha(new[:len(old)]) == _sha(old)
    tail = new[len(old):]
    if eol == '\r\n': assert tail.count(b'\n') == tail.count(b'\r\n') == 2
    else: assert b'\r' not in tail and tail.count(b'\n') == 2
    P = LG.load_prices('F1', 16, str(tmp_path)); assert set(keys) <= set(P) and 'f' in P
    with open(jp) as fh: J = json.load(fh)
    assert J['arm_nets'][-1]['keys'] == keys and 'provenance' in J
    txt = capsys.readouterr().out
    for lab in ('arm FAKE-ML registry build', 'arm FAKE-ML capture advance 8 steps', 'nn[toynet]', 'feat[toyfeat]', 'write_table'):
        assert f'{PFX}{lab} ...' in txt and f'{PFX}{lab} ... done in ' in txt, lab
    assert G.price_arm_nets('FAKE-ML', prices.build_problem('F1', 16), tab, protocol=FAST) == []          # idempotent
    with open(tab, 'rb') as fh: assert fh.read() == new

@pytest.mark.parametrize('which', ['csv', 'json'])
def test_price_arm_nets_refuses_changed_table(tmp_path, monkeypatch, which):
    monkeypatch.setitem(registry.REGISTRY, 'FAKE-ML', _FakeArm)
    tab, jp = _base(tmp_path, '\r\n'); target = tab if which == 'csv' else jp
    real = prices.time_call; hit = []; extra = b' ' if which == 'json' else b'f2,1e-6,1e-6,1e-6,1e-6,1e-6,1,1,1,n,\r\n'
    def tc(fn, **kw):                                # another writer touches the table while the arm is being timed
        if not hit:
            hit.append(1)
            with open(target, 'ab') as fh: fh.write(extra)
        return real(fn, **kw)
    monkeypatch.setattr(prices, 'time_call', tc)
    with open(target, 'rb') as fh: before = fh.read()
    other = jp if which == 'csv' else tab
    with open(other, 'rb') as fh: other_before = fh.read()
    with pytest.raises(RuntimeError, match='changed during the measurement'):
        G.price_arm_nets('FAKE-ML', prices.build_problem('F1', 16), tab, protocol=FAST)
    assert hit
    with open(target, 'rb') as fh: assert fh.read() == before + extra               # the other writer's bytes, untouched
    with open(other, 'rb') as fh: assert fh.read() == other_before                   # nothing written
