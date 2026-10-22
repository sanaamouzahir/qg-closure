"""cost lane fix (job 1903655, 21 Oct): append mode of the shared price tables (benchmark/prices.py append_missing / CLI
--append). Running jobs read the tables, so keys are only ADDED: the old csv bytes must stay verbatim (CRLF or LF terminator
kept), old prices unchanged, no duplicates, json gains an 'appended' entry with old / new sha256 and the inherited protocol;
a second append is a no-op; a missing table / json, or a json without state / h, refuses loudly. Tiny synthetic tables."""
import csv, hashlib, json, os, re, subprocess, sys, time
import pytest
from HighOrderIntegration.benchmark import prices
from HighOrderIntegration.benchmark.ledger import load_prices

FAST = dict(n_warm=0, n_trials=1, min_batch_s=1e-5)
GM_MAX = 4
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))          # bundle root (PYTHONPATH for the CLI)

def _sha(b): return hashlib.sha256(b).hexdigest()

def _paths(root, fam, M):
    return (os.path.join(root, 'csv', f'prices_{fam}_M{M}.csv'), os.path.join(root, 'json', f'prices_{fam}_M{M}.json'))

def _old_style(fam, n, rows):
    """the keys a pre-fix table lacked: the augmented Woodbury s = S + 1 (largest s per bw), the dense augmented n + 1"""
    drop = set()
    for pre in ('wood_setup', 'wood_apply'):
        by_bw = {}
        for k in rows:
            m = re.match(rf'{pre}\[bw=(\d+),s=(\d+),[rc]\]$', k)
            if m: by_bw.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
        for bw, ss in by_bw.items():
            if len(ss) > 1: drop |= {f'{pre}[bw={bw},s={max(ss)},{rc}]' for rc in 'rc'}
    if fam == 'F5': drop |= {f'{pre}[n={n + 1},{rc}]' for pre in ('dense_lu', 'dense_solve') for rc in 'rc'}
    return drop

def _make_old_table(root, fam, M, eol):
    """an OLD-style table: gmres_small 1..GM_MAX only (gmres_m_cap=0) and no augmented keys; written by write_table (CRLF,
    csv default) and, for eol='\\n', rewritten with LF terminators. Returns (old bytes, the dropped keys, provenance)"""
    rows, prov = prices.measure_prices(fam, M, root, state='u0', gmres_m_max=GM_MAX, gmres_m_cap=0, protocol=FAST, write=False)
    assert not any(k.startswith('gmres_small[m=') and int(k[14:-1]) > GM_MAX for k in rows)
    drop = _old_style(fam, int(prov['n']), rows); assert drop <= set(rows) and drop, (fam, sorted(drop))
    old_rows = {k: r for k, r in rows.items() if k not in drop}
    csvp, jsp = prices.write_table(old_rows, prov, fam, M, root)
    with open(csvp, 'rb') as fh: b = fh.read()
    assert b.count(b'\r\n') == b.count(b'\n') == len(old_rows) + 1          # write_table writes CRLF (csv default terminator)
    if eol == '\n':
        b = b.replace(b'\r\n', b'\n')
        with open(csvp, 'wb') as fh: fh.write(b)
    return b, drop, prov

@pytest.mark.parametrize('fam,M', [('F1', 16), ('F5', 12)])
@pytest.mark.parametrize('eol', ['\r\n', '\n'])
def test_append_missing(tmp_path, fam, M, eol):
    root = str(tmp_path); old, drop, prov = _make_old_table(root, fam, M, eol); csvp, jsp = _paths(root, fam, M)
    P0 = load_prices(fam, M, root)
    with open(jsp) as fh: J0 = json.load(fh)
    assert 'appended' not in J0
    r = prices.append_missing(fam, M, root, reason='unit test', protocol=FAST)
    with open(csvp, 'rb') as fh: new = fh.read()
    # old bytes verbatim, the same terminator for the appended rows, sha256 recorded
    assert new.startswith(old) and _sha(new[:len(old)]) == _sha(old) == r['old_sha256'] and _sha(new) == r['new_sha256']
    tail = new[len(old):]
    if eol == '\r\n': assert tail.count(b'\n') == tail.count(b'\r\n') > 0
    else: assert b'\r' not in tail and tail.count(b'\n') > 0
    # old prices unchanged, new keys appended once (load_prices refuses duplicates), the dropped classes restored
    P1 = load_prices(fam, M, root)
    assert all(P1[k] == P0[k] for k in P0) and set(P1) - set(P0) == set(r['added']) and len(P1) == len(P0) + len(r['added'])
    assert drop <= set(r['added']), sorted(drop - set(r['added']))
    n = int(prov['n']); cap = max(n, M) + 1
    gm_new = sorted(int(k[14:-1]) for k in r['added'] if k.startswith('gmres_small[m='))
    assert gm_new == list(range(GM_MAX + 1, cap + 1))
    with open(csvp, newline='') as fh: rows = {x['key']: x for x in csv.DictReader(fh)}
    for k in r['extrapolated']:
        assert rows[k]['warning'].startswith(prices.EXTRAP_TAG) and int(rows[k]['K_per_batch']) == 0 and float(rows[k]['median_s']) > 0
    assert len(r['extrapolated']) > 0
    # json: one 'appended' entry with old / new sha and the inherited protocol; the original provenance untouched
    with open(jsp) as fh: J1 = json.load(fh)
    assert J1['provenance'] == J0['provenance'] and len(J1['appended']) == 1
    e = J1['appended'][0]
    assert e['old_csv_sha256'] == _sha(old) and e['new_csv_sha256'] == _sha(new) and e['old_csv_bytes'] == len(old)
    assert e['reason'] == 'unit test' and sorted(e['keys']) == sorted(r['added']) and e['n_keys_after'] == len(P1)
    inh = e['inherited']
    assert inh['state'] == 'u0' and inh['h'] == pytest.approx(float(prov['h']), rel=0, abs=0) and inh['gmres_m_max'] == GM_MAX
    assert e['provenance']['state'] == 'u0' and e['provenance']['h'] == prov['h'] and e['provenance']['gmres_m_max'] == GM_MAX
    # a second append adds nothing and leaves the csv and json bytes identical
    with open(jsp, 'rb') as fh: jb = fh.read()
    r2 = prices.append_missing(fam, M, root, reason='again', protocol=FAST)
    assert r2['added'] == [] and r2['old_sha256'] == r2['new_sha256'] == _sha(new)
    with open(csvp, 'rb') as fh: assert fh.read() == new
    with open(jsp, 'rb') as fh: assert fh.read() == jb

def test_append_missing_table(tmp_path):
    with pytest.raises(FileNotFoundError, match='no table'):
        prices.append_missing('F1', 16, str(tmp_path), protocol=FAST)

def test_append_missing_json(tmp_path):
    root = str(tmp_path); old, _, _ = _make_old_table(root, 'F1', 16, '\r\n'); csvp, jsp = _paths(root, 'F1', 16)
    os.remove(jsp)
    with pytest.raises(FileNotFoundError, match='no json'):
        prices.append_missing('F1', 16, root, protocol=FAST)
    with open(csvp, 'rb') as fh: assert fh.read() == old                     # nothing written
    assert not os.path.exists(jsp)

@pytest.mark.parametrize('field', ['state', 'h'])
def test_append_json_without_protocol(tmp_path, field):
    root = str(tmp_path); old, _, _ = _make_old_table(root, 'F1', 16, '\r\n'); csvp, jsp = _paths(root, 'F1', 16)
    with open(jsp) as fh: doc = json.load(fh)
    del doc['provenance'][field]
    with open(jsp, 'w') as fh: json.dump(doc, fh)
    with open(jsp, 'rb') as fh: jb = fh.read()
    with pytest.raises(ValueError, match='lacks state / h'):
        prices.append_missing('F1', 16, root, protocol=FAST)
    with open(csvp, 'rb') as fh: assert fh.read() == old
    with open(jsp, 'rb') as fh: assert fh.read() == jb

def test_cli_append(tmp_path):
    """CLI --append on a tiny key set (the CLI uses the default 10 ms protocol): only the absent augmented wood_apply keys"""
    root = str(tmp_path); old, drop, _ = _make_old_table(root, 'F1', 16, '\r\n'); csvp, jsp = _paths(root, 'F1', 16)
    want = sorted(k for k in drop if k.startswith('wood_apply'))
    assert want
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''))
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, '-m', 'HighOrderIntegration.benchmark.prices', '--family', 'F1', '--M', '16', '--out', root,
                        '--append', '--keys', 'wood_apply', '--reason', 'x', '--quiet'], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=300)
    wall = time.perf_counter() - t0
    assert p.returncode == 0, p.stdout + p.stderr
    assert f'+{len(want)} keys (0 extrapolated)' in p.stdout and _sha(old) in p.stdout, p.stdout
    assert wall < 60, wall
    with open(csvp, 'rb') as fh: new = fh.read()
    assert new.startswith(old)
    P = load_prices('F1', 16, root); assert set(want) <= set(P)
    with open(csvp, newline='') as fh: added = [x['key'] for x in csv.DictReader(fh)][-len(want):]
    assert sorted(added) == want
    with open(jsp) as fh: e = json.load(fh)['appended'][-1]
    assert e['reason'] == 'x' and sorted(e['keys']) == want and e['old_csv_sha256'] == _sha(old)
