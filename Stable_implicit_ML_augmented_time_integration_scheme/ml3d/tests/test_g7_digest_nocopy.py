"""ml3d.g7.train._digest without the tobytes() copy (Job 2P OOM, 30 Oct; DIAG_20261030_2P_OOM.md): (1) the digest equals
the old tobytes() digest bit for bit (fit_state.pkl cfgs written under the old code still resume); (2) hashing a group
allocates no copy of it (tracemalloc peak << the array size).  numpy only (laptop).

  python -B ml3d/tests/test_g7_digest_nocopy.py"""
import hashlib
import os
import sys
import tracemalloc

import numpy as np

SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if SI not in sys.path:
    sys.path.insert(0, SI)
from ml3d.g7 import train as T  # noqa: E402


def _digest_old(G, Gv):
    """the deployed (3f9ffb32) _digest, verbatim"""
    h = hashlib.sha256()
    for D in (G, Gv):
        for n, (a, b, w) in D.items():
            for x in (a, b, w):
                h.update(repr((np.shape(x), str(np.asarray(x).dtype))).encode())
                h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def _groups_like(rng, n_rec, n, cin=23, cout=5):
    A = rng.standard_normal((n_rec, cin, n, n, n)).astype(np.float32)
    B = rng.standard_normal((n_rec, cout, n, n, n)).astype(np.float32)
    return {n: (A, B, rng.random(n_rec).astype(np.float32))}


def test_digest_identical_to_tobytes():
    rng = np.random.default_rng(0)
    G = _groups_like(rng, 7, 8)
    G.update(_groups_like(rng, 3, 4))                    # two grid groups, insertion order kept
    Gv = _groups_like(rng, 4, 8)
    assert T._digest(G, Gv) == _digest_old(G, Gv)
    # what _groups really builds (consume=True and False) hashes the same under both
    X = [rng.standard_normal((23, 4, 4, 4)).astype(np.float32) for _ in range(5)]
    Y = [rng.standard_normal((5, 4, 4, 4)).astype(np.float32) for _ in range(5)]
    W = rng.random(5)
    Ga = T._groups(list(X), list(Y), W)
    Gb = T._groups(list(X), list(Y), W, consume=True)
    assert T._digest(Ga, Gv) == _digest_old(Ga, Gv) == T._digest(Gb, Gv)
    # edge cases: empty group, float64, a non-contiguous view, a 0-d weight array
    E = {2: (np.zeros((0, 23, 2, 2, 2), np.float32), np.zeros((0, 5, 2, 2, 2), np.float32), np.zeros(0, np.float32))}
    assert T._digest(E, Gv) == _digest_old(E, Gv)
    A64 = rng.standard_normal((3, 2, 4, 4, 4))
    nc = {4: (A64[:, ::-1], A64[:, :1].astype(np.float32), np.float32(1.0))}
    assert T._digest(nc, E) == _digest_old(nc, E)
    # sensitivity: one flipped value changes the digest
    G2 = {k: (v[0].copy(), v[1], v[2]) for k, v in G.items()}
    G2[8][0][3, 1, 2, 2, 2] += 1.0
    assert T._digest(G2, Gv) != T._digest(G, Gv)


def test_digest_allocates_no_copy():
    rng = np.random.default_rng(1)
    G = _groups_like(rng, 16, 32)                        # A = 16 x 23 x 32^3 float32 = 48 MiB
    nbytes = G[32][0].nbytes
    tracemalloc.start()
    T._digest(G, {})
    _, peak_new = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tracemalloc.start()
    _digest_old(G, {})
    _, peak_old = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_old >= nbytes, (peak_old, nbytes)        # the old code copies the whole group
    assert peak_new < nbytes / 50, (peak_new, nbytes)    # the new one copies nothing of size
    print('  digest peak alloc: old %.1f MiB, new %.3f MiB (group %.1f MiB)' % (peak_old / 2**20, peak_new / 2**20,
                                                                              nbytes / 2**20))


if __name__ == '__main__':
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
            print('ok', k)
