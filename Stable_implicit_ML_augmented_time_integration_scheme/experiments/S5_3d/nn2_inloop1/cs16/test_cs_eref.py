"""test_cs_eref.py -- the Eref piece stop's logic (no jax): e_piece, the order floor -> reject -> theta (k >= 2), the
install on a fake scheme (fallback pieces only, plain and net passes, counters, off = no change)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cs_eref as E  # noqa: E402


def test_pure():
    assert E.e_piece_of({"e_ref": 1e-6, "dt_ref": 0.02}, 0.01) == 1e-6 * 0.5 ** 5
    assert E.e_piece_of({"e_ref": None, "dt_ref": None}, 0.01) is None and E.e_piece_of(None, 0.1) is None
    assert abs(E.fac(0.5) - 1.0) < 1e-15 and abs(E.fac(2.0) - 49.0) < 1e-12
    assert E.theta_after(("stop", "floor"), 3, 1.0, 0.5, 1e9, 0.1) == ("stop", "floor")        # floor first
    assert E.theta_after(("reject", "rate_gt1"), 3, 1.0, 1.5, 1e9, 0.1) == ("reject", "rate_gt1")
    assert E.theta_after((None, None), 1, 1e-9, 0.5, 1.0, 0.1) == (None, None)                  # k < 2: no theta
    assert E.theta_after((None, None), 2, 1e-9, 0.5, 1.0, 0.1) == ("stop", "theta")             # 1e-9 <= 0.1
    assert E.theta_after((None, None), 2, 1.0, 0.5, 1.0, 0.1) == (None, None)
    assert E.theta_after((None, None), 2, 1e-9, 0.5, None, 0.1) == (None, None)                 # no e_ref: floor only


class Fake:
    """a scheme stand-in: decisions say 'no decision'; _piece_level returns a piece estimate when told to"""
    def __init__(self, kind="fallback"):
        self.v3cnt, self.floor_knobs, self._sub_kind = {}, {"piece_theta": 0.1}, kind
        self._fb = {"e_ref": 1e-6, "dt_ref": 0.02}                 # the capped value (fallback source)
        self._eref_acc, self._e_last, self._last_f0, self._last_Ndf0 = None, None, "f0", "Jf0"
        self.next_level = None                                     # (e, s): the estimate _piece_level will produce
        self.seen, self.levels = [], []

    def _piece_level(self, t, u, f, Jf, h_est=None):
        self.levels.append((t, f, Jf))
        if self.next_level is not None:
            self._e_last = (self.next_level[0], self.next_level[1], "piece")
            self.next_level = None

    def _v3_decide(self, it, nd, nu, q, floor, e_ref=None):
        return (None, None)

    def _f3_decide(self, it, nds, nu, qs, floor, nd_d, ninfo, ent):
        return self._v3_decide(it, nds, nu, qs, floor, None) if not (ninfo or {}).get("net_on") else (None, None)

    def _piece_v3(self, u0, t0, h, u, nu, G, setup, plog, pl0, pt0):
        self.seen.append((self._v3_decide(2, 1e-15, 1.0, 0.5, 3e-10), self._f3_decide(2, 1e-15, 1.0, 0.5, 3e-10, 0,
                                                                                         {"net_on": True}, {})))
        return u


def piece(s, t0=0.0, h=0.01):
    return s._piece_v3("u0", t0, h, "u", 1, None, None, False, None, None)


def test_sources():
    s = E.install(Fake())
    piece(s)                                                       # nothing accepted yet: the capped fallback
    assert s.cs_eref_log[-1]["src"] == "capped_fallback" and s.cs_eref_log[-1]["e_piece"] == 1e-6 * 0.5 ** 5
    assert s.levels[-1] == (0.0, "f0", "Jf0")                     # rhem3's own _piece_level call at the piece start
    s._eref_acc = (2e-6, 0.04)                                     # an accepted full step
    piece(s, 0.1)
    assert s.cs_eref_log[-1]["src"] == "last_full" and abs(s.cs_eref_log[-1]["e_piece"] - 2e-6 * 0.25 ** 5) < 1e-25
    s.next_level = (3e-9, 0.005)                                   # an accepted piece's end estimate, more recent
    piece(s, 0.2)
    assert s.cs_eref_log[-1]["src"] == "last_piece" and abs(s.cs_eref_log[-1]["e_piece"] - 3e-9 * 2.0 ** 5) < 1e-20
    piece(s, 0.21)                                                 # nothing new: still the piece estimate
    assert s.cs_eref_log[-1]["src"] == "last_piece"
    s._eref_acc = (4e-6, 0.04)                                     # a NEW accepted full step (new tuple): most recent
    piece(s, 0.3)
    assert s.cs_eref_log[-1]["src"] == "last_full"
    assert s.v3cnt["cs_src_capped_fallback"] == 1 and s.v3cnt["cs_src_last_full"] == 2 and s.v3cnt["cs_src_last_piece"] == 2
    assert s.seen[-1] == (("stop", "theta"), ("stop", "theta"))     # plain and net passes both get the theta test


def test_none_and_ramp():
    n = Fake()
    n._fb = {"e_ref": None, "dt_ref": None, "e_ref_src": "none"}
    piece(E.install(n))
    assert n.cs_eref_log[-1]["src"] == "none" and n.seen[-1] == ((None, None), (None, None))
    r = E.install(Fake(kind="ramp"))
    piece(r)
    assert r.v3cnt["cs_eref_pieces"] == 0 and r.levels == [] and r.seen[-1] == ((None, None), (None, None))
    s = E.install(Fake())
    assert s._v3_decide(2, 1e-15, 1.0, 0.5, 3e-10) == (None, None)  # outside a piece: unchanged


if __name__ == "__main__":
    test_pure()
    print("ok test_pure")
    test_sources()
    print("ok test_sources")
    test_none_and_ramp()
    print("ok test_none_and_ramp")
    print("3 tests passed")
