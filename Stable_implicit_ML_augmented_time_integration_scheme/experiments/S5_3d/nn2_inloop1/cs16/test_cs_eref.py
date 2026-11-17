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
    def __init__(self, kind="fallback"):
        self.v3cnt, self.floor_knobs, self._sub_kind = {}, {"piece_theta": 0.1}, kind
        self._fb = {"e_ref": 1e-6, "dt_ref": 0.02}
        self.seen = []

    def _v3_decide(self, it, nd, nu, q, floor, e_ref=None):
        return (None, None)

    def _f3_decide(self, it, nds, nu, qs, floor, nd_d, ninfo, ent):
        return self._v3_decide(it, nds, nu, qs, floor, None) if not (ninfo or {}).get("net_on") else (None, None)

    def _piece_v3(self, u0, t0, h, u, nu, G, setup, plog, pl0, pt0):
        self.seen.append((self._v3_decide(2, 1e-15, 1.0, 0.5, 3e-10), self._f3_decide(2, 1e-15, 1.0, 0.5, 3e-10, 0,
                                                                                         {"net_on": True}, {})))
        return u


def test_install():
    s = E.install(Fake())
    s._piece_v3(0, 0, 0.01, "u", 1, None, None, False, None, None)
    assert s.seen[-1] == (("stop", "theta"), ("stop", "theta"))
    assert s.v3cnt["cs_piece_theta"] == 2 and s.v3cnt["cs_eref_some"] == 1 and s.v3cnt["cs_eref_none"] == 0
    assert s._v3_decide(2, 1e-15, 1.0, 0.5, 3e-10) == (None, None)                   # outside a piece: unchanged
    r = E.install(Fake(kind="ramp"))
    r._piece_v3(0, 0, 0.01, "u", 1, None, None, False, None, None)
    assert r.seen[-1] == ((None, None), (None, None)) and r.v3cnt["cs_eref_pieces"] == 0      # start ramp unchanged
    n = Fake()
    n._fb = {"e_ref": None, "dt_ref": None, "e_ref_src": "none"}
    E.install(n)._piece_v3(0, 0, 0.01, "u", 1, None, None, False, None, None)
    assert n.seen[-1] == ((None, None), (None, None)) and n.v3cnt["cs_eref_none"] == 1      # no e_ref: floor only


if __name__ == "__main__":
    test_pure()
    print("ok test_pure")
    test_install()
    print("ok test_install")
    print("2 tests passed")
