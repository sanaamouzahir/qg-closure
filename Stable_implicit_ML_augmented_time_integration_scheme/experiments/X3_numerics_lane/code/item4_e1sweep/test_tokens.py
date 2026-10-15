"""X3 item 4 token unit test (no jax): wins_arms.split_opts accepts +e1f001 / +e1f0001 (and the existing tokens), refuses
any two E1 tokens together; X1 install_variant (imported, as the runner does, via wins_arms.x1_module) parses
e1f0p01 -> 0.01 and e1f0p001 -> 0.001 and scales s_hat by 0.1/F, on a stub E1Rule with a fake shat.
    python test_tokens.py
"""
import math
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(EXP, "E31_lock_scheme", "code", "WINS"))
import wins_arms as W  # noqa: E402


def main():
    ok = True
    for opts, exp in ((["e36", "e1f001"], (["e1f001"], ["e36"])), (["e36", "e1f0001"], (["e1f0001"], ["e36"])),
                      (["e1f0001", "fftpc"], (["fftpc", "e1f0001"], [])), (["e1f1"], (["e1f1"], []))):
        got = W.split_opts(opts)
        print("split_opts", opts, "->", got, "OK" if got == exp else "FAIL")
        ok &= got == exp
    pairs = [("e1f001", "e1f0001"), ("e1f1", "e1f001"), ("e1f03", "e1f0001"), ("e1f001", "e1f001")]
    for a, b in pairs:
        try:
            W.split_opts([a, b])
            print("split_opts accepted", a, b, "FAIL")
            ok = False
        except AssertionError as ex:
            print("refused", a, b, "OK", str(ex)[:60])
    assert W.ARMS["e1f001"] == "e1f0p01" and W.ARMS["e1f0001"] == "e1f0p001"
    x1, reverted = W.x1_module()
    print("x1_run imported; env changes reverted:", reverted)
    for tok, fac in (("e1f001", 0.01), ("e1f0001", 0.001), ("e1f03", 0.3), ("e1f1", 1.0)):
        class E1Rule:
            def shat(self):
                return 0.5, 2.0e-6
        R31 = types.SimpleNamespace(F=types.SimpleNamespace(E1Rule=E1Rule), step_setup=lambda cx, case: None)
        desc = x1.install_variant(R31, W.ARMS[tok])
        rho, sh = E1Rule().shat()
        want = 2.0e-6 * (0.1 / fac)
        good = (E1Rule._x1_scaled == fac and math.isclose(sh, want, rel_tol=1e-15) and rho == 0.5)
        print(tok, W.ARMS[tok], "fac", E1Rule._x1_scaled, "shat", sh, "want", want, desc["change"][:40],
              "OK" if good else "FAIL")
        ok &= good
    print("TOKEN TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
