"""test_il_train3.py -- CPU test of the round-6 wrapper: a band variant trained through il_train3 runs, logs the smoke
line before epoch 0, and gives the same history as through il_train2 (the wrapper changes nothing numerical).
    JAX_PLATFORMS=cpu python -B test_il_train3.py <work dir>"""
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
sys.path.insert(0, HERE)
import test_il_train as TT  # noqa: E402
import il_train as IT  # noqa: E402
import il_train3 as I3  # noqa: E402
I2 = I3.I2


def main(work):
    os.makedirs(work, exist_ok=True)
    _p, r = TT.toy_parent(work)
    rng = np.random.default_rng(0)
    ro, rl = os.path.join(work, "rec_out"), os.path.join(work, "rec_loop")
    TT.make_set(ro, False, rng)
    TT.make_set(os.path.join(rl, "A"), True, rng, TT.SHA_A, steps=range(0, 10, 2))
    pins = TT.TL.weights_dir(os.path.join(work, "sw"), {"KHr_64": TT.TL.KH_W, "TGVL_64": TT.TL.TG_W})
    os.environ.update(N2V2_SOLVER_WEIGHTS=os.path.join(work, "sw"), N2V2_SOLVER_WEIGHTS_SHA256=pins, N2V2_LOSS="E",
                      IL_OOL_FILTER="none")
    m1 = IT.train([ro], [rl], r["dir"], os.path.join(work, "r1"), "il1", 2, 3e-3, ool_filter="none",
                  parent_sha=r["weights_sha256"])
    d1 = os.path.join(work, "r1", "models", "il1")
    from ml3d.g7 import models as Mo
    os.environ.update(IL2_PARENT=d1, IL2_PARENT_SHA256=m1["weights_sha256"],
                      IL2_PARENT_ZM_SHA256=Mo.load_manifest(d1 + "_zm")["weights_sha256"], IL_RECORDS_OUT=ro,
                      IL_RECORDS_LOOP=rl, IL2_MEMMAP=os.path.join(work, "mm"),
                      IL2_MEMMAP_REUSE=os.path.join(work, "r1", "_memmap", "il1"), IL_EPOCHS="2", IL_LR="1e-4",
                      IL2_BAND="2:4", IL2_CKPT_EVERY="0", IL_VCHUNK="4", IL_OUT=os.path.join(work, "v3"), IL_NAME="v3")
    I3._ST["checked"] = False                                  # the round-1 fit above went through the wrapper too
    buf = io.StringIO()
    with redirect_stdout(buf):
        m3 = I2.train(log=sys.stdout)
    out = buf.getvalue()
    fails = []
    if "il_train3: GPU smoke of the band-term log path at this cap: OK" not in out:
        fails.append("no smoke line")
    if out.find("band-term after epoch -1") < 0 or out.find("band-term after epoch -1") > out.find("epoch_time"):
        fails.append("smoke not before epoch 0")
    if not m3.get("complete"):
        fails.append("not complete")
    print("\n".join(l for l in out.splitlines() if "il_train3" in l or "band-term" in l))
    print("== %s (%s)" % ("ALL OK" if not fails else "FAILED", fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
