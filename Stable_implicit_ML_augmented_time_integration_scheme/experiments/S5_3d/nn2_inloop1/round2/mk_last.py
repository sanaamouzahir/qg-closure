"""mk_last.py -- round 4 fix (15 Nov): a model dir from the LAST-epoch weights of a finished il_train2 fit, beside the
selected (best-epoch) one.  Why: with IL2_BAND the base selection loss rises as the band term trains, so the selection
picked epoch 0-1 for the band variants; their saved nets carry almost no band training.  The fit state
(<model>/state/fit_state.pkl) holds the final params (written after the last epoch, done=True).
    <py> -B mk_last.py --run RUN --name band8x4 [--suffix _last]
Writes RUN/train/models/<name><suffix> (+ _zm stamp) and RUN/train/<name><suffix>/DONE.json (il_train2's keys), so
il2.slurm's eval and il2_report pick it up from a variants.txt line.  Refuses if the fit is not done, the target exists,
or the state's epoch count differs from the manifest's.  Nothing existing is modified."""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
sys.path.insert(0, HERE)
import il_train as IT  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--suffix", default="_last")
    a = ap.parse_args(argv)
    from ml3d.g7 import train as T
    src = os.path.join(a.run, "train", "models", a.name)
    dst = src + a.suffix
    done = os.path.join(a.run, "train", a.name + a.suffix, "DONE.json")
    if os.path.exists(dst) or os.path.exists(done):
        raise SystemExit("REFUSED: %s or %s exists" % (dst, done))
    m = Mo.load_manifest(src)
    sp = os.path.join(src, "state", "fit_state.pkl")
    with open(sp, "rb") as fh:
        raw = fh.read()
    S = pickle.loads(raw)
    if not S.get("done") or int(S["next_ep"]) != int(m["epochs"]):
        raise SystemExit("REFUSED: state done %s next_ep %s, manifest epochs %s" % (S.get("done"), S["next_ep"], m["epochs"]))
    last = [tuple(h) for h in S["hist"]][-1]
    net = Mo.load_net(src)
    net.set_params(T._unflat([np.asarray(x) for x in S["P"]]))
    meta = {k: v for k, v in m.items() if k not in ("weights_sha256", "name", "framework")}
    meta.update(best_val=float(last[2]), best_epoch=int(last[0]), complete=True, date=time.strftime("%Y-%m-%d %H:%M"),
                il2_last=dict(rule="LAST-epoch weights from the fit state, not the selection best (band variants: the base "
                                   "selection loss rises with the band term, so selection picked epoch 0-1)",
                              selected_epoch=m.get("best_epoch"), selected_val=m.get("best_val"), last_epoch=int(last[0]),
                              last_val=float(last[2]), last_train=float(last[1]), state=sp,
                              state_sha256=hashlib.sha256(raw).hexdigest(), source_model=src,
                              source_weights_sha256=m["weights_sha256"]))
    Mo.save_net(dst, net, meta)
    IT.ensure_zm(dst)
    mm, mz = Mo.load_manifest(dst), Mo.load_manifest(dst + "_zm")
    os.makedirs(os.path.dirname(done), exist_ok=True)
    d = dict(model=dst, model_zm=dst + "_zm", weights_sha256=mm["weights_sha256"], weights_sha256_zm=mz["weights_sha256"],
             best_val=float(last[2]), best_epoch=int(last[0]), parent_val_epoch0=m.get("parent_val_epoch0"),
             zero_net_val=m.get("zero_net_val"), wrule=(m.get("il2") or {}).get("wrule"), select="LAST epoch",
             lr=m.get("lr"), epochs=m.get("epochs"), seed=m.get("seed"), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(done + ".tmp", "w") as fh:
        json.dump(d, fh, indent=1)
    os.replace(done + ".tmp", done)
    print("mk_last %s: epoch %d (val %.4e; selected epoch %s val %s) -> %s (sha %s, zm %s)" % (
        a.name, last[0], last[2], m.get("best_epoch"), m.get("best_val"), dst, mm["weights_sha256"][:16],
        mz["weights_sha256"][:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
