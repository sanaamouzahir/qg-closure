"""il_train3.py -- round 6 entry (16 Nov), a WRAPPER over il_train2.py (no existing file edited).
Adds one machine check (second GPU-memory incident, INCIDENT_LOG 16 Nov): before the FIRST n2v2_train.fit_overlap call of
the process, the band-term log path (il_train2.log_band) runs once on 8 fit rows at this process's allocator cap, so an
out-of-memory there fails in the first minute instead of after hours of training.  Everything else = il_train2.py.
    <py> -B il_train3.py list | prep | train        (same env as il_train2.py)"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import il_train2 as I2  # noqa: E402

_FO = I2.TR.fit_overlap
_ST = {"checked": False}


def fit_overlap_checked(net, G, Gv, epochs, *a, **kw):
    if not _ST["checked"]:
        X, Y, W = list(G.values())[0]
        log = kw.get("log", sys.stdout)
        I2.log_band(net, X, Y, W, np.arange(min(8, len(X))), I2.parse_band(I2.env("IL2_BAND", "")), 0, log)
        print("il_train3: GPU smoke of the band-term log path at this cap: OK", file=log, flush=True)
        _ST["checked"] = True
    return _FO(net, G, Gv, epochs, *a, **kw)


I2.TR.fit_overlap = fit_overlap_checked

if __name__ == "__main__":
    sys.exit(I2.main(sys.argv))
