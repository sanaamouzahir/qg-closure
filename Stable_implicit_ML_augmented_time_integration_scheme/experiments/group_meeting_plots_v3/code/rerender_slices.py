"""Re-render the slice videos (TG or KH) from the stored pass-1 slices in <case>/data/*.npz, without the snapshots.

    python rerender_slices.py tg|kh

Used after ORCD job 25867466 to fix the TG panel-title overlap and the TG |omega| colour limit. The limit is now the
maximum over time of the 99.5th percentile of the four slices, fixed for the whole run; the single-cell maximum made the
maps nearly black. The frame timing is the job's own (data/*_record.json durations_s). Frames are written to
<case>/frames_<video>_rerender/ (PNG only) and the mp4 replaces <case>/<video>.mp4. The job's mp4 is kept in
data/job_25867466/.
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gmv3 import style as st, panels  # noqa: E402

GM = os.path.dirname(HERE)


class Box:
    box = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)


def main(case):
    if case == "tg":
        d = os.path.join(GM, "taylor_green")
        z = np.load(os.path.join(d, "data", "tg_slices.npz"))
        rec = json.load(open(os.path.join(d, "data", "tg_record.json")))
        sl, kind, title, name = z["slices"], "wmag", "Taylor–Green vortex", "taylor_green_slices"
        notes = ["near the symmetry plane", "away from the symmetry planes", "", ""]
        hi = float(max(np.percentile(x, 99.5) for x in sl))
        lim = [0.0, hi]
    else:
        d = os.path.join(GM, "kelvin_helmholtz")
        z = np.load(os.path.join(d, "data", "kh_slices.npz"))
        rec = json.load(open(os.path.join(d, "data", "kh_record.json")))
        sl, kind, title, name = z["wz"], "wz", "Kelvin–Helmholtz shear layers", "kelvin_helmholtz_slices"
        notes = ["", "through the lower shear layer", ""]
        lim = rec["limits"]["wz"]
    T, planes = z["times"], [(str(p), float(c), n) for p, c, n in zip(z["planes"], z["coords"], notes)]
    fr = []
    out = os.path.join(d, "frames_%s_rerender" % name)
    for n in range(len(T)):
        fig = panels.compose(Box, title, kind, float(T[n]), sl[n], lim, planes)
        fr.append(st.save(fig, os.path.join(out, "frame_%04d.png" % n)))
    keep = os.path.join(d, "data", "job_25867466")
    os.makedirs(keep, exist_ok=True)
    mp4 = os.path.join(d, name + ".mp4")
    if os.path.exists(mp4) and not os.path.exists(os.path.join(keep, name + ".mp4")):
        shutil.move(mp4, os.path.join(keep, name + ".mp4"))
    st.assemble(fr, rec["durations_s"], mp4, os.path.join(d, "data", name + "_rerender_concat.txt"))
    json.dump(dict(limit=lim, rule="max over t of the 99.5th percentile" if case == "tg" else "job limit", frames=len(fr)),
              open(os.path.join(d, "data", name + "_rerender.json"), "w"), indent=1)
    print("wrote", mp4, "limit", lim)


if __name__ == "__main__":
    main(sys.argv[1])
