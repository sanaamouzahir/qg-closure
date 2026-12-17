"""laptop machinery test of hm_kh2d_state on the pure-jax 3-D toy problem (6^3): uninterrupted vs capture/dump ->
fresh integrator in a NEW process -> restore -> continue.  Bitwise states, step rows, ledger, cnt, lock counts, logs."""
import json
import os
import pickle
import subprocess
import sys

import numpy as np

K = sys.argv[1]                      # lab folder with hm_kh2d_run.py / hm_kh2d_state.py
sys.path.insert(0, K)
import jax                            # noqa: E402
jax.config.update("jax_enable_x64", True)
from herm_hermes.cases.threed import _native as N            # noqa: E402
from herm_hermes.core.hooks import LockGate                  # noqa: E402
from herm_hermes.schemes.herm.jax_nd.herm import HERMND      # noqa: E402
from herm_hermes.schemes.herm.jax_nd.hermes_hook import make_hermes  # noqa: E402
from herm_hermes.schemes.herm.jax_nd import lock as HL       # noqa: E402
from herm_hermes.core import judge_rules as JR               # noqa: E402
from herm_hermes.schemes.herm.jax_nd import hermes_judge as HJ  # noqa: E402
import hm_kh2d_run as R                                       # noqa: E402
import hm_kh2d_state as ST                                    # noqa: E402

SHAPE, DT = (6, 6, 6), 0.1
N_ALL, N_STOP = int(os.environ.get("NALL", 14)), int(os.environ.get("NSTOP", 6))


class Scale:
    key = "n2"

    def __init__(self, a):
        self.a = a

    def __call__(self, d, d_prev, layout):
        return self.a * d


def make(variant):
    p = N.NativeProblem(SHAPE, (1.0, 1.0, 1.0), kappa=1.0e-2)
    fl = dict(HL.FLAGSETS["lock6"])
    fl["exit_rule"] = variant.endswith("L")
    if variant[0] == "R":
        integ = HERMND(p, flags=fl)
        R.HookLog(integ._sch, True, not fl["exit_rule"])
    else:
        rs = HJ.bind(JR.SW_DEFAULT)
        try:
            integ = make_hermes(p, Scale(0.3), gate=LockGate(threshold=0.05, pieces=True), flags=fl)
        finally:
            rs()
        if not fl["exit_rule"]:
            R.HookLog(integ._sch, False, True)
    return integ


def rowof(integ, rec):
    sch = integ._sch
    r = rec.as_row()
    r.pop("wall", None)
    r["passes"] = [p.as_dict() for p in rec.passes]
    logs = {}
    for nm in ("judge_log", "judge_rejects", "hook_log", "hook_rejects", "exit_eval"):
        lst = getattr(sch, nm, None)
        if lst is not None:
            logs[nm] = json.loads(json.dumps(lst, default=str))
            del lst[:]
    r["logs"] = logs
    r["r4_log_len"] = len(getattr(sch, "r4_log", []))
    return json.loads(json.dumps(r, default=str))


def summary(integ):
    sch = integ._sch
    return json.loads(json.dumps(dict(led=integ.ledger.counts(), cnt=getattr(sch.cnt, "d", None),
                                      v3cnt={k: v for k, v in sch.v3cnt.items() if isinstance(v, (int, np.integer))},
                                      lock=getattr(integ, "lock_counts", {}), r4=getattr(sch, "r4_log", [])), default=str))


def run(variant, n, integ=None, u=None, t=None):
    out = dict(u=[], rows=[])
    if integ is None:
        integ = make(variant)
        u0 = N.smooth_state(SHAPE, (1.0, 1.0, 1.0), amp=0.5)
        u, t, _ = integ.start(u0, 0.0, DT)
        for nm in ("judge_log", "judge_rejects", "hook_log", "hook_rejects", "exit_eval"):
            lst = getattr(integ._sch, nm, None)
            if lst is not None:
                del lst[:]
    for _ in range(n):
        u, rec = integ.step(u, t, DT)
        t = rec.t + rec.dt
        out["u"].append(np.asarray(u))
        out["rows"].append(rowof(integ, rec))
    return integ, u, t, out


def main():
    mode, variant, path = sys.argv[2], sys.argv[3], sys.argv[4]
    if mode == "full":
        integ, u, t, out = run(variant, N_ALL)
        out["sum"] = summary(integ)
        pickle.dump(out, open(path, "wb"))
    elif mode == "first":
        integ, u, t, out = run(variant, N_STOP)
        tree, rep = ST.capture(integ)
        sha = ST.dump(path + ".state", tree)
        json.dump(dict(t=t, sha=sha, rep=rep), open(path + ".json", "w"))
        print("skipped", rep)
    elif mode == "resume":
        js = json.load(open(path + ".json"))
        integ = make(variant)
        ST.restore(integ, ST.load(path + ".state", js["sha"]))
        u = integ._S["u"]
        integ, u, t, out = run(variant, N_ALL - N_STOP, integ, u, js["t"])
        out["sum"] = summary(integ)
        pickle.dump(out, open(path + ".res", "wb"))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] != "drive":
    main()
elif __name__ == "__main__":
    tmp = sys.argv[3]
    allok = True
    for v in ("RL", "RX", "HL", "HX"):
        for m in ("full", "first", "resume"):
            r = subprocess.run([sys.executable, __file__, K, m, v, os.path.join(tmp, v)], capture_output=True, text=True)
            if r.returncode:
                print(r.stdout[-2000:], r.stderr[-4000:])
                raise SystemExit(1)
            if m == "first":
                print(v, r.stdout.strip()[-600:])
        A = pickle.load(open(os.path.join(tmp, v), "rb"))
        Bq = pickle.load(open(os.path.join(tmp, v) + ".res", "rb"))
        bad = []
        for i, (x, y) in enumerate(zip(A["u"][N_STOP:], Bq["u"])):
            if x.tobytes() != y.tobytes():
                bad.append("state step %d" % (N_STOP + 1 + i))
                break
        for i, (x, y) in enumerate(zip(A["rows"][N_STOP:], Bq["rows"])):
            if x != y:
                ks = [k for k in set(x) | set(y) if x.get(k) != y.get(k)]
                bad.append("row step %d keys %s" % (N_STOP + 1 + i, ks))
                break
        for k in A["sum"]:
            if A["sum"][k] != Bq["sum"][k]:
                bad.append("summary %s" % k)
        nfall = sum(r["decision"] == "fallback" for r in A["rows"])
        nlog = sum(len(v_) for r in A["rows"] for v_ in r["logs"].values())
        print(v, "OK" if not bad else "BAD", bad, "fallbacks", nfall, "log rows", nlog, "r4", len(A["sum"]["r4"]))
        allok &= not bad
    print("ALL", allok)
