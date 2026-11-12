"""toy16 bit-identity driver (scratch, not in the repo): il_gen.main(run --toy16 --arm IL1) with il_rec ON or OFF.
    python toy16_drv.py on|off <dump.pkl> <steps>
Captures (record only, the same in both modes, installed BEFORE il_gen's hooks so il_rec stays outermost when on):
the live scheme's counters / ledger / v3cnt / subnet / e_log, the recorder's pass rows (no wall columns), host copies of
every accepted state; ON: the shadow's ledger and il_rec's counts."""
import os
import pickle
import sys

mode, dump, steps = sys.argv[1], sys.argv[2], sys.argv[3]
SI = os.getcwd()
CODE = os.path.join(SI, "experiments", "S5_3d", "nn2_inloop1", "code")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(SI, "experiments", "S5_3d", "nn2_netonoff", "code"))
import numpy as np  # noqa: E402
import nof_core as K  # noqa: E402
import il_rec  # noqa: E402

CAP = dict(states=[], sch=None, rec=None, il=None)
_k0 = K.install


def kcap(sch, rec, *a, **k):
    sch = _k0(sch, rec, *a, **k)
    CAP["sch"], CAP["rec"] = sch, rec
    s0 = sch.step

    def step(S, dt, tight=False):
        S2, r = s0(S, dt, tight=tight)
        CAP["states"].append((float(S2["t"]), np.array(S2["u"], dtype=np.float64)))
        return S2, r
    sch.step = step
    return sch


K.install = kcap
_i0 = il_rec.install


class Off:
    run_dir = None

    def finish(self, rc=None):
        return 0


def inst(sch, rec, arm_dir, meta):
    if mode == "off":
        return Off()
    o = _i0(sch, rec, arm_dir, meta)
    CAP["il"] = o
    return o


il_rec.install = inst
import il_gen  # noqa: E402

rc = il_gen.main(["run", "--case", "KHr_64", "--arm", "IL1", "--toy16", "--max-steps", steps, "--force"])
sch, rec, il = CAP["sch"], CAP["rec"], CAP["il"]
strip = ("wall", "_s", "clock", "fwd")
rows = [{k: v for k, v in p.items() if not any(s in k for s in strip)} for p in rec.passes]
out = dict(rc=rc, states=CAP["states"], cnt=dict(sch.cnt.d), led=dict(sch.led.counts),
           v3cnt=getattr(sch, "v3cnt", None), subnet=getattr(sch, "subnet", None),
           e_log=[e for _t, e in getattr(sch, "e_log", [])], rows=rows, n_net=sum(int(r["net_on"]) for r in rec.passes),
           n_pieces=sum(1 for s in rec.solves if s["kind"] == "piece"), n_steps=len(rec.steps))
if il is not None:
    out.update(il=dict(n_est=il.n_est, n_solves=il.n_solves, n_records=il.n_records, n_full=il.n_full,
                       n_fire=il.n_full_fire, problems=il.problems, run_dir=il.run_dir,
                       shadow_led=dict(il.shadow.led.counts) if il.shadow is not None else None,
                       shadow_is_live=il.shadow is sch, shadow_p_is_live_p=getattr(il.shadow, "p", None) is sch.p))
pickle.dump(out, open(dump, "wb"))
print("[toy16_drv] %s rc %s steps %d net calls %d pieces %d %s" % (mode, rc, out["n_steps"], out["n_net"],
                                                                   out["n_pieces"], out.get("il")), flush=True)
