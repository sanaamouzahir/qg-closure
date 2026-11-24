"""test_v2_inloop_store.py -- job 30320187: in-loop round 1 wrote 2,757 step files (244 GB) for 2 records, because a step
whose net never fired (no picked net pass) still got its u* and step file; round 2 then hit the byte budget.  On the REAL
v2_stageb.gen in in-loop mode (net_dir given) with the solver side stubbed (test input only, test_v2_budget's stubs):
 (a) only steps with a picked net pass get a step file and records; the others are counted (steps_no_net_pass) and the
     task still ends good (exit 0, stat_ok);
 (b) the v2 counters of the built schemes (net_calls / head_declined / g6_closed) are summed into the gen_stat.
    python -B test_v2_inloop_store.py"""
import os
import sys
import tempfile
import types

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_v2_budget as TB  # noqa: E402
import v2_job as VJ  # noqa: E402
B = TB.B
NF = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def main():
    B.START_NEED_BYTES = 1
    run = tempfile.mkdtemp()
    sel, cen = TB.setup(run)
    data = os.path.join(run, "data_r1")
    os.makedirs(data)
    box = TB.stubs()
    fire = {TB.STEPS[1]}                                  # the net fires (a picked net pass) at ONE step only

    built = []

    class Sch(object):
        v2_cnt = dict(net_calls=3, head_declined=40, g6_closed=2)

    def install(K, f, pick=None):
        box["pick"] = pick
        return box

    def run_twin(ns, cfg):
        for n in TB.STEPS:
            box["pick"](dict(step=n, nu=TB.NU, passes=[dict(k=1, net_on=(n in fire), nd=10.0 * TB.FL)]))
        built.append(Sch())
        return 0
    sys.modules["v2_rec"] = types.SimpleNamespace(
        install=install, pick_inloop=lambda att, fl, lo, rng, mx: [p["k"] for p in att["passes"] if p["net_on"]])
    sys.modules["bn_lock_run"] = types.SimpleNamespace(run=run_twin)
    sys.modules["v2_net"] = types.SimpleNamespace(load=lambda d: types.SimpleNamespace(meta={"weights_sha256": "x"}))
    sys.modules["v2_passes"] = types.SimpleNamespace(wrap_lock_patch=lambda spec, b: setattr(sys.modules[__name__],
                                                                                            "_B", b))
    import v2_train as TR
    TR.pre_jax_solver = lambda: None
    B.BS.sub_seed = lambda *a: 0
    cfg = dict(stage_b=dict(seed=0), stage_c=dict(min_d_over_floor=2.0, inloop_max_per_step=3))

    def run_twin2(ns, cfg_):
        r = run_twin(ns, cfg_)
        _B.extend(built)                                 # noqa: F821  the list gen handed to wrap_lock_patch
        return r
    sys.modules["bn_lock_run"] = types.SimpleNamespace(run=run_twin2)
    code, st = B.gen(cfg, sel, TB.CASE, TB.RUNG, data, os.path.join(data, "twin"), cen, net_dir="NET", rnd=1, cn=0.02)
    steps = TB.files(data, "steps")
    recs = TB.files(data, "recs")
    sp = os.path.join(data, "gen_stat.json")
    import json
    json.dump(st, open(sp, "w"), default=str)
    check("(a) 1 of 5 steps fired: exit %s, step files %d, records %d, steps_no_net_pass %s, stat_ok %s"
          % (code, len(steps), len(recs), st.get("steps_no_net_pass"), VJ.stat_ok(sp)),
          code == 0 and len(steps) == 1 and len(recs) == 1 and st.get("steps_no_net_pass") == 4 and VJ.stat_ok(sp)
          and steps[0].endswith("_s%05d.npz" % TB.STEPS[1]))
    check("(b) v2 counters in gen_stat: %s" % st.get("v2_cnt"),
          st.get("v2_cnt") == dict(net_calls=3, head_declined=40, g6_closed=2) and st.get("v2_schemes") == 1)
    print("%d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
