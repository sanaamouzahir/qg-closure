"""test_pec_relax.py -- the KH relax start (no jax): rule, restriction, stored-state checks, routing, config v3, report v5."""
import csv
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pec as P  # noqa: E402
import pec_relax as RX  # noqa: E402

R = []


def ok(name, cond):
    R.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def main():
    import numpy as np
    t, raw = RX.t_relax_rule(3 * 0.03 ** 2 / 0.2)
    ok("T_relax rule: 3 diffusion times of the layer when in [0.1, 0.5] (%.4g)" % t, abs(t - 0.2) < 1e-12)
    ok("T_relax clipped to [0.1, 0.5]", RX.t_relax_rule(1e9)[0] == 0.1 and RX.t_relax_rule(1e-9)[0] == 0.5)
    u = np.random.default_rng(1).random((5, 64, 64, 64))
    v = RX.restrict(u, 16)
    ok("dry restriction 64^3 -> 16^3 is conservative (field means kept)", v.shape == (5, 16, 16, 16)
       and np.allclose(v.reshape(5, -1).mean(1), u.reshape(5, -1).mean(1)))
    d = tempfile.mkdtemp(prefix="pec_rx_")
    try:
        p = os.path.join(d, "state.npy")
        np.save(p, u)
        os.environ["PEC_KH_START"] = p
        os.environ.pop("PEC_KH_START_SHA", None)
        try:
            RX.load_start()
            ok("load_start refuses a state whose sha is not the production KH state's", False)
        except P.Refused:
            ok("load_start refuses a state whose sha is not the production KH state's", True)
        import ljc
        os.environ["PEC_KH_START_SHA"] = ljc.sha256_file(p)
        u2, info = RX.load_start()
        ok("load_start: sha checked, the state read back", np.array_equal(u2, u) and info["t"] == RX.KH_T0)
        os.environ["PEC_KH_START"] = "/orcd/pool/005/x/state.npy"
        try:
            RX.load_start()
            ok("load_start refuses a pool path", False)
        except P.Refused:
            ok("load_start refuses a pool path", True)
        RX.install()
        called = []
        RX._ORIG["pec_setup"] = lambda lab, root: called.append(("orig", lab)) or 0
        RX.relax_setup_orig = RX.relax_setup
        RX.relax_setup = lambda lab, root: called.append(("relax", lab)) or 0
        P.pec_setup("PK5_64", d)
        P.pec_setup("PK3_64", d)
        P.pec_setup("PT5_64", d)
        RX.relax_setup = RX.relax_setup_orig
        ok("routing: PK4/PK5 -> relax start, every other label -> pec's own setup (%s)" % called,
           called == [("relax", "PK5_64"), ("orig", "PK3_64"), ("orig", "PT5_64")])
        import argparse
        import pec_v3 as PV3
        import pec_v2 as V2
        V2.install()
        P.shim_cmd = PV3.shim_cmd_v3
        a = argparse.Namespace(phase="all", cases="KH", py="PY", out=d + "/o", work=d + "/w", code_root=d, case_root=d + "/c",
                               price_root=d + "/p", stock_work=None, write=d + "/cfg.json", budget=0.85, margin_mib=2048,
                               max_procs=16, labels=None, old_prices=False)
        cfg = P.task_config(a)
        ok("config v3: 40 KH tasks, every command enters through pec_relax.py, cap >= 11264 MiB",
           len(cfg["tasks"]) == 40 and all(c[6].endswith("pec_relax.py") and int(c[4]) >= 11264
                                            for t in cfg["tasks"] for c in t["cmds"]))
        import pec_report_v5 as R5
        rec = dict(start_label=RX.START_LABEL, spinup=dict(T_relax=0.2, n=5000), start_state=dict(sha256=RX.KH_START_SHA))
        f = R5.start_fields(rec)
        g = R5.start_fields(dict(spinup=dict(n=100)))
        ok("report v5: the start label + relax length per row; spin-up rows labelled as such",
           f["start_label"] == RX.START_LABEL and f["start_T_relax"] == 0.2 and g["start_label"] == RX.SPIN_LABEL
           and g["start_relax_steps"] is None)
        bd = open(os.path.join(HERE, "pec_body_v5.sh")).read()
        ok("body v5: config pec_v3, report v5, stored start required + sha-checked + not on the pool",
           "pec_v3.py config" in bd and "pec_report_v5.py" in bd and "need PEC_KH_START" in bd and "sha256sum -c" in bd
           and "/orcd/pool*" in bd)
        sl = open(os.path.join(os.path.dirname(HERE), "pec4.slurm")).read()
        ok("pec4.slurm -> pec_body_v6.sh (comma guard) with the 12-node exclude", "pec_body_v6.sh" in sl and "node3205" in sl)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    n = sum(1 for _, v in R if v)
    print("== test_pec_relax %d/%d" % (n, len(R)), flush=True)
    return 0 if n == len(R) else 1


if __name__ == "__main__":
    sys.exit(main())
