"""n2d3_netcheck.py -- dry-run check of a generator output made WITH a net in the loop (merge 10 Nov; no jax):
    python -B n2d3_netcheck.py <N2D3 out dir>
Every DONE.json names the same net input (a checkpoint, never 'none') and the stop-reads switch; every record carries
the net scalars (net, net_weights_sha256, v3_net_stop_reads, net_on, q_d, q_D, q_gate, q_in_net, nd_d, nD) and the
arrays d_k and c_k (c_k = 0 where net_on = 0); the assembled meta.json names the net.  Record only (printed): the number
of passes where the net acted.  Exit 0 = all structural checks pass, 1 = a check failed."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2d3_core as K  # noqa: E402

NET_SCALARS = ("net", "net_weights_sha256", "v3_net_stop_reads", "net_on", "q_d", "q_D", "q_gate", "q_in_net", "nd_d",
               "nD")


def main(out):
    ok = []
    sd = os.path.join(out, "steps")
    sids = sorted(x for x in os.listdir(sd) if K.step_done(out, x)) if os.path.isdir(sd) else []
    ok.append(("finished steps: %d" % len(sids), len(sids) > 0))
    nets, n_rec, n_on, n_pass, bad = set(), 0, 0, 0, []
    for sid in sids:
        dn = json.load(open(os.path.join(sd, sid, "DONE.json")))
        ni = dn.get("net_input") or {}
        nets.add((ni.get("net"), ni.get("net_weights_sha256"), ni.get("v3_net_stop_reads")))
        for s in dn.get("solves", []):
            for row in s.get("passes", []):
                n_pass += 1
                n_on += int(bool(row.get("net_on")))
        for rf in dn.get("records", []):
            n_rec += 1
            f = os.path.join(sd, sid, rf)
            sc = K.read_scalars(f)
            miss = [k for k in NET_SCALARS if k not in sc]
            if miss or not {"d_k", "c_k"} <= set(sc["_arrays"]):
                bad.append("%s/%s: missing %s arrays %s" % (sid, rf, miss, sc["_arrays"]))
                continue
            with np.load(f) as z:
                if not int(sc["net_on"]) and np.any(z["c_k"] != 0):
                    bad.append("%s/%s: c_k nonzero on a net-off pass" % (sid, rf))
    ok.append(("one net input over all steps, a checkpoint (not 'none'): %s" % sorted(str(x) for x in nets),
               len(nets) == 1 and list(nets)[0][0] not in (None, "none") and list(nets)[0][1] is not None))
    ok.append(("stop-reads switch recorded (default 'D' unchanged): %s" % sorted(str(x[2]) for x in nets),
               all(x[2] == "D" for x in nets)))
    ok.append(("every record (%d) carries the net scalars and d_k, c_k%s" % (n_rec, (": " + "; ".join(bad[:3])) if bad
                                                                                 else ""), not bad))
    metas = []
    for dp, _dn, fn in os.walk(os.path.join(out, "trainer_root")):
        if "meta.json" in fn:
            metas.append(json.load(open(os.path.join(dp, "meta.json"))))
    ok.append(("assembled meta.json files (%d) name the net" % len(metas),
               all((m.get("net") or {}).get("net") == list(nets)[0][0] for m in metas) if nets else False))
    for name, v in ok:
        print("%s %s" % ("OK  " if v else "FAIL", name))
    print("record only: the net acted on %d of %d logged passes" % (n_on, n_pass))
    nb = sum(1 for _n, v in ok if not v)
    print("ALL OK (%d checks)" % len(ok) if not nb else "%d FAILED of %d" % (nb, len(ok)))
    return 1 if nb else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
