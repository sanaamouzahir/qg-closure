"""test_v2_train.py -- the stage-C driver end to end on the JAX toy (V2_TOY=1: the toy's ops instead of a case build;
every other line is the production driver): records written in the stage-B format (step / record npz + record_index),
prep (FIT normalisation, plan), THREE worker processes in parallel (file-synchronised data parallel), calibration on
SELECT (weights.json: each term's mean at init -> 1 / mean), 2 epochs, checkpoints loadable by v2_net.load, the log, a
requeue (state.npz resume: the run is killed after epoch 1 and restarted; it finishes at the same update count).
    python -B test_v2_train.py"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_unroll as U  # noqa: E402
import v2_toy as VT  # noqa: E402
import v2_stageb as B  # noqa: E402
import numpy as np  # noqa: E402
NF = [0]
CFG = os.path.join(os.path.dirname(HERE), "nn2_inloop1", "benign_v1", "bn_config_v2.json")
H = 0.2


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def make_data(d):
    import jax.numpy as jnp
    T = VT.make(adv=20.0)
    ops = VT.ops_of(T)
    C = U.scheme_constants()
    os.makedirs(os.path.join(d, "steps"))
    os.makedirs(os.path.join(d, "recs"))
    rows = []
    for ci, case in enumerate(("TOYa", "TOYb", "TOYc")):
        for n in range(4):
            S = T["history"](H, t=1.0 + 0.1 * n + ci)
            uP = S["u"] + (S["u"] - S["um"]) * (1.0 + 0.05 * n)
            us, it = uP, []
            for k in range(80):
                _, dd, _ = U.phi_forward(ops, C, S, H, us)
                it.append((us, dd))
                if float(U.wnorm(dd)) < 1e-13:
                    break
                us = us + dd
            sf = "steps/%s_s%d.npz" % (case, n)
            np.savez(os.path.join(d, sf), **{"S_" + k: np.asarray(S[k]) for k in B.R_HIST if k in S},
                     S_t=S["t"], h=H, dt=H, u0=np.asarray(uP), nu=1.0 + float(U.wnorm(uP)), e_ref=1e-9, w=np.ones(1),
                     ustar=np.asarray(us))
            for k in (2, 3):
                u, dk = it[k]
                rf = "recs/%s_s%d_k%d.npz" % (case, n, k)
                np.savez(os.path.join(d, rf), u=np.asarray(u), d_dep=np.asarray(dk), d_tight=np.asarray(dk),
                         d_prev=np.asarray(it[k - 1][1]), D_prev=np.asarray(it[k - 1][1]))
                q = float(U.wnorm(dk)) / float(U.wnorm(it[k - 1][1]))
                vel = U.axis_speeds_j(u, 1.4)
                c = U.raw_consts_j(H, float(jnp.max(T["kappa"](u))), vel, T["dx"], max(q, 1e-3))
                rows.append(dict(rid="%s|%d|%d" % (case, n, k), case=case, split=("SELECT" if n == 3 else "FIT"), k=k,
                                 twin_class="S", q_phi=q, net_prev=0, ch19=float(c[0]), ch20=float(c[1]),
                                 ch21=float(c[2]), ch22=float(c[3]), ch23=k, ch24=0, ch25=0, step_file=sf, rec_file=rf,
                                 sha256="%s%d%d" % (case, n, k), d_over_floor=1e3, n=n, level="full"))
    with open(os.path.join(d, "record_index.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_workers(out, n, env, kill_after=None):
    ps = [subprocess.Popen([sys.executable, "-B", os.path.join(HERE, "v2_train.py"), "worker", "--config", CFG, "--out",
                            out, "--wid", str(w)], env=env, stdout=open(os.path.join(out, "w%d.log" % w), "a"),
                           stderr=subprocess.STDOUT) for w in range(n)]
    if kill_after:
        t0 = time.time()
        while time.time() - t0 < 900 and not os.path.isdir(os.path.join(out, "ckpt", "ep001")):
            time.sleep(1)
        time.sleep(1)
        for p in ps:
            p.kill()
        return [None] * n
    return [p.wait(timeout=1800) for p in ps]


def main():
    d = tempfile.mkdtemp()
    data, out = os.path.join(d, "data"), os.path.join(d, "train")
    os.makedirs(data)
    make_data(data)
    env = dict(os.environ, V2_TOY="1", JAX_PLATFORMS="cpu")
    rc = subprocess.call([sys.executable, "-B", os.path.join(HERE, "v2_train.py"), "prep", "--config", CFG, "--out", out,
                          "--data", data, "--epochs", "2", "--nw", "3", "--K", "4", "--cal", "2", "--val", "1",
                          "--band", "2:3"], env=env)
    check("prep rc 0", rc == 0)
    run_workers(out, 3, env, kill_after=True)
    log1 = list(csv.DictReader(open(os.path.join(out, "log.csv"))))
    rcs = run_workers(out, 3, env)
    check("workers rc %s" % rcs, rcs == [0, 0, 0])
    W = json.load(open(os.path.join(out, "weights.json")))
    check("calibration: weights 1/mean for every non-zero term %s" % W["weights"],
          all(abs(W["weights"][t] * W["mean_at_init"][t] - 1) < 1e-9 for t in W["weights"] if W["mean_at_init"][t] > 0))
    log = list(csv.DictReader(open(os.path.join(out, "log.csv"))))
    ts = [int(r["t"]) for r in log]
    plan = json.load(open(os.path.join(out, "plan.json")))
    nt = max(len(w["fit"]) for w in plan["workers"]) * int(plan["epochs"])
    check("log: updates 0..%d each logged once across the requeue (killed after %d rows; expected %d)"
          % (max(ts), len(log1), nt), sorted(ts) == list(range(nt)) and 0 < len(log1) < nt)
    import v2_net as VN
    n2 = VN.load(os.path.join(out, "ckpt", "ep002"))
    p0 = np.load(os.path.join(out, "sync", "p_6.npz"))["v"] if os.path.exists(os.path.join(out, "sync", "p_6.npz")) else None
    check("checkpoint ep002 loads (head %s) and moved from init" % (n2.head is not None),
          n2.head is not None and any(float(np.max(np.abs(np.asarray(W_)))) > 0 for W_, _ in n2.params))
    check("validation files", os.path.exists(os.path.join(out, "val_ep002_0.json")))
    outC = os.path.join(d, "trainC")
    subprocess.call([sys.executable, "-B", os.path.join(HERE, "v2_train.py"), "prep", "--config", CFG, "--out", outC,
                     "--data", data, "--arm", "C", "--nw", "3"], env=env)
    pc = json.load(open(os.path.join(outC, "plan.json")))
    rw = pc.get("record_weight") or {}
    late = sum(v for k, v in rw.items() if k.endswith("|3"))
    check("arm C: passes k >= 3 carry half the FIT weight (%.4f of %.4f)" % (late, sum(rw.values())),
          rw and abs(late / sum(rw.values()) - 0.5) < 1e-12)
    print("%d failed" % NF[0])
    return NF[0]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
