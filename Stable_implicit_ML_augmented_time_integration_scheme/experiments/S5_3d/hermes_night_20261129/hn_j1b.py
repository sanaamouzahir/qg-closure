"""hn_j1b.py -- HERMES night J1' (TO_LANE_005 section 3): 7 processes on one L40S, outputs in NIGHT/j1b (j1/ only read).
  T3 LIN+N2 L_log first gate-open, seeds 0, 1, 2: 6,000 steps, cosine over 6,000, from the start
  T5 LIN+N2 L_log first gate-open and later, seeds 0, 1, 2: 6,000 steps, cosine over 6,000, from the start
  T1 N2 L_log first gate-open, the seed with the smallest validation r at the cancel of J1 (--t1-seed): resumed from
     j1/train/T1_s<seed>/state.pkl (COPIED into j1b, never written in j1), to 20,000 steps, schedule unchanged; no
     6 h training cap (it runs until the job ends and resumes on requeue)
Order: smoke (T3 seed 0, 40 steps, 16 validation records: finite; LIN+N2 at init == lin_fit r_lin_a to 2e-4; else exit 4)
-> the 7 trainings -> hn_eval on the j1b nets (t2_r_by_band.csv next to the LIN and AA1 rows).
    python hn_j1b.py --night NIGHT --first RUN2 --t1-seed S"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hn_common as H  # noqa: E402

PY = sys.executable


def say(m):
    H.say("hn_j1b", m)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--night", required=True)
    p.add_argument("--first", required=True)
    p.add_argument("--t1-seed", type=int, required=True)
    a = p.parse_args(argv)
    J = os.path.join(a.night, "j1b")
    lin, later = os.path.join(a.night, "lin"), os.path.join(a.night, "j1", "later")
    tr = os.path.join(J, "train")
    for d in ("log", "done", "train", "smoke"):
        os.makedirs(os.path.join(J, d), exist_ok=True)
    if not os.path.exists(os.path.join(lin, "DONE")):
        say("REFUSED: LIN missing")
        return 2
    mark = os.path.join(J, "done", "smoke.ok")
    if not os.path.exists(mark):
        cmd = [PY, "-B", os.path.join(CODE, "hn_train.py"), "--out", os.path.join(J, "smoke"), "--training", "T3", "--seed",
               "0", "--first", a.first, "--lin", lin, "--steps", "40", "--val-every", "20", "--val-max", "16", "--smoke"]
        with open(os.path.join(J, "log", "smoke.log"), "a") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
        d = os.path.join(J, "smoke", "T3_s0")
        ok = rc == 0 and os.path.exists(os.path.join(d, "smoke.json"))
        if ok:
            iv = json.load(open(os.path.join(d, "init_val.json")))
            lr = {r["rid"]: H.fnum(r["r_lin_a"]) for r in H.read_csv(os.path.join(lin, "lin_records.csv"))}
            dev = max(abs(x - lr[i]) for x, i in zip(iv["r"], iv["rids"]))
            s = json.load(open(os.path.join(d, "smoke.json")))
            ok = dev <= 2e-4 and s["last"] is not None and abs(s["last"]["val_mean_ln_r"]) < 1e30
            say("smoke T3: rc %d, init dev %.2e, peak %.2f GB" % (rc, dev, (s["peak_device_bytes"] or 0) / 1e9))
        if not ok:
            say("SMOKE FAILED: STOP")
            return 4
        open(mark, "w").write(time.strftime("%c") + "\n")
    t1 = "T1_s%d" % a.t1_seed
    src, dst = os.path.join(a.night, "j1", "train", t1, "state.pkl"), os.path.join(tr, t1, "state.pkl")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        say("T1: state copied from %s (j1 left as is)" % src)
    jobs = [("T3", s, ["--steps", "6000"]) for s in (0, 1, 2)] + [("T5", s, ["--steps", "6000"]) for s in (0, 1, 2)] + \
           [("T1", a.t1_seed, ["--steps", "20000", "--hours", "1000"])]
    procs = []
    for t, s, extra in jobs:
        if os.path.exists(os.path.join(tr, "%s_s%d" % (t, s), "DONE.json")):
            continue
        cmd = [PY, "-B", os.path.join(CODE, "hn_train.py"), "--out", tr, "--training", t, "--seed", str(s), "--first",
               a.first, "--later", later, "--lin", lin] + extra
        fh = open(os.path.join(J, "log", "train_%s_s%d.log" % (t, s)), "a")
        procs.append((t, s, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT), fh))
        say("start %s_s%d" % (t, s))
    rcs = {}

    def evaluate(tag):
        with open(os.path.join(J, "log", "eval_%s.log" % tag), "a") as fh:
            rc_ = subprocess.call([PY, "-B", os.path.join(CODE, "hn_eval.py"), "--out", tr, "--first", a.first, "--later",
                                   later, "--lin", lin], stdout=fh, stderr=subprocess.STDOUT)
        say("eval (%s) rc %d" % (tag, rc_))
        return rc_
    for t, s, pr, fh in sorted(procs, key=lambda x: x[0] == "T1"):       # T3 / T5 first, T1 last
        if t == "T1":
            if all(os.path.exists(os.path.join(tr, "%s_s%d" % (t_, s_), "DONE.json")) for t_, s_, _ in jobs if t_ != "T1"):
                evaluate("T3_T5")                       # the stop point of TO_LANE_005: scored before T1 ends
        rcs["%s_s%d" % (t, s)] = pr.wait()
        fh.close()
        say("%s_s%d rc %s" % (t, s, rcs["%s_s%d" % (t, s)]))
        json.dump(rcs, open(os.path.join(J, "train_status.json"), "w"), indent=1)
    if not procs or os.path.exists(os.path.join(tr, t1, "DONE.json")):
        return evaluate("all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
