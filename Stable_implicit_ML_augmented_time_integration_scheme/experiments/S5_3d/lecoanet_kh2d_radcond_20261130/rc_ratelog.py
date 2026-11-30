"""rc_ratelog.py -- the per-run rate / pass log (Sanaa 30 Nov): RECORD ONLY, written after the run from the run's own
records (passes.csv, pieces.csv, steps.csv, bn_lock.json); it never runs inside the solver process, opens the run folder
read-only and writes elsewhere (RUN/ratelog/), so it cannot change the iteration.  Per run, by type of step = halving
level (full step, dt/2 piece, dt/4, dt/8, ...):
  <arm>/<case>/N<NNNN>_levels.csv   attempts, accepted, rejected (rate_gt1 / pass_budget / other), the rate q at the
                                    deciding pass (the pass that stopped or rejected: q_d, = q_phi) median / quartiles / max,
                                    q at pass 2, passes per attempt and per ACCEPTED attempt (median / mean / max), passes in
                                    total, exit rule on / off, h, acoustic CFL and heat number of the level at t0
  <arm>/<case>/N<NNNN>_passes.csv   the same levels x pass index k: n, q median / quartiles / max (the rate per pass)
  summary_levels.csv                every run's level rows (the per-sweep summary)
Attempt = (step, solve) of passes.csv; level = 'full' (kind full) or 'dt/2^(d+1)' (kind piece, depth d).
    python -B rc_ratelog.py run --dir RUNFOLDER --out OUTPREFIX [--acfl-per-dt A --kappa-sigma K]
    python -B rc_ratelog.py sweep --run RUN"""
import argparse
import csv
import glob
import hashlib
import json
import os
import statistics as st
import sys

FILES_READ = ("passes.csv", "pieces.csv", "steps.csv", "bn_lock.json", "summary.json")
LEVEL_COLS = ("arm", "exit_rule", "case", "N", "dt", "level", "h_over_dt", "h", "acoustic_cfl_t0", "heat_r_cv_t0",
              "attempts", "accepted", "rejected", "rejected_rate_gt1", "rejected_pass_budget", "rejected_other",
              "accept_frac", "q_n", "q_min", "q_q1", "q_med", "q_q3", "q_max", "q_pass2_n", "q_pass2_med",
              "passes_per_attempt_med", "passes_per_attempt_mean", "passes_per_attempt_max",
              "passes_per_accepted_med", "passes_per_accepted_mean", "passes_per_accepted_max", "passes_total")
PASS_COLS = ("arm", "exit_rule", "case", "N", "level", "k", "n", "q_min", "q_q1", "q_med", "q_q3", "q_max")


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def quart(v):
    v = sorted(v)
    if not v:
        return None, None, None, None, None
    q = lambda p: v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]   # noqa: E731
    return v[0], q(0.25), st.median(v), q(0.75), v[-1]


def level_of(r):
    if r.get("kind") == "full":
        return "full", 1.0
    d = int(float(r.get("depth") or 0))
    return "dt/%d" % (2 ** (d + 1)), 0.5 ** (d + 1)


def rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def exit_flag(d):
    try:
        lk = json.load(open(os.path.join(d, "bn_lock.json")))
    except (OSError, ValueError):
        return None
    fl = lk.get("flags") or {}
    if "exit_rule" in fl:
        return "on" if fl["exit_rule"] else "off"
    return "on" if lk.get("exit_installed") else "off"


def sha_files(d):
    out = {}
    for f in FILES_READ:
        p = os.path.join(d, f)
        if os.path.isfile(p):
            out[f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def log_run(d, arm, case, N, dt=None, acfl_per_dt=None, kappa_sigma=None):
    """(level rows, pass rows) of one run folder"""
    P = rows(os.path.join(d, "passes.csv"))
    ex = exit_flag(d)
    att = {}
    for r in P:
        key = (r.get("step"), r.get("solve"))
        att.setdefault(key, []).append(r)
    lev = {}
    byk = {}
    for key, rs in att.items():
        lv, hod = level_of(rs[0])
        last = rs[-1]
        act = (last.get("act") or "").strip()
        test = (last.get("test") or "").strip()
        a = lev.setdefault(lv, dict(h_over_dt=hod, n=0, acc=0, rej=0, gt1=0, budget=0, other=0, q=[], q2=[], np=[],
                                    np_acc=[]))
        a["n"] += 1
        a["np"].append(len(rs))
        if act == "stop":
            a["acc"] += 1
            a["np_acc"].append(len(rs))
        elif act == "reject":
            a["rej"] += 1
            if test == "rate_gt1":
                a["gt1"] += 1
            elif test == "pass_budget":
                a["budget"] += 1
            else:
                a["other"] += 1
        else:
            a["rej"] += 1                                # no decision row (cap / nonfinite / run end): not accepted
            a["other"] += 1
        q = fnum(last.get("q_d"))
        if q is not None:
            a["q"].append(q)
        for r in rs:
            k = int(float(r.get("k") or 0))
            qk = fnum(r.get("q_d"))
            if k == 2 and qk is not None:
                a["q2"].append(qk)
            if qk is not None:
                byk.setdefault((lv, k), []).append(qk)
    out = []
    for lv in sorted(lev, key=lambda x: -lev[x]["h_over_dt"]):
        a = lev[lv]
        mn, q1, md, q3, mx = quart(a["q"])
        h = dt * a["h_over_dt"] if dt else None
        out.append(dict(arm=arm, exit_rule=ex, case=case, N=N, dt=dt, level=lv, h_over_dt=a["h_over_dt"], h=h,
                        acoustic_cfl_t0=(acfl_per_dt * h) if (h and acfl_per_dt) else None,
                        heat_r_cv_t0=(kappa_sigma * h) if (h and kappa_sigma) else None,
                        attempts=a["n"], accepted=a["acc"], rejected=a["rej"], rejected_rate_gt1=a["gt1"],
                        rejected_pass_budget=a["budget"], rejected_other=a["other"],
                        accept_frac=a["acc"] / float(a["n"]) if a["n"] else None, q_n=len(a["q"]), q_min=mn, q_q1=q1,
                        q_med=md, q_q3=q3, q_max=mx, q_pass2_n=len(a["q2"]),
                        q_pass2_med=st.median(a["q2"]) if a["q2"] else None,
                        passes_per_attempt_med=st.median(a["np"]) if a["np"] else None,
                        passes_per_attempt_mean=st.mean(a["np"]) if a["np"] else None,
                        passes_per_attempt_max=max(a["np"]) if a["np"] else None,
                        passes_per_accepted_med=st.median(a["np_acc"]) if a["np_acc"] else None,
                        passes_per_accepted_mean=st.mean(a["np_acc"]) if a["np_acc"] else None,
                        passes_per_accepted_max=max(a["np_acc"]) if a["np_acc"] else None, passes_total=sum(a["np"])))
    pk = []
    for (lv, k), v in sorted(byk.items(), key=lambda x: (-lev[x[0][0]]["h_over_dt"], x[0][1])):
        mn, q1, md, q3, mx = quart(v)
        pk.append(dict(arm=arm, exit_rule=ex, case=case, N=N, level=lv, k=k, n=len(v), q_min=mn, q_q1=q1, q_med=md,
                       q_q3=q3, q_max=mx))
    return out, pk


def consistency(levels, d):
    """the log's counts against the run's own steps.csv: full attempts = steps rows' attempts; pieces = pieces.csv rows"""
    S = rows(os.path.join(d, "steps.csv")) if os.path.isfile(os.path.join(d, "steps.csv")) else []
    Pc = rows(os.path.join(d, "pieces.csv")) if os.path.isfile(os.path.join(d, "pieces.csv")) else []
    full = sum(r["attempts"] for r in levels if r["level"] == "full")
    pieces = sum(r["attempts"] for r in levels if r["level"] != "full")
    s_att = sum(int(float(r.get("n_attempts") or 0)) for r in S)
    return dict(full_attempts=full, steps_csv_attempts=s_att, piece_attempts=pieces, pieces_csv_rows=len(Pc),
                ok=(full == s_att or not S) and (pieces == len(Pc) or not Pc))


def wcsv(p, rs, cols):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rs:
            w.writerow({k: (("%.6g" % v) if isinstance(v, float) else v) for k, v in r.items()})


def write_run(d, prefix, arm, case, N, dt=None, acfl_per_dt=None, kappa_sigma=None):
    before = sha_files(d)
    lv, pk = log_run(d, arm, case, N, dt, acfl_per_dt, kappa_sigma)
    ck = consistency(lv, d)
    wcsv(prefix + "_levels.csv", lv, LEVEL_COLS)
    wcsv(prefix + "_passes.csv", pk, PASS_COLS)
    after = sha_files(d)
    rec = dict(dir=d, levels=len(lv), consistency=ck, run_files_unchanged=(before == after), sha256=before)
    with open(prefix + "_check.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    return lv, rec


def sweep(run):
    """every completed HERM run of both arms in RUN/runs -> RUN/ratelog/...; summary_levels.csv"""
    plan = json.load(open(os.path.join(run, "plan.json")))
    allrows, bad = [], []
    for d in sorted(glob.glob(os.path.join(run, "runs", "herm_lock6*", "*", "N*", "plain"))):
        parts = d.replace("\\", "/").split("/")
        arm, case, nn = parts[-4], parts[-3], parts[-2]
        if not (os.path.isfile(os.path.join(d, "summary.json")) and os.path.isfile(os.path.join(d, "passes.csv"))):
            continue
        N = int(nn[1:])
        c = (plan.get("cases") or {}).get(case) or {}
        T = c.get("W", 0) * c.get("h", 0.0)
        dt = T / N if T else None
        pref = os.path.join(run, "ratelog", arm, case, nn)
        lv, rec = write_run(d, pref, arm, case, N, dt, c.get("acfl_per_dt"), c.get("kappa_sigma"))
        allrows += lv
        if not (rec["consistency"]["ok"] and rec["run_files_unchanged"]):
            bad.append(rec)
    wcsv(os.path.join(run, "ratelog", "summary_levels.csv"), allrows, LEVEL_COLS)
    res = dict(n_rows=len(allrows), n_bad=len(bad), bad=bad[:20], ok=not bad)
    with open(os.path.join(run, "ratelog", "summary_check.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "sweep"))
    ap.add_argument("--dir")
    ap.add_argument("--out")
    ap.add_argument("--run")
    ap.add_argument("--arm", default="herm_lock6")
    ap.add_argument("--case", default="?")
    ap.add_argument("--N", type=int, default=0)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--acfl-per-dt", type=float, default=None)
    ap.add_argument("--kappa-sigma", type=float, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        _lv, rec = write_run(a.dir, a.out, a.arm, a.case, a.N, a.dt, a.acfl_per_dt, a.kappa_sigma)
        print(json.dumps({k: v for k, v in rec.items() if k != "sha256"}))
        return 0 if rec["consistency"]["ok"] and rec["run_files_unchanged"] else 6
    res = sweep(a.run)
    print(json.dumps({k: v for k, v in res.items() if k != "bad"}))
    return 0 if res["ok"] else 6


if __name__ == "__main__":
    sys.exit(main())
