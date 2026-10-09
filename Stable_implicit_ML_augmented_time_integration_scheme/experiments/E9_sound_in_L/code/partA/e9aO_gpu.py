"""E9 Part A, scheme O on the seeded plane waves (coordinator order 2026-10-06; separate job, results/partA_O).
Imports jax -> Slurm GPU jobs only, NEVER the login node (--remaining / --groups / --ready do not import jax).

Scheme O = the earlier scheme exactly as E8's fair-control entries: e8_paths.cfg(e8_paths.CTL, tau_P=1e-6) run by
e8_scheme.Step6 (slope and top rung evaluated at u^P, constant top-rung weight 7/1440, exact-L SBDF2 predictor solved to
tau_P = 1e-6, heat-only preconditioner, S0 stop, slope FD with c = 1e-7), marched by e8_worker.run_march.  All E8 code is
imported READ-ONLY.  The waves are Part A's states (results/partA/states, built by job 25088263's A1 build group) and
M = y / y1_arnoldi from Part A's build entries; nothing of Part A is written.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e9a_gpu as A  # noqa: E402  (pure python at import; jax only inside A._jax_imports)

RES_O = os.path.join(A.E9, "results", "partA_O")
ENT_O = os.path.join(RES_O, "entries")
LOGS_O = os.path.join(A.E9, "logs", "partA_O")
Y_O = (0.5, 1.0, 1.5, 2.0, 2.5)
STEPS_O = 20


def plan():
    return [("O_n%d" % n, ["O|n%d|y%s" % (n, A.ytag(y)) for y in Y_O]) for n in A.NS]


def epath(eid):
    return os.path.join(ENT_O, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def remaining():
    return sum(0 if done(e) else 1 for _, ents in plan() for e in ents)


def build_ok(n):
    return A.done("A1|build|n%d" % n) and A.load("A1|build|n%d" % n).get("status") == "ok"


def ready():
    """Groups whose Part A wave state is built (and that still have unrecorded entries)."""
    return [g for g, ents in plan() if build_ok(int(g[3:])) and not all(done(e) for e in ents)]


def log(msg):
    os.makedirs(LOGS_O, exist_ok=True)
    with open(os.path.join(LOGS_O, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (A._now(), msg))
    print(msg, flush=True)


def write(eid, row):
    os.makedirs(ENT_O, exist_ok=True)
    rec = {"entry_id": eid, "row": A.WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": A._now(),
           "scheme": "O = e8_paths.cfg(CTL, tau_P=1e-6) via e8_scheme.Step6 (E8 fair-control configuration)",
           "slope": "FD (c = 1e-7)"}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def run_O(cx, n, y):
    P = A.P
    b = A.load("A1|build|n%d" % n)
    y1, y1l, cfl = b["y1_arnoldi"], b["y1_lin"], b["CFL_ac_RK3"]
    M = y / y1
    c = P.cfg(P.CTL, tau_P=1e-6)
    eid = "O|n%d|y%s" % (n, A.ytag(y))
    e = {"entry_id": eid, "kind": "MARCH", "h_mult": M, "cfg": c, "nsteps": STEPS_O, "wave": True,
         "section": "E9 A-O", "label": "scheme O, sound wave n=%d y=%g" % (n, y)}
    row, extra = A.WK.run_march(cx, e)
    per = A.summarise_march(row, b["p0"])
    for p_, s in zip(per, row.get("steps") or []):
        p_["stalled"] = s.get("stalled")
    row.update({"n": n, "y_target": y, "y1_arnoldi": y1, "y1_lin": y1l, "M": M, "y_lin": M * y1l, "CFL_ac": M * cfl,
                "CFL_ac_RK3": cfl, "per_step": per, "extra": extra, "cfg_used": c})
    return row


def run_group(g):
    ents = dict(plan())[g]
    n = int(g[3:])
    if all(done(e) for e in ents) or not build_ok(n):
        return
    guard = float(os.environ.get("E9AO_GUARD_S", "19800"))
    tj = float(os.environ.get("E9AO_JOB_T0", time.time()))
    A._jax_imports()
    P = A.P
    for k, v in (("RESULTS_DIR", RES_O), ("ENTRIES_DIR", os.path.join(RES_O, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES_O, "histories")), ("STEPS_DIR", os.path.join(RES_O, "steps")),
                 ("ATTEMPTS_DIR", os.path.join(RES_O, "attempts")), ("CLAIMS_DIR", os.path.join(RES_O, "claims")),
                 ("LOGS_DIR", LOGS_O), ("PROGRESS_LOG", os.path.join(LOGS_O, "e8_redirect.log")),
                 ("STOP_FILE", os.path.join(RES_O, "STOP"))):
        setattr(P, k, v)                                   # E8 and Part A files never written
    assert P.CTL["scheme"] == "control" and P.CTL.get("w4", "const") == "const" and P.CTL["stop"] == "S0", P.CTL
    A.E.assert_l40s()
    try:
        cx = A.make_ctx("WAVEn%d" % n, A.GRID)             # reads Part A's state (results/partA/states), read-only
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not done(e):
                write(e, {"status": "error:context:%s" % type(ex).__name__, "error": A.E.short_error(ex),
                          "traceback": tb[-3000:]})
        return
    for e in ents:
        if done(e):
            continue
        if time.time() - tj > guard:
            log("guard reached before %s: leaving it to the successor job" % e)
            return
        log("start %s" % e)
        p = e.split("|")
        row = A.guarded(run_O, cx, n, float(p[2][1:].replace("p", ".")))
        row.setdefault("unit", cx.unit)
        write(e, row)
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--ready", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining())
    elif a.groups:
        print(" ".join(g for g, _ in plan()))
    elif a.ready:
        print(" ".join(ready()))
    else:
        run_group(a.group)


if __name__ == "__main__":
    main()
