"""wp_solvek.py -- the per-solve GMRES record of a run (work-precision job, 16 Nov; RECORD ONLY, nothing numerical).

Every shifted solve of the 3-D heat adapter appends one record to prob.solves (rhs/jaxfluids_heat.py: g 'r' | 'c',
vcycles = GMRES iterations k, nA_r0 = the warm guess's residual application, warm, tol, rel_true, wall_s); the drivers
swap that list out with prob.take() (between steps, after the start, at a failure).  install(prob) wraps take() of THIS
problem instance (an instance attribute; the class and every file unchanged) so each returned list is also kept here,
tagged with the take-call index; flush(prob) adds what is still in prob.solves at the end of the run.

Phase: the march3 drivers (nnj.run_arm) call take() once after the start ramp (on_start) and then once per step, so the
records of take-call 0 are the start's; check() verifies this against the run's start ledger (ledger_by_comp['start']
solve_r / solve_c) and the totals against the run ledger (solve_<k> count, gmres_it_<k> = sum k + sum nA_r0).
No jax import here."""
import csv
import json
import os

COLS = ("i", "take_call", "phase", "g", "k", "nA_r0", "warm", "warm_used", "tol", "rel_true", "wall_s")
_CAP = {"on": False, "recs": [], "calls": 0, "start_calls": 1}


def reset(start_calls=1):
    _CAP.update(on=True, recs=[], calls=0, start_calls=int(start_calls))


def _keep(lst):
    c = _CAP["calls"]
    for r in lst or []:
        _CAP["recs"].append((c, dict(r)))
    _CAP["calls"] = c + 1


def install(prob):
    """wrap take() of this problem instance (idempotent)"""
    if getattr(prob, "_wp_take", False):
        return prob
    o = prob.take

    def take():
        s = o()
        if _CAP["on"]:
            _keep(s)
        return s
    prob.take = take
    prob._wp_take = True
    return prob


def flush(prob):
    """the records still in prob.solves (never taken) -> kept as one last take-call (prob.solves left as it is)"""
    left = list(getattr(prob, "solves", None) or [])
    if _CAP["on"] and left:
        _keep(left)
    return len(left)


def rows(start_calls=None):
    sc = _CAP["start_calls"] if start_calls is None else int(start_calls)
    out = []
    for i, (c, r) in enumerate(_CAP["recs"]):
        out.append(dict(i=i, take_call=c, phase=("start" if c < sc else "run"), g=r.get("g"), k=int(r.get("vcycles") or 0),
                        nA_r0=int(r.get("nA_r0") or 0), warm=int(bool(r.get("warm"))),
                        warm_used=int(bool(r.get("warm_used"))), tol=r.get("tol"), rel_true=r.get("rel_true"),
                        wall_s=r.get("wall_s")))
    return out


def stop():
    _CAP["on"] = False


def check(rs, ledger, ledger_start=None):
    """the captured records against the ledger: per kind r / c, run (all) and start: count and sum k (+ nA_r0)"""
    out = dict(ok=True, items={})
    for kind in ("r", "c"):
        mine = [r for r in rs if r["g"] == kind]
        n_led = int((ledger or {}).get("solve_" + kind, 0) or 0)
        it_led = int((ledger or {}).get("gmres_it_" + kind, 0) or 0)
        it_mine = sum(r["k"] + r["nA_r0"] for r in mine)
        it = dict(n_records=len(mine), n_ledger=n_led, its_records=it_mine, its_ledger=it_led,
                  ok=(len(mine) == n_led and it_mine == it_led))
        if ledger_start is not None:
            ms = [r for r in mine if r["phase"] == "start"]
            ns_led = int(ledger_start.get("solve_" + kind, 0) or 0)
            is_led = int(ledger_start.get("gmres_it_" + kind, 0) or 0)
            is_mine = sum(r["k"] + r["nA_r0"] for r in ms)
            it.update(n_start_records=len(ms), n_start_ledger=ns_led, its_start_records=is_mine, its_start_ledger=is_led,
                      start_ok=(len(ms) == ns_led and is_mine == is_led))
            it["ok"] = it["ok"] and it["start_ok"]
        out["items"][kind] = it
        out["ok"] = out["ok"] and it["ok"]
    out["rule"] = ("records = prob.solves lists returned by take() (+ the untaken rest); count == ledger solve_<k>, "
                   "sum (k + nA_r0) == ledger gmres_it_<k>; start = take-call 0 vs ledger_by_comp['start']")
    return out


def write(d, rs, chk, name="solves_k"):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".csv")
    with open(p + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rs:
            w.writerow(r)
    os.replace(p + ".tmp", p)
    with open(os.path.join(d, name + "_check.json"), "w") as fh:
        json.dump(chk, fh, indent=1, default=str)
    return p


def read(d, name="solves_k"):
    p = os.path.join(d, name + ".csv")
    out = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            out.append(dict(r, k=int(r["k"]), nA_r0=int(r["nA_r0"]), take_call=int(r["take_call"])))
    return out
