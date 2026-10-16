"""X4R / X4R2 offline RESCORE of checkpoint errors dropped by the 9-digit c rounding (v1, Opus code lane, 2026-10-16).

DEFECT (runner bookkeeping, not a scheme failure; INCIDENT_LOG 2026-10-16):
  X4_hem_novelty/scheme/code/x4_re31.py:374,385 and x4_re31_v2.py:430 record the checkpoint as
      c = round((t - t0) / h, 9)
  and e31_run_x4r.py:699 / e31_run_x4r2.py:704 (ref_path) accept a reference only if |c - round(c)| <= 1e-9.
  When the accumulated time t carries ~1e-12 of float drift, c rounds to e.g. 8999.999999999 (|c - 9000| = 1.000e-9
  in float64 > 1e-9), ref_path returns None, err = None, and the row's final_err = None with
  final_err_label = "not reached" although status = ok and the window end WAS reached (a wrong label: L010 class).
  Reproduced bit-exactly from the recorded t of RHEM|H1_128|x450|base (window end, unit 9000).

THIS TOOL never edits an entry.  It writes a sidecar results/<lane>/rescore/<entry>.rescore.json with every dropped
checkpoint re-scored against the SAME reference file at the integer unit, through the runner's OWN err_at (same norm,
same reference registry, same recon guard), from the state the runner saved at that checkpoint
(STATES/<entry>/u_<mtok(c)>.npy: window end always; every step on the hot bump / +allst).

Matching (integer units): unit = round(c); a step is DROPPED iff err is None, a state was in hand (step carries
state_saved, or is the window end / a regular step), |c - unit| <= MATCH_TOL (1e-6 >> the ~1e-9 rounding residue, <<
the smallest legitimate fraction M/2^k of any ramp / halving record) and |c - unit| > 1e-9 (the runner's test failed).
A record with an exactly integral c and err None is 'no_reference' (legitimate: no reference file at that unit).
Without halvings every regular step must sit at unit j_reg * M: asserted.

    python x4r2_rescore_v1.py --plan  [--lane R] [--glob 'RHEMP__*']   no jax: lists dropped checkpoints + state paths
    python x4r2_rescore_v1.py --apply [--lane R] [--glob 'RHEMP__*']   GPU job: re-scores, writes the sidecars
Exit 0 = nothing dropped or every drop re-scored; 2 = a dropped checkpoint has no saved state (UNRECOVERABLE: listed,
never silent); 3 = no GPU for --apply.
"""
import glob
import json
import math
import os
import sys

VERSION = "x4r2_rescore_v1"
MATCH_TOL = 1e-6
RUNNER_TOL = 1e-9                                       # e31_run_x4r*.ref_path's test, reproduced here


def unit_of(c):
    """Integer unit of a recorded checkpoint, or None if c is not within MATCH_TOL of an integer."""
    if c is None or not math.isfinite(c):
        return None
    u = int(round(c))
    return u if abs(c - u) <= MATCH_TOL else None


def runner_accepts(c):
    """The runner's ref_path tolerance test (e31_run_x4r2.py:704), verbatim."""
    return c is not None and not (abs(c - round(c)) > RUNNER_TOL)


def classify_entry(rec):
    """rec: an entry JSON (dict with entry_id, row).  Returns a list of dicts, one per step with err None."""
    eid, row = rec["entry_id"], rec.get("row") or {}
    steps = row.get("steps") or []
    M = row.get("M")
    out = []
    halved = bool(row.get("halvings"))
    nreg = 0
    for k, s in enumerate(steps):
        is_start = s.get("start") is not None
        if not is_start:
            nreg += 1
        c = s.get("c")
        u = unit_of(c)
        if not is_start and not halved and M is not None and u is not None:
            assert u == (nreg + 1) * M, (eid, s.get("j"), c, u, (nreg + 1) * M)    # interval 1 = the start
        if s.get("err") is not None:
            continue
        end = k == len(steps) - 1 and row.get("status") in ("ok", "ok_halved")
        d = {"j": s.get("j"), "c": c, "unit": u, "window_end": end, "start_record": is_start}
        if is_start and k < len(steps) - 1 and steps[k + 1].get("start") is not None:
            d["class"] = "no_state_by_design"            # intermediate start record (u_ None in _fin): never scored
        elif u is None:
            d["class"] = "not_a_unit"                    # fractional checkpoint (ramp / halving): no reference by design
        elif runner_accepts(c):
            d["class"] = "no_reference"                  # c integral and accepted: no reference file at that unit
        else:
            d["class"] = "dropped_by_rounding"
        out.append(d)
    return out


def _load_runner(lane):
    os.environ["E31_LANE"] = lane
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import e31_run_x4r2 as R31
    return R31


def state_path(R31, eid, c):
    return os.path.join(R31.STATES, eid.replace("|", "__"), "u_%s.npy" % R31.mtok(c))


def plan(lane, pat):
    R31 = _load_runner(lane)
    files = sorted(glob.glob(os.path.join(R31.ENT, pat + ".json")))
    rows = []
    for f in files:
        rec = json.load(open(f))
        if rec["entry_id"].split("|")[0] not in ("RHEM", "RHEMP"):
            continue                                     # x4_re31 / x4_re31_v2 record layout only
        for d in classify_entry(rec):
            if d["class"] != "dropped_by_rounding":
                continue
            p = state_path(R31, rec["entry_id"], d["c"])
            d.update(entry_id=rec["entry_id"], entry_file=f, state=p,
                     state_exists=(os.path.exists(p) if os.path.isdir(R31.POOL) else None))
            rows.append(d)
    return R31, files, rows


def apply(R31, rows):
    import numpy as np
    out_dir = os.path.join(R31.LRES, "rescore")
    os.makedirs(out_dir, exist_ok=True)
    by_entry = {}
    for d in rows:
        by_entry.setdefault(d["entry_id"], []).append(d)
    unrec = 0
    for eid, ds in sorted(by_entry.items()):
        kind, case, M, mode = R31.parse(eid)
        R31.REFMODE["legacy"] = False
        R31.RUN["recon"] = "UPWIND5"                     # x4_re31 / x4_re31_v2: linear upwind-5 only (no weno5z arm used)
        assert "weno5z" not in eid, eid
        if R31.setup_process(case) is None:
            print("== no GPU visible to JAX: nothing written", flush=True)
            return 3
        cx = R31.make_ctx31(case)
        res = []
        for d in ds:
            r = {k: d[k] for k in ("j", "c", "unit", "window_end", "state")}
            if not os.path.exists(d["state"]):
                r.update(err=None, status="UNRECOVERABLE:no_saved_state")
                unrec += 1
            else:
                a = np.load(d["state"])
                assert a.dtype == np.float64 and a.shape == tuple(cx.S.u.shape), (d["state"], a.dtype, a.shape)
                p = R31.ref_path(case, float(d["unit"]))
                e = R31.err_at(case, float(d["unit"]), R31.Z.jnp.asarray(a))
                r.update(err=e, ref=p, state_sha256=R31.sha_file(d["state"]),
                         status="rescored" if e is not None else "no_reference_at_unit")
            res.append(r)
        src = json.load(open(ds[0]["entry_file"]))
        row = src.get("row") or {}
        side = {"tool": VERSION, "tool_sha256": R31.sha_file(os.path.abspath(__file__)), "entry_id": eid,
                "entry_sha256": R31.sha_file(ds[0]["entry_file"]), "job_id": os.environ.get("SLURM_JOB_ID"),
                "defect": "c = round((t-t0)/h, 9) vs ref_path |c-round(c)| <= 1e-9 (INCIDENT_LOG 2026-10-16)",
                "rescored": res, "entry_final_err": row.get("final_err"),
                "entry_final_err_label": row.get("final_err_label")}
        endr = [r for r in res if r["window_end"]]
        if endr and endr[0].get("err") is not None:
            side["final_err"] = endr[0]["err"]
            side["final_err_unit"] = endr[0]["unit"]
            side["final_err_label"] = "at the window end (rescored offline, %s)" % VERSION
        R31.atomic_json(os.path.join(out_dir, eid.replace("|", "__") + ".rescore.json"), side)
        print("== %s: %s" % (eid, [(r["unit"], r["err"], r["status"]) for r in res]), flush=True)
    return 2 if unrec else 0


def main():
    a = sys.argv[1:]
    lane = a[a.index("--lane") + 1] if "--lane" in a else "R"
    pat = a[a.index("--glob") + 1] if "--glob" in a else "RHEM*__*"
    if "--plan" not in a and "--apply" not in a:
        sys.exit(__doc__)
    R31, files, rows = plan(lane, pat)
    print("== %s: %d entries scanned (%s), %d checkpoint(s) dropped by the c rounding" % (VERSION, len(files), pat,
                                                                                        len(rows)))
    for d in rows:
        print("   %s j=%s c=%r -> unit %s%s state %s (exists: %s)" % (d["entry_id"], d["j"], d["c"], d["unit"],
              " [WINDOW END]" if d["window_end"] else "", d["state"], d["state_exists"]))
    if "--apply" in a and rows:
        sys.exit(apply(R31, rows))
    sys.exit(2 if any(d["state_exists"] is False for d in rows) else 0)


if __name__ == "__main__":
    main()
