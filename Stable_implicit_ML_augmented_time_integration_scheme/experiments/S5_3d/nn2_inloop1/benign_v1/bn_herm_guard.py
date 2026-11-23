"""bn_herm_guard.py -- bn_herm.py (UNCHANGED, imported) + a runtime FINITENESS GUARD on its scalar recorder (order 20 Nov,
KH kappa0 0.0101 census).  Read only: the guard never changes a number of the run.
  After bn_herm's own record-only hook has handled a full-step pass k >= 1, the guard checks that the row it appended
  has all seven scalars 19..25 finite AND that the pass iterate u is finite.  Clean -> u is kept (reference only, no
  copy) as the LAST CLEAN STATE.  Not clean -> the run is ABORTED: BnNonFinite (a BaseException, so no
  `except Exception` of the solver stack can swallow it) unwinds the run; this entry then writes, in the run folder,
      bn_scalars.csv     the rows recorded so far (bn_herm's columns; the offending row included, flagged in the json)
      bn_guard.json      what failed (step, solve, k, the row, which check), the last clean pass and its state file
      bn_last_clean_u.npy  the last clean pass iterate (np.save, sha256 in bn_guard.json)
      bn_herm.json       bn_herm's settings record, rc 9, aborted=true
  and, when BN_FINAL_MARK is set (the census pool's done/<task>.final), writes it so the pool never retries a
  deterministic abort.  Exit 9.  With no event non-finite the run is bn_herm's, byte for byte (same files, same rc).
The rhem3 pass loop rejects a non-finite iterate ('diverged' / 'rate_nonfinite') BEFORE pass_hook is called, so a
trip here means the recorder itself saw a non-finite value (census_3: 0 of 215,568 rows non-finite).
    <jax py> -B bn_herm_guard.py run --case C --N n --arm plain --out O --no-save --no-eps [--max-steps k]"""
import csv
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import bn_herm as BH  # noqa: E402  (pure python at import; its own sys.path set-up)

SC = ("ch19", "ch20", "ch21", "ch22", "ch23", "ch24", "ch25")
GUARD = dict(clean_u=None, clean_at=None, n_checked=0, tripped=None, xp=None)


class BnNonFinite(BaseException):
    """the guard's abort (BaseException: not caught by the solver stack's `except Exception`)"""


def _finite_u(u, xp):
    if u is None:
        return True
    if xp is None:
        import numpy as xp
    return bool(xp.all(xp.isfinite(u)))


def check_event(ev, n_before, xp=None):
    """called after bn_herm's hook on one event: returns None (not a guarded event, or clean) or raises BnNonFinite"""
    if ev.get("ev") != "pass" or ev.get("kind") != "full" or int(ev.get("k", 0)) < 1:
        return None
    rows = BH.BOX["rows"]
    row = rows[-1] if len(rows) > n_before else None
    bad_sc = [] if row is None else [c for c in SC if not (isinstance(row.get(c), float) and math.isfinite(row[c]))]
    fin_u = _finite_u(ev.get("u"), xp)
    GUARD["n_checked"] += 1
    if bad_sc or not fin_u:
        GUARD["tripped"] = dict(k=int(ev["k"]), step=None if row is None else row.get("step"),
                                solve=None if row is None else row.get("solve"), row_index=len(rows) - 1 if row else None,
                                row=row, nonfinite_scalars=bad_sc, u_finite=fin_u,
                                utc=time.strftime("%FT%TZ", time.gmtime()))
        raise BnNonFinite("non-finite %s at full-step pass k %d (row %s)" % (
            ",".join(bad_sc + ([] if fin_u else ["u"])), int(ev["k"]), GUARD["tripped"]["row_index"]))
    GUARD["clean_u"] = ev.get("u")
    GUARD["clean_at"] = dict(k=int(ev["k"]), row_index=len(rows) - 1 if row is not None else None,
                             step=None if row is None else row.get("step"), solve=None if row is None else row.get("solve"))
    return None


def guarded(make_hook0):
    """bn_herm.make_hook wrapped: its hook first (unchanged), then the guard"""
    def make_hook(sch, rec, r0):
        h0 = make_hook0(sch, rec, r0)
        try:
            xp = sch.p.xp
        except AttributeError:
            xp = None
        GUARD["xp"] = xp

        def hook(ev):
            n0 = len(BH.BOX["rows"])
            h0(ev)
            check_event(ev, n0, xp)
        return hook
    return make_hook


def accepted(d, rc):
    """nof's own acceptance of a run folder (hl_job.nof_accept, reused): rc 0 / 6, or rc 5 with 'cost priced' as the only
    failed smoke check.  rc-acceptance machine check (test_rc_accept.py, 93a2d0c3): never a literal copy of nof's set"""
    hl = os.path.join(os.path.dirname(os.path.dirname(CODE)), "hermlocked")
    if hl not in sys.path:
        sys.path.insert(1, hl)
    import hl_job as J
    return J.nof_accept(d, rc)[0]


def hook_error_rc(rc, err, d):
    """8 when the scalar recorder raised (err non-empty) on a run nof ACCEPTS (bn_herm's own check reads rc == 0 only,
    so an rc-6 production run with hook errors passed); else rc unchanged"""
    return 8 if (err and accepted(d, rc)) else rc


def run_dir(argv):
    case, N, out = BH._opt(argv, "--case"), int(BH._opt(argv, "--N")), BH._opt(argv, "--out")
    return os.path.join(out, case, "N%04d" % N, "plain" + ("_smoke" if BH._opt(argv, "--max-steps") else ""))


def write_abort(argv, ex, t0):
    import numpy as np
    d = run_dir(argv)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "bn_scalars.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=BH.COLS)
        w.writeheader()
        for r in BH.BOX["rows"]:
            w.writerow(r)
    st = dict(saved=False)
    if GUARD["clean_u"] is not None:
        p = os.path.join(d, "bn_last_clean_u.npy")
        np.save(p, np.asarray(GUARD["clean_u"]))
        with open(p, "rb") as fh:
            st = dict(saved=True, path=p, sha256=hashlib.sha256(fh.read()).hexdigest())
    g = dict(aborted=True, reason=str(ex), tripped=GUARD["tripped"], last_clean=GUARD["clean_at"], last_clean_state=st,
             n_checked=GUARD["n_checked"], n_scalar_rows=len(BH.BOX["rows"]), hook_errors=BH.BOX["err"],
             rule="bn_herm_guard: abort on a non-finite scalar 19..25 or pass iterate (order 20 Nov)")
    with open(os.path.join(d, "bn_guard.json"), "w") as fh:
        json.dump(g, fh, indent=1, default=str)
    with open(os.path.join(d, "bn_herm.json"), "w") as fh:
        json.dump(dict(case=BH._opt(argv, "--case"), N=int(BH._opt(argv, "--N")), rc=9, aborted=True,
                       wall_s=time.time() - t0, n_scalar_rows=len(BH.BOX["rows"]), n_pass_events=BH.BOX["n_events"],
                       hook_errors=BH.BOX["err"], guard="bn_guard.json"), fh, indent=1, default=str)
    mk = os.environ.get("BN_FINAL_MARK")
    if mk:
        os.makedirs(os.path.dirname(mk), exist_ok=True)
        with open(mk, "w") as fh:
            fh.write("final: bn_herm_guard abort (%s); not retried\n" % ex)
    print("[bn_herm_guard] ABORT %s -> %s" % (ex, os.path.join(d, "bn_guard.json")), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)      # bn_herm's argv: run --case ... (passed on unchanged)
    BH.make_hook = guarded(BH.make_hook)
    t0 = time.time()
    try:
        rc = BH.main(argv)
    except BnNonFinite as ex:
        write_abort(argv, ex, t0)
        return 9
    rc = hook_error_rc(rc, BH.BOX["err"], run_dir(argv))
    print("[bn_herm_guard] clean: %d guarded pass events, rc %s" % (GUARD["n_checked"], rc), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
