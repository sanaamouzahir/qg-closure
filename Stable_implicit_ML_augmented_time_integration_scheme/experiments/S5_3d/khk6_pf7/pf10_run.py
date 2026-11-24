"""pf10_run.py -- ONE run of "HERM lock6 (exit rule on) + piece floor 1e-7" (NOT the lock; pf_lock.py) on a case of the locked
3-D conduction sweep (sweep10: TGV kappa0 0.2 / 0.252 / 0.317 / 0.4 / 0.8, KH kappa0 0.0336) through the SAME entry the
locked sweep's runs used, unchanged: hermlocked/hl_job10.py 'run' (-> run_cs -> cs16 cs_solver -> nof; arm herm_lock6, the
lock installed by hermlocked.patch_nof_core).  Before it, in memory only: hermlocked.install wrapped (piece floor 1e-7 right
after the lock install, asserted at build) and nof's declared overrides + 'piece_floor'.  An interrupted run folder named
by BN_KHK_FRESH_DIR is moved aside (kept) first (bn_khk.fresh_dir).  After the run, in the run folder: bn_lock.json
(bn_lock_run.live_settings of the live scheme: the comparator job's lock-audit fields) and bn_pf.json (build record, x64,
audit); rc 7 when the variant was not live as declared.  The child env is hl_job10.child10's (the sweep's own).
    <jax py> -B pf10_run.py run --case C --N n --arm herm_lock6 --out-root O [--max-steps k]
Folder: O/herm_lock6/<case>/N<NNNN>/plain[_smoke] (hl_driver.run_folder)."""
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
HLD = os.path.join(S5, "hermlocked")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (HLD, BNV, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
if SI not in sys.path:
    sys.path.append(SI)
import pf_lock as PF  # noqa: E402
from pf_run import x64_state  # noqa: E402

LABEL = "HERM lock6 (exit rule on) + piece floor 1e-7 (NOT the lock)"


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--case", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--arm", required=True, choices=("herm_lock6",))
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    import bn_khk
    bn_khk.fresh_dir()                                     # an interrupted folder moved aside (kept) before the rerun
    import hl_job10 as J10
    import hl_driver as D
    import bn_lock_run as BL
    D.code_paths()
    import nof_core as K
    PF.patch_lock_install(PF.PIECE_FLOOR_PF)
    PF.declare_pf_override(K)
    t0 = time.time()
    print("[pf10_run] %s: %s N %d" % (LABEL, a.case, a.N), flush=True)
    try:
        rc = J10.main(argv)
    except AssertionError as ex:
        print("[pf10_run] STOP: %s" % ex, flush=True)
        rc = 7
    d = D.run_folder(a.out_root, a.arm, a.case, a.N) + ("_smoke" if a.max_steps else "")
    rec = dict(label=LABEL, short="herm_lock6_pf1e-7", case=a.case, N=int(a.N), rc_hl_job10=rc, wall_s=time.time() - t0,
               piece_floor=PF.PIECE_FLOOR_PF, declared=list(PF.DECLARED), n_schemes_built=PF.STATE["n_built"],
               build_records=PF.STATE["records"], build_errors=PF.STATE["errors"], jax_enable_x64=x64_state(),
               env_JAX_ENABLE_X64=os.environ.get("JAX_ENABLE_X64"), entry="hermlocked/hl_job10.py run (sweep10's own)",
               utc=time.strftime("%FT%TZ", time.gmtime()))
    rec["ok"] = bool(PF.STATE["n_built"] >= 1 and not PF.STATE["errors"] and
                     all(r.get("ok") for r in PF.STATE["records"]) and rec["jax_enable_x64"] is True)
    if os.path.isdir(d):
        s = PF.STATE.get("last")
        lk = BL.live_settings(s) if s is not None else dict(ok=False, why="no scheme built")
        lk.update(use_nn1=False, twin_predictor="quintic_lock6", source="pf10_run (bn_lock_run.live_settings)")
        with open(os.path.join(d, "bn_lock.json"), "w") as fh:
            json.dump(lk, fh, indent=1, default=str)
        row = json.load(open(os.path.join(d, "row.json"))) if os.path.isfile(os.path.join(d, "row.json")) else {}
        ok_a, why_a = PF.audit_record(lk, rec, row)
        rec.update(audit_ok=ok_a, audit_why=why_a)
        with open(os.path.join(d, "bn_pf.json"), "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
    print("[pf10_run] %s N %d: rc %s; variant live %s (schemes %d, x64 %s)" % (a.case, a.N, rc, rec["ok"],
                                                                           PF.STATE["n_built"], rec["jax_enable_x64"]),
          flush=True)
    return 7 if not rec["ok"] else rc


if __name__ == "__main__":
    sys.exit(main())
