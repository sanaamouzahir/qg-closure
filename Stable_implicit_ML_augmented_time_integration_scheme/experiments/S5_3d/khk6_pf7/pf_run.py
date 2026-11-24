"""pf_run.py -- ONE run of the variant "HERM lock6 + piece floor 1e-7" (pf_lock.py; NOT the lock) through the SAME entry the
locked six-KH runs used, unchanged: benign_v1/bn_lock_run.run (-> hl_job10.run_cs -> cs16 cs_solver -> nof, the lock
installed by hermlocked.patch_nof_core; records hl_records/, bn_scalars.csv, bn_lock.json).  Before that call, in memory
only: hermlocked.install is wrapped (pf_lock.patch_lock_install: piece floor 1e-7 right after the lock install, asserted
at build) and nof's declared overrides get 'piece_floor' (pf_lock.declare_pf_override).  After the run: bn_pf.json in the
run folder (the build-time record, jax x64 state, the post-run audit); rc 7 when the variant was not live as declared.
Launched as a child of bn_khk.py 'entry' (the six KH labels registered in cs_case.CASES in memory, as the locked runs):
    <jax py> -B bn_khk.py entry pf_run.py run --config bn_config_khk.json --case C --N n --out-root O [--max-steps k]
Folder: O/herm_lock6/<case>/N<NNNN>/plain[_smoke] (bn_lock_run's own layout; O is the variant's own root)."""
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (BNV, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
if SI not in sys.path:
    sys.path.append(SI)
import pf_lock as PF  # noqa: E402


def x64_state():
    try:
        import jax
        return bool(jax.config.read("jax_enable_x64"))
    except Exception:                                           # noqa: BLE001
        try:
            import jax
            return bool(jax.config.jax_enable_x64)
        except Exception as ex:                                 # noqa: BLE001
            return "unknown: %s" % ex


def main(argv=None):
    import argparse
    import hashlib
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--config", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    cfg["_sha256"] = hashlib.sha256(open(a.config, "rb").read()).hexdigest()
    import bn_lock_run as BL                                    # its own sys.path set-up (hermlocked, benign_v1, SI)
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    PF.patch_lock_install(PF.PIECE_FLOOR_PF)
    PF.declare_pf_override(K)
    t0 = time.time()
    print("[pf_run] %s: %s N %d (piece floor %g; NOT the lock)" % (PF.LABEL, a.case, a.N, PF.PIECE_FLOOR_PF), flush=True)
    try:
        rc = BL.run(a, cfg)
    except AssertionError as ex:
        print("[pf_run] STOP: %s" % ex, flush=True)
        rc = 7
    d = BL.run_dir(a.out_root, a.case, a.N, a.max_steps)
    rec = dict(label=PF.LABEL, short=PF.SHORT, case=a.case, N=int(a.N), rc_bn_lock_run=rc, wall_s=time.time() - t0,
               piece_floor=PF.PIECE_FLOOR_PF, declared=list(PF.DECLARED), n_schemes_built=PF.STATE["n_built"],
               build_records=PF.STATE["records"], build_errors=PF.STATE["errors"], jax_enable_x64=x64_state(),
               env_JAX_ENABLE_X64=os.environ.get("JAX_ENABLE_X64"),
               install_wrapped=True, utc=time.strftime("%FT%TZ", time.gmtime()))
    rec["ok"] = bool(PF.STATE["n_built"] >= 1 and not PF.STATE["errors"] and
                     all(r.get("ok") for r in PF.STATE["records"]) and rec["jax_enable_x64"] is True)
    if os.path.isdir(d):
        lk = json.load(open(os.path.join(d, "bn_lock.json"))) if os.path.isfile(os.path.join(d, "bn_lock.json")) else {}
        row = json.load(open(os.path.join(d, "row.json"))) if os.path.isfile(os.path.join(d, "row.json")) else {}
        ok_a, why_a = PF.audit_record(lk, rec, row)
        rec.update(audit_ok=ok_a, audit_why=why_a)
        with open(os.path.join(d, "bn_pf.json"), "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
    print("[pf_run] %s N %d: rc %s; variant live %s (schemes %d, x64 %s)" % (a.case, a.N, rc, rec["ok"],
                                                                         PF.STATE["n_built"], rec["jax_enable_x64"]),
          flush=True)
    if not rec["ok"]:
        return 7
    return rc


if __name__ == "__main__":
    sys.exit(main())
