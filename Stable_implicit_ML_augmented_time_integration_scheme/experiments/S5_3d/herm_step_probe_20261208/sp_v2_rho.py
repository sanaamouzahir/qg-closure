"""sp_v2_rho.py -- D = dt_ref x rho(L_cond) at the DEVELOPED start state of one v2 case development (its setup record
only; no reference needed), with the solver's own exact heat Jacobian: the case's operators are rebuilt exactly as the
march builds them (ljc._make_ctx on the setup files -> ljc._ctx_at at the stored start state with the record's h_RK3
pinned; ljc.build_case's two calls), the law installed by sp_v2_chain for this --case, then sp_tg_run.power_rho on
cx.ops._jG (= the scheme's prob._jG, jaxfluids_heat.Prob3D) at the start state.
    sp_v2_chain.py entry sp_v2_rho.py --case L --root CASES_ROOT --dt-ref DT --out OUT.json
The 40-iteration value of the setup record (stiffness_start.lambda_diff, ljc's rule) is recorded beside it."""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
for _d in (os.path.join(S5, "nn2_inloop1", "cs16"), os.path.join(S5, "lean_two_jobs", "code"), os.path.join(S5, "code"),
           HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dt-ref", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t1 = time.time()
    import cs_case as CC
    import sp_tg_law as LW
    import sp_tg_run as RN
    ljc = CC.ljc
    CC.extend([a.case])
    CC._stack()                                     # the lean-job import chain (ltj -> ... -> nnj), as cs_case.setup's
    ljc._jax()
    import numpy as np
    import jax.numpy as jnp
    rec = ljc.load_record(a.root, a.case)
    if not (rec and rec.get("complete")):
        print("[sp_v2_rho] no complete setup record for %s under %s" % (a.case, a.root), flush=True)
        return 2
    d = os.path.dirname(rec["setup"]["files"]["case.json"]["path"])
    st = rec["start"]["path"]
    u = jnp.asarray(np.load(st))
    cx = ljc._make_ctx(a.case, d, ljc.SRC[a.case]["family"], rec["words"], heater=False)
    cx = ljc._ctx_at(cx, u, float(rec["t0"]), h_pin=float(rec["h_rk3"]))
    pw = RN.power_rho(cx.ops._jG, u, jnp, np)
    out = dict(case=a.case, rho=pw["rho"], D=a.dt_ref * pw["rho"], dt_ref=a.dt_ref, power=pw,
               rho40_setup_record=(rec.get("stiffness_start") or {}).get("lambda_diff"), t0=rec.get("t0"),
               h_rk3=rec.get("h_rk3"), window=rec.get("window"), start_path=st, start_sha256=sha_file(st),
               start_sha256_record=rec["start"].get("sha256"), law_state={k: v for k, v in LW.STATE.items()},
               spinup=dict(n=(rec.get("spinup") or {}).get("n"), wall_s=(rec.get("spinup") or {}).get("wall_s")),
               operator="cx.ops._jG at the stored start state, ops rebuilt by ljc._make_ctx + ljc._ctx_at (h pinned)",
               wall_s=time.time() - t1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    os.replace(a.out + ".tmp", a.out)
    print("[sp_v2_rho] %s rho %.6g D %.6g (40-its record %s)" % (a.case, out["rho"], out["D"], out["rho40_setup_record"]),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
