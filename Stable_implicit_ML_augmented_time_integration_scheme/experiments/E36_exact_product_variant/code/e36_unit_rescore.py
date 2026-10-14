"""Unit check of E31_lock_scheme/code/e31_rescore.py (laptop CPU, seconds): the WENO5-Z reference keys and the rescore
path on a synthetic lane.  A fake entry 'OURS|SLABprm_64|x1|base+weno5z+e36' with a saved end state u_400.npy and a fake
reference h4_000400.npy (both 5x64^3 float64) in temp folders; the entry's in-run error is computed with the production
norm (e8_scheme.Norm, JAX CPU, imported, not re-implemented).  Checks:
  1. refs() resolves SLABprm_64@WENO5Z / Q1a_128@WENO5Z with recon WENO5Z, keys SLABprm_64_wz / Q1a_128_wz;
  2. ref_path matches only under the WENO5Z arm (UPWIND5 -> None: no cross-f error);
  3. e31_rescore main() writes errs {'u@400': e} for the WENO entry; --verify mode against the in-run error
     (relative difference reported; tables accept <= 1e-12) for a WENO cell and a linear cell.
    python e36_unit_rescore.py
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
E8C = os.path.join(EXP, "E8_implicit_slope_first_march", "code")


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["E31_LANE"] = "R"
    sys.path.insert(0, E31C)
    import numpy as np
    import e31_run as R
    import e31_rescore as RS
    out = {}
    r = R.refs()
    out["refs"] = {k: r.get(k) for k in ("SLABprm_64@WENO5Z", "Q1a_128@WENO5Z")}
    assert r["SLABprm_64@WENO5Z"]["recon"] == "WENO5Z" and r["SLABprm_64@WENO5Z"]["key"] == "SLABprm_64_wz"
    assert r["Q1a_128@WENO5Z"]["recon"] == "WENO5Z" and r["Q1a_128@WENO5Z"]["key"] == "Q1a_128_wz"
    assert r["Q1a_128@WENO5Z"]["dir"].endswith("/E31/ref") and r["SLABprm_64@WENO5Z"]["dir"].endswith("/E31/DS/ref")
    tmp = tempfile.mkdtemp(prefix="e36_rescore_")
    rng = np.random.RandomState(3)
    uref = 1.0 + rng.rand(5, 64, 64, 64)
    u = uref + 1e-5 * rng.randn(5, 64, 64, 64)
    # fake reference folders for both arms
    for key in ("SLABprm_64_wz", "SLABprm_64"):
        os.makedirs(os.path.join(tmp, "ref", key))
        np.save(os.path.join(tmp, "ref", key, "h4_000400.npy"), uref)
    sys.path.insert(0, E8C)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import e8_scheme as S8
    e_jax = S8.Norm(jnp.asarray(uref))(jnp.asarray(u) - jnp.asarray(uref))
    e_np = RS.norm_err(u, uref)
    out["norm_numpy_vs_e8_scheme_Norm"] = {"jax_cpu": e_jax, "numpy": e_np, "bitwise": e_jax == e_np,
                                          "rel": abs(e_jax - e_np) / e_jax}
    # synthetic lane: entries + states, refs.json pointing at the temp folders
    lane_res = os.path.join(tmp, "results")
    ids = ["OURS|SLABprm_64|x1|base+weno5z+e36", "OURS|SLABprm_64|x1|base+e36+lin"]
    for eid in ids:
        os.makedirs(os.path.join(lane_res, "R", "entries"), exist_ok=True)
        json.dump({"entry_id": eid, "row": {"errs": {"400": e_jax}, "err_end": e_jax}},
                  open(os.path.join(lane_res, "R", "entries", eid.replace("|", "__") + ".json"), "w"))
        d = os.path.join(tmp, "states", "R", eid.replace("|", "__"))
        os.makedirs(d)
        np.save(os.path.join(d, "u_400.npy"), u)
    json.dump({"SLABprm_64@WENO5Z": {"dir": os.path.join(tmp, "ref"), "key": "SLABprm_64_wz", "recon": "WENO5Z",
                                     "src": "unit"},
               "SLABprm_64": {"dir": os.path.join(tmp, "ref"), "key": "SLABprm_64", "recon": "UPWIND5",
                              "src": "unit"}}, open(os.path.join(lane_res, "refs.json"), "w"))
    drv = ("import sys, os; sys.path.insert(0, %r); import e31_run as R; R.RES = %r; R.LRES = os.path.join(R.RES, 'R'); "
           "R.ENT = os.path.join(R.LRES, 'entries'); import e31_rescore as RS; RS.POOL_STATES = %r; "
           "RS.R = R; sys.argv = ['x', 'R'] + %r; RS.main()")
    res = {}
    for mode in ([], ["--verify"]):
        code = drv % (E31C, lane_res, os.path.join(tmp, "states"), mode + ids)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=dict(os.environ, E31_LANE="R"))
        res["verify" if mode else "write"] = {"rc": p.returncode, "out": p.stdout[-1500:], "err": p.stderr[-800:]}
    out["runs"] = res
    rs = [json.load(open(os.path.join(lane_res, "R", "rescore", e.replace("|", "__") + ".json"))) for e in ids]
    out["rescored"] = {e: x["errs"] for e, x in zip(ids, rs)}
    R.RUN["recon"] = "UPWIND5"
    ok = (all(abs(list(x["errs"].values())[0] - e_np) == 0.0 for x in rs)
          and rs[0]["recon_arm"] == "WENO5Z" and rs[1]["recon_arm"] == "UPWIND5"
          and res["verify"]["rc"] == 0 and res["write"]["rc"] == 0)
    out["PASS"] = bool(ok)
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "checks", "unit_rescore.json"), "w",
                        newline="\n"), indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
