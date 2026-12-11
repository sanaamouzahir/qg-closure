"""sp_rho_present.py -- D_window of PRESENT 2-D / 3-D cases whose rho at the record-window start state was never measured
(retrain coverage gate, 10 Dec).  The probe's own run entry sp_tg_run.py (plain HERM lock6, law 'orig' = the census path,
unchanged), ONE step (--max-steps 1): its meta records rho(L_cond) by power iteration on the scheme's exact heat Jacobian at
the START state u0 = the stored state at c = 0 of the case's reference = the state the stage-1 records' window starts from
(the same rule as the probe runs that gave TG2 0.2 / 0.317 and the match runs of 0.4 / 0.8).  D_window = dt_ref x rho,
dt_ref = SPAN / 123.  Env per label = the config's own a_prime.case_roots entry (bn_aprime.case_env's rule).
    python -B sp_rho_present.py --out OUT --code-root ROOT [--labels 2:TG2k0p252_64 3:TGVL_64 3:TGVk0p1_64]
-> OUT/rho_present_2d3d.json"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sp_tg_cases as TC  # noqa: E402

DEFAULT = ("2:TG2k0p252_64", "3:TGVL_64", "3:TGVk0p1_64")
CHAIN = os.path.join(S5, "big1_tgv2d_20261203", "tg2_chain.py")
RUNPY = os.path.join(HERE, "sp_tg_run.py")
CLEAN = ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE", "LTJ_DUMP", "LTJ_MON", "FOC_LASTFIELD", "LTJ_JOB",
         "G10P_SRC_OUT", "G10P_SRC_WORK", "BN_FINAL_MARK", "BN_KHK_FRESH_DIR", "LK_TASK")
N_REF = 123
TOKEN = "@RUN@"                     # tg2_config.json writes the 2-D chain's RUN as @RUN@ (tg2_job substitutes it per run)


def run_roots(roots, lab, isdir=os.path.isdir):
    """job 32532583 fix: the 2-D config's case roots are templates ('@RUN@/cases'); @RUN@ -> the stored 2-D run that holds
    cases/<lab> (tg2_A_train or tg2_B_val; exactly one, else STOP).  Concrete (3-D) roots are returned unchanged."""
    if not any(TOKEN in v for v in roots.values()):
        return roots
    hits = [r for r in (TC.TG2_A, TC.TG2_B) if isdir(os.path.join(r, "cases", lab))]
    if len(hits) != 1:
        raise SystemExit("sp_rho_present: %s held by %d stored 2-D runs (%s); STOP" % (lab, len(hits), hits))
    return {k: v.replace(TOKEN, hits[0]) for k, v in roots.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--labels", nargs="*", default=list(DEFAULT))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = {}
    dt_ref = TC.SPAN / N_REF
    for item in a.labels:
        dim, lab = int(item.split(":")[0]), item.split(":")[1]
        cfgp = TC.config_path(a.code_root, dim)
        cfg = json.load(open(cfgp))
        roots = {k: v for k, v in cfg["a_prime"]["case_roots"][lab].items() if k != "path" and isinstance(v, str)}
        roots = run_roots(roots, lab)
        if roots.get("HL_PRICE_TABLE") and not os.path.isfile(roots["HL_PRICE_TABLE"]):
            roots.pop("HL_PRICE_TABLE")
        root = os.path.join(a.out, "runs")
        d = os.path.join(root, "herm_lock6", lab, "N%04d" % N_REF, "plain")
        env = {k: v for k, v in os.environ.items() if k not in CLEAN}
        env.update(roots)
        env.update(IL_REC_OFF="1", JAX_ENABLE_X64="1", LK_IDENTITY_DIR=os.path.join(a.out, "identity"), LK_TASK="rho_" + lab,
                   BN_KHK_FRESH_DIR=d)
        args = ["--dim", str(dim), "--case", lab, "--N", str(N_REF), "--out-root", root, "--config", cfgp, "--law", "orig",
                "--coef", "0.0", "--span", repr(TC.SPAN), "--tag", "rho_present", "--max-steps", "1"]
        cmd = ([sys.executable, "-B", CHAIN, "entry", RUNPY] if dim == 2 else [sys.executable, "-B", RUNPY]) + args
        t0 = time.time()
        with open(os.path.join(a.out, "run_%s.log" % lab), "ab") as fh:
            rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
        metas = [os.path.join(dp, "meta.json") for dp, _, fs in os.walk(os.path.join(root, "herm_lock6", lab))
                 if "meta.json" in fs]
        m = json.load(open(metas[0])) if metas else {}
        rho = m.get("rho_Lcond")
        res[lab] = dict(dim=dim, rc=rc, t0=m.get("t0"), rho_Lcond=rho, dt_ref=dt_ref,
                        D_window=(dt_ref * rho) if rho else None, meta=metas[0] if metas else None, wall_s=time.time() - t0,
                        roots=roots)
        print("%s dim %d rc %d t0 %s rho %s D_window %s" % (lab, dim, rc, m.get("t0"), rho, res[lab]["D_window"]), flush=True)
        json.dump(dict(rule="D_window = dt_ref x rho(L_cond) at the record-window start state (sp_tg_run meta, 1 step, law orig); "
                            "dt_ref = SPAN / 123", cases=res), open(os.path.join(a.out, "rho_present_2d3d.json"), "w"), indent=1)
    return 0 if all(v["rho_Lcond"] for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
