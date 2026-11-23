"""bn_lock_run.py -- ONE stage A' run: plain HERM on the hermLOCKED lock6 twin (quintic predictor, exit rule B 19, start
tol 3e-10, exact estimate recorded) through the SAME production entries the stored lock runs used, unchanged:
  sweep labels (cs16 cases, incl. KH kappa0 0.0101)  hl_job10.run_cs  (cs_solver, as sweep10 / item 7's TGV 0.1)
  TGVL_64, KHr_64                                    hl_driver.run    (wp_solver, as campaign7 / item 7's KHr)
plus, record only, bn_herm's scalar recorder (inputs 19..25 per full-step pass k >= 1) with bn_herm_guard's finiteness
guard (a non-finite scalar or iterate aborts the run, last clean state kept, exit 9), and the run's live settings checked
against the config: flag set == hermlocked.FLAGS_LOCK6, predictor 'quintic', the exit rule installed, NO NN1
(config use_nn1 false; the scheme's predictor is not 'nn1' and carries no NN1 net) -> bn_lock.json; a mismatch = rc 7.
    <jax py> -B bn_lock_run.py run --config CFG --case C --N n --out-root O [--max-steps k]
Folder: O/herm_lock6/<case>/N<NNNN>/plain[_smoke] (nof's own) with nof's records, hl_records/, bn_scalars.csv,
bn_herm.json, bn_lock.json.  Env: the case's roots (bn_aprime.case_env), IL_REC_OFF=1, in-run pricing off."""
import argparse
import csv
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
HLD = os.path.join(S5, "hermlocked")
while SI in sys.path:                                        # integrators.* from THIS tree, first (as hl_driver):
    sys.path.remove(SI)                                      # the venv's editable install points at the home
sys.path.insert(0, SI)                                       # repo, which has no hermlocked.py (job 29901776)
for _d in (HLD, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import bn_herm as BH  # noqa: E402
import bn_herm_guard as G  # noqa: E402

ARM = "herm_lock6"
WP_CASES = ("TGVL_64", "KHr_64")


def run_dir(out_root, case, N, smoke):
    return os.path.join(out_root, ARM, case, "N%04d" % int(N), "plain" + ("_smoke" if smoke else ""))


def check_config(cfg):
    """(ok, why): the config's twin is the quintic lock6 and NN1 is off"""
    why = []
    if cfg.get("use_nn1") is not False:
        why.append("use_nn1 must be false (ruling 16)")
    if (cfg.get("twin") or {}).get("predictor") != "quintic_lock6":
        why.append("twin.predictor must be quintic_lock6")
    if (cfg.get("a_prime") or {}).get("flagset") != "lock6" or (cfg.get("a_prime") or {}).get("arm") != ARM:
        why.append("a_prime flagset / arm must be lock6 / herm_lock6")
    return (not why), why


def live_settings(sch):
    """the scheme's live lock settings (record + assert)"""
    from integrators.scheme import hermlocked as HL
    o = getattr(sch, "o", {}) or {}
    fl = getattr(sch, "hl_flags", None)
    tags = getattr(sch, "hl_tags", None) or {}
    nn1 = (o.get("pred") == "nn1") or (getattr(sch, "nn1_net", None) is not None) or (o.get("pred_net") is not None)
    rec = dict(flags=fl, flags_are_lock6=(dict(fl or {}) == dict(HL.FLAGS_LOCK6)), pred=o.get("pred"),
               pred_after_fallback=o.get("pred_after_fallback"), preset=o.get("preset"),
               exit_installed=bool(getattr(sch, "r4_exit_installed", False)), budget=tags.get("budget"),
               start_tol=o.get("start_tol"), nn1_used=bool(nn1), pass_net=getattr(sch, "pass_net", None) is not None)
    rec["ok"] = bool(rec["flags_are_lock6"] and rec["pred"] == "quintic" and rec["exit_installed"] and not nn1
                     and not rec["pass_net"])
    return rec


def write_bn(d, case, N, rc, t0, extra):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "bn_scalars.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=BH.COLS)
        w.writeheader()
        for r in BH.BOX["rows"]:
            w.writerow(r)
    with open(os.path.join(d, "bn_herm.json"), "w") as fh:
        json.dump(dict(case=case, N=N, rc=rc, wall_s=time.time() - t0, n_scalar_rows=len(BH.BOX["rows"]),
                       n_pass_events=BH.BOX["n_events"], hook_errors=BH.BOX["err"], guard_checked=G.GUARD["n_checked"],
                       entry="bn_lock_run (lock6 twin)", **extra), fh, indent=1, default=str)


def run(a, cfg):
    ok, why = check_config(cfg)
    if not ok:
        print("[bn_lock_run] REFUSED: %s" % why, flush=True)
        return 2
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    BH.make_hook = G.guarded(BH.make_hook)
    BH.install(K)                                     # record only: wraps nof_core.install (the pass recorder's)
    ns = argparse.Namespace(case=a.case, N=int(a.N), arm=ARM, out_root=a.out_root, max_steps=a.max_steps,
                            preset=D.PRESET, flags=None)
    d = run_dir(a.out_root, a.case, a.N, a.max_steps)
    t0 = time.time()
    gargv = ["run", "--case", a.case, "--N", str(int(a.N)), "--out", os.path.join(a.out_root, ARM)] + (
        ["--max-steps", str(int(a.max_steps))] if a.max_steps else [])
    try:
        if a.case in WP_CASES:
            D.CASES7.setdefault(a.case, dict(words="%s (census twin, lock6)" % a.case, new=False))
            rc = D.run(ns)
        else:
            import hl_job10 as J10
            J10.CASES10.setdefault(a.case, dict(words="%s (census twin, lock6)" % a.case, rungs=()))
            rc = J10.run_cs(ns)
    except G.BnNonFinite as ex:
        G.write_abort(gargv, ex, t0)
        return 9
    except D.Refused as ex:
        print("[bn_lock_run] REFUSED: %s" % ex, flush=True)
        return 2
    sch = BH.BOX["sch"]
    live = live_settings(sch) if sch is not None else dict(ok=False, why="no scheme built")
    live.update(config_sha256=cfg.get("_sha256"), use_nn1=cfg["use_nn1"], twin_predictor=cfg["twin"]["predictor"])
    with open(os.path.join(d, "bn_lock.json"), "w") as fh:
        json.dump(live, fh, indent=1, default=str)
    write_bn(d, a.case, int(a.N), rc, t0, dict(lock=live))
    print("[bn_lock_run] %s N %d rc %s: %d scalar rows, lock live ok %s" % (a.case, int(a.N), rc, len(BH.BOX["rows"]),
                                                                           live.get("ok")), flush=True)
    if not live.get("ok"):
        return 7
    return G.hook_error_rc(rc, BH.BOX["err"], d)          # nof's own acceptance (hl_job.nof_accept), not a literal set


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--config", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    import hashlib
    cfg = json.load(open(a.config))
    cfg["_sha256"] = hashlib.sha256(open(a.config, "rb").read()).hexdigest()
    return run(a, cfg)


if __name__ == "__main__":
    sys.exit(main())
