"""lk_herm_arm.py -- ONE locked-HERM run with the exit rule OFF (Sanaa 24 Nov): lock6 flags identical except exit_rule
false, plain HERM (no net), through the SAME production path as the exit-rule-on arm (bn_lock_run.py's: hl_job10.run_cs
-> cs_solver HERM plain, hermlocked.patch_nof_core with the arm's flag set, hermlocked_rec records -> hl_records/, the
bn_herm scalar recorder + bn_herm_guard NaN guard).  Additive: the flag set 'lock6_noexit' and the arm
'herm_lock6_noexit' are registered IN MEMORY beside the stock ones (hermlocked.FLAGSETS, hl_driver.ARMS7); bn_lock_run's
own functions (check_config, write_bn, the recorder / guard wiring) are reused; only the arm and the live-settings rule
differ.  Labels: 'HERM locked (exit rule on)' = bn_lock_run's herm_lock6; 'HERM locked (exit rule off)' = this one.
Folder: O/herm_lock6_noexit/<case>/N<NNNN>/plain[_smoke] with the same files as the exit-rule-on runs (nof's records,
hl_records/, bn_scalars.csv, bn_herm.json, bn_lock.json -- here with the exit-off live check).
    <jax py> -B lk_chain.py entry lk_herm_arm.py run --config CFG --case C --N n --out-root O [--max-steps k]
Exit: as bn_lock_run (0 ok, 2 refused, 6 unpriced, 7 live settings wrong, 9 NaN guard)."""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
HLD = os.path.join(S5, "hermlocked")
for _d in (HLD, BNV, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
while SI in sys.path:                     # the stamped tree FIRST (job 30414884: the venv's .pth put the HOME checkout
    sys.path.remove(SI)                   # ahead and `integrators` resolved from it)
sys.path.insert(0, SI)

ARM = "herm_lock6_noexit"
FLAGSET = "lock6_noexit"
LABEL = {"herm_lock6": "HERM locked (exit rule on)", ARM: "HERM locked (exit rule off)"}


def register():
    from integrators.scheme import hermlocked as HL
    import hl_driver as D
    if FLAGSET not in HL.FLAGSETS:
        HL.FLAGSETS[FLAGSET] = dict(HL.FLAGS_LOCK6, exit_rule=False)
    D.ARMS7.setdefault(ARM, ("HERM", FLAGSET))
    return HL, D


def live_settings(sch):
    """bn_lock_run.live_settings' record with the exit-OFF rule: flags == lock6 except exit_rule false, the exit rule
    NOT installed, quintic predictor, no net"""
    from integrators.scheme import hermlocked as HL
    import bn_lock_run as B
    rec = B.live_settings(sch)
    want = dict(HL.FLAGS_LOCK6, exit_rule=False)
    rec.update(arm=ARM, label=LABEL[ARM], flags_want=want, flags_are_lock6_noexit=(dict(rec.get("flags") or {}) == want))
    rec["ok"] = bool(rec["flags_are_lock6_noexit"] and rec["pred"] == "quintic" and not rec["exit_installed"] and
                     not rec["nn1_used"] and not rec["pass_net"])
    return rec


def run(a, cfg):
    import bn_lock_run as B
    ok, why = B.check_config(cfg)
    if not ok:
        print("[lk_herm_arm] REFUSED: %s" % why, flush=True)
        return 2
    register()
    import lk_chain as LKC
    from integrators.scheme import rhem3  # noqa: F401
    if not LKC.tree_guard("lk_herm_arm", require=LKC.TREE_MODS):
        return 7
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    B.BH.make_hook = B.G.guarded(B.BH.make_hook)
    B.BH.install(K)
    ns = argparse.Namespace(case=a.case, N=int(a.N), arm=ARM, out_root=a.out_root, max_steps=a.max_steps,
                            preset=D.PRESET, flags=None)
    d = os.path.join(a.out_root, ARM, a.case, "N%04d" % int(a.N), "plain" + ("_smoke" if a.max_steps else ""))
    t0 = time.time()
    gargv = ["run", "--case", a.case, "--N", str(int(a.N)), "--out", os.path.join(a.out_root, ARM)] + (
        ["--max-steps", str(int(a.max_steps))] if a.max_steps else [])
    try:
        import hl_job10 as J10
        J10.CASES10.setdefault(a.case, dict(words="%s (Lecoanet slab, exit rule off)" % a.case, rungs=()))
        rc = J10.run_cs(ns)
    except B.G.BnNonFinite as ex:
        B.G.write_abort(gargv, ex, t0)
        return 9
    except D.Refused as ex:
        print("[lk_herm_arm] REFUSED: %s" % ex, flush=True)
        return 2
    sch = B.BH.BOX["sch"]
    lv = live_settings(sch) if sch is not None else dict(ok=False, why="no scheme built")
    lv.update(config_sha256=cfg.get("_sha256"), use_nn1=cfg["use_nn1"], twin_predictor=cfg["twin"]["predictor"])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "bn_lock.json"), "w") as fh:
        json.dump(lv, fh, indent=1, default=str)
    B.write_bn(d, a.case, int(a.N), rc, t0, dict(lock=lv))
    print("[lk_herm_arm] %s N %d rc %s: %d scalar rows, exit-off live ok %s" % (a.case, int(a.N), rc,
                                                                               len(B.BH.BOX["rows"]), lv.get("ok")),
          flush=True)
    if not lv.get("ok"):
        return 7
    if B.BH.BOX["err"] and rc in (0, 6):
        return 8
    return rc


def main(argv=None):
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
    return run(a, cfg)


if __name__ == "__main__":
    sys.exit(main())
