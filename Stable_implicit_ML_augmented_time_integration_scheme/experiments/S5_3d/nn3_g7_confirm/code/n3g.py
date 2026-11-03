"""n3g.py -- the 3-D NN3 (learned error estimate) confirmation job under the g7 rules (spec
experiments/S5_3d/spec/NN3_3D_G7_CONFIRM_spec.md v1, 2 Nov 2026; design and deviations: ../LOG.md).

Thin driver: nothing numerical of the scheme is written here (L004 / L009 / L011).  The number paths are reused:
  arms       nnj.run_arm (rhem3 RULES_G7 + its NaN guard, march3.march, start 'ramp1d') inside s5_run.cell (1 cold run
             + `repeats` timed runs), with the ft3d wiring (job 27564772: nnj.case_of(case, c_end), its windows / ladders
             (ft3d.ladder), the error in both norms at every reference point, the first non-finite observed state).
             Both arms: warm start 'off', fallback_schedule FALLBACK (default 'halves', Sanaa's 2 Nov strategy; plain
             Picard, no NN2: substep_net 'off').  ONE change between the arms: the estimate.
               exact    est 'exact' (the g7 scheme as it is)
               learned  est 'learned' (rhem3 option, rules g7 only), est_check 0 (the 1-D g7 NN3 run had no periodic
                        exact check), the net behind ml3d.g7.nn13_scheme.GuardedNet (a non-finite output -> e = e_bound,
                        counted); on the COLD run only est_shadow 'on': the exact estimate of every accepted step,
                        computed UNCOUNTED (record only, rhem3._uncounted).  The timed runs run without it; the row
                        checks that the cold run's ledger, pass counts and estimates equal the timed run's (the shadow is
                        inert: two independent runs, L008).
  training   the learned-estimate net, warm-started from the full-campaign net (best val 0.0053, weights sha256
             PARENT_SHA), on the existing 3-D estimate records with the EXACT estimate (EST_FILES: wle.FeatureSink rows,
             features3d.est_features + e_sharp of every accepted step; SLAB rows excluded, slab out of scope 30 Oct), with
             an under-estimate penalty (LOSS); pre-registered gate GATE on the held-out cells.
  cost       counts x unit prices (cost3d.cost_fields on the ft3d booking; job 27564772's L40S tables), the net at the
             arithmetic price (416 MAC + 32 tanh per call, ONE point per call).

    python -B n3g.py plan                                                               (no jax)
    <jax python> -B n3g.py train  --out OUT --data-root EXP --parent DIR
    <jax python> -B n3g.py run    --out OUT --case C --arm exact|learned [--repeats 2]
    python -B n3g.py report --out OUT --price-root DIR [--old-fullt OLDF]               (no jax)
Exit 0 ok; 1 an item failed (written as an .error.json row; the next one runs); 2 refused."""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"), os.path.join(S5, "cost_like_1d", "code"),
           os.path.join(S5, "fullT_group_meeting_plots_3d", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("S5_SOLVE_TOL", "1e-12")      # the g7 data lane's shifted-solve tolerance (as jobs 27564772 / hfa)

import ft3d as F  # noqa: E402  (module level: no jax)

CAMPAIGN = "nn3_g7_confirm_3d"
CASES = tuple(F.CASES)                               # KHr_64, TGVL_64, H1_64, Q1a_64, HOT_64 (job 27564772)
ARMS = ("exact", "learned")
ARM_WORDS = {"exact": "plain Picard, g7 rules, exact estimate",
             "learned": "plain Picard, g7 rules, learned estimate"}
FALLBACKS = ("halves", "ramp")
FALLBACK = os.environ.get("N3G_FALLBACK", "halves")
NET_NAME = "learned_estimate"                        # the folder name = the manifest name = the ledger key nn[...]
PARENT_SHA = "178fdd3994e0d13dc6755512ac17e26a24f8f0f1723d4ca38dc6d15d31b3e370"   # full_campaign_four_test_cases
#                                                    run_20261025 models/learned_estimate/weights.pkl (best val 0.0053)
# the training records (paths relative to the MAIN tree's experiments/; sha256 read on ORCD 2 Nov = the laptop copies)
_FC = "S5_3d/full_campaign_four_test_cases/run_20261025/json/estimate_data/"
EST_FILES = (
    _FC + "HOT_64_M50.json",
    _FC + "HOT_64_M100.json",
    _FC + "HOT_64_M200.json",
    _FC + "HOT_64_M400.json",
    _FC + "KHm_64_M2p5.json",
    _FC + "KHm_64_M5.json",
    _FC + "KHm_64_M10.json",
    _FC + "TGVm_64_M2p5.json",
    _FC + "TGVm_64_M5.json",
    _FC + "TGVm_64_M10.json",
    _FC + "KHr_64_M2p5.json",
    _FC + "KHr_64_M5.json",
    _FC + "KHr_64_M10.json",
    _FC + "TGVL_64_M2p5.json",
    _FC + "TGVL_64_M5.json",
    _FC + "TGVL_64_M10.json",
    _FC + "H1_64_M28p25.json",
    _FC + "H1_64_M56p5.json",
    _FC + "H1_64_M113.json",
    _FC + "Q1a_64_M16p75.json",
    _FC + "Q1a_64_M33p5.json",
    _FC + "Q1a_64_M67.json",
)
EST_SHA_FILE = os.path.join(CODE, "n3g_estdata.sha256")    # the pins (sha256sum format, paths as in EST_FILES)
# the split (PRE-REGISTERED 2 Nov, before any training): the full-campaign split minus the slab (out of scope, Sanaa
# 30 Oct); 64^3 only (3-D scope ruling 22 Oct: the 128^3 records are not used)
SPLIT = {"HOT_64": "train", "KHm_64": "train", "TGVm_64": "val",
         "KHr_64": "heldout", "TGVL_64": "heldout", "H1_64": "heldout", "Q1a_64": "heldout"}
EXCLUDED = {"SLABprm_64": "slab out of the 3-D scope (Sanaa 30 Oct: slab fully removed)",
            "HOT_128": "128^3 out of the 3-D scope (ruling 22 Oct: 64^3 only)"}
# the loss (PRE-REGISTERED): squared error on y = log10(e_sharp / e_bound), an under-estimate (y_hat < y) weighted
# LAMBDA_UNDER times.  Stated choice: the loss is on the RAW net output y_hat (smooth, as the parent's training), while
# the run-time estimate is e = e_bound 10^min(0, y_hat): the clip can only raise an estimate (never an under-estimate
# source); the gate is evaluated on the run-time formula.  Full batch Adam (deterministic: no shuffling, no dropout),
# the parent's input standardisation (mu, sd) kept, best epoch on the validation loss (same weighted loss), no weight
# decay.  best_epoch -1 = no epoch improved on the parent: recorded (retrained False) and warned, the gate still decides.
LOSS = dict(kind="asymmetric_squared_raw_output", lambda_under=10.0, lr=1e-3, epochs=3000, patience=600)
# the gate (PRE-REGISTERED): on EVERY held-out (case, M) cell, ratio r = learned / exact = 10^(min(0, y_hat) - y):
# share(r >= 0.5) >= 0.99 and min r >= 0.25; else the learned arm is not run
GATE = dict(ratio_min=0.5, share_min=0.99, ratio_floor=0.25)
_STATE = {"cold": False, "arm": None, "net": None, "cold_info": None, "cold_unorm": None}


class Refused(Exception):
    pass


def say(msg):
    print("[n3g %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def tag(x):
    return F.tag(x)


def _fin(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def wjson(path, obj):
    F.wjson(path, obj)


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_commit():
    p = os.path.join(SI, "DEPLOY_COMMIT.txt")
    return open(p).read().split()[0] if os.path.isfile(p) else None


def plan(_a=None):
    out = []
    for c in CASES:
        Ms, _Rs, cend = F.ladder(c)
        for arm in ARMS:
            for M in Ms:
                out.append((c, arm, float(M), cend))
    return out


# ------------------------------------------------------------------------------------------------ training (numpy part)
def _test_est():
    """laptop tests only: N3G_TEST_EST = a JSON {"files": [...], "pins": "<sha256sum file>"} replacing EST_FILES and the
    pin file (toy records); refused inside Slurm (never on a job)"""
    p = os.environ.get("N3G_TEST_EST")
    if not p:
        return None
    if os.environ.get("SLURM_JOB_ID"):
        raise Refused("N3G_TEST_EST is a laptop-test switch; it must not be set in a Slurm job")
    return load(p)


def est_files():
    t = _test_est()
    return tuple(t["files"]) if t else EST_FILES


def est_pins():
    """{relative path: sha256} from n3g_estdata.sha256 (every EST_FILES entry must be pinned)"""
    pins = {}
    t = _test_est()
    with open(t["pins"] if t else EST_SHA_FILE, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                h, rel = line.split(None, 1)
                pins[rel.strip().lstrip("*")] = h
    miss = sorted(set(est_files()) - set(pins))
    if miss:
        raise Refused("estimate records without a pin: %s" % miss[:3])
    return pins


def case_of_file(rel):
    b = os.path.basename(rel)
    return b[:b.index("_M")]


def load_est_rows(root, pins=None, files=None):
    """[(case, M, split, row)] of every usable estimate row (finite features and target), the file sha256 checked
    against its pin (refused on a mismatch); rows of EXCLUDED cases are refused (never read)"""
    pins = est_pins() if pins is None else pins
    out, counts = [], {}
    for rel in sorted(files or est_files()):
        c = case_of_file(rel)
        if c in EXCLUDED:
            raise Refused("%s: case %s is excluded (%s)" % (rel, c, EXCLUDED[c]))
        if c not in SPLIT:
            raise Refused("%s: case %s has no split" % (rel, c))
        p = os.path.join(root, rel)
        got = sha256_file(p)
        if got != pins[rel]:
            raise Refused("%s: sha256 %s, pinned %s" % (p, got, pins[rel]))
        d = load(p)
        if not str(d.get("status", "")).startswith("ok"):
            raise Refused("%s: status %s" % (p, d.get("status")))
        n_all, n_ok = 0, 0
        for r in d.get("rows", []):
            n_all += 1
            if r.get("y") is None or not all(_fin(v) for v in r["feats"]) or not _fin(r["y"]):
                continue
            n_ok += 1
            out.append((c, float(d["M"]), SPLIT[c], r))
        counts[rel] = dict(case=c, M=float(d["M"]), split=SPLIT[c], rows=n_all, usable=n_ok, sha256=got)
    return out, counts


def ratio_stats(log_ratio):
    """log_ratio = log10(learned / exact) per step; the gate quantities (numpy only)"""
    import numpy as np
    v = np.asarray(log_ratio, dtype=np.float64)
    if v.size == 0:
        return dict(n=0)
    r = 10.0 ** v
    return dict(n=int(v.size), share_ge_min=float(np.mean(r >= GATE["ratio_min"])), ratio_min=float(r.min()),
                ratio_median=float(np.median(r)), ratio_max=float(r.max()),
                share_under_2x=float(np.mean(r < 0.5)), share_under_4x=float(np.mean(r < 0.25)),
                median_log10_ratio=float(np.median(v)), rms_log10_ratio=float(np.sqrt(np.mean(v ** 2))))


def gate_cell(st):
    """True iff one held-out cell passes GATE (an empty cell fails: nothing verified, L026)"""
    return bool(st.get("n", 0) > 0 and st["share_ge_min"] >= GATE["share_min"] and st["ratio_min"] >= GATE["ratio_floor"])


def apriori(rows, yhat):
    """per (split, case, M): ratio stats of the run-time estimate e = e_bound 10^min(0, y_hat) against the exact one"""
    import numpy as np
    by, bad = {}, {}
    for (c, M, s, r), y_ in zip(rows, yhat):
        y_ = float(y_)
        if not math.isfinite(y_):                        # min(0, nan) would read as e = e_bound: counted, the cell fails
            bad[(s, c, M)] = bad.get((s, c, M), 0) + 1
            continue
        by.setdefault((s, c, M), []).append(min(0.0, y_) - float(r["y"]))
    out = []
    for key in sorted(set(by) | set(bad)):
        s, c, M = key
        st = ratio_stats(np.asarray(by.get(key, [])))
        st.update(split=s, case=c, M=M, n_nonfinite=int(bad.get(key, 0)))
        if s == "heldout":
            st["gate_pass"] = gate_cell(st) and st["n_nonfinite"] == 0
        out.append(st)
    return out


# ------------------------------------------------------------------------------------------------ training (jax part)
def asym_loss_np(yhat, y, lam):
    """the PRE-REGISTERED loss, numpy (tests; the jax loss is the same expression)"""
    import numpy as np
    yhat, y = np.asarray(yhat, np.float64), np.asarray(y, np.float64)
    w = np.where(yhat < y, lam, 1.0)
    return float(np.mean(w * (yhat - y) ** 2))


def train(a):
    import numpy as np
    from ml3d import models3d as M3D
    gp = os.path.join(a.out, "json", CAMPAIGN, NET_NAME, "gate.json")
    if os.path.exists(gp) and load(gp).get("complete"):
        say("train: done (%s)" % gp)
        return 0
    provenance(a, "train")
    rows, counts = load_est_rows(a.data_root)
    for rel, cn in sorted(counts.items()):
        say("  records %-22s %-8s M %-6g usable %d of %d" % (cn["case"], cn["split"], cn["M"], cn["usable"], cn["rows"]))
    if not a.parent:
        raise Refused("--parent required (the warm-start net)")
    psha = sha256_file(os.path.join(a.parent, M3D.WEIGHTS))
    want = getattr(a, "expect_parent_sha", None) or PARENT_SHA
    if psha != want:
        raise Refused("parent %s: weights sha256 %s, expected %s" % (a.parent, psha, want))
    parent = M3D.load_net(a.parent)
    if parent.kind != "N3":
        raise Refused("parent %s is a %s net" % (a.parent, parent.kind))
    mu, sd = np.asarray(parent.meta["mu"], np.float64), np.asarray(parent.meta["sd"], np.float64)

    def XY(sel):
        R = [x for x in rows if x[2] == sel]
        X = np.array([r["feats"] for _c, _M, _s, r in R], np.float64)
        Y = np.array([r["y"] for _c, _M, _s, r in R], np.float64)
        return R, ((X - mu) / sd).astype(np.float32), Y.astype(np.float32)
    Rt, Xt, Yt = XY("train")
    Rv, Xv, Yv = XY("val")
    if not len(Xt) or not len(Xv):
        raise Refused("empty train (%d) or validation (%d) set" % (len(Xt), len(Xv)))
    import jax
    import jax.numpy as jnp
    import optax
    mod = parent.module
    lam = float(LOSS["lambda_under"])

    def predict(p, X):
        return mod.apply({"params": p}, X)[:, 0]

    def loss(p, X, Y):
        yh = predict(p, X)
        w = jnp.where(yh < Y, lam, 1.0)
        return jnp.mean(w * (yh - Y) ** 2)
    tx = optax.adam(float(LOSS["lr"]))
    p = parent.params
    s = tx.init(p)

    @jax.jit
    def step(p, s, X, Y):
        l, g = jax.value_and_grad(loss)(p, X, Y)
        u, s = tx.update(g, s, p)
        return optax.apply_updates(p, u), s, l
    vl = jax.jit(loss)
    Xt_, Yt_, Xv_, Yv_ = (jnp.asarray(x) for x in (Xt, Yt, Xv, Yv))
    v0 = float(vl(p, Xv_, Yv_))
    best, best_ep, best_p, hist = v0, -1, p, [[-1, float(vl(p, Xt_, Yt_)), v0]]
    for ep in range(int(LOSS["epochs"])):
        p, s, l = step(p, s, Xt_, Yt_)
        v = float(vl(p, Xv_, Yv_))
        if not (math.isfinite(float(l)) and math.isfinite(v)):
            raise Refused("non-finite loss at epoch %d (train %r, val %r)" % (ep, float(l), v))
        if ep % 50 == 0 or ep == int(LOSS["epochs"]) - 1:
            hist.append([ep, float(l), v])
        if v < best:
            best, best_ep, best_p = v, ep, p
        elif ep - best_ep > int(LOSS["patience"]):
            hist.append([ep, float(l), v])
            break
    parent.params = best_p
    d = os.path.join(a.out, "models", NET_NAME)
    M3D.save_net(d, parent, dict(kind="N3", arch="mlp", cin=9, cout=1, features=parent.meta.get("features"),
                                 mu=mu.tolist(), sd=sd.tolist(), macs=parent.meta["macs"], tanh=32,
                                 target="log10(e_sharp/e_bound)", n_train=int(len(Xt)), n_val=int(len(Xv)),
                                 best_val=float(best), best_epoch=int(best_ep), val_parent=float(v0), history=hist,
                                 loss=LOSS, split=SPLIT, excluded=EXCLUDED, parent_sha256=psha, parent_dir=a.parent,
                                 campaign=CAMPAIGN, complete=True))
    net = M3D.load_net(d)
    wsha = sha256_file(os.path.join(d, M3D.WEIGHTS))
    allX = ((np.array([r["feats"] for _c, _M, _s, r in rows], np.float64) - mu) / sd).astype(np.float32)
    y_new = np.asarray(predict(net.params, jnp.asarray(allX)), np.float64)
    y_par = np.asarray(predict(M3D.load_net(a.parent).params, jnp.asarray(allX)), np.float64)
    # L003: the saved / reloaded net through the scheme's own entry point (infer) = the training forward
    i0 = int(np.argmax(np.abs(y_new)))
    y_inf = float(np.asarray(net.infer(allX[i0])).ravel()[0])
    if not abs(y_inf - y_new[i0]) <= 1e-5 * max(1.0, abs(y_new[i0])):
        raise Refused("reloaded net infer %r != training forward %r" % (y_inf, y_new[i0]))
    A_new, A_par = apriori(rows, y_new), apriori(rows, y_par)
    held = [x for x in A_new if x["split"] == "heldout"]
    ok = bool(held) and all(x["gate_pass"] for x in held)
    rec = dict(campaign=CAMPAIGN, gate=GATE, loss=LOSS, split=SPLIT, excluded=EXCLUDED, records=counts,
               n_rows_by_case={c: sum(1 for x in rows if x[0] == c) for c in sorted({x[0] for x in rows})},
               apriori_retrained=A_new, apriori_parent=A_par, gate_pass=ok,
               gate_failed_cells=[(x["case"], x["M"]) for x in held if not x["gate_pass"]],
               net_dir=d, weights_sha256=wsha, parent_sha256=psha, best_val=float(best), best_epoch=int(best_ep),
               val_parent=float(v0), retrained=bool(best_ep >= 0), code_commit=code_commit(),
               job=os.environ.get("SLURM_JOB_ID"), complete=True)
    if best_ep < 0:
        say("WARNING: no epoch improved the validation loss on the parent: the saved net IS the parent (recorded)")
    wjson(gp, rec)
    write_gate_md(a.out, rec)
    for x in held:
        say("  gate %-8s M %-6g n %3d  share r>=0.5 %.3f  min r %.3f  -> %s" % (x["case"], x["M"], x["n"],
                                                                             x["share_ge_min"], x["ratio_min"],
                                                                             "pass" if x["gate_pass"] else "FAIL"))
    say("train: best val %.4g at epoch %d (parent %.4g); gate %s; weights %s" % (best, best_ep, v0,
                                                                              "PASS" if ok else "FAIL", wsha))
    return 0


def write_gate_md(out, rec):
    p = os.path.join(out, "md", "ESTIMATE_GATE.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    g = lambda x, f="%.3f": (f % float(x)) if _fin(x) else "-"   # noqa: E731
    L = ["# Learned estimate: retrained net, a-priori, every (set, case, M)", "",
         "Ratio r = learned / exact estimate per accepted step (run-time formula e = e_bound 10^min(0, net)). Gate "
         "(pre-registered): on every held-out cell share(r >= %.2f) >= %.2f and min r >= %.2f. Result: %s." % (
             GATE["ratio_min"], GATE["share_min"], GATE["ratio_floor"], "PASS" if rec["gate_pass"] else "FAIL"), "",
         "Records per case (slab excluded): " + ", ".join("%s %d" % kv for kv in sorted(rec["n_rows_by_case"].items())),
         "", "| net | set | case | M | n | share r >= 0.5 | min r | median r | under 2x | under 4x | gate |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm, A in (("retrained", rec["apriori_retrained"]), ("parent", rec["apriori_parent"])):
        for x in A:
            L.append("| %s | %s | %s | %g | %d | %s | %s | %s | %s | %s | %s |" % (
                nm, x["split"], x["case"], x["M"], x["n"], g(x.get("share_ge_min")), g(x.get("ratio_min")),
                g(x.get("ratio_median")), g(x.get("share_under_2x")), g(x.get("share_under_4x")),
                ("pass" if x.get("gate_pass") else "FAIL") if "gate_pass" in x else "-"))
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ provenance
def provenance(a, what):
    """every loaded repository module (path, sha256, inside the stamped tree or not) -> json/<campaign>/provenance; with
    N3G_MAIN_ROOT set (the job): a loaded module listed in N3G_MAINALL / N3G_MAINCHAIN (the main-tree E31 runner chain,
    shas read on ORCD, also sha-gated by n3g.slurm) whose sha256 differs is REFUSED; an unlisted outside-tree module is
    recorded (refused with N3G_MAINALL_STRICT=1).  The hfa job's rule (2 Nov)."""
    root = os.path.normcase(os.path.realpath(SI))
    mods, outside = [], []
    for nm, m in sorted(list(sys.modules.items())):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        lf = os.path.normcase(os.path.realpath(f)).replace("\\", "/")
        if not any(x in lf for x in ("/integrators/", "/experiments/", "/ml3d/")) or "site-packages" in lf:
            continue
        inside = os.path.normcase(os.path.realpath(f)).startswith(root + os.sep)
        mods.append(dict(module=nm, path=f, sha256=sha256_file(f), inside_tree=inside))
        if not inside:
            outside.append(f)
    mroot = os.environ.get("N3G_MAIN_ROOT")
    want, bad, unlisted = {}, [], []
    if mroot:
        for pth in (os.environ.get("N3G_MAINALL"), os.environ.get("N3G_MAINCHAIN")):
            if pth:
                with open(pth, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            h_, rel_ = line.split(None, 1)
                            want[os.path.normcase(os.path.realpath(os.path.join(mroot, rel_.strip().lstrip("*"))))] = h_
        for m in mods:
            k = os.path.normcase(os.path.realpath(m["path"]))
            if k in want:
                m["gated_sha256"] = want[k]
                if want[k] != m["sha256"]:
                    bad.append(m["path"])
            elif not m["inside_tree"]:
                unlisted.append(m["path"])
    rec = dict(what=what, tree=SI, n_modules=len(mods), modules=mods, outside_tree=outside, mismatch=bad,
               outside_unlisted=unlisted, main_root=mroot, S5_EXPERIMENTS=os.environ.get("S5_EXPERIMENTS"),
               code_commit=code_commit(), job=os.environ.get("SLURM_JOB_ID"), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                                 time.gmtime()))
    wjson(os.path.join(a.out, "json", CAMPAIGN, "provenance", "%s.json" % what), rec)
    if bad:
        raise Refused("main-tree module(s) changed since the gate: %s" % bad[:3])
    if unlisted:
        msg = "module(s) loaded from outside the stamped tree, not in the main-tree manifest: %s" % unlisted[:3]
        if os.environ.get("N3G_MAINALL_STRICT") == "1":
            raise Refused(msg)
        say("WARNING (recorded in provenance/%s.json): %s" % (what, msg))
    return rec


# ------------------------------------------------------------------------------------------------ the arms
_WIRED = {"done": False}


def wire(fallback):
    """process-level wiring (once): nnj.scheme builds every rhem3 of this process with warm start 'off', the fallback
    schedule, substep_net 'off' and the arm's estimate options; nnj.compact_step keeps the estimate fields of every step
    (record only)"""
    import nnj as NJ
    if _WIRED["done"]:
        return
    orig, orig_cs = NJ.scheme, NJ.compact_step

    def scheme_n3g(case, **kw):
        opts = dict(kw.pop("opts", None) or {})
        opts.update(warm_start="off", fallback_schedule=fallback, substep_net="off")
        if _STATE["arm"] == "learned":
            opts.update(est="learned", est_check=0, est_shadow=("on" if _STATE["cold"] else "off"))
            kw["est_net"] = _STATE["net"]
        elif _STATE["arm"] == "exact":
            opts.update(est="exact")
        else:
            raise Refused("scheme built outside an arm (state %r)" % _STATE["arm"])
        return orig(case, opts=opts, **kw)

    def compact_n3g(r):
        c = orig_cs(r)
        c.update(est_used=r.get("est_used"), e_prev_kind=r.get("e_prev_kind"), e_exact_shadow=r.get("e_exact_shadow"),
                 e_bound=r.get("e_bound"))
        if _STATE["arm"] == "exact" and not r.get("substep_fallback"):   # the exact scheme's record is unchanged: the
            c.update(est_used="exact", e_prev_kind=("exact_first" if r.get("first") else "exact"))   # kind is the arm's
        if r.get("substep_fallback") and r.get("g7_attempts") is not None:     # the rejected attempts of a fallback step
            c["attempts"] = [{"attempt": at.get("attempt"), "reason": at.get("reason"), "e_prev": at.get("e_prev"),
                              "thr": at.get("thr"), "passes": at.get("passes")} for at in r["g7_attempts"]]
        return c
    NJ.scheme, NJ.compact_step = scheme_n3g, compact_n3g
    _WIRED["done"] = True


def gate_for_learned(out, net_dir):
    """the learned arm runs only after a PASSED gate on THESE weights (sha of the gate record = the net folder's)"""
    gp = os.path.join(out, "json", CAMPAIGN, NET_NAME, "gate.json")
    if not os.path.exists(gp):
        raise Refused("no gate record %s (train first)" % gp)
    g = load(gp)
    if g.get("complete") is not True or g.get("gate_pass") is not True:
        raise Refused("gate not passed (%s): the learned arm is not run (spec item 2)" % g.get("gate_failed_cells"))
    from ml3d import models3d as M3D
    wsha = sha256_file(os.path.join(net_dir, M3D.WEIGHTS))
    if wsha != g["weights_sha256"]:
        raise Refused("net %s: weights sha256 %s, the gate passed %s" % (net_dir, wsha, g["weights_sha256"]))
    m = M3D.load_manifest(net_dir)
    if m.get("complete") is not True or m.get("kind") != "N3" or m.get("name") != NET_NAME:
        raise Refused("net %s: manifest not a complete N3 %s" % (net_dir, NET_NAME))
    return wsha, g


def shadow_inert(cold, timed):
    """the cold run (shadow on) and a timed run (shadow off) must agree on every count and decision: ledger, counters
    (n_est_check / n_NN / n_actions / n_pass ...), passes per step, the estimates and the end state (L008: two runs)"""
    bad = []
    if cold is None or timed is None:
        return ["missing run info"]
    if cold.get("ledger") != timed.get("ledger"):
        bad.append("ledger")
    if cold.get("ledger_by_comp") != timed.get("ledger_by_comp"):
        bad.append("ledger_by_comp")
    cc = {k: v for k, v in (cold.get("counters") or {}).items()}
    tc = {k: v for k, v in (timed.get("counters") or {}).items()}
    if cc != tc:
        bad.append("counters %s" % sorted(k for k in set(cc) | set(tc) if cc.get(k) != tc.get(k))[:5])
    if cold.get("passes_per_step") != timed.get("passes_per_step"):
        bad.append("passes_per_step")
    if cold.get("e_est") != timed.get("e_est"):
        bad.append("e_est")
    if cold.get("nsubfb") != timed.get("nsubfb"):
        bad.append("nsubfb")
    return bad


def run(a):
    import nnj as NJ
    S5R = NJ.S5R
    if a.arm not in ARMS:
        raise Refused("arm %r (offered %s)" % (a.arm, ARMS))
    if FALLBACK not in FALLBACKS:
        raise Refused("N3G_FALLBACK %r (offered %s)" % (FALLBACK, FALLBACKS))
    if a.case not in CASES and not a.Ms:
        raise Refused("case %s is not in the scope %s" % (a.case, CASES))
    if a.Ms:
        Ms, cend = [float(x) for x in a.Ms.split(",")], int(a.cend)
    else:
        Ms, _Rs, cend = F.ladder(a.case)
    net, wsha, net_cost = None, None, None
    if a.arm == "learned":
        if int(a.repeats) < 1:
            raise Refused("the learned arm needs repeats >= 1 (the shadow-inert check compares the cold run with a "
                          "timed run)")
        net_dir = a.net or os.path.join(a.out, "models", NET_NAME)
        wsha, _g = gate_for_learned(a.out, net_dir)
        from ml3d import models3d as M3D
        from ml3d.g7 import nn13_scheme as NS
        net = NS.GuardedNet(M3D.load_net(net_dir), "n3")
        net_cost = dict(macs=int(net.meta["macs"]), tanh=int(sum(M3D.MLP_HIDDEN)), points_per_call=1)
        if int(net.meta.get("tanh", net_cost["tanh"])) != net_cost["tanh"]:
            raise Refused("net %s: manifest tanh %s != the MLP's hidden width sum %d" % (net_dir, net.meta.get("tanh"),
                                                                                     net_cost["tanh"]))
    wire(FALLBACK)
    _STATE.update(arm=a.arm, net=net)
    case = NJ.case_of(a.case, cend)
    cend = int(round(float(case.spec["cend"])))
    if case.ref_state(cend) is None:
        raise Refused("no reference at T = t0 + %d h_RK3 for %s" % (cend, a.case))
    prov = provenance(a, "run__%s__%s" % (a.case, a.arm))
    rel, first = {}, [None]
    err_scheme = case.err

    def err_both(c, u):
        e = err_scheme(c, u)
        if e is not None:
            ur = case.ref_state(c)
            if ur is not None:
                rel[int(round(c))] = F.rel_l2(u, ur)
        return e
    case.err = err_both
    key = "n3g_" + a.arm
    NJ.ARM_NETS[key] = (None, None)                      # no pass net, no learned start: plain Picard
    NJ.ARM_WORDS[key] = ARM_WORDS[a.arm]

    def runner(c_, M_, obs=None):
        cold = obs is not None
        _STATE["cold"] = cold
        obs2 = None
        if cold:
            def obs2(t, u):
                if first[0] is None and not F._finite(u):
                    first[0] = float(t)
                obs(t, u)
        try:
            out = NJ.run_arm(c_, M_, key, {}, obs=obs2)
        finally:
            _STATE["cold"] = False
        if cold:
            import numpy as np
            _STATE["cold_info"] = out[3]
            _STATE["cold_unorm"] = float(np.asarray(c_.prob.norm(out[0])))
        else:
            import numpy as np
            _STATE["timed_unorm"] = float(np.asarray(c_.prob.norm(out[0])))
        return out
    sname = "rhem3_" + key
    S5R.RUNNERS[sname] = runner
    rc = 0
    for M in Ms:
        final = os.path.join(a.out, "json", CAMPAIGN, "cells", a.arm, "%s_M%s.json" % (a.case, tag(M)))
        if os.path.exists(final) and load(final).get("complete") is True:
            continue
        rel.clear()
        first[0] = None
        _STATE.update(cold_info=None, cold_unorm=None, timed_unorm=None)
        nf0 = int(getattr(net, "n_nonfinite", 0))
        t0 = time.time()
        try:
            row = S5R.cell(case, sname, M, int(a.repeats))
            cold_cs = NJ._DIAG.pop((key, case.name, float(M)), None)
            so = row.get("scheme_options") or {}
            want = dict(warm_start="off", fallback_schedule=FALLBACK, substep_net="off", rules="g7",
                        est=("learned" if a.arm == "learned" else "exact"))
            badopt = {k: so.get(k) for k, v in want.items() if so.get(k) != v}
            if a.arm == "learned" and int(so.get("est_check", -1)) != 0:
                badopt["est_check"] = so.get("est_check")
            if badopt:
                raise Refused("row scheme options %s, want %s" % (badopt, want))
            # cold run vs timed run (both arms; L008, two runs): every count, decision and the end state equal.  In the
            # learned arm the cold run carries the record-only shadow: the check proves it inert; in the exact arm it is
            # the determinism control (a learned-arm failure is attributable only if the exact arm passes)
            inert = shadow_inert(_STATE["cold_info"], row) if int(a.repeats) >= 1 else ["no timed run (repeats 0)"]
            if int(a.repeats) >= 1 and _STATE.get("cold_unorm") != _STATE.get("timed_unorm"):
                inert.append("end-state norm cold %r vs timed %r" % (_STATE.get("cold_unorm"), _STATE.get("timed_unorm")))
            row["cold_equals_timed"] = not inert
            row["cold_vs_timed_failures"] = inert
            row["steps_log_cold"] = cold_cs
            if a.arm == "learned":
                if so.get("est_shadow") != "off":
                    raise Refused("the timed run carried est_shadow %r (must be 'off')" % so.get("est_shadow"))
                row["shadow_inert"] = not inert
                row["shadow_inert_failures"] = inert
                row["est_ratio"] = est_ratio_of(cold_cs)
                row["n_shadow_nan"] = sum(1 for s_ in cold_cs or [] if s_.get("est_used") == "learned" and
                                          not _fin(s_.get("e_exact_shadow")))
                row["nn_nonfinite"] = int(getattr(net, "n_nonfinite", 0)) - nf0      # this cell, cold + timed runs
                row["compile_s_note"] = ("cold wall - timed wall; the cold run also computes the record-only shadow, "
                                         "so this over-states the compile time")
            cT = row.get("c_T")
            cT = int(round(cT)) if _fin(cT) and abs(cT - round(cT)) < 1e-6 else None
            row.update(errors_rel_l2={str(k): v for k, v in sorted(rel.items())},
                       err_T_rel_l2=rel.get(cT) if cT is not None else None, err_T_scheme_norm=row.get("err_T"),
                       t_first_nonfinite=first[0], blowup=F.blowup_of(row, first[0]))
            # the error at T is measured on the cold run: with the shadow not proven inert it is not trusted
            row["complete"] = bool(a.arm != "learned" or row["shadow_inert"])
            if not row["complete"]:
                row["status"] = "error:shadow_not_inert"
                rc = 1
        except Refused:
            raise
        except Exception as ex:                           # noqa: BLE001
            row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
                   "traceback": traceback.format_exc()[-5000:], "complete": False}
            rc = 1
        import c3d as C
        row.update(case=a.case, arm=a.arm, arm_words=ARM_WORDS[a.arm], M=M, campaign=CAMPAIGN, fallback=FALLBACK,
                   net=(dict(dir=os.path.abspath(a.net or os.path.join(a.out, "models", NET_NAME)), sha256=wsha,
                             **net_cost) if a.arm == "learned" else None),
                   code_commit=code_commit(), job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"),
                   device=C.device(), solve_tol=os.environ.get("S5_SOLVE_TOL"), provenance_modules=prov["n_modules"],
                   path="nnj.run_arm inside s5_run.cell (ft3d wiring), n3g estimate options")
        bad = not row.get("complete")
        wjson(final.replace(".json", ".error.json") if bad else final, row)
        say("%s %s dt %.4g: %s  rel l2 at T %s  scheme norm %s  fallbacks %s  shadow inert %s  (%.0f s)" % (
            a.case, a.arm, M * case.h, row.get("status"), row.get("err_T_rel_l2"), row.get("err_T"), row.get("nsubfb"),
            row.get("shadow_inert"), time.time() - t0))
    return rc


def est_ratio_of(steps):
    """learned / exact (record-only shadow) per accepted formula step of the cold run: the gate's statistics online"""
    lr = []
    for s in steps or []:
        e, x = s.get("e_est"), s.get("e_exact_shadow")
        if s.get("est_used") == "learned" and _fin(e) and _fin(x) and float(x) > 0 and float(e) > 0:
            lr.append(math.log10(float(e) / float(x)))
    st = ratio_stats(lr)
    st["gate_rule_online"] = gate_cell(st) if st.get("n") else None
    return st


# ------------------------------------------------------------------------------------------------ decisions (no jax)
def decision_flips(steps):
    """per accepted formula step of the learned arm's cold run: would the exact estimate have changed a stop decision on
    THIS step's recorded passes?  e_exact_prev = the previous formula step's record-only exact estimate (a first step
    uses the exact first-step estimate: no flip possible).  For every attempt, pass by pass, stop_learned = bound <=
    theta e_learned (= the recorded thr), stop_exact = bound <= theta e_exact; the first pass where they differ is the
    flip ('early' = the learned estimate stopped where the exact one would not; 'late' = the reverse).  A floor stop
    (|D| <= tol) does not depend on the estimate (never a flip).  Returns the list of flips + counts."""
    flips, n_cmp, prev = [], 0, None
    for i, s in enumerate(steps or []):
        kind = s.get("e_prev_kind")
        x_prev = prev
        prev = s.get("e_exact_shadow") if s.get("est_used") == "learned" else s.get("e_est")
        if kind != "learned" or not _fin(x_prev):
            continue
        n_cmp += 1
        for at in s.get("attempts") or []:
            ep, thr = at.get("e_prev"), at.get("thr")
            if not (_fin(ep) and _fin(thr) and float(ep) > 0):
                continue
            theta = float(thr) / float(ep)
            thr_x = theta * float(x_prev)
            hit = None
            for ps in at.get("passes") or []:
                b = ps.get("bound")
                if not _fin(b) or ps.get("stop") == "floor" or ps.get("floor_ok"):
                    continue
                sl, sx = float(b) <= float(thr), float(b) <= thr_x
                if sl != sx:
                    hit = dict(step=i, t=s.get("t"), attempt=at.get("attempt"), attempt_reason=at.get("reason"),
                               substep_fallback=bool(s.get("substep_fallback")), k=ps.get("k"),
                               kind=("early" if sl else "late"), bound=float(b), thr_learned=float(thr), thr_exact=thr_x,
                               ratio=float(ep) / float(x_prev))
                    break
            if hit:
                flips.append(hit)
                break
    return dict(n_steps_compared=n_cmp, n_flips=len(flips), n_early=sum(1 for f in flips if f["kind"] == "early"),
                n_late=sum(1 for f in flips if f["kind"] == "late"), flips=flips)


def aligned_passes(lr, xr):
    """passes per formula step, learned vs exact arm at the same dt (both runs' step lists, index-aligned when the two
    runs took the same number of formula steps on the same times)"""
    pl, px = lr.get("passes_per_step") or [], xr.get("passes_per_step") or []
    tl = [s.get("t") for s in lr.get("steps_log") or []]
    tx = [s.get("t") for s in xr.get("steps_log") or []]
    if len(pl) != len(px) or len(tl) != len(tx) or any(abs(float(a) - float(b)) > 1e-12 * max(1.0, abs(float(b)))
                                                         for a, b in zip(tl, tx) if _fin(a) and _fin(b)):
        return dict(aligned=False, n_learned=len(pl), n_exact=len(px))
    fewer = sum(1 for a, b in zip(pl, px) if a is not None and b is not None and a < b)
    more = sum(1 for a, b in zip(pl, px) if a is not None and b is not None and a > b)
    return dict(aligned=True, n=len(pl), steps_fewer_passes=fewer, steps_more_passes=more,
                passes_learned=sum(int(a or 0) for a in pl), passes_exact=sum(int(b or 0) for b in px))


# ------------------------------------------------------------------------------------------------ cost (no jax)
def cost_of(row, price_root):
    """the 1-D cost columns (cost3d.cost_fields) on the ft3d booking (ft3d.reclass), the learned-estimate net at the
    arithmetic price with ONE point per call (a 9-scalar MLP, not a per-grid-point net)"""
    from integrators.tools import cost3d as CO
    try:
        tab = CO.find_table(price_root, row["case"], CO.grid_of(row["case"]), row.get("device"))
    except (FileNotFoundError, ValueError) as e:
        return {"cost_status": "no price table: %s" % str(e)[:200]}
    prices = CO.load_prices(tab)
    cnt = F.reclass(CO.counts_of(row))
    keys = sorted({k for (_c, k), n in cnt.items() if n and str(k).startswith("nn[")})
    if keys and keys != ["nn[%s]" % NET_NAME]:
        return {"cost_status": "unexpected net keys %s" % keys}
    ni = row.get("net") or {}
    if keys and not (ni.get("macs") and ni.get("tanh") is not None and ni.get("points_per_call") == 1):
        return {"cost_status": "net keys %s but no net MAC / tanh record in the row" % keys}
    specs = {k: dict(macs_per_point=int(ni["macs"]), tanh_per_point=int(ni["tanh"]), points=1) for k in keys} \
        if keys else None
    try:
        cf = CO.cost_fields(cnt, prices, wall=row.get("wall_s"), nn_specs=specs)
    except (ValueError, CO.PricingError) as e:
        return {"cost_status": "refused: %s" % str(e)[:300], "price_table": tab}
    pf = float(prices["f"])
    by = {}
    for (c_, k), n in cnt.items():
        if n and c_ == "est":
            by[k] = by.get(k, 0) + int(n)
    unp = ((cf.get("C_feat_excluded_unpriced") or "") + " " + (cf.get("C_bookkeeping_excluded_unpriced") or "")).strip()
    return dict(cost_status=("ok" if not unp else "excluded charges unpriced: %s" % unp), Cmeas=cf["Cmeas"],
                T_model_s=cf["T_model"], f_count=cf["f_count"], C_feat_excluded=cf["C_feat_excluded"],
                C_bookkeeping_excluded=cf["C_bookkeeping_excluded"], C_nn_arith=cf["C_nn_arith"],
                C_nn_timed=cf["C_nn_timed"], cost_convention=cf["cost_convention"], price_f_s=pf, price_table=tab)


def counts_cols(row):
    c = row.get("counters") or {}
    led = row.get("ledger") or {}
    kr = sum(int(v) for k, v in led.items() if str(k).startswith("gmres_it"))
    return dict(n_f=c.get("n_f"), n_J=c.get("n_J"), n_actions=c.get("n_actions"), n_S_real=c.get("n_S_real"),
                n_S_cplx=c.get("n_S_cplx"), krylov_its=kr, n_pass=c.get("n_pass"), n_NN=c.get("n_NN"),
                n_MAC=c.get("n_MAC"), n_firstest=c.get("n_firstest"), n_est_check=c.get("n_est_check"),
                n_subfb=c.get("n_subfb"), n_retry=c.get("n_retry"), n_reject_rate_gt1=c.get("n_reject_rate_gt1"),
                n_reject_slow=c.get("n_reject_slow"), n_reject_cap=c.get("n_reject_cap"))


def read_cells(out):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "json", CAMPAIGN, "cells", "*", "*.json"))):
        if p.endswith(".error.json"):
            continue
        r = load(p)
        if r.get("complete") is True:
            rows.append(r)
    return rows


IDENT_KEYS = ("n_pass", "n_actions", "n_f", "n_subfb")


def identity_vs_old(row, old_dir):
    """L003: an exact-arm row whose run had no sub-step fallback is the job-27564772 plain Picard run of the same cell
    (the fallback schedule is never used; every other option equal): counts and error at T must be equal"""
    if not old_dir or row.get("arm") != "exact" or int((row.get("counters") or {}).get("n_subfb", 0)) != 0:
        return None
    p = os.path.join(old_dir, "json", "cells", "plain_picard", "%s_M%s.json" % (row["case"], tag(row["M"])))
    if not os.path.exists(p):
        return dict(compared=False, identical=False, note="no 27564772 row %s (counted as a failure, L026)" % p)
    o = load(p)
    oc, nc = o.get("counters") or {}, row.get("counters") or {}
    diff = {k: (oc.get(k), nc.get(k)) for k in IDENT_KEYS if oc.get(k) != nc.get(k)}
    eo, en = o.get("err_T_rel_l2"), row.get("err_T_rel_l2")
    same_e = _fin(eo) and _fin(en) and abs(float(eo) - float(en)) <= 1e-9 * max(abs(float(eo)), 1e-300)
    return dict(compared=True, old_fallbacks=int(oc.get("n_subfb", 0)), count_diff=diff, err_equal=bool(same_e),
                err_old=eo, err_new=en, identical=(not diff and same_e and int(oc.get("n_subfb", 0)) == 0))


def report(a):
    import csv
    if not a.old_fullt:
        raise Refused("--old-fullt required (the identity check against job 27564772 is part of the report)")
    rows = read_cells(a.out)
    if not rows:
        raise Refused("no complete rows under %s" % a.out)
    by = {}
    for r in rows:
        by[(r["case"], float(r["M"]), r["arm"])] = r
    # the a-priori gate covered the held-out record ladders only: per case the largest gated M (rungs above it are
    # verified ONLY by the online ratio); the hot bump is a training case (its online result is in-sample)
    gp = os.path.join(a.out, "json", CAMPAIGN, NET_NAME, "gate.json")
    gmax = {}
    if os.path.exists(gp):
        for x in load(gp).get("apriori_retrained") or []:
            if x.get("split") == "heldout":
                gmax[x["case"]] = max(float(x["M"]), gmax.get(x["case"], 0.0))
    flat, pair = [], []
    for (c, M, arm), r in sorted(by.items()):
        f = dict(case=c, M=M, arm=arm, dt=r.get("dt"), Nt=r.get("Nt"), T=r.get("T"), fallback=r.get("fallback"),
                 status=r.get("status"), stable=r.get("stable"), err_T_rel_l2=r.get("err_T_rel_l2"),
                 err_T_scheme_norm=r.get("err_T_scheme_norm"), wall_s=r.get("wall_s"), n_three_step=r.get("n_three_step"),
                 shadow_inert=r.get("shadow_inert"), cold_equals_timed=r.get("cold_equals_timed"),
                 nn_nonfinite=r.get("nn_nonfinite"), n_shadow_nan=r.get("n_shadow_nan"), blowup=r.get("blowup"),
                 net_split=SPLIT.get(c, "not in the training data"),
                 inside_apriori_gated_M=(float(M) <= gmax[c] * (1 + 1e-12)) if c in gmax else False)
        f.update(counts_cols(r))
        f.update(cost_of(r, a.price_root))
        n3 = int(r.get("n_three_step") or 0)
        f["passes_per_step"] = (float(f["n_pass"] or 0) / n3) if n3 else None
        er = r.get("est_ratio") or {}
        f.update({"est_" + k: v for k, v in er.items()})
        if arm == "learned":
            df = decision_flips(r.get("steps_log_cold"))
            f.update(flips_compared=df["n_steps_compared"], flips=df["n_flips"], flips_early=df["n_early"],
                     flips_late=df["n_late"], flips_detail=json.dumps(df["flips"][:50]))
        idn = identity_vs_old(r, a.old_fullt)
        f["identity_vs_27564772"] = json.dumps(idn) if idn is not None else None
        flat.append(f)
    for (c, M, arm), r in sorted(by.items()):
        if arm != "learned" or (c, M, "exact") not in by:
            continue
        x = by[(c, M, "exact")]
        fl = next(f for f in flat if f["case"] == c and f["M"] == M and f["arm"] == "learned")
        fx = next(f for f in flat if f["case"] == c and f["M"] == M and f["arm"] == "exact")
        ap = aligned_passes(r, x)
        cr = (fl["Cmeas"] / fx["Cmeas"]) if _fin(fl.get("Cmeas")) and _fin(fx.get("Cmeas")) and fx["Cmeas"] else None
        er = (float(fl["err_T_rel_l2"]) / float(fx["err_T_rel_l2"])) if _fin(fl["err_T_rel_l2"]) and \
            _fin(fx["err_T_rel_l2"]) and float(fx["err_T_rel_l2"]) else None
        er2 = (float(fl["err_T_scheme_norm"]) / float(fx["err_T_scheme_norm"])) if _fin(fl["err_T_scheme_norm"]) and \
            _fin(fx["err_T_scheme_norm"]) and float(fx["err_T_scheme_norm"]) else None
        pair.append(dict(case=c, M=M, dt=r.get("dt"), cost_ratio=cr, err_ratio_rel_l2=er, err_ratio_scheme_norm=er2,
                         same_dt=(r.get("dt") == x.get("dt") and r.get("Nt") == x.get("Nt")), **ap,
                         flips=fl.get("flips"), flips_early=fl.get("flips_early"), est_n=fl.get("est_n"),
                         est_share_ge_min=fl.get("est_share_ge_min"), est_ratio_min=fl.get("est_ratio_min"),
                         shadow_inert=fl.get("shadow_inert"), online_gate=fl.get("est_gate_rule_online"),
                         inside_apriori_gated_M=fl.get("inside_apriori_gated_M"), net_split=fl.get("net_split")))
    cd = os.path.join(a.out, "csv")
    os.makedirs(cd, exist_ok=True)
    for nm, R in (("n3g_rows.csv", flat), ("n3g_pairs.csv", pair)):
        keys = []
        for r in R:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(cd, nm), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in R:
                w.writerow(r)
    g = lambda x, f_="%.3g": (f_ % float(x)) if _fin(x) else "-"   # noqa: E731
    L = ["# 3-D NN3 under the g7 rules: exact vs learned estimate, every (case, dt), never pooled", "",
         "Plain Picard, g7 rules, warm start off, fallback '%s' (ruled 3 Nov: 'halves' is the job default, Sanaa's "
         "2 Nov ruling that NN2 + halves is THE strategy; 'ramp' only by N3G_FALLBACK); ONE change: the estimate. "
         "Cost = counts x the job "
         "27564772 L40S unit prices (C_meas, f-equivalents; feature builds and bookkeeping excluded; the net at the "
         "arithmetic price). Error at T against the RK3 h_RK3/4 reference, both norms. Ratio r = learned / exact "
         "estimate per accepted step (exact = record only, uncounted, cold run). Flip = a step where the exact estimate "
         "would have changed a stop decision on the recorded passes. Online gate = the pre-registered gate rule applied "
         "to the online ratios of the cell. 'a-priori gated' = the dt lies inside the held-out record ladder the a-priori "
         "gate checked (else it is verified online only); net data = the case's role in the net's training "
         "('train' = in-sample)." % FALLBACK, "",
         "| case | dt | N_t | cost ratio learned/exact | error ratio (rel l2) | error ratio (scheme norm) | C_meas exact | "
         "C_meas learned | passes exact / learned | steps with fewer / more passes | flips (early) | r: n, share >= 0.5, "
         "min | online gate | a-priori gated | net data | shadow inert |", "|" + "---|" * 16]
    for p_ in pair:
        fx = next(f for f in flat if f["case"] == p_["case"] and f["M"] == p_["M"] and f["arm"] == "exact")
        fl = next(f for f in flat if f["case"] == p_["case"] and f["M"] == p_["M"] and f["arm"] == "learned")
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s | %s (%s) | %s, %s, %s | %s | %s | %s | %s |" % (
            p_["case"], g(p_["dt"], "%.4g"), fx.get("Nt"), g(p_["cost_ratio"], "%.4f"), g(p_["err_ratio_rel_l2"], "%.4f"),
            g(p_["err_ratio_scheme_norm"], "%.4f"), g(fx.get("Cmeas"), "%.5g"), g(fl.get("Cmeas"), "%.5g"),
            fx.get("n_pass"), fl.get("n_pass"), p_.get("steps_fewer_passes", "-"), p_.get("steps_more_passes", "-"),
            p_.get("flips"), p_.get("flips_early"), p_.get("est_n"), g(p_.get("est_share_ge_min")),
            g(p_.get("est_ratio_min")), {True: "pass", False: "FAIL"}.get(p_.get("online_gate"), "no ratios"),
            "yes" if p_.get("inside_apriori_gated_M") else "no", p_.get("net_split"), p_.get("shadow_inert")))
    L += ["", "Every row (both arms, all counts): csv/n3g_rows.csv; pairs: csv/n3g_pairs.csv."]
    md = os.path.join(a.out, "md", "N3G_RESULTS.md")
    os.makedirs(os.path.dirname(md), exist_ok=True)
    with open(md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    # every check over every ROW (a learned row without its exact pair is checked too)
    flags = []
    for f in flat:
        why = []
        if f.get("cost_status") != "ok":
            why.append("cost: %s" % f.get("cost_status"))
        if f.get("cold_equals_timed") is not True:
            why.append("cold run != timed run")
        if f["arm"] == "learned":
            if f.get("shadow_inert") is not True:
                why.append("shadow not inert")
            if f.get("est_gate_rule_online") is not True:
                why.append("online gate %s (n %s)" % (f.get("est_gate_rule_online"), f.get("est_n")))
            if int(f.get("nn_nonfinite") or 0) > 0:
                why.append("non-finite net outputs %s" % f.get("nn_nonfinite"))
            if int(f.get("n_shadow_nan") or 0) > 0:
                why.append("failed shadows %s" % f.get("n_shadow_nan"))
        idn = json.loads(f["identity_vs_27564772"]) if f.get("identity_vs_27564772") else None
        if idn is not None and not idn.get("identical"):
            why.append("not identical to job 27564772: %s" % (idn.get("note") or idn.get("count_diff")))
        if why:
            flags.append(dict(case=f["case"], M=f["M"], arm=f["arm"], why="; ".join(why)))
    for (c, M, arm), _r in sorted(by.items()):
        if arm == "learned" and (c, M, "exact") not in by:
            flags.append(dict(case=c, M=M, arm=arm, why="no exact row at the same dt (no pair)"))
    if flags:
        with open(md, "a", encoding="utf-8", newline="\n") as fh:
            fh.write("\n## Flags (every row checked)\n\n| case | M | arm | why |\n|---|---|---|---|\n" + "".join(
                "| %s | %g | %s | %s |\n" % (x["case"], x["M"], x["arm"], x["why"]) for x in flags))
    wjson(os.path.join(a.out, "json", CAMPAIGN, "report_flags.json"), dict(flags=flags, n_rows=len(flat), n_pairs=len(pair)))
    say("report: %d rows, %d pairs -> %s; %d flagged rows (md section Flags)" % (len(flat), len(pair), md, len(flags)))
    for x in flags:
        say("  FLAG %s M %g %s: %s" % (x["case"], x["M"], x["arm"], x["why"]))
    return 1 if flags else 0


# ------------------------------------------------------------------------------------------------ input checks (no jax)
def oldcheck(a):
    """job 27564772's plain Picard row exists for EVERY rung of every case (the identity check needs them; L026)"""
    miss = []
    for c in CASES:
        Ms, _R, _c = F.ladder(c)
        for M in Ms:
            p = os.path.join(a.old_fullt, "json", "cells", "plain_picard", "%s_M%s.json" % (c, tag(M)))
            if not os.path.exists(p):
                miss.append(p)
        print("== 27564772 plain Picard rows %s: %d rungs, %d present" % (
            c, len(Ms), sum(1 for M in Ms if os.path.exists(os.path.join(
                a.old_fullt, "json", "cells", "plain_picard", "%s_M%s.json" % (c, tag(M)))))))
    if miss:
        raise Refused("missing 27564772 rows: %s" % miss[:4])
    return 0


def parentcheck(a):
    """the warm-start parent: weights sha256 = PARENT_SHA, manifest complete N3 MLP with 9 inputs, mu / sd present"""
    with open(os.path.join(a.parent, "manifest.json"), encoding="utf-8") as fh:
        m = json.load(fh)
    got = sha256_file(os.path.join(a.parent, "weights.pkl"))
    ok = (got == PARENT_SHA and m.get("complete") is True and m.get("kind") == "N3" and int(m.get("cin", 0)) == 9
          and len(m.get("mu") or []) == 9 and len(m.get("sd") or []) == 9)
    print("== parent %s: weights %s, kind %s, cin %s, best_val %s, complete %s -> %s" % (
        a.parent, got[:16], m.get("kind"), m.get("cin"), m.get("best_val"), m.get("complete"), "ok" if ok else "STOP"))
    if not ok:
        raise Refused("parent net check failed")
    return 0


def gpucheck(_a):
    """inside the job only (never on a login node): an L40S is visible to JAX"""
    if not os.environ.get("SLURM_JOB_ID"):
        raise Refused("gpucheck initialises JAX: job nodes only")
    import jax
    d = jax.devices()[0]
    if d.platform != "gpu" or "L40S" not in d.device_kind:
        raise Refused("device %s (%s): the L40S price table needs an L40S" % (d, getattr(d, "device_kind", "")))
    print("== GPU visible to JAX: %s" % d.device_kind)
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("plan", "cases", "train", "run", "report", "oldcheck", "parentcheck", "gpucheck"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--Ms", default=None, help=argparse.SUPPRESS)       # tests only (with --cend): rungs, M = dt / h_RK3
    ap.add_argument("--cend", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--parent", default=None)
    ap.add_argument("--expect-parent-sha", default=None, help=argparse.SUPPRESS)   # tests only (toy parent)
    ap.add_argument("--price-root", default=None)
    ap.add_argument("--old-fullt", default=None)
    a = ap.parse_args(argv)
    if a.expect_parent_sha and os.environ.get("SLURM_JOB_ID"):
        print("REFUSED: --expect-parent-sha is a laptop-test switch", file=sys.stderr)
        return 2
    if a.Ms and os.environ.get("SLURM_JOB_ID"):
        print("REFUSED: --Ms is a laptop-test switch", file=sys.stderr)
        return 2
    try:
        if a.cmd == "plan":
            for c, arm, M, cend in plan():
                print("%s %s M %g (window %d h_RK3)" % (c, arm, M, cend))
            print("fallback %s; %d cells" % (FALLBACK, len(plan())))
            return 0
        if a.cmd == "cases":
            print(" ".join(CASES))
            return 0
        if a.cmd == "oldcheck":
            if not a.old_fullt:
                raise Refused("--old-fullt required")
            return oldcheck(a)
        if a.cmd == "parentcheck":
            if not a.parent:
                raise Refused("--parent required")
            return parentcheck(a)
        if a.cmd == "gpucheck":
            return gpucheck(a)
        if not a.out:
            raise Refused("--out required")
        if a.cmd == "train":
            if not a.data_root:
                raise Refused("--data-root required")
            return train(a)
        if a.cmd == "report":
            if not a.price_root:
                raise Refused("--price-root required")
            return report(a)
        if not a.case or not a.arm:
            raise Refused("--case and --arm required")
        return run(a)
    except Exception as e:                                # noqa: BLE001
        if type(e).__name__ != "Refused":
            raise
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
