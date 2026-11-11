"""test_n2d3_check_records.py -- tests of n2d3_check_records.py on tiny synthetic record sets made by the REAL data code
path: test_n2d3.toy_step (rhem3 g10p on the numpy toy -> n2d3_core.run_step: records, targets) for three steps, their
split labels set to train / select / test_rung (test relabel, scalars + DONE.json), then n2d3_core.assemble (the trainer
layout).  A 3-D twin replaces every record's arrays by n2d3_core.record_arrays(featurize=n2d3_core.features_3d) on random
6^3 fields (the real 3-D feature builder), so the trainer's 23-channel x_of is exercised.  Then one defect at a time on a
copy (NaN target, NaN input cell, missing array, residual > 1e-11, a step in two splits, a missing record file, an
orphan file, a foreign preset, wrong expected counts): each must give rc 1 and name the record / problem.
    N2D3_TRAINER_CODE=<nn2_retrain_v2/code of the trainer tree> python -B test_n2d3_check_records.py"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
import test_n2d3 as TT  # noqa: E402  (sets sys.path: the tree root, beat_ark3_night/code, this dir)
import numpy as np  # noqa: E402
import n2d3_core as K  # noqa: E402
import n2d3_names as NM  # noqa: E402
import n2d3_check_records as C  # noqa: E402

OK = []
SPLITS = ("train", "select", "test_rung")


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def rewrite(f, scalars=None, drop=(), edit=None):
    with np.load(f, allow_pickle=False) as z:
        arrs = {k: np.array(z[k]) for k in z.files}
    sc = json.loads(str(arrs["_scalars"]))
    if scalars:
        sc.update(scalars)
    arrs["_scalars"] = np.array(json.dumps(sc))
    for k in drop:
        arrs.pop(k, None)
    if edit:
        edit(arrs)
    if os.path.exists(f):
        os.remove(f)                                              # break a hard link to the step folder
    np.savez_compressed(f, **arrs)


def build(tmp):
    """three toy steps (real run_step), relabelled to train / select / test_rung, assembled (real assemble)"""
    keep = NM.NEWTON_POLISH_REQUIRED
    NM.NEWTON_POLISH_REQUIRED = False                             # as test_n2d3.one_step: the toy FD map cannot polish
    try:
        for i, sp in enumerate(SPLITS):
            sid = "TOY__N001__s%03d" % i
            dn, *_ = TT.toy_step(tmp, 0.9, sid, c=i)
            d = K.step_dir(tmp, sid)
            for rf in dn["records"]:
                rewrite(os.path.join(d, rf), scalars=dict(split=sp))
            dn["plan"]["split"] = sp
            K.wjson(os.path.join(d, "DONE.json"), dn)
    finally:
        NM.NEWTON_POLISH_REQUIRED = keep
    root = os.path.join(tmp, "root")
    n, _g = K.assemble(tmp, root, log=lambda m: None)
    return root, n


def make_3d(root, dst):
    shutil.copytree(root, dst)
    rng = np.random.default_rng(3)
    sh = (5, 6, 6, 6)
    for dp, _dn, fn in os.walk(dst):
        for x in fn:
            if not (x.startswith("r_") and x.endswith(".npz")):
                continue
            u = 1.0 + 0.1 * rng.standard_normal(sh)
            u[0] = 1.0 + 0.05 * rng.random(sh[1:])
            u[4] = 3.0 + 0.1 * rng.random(sh[1:])
            un = u + 1e-3 * rng.standard_normal(sh)
            d, dp_ = 1e-6 * rng.standard_normal(sh), 2e-6 * rng.standard_normal(sh)
            kap = 0.01 + 0.001 * rng.random(sh[1:])
            us = u + 3e-6 * rng.standard_normal(sh)
            arrs, why = K.record_arrays(dict(q=0.7, u=u, d=d, d_prev=dp_), un, us, d * 1.0001, kap, 1.4, 0.01,
                                        (0.1, 0.1, 0.1), featurize=K.features_3d)
            assert why is None, why

            def put(a, arrs=arrs):
                for k in list(a):
                    if k != "_scalars":
                        a.pop(k)
                a.update(arrs)
            rewrite(os.path.join(dp, x), edit=put)
    return dst


def counts(root):
    code = os.environ["N2D3_TRAINER_CODE"]
    V, TN, _T = C.load_trainer(code)
    n = {}
    for f, sc in V.iter_records(root, TN.SPLITS):
        n[sc["split"]] = n.get(sc["split"], 0) + 1
    return n


def files(root):
    out = []
    for sp in SPLITS:
        b = os.path.join(root, "out", sp)
        for dp, _dn, fn in sorted(os.walk(b)):
            out += [os.path.join(dp, x) for x in sorted(fn) if x.startswith("r_")]
    return out


def run_c(root, expect, workers=1):
    return C.run(root, os.environ["N2D3_TRAINER_CODE"], expect, workers, None, log=lambda m: None)


def defect(base, tag, mutate, expect, want_in_bad):
    dst = base + "_" + tag
    shutil.copytree(base, dst)
    target = mutate(dst)
    rc, s = run_c(dst, expect)
    text = json.dumps(s["bad_records"] + s["bad_global"], default=str)
    hit = want_in_bad in text and (target is None or os.path.basename(os.path.dirname(target)) in text)
    check("defect %-14s -> rc %d, named (%r): %s" % (tag, rc, want_in_bad, hit), rc == 1 and hit)
    return s


def main():
    if not os.environ.get("N2D3_TRAINER_CODE"):
        print("REFUSED: set N2D3_TRAINER_CODE (nn2_retrain_v2/code of the trainer tree)")
        return 2
    tmp = tempfile.mkdtemp(prefix="n2ck_")
    try:
        root, n = build(tmp)
        exp = counts(root)
        check("toy root: %d records assembled by the real path, splits %s" % (n, exp), n > 0 and set(exp) == set(SPLITS))
        rc, s = run_c(root, exp)
        check("clean toy root: rc %d, bad %d, table rows %d, x_of applied %d (toy is 1-D)" % (
            rc, len(s["bad_records"]), len(s["table"]), s["x_of_applied"]), rc == 0 and not s["bad_records"] and
              len(s["table"]) == 3 and s["x_of_applied"] == 0)
        r3 = make_3d(root, os.path.join(tmp, "r3"))
        rc, s = run_c(r3, exp, workers=2)
        check("clean 3-D root (record_arrays + features_3d): rc %d, x_of applied to %d of %d, one signature per case, "
              "routes %s" % (rc, s["x_of_applied"], s["n_records"], [t["routes"] for t in s["table"]]),
              rc == 0 and s["x_of_applied"] == s["n_records"] == n and all(len(v) == 1 for v in s["signatures"].values()))
        out = os.path.join(tmp, "md")
        rc2, _s = C.run(r3, os.environ["N2D3_TRAINER_CODE"], exp, 1, out, log=lambda m: None)
        check("md + json written", rc2 == 0 and os.path.exists(os.path.join(out, "N2D3_RECORD_CHECK.md")) and
              os.path.exists(os.path.join(out, "n2d3_record_check.json")))
        rc, s = run_c(r3, dict(exp, train=exp["train"] + 1))
        check("wrong expected count -> rc %d" % rc, rc == 1 and any("expected" in b for b in s["bad_global"]))

        def pick(r, i=0):
            return files(r)[i]

        def nan_y(r):
            f = pick(r, -1)                                       # a test_rung record (a fit record would also move sigma)
            rewrite(f, edit=lambda a: a.__setitem__("y_fd_tight", np.where(np.arange(a["y_fd_tight"].size).reshape(
                a["y_fd_tight"].shape) == 7, np.float32("nan"), a["y_fd_tight"]).astype(np.float32)))
            return f
        s = defect(r3, "nan_target", nan_y, exp, "y_fd_tight")
        check("nan_target: exactly ONE bad record, no global problem", len(s["bad_records"]) == 1 and not s["bad_global"])

        def nan_y_at(r, i):
            f = pick(r, i)
            rewrite(f, edit=lambda a: a.__setitem__("y_fd_tight", np.full_like(a["y_fd_tight"], np.nan)))
            return f
        defect(r3, "nan_fit_target", lambda r: nan_y_at(r, 0), exp, "sigma")

        def nan_x(r):
            f = pick(r, 2)

            def e(a):
                x = a["x19"].copy()
                x[3, 1, 2, 3] = np.inf
                a["x19"] = x
            rewrite(f, edit=e)
            return f
        defect(r3, "inf_input", nan_x, exp, "x19")
        defect(r3, "no_raw4clean", lambda r: (rewrite(pick(r), drop=("raw4_clean",)), pick(r))[1], exp, "raw4_clean")

        def res(r):
            for f in files(r):
                with np.load(f) as z:
                    sc = json.loads(str(z["_scalars"]))
                k, _v = C.label_residual(sc)
                rewrite(f, scalars={k: 5e-11})
                return f
        defect(r3, "residual", res, exp, "label residual")

        def two(r):
            fs = files(r)
            a = next(f for f in fs if "%sselect%s" % (os.sep, os.sep) in f)
            b = next(f for f in fs if "%strain%s" % (os.sep, os.sep) in f)
            with np.load(a) as z:
                sid = json.loads(str(z["_scalars"]))["sample"]
            rewrite(b, scalars=dict(sample=sid))
            return None
        defect(r3, "two_splits", two, exp, "more than one split")
        defect(r3, "missing_file", lambda r: (os.remove(pick(r, 1)), None)[1], exp, "missing")

        def orphan(r):
            f = pick(r)
            shutil.copyfile(f, os.path.join(os.path.dirname(f), "r_999.npz"))
            return None
        defect(r3, "orphan", orphan, exp, "not listed")
        defect(r3, "preset", lambda r: (rewrite(pick(r, 3), scalars=dict(preset="g10s")), pick(r, 3))[1], exp, "preset")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(1 for _n, v in OK if v)
    print("test_n2d3_check_records: %d / %d OK" % (n_ok, len(OK)))
    return 0 if n_ok == len(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
