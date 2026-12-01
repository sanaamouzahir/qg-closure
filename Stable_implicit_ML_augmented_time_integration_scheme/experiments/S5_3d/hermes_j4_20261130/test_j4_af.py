"""test_j4_af.py -- laptop test of task AF (TO_LANE_025 section 4) on a synthetic set of S-X3-like files (grid 12^3,
written with j4_sx.pack in the layout of the real folders: six rung folders, step*.npz, records.csv), numpy only:
 (1) the reader: j4_sx.load_after_fire gives back the generator's iterates, targets, d_(k-1) and D_(k-1); the gating
     check passes on the consistent set (r_lin of records.csv computed here by hand from the generator's own arrays,
     not by the code under test)
 (2) the whole task runs: af_table.csv, af_records.csv, af_fits.csv, af_check.csv, af_info.json, the W files, DONE
 (3) the leave-out folds: six rungs and two cases, the training counts of every fit and fold, every record scored
     once per fold type by a fit that did not see its rung / its case
 (4) one fold recomputed independently (least squares on the full field by numpy.linalg.lstsq, the correction applied
     with numpy.roll): the same r as af_records.csv; the W file gives the same correction
 (5) the table: n, median, quartiles, share r >= 1, mean saving, rho against AF-0 with j4_common.boot_median,
     recomputed from af_records.csv; the planted structure is found (every fit beats AF-0; AF-2, which sees
     D_(k-1), beats AF-1)
 (6) the check STOPS the job (exit 5, no table, no fit) on a perturbed set: one r_lin changed by 1e-4, one field
     changed, one file missing
 (7) for information: the deviation of r_lin when the float64 updates are NOT float32-representable (the real files'
     case) on this tiny grid
    python -B test_j4_af.py"""
import csv
import json
import math
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_af as AF  # noqa: E402

import numpy as np  # noqa: E402

SX, CF, JC, TG = AF.SX, AF.CF, AF.JC, AF.TG
assert "jax" not in sys.modules, "task AF imported jax"
SHP = (5, 12, 12, 12)
NPASS = {("KHr_64", 215): (2, 2)}                        # two attempts on that rung, as in the real set
DEFAULT_NPASS = (3, 3, 2, 2, 1, 3)


def f32(x):
    return np.asarray(np.asarray(x, np.float32), np.float64)


def apply_roll(W, s, chans, offs):
    """c_f = s_f sum_j W[f, j] x_j, feature j = (channel index) * len(offs) + offset index, by numpy.roll"""
    c = np.zeros(SHP)
    j = 0
    for x in chans:
        for ax, o in offs:
            xs = x if ax is None else np.roll(x, -o, axis=ax)
            c += W[:, j][:, None, None, None] * xs[None]
            j += 1
    return s[:, None, None, None] * c


def nrm(a, w):
    return math.sqrt(float(np.sum((w ** 2)[:, None, None, None] * a * a)))


def gen_attempt(rng, npass, exact32=True):
    """one captured attempt.  exact32: every update is float32-representable, so the file holds the truth exactly"""
    r32 = f32 if exact32 else (lambda x: np.asarray(x, np.float64))
    sc = 10.0 ** rng.uniform(-9.5, -8.0)
    w = rng.uniform(0.5, 2.0, 5)
    us = rng.normal(size=SHP)
    k0 = int(rng.integers(2, 6))
    d_tight0 = r32(sc * rng.normal(size=SHP))
    e0 = 0.5 * d_tight0 + 0.05 * sc * rng.normal(size=SHP)
    u = us - d_tight0 - e0                               # u_fire: e_0 = u* - u_fire - d_tight_0
    c = r32(0.8 * e0)
    dprev = r32(1.6 * sc * rng.normal(size=SHP))
    Dprev = dprev
    keep, ks, dts, truth = {}, [], [], []
    for j in range(npass):
        k = k0 + j
        if j == 0:
            dt = d_tight0
        else:                                            # after the fire the target depends on D_(k-1): planted
            g = us - u
            beta = 0.3 if j == 1 else 0.1
            dt = r32(0.6 * g - beta * Dprev + 0.01 * np.max(np.abs(g)) * rng.normal(size=SHP))
        dd = r32(dt * (1.0 + 1e-3 * rng.normal(size=SHP)))
        D = dd + c if j == 0 else dd
        keep[k] = dict(u=u.copy(), d=dd, D=D, c=c if j == 0 else None, d_prev=dprev, D_prev=Dprev)
        truth.append(dict(k=k, j=j, u=u.copy(), d_tight=dt, d_prev=dprev, D_prev=Dprev, e=us - u - dt, w=w))
        ks.append(k)
        dts.append(dt)
        u, dprev, Dprev = u + D, dd, D
    return us, w, keep, ks, dts, truth


def r_lin_by_hand(t, W, sig):
    """the ladder's stencil on the generator's own arrays (numpy.roll): the number S-record writes as r_lin"""
    sd = np.max(np.abs(t["d_tight"]), axis=(1, 2, 3))
    b = sd[:, None, None, None]
    c = apply_roll(W, sig * sd, list(t["d_tight"] / b) + list(t["d_prev"] / b), TG.offsets())
    return nrm(t["e"] - c, t["w"]) / nrm(t["e"], t["w"])


def make_set(root, seed=0, exact32=True):
    rng = np.random.default_rng(seed)
    night = os.path.join(root, "night")
    Wl, sl = 0.02 * rng.normal(size=(5, 190)), rng.uniform(0.5, 1.5, 5)
    os.makedirs(os.path.join(night, "lin"))
    np.savez(os.path.join(night, "lin", "lin_W.npz"), W_a=Wl, W_b=2 * Wl, sigma=sl)
    cf = os.path.join(night, "j4a", "cf", "W")
    os.makedirs(cf)
    for nm, offs in (("A-L1", AF.OFF7), ("LIN5", AF.OFF19)):
        np.savez(os.path.join(cf, "%s.npz" % nm), W=(0.03 * rng.normal(size=(5, 10 * len(offs))))[None],
                 sigma=rng.uniform(0.5, 1.5, 5)[None],
                 offs=np.array([[-1 if ax is None else ax, o] for ax, o in offs], np.int64), a_in="max", s_out="max")
    truth = {}
    for c, N in AF.RUNGS:
        d = os.path.join(night, "sx", "sx3", "%s_N%04d" % (c, N))
        os.makedirs(d)
        rows = []
        for i, npass in enumerate(NPASS.get((c, N), DEFAULT_NPASS)):
            step = 3 + 7 * i
            us, w, keep, ks, dts, tr = gen_attempt(rng, npass, exact32)
            np.savez(os.path.join(d, "step%05d.npz" % step), step=step, ks=np.array(ks), h=np.float64(0.01),
                     dt=np.float64(0.01), nu=np.float64(1.0), w=w, e_ref=np.float64(np.nan),
                     **SX.pack(us, us * 0.9, keep, ks, dts))
            for t in tr:
                t.update(case=c, N=N, step=step, label=SX.LABELS[t["j"]])
                truth[(c, N, step, t["k"])] = t
                ne = nrm(t["e"], w)
                rows.append(dict(case=c, N=N, step=step, k=t["k"], label=t["label"], outcome="accepted", reason="floor",
                                 norm_e=ne, norm_d_tight=nrm(t["d_tight"], w), qhat=ne / nrm(t["e"] + t["d_tight"], w),
                                 r_lin=r_lin_by_hand(t, Wl, sl)))
        with open(os.path.join(d, "records.csv"), "w", newline="") as fh:    # full precision (the real files: %.10g)
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
        os.makedirs(d + "_smoke")                        # a smoke folder beside it: never read
        open(os.path.join(d + "_smoke", "step00001.npz"), "w").write("not a record file")
    return night, truth


def run(night, sub="af", workers=2):
    return AF.main(["--night", night, "--sub", sub, "--workers", str(workers)])


def rcsv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    root = tempfile.mkdtemp(prefix="j4af_test_")
    try:
        night, truth = make_set(os.path.join(root, "a"))
        # ---- (1) the reader
        sx3 = os.path.join(night, "sx", "sx3")
        files = AF.list_files(sx3)
        assert len(files) == 5 * 6 + 2 and all("_smoke" not in p for _, _, p in files)
        n = 0
        for c, N, p in files:
            st = int(np.load(p)["step"])
            for g in SX.load_after_fire(p):
                t = truth[(c, N, st, g["k"])]
                assert g["label"] == t["label"]
                for a_, b_ in ((g["u"], t["u"]), (g["e"], t["e"]), (g["d_tight"], t["d_tight"]), (g["d_prev"], t["d_prev"]),
                               (g["D_prev"], t["D_prev"])):
                    assert np.max(np.abs(a_ - b_)) <= 1e-13 * max(np.max(np.abs(b_)), 1e-300) + 1e-15 * np.max(np.abs(t["u"]))
                n += 1
        nl = {lb: sum(1 for t in truth.values() if t["label"] == lb) for lb in AF.LABELS}
        assert n == len(truth) == 74 and nl == {"fire": 32, "after fire 1": 27, "after fire 2": 15}, (n, nl)
        print("ok (1) reader: j4_sx.load_after_fire gives back u_j, e_j, d_tight_j, d_(k-1), D_(k-1) of the %d synthetic "
              "records (%s) of %d files; the smoke folders are not read" % (n, nl, len(files)))
        # ---- (2) the whole task
        assert run(night) == 0
        H = os.path.join(night, "af")
        for f in ("report/af_table.csv", "report/af_records.csv", "report/af_fits.csv", "report/af_check.csv",
                  "report/af_info.json", "done/af_check.json", "done/DONE"):
            assert os.path.exists(os.path.join(H, f)), f
        info = json.load(open(os.path.join(H, "report", "af_info.json")))
        chk = rcsv(os.path.join(H, "report", "af_check.csv"))
        assert info["check"]["ok"] and info["check"]["compared"] == 74 and info["check"]["max_dev"] < 1e-9
        assert len(chk) == 74 and all(r["ok"] == "True" for r in chk) and info["quad_form_vs_direct_max_rel_dev"] < 1e-8
        assert info["records"] == nl and len(info["limits"]) == 5 and set(info["stencils_read"]) == {"A-L1", "LIN5", "ladder_lin_W"}
        recs = rcsv(os.path.join(H, "report", "af_records.csv"))
        fits = rcsv(os.path.join(H, "report", "af_fits.csv"))
        tab = rcsv(os.path.join(H, "report", "af_table.csv"))
        names = [AF.fit_name(f, s[0]) for f, _, _, s in AF.FITS]
        assert names == ["AF-1_j1", "AF-1_j2", "AF-1_j12", "AF-2_j1", "AF-2_j2", "AF-2_j12", "AF-3_j1", "AF-3_j2", "AF-3_j12",
                         "AF-4_j12"]
        assert [len(AF.task_of(ch, of)["cols"]) for _, ch, of, _ in AF.FITS] == [70] * 3 + [70] * 3 + [105] * 3 + [285]
        assert run(night) == 0                            # done already: nothing redone
        print("ok (2) the task ran: the check passed on the consistent set (74 records, largest deviation %.1e), "
              "%d fits, %d record rows, %d table rows, %d W files" % (info["check"]["max_dev"], len(fits), len(recs),
                                                                       len(tab), len(os.listdir(os.path.join(H, "W")))))
        # ---- (3) the folds
        T = list(truth.values())
        jset = dict(j1=(1,), j2=(2,), j12=(1, 2))
        assert len(fits) == 10 * 9 and all(f["status"] == "fitted" for f in fits)
        for f in fits:
            pool = [t for t in T if t["j"] in jset[f["fit_set"]]]
            if f["leave"] == "rung":
                out_ = lambda t: "%s_N%04d" % (t["case"], t["N"]) == f["left_out"]            # noqa: E731
            elif f["leave"] == "case":
                out_ = lambda t: t["case"] == f["left_out"]                                    # noqa: E731
            else:
                out_ = lambda t: False                                                         # noqa: E731
            assert int(f["n_train"]) == sum(1 for t in pool if not out_(t)), f
            assert int(f["n_scored"]) == (74 if f["leave"].startswith("none") else sum(1 for t in T if out_(t)))
            assert os.path.exists(os.path.join(H, "W", f["W_file"]))
        assert sorted({f["left_out"] for f in fits if f["leave"] == "rung"}) == sorted("%s_N%04d" % x for x in AF.RUNGS)
        assert sorted({f["left_out"] for f in fits if f["leave"] == "case"}) == ["KHr_64", "TGVk0p2_64"]
        for nm in names:
            for leave in ("rung", "case", "none (in sample)"):
                g = [r for r in recs if r["fit"] == nm and r["leave"] == leave]
                assert len(g) == 74 and len({r["rid"] for r in g}) == 74, (nm, leave, len(g))
                for r in g:                              # the fit that scored a record did not see its rung / case
                    if leave == "rung":
                        assert r["left_out"] == "%s_N%04d" % (r["case"], int(r["N"]))
                    elif leave == "case":
                        assert r["left_out"] == r["case"]
        for nm in ("AF-0_A-L1", "AF-0_LIN5", "AF-0_ladder_fit_a"):
            assert len([r for r in recs if r["fit"] == nm]) == 74
        print("ok (3) folds: 10 fits x (in sample + 6 rungs + 2 cases) = 90 fits with the right training counts; every "
              "record scored once per fold type by the fit that left its rung / its case out; AF-0 once per record")
        # ---- (4) one fold recomputed independently
        left = ("TGVk0p2_64", 165)
        chans = lambda t: [x / np.max(np.abs(t["d_tight"]), axis=(1, 2, 3))[i % 5] for i, x in enumerate(   # noqa: E731
            list(t["d_tight"]) + list(t["d_prev"]) + list(t["D_prev"]))]
        feat = lambda t: np.stack([(x if ax is None else np.roll(x, -o, axis=ax)).ravel() for x in chans(t)   # noqa: E731
                                   for ax, o in AF.OFF7], axis=1)
        train = [t for t in T if t["j"] in (1, 2) and (t["case"], t["N"]) != left]
        W = np.zeros((5, 105))
        for fld in range(5):
            A_, b_ = [], []
            for t in train:
                sd = np.max(np.abs(t["d_tight"]), axis=(1, 2, 3))
                wt = t["w"][fld] / nrm(t["e"], t["w"])
                A_.append(wt * sd[fld] * feat(t))
                b_.append(wt * t["e"][fld].ravel())
            W[fld] = np.linalg.lstsq(np.concatenate(A_), np.concatenate(b_), rcond=None)[0]
        z = np.load(os.path.join(H, "W", "AF-3_j12__leave_rung_TGVk0p2_64_N0165.npz"))
        assert z["W"].shape == (1, 5, 105) and z["channels"].tolist() == list(range(15)) and str(z["a_in"]) == "max"
        assert [tuple(x) for x in z["offs"].tolist()] == [(-1 if ax is None else ax, o) for ax, o in AF.OFF7]
        Wf = z["W"][0] * z["sigma"][0][:, None]
        nchk = 0
        for t in T:
            if (t["case"], t["N"]) != left:
                continue
            sd = np.max(np.abs(t["d_tight"]), axis=(1, 2, 3))
            r_own = nrm(t["e"] - apply_roll(W, sd, chans(t), AF.OFF7), t["w"]) / nrm(t["e"], t["w"])
            r_file = nrm(t["e"] - apply_roll(Wf, sd, chans(t), AF.OFF7), t["w"]) / nrm(t["e"], t["w"])
            row = [r for r in recs if r["fit"] == "AF-3_j12" and r["leave"] == "rung" and r["case"] == t["case"]
                   and int(r["N"]) == t["N"] and int(r["step"]) == t["step"] and int(r["k"]) == t["k"]]
            assert len(row) == 1 and abs(float(row[0]["r"]) - r_own) < 1e-7 * max(1.0, r_own), (row[0]["r"], r_own)
            assert abs(float(row[0]["r"]) - r_file) < 1e-8 * max(1.0, r_file)
            nchk += 1
        assert nchk == 14
        print("ok (4) the fold 'leave TGVk0p2_64 N 165 out' of AF-3 (j = 1 and 2) recomputed by numpy.linalg.lstsq on the "
              "full field and numpy.roll: the same r on its %d records (1e-7); the W file gives the same correction" % nchk)
        # ---- (5) the table
        by = lambda fit, leave, lab: [r for r in recs if r["fit"] == fit and r["leave"] == leave and r["label"] == lab]   # noqa: E731
        for row in tab:
            if row["scope"] != "all":
                continue
            g = by(row["fit"], row["leave"], row["label"])
            rr = np.array([float(x["r"]) for x in g])
            q1, md, q3 = np.percentile(rr, [25, 50, 75])
            assert int(row["n"]) == len(g) == nl[row["label"]]
            assert all(abs(float(row[k]) - v) < 1e-8 * max(1.0, abs(v)) for k, v in (("r_median", md), ("r_q1", q1), ("r_q3", q3)))
            assert abs(float(row["share_r_ge_1"]) - float(np.mean(rr >= 1.0))) < 1e-9
            sv = [math.log(1 / float(x["r"])) / math.log(1 / float(x["qhat"])) for x in g if 0 < float(x["qhat"]) < 1]
            assert int(row["saving_n"]) == len(sv) and (not sv or abs(float(row["saving_mean"]) - np.mean(sv)) < 1e-7 * max(1, abs(np.mean(sv))))
            rho = [float(x["r"]) / float(x["r_AF0_AL1"]) for x in g]
            m, lo, hi = JC.boot_median(rho)
            assert all(abs(float(row[k]) - v) < 1e-7 * max(1.0, abs(v)) for k, v in (("rho_AL1_median", m), ("rho_AL1_lo", lo), ("rho_AL1_hi", hi)))
            assert lo <= m <= hi
        scopes = {r["scope"] for r in tab}
        assert len(scopes) == 1 + 2 + 6 and "rung KHr_64 N 215" in scopes and "case TGVk0p2_64" in scopes
        med = lambda fit, leave, lab: float([r for r in tab if r["fit"] == fit and r["leave"] == leave and   # noqa: E731
                                             r["label"] == lab and r["scope"] == "all"][0]["r_median"])
        a0, a1, a2, a3 = (med(f, lv, "after fire 1") for f, lv in (("AF-0_A-L1", "none (no fit)"), ("AF-1_j12", "rung"),
                                                                 ("AF-2_j12", "rung"), ("AF-3_j12", "rung")))
        assert a2 < 0.5 * a1 and max(a1, a2, a3) < 0.2 * a0, (a0, a1, a2, a3)
        aff = [r for r in tab if r["fit"] == "AF-0_ladder_fit_a" and r["scope"] == "all"]
        assert len(aff) == 3 and all(r["leave"] == "none (no fit)" for r in aff)
        print("ok (5) table: n, median, quartiles, share r >= 1, mean saving, rho against AF-0 with the bootstrap interval "
              "recomputed from af_records.csv for every (fit, fold type, pass label); scopes all / case / rung; planted "
              "structure found one pass after the fire, rung left out: r median AF-0 %.3f, AF-1 %.3f, AF-2 %.3f, AF-3 %.3f"
              % (a0, a1, a2, a3))
        # ---- (6) the check stops the job on a perturbed set
        stops = []
        for what in ("r_lin", "field", "file"):
            n2 = os.path.join(root, "p_" + what, "night")
            shutil.copytree(os.path.join(night, "sx"), os.path.join(n2, "sx"))
            shutil.copytree(os.path.join(night, "lin"), os.path.join(n2, "lin"))
            shutil.copytree(os.path.join(night, "j4a"), os.path.join(n2, "j4a"))
            d = os.path.join(n2, "sx", "sx3", "KHr_64_N0226")
            if what == "r_lin":
                rows = rcsv(os.path.join(d, "records.csv"))
                rows[4]["r_lin"] = repr(float(rows[4]["r_lin"]) + 1e-4)
                with open(os.path.join(d, "records.csv"), "w", newline="") as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
            elif what == "field":
                p = os.path.join(d, "step00010.npz")
                zz = dict(np.load(p))
                zz["d_tight_1"] = (zz["d_tight_1"] * np.float32(1.001)).astype(np.float32)
                np.savez(p, **zz)
            else:
                os.remove(os.path.join(d, "step00017.npz"))
            assert run(n2, workers=1) == 5, what
            H2 = os.path.join(n2, "af")
            fl = json.load(open(os.path.join(H2, "done", "af_check_FAILED.json")))
            assert not fl["ok"] and fl["failed"] >= 1 and not os.path.exists(os.path.join(H2, "done", "DONE"))
            assert not os.path.exists(os.path.join(H2, "report", "af_table.csv")) and not os.listdir(os.path.join(H2, "W"))
            bad = [r for r in rcsv(os.path.join(H2, "report", "af_check.csv")) if r["ok"] != "True"]
            assert len(bad) == fl["failed"] and all(r["case"] == "KHr_64" and r["N"] == "226" for r in bad)
            stops.append("%s: %d record(s)" % (what, fl["failed"]))
        print("ok (6) the check stops the job (exit 5, no fit, no table, the records named in af_check.csv) when one r_lin is "
              "changed by 1e-4, one stored field is changed, one file is missing (%s)" % "; ".join(stops))
        # ---- (7) information: updates that are not float32-representable (the real files)
        n3, tr3 = make_set(os.path.join(root, "b"), seed=1, exact32=False)
        rc = run(n3, workers=1)
        fl = json.load(open(os.path.join(n3, "af", "done", "af_check.json" if rc == 0 else "af_check_FAILED.json")))
        print("info (7) float64 truth stored as float32 updates (as the real files), grid 12^3: the check %s; largest "
              "|r - r_lin| %.2e (by label %s); rule 1e-6 x max(1, r_lin)" % (
                  "passes" if rc == 0 else "FAILS on %d records" % fl["failed"], fl["max_dev"],
                  {k: "%.1e" % v for k, v in fl["max_dev_by_label"].items()}))
        assert "jax" not in sys.modules
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
