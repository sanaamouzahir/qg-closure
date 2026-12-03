"""ms_run.py -- ONE locked-HERM run (exit rule ON, arm herm_lock6, plain, no net) of a Lecoanet slab rung through the
SAME production entry as the sweep (bn_lock_run.run -> hl_job10.run_cs -> cs_solver HERM, hermlocked lock6), plus a
RECORD-ONLY pass-hook recorder of the divergent mode at every REJECTED full-step attempt (Sanaa go 30 Nov).

At the rejecting pass k of a full-step attempt (pass event act == 'reject', kind 'full') the solver's own event gives
u^(k) (ev['u']), d_k = G(u^(k)) - u^(k) (ev['d'], the update the pass applies: u^(k+1) = u^(k) + d_k; plain HERM, no
net, so D_k = d_k) and the rate q_k it read (ev['q']).  d_(k-1) is the previous pass's ev['d'] of the SAME attempt
(reference kept, reset at every 'begin').  With the run's own scheme-norm weights w_f (the problem's .w, the weights its
norm uses):
    <a, b>_S = sum_f w_f^2 sum_i a_f(i) b_f(i)        (Test 1 spec)
    lam = <d_k, d_(k-1)>_S / |d_(k-1)|_S^2,   cos_S = <d_k, d_(k-1)>_S / (|d_k|_S |d_(k-1)|_S)
the same per field f (rho, rho u, rho v, rho w, E), the field shares |d_k|_f^2 / |d_k|_S^2, and per field the cell of
max |d_k| (indices, cell-centre x, y, z; the slab is N x 2N x 5: x = axis 0, the paper's vertical = axis 1 ('y'), the
5-cell thickness = axis 2) with d_k and d_(k-1) there.  Consistency columns: our |d_k|_S vs the solver's |d_k|
(ev['nd']), our |d_k| / |d_(k-1)| vs the solver's q_k.  Also h max sum_i |v_i| / dx_i (advective) and
h max c sum_i 1 / dx_i (sound) on u^(k); the bn_herm scalars ch19..ch25 of the same pass (the stored CFL / heat
numbers) are joined at the end by (step, solve, k).

Samples: full fields d_k, d_(k-1), u^(k) (float64 npz) at the rejected attempts of steps >= next_due (next_due advances
by --sample-every after each dump), at most --max-samples per run.

Record only: the hook calls the solver's recorder first, reads arrays, never writes into the scheme, charges no ledger
(no p.norm / p.dot of the counted problem; own jitted reductions on the weights), and any exception is recorded, never
raised.  The identity check (ms_ident.py) verifies that the iteration is unchanged.
    <jax py> -B lk_chain.py entry ms_run.py run --config CFG --case C --N n --out-root O --max-steps S --rec R
        [--sample-every s] [--max-samples m] [--no-rec]
--no-rec: the identical run without the recorder (control).  Exit: bn_lock_run's codes; 8 if the recorder failed."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
HLD = os.path.join(S5, "hermlocked")
LKD = os.path.join(S5, "lecoanet_kh2d")
for _d in (HLD, BNV, LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E")
COLS = (["run", "case", "grid", "chi", "N", "dt", "step", "solve", "attempt", "t_from", "t1", "h", "k", "q_solver",
         "nd_solver", "nd_prev_solver", "nd_S", "nd_prev_S", "q_ours", "rel_nd_vs_solver", "ip_S", "lam", "cos_S",
         "adv_cfl", "sound_cfl", "sampled", "sample_file"] +
        ["%s_%s" % (x, f) for x in ("lam", "cos", "share", "share_prev") for f in FIELDS] +
        ["%s_%s" % (x, f) for f in FIELDS for x in ("imax_i", "imax_j", "imax_l", "x", "y", "z", "dk_at", "dkm1_at")] +
        ["ch19", "ch20", "ch21", "ch22", "ch23", "ch24", "ch25"])
BOX = dict(rows=[], err=[], n_reject=0, n_samples=0, w=None, sch=None)


def mode_stats(dk, dp, ww, xp):
    """per-field <dk,dk>, <dp,dp>, <dk,dp> with weights ww (broadcast to the field axis); host floats"""
    ax = tuple(range(1, dk.ndim))
    a = xp.sum(ww * dk * dk, axis=ax)
    b = xp.sum(ww * dp * dp, axis=ax)
    c = xp.sum(ww * dk * dp, axis=ax)
    return [float(x) for x in a], [float(x) for x in b], [float(x) for x in c]


def derived(aa, bb, cc):
    """totals and per-field lam / cos / shares from the per-field sums (pure python)"""
    import math
    A, B, C = sum(aa), sum(bb), sum(cc)
    out = dict(nd_S=math.sqrt(max(A, 0.0)), nd_prev_S=math.sqrt(max(B, 0.0)), ip_S=C,
               lam=(C / B if B > 0 else None), cos_S=(C / math.sqrt(A * B) if A > 0 and B > 0 else None),
               q_ours=(math.sqrt(A / B) if B > 0 else None))
    for i, f in enumerate(FIELDS):
        out["lam_" + f] = cc[i] / bb[i] if bb[i] > 0 else None
        out["cos_" + f] = cc[i] / math.sqrt(aa[i] * bb[i]) if aa[i] > 0 and bb[i] > 0 else None
        out["share_" + f] = aa[i] / A if A > 0 else None
        out["share_prev_" + f] = bb[i] / B if B > 0 else None
    return out


def weights_of(sch, u, xp):
    raw = getattr(sch, "prob_raw", None)
    w = getattr(raw, "w", None)
    if w is None:
        w = getattr(sch.p, "w")
    w = xp.asarray(w)
    if w.size == u.shape[0]:
        w = w.reshape((u.shape[0],) + (1,) * (u.ndim - 1))
    return w * w, w


class Recorder(object):
    def __init__(self, a, run_id, rec_dir):
        import lk_chain as LKC
        import lk_phys as PH
        c = LKC.case_of_label(a.case)
        self.meta = dict(run=run_id, case=a.case, grid=c["N"], chi=c["chi"], N=int(a.N))
        self.dx = PH.dx_of(c["N"])
        self.rec_dir = rec_dir
        self.every = max(1, int(a.sample_every))
        self.max_samples = int(a.max_samples)
        self.next_due = 0
        self.cur = None
        os.makedirs(os.path.join(rec_dir, "samples"), exist_ok=True)

    def install(self, K):
        inst0 = K.install
        me = self

        def install_(sch, rec, *aa, **kw):
            out = inst0(sch, rec, *aa, **kw)
            s = out if out is not None else sch
            r0 = s.pass_hook
            s.pass_hook = me.make_hook(s, rec, r0)
            BOX["sch"] = s
            return out
        K.install = install_

    def make_hook(self, sch, rec, r0):
        me = self

        def hook(ev):
            if r0 is not None:
                r0(ev)                                   # the solver's own recorder first, unchanged
            try:
                me.on_event(sch, rec, ev)
            except Exception as ex:                      # noqa: BLE001  record only: never breaks the run
                if len(BOX["err"]) < 20:
                    BOX["err"].append("%s: %s" % (type(ex).__name__, str(ex)[:300]))
        return hook

    def on_event(self, sch, rec, ev):
        if ev.get("kind") != "full":
            return
        if ev.get("ev") == "begin":
            self.cur = dict(attempt=ev.get("attempt"), h=float(ev["h"]), t1=float(ev["t1"]), d=None, nd=None)
            return
        if ev.get("ev") != "pass" or self.cur is None:
            return
        if ev.get("act") == "reject" and self.cur["d"] is not None:
            self.record(sch, rec, ev)
        self.cur["d"], self.cur["nd"] = ev.get("d"), ev.get("nd")

    def record(self, sch, rec, ev):
        import numpy as np
        xp = sch.p.xp
        dk, dp, u = ev["d"], self.cur["d"], ev["u"]
        ww, w = weights_of(sch, u, xp)
        if BOX["w"] is None:
            BOX["w"] = [float(x) for x in np.asarray(w).ravel()]
        aa, bb, cc = mode_stats(dk, dp, ww, xp)
        r = dict(self.meta)
        row = getattr(rec, "_last_row", None) or {}
        h = self.cur["h"]
        q = ev.get("q")
        r.update(dt=float(getattr(sch, "_bn_dt", None) or h), step=row.get("step"), solve=row.get("solve"),
                 attempt=self.cur["attempt"], t_from=self.cur["t1"] - h, t1=self.cur["t1"], h=h, k=int(ev["k"]),
                 q_solver=(None if q is None else float(q)), nd_solver=float(ev["nd"]),
                 nd_prev_solver=(None if self.cur["nd"] is None else float(self.cur["nd"])))
        r.update(derived(aa, bb, cc))
        r["rel_nd_vs_solver"] = abs(r["nd_S"] - r["nd_solver"]) / max(abs(r["nd_solver"]), 1e-300)
        g = float(getattr(sch.fields, "g", 5.0 / 3.0))
        rho = u[0]
        v = u[1:4] / rho
        p = (g - 1.0) * (u[4] - 0.5 * rho * xp.sum(v * v, axis=0))
        cs = xp.sqrt(xp.maximum(g * p / rho, 0.0))
        adv = 0.0
        for i, d in enumerate(self.dx):
            adv = adv + xp.abs(v[i]) * h / float(d)
        r["adv_cfl"] = float(xp.max(adv))
        r["sound_cfl"] = float(xp.max(cs)) * h * sum(1.0 / float(d) for d in self.dx)
        n = dk.shape[1:]
        im = np.asarray(xp.argmax(xp.abs(dk).reshape(dk.shape[0], -1), axis=1))
        dkf = np.asarray(dk.reshape(dk.shape[0], -1)[np.arange(dk.shape[0]), im])
        dpf = np.asarray(dp.reshape(dp.shape[0], -1)[np.arange(dp.shape[0]), im])
        for fi, f in enumerate(FIELDS):
            ijl = np.unravel_index(int(im[fi]), n)
            r.update({"imax_i_" + f: int(ijl[0]), "imax_j_" + f: int(ijl[1]), "imax_l_" + f: int(ijl[2]),
                      "x_" + f: (ijl[0] + 0.5) * self.dx[0], "y_" + f: (ijl[1] + 0.5) * self.dx[1],
                      "z_" + f: (ijl[2] + 0.5) * self.dx[2], "dk_at_" + f: float(dkf[fi]),
                      "dkm1_at_" + f: float(dpf[fi])})
        BOX["n_reject"] += 1
        r["sampled"] = 0
        st = r["step"]
        if (st is not None and int(st) >= self.next_due and BOX["n_samples"] < self.max_samples):
            fn = "%s_s%05d_a%s_k%d.npz" % (self.meta["run"], int(st), self.cur["attempt"], r["k"])
            p_ = os.path.join(self.rec_dir, "samples", fn)
            np.savez(p_ + ".tmp.npz", d_k=np.asarray(dk), d_km1=np.asarray(dp), u_k=np.asarray(u),
                     w=np.asarray(w), dx=np.asarray(self.dx), dt=r["dt"], h=h, t_from=r["t_from"], t1=r["t1"],
                     step=int(st), k=r["k"], q_solver=(np.nan if q is None else float(q)), N=self.meta["N"],
                     chi=self.meta["chi"], fields=np.asarray(FIELDS))
            os.replace(p_ + ".tmp.npz", p_)
            BOX["n_samples"] += 1
            self.next_due = int(st) + self.every
            r.update(sampled=1, sample_file=fn)
        BOX["rows"].append(r)


def join_bn(rows, bn_rows):
    idx = {(str(b.get("step")), str(b.get("solve")), str(b.get("k"))): b for b in bn_rows}
    for r in rows:
        b = idx.get((str(r.get("step")), str(r.get("solve")), str(r.get("k"))))
        for c in ("ch19", "ch20", "ch21", "ch22", "ch23", "ch24", "ch25"):
            r[c] = None if b is None else b.get(c)
    return rows


def write_csv(p, rows, cols):
    with open(p + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(p + ".tmp", p)


def run(a, cfg):
    import bn_lock_run as B
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    rid = "%s_N%04d" % (a.case, int(a.N))
    R = None
    if not a.no_rec:
        R = Recorder(a, rid, a.rec)
        R.install(K)                    # before bn_lock_run wraps K.install: bn's hook -> ours -> nof's recorder
    t0 = time.time()
    rc = B.run(a, cfg)
    if a.no_rec:
        return rc
    import bn_herm as BH
    join_bn(BOX["rows"], BH.BOX["rows"])
    os.makedirs(a.rec, exist_ok=True)
    write_csv(os.path.join(a.rec, "ms_scalars.csv"), BOX["rows"], COLS)
    write_csv(os.path.join(a.rec, "ms_samples_index.csv"), [r for r in BOX["rows"] if r.get("sampled")], COLS)
    rels = [r["rel_nd_vs_solver"] for r in BOX["rows"]]
    meta = dict(R.meta, rc=rc, wall_s=time.time() - t0, max_steps=a.max_steps, n_reject_recorded=BOX["n_reject"],
                n_samples=BOX["n_samples"], sample_every=R.every, max_samples=R.max_samples, weights_w=BOX["w"],
                hook_errors=BOX["err"], config_sha256=cfg.get("_sha256"), arm="herm_lock6", exit_rule="on",
                max_rel_nd_vs_solver=(max(rels) if rels else None),
                consistency_ok=bool(rels) and max(rels) < 1e-10,
                rule="recorded at every rejected full-step attempt (act reject, kind full) with a previous pass; "
                     "S inner product with the problem's weights w (sum_f w_f^2 sum_i a b)")
    with open(os.path.join(a.rec, "ms_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    print("[ms_run] %s rc %s: %d rejected attempts recorded, %d samples, hook errors %d, max rel |d| diff %s" % (
        rid, rc, BOX["n_reject"], BOX["n_samples"], len(BOX["err"]), meta["max_rel_nd_vs_solver"]), flush=True)
    if BOX["err"] and rc in (0, 6):
        return 8
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--config", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--rec", default=None)
    ap.add_argument("--sample-every", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=40)
    ap.add_argument("--no-rec", action="store_true")
    a = ap.parse_args(argv)
    if not a.no_rec and not a.rec:
        ap.error("--rec is required unless --no-rec")
    cfg = json.load(open(a.config))
    cfg["_sha256"] = hashlib.sha256(open(a.config, "rb").read()).hexdigest()
    return run(a, cfg)


if __name__ == "__main__":
    sys.exit(main())
