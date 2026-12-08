"""ht_run.py -- HERMES-vs-HERM test job, 2-D / 3-D children (Sanaa 7 Dec 2026, option B: every 2-D / 3-D case t 0 -> 8,
fields at t 0, 2, 4, 6, 8).  New file.  The paper-anchored runner (pa_run.child_herm: march3, t 0 -> 8, saves, rolling
checkpoint, self-requeue, hermlocked_rec + hl_tables records, metric version) runs UNCHANGED as code; only names are bound
IN MEMORY in this process before pa_run.main is called (the j4_snet_entry pattern):

  arm HERM   nothing bound but the per-pass recorder (locked HERM lock6, exit rule ON, exactly pa_run's scheme)
  arm N2C / N2W   hermlocked.install is wrapped for ONE call: eq_passes.install_corr(sch, N2Corr) runs first, then the lock's
             own install (so the exit rule B 19 acts on HERMES exactly as on HERM; eq_passes' docstring rule).  N2Corr =
             hn_inloop.LazyLinCorr's gate and fire rule UNCHANGED (ALT, gate 0.4: fire at k >= 2 when
             0.4 < min(1, q_gate) <= ... and q_gate <= 2.5 and the previous pass did not fire; full steps only: pieces run
             plain), with the fire = ht_n2 (stage-1c N2 per field, b1_n2c's forward, c = P_0(s N2(x))).
             Charge per fire: ledger key 'nn[n2]' once + 1 axpy (D = d + c); the f price of 'nn[n2]' is the MEASURED fire
             time on the run's card (ht_run time -> done/ht_timing.json) over the case's measured f time (V2 rule).
  every arm  a pass recorder on sch.pass_hook (after hermlocked_rec): per full-step pass t, attempt, k, |d_k|, |D_k|, q (the
             stop rate), q_d (plain), q_D (after the correction), q_gate, fired, |c|, act, test ->
             <run>/seg_XX/ht_passes.csv; pieces: hermlocked_rec's own records (passes per piece level).
  --check    every one of the first CHECK_FIRES fires is compared with ht_n2.fire_np (numpy, same rule): max rel <= 1e-5
             (float32 network on both sides), else AssertionError (the run fails loudly).
RUN layout: one pa RUN per arm: <RUN>/arm_<ARM>/ (pa's runs/<case>/rung<i>/...), inputs shared (scaled.json, options).
    python ht_run.py child --arm HERM|N2C|N2W --ckpt-dir DIR [--check] --out RUN/arm_X --task herm:<case>:<rung>
    python ht_run.py time  --ckpt-dir DIR --out DIR                       (fire timing alone on the card, both arms)
    python ht_run.py plain --out RUN --task herm:<case>:<rung>            (pa_run child, families bound only: identity ref)
    python ht_run.py ref   --out RUN --task ref:<case>:h|h2                (RK3 references of the R / U cases)
    python ht_run.py href  --out RUN/href --task href:<case>:h|h2          (K: HERM self-references at dt_finest/4, /8)
Families K / R / U (ht_spec / ht_fam) are bound in every subcommand before pa_run runs; pa cases are unchanged."""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
PA = os.path.join(S5, "paper_anchored_herm_20261206")
for _d in (HERE, PA, os.path.join(S5, "eqerr_20261122"), os.path.join(S5, "hermes_night_20261129")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import ht_n2 as H  # noqa: E402

GATE, MODE = 0.4, "ALT"
CHECK_FIRES = 20
CHECK_TOL = 1e-5
STATE = dict(rec=None, corr=None, arm=None)


def say(m):
    print("[ht_run %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def layout_of(sch_u):
    shp = tuple(np.shape(sch_u))
    if len(shp) == 4 and shp[0] == 5:
        return "slab" if shp[3] <= 8 and shp[3] < shp[1] else "d3"
    raise SystemExit("ht_run: state shape %s is not a 2-D slab or a 3-D 5-field state" % (shp,))


PASS_COLS = ["att", "t1", "h", "attempt", "k", "nd", "nD", "q", "q_d", "q_D", "q_gate", "fired", "nc_l2raw", "act", "test",
             "phi_pre", "kind", "depth"]


class PassRec(object):
    """per pass of every full-step attempt AND every fallback piece solve (kind 'full' | 'piece', piece level 'depth';
    record only; never raises into the solver)"""

    def __init__(self):
        self.rows, self.err, self.att, self.n_att = [], [], None, 0

    def note_fire(self, k, qg, nd, nc):
        pass

    def handle(self, ev):
        kd = ev.get("kind")
        if kd not in ("full", "piece"):
            return
        e = ev.get("ev")
        if e == "begin":                                  # full attempts numbered 1, 2, ...; piece solves p1, p2, ...
            self.n_cnt = getattr(self, "n_cnt", dict(full=0, piece=0))
            self.n_cnt[kd] += 1
            self.n_att = self.n_cnt[kd] if kd == "full" else "p%d" % self.n_cnt[kd]
            t1 = ev.get("t1") if kd == "full" else (float(ev.get("t0", float("nan"))) + float(ev.get("h", float("nan"))))
            self.att = dict(t1=float(t1 if t1 is not None else float("nan")), h=float(ev.get("h", float("nan"))),
                            attempt=ev.get("attempt") if kd == "full" else "piece", n=self.n_att, kind=kd,
                            depth=(int(ev.get("depth") or 0) if kd == "piece" else ""))
            return
        if e == "pass" and self.att is not None:
            f = lambda k: (None if ev.get(k) is None else float(ev.get(k)))      # noqa: E731
            self.rows.append(dict(att=self.att["n"], t1=self.att["t1"], h=self.att["h"], attempt=self.att["attempt"],
                                  k=int(ev["k"]), nd=f("nd_d") if "nd_d" in ev else f("nd"), nD=f("nD"), q=f("q"),
                                  q_d=f("q_d"), q_D=f("q_D"), q_gate=f("q_gate"), fired=int(bool(ev.get("net_on"))),
                                  nc_l2raw=(None if ev.get("c") is None else float(np.sqrt(np.sum(np.asarray(ev["c"]) ** 2)))),
                                  act=ev.get("act"), test=ev.get("test"), phi_pre=ev.get("phi_pre"), kind=self.att["kind"],
                                  depth=self.att["depth"]))
        if e == "end" and self.att is not None:
            self.rows.append(dict(att=self.att["n"], t1=self.att["t1"], h=self.att["h"], attempt=self.att["attempt"],
                                  k=-1, act="end", test=ev.get("reason"), fired=0, q=None, kind=self.att["kind"],
                                  depth=self.att["depth"]))
            self.att = None

    def dump(self, d):
        os.makedirs(d, exist_ok=True)
        cols = PASS_COLS
        with open(os.path.join(d, "ht_passes.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in self.rows:
                w.writerow({k: ("%.10g" % v if isinstance(v, float) else v) for k, v in r.items()})
        with open(os.path.join(d, "ht_passes_errors.json"), "w") as fh:
            json.dump(self.err, fh)


def make_corr(P, layout, rec, check, mode=None):
    import hn_inloop as HI

    class N2Corr(HI.LazyLinCorr):
        """hn_inloop's gate / fire rule (inherited, unchanged) with the N2 fire; charge = one 'nn[n2]' call + 1 axpy"""
        name = "n2"

        def __init__(self):
            HI.LazyLinCorr.__init__(self, np.zeros((5, 1)), np.ones(5), mode or MODE, GATE, rec)
            self.P_np, self.layout = P, layout
            self.chk = dict(on=bool(check), checked=0, max_rel=0.0, failed=0, tol=CHECK_TOL)
            self.ctx = None                               # ht_piece sets {'kind': 'piece', 'depth', 't0', 'h'} per call
            self.by_kind = dict(full=0, piece=0)
            self.by_depth = {}
            self.fire_log = []

        def _ensure(self):
            if not self._ready:
                f = H.fire_fn(self.P_np, self.layout)
                self.fn = lambda W, sigma, d, dp: f(d, dp)
                self._ready = True

        def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
            c, info = HI.LazyLinCorr.correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu)
            if c is not None:
                cx = self.ctx or dict(kind="full", depth=None)
                self.by_kind[cx["kind"]] += 1
                if cx["kind"] == "piece":
                    self.by_depth[str(cx["depth"])] = self.by_depth.get(str(cx["depth"]), 0) + 1
                if len(self.fire_log) < 100000:
                    self.fire_log.append(dict(kind=cx["kind"], depth=cx.get("depth"), k=int(it), q_gate=float(qg),
                                              h=float(h), t0=cx.get("t0")))
                info = dict(info or {}, fire_kind=cx["kind"], fire_depth=cx.get("depth"))
            if c is not None and self.chk["on"] and self.chk["checked"] < CHECK_FIRES:
                cr = H.fire_np(self.P_np, np.asarray(d), np.asarray(nv["d_prev"]), self.layout)
                cn = np.asarray(c)
                r = float(np.max(np.abs(cn - cr)) / max(float(np.max(np.abs(cr))), 1e-300))
                self.chk["checked"] += 1
                self.chk["max_rel"] = max(self.chk["max_rel"], r)
                if not (np.all(np.isfinite(cn)) and r <= CHECK_TOL):
                    self.chk["failed"] += 1
                    raise AssertionError("ht_run: fire check at k %s: max rel %.3e (tol %g)" % (it, r, CHECK_TOL))
            return c, info

        def charge(self, sch, n):
            sch.led.charge("nn[n2]", 1)
            sch._V("axpy", n, 1)
    return N2Corr()


def bind(arm, ckpt_dir, check):
    """bind pa_run.scheme_checked for this process (HERM: recorder only; N2C / N2W: install_corr before the lock)"""
    import pa_run as R
    sc0 = R.scheme_checked
    rec = PassRec()
    STATE.update(rec=rec, arm=arm)

    def scheme_checked(a, cx):
        from integrators.scheme import hermlocked as HL
        il0 = HL.install
        if arm != "HERM":
            import eq_passes as EP
            import ht_piece as HP
            lay = layout_of(cx.S.u)
            if arm == "Z0":                              # test arm: c = 0 with the gate evaluated (hn_inloop's I1)
                corr = make_corr(None, lay, None, False, mode="zero")
            else:
                P = H.load(os.path.join(ckpt_dir, "%s_params_final.pkl" % H.ARMS[arm]["name"]), arm)
                corr = make_corr(P, lay, None, check)
            STATE.update(corr=corr, layout=lay)

            def install(sch, *aa, **kw):
                EP.install_corr(sch, corr)               # full steps (eq_passes 'corr')
                HP.install_piece_corr(sch, corr)         # every fallback piece (ht_piece, Sanaa 7 Dec)
                return il0(sch, *aa, **kw)
            HL.install = install
        try:
            sch, prob, diff, live = sc0(a, cx)
        finally:
            HL.install = il0
        STATE["sch"] = sch
        h0 = sch.pass_hook

        def hook(ev):
            if h0 is not None:
                h0(ev)
            try:
                rec.handle(ev)
            except Exception as ex:                       # noqa: BLE001  record only
                if len(rec.err) < 20:
                    rec.err.append("%s: %s" % (type(ex).__name__, str(ex)[:200]))
        sch.pass_hook = hook
        if arm != "HERM":
            live = dict(live, hermes=dict(arm=arm, mode=MODE, gate=GATE, gate_rule="k >= 2, 0.4 < min(1, q_gate), "
                                          "q_gate <= 2.5, not after a fire (ALT), full steps only", exit_rule="ON",
                                          eq_variant=getattr(sch, "eq_variant", None)))
        return sch, prob, diff, live
    R.scheme_checked = scheme_checked
    return R


def child(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--arm", required=True, choices=("HERM", "N2C", "N2W", "Z0"))
    p.add_argument("--ckpt-dir", default="")
    p.add_argument("--check", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--task", required=True)
    a = p.parse_args(argv)
    if a.arm not in ("HERM", "Z0"):
        H.load(os.path.join(a.ckpt_dir, "%s_params_final.pkl" % H.ARMS[a.arm]["name"]), a.arm)   # guard first (exit 2)
    import ht_fam as F
    F.bind(a.task, a.out)                     # the K / R / U families (pa cases delegated unchanged)
    R = bind(a.arm, a.ckpt_dir, a.check)
    d = R.tdir(a.out, a.task)
    rc = R.main(["child", "--out", a.out, "--task", a.task])
    segs = sorted(x for x in os.listdir(d) if x.startswith("seg_")) if os.path.isdir(d) else []
    sd = os.path.join(d, segs[-1]) if segs else d
    STATE["rec"].dump(sd)
    corr = STATE.get("corr")
    info = dict(arm=a.arm, rc=rc, task=a.task, exit_rule="ON", mode=(MODE if a.arm != "HERM" else None),
                gate=(GATE if a.arm != "HERM" else None), layout=STATE.get("layout"),
                ckpt=(H.ARMS[a.arm] if a.arm in H.ARMS else None), fires=(corr.cnt if corr else None),
                fires_by_kind=(corr.by_kind if corr else None), fires_piece_by_depth=(corr.by_depth if corr else None),
                piece_corr=(getattr(STATE.get("sch"), "ht_piece_cnt", None)),
                check=(corr.chk if corr else None), n_pass_rows=len(STATE["rec"].rows), family=F.summary(),
                utc=time.strftime("%FT%TZ", time.gmtime()))
    with open(os.path.join(sd, "ht_arm.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    if corr is not None:                                 # every fire: full step or piece, piece level, pass k, q_gate
        with open(os.path.join(sd, "ht_fires.json"), "w") as fh:
            json.dump(corr.fire_log, fh)
    say("child %s %s rc %s fires %s" % (a.arm, a.task, rc, info["fires"]))
    return rc


def plain_cmd(argv):
    """pa_run's child with ONLY the families bound (no recorder, no scheme binding): the HERM identity reference for a
    K / R / U task and for C0 (its rung 4 exists only with ht_spec bound; rungs 0..3 are pa's)"""
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", required=True)
    p.add_argument("--task", required=True)
    a = p.parse_args(argv)
    import ht_fam as F
    R = F.bind(a.task, a.out)
    rc = R.main(["child", "--out", a.out, "--task", a.task])
    say("plain %s rc %s family %s" % (a.task, rc, F.summary()))
    return rc


def ref_cmd(argv):
    """the reference legs of a K / R / U case through pa_run.child_ref (SSP-RK3 h = min(dt_finest / 4,
    0.8 sqrt(3) / lambda_max(J(u0))) on the 0.1 grid, + the h/2 leg) with the families bound; C0's reference is REUSED
    from the campaign (refused here)"""
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", required=True)
    p.add_argument("--task", required=True)
    a = p.parse_args(argv)
    k, cid, leg = a.task.split(":")
    import ht_spec as HS
    if k != "ref" or not HS.is_new(cid):
        raise SystemExit("ht_run ref: %s is not a reference task of a new family (C0's is reused)" % a.task)
    import ht_fam as F
    R = F.bind(a.task, a.out)
    rc = R.main(["child", "--out", a.out, "--task", a.task])
    say("ref %s rc %s" % (a.task, rc))
    return rc


def href_cmd(argv):
    """a K HERM self-reference leg (Sanaa 7 Dec, job 2): href:<case>:h|h2 = locked HERM (lock6, exit rule ON), the test
    runs' family build and flux, from u(0), t 0 -> 8, at h_ref = dt_finest / 4 (h) or h_ref / 2 (h2); run as the plain
    HERM child (pa_run child, families bound only) of the pa task herm:<case>:19 | :20 in RUN/href"""
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", required=True)
    p.add_argument("--task", required=True)
    a = p.parse_args(argv)
    import ht_spec as HS
    t = HS.href_pa_task(a.task)
    import ht_fam as F
    R = F.bind(t, a.out)
    rc = R.main(["child", "--out", a.out, "--task", t])
    say("href %s (= %s) rc %s family %s" % (a.task, t, rc, F.summary()))
    return rc


def time_cmd(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shapes", default="d3:5x64x64x64,slab:5x64x128x5,slab:5x256x512x5")
    a = p.parse_args(argv)
    import jax
    jax.config.update("jax_enable_x64", True)
    res = dict(device=str(jax.devices()[0]), rule="5 warm-ups, median of 30 blocked calls, fire alone", fires={})
    for arm in H.ARMS:
        P = H.load(os.path.join(a.ckpt_dir, "%s_params_final.pkl" % H.ARMS[arm]["name"]), arm)
        for sp in a.shapes.split(","):
            lay, s = sp.split(":")
            shape = tuple(int(v) for v in s.split("x"))
            med, ts = H.time_fire(H.fire_fn(P, lay), shape)
            res["fires"]["%s|%s|%s" % (arm, lay, s)] = dict(median_s=med, min_s=min(ts), max_s=max(ts))
            say("%s %s %s: %.3e s" % (arm, lay, s, med))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ht_timing.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return 0


def ftime_cmd(argv):
    """the case's f (RHS evaluation) timed ALONE on the card by the same rule, and the fire of both arms on the case's own
    state shape -> price per fire in f = t_fire / t_f  (net-price-measured rule; feature builds are inside the fire and
    are the network's inputs only: s, the division and the cast)"""
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--run", required=True, help="a pa RUN holding scaled.json")
    p.add_argument("--case", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    import pa_run as R          # first: its import puts lecoanet_kh2d (lk_ctx) on sys.path (job 32110605: ModuleNotFoundError)
    import ht_fam as F
    F.bind(None, a.run, a.case)  # the K / R / U families (pa cases unchanged)
    import lk_ctx as LC
    LC.enable_x64()
    import jax
    import pa_ctx as X
    coef, nu = R.scaled(a.run, a.case)
    cx = X.make_ctx(a.case, coef, n_scale=R.N_SCALE)
    u = cx.S.u
    f = jax.jit(lambda v: cx.ops._f(v))
    for _ in range(5):
        jax.block_until_ready(f(u))
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        jax.block_until_ready(f(u))
        ts.append(time.perf_counter() - t0)
    tf = float(np.median(ts))
    lay = layout_of(u)
    res = dict(case=a.case, device=str(jax.devices()[0]), shape=list(np.shape(u)), layout=lay, t_f_median_s=tf,
               rule="5 warm-ups, median of 30 blocked calls, alone", arms={})
    for arm in H.ARMS:
        P = H.load(os.path.join(a.ckpt_dir, "%s_params_final.pkl" % H.ARMS[arm]["name"]), arm)
        med, _ = H.time_fire(H.fire_fn(P, lay), tuple(np.shape(u)))
        res["arms"][arm] = dict(t_fire_median_s=med, price_f_per_fire=med / tf)
        say("%s %s: fire %.3e s, f %.3e s -> %.3f f per fire" % (a.case, arm, med, tf, med / tf))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ht_price_%s.json" % a.case), "w") as fh:
        json.dump(res, fh, indent=1)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    import ht_spec as HS
    HS.trace_imports()
    cmds = dict(child=child, time=time_cmd, ftime=ftime_cmd, plain=plain_cmd, ref=ref_cmd, href=href_cmd)
    if not argv or argv[0] not in cmds:
        raise SystemExit("ht_run: %s" % " | ".join(cmds))
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
