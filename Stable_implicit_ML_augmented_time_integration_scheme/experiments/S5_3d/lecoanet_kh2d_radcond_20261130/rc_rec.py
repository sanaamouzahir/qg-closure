"""rc_rec.py -- ONE locked-HERM run (plain, no net) of a Lecoanet slab rung through the SAME production entry as the
sweep, plus a RECORD-ONLY pass-hook recorder of EVERY pass of EVERY attempt (full-step attempts and fallback pieces),
and (optional) field samples.  The model is lk_mode_sign_20261130/ms_run.py (which records only the rejecting pass of
rejected full-step attempts); the install pattern, the S inner product and the weights are ms_run's, unchanged.

Arms:   --arm on   exit rule ON   bn_lock_run.run(a, cfg)   (arm herm_lock6)
        --arm off  exit rule OFF  lk_herm_arm.run(a, cfg)   (arm herm_lock6_noexit)
    <jax py> -B lk_chain.py entry rc_rec.py run --arm on|off --config CFG --case C --N n --out-root O --rec R
        [--max-steps k] [--samples] [--acc-max A] [--rej-max B] [--max-bytes M] [--no-rec]
    (or through rc_chain.py entry, which wraps lk_chain.entry after its apply())
--no-rec: the identical run with NOTHING installed (control of the identity check, ms_ident.py).
Exit: the delegate's code; 8 if the recorder had errors and the delegate returned 0 or 6.

The events (rhem3.pass_hook; keys verified in integrators/scheme/rhem3.py and nof_core.PassRecorder._event):
    begin full   ev, kind='full', attempt, u0, h, t1, nu                     (rhem3 3044; no t0)
    begin piece  ev, kind='piece', u0, uP, t0, h, nu, depth                  (rhem3 3147; no attempt, no t1)
    pass         ev, kind, k, u (iterate BEFORE the update), d, nd, nu, q, act, test   (rhem3 3248, full and piece alike;
                 plain HERM: no D / c keys).  act: None (go on) | 'stop' | 'reject'
    end          ev, kind, ok, reason, u (None when not ok)                  (rhem3 3107 / 3126 / 3214 / 3240)
h is NOT in the pass event: it is kept from the attempt's begin event.  An attempt may close WITHOUT a rejecting pass
(non-finite iterate, pass cap, an exception in a piece): the end event's ok decides accepted / rejected; the last
pass's act is recorded beside it (act 'stop' <-> ok true, act 'reject' <-> ok false wherever a deciding pass exists).

Step / solve of a pass: nof's recorder resets rec._last_row to None in the finally of its __call__ (nof_core 467-469),
so after the solver's recorder returned _last_row is empty; the row it just appended is rec.passes[-1] (nof_core 620).
We read _last_row first (as ms_run), then rec.passes[-1] (checked against the event's kind and k), then rec.cur.

Per pass, one row of R/rc_passes.csv (COLS, fixed header; written at the end, also when the delegate raises):
    <a, b>_S = sum_f w_f^2 sum_i a_f(i) b_f(i)     w = the problem's own weights (ms_run.weights_of)
    nd_S = |d_k|_S,  nd_<f> = sqrt of field f's S sum,  share_<f> = field f's part of |d_k|_S^2
    lam = <d_k, d_(k-1)>_S / |d_(k-1)|_S^2,  cos_S,  the same per field (lam_<f>, cos_<f>),
    lam_carrier = the field with the largest |<d_k, d_(k-1)>_f| (the per-field numerator, S weighted)
    k = 0 (no previous d in the attempt): lam / cos / q_ours empty
    the cell of max |d_k| over all fields (raw units): imax_field, i, j, l, x, y, value; the same for w_f |d_k| (wmax_*)
    hk_025, hk_0375: the share of the S-weighted fluctuation energy of d_k (sum over fields of w_f^2 |FFT(d_f - mean)|^2)
        at Euclidean |k| > 0.25 N and > 0.375 N, k_d = fftfreq(n_d, dx_d) per axis in cycles per unit length, all three
        axes, N = 1 / dx_x (lk_patch.hf_fraction's convention: |k| > kcut_frac / dx_x; its default 24/64 = 0.375)
    rel_nd_vs_solver = | nd_S - nd_solver | / |nd_solver|   (consistency, as ms_run)
    level: 'full' for a full-step attempt, 'dt/2^m' for a piece (m from h / dt; dt = the step's dt, taken by our own
        record-only wrapper of sch.step)

Field samples (--samples; meant for the exit-ON arm): at most A accepted and B rejected attempts per run (the first
ones met).  The class of an attempt is known only when it closes, so every attempt is buffered as host numpy while a
quota is open and written at its end event when its class still has room:
    samples/<run>_s<step>_v<solve>_<acc|rej>.npz   d (n_pass, 5, N, 2N) float32 = d_j of EVERY pass on the z plane 0,
        u_start (5, N, 2N) float32 = the iterate at the start of the attempt (the u of its first pass event), piece_u0
        (pieces: the begin event's u0, same plane), per pass k / q / nd_solver / nd_S / act and z_dev = max |d - d[...,:1]|
    samples/<run>_hist_s<step>.npz                 float64 FULL arrays: every array-valued key of the dict S handed to
        sch.step at the step's start (u, um, uq, f, fm, fq, Jf) + t + the scalar keys (e_prev, crate, crate_p) + dt.
        Written ONCE per step and shared by all sampled attempts of that step (hist_file in the index).
S is taken by a record-only wrapper of sch.step (the pattern of nof_core.install / bn_herm.install: the wrapper calls
the original with the same arguments and returns its result unchanged); a shallow copy of the dict is kept (references
only, no array copy, nothing written back).  np.savez to a tmp name, then os.replace.  A running byte total is kept;
when the next write would pass --max-bytes (default 6e9) sampling stops for the rest of the run (recorded).
R/rc_samples_index.csv: one row per sampled attempt.  R/rc_meta.json: counts, errors, weights, bytes, what is NOT stored.

NOT stored (plainly): the solver's GMRES warm-start guesses, the scheme's own per-attempt / per-step internal state
(the reference estimate cache the relative stop reads, predictor state after a fallback, skip-after-fallback flags,
solve logs), and for pieces the full float64 state the piece starts from (only its plane in float32).  S's own scalar
e_prev IS saved when it is a number, but the stop rule's working copy inside the scheme is not.  A rerun of the step
from the saved S therefore reproduces the recorded passes only if those internals do not matter for that step.

Record only: the hook calls the solver's recorder first, only reads arrays, never writes into the scheme, charges no
ledger (no p.norm / p.dot of the counted problem; own xp reductions with the weights), and any exception is appended
to an error list (max 20), never raised.  Importable without jax (jax / numpy are imported inside functions).
    python rc_rec.py selftest      numpy-only unit check (hk shares, mode stats, a fake-scheme pass through the hook)"""
import argparse
import csv
import hashlib
import json
import math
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
CUTS = (0.25, 0.375)                                     # hk_025, hk_0375: |k| > cut * N (N = 1 / dx_x)
ARMS = {"on": ("herm_lock6", "on"), "off": ("herm_lock6_noexit", "off")}
HIST_SCALARS = ("t", "e_prev", "crate", "crate_p")
N_FULL = 8                                               # size_estimate: full float64 arrays per attempt (S has 7)
COLS = (["run", "arm", "exit_rule", "case", "grid", "N", "dt", "step", "solve", "attempt", "kind", "level", "depth",
         "h", "k", "act", "test", "q_solver", "nd_solver", "nd_S", "nd_prev_S", "q_ours", "rel_nd_vs_solver"] +
        ["nd_" + f for f in FIELDS] +
        ["lam", "cos_S"] +
        ["%s_%s" % (x, f) for x in ("lam", "cos", "share") for f in FIELDS] +
        ["lam_carrier", "imax_field", "imax_i", "imax_j", "imax_l", "imax_x", "imax_y", "imax_val",
         "wmax_field", "wmax_i", "wmax_j", "wmax_l", "wmax_val", "hk_025", "hk_0375", "sampled"])
ICOLS = ["file", "step", "solve", "attempt", "kind", "level", "accepted", "n_passes", "bytes", "z_dev_max",
         "act_last", "reason", "h", "hist_file", "hist_bytes"]
NOT_STORED = ("NOT stored: the solver's GMRES warm-start guesses; the scheme's internal per-attempt / per-step state "
              "(the reference estimate the relative stop reads, predictor state after a fallback, skip-after-fallback "
              "flags, solve logs); for pieces the full float64 state the piece starts from (only its z plane 0 in "
              "float32).  S's scalar e_prev is saved when it is a number, the stop rule's working copy inside the "
              "scheme is not.  A rerun of the step from the saved S reproduces the recorded passes only if those "
              "internals do not matter for that step.  d and the start iterate are float32 on ONE z plane (index 0); "
              "z_dev (max |d - d[..., :1]|, per pass) says how far d is from z-uniform.")


def new_box():
    return dict(rows=[], err=[], n_events=0, n_pass=0, n_attempts=0, n_acc=0, n_rej=0, n_acc_s=0, n_rej_s=0,
                index=[], bytes=0, bytes_stop=None, hist_done={}, hist_skipped={}, w=None, sch=None, S=None, dt=None,
                hook_s=0.0, step_wrapped=False)


BOX = new_box()


# ------------------------------------------------------------------------------------------------ pure numerics
def mode_stats(dk, dp, ww, xp):
    """ms_run.mode_stats: per-field <dk,dk>, <dp,dp>, <dk,dp> with weights ww (= w^2, broadcast); host floats.
    dp None (pass 0): only <dk,dk>"""
    ax = tuple(range(1, dk.ndim))
    a = [float(x) for x in xp.sum(ww * dk * dk, axis=ax)]
    if dp is None:
        return a, None, None
    b = xp.sum(ww * dp * dp, axis=ax)
    c = xp.sum(ww * dk * dp, axis=ax)
    return a, [float(x) for x in b], [float(x) for x in c]


def derived(aa, bb, cc):
    """totals and per-field norms / lam / cos / shares from the per-field S sums (pure python).  bb, cc None = pass 0"""
    A = sum(aa)
    out = dict(nd_S=math.sqrt(max(A, 0.0)), nd_prev_S=None, lam=None, cos_S=None, q_ours=None, lam_carrier=None)
    for i, f in enumerate(FIELDS):
        out["nd_" + f] = math.sqrt(max(aa[i], 0.0))
        out["share_" + f] = aa[i] / A if A > 0 else None
        out["lam_" + f] = out["cos_" + f] = None
    if bb is None:
        return out
    B, C = sum(bb), sum(cc)
    out.update(nd_prev_S=math.sqrt(max(B, 0.0)), lam=(C / B if B > 0 else None),
               cos_S=(C / math.sqrt(A * B) if A > 0 and B > 0 else None), q_ours=(math.sqrt(A / B) if B > 0 else None))
    for i, f in enumerate(FIELDS):
        out["lam_" + f] = cc[i] / bb[i] if bb[i] > 0 else None
        out["cos_" + f] = cc[i] / math.sqrt(aa[i] * bb[i]) if aa[i] > 0 and bb[i] > 0 else None
    out["lam_carrier"] = FIELDS[max(range(len(cc)), key=lambda i: abs(cc[i]))]
    return out


def weights_of(sch, u, xp):
    """ms_run.weights_of: (w^2, w) of the problem's own scheme-norm weights, broadcast to the field axis"""
    raw = getattr(sch, "prob_raw", None)
    w = getattr(raw, "w", None)
    if w is None:
        w = getattr(sch.p, "w")
    w = xp.asarray(w)
    if w.size == u.shape[0]:
        w = w.reshape((u.shape[0],) + (1,) * (u.ndim - 1))
    return w * w, w


def k2_grid(shape, dx, xp):
    """|k|^2 on the last three axes, k_d = fftfreq(n_d, dx_d) (cycles per unit length), as lk_patch.hf_fraction"""
    kx, ky, kz = (xp.fft.fftfreq(int(n), float(d)) for n, d in zip(shape, dx))
    return kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2


def hk_shares(d, w, dx, xp, cuts=CUTS, k2=None):
    """the share of the S-weighted fluctuation energy of d at |k| > cut / dx_x, one number per cut:
    sum_f sum_{|k| > kc} |FFT(w_f (d_f - mean_f))|^2 / sum_f sum_k |FFT(w_f (d_f - mean_f))|^2
    (w_f a number per field: = sum_f w_f^2 |FFT(d_f - mean)|^2).  One field at a time (memory).  None when the energy
    is zero."""
    if k2 is None:
        k2 = k2_grid(d.shape[-3:], dx, xp)
    kc2 = [(float(c) / float(dx[0])) ** 2 for c in cuts]
    tot, hi = 0.0, [0.0] * len(cuts)
    for f in range(d.shape[0]):
        a = d[f]
        wf = w[f] if getattr(w, "ndim", 0) == d.ndim else w
        P = xp.abs(xp.fft.fftn(wf * (a - xp.mean(a)))) ** 2
        tot += float(xp.sum(P))
        for i, c2 in enumerate(kc2):
            hi[i] += float(xp.sum(xp.where(k2 > c2, P, 0.0)))
    return [(h / tot if tot > 0 else None) for h in hi]


def level_of(kind, h, dt):
    """'full' for a full-step attempt; a piece: 'dt/2^m' (m from h / dt), or 'dt/<ratio>' when not a power of two"""
    if kind == "full":
        return "full"
    if not dt or not h or dt <= 0 or h <= 0:
        return None
    r = float(dt) / float(h)
    m = int(round(math.log(r, 2.0)))
    if m >= 0 and abs(r - 2.0 ** m) <= 1e-9 * 2.0 ** m:
        return "dt/2^%d" % m
    return "dt/%.6g" % r


def size_estimate(N, n_attempts, passes_per_attempt, n_full=N_FULL):
    """bytes of n_attempts sampled attempts on the N x 2N x 5 slab, each with passes_per_attempt passes: per attempt
    passes float32 planes of d (5 fields, N x 2N) + 1 float32 plane (start iterate) + n_full (default 8; S carries 7)
    FULL float64 arrays (5, N, 2N, 5) of history.  The history is written once per STEP, so this is the upper bound
    (every sampled attempt in a different step); attempts of one step share one history file."""
    N = int(N)
    plane32 = 5 * N * 2 * N * 4
    full64 = 5 * N * 2 * N * 5 * 8
    return int(n_attempts) * ((int(passes_per_attempt) + 1) * plane32 + int(n_full) * full64)


def _host(x):
    import numpy as np
    try:
        return np.asarray(x)
    except Exception:                                    # noqa: BLE001  cupy
        return x.get()


def _plane32(x):
    """host float32 copy of the z plane 0 of a (5, N, 2N, nz) array"""
    import numpy as np
    return np.array(_host(x[..., 0]), dtype=np.float32)


def _num(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _is_array(v):
    return hasattr(v, "shape") and hasattr(v, "dtype") and len(getattr(v, "shape", ())) >= 1


# ------------------------------------------------------------------------------------------------ the recorder
class Recorder(object):
    def __init__(self, a, run_id, rec_dir, case_info=None):
        arm, ex = ARMS[a.arm]
        grid, dx = None, None
        if case_info is None:
            try:                                         # the slab's grid from the chain's own tables (rc_chain applied)
                import lk_chain as LKC
                import lk_phys as PH
                c = LKC.case_of_label(a.case)
                grid, dx = int(c["N"]), tuple(float(x) for x in PH.dx_of(c["N"]))
            except Exception as e:                       # noqa: BLE001  falls back to the array shape (first event)
                self._case_err = "%s: %s" % (type(e).__name__, str(e)[:200])
        else:
            grid, dx = int(case_info["grid"]), tuple(float(x) for x in case_info["dx"])
        self.meta = dict(run=run_id, arm=arm, exit_rule=ex, case=a.case, grid=grid, N=int(a.N))
        self.dx = dx
        self.dx_src = "lk_phys.dx_of" if dx is not None else None
        self.rec_dir = rec_dir
        self.samples = bool(a.samples)
        self.acc_max, self.rej_max = int(a.acc_max), int(a.rej_max)
        self.max_bytes = float(a.max_bytes)
        self.cur = None
        self._k2 = {}
        os.makedirs(rec_dir, exist_ok=True)
        if self.samples:
            os.makedirs(os.path.join(rec_dir, "samples"), exist_ok=True)

    # -------------------------------------------------------------------------------------------- install
    def install(self, K):
        """as ms_run.Recorder.install (BEFORE the delegate wraps K.install: bn's hook -> ours -> nof's recorder), plus
        the record-only wrapper of sch.step that keeps the step's input history S and dt"""
        inst0 = K.install
        me = self

        def install_(sch, rec, *aa, **kw):
            out = inst0(sch, rec, *aa, **kw)
            s = out if out is not None else sch
            r0 = s.pass_hook
            s.pass_hook = me.make_hook(s, rec, r0)
            step0 = s.step

            def step(*sa, **sk):                         # record only: same arguments in, same result out
                try:
                    me.on_step(rec, sa, sk)
                except Exception as ex:                  # noqa: BLE001
                    me.err("step wrapper", ex)
                return step0(*sa, **sk)
            s.step = step
            BOX["sch"] = s
            BOX["step_wrapped"] = True
            return out
        K.install = install_

    def err(self, where, ex):
        if len(BOX["err"]) < 20:
            BOX["err"].append("%s: %s: %s" % (where, type(ex).__name__, str(ex)[:300]))

    def on_step(self, rec, sa, sk):
        S = sa[0] if sa else sk.get("S")
        dt = sa[1] if len(sa) > 1 else sk.get("dt")
        BOX["dt"] = _num(dt)
        steps = getattr(rec, "steps", None)
        i = len(steps) if isinstance(steps, list) else None      # nof's step index of the step about to run
        # references only (a shallow copy of the dict: a later re-use of the dict by the scheme cannot change ours)
        BOX["S"] = dict(step=i, dt=_num(dt), S=(dict(S) if (self.samples and isinstance(S, dict)) else None))

    def make_hook(self, sch, rec, r0):
        me = self

        def hook(ev):
            if r0 is not None:
                r0(ev)                                   # the solver's own recorder first, unchanged
            t0 = time.perf_counter()
            try:
                me.on_event(sch, rec, ev)
            except Exception as ex:                      # noqa: BLE001  record only: never breaks the run
                me.err("hook %s" % (ev.get("ev") if isinstance(ev, dict) else "?"), ex)
            BOX["hook_s"] += time.perf_counter() - t0
        return hook

    # -------------------------------------------------------------------------------------------- events
    def sampling_open(self):
        return (self.samples and BOX["bytes_stop"] is None and
                (BOX["n_acc_s"] < self.acc_max or BOX["n_rej_s"] < self.rej_max))

    def on_event(self, sch, rec, ev):
        BOX["n_events"] += 1
        e = ev.get("ev")
        if e == "begin":
            kind = ev.get("kind")
            self.cur = dict(kind=kind, attempt=ev.get("attempt"), h=_num(ev.get("h")), t1=_num(ev.get("t1")),
                            t0=_num(ev.get("t0")), depth=(None if kind == "full" else int(ev.get("depth") or 0)),
                            d=None, npass=0, act=None, step=None, solve=None, buf=None, rows=[])
            BOX["n_attempts"] += 1
            if self.sampling_open():
                b = dict(d=[], k=[], q=[], nd=[], ndS=[], zdev=[], act=[], u_start=None, piece_u0=None)
                if kind == "piece" and ev.get("u0") is not None:
                    b["piece_u0"] = _plane32(ev["u0"])
                self.cur["buf"] = b
            return
        if self.cur is None:
            return
        if e == "pass":
            self.record(sch, rec, ev)
            self.cur["d"] = ev.get("d")                  # reference to the solver's own array (read only)
            self.cur["npass"] += 1
            self.cur["act"] = ev.get("act")
            return
        if e == "end":
            cur, self.cur = self.cur, None
            ok = bool(ev.get("ok"))
            BOX["n_acc" if ok else "n_rej"] += 1
            if cur["buf"] is not None and cur["npass"] > 0:
                self.close_sample(cur, ok, ev.get("reason"))

    def step_solve(self, rec, ev):
        """(step, solve) of this pass from nof's recorder: _last_row (reset by nof after its own call, nof_core 467),
        else the row it just appended (rec.passes[-1], checked), else the open solve (rec.cur)"""
        row = getattr(rec, "_last_row", None)
        if not row:
            ps = getattr(rec, "passes", None)
            if ps:
                r = ps[-1]
                if r.get("kind") == ev.get("kind") and int(r.get("k", -1)) == int(ev["k"]):
                    row = r
        if not row:
            row = getattr(rec, "cur", None) or {}
        return row.get("step"), row.get("solve")

    def record(self, sch, rec, ev):
        import numpy as np
        xp = sch.p.xp
        cur = self.cur
        dk, dp, u = ev["d"], cur["d"], ev["u"]
        ww, w = weights_of(sch, u, xp)
        if BOX["w"] is None:
            BOX["w"] = [float(x) for x in _host(w).ravel()[:64]]
        n = tuple(int(x) for x in dk.shape[1:])
        if self.dx is None:                              # fallback: dx = dy = 1 / N, dz = 4 / N from the array shape
            self.dx, self.dx_src = (1.0 / n[0], 1.0 / n[0], 4.0 / n[0]), "array shape (dx = dy = 1/N, dz = 4/N)"
        if self.meta["grid"] is None:
            self.meta["grid"] = n[0]
        aa, bb, cc = mode_stats(dk, dp, ww, xp)
        r = dict(self.meta)
        step, solve = self.step_solve(rec, ev)
        cur["step"], cur["solve"] = step, solve
        h, q = cur["h"], ev.get("q")
        dt = BOX["dt"] if BOX["dt"] is not None else _num(getattr(sch, "_bn_dt", None))
        r.update(dt=dt, step=step, solve=solve, attempt=cur["attempt"], kind=cur["kind"],
                 level=level_of(cur["kind"], h, dt), depth=cur["depth"], h=h, k=int(ev["k"]), act=ev.get("act"),
                 test=ev.get("test"), q_solver=_num(q), nd_solver=float(ev["nd"]))
        r.update(derived(aa, bb, cc))
        r["rel_nd_vs_solver"] = abs(r["nd_S"] - r["nd_solver"]) / max(abs(r["nd_solver"]), 1e-300)
        # the cell of max |d_k| over all fields (raw), and of max w_f |d_k| (the scheme's measure)
        ad = xp.abs(dk)
        for tag, arr in (("imax", ad), ("wmax", ad * xp.abs(w))):
            im = int(xp.argmax(arr.reshape(-1)))
            fi, i, j, l = (int(x) for x in np.unravel_index(im, (dk.shape[0],) + n))
            r.update({tag + "_field": FIELDS[fi] if fi < len(FIELDS) else fi, tag + "_i": i, tag + "_j": j,
                      tag + "_l": l, tag + "_val": float(dk[fi, i, j, l])})
            if tag == "imax":
                r.update(imax_x=(i + 0.5) * self.dx[0], imax_y=(j + 0.5) * self.dx[1])
        key = (n, self.dx)
        if key not in self._k2:
            self._k2 = {key: k2_grid(n, self.dx, xp)}
        r["hk_025"], r["hk_0375"] = hk_shares(dk, w, self.dx, xp, CUTS, self._k2[key])
        r["sampled"] = 0
        b = cur["buf"]
        if b is not None:
            if b["u_start"] is None:
                b["u_start"] = _plane32(u)
            b["d"].append(_plane32(dk))
            b["zdev"].append(float(xp.max(xp.abs(dk - dk[..., :1]))))
            b["k"].append(r["k"])
            b["q"].append(float("nan") if r["q_solver"] is None else r["q_solver"])
            b["nd"].append(r["nd_solver"])
            b["ndS"].append(r["nd_S"])
            b["act"].append(str(ev.get("act")))
        cur["rows"].append(r)
        BOX["rows"].append(r)
        BOX["n_pass"] += 1

    # -------------------------------------------------------------------------------------------- samples
    def hist_arrays(self, step):
        """the step's input history S as host float64 arrays (+ scalars); None when it is not this step's"""
        import numpy as np
        hs = BOX["S"]
        if not hs or hs.get("S") is None or hs.get("step") != step:
            return None
        out, skipped = {}, []
        for kname, v in hs["S"].items():
            if _is_array(v):
                out["S_" + kname] = np.asarray(_host(v), dtype=np.float64)
            elif kname in HIST_SCALARS or isinstance(v, (int, float)) or v is None:
                x = _num(v)
                out["S_" + kname] = np.float64(float("nan") if x is None else x)
            else:
                skipped.append("%s (%s)" % (kname, type(v).__name__))
        out["dt"] = np.float64(float("nan") if hs["dt"] is None else hs["dt"])
        out["step"] = np.int64(-1 if step is None else int(step))
        out["fields"] = np.asarray(FIELDS)
        if skipped:
            BOX["hist_skipped"][str(step)] = skipped
        return out

    def _savez(self, p, arrs):
        import numpy as np
        np.savez(p + ".tmp.npz", **arrs)
        os.replace(p + ".tmp.npz", p)
        return os.path.getsize(p)

    def close_sample(self, cur, ok, reason):
        import numpy as np
        cls = "n_acc_s" if ok else "n_rej_s"
        if BOX[cls] >= (self.acc_max if ok else self.rej_max) or BOX["bytes_stop"] is not None:
            return
        b, step, solve = cur["buf"], cur["step"], cur["solve"]
        dt = BOX["dt"]
        level = level_of(cur["kind"], cur["h"], dt)
        tag = "%s_s%05d_v%05d" % (self.meta["run"], -1 if step is None else int(step), -1 if solve is None else int(solve))
        fn = "%s_%s.npz" % (tag, "acc" if ok else "rej")
        hfn = BOX["hist_done"].get(step)
        hist = None if hfn is not None else self.hist_arrays(step)
        arrs = dict(d=np.stack(b["d"]), u_start=b["u_start"], k=np.asarray(b["k"]), q_solver=np.asarray(b["q"]),
                    nd_solver=np.asarray(b["nd"]), nd_S=np.asarray(b["ndS"]), z_dev=np.asarray(b["zdev"]),
                    act=np.asarray(b["act"]), w=np.asarray(BOX["w"] or []), dx=np.asarray(self.dx),
                    dt=np.float64(float("nan") if dt is None else dt), h=np.float64(cur["h"]),
                    t1=np.float64(float("nan") if cur["t1"] is None else cur["t1"]),
                    t0=np.float64(float("nan") if cur["t0"] is None else cur["t0"]),
                    step=np.int64(-1 if step is None else int(step)), solve=np.int64(-1 if solve is None else int(solve)),
                    attempt=np.asarray(str(cur["attempt"])), kind=np.asarray(str(cur["kind"])),
                    level=np.asarray(str(level)), accepted=np.int64(int(ok)), reason=np.asarray(str(reason)),
                    z_plane=np.int64(0), fields=np.asarray(FIELDS), grid=np.int64(self.meta["grid"] or -1))
        if b["piece_u0"] is not None:
            arrs["piece_u0"] = b["piece_u0"]
        est = sum(int(np.asarray(v).nbytes) for v in arrs.values())
        est += sum(int(np.asarray(v).nbytes) for v in (hist or {}).values())
        if BOX["bytes"] + est > self.max_bytes:          # the cap: no further sampling in this run (recorded)
            BOX["bytes_stop"] = dict(step=step, solve=solve, bytes=BOX["bytes"], next_write=est, max_bytes=self.max_bytes)
            return
        sd = os.path.join(self.rec_dir, "samples")
        hb = 0
        if hist is not None:
            hfn = "%s_hist_s%05d.npz" % (self.meta["run"], -1 if step is None else int(step))
            hb = self._savez(os.path.join(sd, hfn), hist)
            BOX["hist_done"][step] = hfn
            BOX["bytes"] += hb
        nb = self._savez(os.path.join(sd, fn), arrs)
        BOX["bytes"] += nb
        BOX[cls] += 1
        for r in cur["rows"]:
            r["sampled"] = 1
        BOX["index"].append(dict(file=fn, step=step, solve=solve, attempt=cur["attempt"], kind=cur["kind"], level=level,
                                 accepted=int(ok), n_passes=len(b["d"]), bytes=nb, z_dev_max=max(b["zdev"]),
                                 act_last=cur["act"], reason=reason, h=cur["h"], hist_file=hfn, hist_bytes=hb))


# ------------------------------------------------------------------------------------------------ files
def write_csv(p, rows, cols):
    with open(p + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(p + ".tmp", p)


def write_all(R, a, cfg, rc, t0, failed=None):
    os.makedirs(a.rec, exist_ok=True)
    write_csv(os.path.join(a.rec, "rc_passes.csv"), BOX["rows"], COLS)
    write_csv(os.path.join(a.rec, "rc_samples_index.csv"), BOX["index"], ICOLS)
    rels = [r["rel_nd_vs_solver"] for r in BOX["rows"]]
    meta = dict(R.meta, rc=rc, delegate_failed=failed, wall_s=time.time() - t0, max_steps=a.max_steps,
                n_events=BOX["n_events"], n_pass_rows=BOX["n_pass"], n_attempts=BOX["n_attempts"],
                n_attempts_ok=BOX["n_acc"], n_attempts_failed=BOX["n_rej"],
                n_full_rows=sum(1 for r in BOX["rows"] if r["kind"] == "full"),
                n_piece_rows=sum(1 for r in BOX["rows"] if r["kind"] == "piece"),
                samples_on=R.samples, acc_max=R.acc_max, rej_max=R.rej_max, n_sampled_accepted=BOX["n_acc_s"],
                n_sampled_rejected=BOX["n_rej_s"], n_hist_files=len(BOX["hist_done"]), bytes_written=BOX["bytes"],
                max_bytes=R.max_bytes, bytes_stop=BOX["bytes_stop"], hist_keys_skipped=BOX["hist_skipped"],
                size_estimate_bytes=(size_estimate(R.meta["grid"], R.acc_max + R.rej_max, 10)
                                     if R.meta["grid"] else None),
                size_estimate_rule="upper bound: (acc_max + rej_max) attempts of 10 passes, each in its own step",
                weights_w=BOX["w"], dx=R.dx, dx_source=R.dx_src, case_lookup_error=getattr(R, "_case_err", None),
                step_wrapped=BOX["step_wrapped"], hook_errors=BOX["err"], recorder_hook_s=BOX["hook_s"],
                config_sha256=cfg.get("_sha256"), hk_cuts=list(CUTS),
                max_rel_nd_vs_solver=(max(rels) if rels else None),
                consistency_ok=bool(rels) and max(rels) < 1e-10,
                rule="one row per pass of every attempt (full and piece); S inner product with the problem's weights w "
                     "(sum_f w_f^2 sum_i a b); hk = share of sum_f w_f^2 |FFT(d_f - mean)|^2 at |k| > cut N, "
                     "k = fftfreq(n, dx) per axis, three axes; accepted = the attempt's end event ok",
                wall_note="the recorder's own time lands in nof's per-pass / per-step wall columns (record only; the "
                          "ledger and the iteration are untouched)",
                not_stored=NOT_STORED)
    with open(os.path.join(a.rec, "rc_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    return meta


def run(a, cfg):
    global BOX
    ns = argparse.Namespace(case=a.case, N=int(a.N), out_root=a.out_root, max_steps=a.max_steps, config=a.config)
    if a.arm == "on":
        import bn_lock_run as B
        delegate = B.run
    else:
        import lk_herm_arm as HA                         # its import puts the stamped tree first on sys.path
        delegate = HA.run
    if a.no_rec:
        return delegate(ns, cfg)                         # control: nothing installed, nothing imported beyond the entry
    import hl_driver as D
    D.code_paths()                                       # as ms_run: nof_core importable before the delegate runs
    import nof_core as K
    BOX.clear()
    BOX.update(new_box())
    rid = "%s_N%04d_%s" % (a.case, int(a.N), a.arm)
    R = Recorder(a, rid, a.rec)
    R.install(K)                        # before the delegate wraps K.install: bn's hook -> ours -> nof's recorder
    t0 = time.time()
    rc, failed = None, None
    try:
        rc = delegate(ns, cfg)
    except BaseException as ex:                          # the records are written, the exception goes on unchanged
        failed = "%s: %s" % (type(ex).__name__, str(ex)[:300])
        raise
    finally:
        try:
            meta = write_all(R, a, cfg, rc, t0, failed)
            print("[rc_rec] %s rc %s: %d pass rows (%d attempts), sampled %d accepted + %d rejected, %.3g bytes, "
                  "hook errors %d, max rel |d| diff %s" % (rid, rc, BOX["n_pass"], BOX["n_attempts"], BOX["n_acc_s"],
                                                           BOX["n_rej_s"], BOX["bytes"], len(BOX["err"]),
                                                           meta["max_rel_nd_vs_solver"]), flush=True)
        except Exception as ex:                          # noqa: BLE001
            R.err("write_all", ex)
            print("[rc_rec] writing the records failed: %s" % BOX["err"][-1:], flush=True)
    if BOX["err"] and rc in (0, 6):
        return 8
    return rc


# ------------------------------------------------------------------------------------------------ selftest (numpy)
def _selftest():
    """numpy only (no jax): hk shares against an independent meshgrid computation, lk_patch.hf_fraction (when
    importable), Parseval and pure tones; mode stats against direct numpy; a fake scheme driven through the hook."""
    import shutil
    import tempfile
    import types
    import numpy as np
    rng = np.random.default_rng(0)
    N = 16
    shp = (5, N, 2 * N, 5)
    dx = (1.0 / N, 1.0 / N, 4.0 / N)
    wv = np.array([1.0, 0.5, 0.5, 2.0, 0.1])
    w = wv.reshape(5, 1, 1, 1)
    d = rng.standard_normal(shp)
    ok = True

    def chk(name, cond, val):
        print("  %-52s %s  (%s)" % (name, "ok" if cond else "FAIL", val))
        return bool(cond)

    # 1. hk against an independent meshgrid computation (lk_patch's layout)
    kx, ky, kz = (np.fft.fftfreq(n, dd) for n, dd in zip(shp[1:], dx))
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    kk = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    F = [wv[f] ** 2 * np.abs(np.fft.fftn(d[f] - d[f].mean())) ** 2 for f in range(5)]
    ref = [sum(float(x[kk > c * N].sum()) for x in F) / sum(float(x.sum()) for x in F) for c in CUTS]
    got = hk_shares(d, w, dx, np)
    ok &= chk("hk shares vs independent meshgrid", max(abs(a - b) for a, b in zip(got, ref)) < 1e-12, got)
    # 2. Parseval: total spectral energy = n * sum w^2 (d - mean)^2
    tot = sum(float(x.sum()) for x in F)
    par = d[0].size * sum(float(wv[f] ** 2 * ((d[f] - d[f].mean()) ** 2).sum()) for f in range(5))
    ok &= chk("Parseval of the weighted energy", abs(tot - par) / par < 1e-12, abs(tot - par) / par)
    # 3. lk_patch.hf_fraction (per field, unweighted): energy-weighted mean of its fractions = our share with w = 1
    try:
        import lk_patch as LP
        one = np.ones((5, 1, 1, 1))
        E = [float(((d[f] - d[f].mean()) ** 2).sum()) for f in range(5)]
        for c, g in zip(CUTS, hk_shares(d, one, dx, np)):
            fr = LP.hf_fraction(d, np, dx=dx, kcut_frac=c)
            comb = sum(a * b for a, b in zip(fr, E)) / sum(E)
            ok &= chk("lk_patch.hf_fraction, cut %.3f" % c, abs(comb - g) < 1e-12, "%.6f vs %.6f" % (comb, g))
    except Exception as ex:                              # noqa: BLE001
        print("  lk_patch.hf_fraction not importable here (%s: %s): skipped" % (type(ex).__name__, str(ex)[:80]))
    # 4. pure tones: 3 cycles in x (|k| = 3 < 4), 5 cycles in y (4 < |k| = 5 < 6), 7 cycles in x (|k| = 7 > 6)
    x = (np.arange(N) + 0.5) / N
    y = (np.arange(2 * N) + 0.5) / N
    for name, fld, want in (("tone |k| = 3 (N = 16: cuts 4, 6)", np.sin(2 * np.pi * 3 * x)[:, None, None], (0.0, 0.0)),
                            ("tone |k| = 5", np.sin(2 * np.pi * 5 * y)[None, :, None], (1.0, 0.0)),
                            ("tone |k| = 7", np.sin(2 * np.pi * 7 * x)[:, None, None], (1.0, 1.0))):
        t = np.zeros(shp) + fld[None] + 3.0
        g = hk_shares(t, w, dx, np)
        ok &= chk(name, max(abs(a - b) for a, b in zip(g, want)) < 1e-10, g)
    # 5. mode stats / derived
    dp = rng.standard_normal(shp)
    aa, bb, cc = mode_stats(d, dp, w * w, np)
    de = derived(aa, bb, cc)
    A = float((w * w * d * d).sum())
    B = float((w * w * dp * dp).sum())
    C = float((w * w * d * dp).sum())
    ok &= chk("nd_S, lam, cos_S vs direct numpy", abs(de["nd_S"] - math.sqrt(A)) < 1e-12 * math.sqrt(A) and
              abs(de["lam"] - C / B) < 1e-12 and abs(de["cos_S"] - C / math.sqrt(A * B)) < 1e-12,
              "lam %.6f cos %.6f" % (de["lam"], de["cos_S"]))
    ok &= chk("shares sum to 1; nd_f^2 sum = nd_S^2", abs(sum(de["share_" + f] for f in FIELDS) - 1.0) < 1e-12 and
              abs(sum(de["nd_" + f] ** 2 for f in FIELDS) - de["nd_S"] ** 2) < 1e-9 * A, de["share_E"])
    fac = np.array([-1.2, 0.3, 0.3, 0.3, 0.3]).reshape(5, 1, 1, 1)
    a2, b2, c2 = mode_stats(fac * dp, dp, w * w, np)
    d2 = derived(a2, b2, c2)
    ok &= chk("d_k = fac_f d_(k-1): lam_f = fac_f, cos_f = sign", abs(d2["lam_rho"] + 1.2) < 1e-12 and
              abs(d2["cos_rho"] + 1.0) < 1e-12 and abs(d2["lam_E"] - 0.3) < 1e-12 and abs(d2["cos_E"] - 1.0) < 1e-12,
              "lam_rho %.3f lam_E %.3f carrier %s" % (d2["lam_rho"], d2["lam_E"], d2["lam_carrier"]))
    want_car = FIELDS[int(np.argmax(np.abs(c2)))]
    ok &= chk("lam_carrier = argmax |<d_k, d_(k-1)>_f|", d2["lam_carrier"] == want_car, want_car)
    d0 = derived(aa, None, None)
    ok &= chk("pass 0: lam / cos empty", d0["lam"] is None and d0["cos_S"] is None and d0["lam_rho"] is None, d0["nd_S"])
    # 6. level, size
    ok &= chk("level_of", (level_of("full", 0.1, 0.1), level_of("piece", 0.05, 0.1), level_of("piece", 0.0125, 0.1)) ==
              ("full", "dt/2^1", "dt/2^3"), level_of("piece", 0.0125, 0.1))
    se = size_estimate(1024, 40, 10)
    ok &= chk("size_estimate(1024, 40, 10)", se == 40 * (11 * 5 * 1024 * 2048 * 4 + 8 * 5 * 1024 * 2048 * 5 * 8),
              "%.3f GB" % (se / 1e9))
    # 7. a fake scheme through install + hook + step wrapper (numpy as xp), with samples
    tmp = tempfile.mkdtemp(prefix="rc_rec_selftest_")
    try:
        BOX.clear()
        BOX.update(new_box())

        class FakeRec(object):
            def __init__(self):
                self.passes, self.steps, self.cur, self._last_row, self.n = [], [], None, None, 0

            def __call__(self, ev):                      # nof's behaviour: row appended, _last_row reset
                if ev["ev"] == "begin":
                    self.cur = dict(step=len(self.steps), solve=self.n, kind=ev["kind"])
                    self.n += 1
                elif ev["ev"] == "pass":
                    self.passes.append(dict(step=self.cur["step"], solve=self.cur["solve"], kind=ev["kind"], k=ev["k"]))
                    self._last_row = None
                else:
                    self.cur = None

        sch = types.SimpleNamespace(p=types.SimpleNamespace(xp=np, w=wv), pass_hook=None)
        frec = FakeRec()
        u0 = rng.standard_normal(shp)
        Sd = dict(u=u0, um=u0 + 1, uq=u0 + 2, f=u0 * 2, fm=u0 * 3, fq=u0 * 4, Jf=u0 * 5, t=0.25, e_prev=None, crate=1.0)
        ret = (dict(u=u0), dict(kind="three_step"))

        def nof_install(s, r, *aa_, **kw):
            s.pass_hook = r
            s.step = lambda S, dt, tight=False: ret
            return s
        K = types.SimpleNamespace(install=nof_install)
        a = argparse.Namespace(arm="on", case="TEST", N=4, samples=True, acc_max=1, rej_max=5, max_bytes=6e9)
        R = Recorder(a, "TEST_N0004_on", tmp, case_info=dict(grid=N, dx=dx))
        R.install(K)
        K.install(sch, frec)
        dt = 0.1
        ds = [rng.standard_normal(shp) * s for s in (1.0, 0.5, 0.6)]
        nrm = lambda z: float(np.sqrt((w * w * z * z).sum()))       # noqa: E731
        u_before = u0.copy()
        for step_i in range(2):
            out = sch.step(Sd, dt, tight=False)
            ok &= out is ret
            # a rejected full attempt (3 passes), then two pieces (2 passes each, accepted)
            sch.pass_hook(dict(ev="begin", kind="full", attempt="first", u0=u0, h=dt, t1=0.35, nu=1.0))
            for k, dd in enumerate(ds):
                sch.pass_hook(dict(ev="pass", kind="full", k=k, u=u0, d=dd, nd=nrm(dd), nu=1.0,
                                   q=(None if k == 0 else nrm(dd) / nrm(ds[k - 1])), act=("reject" if k == 2 else None),
                                   test=("rate_gt1" if k == 2 else None)))
            sch.pass_hook(dict(ev="end", kind="full", ok=False, reason="rate_gt1", u=None))
            for _ in range(2):
                sch.pass_hook(dict(ev="begin", kind="piece", u0=u0, uP=u0, t0=0.25, h=dt / 2, nu=1.0, depth=0))
                for k, dd in enumerate(ds[:2]):
                    sch.pass_hook(dict(ev="pass", kind="piece", k=k, u=u0, d=dd, nd=nrm(dd), nu=1.0,
                                       q=(None if k == 0 else 0.5), act=("stop" if k == 1 else None),
                                       test=("floor" if k == 1 else None)))
                sch.pass_hook(dict(ev="end", kind="piece", ok=True, reason="floor", u=u0))
            frec.steps.append(dict(step=step_i))
        cfg = dict(_sha256="selftest")
        a.rec, a.max_steps = tmp, None
        meta = write_all(R, a, cfg, 0, time.time())
        rows = BOX["rows"]
        ok &= chk("fake run: hook errors", not BOX["err"], BOX["err"])
        ok &= chk("fake run: rows = 2 x (3 + 2 + 2)", len(rows) == 14, len(rows))
        ok &= chk("fake run: rel_nd_vs_solver", meta["max_rel_nd_vs_solver"] < 1e-13, meta["max_rel_nd_vs_solver"])
        r2 = rows[2]
        C2 = float((w * w * ds[2] * ds[1]).sum())
        ok &= chk("fake run: lam of pass 2", abs(r2["lam"] - C2 / nrm(ds[1]) ** 2) < 1e-12 and rows[0]["lam"] is None,
                  r2["lam"])
        ok &= chk("fake run: step / solve / level", (rows[0]["step"], rows[0]["solve"], rows[0]["level"], rows[3]["level"],
                                                     rows[3]["solve"], rows[7]["step"]) == (0, 0, "full", "dt/2^1", 1, 1),
                  (rows[0]["step"], rows[3]["solve"], rows[3]["level"], rows[7]["step"]))
        im = np.unravel_index(int(np.argmax(np.abs(ds[2]))), shp)
        ok &= chk("fake run: cell of max |d_k|", (FIELDS.index(r2["imax_field"]), r2["imax_i"], r2["imax_j"],
                                                  r2["imax_l"]) == tuple(int(x) for x in im) and
                  abs(r2["imax_x"] - (im[1] + 0.5) / N) < 1e-15, (r2["imax_field"], r2["imax_i"], r2["imax_j"]))
        ok &= chk("fake run: samples 1 accepted (quota 1), 2 rejected", (BOX["n_acc_s"], BOX["n_rej_s"]) == (1, 2),
                  (BOX["n_acc_s"], BOX["n_rej_s"], len(BOX["hist_done"])))
        ix = BOX["index"]
        z = np.load(os.path.join(tmp, "samples", ix[0]["file"]))
        hz = np.load(os.path.join(tmp, "samples", ix[0]["hist_file"]))
        ok &= chk("fake run: d planes float32, all passes", z["d"].shape == (3, 5, N, 2 * N) and z["d"].dtype == np.float32
                  and np.allclose(z["d"][1], ds[1][..., 0], rtol=1e-6) and np.allclose(z["u_start"], u0[..., 0], rtol=1e-6),
                  z["d"].shape)
        ok &= chk("fake run: history float64 full, 7 arrays + t", hz["S_Jf"].dtype == np.float64 and
                  np.array_equal(hz["S_Jf"], u0 * 5) and float(hz["S_t"]) == 0.25 and
                  sum(1 for k in hz.files if hz[k].ndim == 4) == 7 and np.isnan(float(hz["S_e_prev"])),
                  sorted(hz.files))
        ok &= chk("fake run: one history file per step, shared", len(BOX["hist_done"]) == 2 and
                  ix[1]["hist_file"] == ix[0]["hist_file"] and ix[1]["hist_bytes"] == 0, ix[1]["hist_file"])
        byt = sum(os.path.getsize(os.path.join(tmp, "samples", f)) for f in os.listdir(os.path.join(tmp, "samples")))
        ok &= chk("fake run: byte total = files on disk", byt == BOX["bytes"], byt)
        ok &= chk("fake run: scheme arrays untouched", np.array_equal(u0, u_before), "u0 unchanged")
        zd = float(np.max(np.abs(ds[2] - ds[2][..., :1])))
        ok &= chk("fake run: z_dev of the rejecting pass", abs(float(z["z_dev"][2]) - zd) < 1e-15, zd)
        with open(os.path.join(tmp, "rc_passes.csv"), newline="") as fh:
            rd = list(csv.DictReader(fh))
        ok &= chk("fake run: csv header = COLS, 14 rows", list(rd[0].keys()) == COLS and len(rd) == 14, len(COLS))
        # the byte cap
        BOX.clear()
        BOX.update(new_box())
        a2 = argparse.Namespace(arm="off", case="TEST", N=4, samples=True, acc_max=5, rej_max=5, max_bytes=1000.0)
        R2 = Recorder(a2, "TEST_N0004_off", tmp, case_info=dict(grid=N, dx=dx))
        hk = R2.make_hook(sch, frec, None)
        for _ in range(2):
            hk(dict(ev="begin", kind="full", attempt="first", u0=u0, h=dt, t1=0.35, nu=1.0))
            hk(dict(ev="pass", kind="full", k=0, u=u0, d=ds[0], nd=nrm(ds[0]), nu=1.0, q=None, act="stop", test="floor"))
            hk(dict(ev="end", kind="full", ok=True, reason="floor", u=u0))
        ok &= chk("byte cap: sampling stopped, nothing written", BOX["bytes_stop"] is not None and BOX["bytes"] == 0 and
                  not BOX["index"] and not BOX["err"] and len(BOX["rows"]) == 2 and BOX["rows"][0]["exit_rule"] == "off",
                  BOX["bytes_stop"] and BOX["bytes_stop"]["next_write"])
        # an exception inside the recorder is recorded, never raised
        hk(dict(ev="begin", kind="full", attempt="first", u0=u0, h=dt, t1=0.35, nu=1.0))
        hk(dict(ev="pass", kind="full", k=0, u=u0, d=None, nd=1.0, nu=1.0, q=None, act=None, test=None))
        ok &= chk("recorder exception recorded, not raised", len(BOX["err"]) == 1, BOX["err"][0][:60])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("rc_rec selftest: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "selftest":
        return _selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--arm", choices=("on", "off"), required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--rec", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--acc-max", type=int, default=20)
    ap.add_argument("--rej-max", type=int, default=20)
    ap.add_argument("--max-bytes", type=float, default=6e9)
    ap.add_argument("--no-rec", action="store_true")
    a = ap.parse_args(argv)
    if not a.no_rec and not a.rec:
        ap.error("--rec is required unless --no-rec")
    cfg = json.load(open(a.config))
    cfg["_sha256"] = hashlib.sha256(open(a.config, "rb").read()).hexdigest()
    return run(a, cfg)


if __name__ == "__main__":
    sys.exit(main())
