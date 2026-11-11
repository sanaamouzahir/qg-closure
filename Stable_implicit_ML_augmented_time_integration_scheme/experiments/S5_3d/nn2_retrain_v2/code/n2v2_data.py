"""n2v2_data.py -- the data side of NN2 training v2 (spec experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md C1, C2, C4, C6).
No jax import here (the scheme object brings its own xp).  Reused, never edited: ml3d/g7/data.py (Recorder base,
ROW_SCALARS / ENT_KEYS, _hist, _savez, _wjson, NUMERIC_ERRORS, NEWTON_GMRES_MAX), ml3d/g7/features.py (pass_channels,
raw_consts, axis_speeds: the ONE feature builder of training and run time), v1's n2sf_data.target_solve (the exact-J.f
diagnostic root, unchanged), rhem3's own maps (fixed_point_full_nk, phi_increment, _onestep_ops).

  V2Recorder     the scheme's data sink: per-window reservoirs (Algorithm R) of gate-open piece passes and attempt passes,
                 the drop rule, the measured attempt share, the L points of every piece (C1, C2)
  select         the per-window quota draw from the reservoirs at the run's end (C1)
  split_of       the four splits (C6)
  frozen_nk      the root of a frozen-L piece map by Newton-Krylov (C2)
  write_run      targets (three columns, cross-restart cache), features, record files, meta (C2, C4)"""
import hashlib
import json
import math
import os
import shutil
import sys
import time
import zlib

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
if SI not in sys.path:
    sys.path.insert(0, SI)
from ml3d.g7 import data as D  # noqa: E402  (numpy only; S5_SOLVE_TOL 1e-12 as the data lane)
from ml3d.g7 import features as F  # noqa: E402
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import n2v2_names as NM  # noqa: E402

KINDS = ("piece", "att")
REC_ARRAYS = ("u", "dup", "dup_prev", "kappa")


def env_int(k, dflt):
    v = os.environ.get(k)
    return int(v) if v not in (None, "") else dflt


def per_window(phase):
    """records per window and run (dry run: N2V2_PER_WINDOW); the floor probe draws none"""
    if phase == "probe":
        return 0
    return env_int("N2V2_PER_WINDOW", NM.PER_WINDOW[phase])


def window_of(t, t0, T, n=NM.N_WINDOWS):
    return min(n - 1, max(0, int(n * (float(t) - t0) / max(T - t0, 1e-300))))


def third_of_window(w, n=NM.N_WINDOWS):
    return min(2, int(3 * int(w) // int(n)))


def split_of(case, N, third, phase):
    """C6 / A5: held-out rungs -> test_rung (thirds 0-1) / test_both (third 2), reported only; training rungs -> train
    (thirds 0-1, fit) / select (third 2: early stopping and selection, never reported as a test)"""
    held = int(N) in tuple(int(x) for x in NM.HOLDOUT_RUNGS.get(case, ()))
    late = int(third) == int(NM.VAL_THIRD)
    base = ("test_both" if late else "test_rung") if held else ("select" if late else "train")
    return base + ("_loop" if phase == "in" else "")


def eligible_q(q, gate=NM.ELIG_GATE):
    """the net's gate: min(1, q) > gate, q finite (a NaN q never opens it)"""
    try:
        q = float(q)
    except (TypeError, ValueError):
        return False
    return math.isfinite(q) and min(1.0, q) > float(gate)


def clean_q(k, li, li_prev, secant, prev_net, fresh_prev=False):
    """items 2-3 (v2.1): (q_clean, q_in_clean, status) of pass k.  q_clean = the gate secant of pass k (uncapped: after
    a pass without the net |d_k| / |d_(k-1)|, after a net pass |d_k - d_(k-1) + D_(k-1)| / |D_(k-1)|) ONLY when passes
    k-1 and k ran under the same L (L-refresh index li == li_prev); else None ('missing: cross-L' / 'missing: pass 0' /
    'missing: no secant').  q_in_clean = rhem3.g7_q_in applied to the clean secant (the cap convention of the q the net
    is fed: min(1, .) after a net pass, uncapped otherwise).  The cross-L secant is never returned.
    Fix of 9 Nov (Sanaa): L re-formed at pass k's iterate (li != li_prev) AND at pass k-1's own iterate (fresh_prev),
    k >= 2, is ONE map Psi(u) = Phi(u; L(u)) (g10p): clean ('same map Psi').  Only a true frozen -> re-formed switch
    is cross-L.  The rule is rhem3.v21_cross_l (one rule for run time and training)."""
    if int(k) < 1 or li_prev is None:
        return None, None, "missing: pass 0"
    from integrators.scheme.rhem3 import v21_cross_l
    fresh = int(li) != int(li_prev)
    if v21_cross_l(k, fresh, fresh_prev):
        return None, None, "missing: cross-L (L refreshed between passes %d and %d)" % (int(k) - 1, int(k))
    try:
        q = float(secant)
    except (TypeError, ValueError):
        return None, None, "missing: no secant"
    if not math.isfinite(q):
        return None, None, "missing: non-finite secant"
    from integrators.scheme.rhem3 import g7_q_in
    return q, float(g7_q_in(1, 1.0, q, bool(prev_net))), ("same map Psi (L at the iterate on passes k-1 and k)" if fresh
                                                          else "same L")


SELECT_RATE_OUT, SELECT_RATE_LOOP = "q_clean", "q_gate"


def is_loop(sc):
    """an in-loop record (made with a net in the loop): phase 'in' / a '_loop' split"""
    return sc.get("phase") == "in" or str(sc.get("split", "")).endswith("_loop")


def q_select(sc):
    """Sanaa's ruling (11 Nov, SETTLED): THE q a record is filtered (train_filter), weighted (n2v2_train.weight_of) and
    banded (q bands of the EV groups and the loss shares) on, ONE definition for both record sets = the gate rate q_Phi:
    out-of-loop records q_clean (the plain gate secant |d_k| / |d_(k-1)|, = q_Phi with no net); in-loop records q_gate
    (rhem3's uncapped gate secant: after a plain pass |d_k| / |D_(k-1)|, after a net pass |d_k + c_(k-1)| / |D_(k-1)|),
    never the D-rate q_D the stop reads.  An in-loop record without a clean q (q_clean None: cross-L / pass 0) or
    without q_gate has none (excluded as 'no clean q').  What the net is FED is not this: raw4_clean / q_in_clean."""
    q = sc.get("q_clean")
    if q is None or not is_loop(sc):
        return q
    qg = sc.get("q_gate")
    return None if qg is None else float(qg)


def train_filter(sc):
    """items 2-5 (v2.1): (ok, reason) of one record for training AND scoring (one population for every net): the clean
    q exists, the gate is open on it (min(1, q) > CLEAN_GATE), and |d_k| / nu > FLOOR_DROP_FACTOR x PICARD_FLOOR;
    q = q_select (Sanaa 11 Nov: q_clean out of loop, q_gate = q_Phi in loop)"""
    q = q_select(sc)
    if q is None or sc.get("q_in_clean") is None:
        return False, "no clean q"
    if not eligible_q(q, NM.CLEAN_GATE):
        return False, "gate closed on the clean q"
    nd, nu = sc.get("nd"), sc.get("nu")
    if nd is None or nu is None or not (float(nd) / float(nu) > NM.FLOOR_DROP_FACTOR * NM.PICARD_FLOOR):
        return False, "near the Picard floor"
    return True, "ok"


THR = {"floor": NM.FLOOR_DEFAULT, "src": "default (no floor probe)"}


def set_floor(floor, src):
    """the measured floor of the piece map (task floorprobe) for this process's case; every threshold derives from it"""
    THR.update(floor=float(floor), src=str(src))


def thresholds():
    f = float(THR["floor"])
    return dict(floor=f, floor_src=THR["src"], tol=NM.TOL_FACTOR * f, accept=NM.ACCEPT_FACTOR * f, drop=NM.DROP_K * f,
                cap=NM.PIECE_CAP, stall_window=NM.STALL_WINDOW, stall_rate=NM.STALL_RATE, maxit=NM.TARGET_MAXIT)


def load_floor(path):
    """the floor json of a probe run (floor_probe), or None"""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        m = json.load(fh)
    f = m.get("floor")
    return float(f) if (f is not None and math.isfinite(float(f)) and float(f) > 0) else None


def drop_margin(nd, nu):
    """|d_k| / (DROP_K x floor x (1 + |u^P|)); < 1 = dropped (C2 drop rule; floor = the measured one)"""
    return float(nd) / max(NM.DROP_K * float(THR["floor"]) * float(nu), 1e-300)


def code_sha():
    """sha256 of this module and n2v2_names.py (part of every target-cache key)"""
    h = hashlib.sha256()
    for f in (os.path.join(CODE, "n2v2_data.py"), os.path.join(CODE, "n2v2_names.py")):
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def arr_sha(arrs):
    """sha256 of named arrays (sorted names, dtype, shape, bytes): the identity of a solve across restarts"""
    h = hashlib.sha256()
    for k in sorted(arrs):
        a = np.ascontiguousarray(np.asarray(arrs[k]))
        h.update(repr((k, str(a.dtype), a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Reservoir:
    """Algorithm R over a stream: keeps a uniform sample of at most cap items; on_evict(item) when one is replaced"""

    def __init__(self, cap, rng):
        self.cap, self.rng, self.items, self.seen = int(cap), rng, [], 0

    def offer(self, item, on_keep, on_evict):
        self.seen += 1
        if self.cap <= 0:
            return False
        if len(self.items) < self.cap:
            self.items.append(on_keep(item))
            return True
        m = int(self.rng.integers(0, self.seen))
        if m < self.cap:
            on_evict(self.items[m])
            self.items[m] = on_keep(item)
            return True
        return False


def _scalars(r, extra):
    """the scalars of one scheme row, as data.Recorder._row_out builds them (ROW_SCALARS, ROW_STRINGS, ENT_KEYS)"""
    sc = {k: float(r[k]) for k in D.ROW_SCALARS if r.get(k) is not None and np.ndim(r.get(k)) == 0}
    sc.update({k: str(r[k]) for k in D.ROW_STRINGS if isinstance(r.get(k), str)})
    ent = r.get("ent") or {}
    sc.update({k: (ent[k] if isinstance(ent[k], str) else float(ent[k])) for k in D.ENT_KEYS if k in ent
               and ent[k] is not None})
    sc.update(dx=[float(x) for x in r["dx"]] if r.get("dx") is not None else None, accepted=int(r.get("accepted", 0)),
              reason=str(r.get("reason", ""))[:80], attempt=r.get("attempt", ""),
              step_fallback=int(r.get("step_fallback", 0)), **extra)
    return sc


class V2Recorder(D.Recorder):
    """data.Recorder's protocol (begin / row / end, sub_begin / sub_row / sub_end, confirm_start / confirm) with v2's draw:
    every gate-open pass (min(1, q) > ELIG_GATE) is COUNTED by kind (the measured share, every k); a gate-open pass
    with k <= kmax (pieces k >= 1; attempts not the placeholder) and |d_k| above the drop floor is offered to the
    reservoir of its (kind, window) and, when kept, written at once (row file + its solve's ctx file, shared and
    ref-counted); evicted members' files are removed.  The window is the MACRO STEP's start time (step_t, set by the
    driver before every step), so every record of one step -- attempts and pieces -- falls in one window and split.
    Pieces: the L points of the solve (u0, then the iterate of every Lfresh row) go into the ctx; each row records the
    index of the L point in force (L_index) and the ctx the final one (L_final), for the frozen-L target (C2)."""

    def __init__(self, d, gamma, key, t0, T, phase, kmax=NM.KMAX, parent_dt=None, sch_ref=None, probe_keep=0):
        super().__init__(d, gamma, "g7", kmax=kmax, probe=False, parent_dt=parent_dt)
        self.key, self.t0, self.T, self.phase = key, float(t0), float(T), phase
        self.pw = per_window(phase)
        self.sch_ref = sch_ref
        nb = len(NM.K_BANDS)
        self.band_cap = int(math.ceil(NM.BAND_CAP_FACTOR * self.pw))

        def rng(*x):
            return np.random.default_rng([NM.SEED, zlib.crc32("/".join(map(str, (key,) + x)).encode())])
        self.res = {"att": [Reservoir(min(self.pw, NM.ATT_CAP_W), rng("att", w)) for w in range(NM.N_WINDOWS)],
                    "piece": [[Reservoir(self.band_cap, rng("piece", w, b)) for b in range(nb)]
                              for w in range(NM.N_WINDOWS)]}
        self.n_open_wb = [[0] * nb for _ in range(NM.N_WINDOWS)]      # gate-open piece passes per (window, k band)
        self.n_gate_open = {kd: 0 for kd in KINDS}                    # every k (the run-time share)
        self.n_gate_closed = {kd: 0 for kd in KINDS}
        self.n_offer = {kd: [0] * NM.N_WINDOWS for kd in KINDS}
        self.n_drop = {kd: [0] * NM.N_WINDOWS for kd in KINDS}
        self.n_placeholder = 0
        self.n_kgt = {kd: 0 for kd in KINDS}                          # gate-open passes with k > kmax (never records)
        self.ctx_refs, self.n_files = {}, 0
        self.step_t = float(t0)
        self.step_ctx = None                                          # (step id, ctx name) of the current macro step
        self.n_steps = 0
        self.npass_piece = []                                         # passes per fallback piece (coverage, why 7)
        self.cand = []                                                # compact scalars of every offered candidate
        self.probe_res = Reservoir(int(probe_keep), rng("probe")) if probe_keep else None   # floor probe: accepted pieces

    # ------------------------------------------------------------------ helpers
    def _sch(self):
        return self.sch_ref() if self.sch_ref else None

    def _norm(self, a):
        s = self._sch()
        return float(s.p.norm(a)) if s is not None else float(np.sqrt(np.sum(np.square(np.asarray(a, dtype=np.float64)))))

    def _win(self):
        return window_of(self.step_t, self.t0, self.T)

    def _write_ctx(self, name, arrs):
        D._savez(os.path.join(self.d, name), **arrs)

    def _ref(self, ctx, inc):
        self.ctx_refs[ctx] = self.ctx_refs.get(ctx, 0) + inc
        if self.ctx_refs[ctx] <= 0:
            self.ctx_refs.pop(ctx)
            f = os.path.join(self.d, ctx)
            if os.path.exists(f):
                os.remove(f)

    def _keep_row(self, kind, r, sc, ctx, ctx_arrs):
        """write one reservoir member now (arrays leave the device); returns its slot"""
        if ctx not in self.ctx_refs:
            self._write_ctx(ctx, ctx_arrs())
        self._ref(ctx, +1)
        self.n_files += 1
        f = os.path.join(self.d, "row_%s_%07d.npz" % (kind, self.n_files))
        out = {k: np.asarray(r[k], dtype=np.float64) for k in REC_ARRAYS if r.get(k) is not None}
        out["_scalars"] = np.array(json.dumps(dict(sc, ctx_file=ctx), default=D._jd))
        D._savez(f, **out)
        return dict(file=f, ctx=ctx, sc=sc)

    def _evict(self, slot):
        if os.path.exists(slot["file"]):
            os.remove(slot["file"])
        self._ref(slot["ctx"], -1)

    def _offer(self, kind, w, r, sc, ctx, ctx_arrs):
        self.n_offer[kind][w] += 1
        self.cand.append({k: sc.get(k) for k in ("kind", "k", "k_band", "window", "q_in", "nd", "drop_margin", "sub_kind",
                                                  "depth", "accepted", "h", "t_step", "t_piece",
                                                  "L_index", "L_index_prev", "q_clean", "q_clean_status")})
        res = self.res["att"][w] if kind == "att" else self.res["piece"][w][int(sc["k_band"])]
        res.offer(r, lambda rr: self._keep_row(kind, rr, sc, ctx, ctx_arrs), self._evict)

    # ------------------------------------------------------------------ pieces
    def sub_begin(self, kind, u0, t0, h, uP):
        s = self._sch()
        self.sub = dict(kind=kind, u0=u0, t0=float(t0), h=float(h), uP=uP, rows=[], Lpts=[u0], n=0, li_last=None, L_series=[],
                        depth=int(getattr(s, "_pdepth", 0) or 0) if s is not None else 0, step_t=self.step_t,
                        nu=None)
        if s is not None:
            s._last_gate_q = None

    def sub_row(self, r):
        sb = self.sub
        if sb is None:
            return
        s = self._sch()
        k = int(r["k"])
        sb["n"] = k + 1
        if int(r.get("Lfresh", 0)) == 1:                          # L was re-formed at THIS iterate (rhem3: Lpt is u)
            sb["Lpts"].append(r["u"])
        li = len(sb["Lpts"]) - 1
        li_prev, sb["li_last"] = sb.get("li_last"), li             # v2.1: the L-refresh index of every pass
        fresh_prev, sb["fresh_last"] = sb.get("fresh_last", False), int(r.get("Lfresh", 0)) == 1
        sb["L_series"].append(li)
        gq = getattr(s, "_last_gate_q", None) if s is not None else None
        prev = sb.get("prev_net", False)
        # the gate secant; without one, |d_k| / |D_(k-1)| is the secant only after a plain pass (review minor 3)
        sec_ = gq if gq is not None else (None if prev else r.get("rate"))
        qc, qic, qcs = clean_q(k, li, li_prev, sec_ if k >= 1 else None, prev, fresh_prev)
        if k == 0:
            q_in, rule = 1.0, "pass 0 (no net in pieces)"
        elif gq is not None:                                      # _subnet_pass evaluated the gate on this pass
            from integrators.scheme.rhem3 import g7_q_in
            q_in, rule = float(g7_q_in(1, 1.0, gq, bool(prev))), "g7_q_in(gate secant)"
        else:                                                     # no net consulted: |d_k| / |d_(k-1)| (uncapped)
            q_in, rule = float(r["rate"]), "rate (no net consulted)"
        sb["prev_net"] = bool(int(r.get("net_on", 0)))
        if s is not None:
            s._last_gate_q = None
        if sb["kind"] != "fallback" or k < 1:                     # the ramp and pass 0: the net never runs there
            return
        nd = self._norm(r["dup"])
        sb["last"] = (float(r["rate"]), nd)                       # the piece's claimed final error F(q) |d| (review 2)
        if not eligible_q(q_in):
            self.n_gate_closed["piece"] += 1
            return
        self.n_gate_open["piece"] += 1
        b_ = NM.k_band(k)
        if b_ is not None:
            self.n_open_wb[window_of(sb["step_t"], self.t0, self.T)][b_] += 1
        if self.kmax is not None and k > int(self.kmax):
            self.n_kgt["piece"] += 1
            return
        if sb["nu"] is None:
            sb["nu"] = 1.0 + self._norm(sb["uP"])
        sb["rows"].append(dict(r, q_in=q_in, q_in_rule=rule, q_gate=(None if gq is None else float(gq)), L_index=li,
                               nd=nd, nu=sb["nu"], L_index_prev=li_prev, q_clean=qc, q_in_clean=qic,
                               q_clean_status=qcs))

    def sub_end(self, accepted, reason, u):
        sb = self.sub
        if sb is None:
            return
        self.sub = None
        if sb["kind"] != "fallback":
            return
        self.npass_piece.append(int(sb["n"]))
        w = window_of(sb["step_t"], self.t0, self.T)
        lf = len(sb["Lpts"]) - 1
        claim = None
        if accepted and sb.get("last") is not None:               # F(q) |d| of the last pass (rhem3.fac_g7)
            from integrators.scheme.rhem3 import fac_g7
            claim = float(fac_g7(sb["last"][0]) * sb["last"][1])
        self.n_ctx += 1
        ctx = "ctx_piece_%07d.npz" % self.n_ctx

        def ctx_arrs():
            a = dict(u0=np.asarray(sb["u0"], dtype=np.float64), t0=np.float64(sb["t0"]), h=np.float64(sb["h"]),
                     uP=np.asarray(sb["uP"], dtype=np.float64), kind=np.array("one"),
                     accepted=np.float64(1.0 if accepted else 0.0), L_final=np.int64(lf),
                     claim=np.float64(np.nan if claim is None else claim),
                     Lpts=np.stack([np.asarray(x, dtype=np.float64) for x in sb["Lpts"]]))
            if u is not None:
                a["u_acc"] = np.asarray(u, dtype=np.float64)
            return a
        if self.probe_res is not None and accepted and u is not None:
            pc = "ctx_probe_%07d.npz" % self.n_ctx

            def keep_probe(_x, pc=pc):
                D._savez(os.path.join(self.d, pc), **ctx_arrs())
                return pc

            def drop_probe(old):
                f_ = os.path.join(self.d, old)
                if os.path.exists(f_):
                    os.remove(f_)
            self.probe_res.offer(None, keep_probe, drop_probe)
        if not sb["rows"]:
            return
        for r in sb["rows"]:
            dm = drop_margin(r["nd"], r["nu"])
            sc = _scalars(dict(r, accepted=int(bool(accepted)), reason="" if accepted else reason, attempt="one-step",
                               step_fallback=1),
                          dict(kind="one", sub_kind="fallback", h=float(sb["h"]), parent_dt=self.parent_dt,
                               t_step=float(sb["step_t"]), t_piece=float(sb["t0"]), window=w,
                               third=third_of_window(w), depth=sb["depth"], q_in=r["q_in"], q_in_rule=r["q_in_rule"],
                               q_gate=r["q_gate"], L_index=int(r["L_index"]), L_final=lf,
                               L_is_final=int(r["L_index"] == lf), nd=r["nd"], nu=r["nu"], drop_margin=dm,
                               L_index_prev=r["L_index_prev"], q_clean=r["q_clean"], q_in_clean=r["q_in_clean"],
                               q_clean_status=r["q_clean_status"], L_series=list(sb["L_series"]),
                               k_band=NM.k_band(int(r["k"])),
                               gamma=self.gamma, v2kind="piece", piece_npass=int(sb["n"])))
            if dm < 1.0:
                self.n_drop["piece"][w] += 1
                continue
            self._offer("piece", w, r, sc, ctx, ctx_arrs)

    # ------------------------------------------------------------------ attempts (rows arrive at confirm)
    def confirm_start(self, S):
        self._reset_step()

    def _store(self, rows, S_hist, subs, keep, S_new, u_pred, h, formula_ok):
        self.n_steps += 1
        if not rows:
            return
        w = window_of(S_hist["t"], self.t0, self.T)
        ctx = "ctx_three_%07d.npz" % self.n_steps
        nu = None
        Lix, lp, pnet, kp, fp = [], None, False, None, False          # v2.1: L-refresh index per pass, per attempt
        for r in rows:
            k_ = int(r["k"])
            if kp is None or k_ <= kp:                                # a new attempt (k restarts)
                li_, lp_, pn_, fp_ = 0, None, False, False
            else:
                li_, lp_, pn_, fp_ = lp + int(r.get("Lfresh", 0)), lp, pnet, fp
            ent_ = r.get("ent") or {}
            sec = ent_.get("q_phi_uncapped", r.get("q_unc"))
            # no uncapped secant recorded -> missing (never the capped q_phi as a clean q: review minor 4)
            Lix.append((li_, lp_) + clean_q(k_, li_, lp_ if (kp is not None and k_ == kp + 1) else None, sec, pn_, fp_))
            lp, pnet, kp, fp = li_, bool(int(r.get("net_on", 0))), k_, int(r.get("Lfresh", 0)) == 1

        def ctx_arrs():
            a = {kk: np.asarray(S_hist[kk], dtype=np.float64) for kk in D.HIST_KEYS}
            a.update(u_next=np.asarray(S_new["u"], dtype=np.float64),
                     u_pred=np.asarray(u_pred if u_pred is not None else S_new["u"], dtype=np.float64),
                     h=np.float64(h), formula_ok=np.float64(1.0 if formula_ok else 0.0), kind=np.array("three"))
            return a
        for r, (li_, lp_, qc_, qic_, qcs_) in zip(rows, Lix):
            k = int(r["k"])
            ent = r.get("ent") or {}
            qg = ent.get("q_phi")
            if int(r.get("placeholder", 0)) == 1:
                self.n_placeholder += 1
                continue
            if not eligible_q(qg):
                self.n_gate_closed["att"] += 1
                continue
            self.n_gate_open["att"] += 1
            if self.kmax is not None and k > int(self.kmax):
                self.n_kgt["att"] += 1
                continue
            if "u" not in r or "dup" not in r:
                continue
            if nu is None:
                nu = 1.0 + self._norm(u_pred if u_pred is not None else S_hist["u"])
            nd = float(ent["d"]) if ent.get("d") is not None else self._norm(r["dup"])
            dm = drop_margin(nd, nu)
            sc = _scalars(r, dict(kind="three", sub_kind="", h=float(h), parent_dt=self.parent_dt,
                                  t_step=float(S_hist["t"]), window=w, third=third_of_window(w), depth=0,
                                  q_in=float(r["q_in"]) if r.get("q_in") is not None else None, q_in_rule="rhem3 g7_q_in",
                                  q_gate=float(qg), nd=nd, nu=nu, drop_margin=dm, gamma=self.gamma, v2kind="att",
                                  k_band=NM.k_band(k), formula_ok=int(bool(formula_ok)), L_index=li_,
                                  L_index_prev=lp_, q_clean=qc_, q_in_clean=qic_, q_clean_status=qcs_))
            if dm < 1.0:
                self.n_drop["att"][w] += 1
                continue
            self._offer("att", w, r, sc, ctx, ctx_arrs)

    # ------------------------------------------------------------------ the end of the run
    def share(self):
        if NM.SHARE_RULE != "measured":
            return float(NM.SHARE_RULE), "declared"
        a, p = self.n_gate_open["att"], self.n_gate_open["piece"]
        return (a / float(a + p) if (a + p) else 0.0), "measured (gate-open attempt passes / all gate-open passes, every k)"

    def select(self):
        """C1 / A4 / review 4: per window n_att = round(min(share, MAX_ATT_SHARE) x PW) (<= its reservoir); the piece quota
        PW - n_att is spread over the k bands by allocate() (one per non-empty band, then by the band's gate-open piece
        passes, each <= its reservoir); a window's piece shortfall goes to the OTHER windows' piece reservoirs (allocate
        over every (window, band) with room), never to attempts; finally attempts <= floor(MAX_ATT_SHARE x drawn).  A
        uniform subsample of each stratum (own seeded generator); the rest of each stratum, shuffled, is kept as the
        refill list of failed targets.  Returns (slots, table, leftovers {stratum: [slots]})."""
        sh, _ = self.share()
        sh = min(sh, NM.MAX_ATT_SHARE)
        rng = np.random.default_rng([NM.SEED, zlib.crc32((self.key + "/select").encode())])
        nb = len(NM.K_BANDS)
        W = NM.N_WINDOWS
        ra = [self.res["att"][w].items for w in range(W)]
        rp = [[self.res["piece"][w][b].items for b in range(nb)] for w in range(W)]
        na = [min(len(ra[w]), int(math.floor(sh * self.pw + 0.5))) for w in range(W)]
        alloc = [allocate(self.pw - na[w], self.n_open_wb[w], [len(x) for x in rp[w]]) for w in range(W)]
        short = sum(self.pw - na[w] - sum(alloc[w]) for w in range(W))
        moved = 0
        if short > 0:
            flat_w = [self.n_open_wb[w][b] for w in range(W) for b in range(nb)]
            flat_a = [len(rp[w][b]) - alloc[w][b] for w in range(W) for b in range(nb)]
            extra = allocate(short, flat_w, flat_a)
            for i, e in enumerate(extra):
                alloc[i // nb][i % nb] += e
            moved = sum(extra)
        npc = sum(sum(a) for a in alloc)
        while sum(na) > 0 and sum(na) > int(math.floor(NM.MAX_ATT_SHARE * (sum(na) + npc))):
            na[int(np.argmax(na))] -= 1
        out, left, tab = [], {}, []
        for w in range(W):
            for key_, items, n in [(("att", w), ra[w], na[w])] + [(("piece", w, b), rp[w][b], alloc[w][b])
                                                                   for b in range(nb)]:
                perm = [int(i) for i in rng.permutation(len(items))]
                pick, rest = sorted(perm[:n]), perm[n:]
                for i in pick:
                    out.append(dict(items[i], stratum=key_))
                left[key_] = [dict(items[i], stratum=key_) for i in rest]
            tab.append(dict(window=w, att=na[w], piece=sum(alloc[w]), piece_per_band=list(alloc[w]),
                            att_reservoir=len(ra[w]), piece_reservoir_per_band=[len(x) for x in rp[w]],
                            gate_open_per_band=list(self.n_open_wb[w]), att_offered=self.n_offer["att"][w],
                            piece_offered=self.n_offer["piece"][w], att_dropped=self.n_drop["att"][w],
                            piece_dropped=self.n_drop["piece"][w]))
        tab.append(dict(total_att=sum(na), total_piece=npc, moved_across_windows=moved, quota=W * self.pw,
                        short=W * self.pw - sum(na) - npc, share_att_drawn=sum(na) / float(max(sum(na) + npc, 1))))
        return out, tab, left

    def summary(self):
        sh, rule = self.share()
        npp = np.asarray(self.npass_piece, dtype=float)
        return dict(share_att=sh, share_rule=rule, gate_open=dict(self.n_gate_open), gate_closed=dict(self.n_gate_closed),
                    k_gt_kmax=dict(self.n_kgt), placeholders=self.n_placeholder, per_window=self.pw,
                    n_steps=self.n_steps, n_fallback_pieces=len(self.npass_piece),
                    piece_npass_hist={str(int(v)): int(np.sum(npp == v)) for v in sorted(set(npp.tolist()))},
                    piece_npass_le2=int(np.sum(npp <= 2)) if len(npp) else 0, k_bands=[list(b) for b in NM.K_BANDS],
                    band_cap=self.band_cap, max_att_share=NM.MAX_ATT_SHARE)


def allocate(quota, weights, avail):
    """A4: integers n_b <= avail_b with sum = min(quota, sum avail): first one per band with records (largest weight
    first, while the quota lasts), then the rest proportional to the weights (largest remainder), saturated bands passing
    their share on; when no band with room has weight, the rest is spread evenly"""
    nb = len(avail)
    n = [0] * nb
    left = int(quota)
    for b in sorted(range(nb), key=lambda b: (-float(weights[b]), b)):
        if left > 0 and avail[b] > 0:
            n[b] += 1
            left -= 1
    while left > 0:
        act = [b for b in range(nb) if n[b] < avail[b]]
        if not act:
            break
        wt = [max(float(weights[b]), 0.0) for b in act]
        if sum(wt) <= 0:
            wt = [1.0] * len(act)
        tot = sum(wt)
        ideal = [left * x / tot for x in wt]
        give = [min(int(math.floor(x)), avail[b] - n[b]) for x, b in zip(ideal, act)]
        if sum(give) == 0:                                        # largest remainder, one at a time
            i0 = sorted(range(len(act)), key=lambda i: (-(ideal[i] - math.floor(ideal[i])), -wt[i], act[i]))[0]
            give[i0] = 1
        for g_, b in zip(give, act):
            n[b] += g_
            left -= g_
    return n


# ------------------------------------------------------------------------------------------------ targets (C2)
def frozen_nk(sch, G, u_start, tol, maxit, eps_rel=NM.TARGET_EPS_REL, rtol=1e-8):
    """the root of G (L frozen by the caller) by Newton-Krylov from u_start, J v by central differences of G (eps_rel
    (1 + |u|) / |v|), GMRES (sch.gmres) to rtol; converged when |G(u)| <= tol (1 + |u|) (scheme norm).  As
    rhem3.onestep_full_nk with the L re-forming removed.  Returns (u, info)."""
    p = sch.p
    u = u_start
    info = {"converged": False, "its": 0, "gmres": [], "jacobian": "central differences, L frozen"}
    for it in range(int(maxit) + 1):
        g = G(u)
        nd, nu = float(p.norm(g)), 1.0 + float(p.norm(u))
        info["res"] = nd / nu
        if not math.isfinite(nd):
            info["reason"] = "nonfinite residual"
            break
        if nd <= tol * nu:
            info["converged"] = True
            break
        if it == int(maxit):
            info["reason"] = "maxit"
            break
        uu = u

        def J(v, uu=uu):
            nv = float(p.norm(v))
            if nv == 0.0:
                return 0.0 * v
            e = eps_rel * (1.0 + float(p.norm(uu))) / nv
            return (G(uu + e * v) - G(uu - e * v)) * (0.5 / e)
        x, gi = sch.gmres(J, -1.0 * g, rtol)
        info["gmres"].append([int(gi.get("its", 0)), float(gi.get("rel", float("nan")))])
        if x is None or gi.get("status") in ("nonfinite", "nonfinite_rhs"):
            info["reason"] = "gmres %s" % gi.get("status")
            break
        u = u + x
        info["its"] = it + 1
    return u, info


def _gm(sch):
    keep = sch.gmres_max
    sch.gmres_max = D.NEWTON_GMRES_MAX
    return keep


def piece_root(sch, c, start, cap=None, record_series=False):
    """A1: the fixed point of the SAME piece map the scheme iterates -- L at the piece's last refresh point, the scheme's
    J.f ('fd'), tight solves (S5_SOLVE_TOL; the inexact rule acts only inside rhem3._G_at) -- by continuing its Picard
    passes on a copy from `start` (the accepted end state u_acc; the predictor when the piece was rejected) until
    |d| <= tol (1 + |u|), tol = TOL_FACTOR x the measured floor, at most PIECE_CAP passes (review 1d).  Stops early when
    non-finite, diverging (|d| > 1e3 x best) or stalled (review 3, rate-aware: no new minimum of |d| in STALL_WINDOW
    passes, or the median of the last 5 ratios |d_j| / |d_(j-1)| >= STALL_RATE).  Returns (u, info): status 'converged'
    (u + d at the stop), 'stalled_accepted' (best iterate + its d; best residual <= ACCEPT_FACTOR x floor), else u None.
    record_series: info['series'] = every residual (the floor probe)."""
    xp, p = sch.p.xp, sch.p
    th = thresholds()
    cap = int(th["cap"] if cap is None else cap)
    tol = th["tol"] if not record_series else 0.0
    setup, G, _ = sch._onestep_ops(xp.asarray(c["u0"]), float(c["t0"]), float(c["h"]))
    setup(xp.asarray(c["Lpts"][int(c["L_final"])]))
    u = xp.asarray(start)
    best_r, best_u, best_it, prev_r = float("inf"), None, -1, None
    ratios, series = [], []
    status, it, r = "cap", 0, float("nan")
    for it in range(cap):
        d = -1.0 * G(u)
        nd, nu = float(p.norm(d)), 1.0 + float(p.norm(u))
        r = nd / nu
        series.append(r)
        if not math.isfinite(r):
            status = "nonfinite"
            break
        if prev_r is not None and prev_r > 0:
            ratios.append(r / prev_r)
        prev_r = r
        if r <= tol:
            best_r, best_u, best_it, status = r, u + d, it, "converged"
            break
        if r < best_r:
            best_r, best_u, best_it = r, u + d, it
        if r > 1e3 * best_r:
            status = "diverged"
            break
        if not record_series and (it - best_it >= int(th["stall_window"]) or
                                  (len(ratios) >= 5 and float(np.median(ratios[-5:])) >= th["stall_rate"])):
            status = "stalled"
            break
        u = u + d
    if status != "converged" and best_u is not None and best_r <= th["accept"]:
        status = "stalled_accepted"
    ok = status in ("converged", "stalled_accepted")
    info = dict(converged=ok, status=status, res=best_r, res_last=r, passes=it + 1, best_pass=best_it,
                rate_last5=(float(np.median(ratios[-5:])) if len(ratios) >= 5 else None),
                start="u_acc" if c.get("u_acc") is not None else "uP",
                map="piece G, L frozen at Lpts[L_final], J.f %s, tight solves" % sch.o.get("jf"), **th)
    if record_series:
        info["series"] = series
    return (np.asarray(best_u, dtype=np.float64) if ok else None), info


def root_fd(sch, c):
    """u*_fd: the fixed point of the map the passes iterate, with the scheme's own J.f (the run's 'fd'), tight solves.
    three: fixed_point_full_nk (L re-formed at the iterate, as rules g7) to tol, or accepted at <= ACCEPT_FACTOR x floor;
    one: piece_root (A1) from u_acc (else the predictor)."""
    xp = sch.p.xp
    th = thresholds()
    keep = _gm(sch)
    try:
        if c["kind"] == "three":
            S = D._hist(xp, c)
            u, info = sch.fixed_point_full_nk(S, float(c["h"]), xp.asarray(c["u_pred"]), tol=th["tol"],
                                              maxit=th["maxit"])
            info = dict(D._scalars(info), gmres=info.get("gmres"), jf=sch.o.get("jf"), **th)
            res = float(info.get("res", float("nan")))
            st = "converged" if info.get("converged") else (
                "stalled_accepted" if (math.isfinite(res) and res <= th["accept"]) else str(info.get("reason", "failed")))
            info.update(status=st, converged=st in ("converged", "stalled_accepted"))
        else:
            start = c["u_acc"] if c.get("u_acc") is not None else c["uP"]
            u, info = piece_root(sch, c, start)
    finally:
        sch.gmres_max = keep
    return (np.asarray(u, dtype=np.float64) if (info.get("converged") and u is not None) else None), info


def floor_probe(sch, rec, out_json, log=print):
    """review 1a: the floor of the real piece map: every probe piece (accepted fallback pieces of this run, a reservoir)
    continued from its u_acc for FLOOR_PROBE_PASSES passes, no tolerance stop; per piece the plateau = the median
    residual of the passes after its minimum; floor = the median plateau over the pieces.  Written to out_json."""
    os.makedirs(os.path.dirname(out_json), exist_ok=True)        # dry run 28498041: data._wjson does not create it
    if rec.probe_res is None or not rec.probe_res.items:
        D._wjson(out_json, dict(floor=None, n=0, note="no accepted fallback piece in the probe run"))
        return None
    per = []
    for pc in rec.probe_res.items:
        c = D.load_ctx(os.path.join(rec.d, pc))
        _u, inf = piece_root(sch, c, c["u_acc"], cap=NM.FLOOR_PROBE_PASSES, record_series=True)
        sr = np.asarray(inf["series"], dtype=float)
        sr = sr[np.isfinite(sr)]
        if not len(sr):
            continue
        i0 = int(np.argmin(sr))
        tail = sr[i0:] if len(sr) - i0 >= 5 else sr[-5:]
        per.append(dict(h=float(c["h"]), t0=float(c["t0"]), r_first=float(sr[0]), r_min=float(sr[i0]),
                        plateau=float(np.median(tail)), argmin=i0, n=int(len(sr)), claim=float(c["claim"])))
    fl = float(np.median([x["plateau"] for x in per])) if per else None
    D._wjson(out_json, dict(floor=fl, n=len(per), pieces=per, rule="floor = median over pieces of the median residual "
                            "|d| / (1 + |u|) after each piece's minimum, continuing the piece's own map from u_acc for %d "
                            "passes (L at its last refresh point, FD J.f, tight solves)" % NM.FLOOR_PROBE_PASSES,
                            accept_factor=NM.ACCEPT_FACTOR, tol_factor=NM.TOL_FACTOR, drop_k=NM.DROP_K,
                            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    log("[n2v2] floor probe %s: floor %s over %d pieces" % (rec.key, fl, len(per)))
    return fl


def d_tight(sch, c, u, L_index=None):
    """d_k recomputed at u with tight solves (S5_SOLVE_TOL; no inexact rule) and L at the record's own L point: three =
    Phi_{L(u)}(u) - u (phi_increment); one = Phi_{L(Lpts[L_index])}(u) - u"""
    xp = sch.p.xp
    if c["kind"] == "three":
        d, _fu, _dd = sch.phi_increment(D._hist(xp, c), float(c["h"]), xp.asarray(u))
        return np.asarray(d, dtype=np.float64)
    setup, G, _ = sch._onestep_ops(xp.asarray(c["u0"]), float(c["t0"]), float(c["h"]))
    setup(xp.asarray(c["Lpts"][int(L_index)]))
    return np.asarray(-1.0 * G(xp.asarray(u)), dtype=np.float64)


V1_CODE = os.path.join(os.path.dirname(os.path.dirname(CODE)), "nn2_smoothflux_retrain", "code")


def root_exact(sch, c, key):
    """v1's target (diagnostic column): n2sf_data.target_solve = data.ustar_of with J.f exact and tol 1e-11, L at the root"""
    if V1_CODE not in sys.path:
        sys.path.insert(1, V1_CODE)
    import n2sf_data as ND1
    c1 = {k: v for k, v in c.items() if k not in ("Lpts", "L_final")}
    u, info = ND1.target_solve(sch, c1, {}, key)
    return (None if u is None else np.asarray(u, dtype=np.float64)), dict(info, jf="exact", tol=ND1.TARGET_NK_TOL)


class TargetCache:
    """per-solve roots on disk under <dir>, keyed by the sha of the solve's arrays AND of the target settings (floor,
    factors, cap, stall rule, iterations) and the code (review 5): a killed task's solved roots are reused by the rerun
    when the re-drawn solve, the settings and the code are identical.  Only SUCCESSFUL roots are cached (a failure is
    retried).  The directory is deleted once the run's records are written (review 6)."""

    def __init__(self, d):
        self.d = d
        os.makedirs(d, exist_ok=True)
        self.hits = self.new = 0
        self.salt = hashlib.sha256(json.dumps(dict(thresholds(), code=code_sha(), exact_tol="v1 1e-11"),
                                              sort_keys=True, default=str).encode()).hexdigest()

    def _f(self, sha, which):
        return os.path.join(self.d, "%s_%s_%s.npz" % (sha[:32], self.salt[:16], which))

    def get(self, sha, which):
        f = self._f(sha, which)
        if not os.path.exists(f):
            return None
        with np.load(f, allow_pickle=False) as z:
            info = json.loads(str(z["_info"]))
            u = np.array(z["u"]) if "u" in z.files else None
        self.hits += 1
        return u, dict(info, cache="hit")

    def put(self, sha, which, u, info):
        if u is None:                                             # a failure is never cached: the rerun retries it
            return
        f = self._f(sha, which)
        D._savez(f, _info=np.array(json.dumps(info, default=D._jd)), u=np.asarray(u, dtype=np.float64))
        self.new += 1
        kill = os.environ.get("N2V2_KILL_AFTER_TARGETS")          # restart test only: die like a preempted job
        if kill and self.new >= int(kill):
            print("[n2v2] N2V2_KILL_AFTER_TARGETS=%s reached: exit 137 (restart test)" % kill, flush=True)
            os._exit(137)


UNIT_NORM = {"rule": NM.TARGET_NORM_RULE, "sigma": [1.0] * len(F.FIELDS)}   # s = max|d_k| per field (sigma = 1)


def raw_of(r, gamma, q):
    """the 4 raw constants of one record at q (features.raw_consts, q floored at 1e-3 as pass_channels does)"""
    vel = F.axis_speeds(r["u"], float(gamma), np)
    return np.asarray(F.raw_consts(float(r["h"]), float(np.max(r["kappa"])), vel, tuple(r["dx"]), max(float(q), 1e-3), np),
                      dtype=np.float64)


def features_of(r, c, gamma, q):
    """(x19 float64, raw4 float64, s (5,), sd (5,)) of one record: features.pass_channels with the fixed divisor
    (channels 0..18 do not depend on the constants or on q) and features.raw_consts (the trainer standardises them by its
    (mu, sd)); s = the legacy target scale max(q, 1e-3) max|d_k| (nets A / B / v1), sd = max|d_k| per field (the v2.1
    q-free scale, from the same builder via target_norm sigma = 1)"""
    un = c["u"] if c["kind"] == "three" else c["u0"]
    dp = None if int(r["k"]) == 0 else r.get("dup_prev")
    ch, s = F.pass_channels(r["dup"], dp, r["u"], un, r["kappa"], float(gamma), float(r["h"]), tuple(r["dx"]), None,
                            rate=q, xp=np)
    _ch, sd = F.pass_channels(r["dup"], dp, r["u"], un, r["kappa"], float(gamma), float(r["h"]), tuple(r["dx"]), None,
                              rate=q, xp=np, target_norm=UNIT_NORM)
    return (np.asarray(ch[:19], dtype=np.float64), raw_of(r, gamma, q), np.asarray(s, dtype=np.float64),
            np.asarray(sd, dtype=np.float64))


def cast32(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)) or (a.size and float(np.abs(a).max()) > float(np.finfo(np.float32).max)):
        return None
    return a.astype(np.float32)


def rdir(root, phase, split, case, N):
    return os.path.join(root, phase, split, case, "N%04d" % int(N))


def _savez_c(path_, **arrs):
    np.savez_compressed(path_ + ".tmp.npz", **arrs)
    os.replace(path_ + ".tmp.npz", path_)


def write_run(sch, rec, root, cache_dir, case, N, phase, dt, info, net_meta=None, log=print, probe=None):
    """after a finished run: the C1 draw, the targets (C2; per solve, cached across restarts), the features and the
    record files (compressed) routed to the four splits (C6), a meta.json per split folder (written last).  A drawn
    record whose target fails (no root, non-finite) is NOT written: its scalars go to the meta ('failed') and the next
    member of the same stratum (window x k band, or window for attempts) replaces it (review 1b).  The run's yield
    (usable / quota) below MIN_YIELD is a WARN (record only, review 1c).  The target cache is deleted at the end."""
    t1 = time.time()
    slots, wtab, left = rec.select()
    quota = len(slots)
    tc = TargetCache(cache_dir)
    th = thresholds()
    splits = sorted(set(split_of(case, N, j, phase) for j in range(3)))
    dirs = {}
    for sp in splits:
        d = rdir(root, phase, sp, case, N)
        if os.path.isdir(d):
            shutil.rmtree(d)                                  # an interrupted earlier write of this run only
        os.makedirs(d)
        dirs[sp] = dict(dir=d, n=0, stats=dict(piece=0, att=0, with_exact=0, no_exact_root=0, stalled_accepted=0,
                                               sanity_fail=0, per_third=[0, 0, 0]))
    solved = {}
    exact_rng = np.random.default_rng([NM.SEED, zlib.crc32((rec.key + "/exact").encode())])
    tdiff, failed, refills = [], [], 0
    queue = list(slots)
    nrm = lambda a: float(sch.p.norm(sch.p.xp.asarray(a)))                         # noqa: E731
    while queue:
        slot = queue.pop(0)
        r = D.read_row(slot["file"])
        c = D.load_ctx(os.path.join(rec.d, slot["ctx"]))
        sc = json.loads(json.dumps(slot["sc"], default=D._jd))
        sp = split_of(case, N, int(sc["third"]), phase)
        st = dirs[sp]["stats"]
        key = slot["ctx"]
        if key not in solved:
            sha = arr_sha({k: v for k, v in c.items() if k != "kind"})
            got = tc.get(sha, "fd")
            if got is None:
                try:
                    got = root_fd(sch, c)
                except D.NUMERIC_ERRORS as e:
                    got = (None, dict(converged=False, status="error", error="%s: %s" % (type(e).__name__, str(e)[:160])))
                tc.put(sha, "fd", got[0], got[1])
            ex = None
            if got[0] is not None and float(exact_rng.random()) < float(NM.EXACT_DIAG):
                ex = tc.get(sha, "exact")
                if ex is None:
                    try:
                        ex = root_exact(sch, c, key)
                    except D.NUMERIC_ERRORS as e:
                        ex = (None, dict(converged=False, error="%s: %s" % (type(e).__name__, str(e)[:160])))
                    tc.put(sha, "exact", ex[0], ex[1])
            solved[key] = (got, ex, sha)
        (u_fd, inf_fd), ex, sha = solved[key]
        q = float(sc["q_in"])
        x19, raw4, s, sd = features_of(r, c, rec.gamma, q)
        raw4c = raw_of(r, rec.gamma, sc["q_in_clean"]) if sc.get("q_in_clean") is not None else None
        cols, bad = {}, False
        x32 = cast32(x19)
        dt_ = None
        if u_fd is not None and x32 is not None:
            dt_ = d_tight(sch, c, r["u"], sc.get("L_index"))
            sb = sd[:, None, None, None]                          # v2.1 item 1: q-free, (u* - u_k - d) / max|d_k|
            for k_, v in (("y_fd_tight", (u_fd - r["u"] - dt_) / sb), ("y_fd", (u_fd - r["u"] - r["dup"]) / sb)) + (
                    (("y_exact", (ex[0] - r["u"] - r["dup"]) / sb),) if (ex is not None and ex[0] is not None) else ()):
                v32 = cast32(v)
                if v32 is None:
                    bad = True if k_ != "y_exact" else bad
                else:
                    cols[k_] = v32
        if u_fd is None or x32 is None or bad:
            why = ("no target: %s" % (inf_fd or {}).get("status")) if u_fd is None else "non-finite inputs / target"
            failed.append(dict({k: sc.get(k) for k in ("v2kind", "k", "k_band", "window", "q_in", "nd", "h", "depth")},
                               split=sp, reason=why, fd_root=inf_fd, stratum=list(slot.get("stratum") or ())))
            alt = left.get(slot.get("stratum"))
            if alt:
                queue.append(alt.pop(0))                          # review 1b: refill from the same stratum
                refills += 1
            continue
        dtr = nrm(dt_ - r["dup"]) / max(nrm(r["dup"]), 1e-300)
        tdiff.append(dtr)
        arrs = dict(x19=x32, raw4=raw4, s=s, sd=sd, **cols)
        if raw4c is not None:
            arrs["raw4_clean"] = raw4c
        if ex is not None and ex[0] is not None:
            st["with_exact"] += 1
            sc["dist_v1_target"] = nrm(ex[0] - u_fd) / (1.0 + nrm(u_fd))
        elif ex is not None:
            st["no_exact_root"] += 1
        e_fd = nrm(r["u"] - u_fd)
        # review 2 (record only, replaces A1's gate): u* vs the scheme's accepted end state of the SAME map, relative to
        # the piece's claimed final error F(q) |d| at its stop; accepted pieces only (no claim for a full step here)
        sane, gap, claim = None, None, None
        if c["kind"] == "one" and c.get("u_acc") is not None and math.isfinite(float(c.get("claim", np.nan))):
            gap, claim = nrm(u_fd - c["u_acc"]), float(c["claim"])
            sane = int(gap <= NM.SANITY_FACTOR * max(claim, 1e-300))
            st["sanity_fail"] += int(not sane)
        if (inf_fd or {}).get("status") == "stalled_accepted":
            st["stalled_accepted"] += 1
        if NM.RECORD_STATES:                                      # A1: u* and the L point, as float32 differences to u_k
            arrs["ustar_minus_u"] = np.asarray(u_fd - r["u"], dtype=np.float32)
            if c["kind"] == "one":
                arrs["Lpt_minus_u"] = np.asarray(c["Lpts"][int(sc["L_index"])] - r["u"], dtype=np.float32)
        sc.update(format=NM.FORMAT, case=case, N=int(N), phase=phase, split=sp, run_key=rec.key, solve_sha=sha,
                  fd_root={k: v for k, v in (inf_fd or {}).items() if k != "series"}, has_fd=1,
                  exact_root=(ex[1] if ex is not None else None), has_exact=int(ex is not None and ex[0] is not None),
                  d_tight_vs_rec=dtr, e_k_fd=e_fd, q_exact_fd=nrm(r["u"] + r["dup"] - u_fd) / max(e_fd, 1e-300),
                  sanity_ok=sane, acc_gap=gap, claim=claim, sanity_ratio=(gap / claim if (gap is not None and claim)
                                                                           else None),
                  target_status=(inf_fd or {}).get("status"), usable=1, refill=int(slot not in slots),
                  cols=sorted(cols))
        arrs["_scalars"] = np.array(json.dumps(sc, default=D._jd))
        j = dirs[sp]["n"]
        _savez_c(os.path.join(dirs[sp]["dir"], "r_%d.npz" % j), **arrs)
        dirs[sp]["n"] += 1
        st[sc["v2kind"]] += 1
        st["per_third"][int(sc["third"])] += 1
    if probe is not None:
        probe(sch, rec, slots)
    n_ok = sum(dd["n"] for dd in dirs.values())
    n_piece = sum(dd["stats"]["piece"] for dd in dirs.values())
    yld = n_ok / float(max(quota, 1))
    warn = None
    if yld < NM.MIN_YIELD:                                        # review 1c: record only, never a stop
        warn = "WARN yield %.3f < MIN_YIELD %.2f (usable %d of quota %d; failed %d, refills %d)" % (
            yld, NM.MIN_YIELD, n_ok, quota, len(failed), refills)
        log("[n2v2] %s: %s" % (rec.key, warn))
    summ = dict(key=rec.key, drawn=quota, usable=n_ok, yield_=yld, yield_warn=warn, failed=len(failed), refills=refills,
                share_piece_usable=n_piece / float(max(n_ok, 1)), windows=wtab, recorder=rec.summary(),
                thresholds=th, splits={sp: dict(dirs[sp]["stats"], n=dirs[sp]["n"]) for sp in dirs},
                wall_targets_s=time.time() - t1, cache_hits=tc.hits, cache_new=tc.new, n_solves=len(solved),
                d_tight_vs_rec_median=(float(np.median(tdiff)) if tdiff else None),
                d_tight_vs_rec_max=(float(np.max(tdiff)) if tdiff else None))
    for sp, dd in dirs.items():
        meta = dict(format=NM.FORMAT, case=case, N=int(N), phase=phase, split=sp, dt=float(dt), t0=rec.t0, T=rec.T,
                    rules=NM.RULE_LABEL, kmax=NM.KMAX, n_windows=NM.N_WINDOWS, per_window=rec.pw, elig_gate=NM.ELIG_GATE,
                    thresholds=th, sanity_factor=NM.SANITY_FACTOR, preset=NM.PRESET,
                    k_bands=[list(b) for b in NM.K_BANDS], max_att_share=NM.MAX_ATT_SHARE,
                    exact_diag=NM.EXACT_DIAG, holdout=list(NM.HOLDOUT_RUNGS.get(case, ())), n_records=dd["n"],
                    stats=dd["stats"], failed=[x for x in failed if x["split"] == sp], run_summary=summ,
                    loop_net=net_meta, info=info, finished=True, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        D._wjson(os.path.join(dd["dir"], "meta.json"), meta)
    cd = os.path.join(root, phase, "_candidates")
    os.makedirs(cd, exist_ok=True)
    D._wjson(os.path.join(cd, "%s_N%04d.json.gz" % (case, int(N))), rec.cand, gz=True)
    shutil.rmtree(cache_dir, ignore_errors=True)                  # review 6: the records are written
    log("[n2v2] %s: %d usable of quota %d (%s), failed %d, refills %d, piece share %.3f, solves %d (cache hits %d), "
        "floor %.3g (%s), targets %.0f s" % (rec.key, n_ok, quota, {sp: dirs[sp]["n"] for sp in dirs}, len(failed),
                                             refills, summ["share_piece_usable"], len(solved), tc.hits, th["floor"],
                                             th["floor_src"], summ["wall_targets_s"]))
    return summ


def run_done(root, case, N, phase):
    return all(os.path.exists(os.path.join(rdir(root, phase, sp, case, N), "meta.json"))
               for sp in set(split_of(case, N, j, phase) for j in range(3)))


def iter_records(root, splits, cases=None):
    """(path, scalars) of every record file of the split folders (phase folders 'out' and 'in'; a '_loop' split lives
    under 'in'), runs in sorted order, records in index order; only runs whose meta.json exists"""
    for sp in splits:
        phase = "in" if sp.endswith("_loop") else "out"
        base = os.path.join(root, phase, sp)
        if not os.path.isdir(base):
            continue
        for case in sorted(os.listdir(base)):
            if cases and case not in cases:
                continue
            for lab in sorted(os.listdir(os.path.join(base, case))):
                dd = os.path.join(base, case, lab)
                if not os.path.exists(os.path.join(dd, "meta.json")):
                    continue
                n = D._rjson(os.path.join(dd, "meta.json"))["n_records"]
                for j in range(int(n)):
                    f = os.path.join(dd, "r_%d.npz" % j)
                    yield f, read_scalars(f)


def read_scalars(f):
    with np.load(f, allow_pickle=False) as z:
        sc = json.loads(str(z["_scalars"]))
        sc["_arrays"] = [k for k in z.files if k != "_scalars"]
    return sc


# ------------------------------------------------------------------------------------------------ job inputs (10 Nov)
class InputRefused(Exception):
    """the records root (a job input) is missing, malformed, unlabelled, mixed or labelled against the job's flag"""


DATA_MANIFEST_RULE = ("sha256 of the canonical JSON list, sorted by folder, of [<phase>/<split>/<case>/<rung>, "
                      "sha256(meta.json bytes), [[r_<j>.npz, size in bytes, sha256(the record's _scalars JSON)], ...]] "
                      "over every folder with a meta.json (record arrays are not hashed: their size and scalars are)")


def data_inputs(root, env_preset=None, allow_empty=False, hash_scalars=True):
    """Sanaa 10 Nov rulings 1-2: the records root is a JOB INPUT (never a default); its preset LABEL is read from the
    data's own meta.json files (and the first record's scalars of every folder, when they carry one), never trusted
    from a flag.  Refuses (InputRefused) when: the root is unset / not a directory; it holds no finished folder (unless
    allow_empty: the legacy generating plan); a folder's meta format is not NM.FORMAT; a record file is missing; a
    folder has no preset label; the folders carry more than one label; the label is not in NM.PRESETS_ALLOWED; a
    record's scalars name another preset than its folder; env_preset (N2V2_PRESET, when set) differs from the label.
    Returns the inputs record: resolved root, label + its source, counts per split / folder, data_manifest_sha256."""
    if not root:
        raise InputRefused("the records root is not set (N2V2_RECORDS is a required job input; no default)")
    if not os.path.isdir(root):
        raise InputRefused("the records root %s does not exist or is not a directory" % root)
    rr = os.path.realpath(root)
    entries, labels, formats, per_split, folders, unfinished = [], {}, set(), {}, {}, []
    known = set(NM.SPLITS) | set(s_ + "_loop" for s_ in NM.SPLITS)
    for phase in ("out", "in"):
        b = os.path.join(rr, phase)
        if not os.path.isdir(b):
            continue
        for sp in sorted(os.listdir(b)):
            if sp.startswith("_") or not os.path.isdir(os.path.join(b, sp)):
                continue                                          # _candidates (the generator's draw log)
            if sp not in known:
                raise InputRefused("%s/%s: unknown split folder (known: %s)" % (phase, sp, sorted(known)))
            for case in sorted(os.listdir(os.path.join(b, sp))):
                cd = os.path.join(b, sp, case)
                if not os.path.isdir(cd):
                    continue
                for lab in sorted(os.listdir(cd)):
                    dd = os.path.join(cd, lab)
                    rel = "/".join((phase, sp, case, lab))
                    mp = os.path.join(dd, "meta.json")
                    if not os.path.isdir(dd):
                        continue
                    if not os.path.exists(mp):
                        unfinished.append(rel)
                        continue
                    with open(mp, "rb") as fh:
                        raw = fh.read()
                    m = json.loads(raw.decode("utf-8"))
                    formats.add(m.get("format"))
                    if m.get("format") != NM.FORMAT:
                        raise InputRefused("%s: record format %r, this trainer reads %r" % (rel, m.get("format"), NM.FORMAT))
                    n = int(m["n_records"])
                    lab_ = m.get("preset")
                    if not lab_:
                        raise InputRefused("%s: meta.json carries no preset label (unlabelled data are refused)" % rel)
                    labels.setdefault(lab_, []).append(rel)
                    recs = []
                    for j in range(n):
                        f = os.path.join(dd, "r_%d.npz" % j)
                        if not os.path.isfile(f):
                            raise InputRefused("%s: record r_%d.npz missing (meta says %d records)" % (rel, j, n))
                        h = None
                        if hash_scalars or j == 0:
                            with np.load(f, allow_pickle=False) as z:
                                sraw = str(z["_scalars"])
                            h = hashlib.sha256(sraw.encode("utf-8")).hexdigest()
                            if j == 0:
                                sp_lab = json.loads(sraw).get("preset")
                                if sp_lab is not None and sp_lab != lab_:
                                    raise InputRefused("%s: record r_0 says preset %r, its meta.json %r" % (rel, sp_lab, lab_))
                        recs.append(["r_%d.npz" % j, os.path.getsize(f), h if hash_scalars else None])
                    entries.append([rel, hashlib.sha256(raw).hexdigest(), recs])
                    per_split[sp] = per_split.get(sp, 0) + n
                    folders[rel] = n
    if not entries and not allow_empty:
        raise InputRefused("the records root %s holds no finished record folder (<phase>/<split>/<case>/<rung>/meta.json)"
                           % rr)
    if len(labels) > 1:
        raise InputRefused("the records carry %d preset labels %s: one training run reads ONE scheme's data" % (
            len(labels), {k: len(v) for k, v in labels.items()}))
    label = next(iter(labels)) if labels else None
    if label is not None and label not in NM.PRESETS_ALLOWED:
        raise InputRefused("data preset label %r is not allowed (%s)" % (label, NM.PRESETS_ALLOWED))
    if env_preset and label is not None and env_preset != label:
        raise InputRefused("N2V2_PRESET=%s but the data say %s (read from %d meta.json files): refused (the data's own "
                           "label wins; unset N2V2_PRESET or fix the records root)" % (env_preset, label, len(entries)))
    if label is None:
        label = env_preset or None
    blob = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return dict(records_root=root, records_root_resolved=rr, preset=label,
                preset_source=("data: preset of %d meta.json files (+ the first record's scalars of each)" % len(entries)
                               if entries else ("N2V2_PRESET (no data yet)" if label else "none")),
                env_preset=env_preset or None, format=sorted(str(x) for x in formats), n_folders=len(entries),
                n_records=sum(folders.values()), per_split=per_split, folders=folders, unfinished=unfinished,
                data_manifest_sha256=hashlib.sha256(blob).hexdigest(), data_manifest_rule=DATA_MANIFEST_RULE,
                hash_scalars=bool(hash_scalars))


# ------------------------------------------------------------------------------------------------ extra inputs (11 Nov)
EXTRA_ENV = ("N2V2_EXTRA_K", "N2V2_EXTRA_PIECE", "N2V2_EXTRA_DSCALE")


def extra_spec_env(env=None):
    """the job's extra-input switches (default OFF -> None = the 23-channel net, bit for bit): N2V2_EXTRA_K = off | logk |
    onehot, N2V2_EXTRA_PIECE = 0 | 1, N2V2_EXTRA_DSCALE = 0 | 1; any other value is refused (InputRefused)"""
    env = os.environ if env is None else env
    km = (env.get("N2V2_EXTRA_K") or "off").strip()
    flags = []
    for k_ in ("N2V2_EXTRA_PIECE", "N2V2_EXTRA_DSCALE"):
        v = (env.get(k_) or "0").strip()
        if v not in ("0", "1"):
            raise InputRefused("%s=%r: 0 or 1" % (k_, v))
        flags.append(v == "1")
    try:
        return F.extra_spec(None if km == "off" else km, flags[0], flags[1])
    except ValueError as e:
        raise InputRefused("N2V2_EXTRA_K=%r: %s" % (km, e))


def record_dt(sc):
    """the macro step of a record: 'dt' (nn2_data_v3 records, M h_rk3) or 'parent_dt' (n2v2 generator records, the
    run's macro dt); refused (InputRefused) when it has neither or both disagree"""
    a, b = sc.get("dt"), sc.get("parent_dt")
    if a is None and b is None:
        raise InputRefused("record %s: no dt / parent_dt scalar (the piece switch needs the macro step)"
                           % sc.get("solve_id", sc.get("run_key")))
    if a is not None and b is not None and abs(float(a) - float(b)) > 1e-12 * abs(float(a)):
        raise InputRefused("record: dt %r != parent_dt %r" % (a, b))
    return float(a if a is not None else b)


def record_is_piece(sc):
    v = sc.get("v2kind")
    if v not in KINDS:
        raise InputRefused("record: v2kind %r, one of %s" % (v, KINDS))
    return v == "piece"


def extra_of(sc, sd, spec):
    """the (n_extra,) float64 extra constants of one stored record: features.extra_values from the record's k, v2kind,
    h, macro dt and stored sd (= the run time's call with the same values).  A full-step record with h != dt or a
    piece with h >= dt is refused (ValueError from the builder)."""
    if spec is None:
        return np.zeros(0, dtype=np.float64)
    pc = record_is_piece(sc) if spec["piece"] else None
    dt = record_dt(sc) if spec["piece"] else None
    return np.asarray(F.extra_values(spec, sc.get("k"), pc, sc.get("h"), dt, np.asarray(sd, dtype=np.float64), np),
                      dtype=np.float64)


def x_extra(sc, sd, spec, shape):
    """the extra channels of one record as float32 constant fields (n_extra,) + shape: the float64 values cast once,
    as the trainer casts the 4 standardised constants (n2v2_train.x_of)"""
    e = extra_of(sc, sd, spec)
    return np.broadcast_to(e[:, None, None, None], (len(e),) + tuple(shape)).astype(np.float32)
