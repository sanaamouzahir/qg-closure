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
    """records per window and run (dry run: N2V2_PER_WINDOW)"""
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


def drop_margin(nd, nu):
    """|d_k| / (DROP_K x NOISE_FLOOR x (1 + |u^P|)); < 1 = dropped (C2 drop rule)"""
    return float(nd) / max(NM.DROP_K * NM.NOISE_FLOOR * float(nu), 1e-300)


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

    def __init__(self, d, gamma, key, t0, T, phase, kmax=NM.KMAX, parent_dt=None, sch_ref=None):
        super().__init__(d, gamma, "g7", kmax=kmax, probe=False, parent_dt=parent_dt)
        self.key, self.t0, self.T, self.phase = key, float(t0), float(T), phase
        self.pw = per_window(phase)
        self.sch_ref = sch_ref
        nb = len(NM.K_BANDS)
        self.band_cap = int(math.ceil(NM.BAND_CAP_FACTOR * self.pw / float(nb)))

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
                                                  "depth", "accepted", "h", "t_step", "t_piece")})
        res = self.res["att"][w] if kind == "att" else self.res["piece"][w][int(sc["k_band"])]
        res.offer(r, lambda rr: self._keep_row(kind, rr, sc, ctx, ctx_arrs), self._evict)

    # ------------------------------------------------------------------ pieces
    def sub_begin(self, kind, u0, t0, h, uP):
        s = self._sch()
        self.sub = dict(kind=kind, u0=u0, t0=float(t0), h=float(h), uP=uP, rows=[], Lpts=[u0], n=0,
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
        gq = getattr(s, "_last_gate_q", None) if s is not None else None
        prev = sb.get("prev_net", False)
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
        nd = self._norm(r["dup"])
        sb["rows"].append(dict(r, q_in=q_in, q_in_rule=rule, q_gate=(None if gq is None else float(gq)), L_index=li,
                               nd=nd, nu=sb["nu"]))

    def sub_end(self, accepted, reason, u):
        sb = self.sub
        if sb is None:
            return
        self.sub = None
        if sb["kind"] != "fallback":
            return
        self.npass_piece.append(int(sb["n"]))
        if not sb["rows"]:
            return
        w = window_of(sb["step_t"], self.t0, self.T)
        lf = len(sb["Lpts"]) - 1
        self.n_ctx += 1
        ctx = "ctx_piece_%07d.npz" % self.n_ctx

        def ctx_arrs():
            a = dict(u0=np.asarray(sb["u0"], dtype=np.float64), t0=np.float64(sb["t0"]), h=np.float64(sb["h"]),
                     uP=np.asarray(sb["uP"], dtype=np.float64), kind=np.array("one"),
                     accepted=np.float64(1.0 if accepted else 0.0), L_final=np.int64(lf),
                     Lpts=np.stack([np.asarray(x, dtype=np.float64) for x in sb["Lpts"]]))
            if u is not None:
                a["u_acc"] = np.asarray(u, dtype=np.float64)
            return a
        for r in sb["rows"]:
            dm = drop_margin(r["nd"], r["nu"])
            sc = _scalars(dict(r, accepted=int(bool(accepted)), reason="" if accepted else reason, attempt="one-step",
                               step_fallback=1),
                          dict(kind="one", sub_kind="fallback", h=float(sb["h"]), parent_dt=self.parent_dt,
                               t_step=float(sb["step_t"]), t_piece=float(sb["t0"]), window=w,
                               third=third_of_window(w), depth=sb["depth"], q_in=r["q_in"], q_in_rule=r["q_in_rule"],
                               q_gate=r["q_gate"], L_index=int(r["L_index"]), L_final=lf,
                               L_is_final=int(r["L_index"] == lf), nd=r["nd"], nu=r["nu"], drop_margin=dm,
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

        def ctx_arrs():
            a = {kk: np.asarray(S_hist[kk], dtype=np.float64) for kk in D.HIST_KEYS}
            a.update(u_next=np.asarray(S_new["u"], dtype=np.float64),
                     u_pred=np.asarray(u_pred if u_pred is not None else S_new["u"], dtype=np.float64),
                     h=np.float64(h), formula_ok=np.float64(1.0 if formula_ok else 0.0), kind=np.array("three"))
            return a
        for r in rows:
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
                                  k_band=NM.k_band(k), formula_ok=int(bool(formula_ok))))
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
        """C1 / A4: per window n_att = round(min(share, MAX_ATT_SHARE) x PW) (<= its reservoir); the piece quota PW - n_att
        is spread over the k bands by allocate() (at least one per non-empty band, then proportional to the band's
        gate-open piece passes in that window, each <= its reservoir, shortfalls passed on); a window short of pieces
        gives the rest to attempts.  A uniform subsample of each reservoir (own seeded generator).  Returns (slots, table)."""
        sh, _ = self.share()
        sh = min(sh, NM.MAX_ATT_SHARE)
        rng = np.random.default_rng([NM.SEED, zlib.crc32((self.key + "/select").encode())])
        out, tab = [], []
        for w in range(NM.N_WINDOWS):
            ra = self.res["att"][w].items
            rpb = [r_.items for r_ in self.res["piece"][w]]
            na = min(len(ra), int(math.floor(sh * self.pw + 0.5)))
            alloc = allocate(self.pw - na, self.n_open_wb[w], [len(x) for x in rpb])
            npc = sum(alloc)
            if npc < self.pw - na:
                na = min(len(ra), self.pw - npc)
            for items, n in [(ra, na)] + list(zip(rpb, alloc)):
                if n >= len(items):
                    pick = list(range(len(items)))
                else:
                    pick = sorted(int(i) for i in rng.choice(len(items), n, replace=False))
                out += [items[i] for i in pick]
            tab.append(dict(window=w, att=na, piece=npc, piece_per_band=alloc, att_reservoir=len(ra),
                            piece_reservoir_per_band=[len(x) for x in rpb], gate_open_per_band=list(self.n_open_wb[w]),
                            att_offered=self.n_offer["att"][w], piece_offered=self.n_offer["piece"][w],
                            att_dropped=self.n_drop["att"][w], piece_dropped=self.n_drop["piece"][w],
                            short=self.pw - na - npc))
        return out, tab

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


def piece_root(sch, c, start):
    """A1: the fixed point of the SAME piece map the scheme iterates -- L at the piece's last refresh point, the scheme's
    J.f ('fd'), tight solves (S5_SOLVE_TOL; the inexact rule acts only inside rhem3._G_at) -- by continuing its Picard
    passes on a copy from `start` (the accepted end state u_acc; the predictor when the piece was rejected) until
    |d| <= PIECE_TOL (1 + |u|).  Stops early when non-finite, diverging (|d| > 1e3 x best) or stalled (no halving of the
    best |d| in STALL_WINDOW passes).  Returns (u, info): status 'converged' (u + d at the stop), 'stalled_accepted' (the
    best iterate + its d, best residual <= STALL_ACCEPT, PROVISIONAL), else u None."""
    xp, p = sch.p.xp, sch.p
    setup, G, _ = sch._onestep_ops(xp.asarray(c["u0"]), float(c["t0"]), float(c["h"]))
    setup(xp.asarray(c["Lpts"][int(c["L_final"])]))
    u = xp.asarray(start)
    best_r, best_u, best_it, last_halve, ref_r = float("inf"), None, -1, 0, float("inf")
    status, it, r = "cap", 0, float("nan")
    for it in range(int(NM.PIECE_CAP)):
        d = -1.0 * G(u)
        nd, nu = float(p.norm(d)), 1.0 + float(p.norm(u))
        r = nd / nu
        if not math.isfinite(r):
            status = "nonfinite"
            break
        if r <= NM.PIECE_TOL:
            best_r, best_u, best_it, status = r, u + d, it, "converged"
            break
        if r <= 0.5 * ref_r:
            last_halve, ref_r = it, r
        if r < best_r:
            best_r, best_u, best_it = r, u + d, it
        if r > 1e3 * best_r:
            status = "diverged"
            break
        if it - last_halve >= int(NM.STALL_WINDOW):
            status = "stalled"
            break
        u = u + d
    if status != "converged" and best_u is not None and best_r <= NM.STALL_ACCEPT:
        status = "stalled_accepted"
    ok = status in ("converged", "stalled_accepted")
    info = dict(converged=ok, status=status, res=best_r, res_last=r, passes=it + 1, best_pass=best_it,
                start="u_acc" if c.get("u_acc") is not None else "uP",
                map="piece G, L frozen at Lpts[L_final], J.f %s, tight solves" % sch.o.get("jf"), tol=NM.PIECE_TOL,
                stall_accept=NM.STALL_ACCEPT)
    return (np.asarray(best_u, dtype=np.float64) if ok else None), info


def root_fd(sch, c):
    """u*_fd: the fixed point of the map the passes iterate, with the scheme's own J.f (the run's 'fd'), tight solves.
    three: fixed_point_full_nk (L re-formed at the iterate, as rules g7), converged, or stalled at <= STALL_ACCEPT;
    one: piece_root (A1) from u_acc (else the predictor)."""
    xp = sch.p.xp
    keep = _gm(sch)
    try:
        if c["kind"] == "three":
            S = D._hist(xp, c)
            u, info = sch.fixed_point_full_nk(S, float(c["h"]), xp.asarray(c["u_pred"]), tol=NM.TARGET_TOL_FD,
                                              maxit=NM.TARGET_MAXIT)
            info = dict(D._scalars(info), gmres=info.get("gmres"), jf=sch.o.get("jf"), tol=NM.TARGET_TOL_FD)
            res = float(info.get("res", float("nan")))
            st = "converged" if info.get("converged") else (
                "stalled_accepted" if (math.isfinite(res) and res <= NM.STALL_ACCEPT) else str(info.get("reason", "failed")))
            info.update(status=st, converged=st in ("converged", "stalled_accepted"))
        else:
            start = c["u_acc"] if c.get("u_acc") is not None else c["uP"]
            u, info = piece_root(sch, c, start)
    finally:
        sch.gmres_max = keep
    return (np.asarray(u, dtype=np.float64) if (info.get("converged") and u is not None) else None), info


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


def root_exact(sch, c, key):
    """v1's target (diagnostic column): n2sf_data.target_solve = data.ustar_of with J.f exact and tol 1e-11, L at the root"""
    sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(CODE)), "nn2_smoothflux_retrain", "code"))
    import n2sf_data as ND1
    c1 = {k: v for k, v in c.items() if k not in ("Lpts", "L_final")}
    u, info = ND1.target_solve(sch, c1, {}, key)
    return (None if u is None else np.asarray(u, dtype=np.float64)), dict(info, jf="exact", tol=ND1.TARGET_NK_TOL)


class TargetCache:
    """per-solve roots, keyed by the sha of the solve's arrays, on disk under <dir>: a killed task's solved roots are
    reused by the rerun when the re-drawn solve is byte-identical (C2 restart path)"""

    def __init__(self, d):
        self.d = d
        os.makedirs(d, exist_ok=True)
        self.hits = self.new = 0

    def get(self, sha, which):
        f = os.path.join(self.d, "%s_%s.npz" % (sha[:40], which))
        if not os.path.exists(f):
            return None
        with np.load(f, allow_pickle=False) as z:
            info = json.loads(str(z["_info"]))
            u = np.array(z["u"]) if "u" in z.files else None
        self.hits += 1
        return u, dict(info, cache="hit")

    def put(self, sha, which, u, info):
        f = os.path.join(self.d, "%s_%s.npz" % (sha[:40], which))
        arrs = {"_info": np.array(json.dumps(info, default=D._jd))}
        if u is not None:
            arrs["u"] = np.asarray(u, dtype=np.float64)
        D._savez(f, **arrs)
        self.new += 1
        kill = os.environ.get("N2V2_KILL_AFTER_TARGETS")          # restart test only: die like a preempted job
        if kill and self.new >= int(kill):
            print("[n2v2] N2V2_KILL_AFTER_TARGETS=%s reached: exit 137 (restart test)" % kill, flush=True)
            os._exit(137)


def features_of(r, c, gamma, q):
    """(x19 float64, raw4 float64, s (5,)) of one record: features.pass_channels with the fixed divisor (channels 0..18
    do not depend on the constants) and features.raw_consts (the trainer standardises them by its (mu, sd))"""
    un = c["u"] if c["kind"] == "three" else c["u0"]
    dp = None if int(r["k"]) == 0 else r.get("dup_prev")
    ch, s = F.pass_channels(r["dup"], dp, r["u"], un, r["kappa"], float(gamma), float(r["h"]), tuple(r["dx"]), None,
                            rate=q, xp=np)
    vel = F.axis_speeds(r["u"], float(gamma), np)
    raw = np.asarray(F.raw_consts(float(r["h"]), float(np.max(r["kappa"])), vel, tuple(r["dx"]), max(float(q), 1e-3), np),
                     dtype=np.float64)
    return np.asarray(ch[:19], dtype=np.float64), raw, np.asarray(s, dtype=np.float64)


def cast32(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)) or (a.size and float(np.abs(a).max()) > float(np.finfo(np.float32).max)):
        return None
    return a.astype(np.float32)


def rdir(root, phase, split, case, N):
    return os.path.join(root, phase, split, case, "N%04d" % int(N))


def write_run(sch, rec, root, cache_dir, case, N, phase, dt, info, net_meta=None, log=print, probe=None):
    """after a finished run: the C1 draw, the targets (C2; per solve, cached across restarts), the features and the
    record files routed to the four splits (C6), a meta.json per split folder (written last).  Returns the summary."""
    t1 = time.time()
    slots, wtab = rec.select()
    tc = TargetCache(cache_dir)
    splits = sorted(set(split_of(case, N, j, phase) for j in range(3)))
    dirs = {}
    for sp in splits:
        d = rdir(root, phase, sp, case, N)
        if os.path.isdir(d):
            shutil.rmtree(d)                                  # an interrupted earlier write of this run only
        os.makedirs(d)
        dirs[sp] = dict(dir=d, n=0, stats=dict(piece=0, att=0, with_fd=0, no_fd_root=0, with_exact=0, no_exact_root=0,
                                               nonfinite=0, target_error=0, acc_gate_fail=0, stalled_accepted=0,
                                               per_third=[0, 0, 0]))
    solved = {}
    exact_rng = np.random.default_rng([NM.SEED, zlib.crc32((rec.key + "/exact").encode())])
    tdiff = []
    for slot in slots:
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
                    got = (None, dict(converged=False, error="%s: %s" % (type(e).__name__, str(e)[:160])))
                    st["target_error"] += 1
                tc.put(sha, "fd", got[0], got[1])
            ex = None
            if float(exact_rng.random()) < float(NM.EXACT_DIAG):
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
        x19, raw4, s = features_of(r, c, rec.gamma, q)
        dt_ = d_tight(sch, c, r["u"], sc.get("L_index"))
        nrm = lambda a: float(sch.p.norm(sch.p.xp.asarray(a)))                     # noqa: E731
        dtr = nrm(dt_ - r["dup"]) / max(nrm(r["dup"]), 1e-300)
        tdiff.append(dtr)
        sb = s[:, None, None, None]
        arrs = dict(x19=cast32(x19), raw4=raw4, s=s)
        cols = {}
        if u_fd is not None:
            cols["y_fd_tight"] = (u_fd - r["u"] - dt_) / sb
            cols["y_fd"] = (u_fd - r["u"] - r["dup"]) / sb
            st["with_fd"] += 1
        else:
            st["no_fd_root"] += 1
        if ex is not None and ex[0] is not None:
            cols["y_exact"] = (ex[0] - r["u"] - r["dup"]) / sb
            st["with_exact"] += 1
            sc["dist_v1_target"] = nrm(ex[0] - u_fd) / (1.0 + nrm(u_fd)) if u_fd is not None else None
        elif ex is not None:
            st["no_exact_root"] += 1
        bad = arrs["x19"] is None
        for k_, v in cols.items():
            v32 = cast32(v)
            if v32 is None:
                bad = True
            else:
                arrs[k_] = v32
        if bad:
            st["nonfinite"] += 1
            arrs["x19"] = arrs["x19"] if arrs["x19"] is not None else np.zeros((1,), np.float32)
        e_fd = nrm(r["u"] - u_fd) if u_fd is not None else None
        # A1 gate: |u* - u_acc| > ACC_GATE |u* - u_k - d_k| -> flagged, not trained (only where the SAME map has an
        # accepted end state: an accepted piece's u_acc, an accepted formula step's u_next)
        if c["kind"] == "one":
            acc = c.get("u_acc")
        else:
            acc = c["u_next"] if float(c.get("formula_ok", 0.0)) == 1.0 else None
        gate_ok, gap, cn = None, None, None
        if u_fd is not None and acc is not None and NM.ACC_GATE is not None:
            gap, cn = nrm(u_fd - acc), nrm(u_fd - r["u"] - dt_)
            gate_ok = int(gap <= NM.ACC_GATE * cn)
            if not gate_ok:
                st["acc_gate_fail"] += 1
        if (inf_fd or {}).get("status") == "stalled_accepted":
            st["stalled_accepted"] += 1
        if NM.RECORD_STATES and u_fd is not None:
            arrs["ustar"] = np.asarray(u_fd, dtype=np.float64)
            if c["kind"] == "one":
                arrs["Lpt"] = np.asarray(c["Lpts"][int(sc["L_index"])], dtype=np.float32)
        sc.update(format=NM.FORMAT, case=case, N=int(N), phase=phase, split=sp, run_key=rec.key, solve_sha=sha,
                  fd_root=dict(inf_fd, cache=None) if inf_fd else None, has_fd=int(u_fd is not None),
                  exact_root=(ex[1] if ex is not None else None), has_exact=int(ex is not None and ex[0] is not None),
                  d_tight_vs_rec=dtr, e_k_fd=e_fd,
                  q_exact_fd=(nrm(r["u"] + r["dup"] - u_fd) / max(e_fd, 1e-300) if e_fd else None),
                  acc_gate_ok=gate_ok, acc_gap=gap, c_norm=cn, target_status=(inf_fd or {}).get("status"),
                  usable=int((not bad) and u_fd is not None and gate_ok != 0), cols=sorted(cols))
        arrs["_scalars"] = np.array(json.dumps(sc, default=D._jd))
        j = dirs[sp]["n"]
        D._savez(os.path.join(dirs[sp]["dir"], "r_%d.npz" % j), **arrs)
        dirs[sp]["n"] += 1
        st[sc["v2kind"]] += 1
        st["per_third"][int(sc["third"])] += 1
    if probe is not None:
        probe(sch, rec, slots)
    summ = dict(key=rec.key, drawn=len(slots), windows=wtab, recorder=rec.summary(), splits={sp: dict(dirs[sp]["stats"],
                n=dirs[sp]["n"]) for sp in dirs}, wall_targets_s=time.time() - t1, cache_hits=tc.hits, cache_new=tc.new,
                n_solves=len(solved), d_tight_vs_rec_median=(float(np.median(tdiff)) if tdiff else None),
                d_tight_vs_rec_max=(float(np.max(tdiff)) if tdiff else None))
    for sp, dd in dirs.items():
        meta = dict(format=NM.FORMAT, case=case, N=int(N), phase=phase, split=sp, dt=float(dt), t0=rec.t0, T=rec.T,
                    rules=NM.RULE_LABEL, kmax=NM.KMAX, n_windows=NM.N_WINDOWS, per_window=rec.pw, elig_gate=NM.ELIG_GATE,
                    drop=dict(k=NM.DROP_K, floor=NM.NOISE_FLOOR, provisional=True), target_tol_fd=NM.TARGET_TOL_FD,
                    piece_tol=NM.PIECE_TOL, stall_accept=NM.STALL_ACCEPT, acc_gate=NM.ACC_GATE, preset=NM.PRESET,
                    k_bands=[list(b) for b in NM.K_BANDS], max_att_share=NM.MAX_ATT_SHARE,
                    exact_diag=NM.EXACT_DIAG, holdout=list(NM.HOLDOUT_RUNGS.get(case, ())), n_records=dd["n"],
                    stats=dd["stats"], run_summary=summ, loop_net=net_meta, info=info, finished=True,
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        D._wjson(os.path.join(dd["dir"], "meta.json"), meta)
    cd = os.path.join(root, phase, "_candidates")
    os.makedirs(cd, exist_ok=True)
    D._wjson(os.path.join(cd, "%s_N%04d.json.gz" % (case, int(N))), rec.cand, gz=True)
    log("[n2v2] %s: %d records (%s), share_att %.4f, solves %d (cache hits %d), targets %.0f s" % (
        rec.key, len(slots), {sp: dirs[sp]["n"] for sp in dirs}, summ["recorder"]["share_att"], len(solved), tc.hits,
        summ["wall_targets_s"]))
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
