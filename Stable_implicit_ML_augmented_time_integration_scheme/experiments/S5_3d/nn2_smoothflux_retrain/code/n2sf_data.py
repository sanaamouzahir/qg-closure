"""n2sf_data.py -- the data side of the NN2 smooth-flux retrain (spec experiments/S5_3d/spec/NN2_SMOOTHFLUX_RETRAIN_spec.md
v1; decisions ../LOG.md D1).  Pure numpy (no jax import here): the recorder, the draw, the split by time window, the
targets loop and the record files.  Everything numerical is REUSED from the g7 data lane of THIS tree
(ml3d/g7/data.py: Recorder, draw_thirds, draw_thirds_qquota, cand_band, third_of, ustar_of, read_row, load_ctx, _savez,
_wjson, _strip, record_set / sdir, DRAW_RULE, PER_RUN, KMAX, SEED); the trainer reads the files with data.iter_passes
unchanged.  What is new here (declared in LOG D1):
  * pieces: the halves fallback pieces (one-step member, rhem3 sub_kind 'fallback', passes 1 <= k <= KMAX) are a
    training draw of their own, PIECE_PER_RUN = 18 per run (n2rt.PIECE_PER_RUN of commit 63288978), 6 per time third,
    chosen DURING the run by a per-third reservoir (Algorithm R, own generator) so the spool holds at most 18 piece rows
    (a halves run has ~1200-2300 piece passes: data.Recorder would spool ~40 MB each).  Piece rows carry q_in =
    rhem3.g7_q_in(1, 1.0, gate secant, net on the previous pass) (= what _subnet_pass feeds the net; plain: the rate).
  * split by whole time windows: window = time third of the run's window [t0, T]; ONE held-out third per case (VAL_THIRD)
    -> split 'val' (or 'val_loop'), the other two -> 'train' ('train_loop').  The draw itself is the data lane's (18
    three-step records per run by thirds; 'qquota' for the in-loop phase), made once per run, then routed.
  * targets: u* only (the Picard variant's target; the Newton x_N is not computed: the recipe never reads it), by
    data.ustar_of (NK from the predictor, no root -> no target), unchanged; the FD audit (data.fd_one) is not run.
  * one generator per run (seeded by the run key), not the data lane's chained generator (parallel per-case tasks).
"""
import json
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
from ml3d.g7 import data as D  # noqa: E402  (numpy only; sets S5_SOLVE_TOL 1e-12 as the data lane does)
if CODE not in sys.path:
    sys.path.insert(1, CODE)
from n2sf_names import KMAX, RULE_LABEL, TARGET_JF, TARGET_NK_TOL  # noqa: E402

PER_RUN, SEED = D.PER_RUN, D.SEED                        # 18, 0: --per-run 18, seed 0; KMAX = 6 (n2sf_names; data.KMAX stays 6)
PIECE_PER_RUN = 18                                        # n2rt.PIECE_PER_RUN (commit 63288978 ml3d/g7/n2rt.py)
N_THIRDS = D.N_THIRDS
VAL_THIRD = {"KHr_64": 2, "TGVL_64": 2, "TGV16": 2}       # the held-out window: the LAST time third (forward in time)
FAMILY = {"KHr_64": "KH", "TGVL_64": "TGV", "TGV16": "TGV"}
S_STORE = {"KH": 30, "TGV": 45}                           # ml3d/g7/families.S_STORE (three-step store rule, n_dt)
N_RAMP = 3


def n_dt_of(case, N):
    """families.rung_steps' store rule: n_dt = max(1, round((Nt - 3) / S_STORE[family]))"""
    return max(1, int(round((int(N) - N_RAMP) / float(S_STORE[FAMILY[case]]))))


def target_solve(sch, c, cache, key):
    """the u* target: data.ustar_of on the SAME scheme object (same f, flux, positivity, L and step equation), with J.f exact
    and NK tol TARGET_NK_TOL for this solve only (Sanaa 8 Nov, LOG D7).  rhem3.jvp dispatches on sch._fcache at every call (None =
    exact) and data.ustar_of reads NK_TOL at call time; both are restored afterwards."""
    keep_tol = D.NK_TOL
    has = hasattr(sch, "_fcache")
    keep = (sch._fcache, sch.o.get("jf")) if has else None
    D.NK_TOL = TARGET_NK_TOL
    if has:
        sch._fcache = None
        sch.o["jf"] = TARGET_JF
    try:
        return D.ustar_of(sch, c, cache, key)
    finally:
        D.NK_TOL = keep_tol
        if has:
            sch._fcache, sch.o["jf"] = keep


def split_of(phase, third, case):
    """the split of a record by its time third: the held-out third -> val, else train; phase 'in' -> the _loop splits"""
    base = "val" if int(third) == int(VAL_THIRD[case]) else "train"
    return base + ("_loop" if phase == "in" else "")


def piece_eligible(sc, kmax=KMAX):
    """a trainable piece pass: a halves FALLBACK one-step solve's pass 1 <= k <= kmax (k 0 is the placeholder)"""
    return sc.get("kind") == "one" and sc.get("sub_kind") == "fallback" and 1 <= int(sc["k"]) <= int(kmax)


class GenRecorder(D.Recorder):
    """data.Recorder (three-step rows: unchanged, spooled on stored steps, drawn after the run) + the piece reservoir.
    sch_ref() -> the live scheme (for the gate secant of a net piece pass).  Pieces are finished at sub_end (their rows
    leave the device at once); every piece row's scalars become a candidate (counts, tables), only reservoir members keep
    arrays (row file + the piece's ctx file)."""

    def __init__(self, d, gamma, key, t0, T, kmax=KMAX, parent_dt=None, piece_per_run=PIECE_PER_RUN, sch_ref=None):
        super().__init__(d, gamma, "g7", kmax=kmax, probe=False, parent_dt=parent_dt)
        self.t0, self.T, self.key = float(t0), float(T), key
        self.cap = [piece_per_run // N_THIRDS] * N_THIRDS
        for j in range(piece_per_run - sum(self.cap)):
            self.cap[j] += 1
        self.res = [[] for _ in range(N_THIRDS)]            # per third: positions in the reservoir
        self.seen = [0] * N_THIRDS                           # per third: eligible rows seen (Algorithm R)
        self.rng_p = np.random.default_rng([SEED, zlib.crc32((key + "/pieces").encode())])
        self.ctx_of_pos, self.ctx_refs, self.ctx_pending = {}, {}, {}
        self.sch_ref = sch_ref
        self.n_piece_rows = self.n_ramp_rows = 0

    # -- piece rows: q_in as fed (or as it would be fed) to the net
    def sub_begin(self, kind, u0, t0, h, uP):
        super().sub_begin(kind, u0, t0, h, uP)
        self._reset_gate()

    def _reset_gate(self):
        s = self.sch_ref() if self.sch_ref else None
        if s is not None:
            s._last_gate_q = None

    def sub_row(self, r):
        if self.sub is None:
            return
        s = self.sch_ref() if self.sch_ref else None
        k = int(r["k"])
        prev = self.sub["rows"][-1] if self.sub["rows"] else None
        gq = getattr(s, "_last_gate_q", None) if s is not None else None
        if k == 0:
            q_in, rule = 1.0, "pass 0 (placeholder: never trained)"
        elif gq is not None:                                 # _subnet_pass ran on this pass (net run, gate evaluated)
            from integrators.scheme.rhem3 import g7_q_in
            q_in, rule = float(g7_q_in(1, 1.0, gq, bool(prev and prev.get("net_on")))), "g7_q_in(gate secant)"
        else:                                                # no net consulted: the secant |d_k| / |d_(k-1)| (uncapped)
            q_in, rule = float(r["rate"]), "rate (no net consulted)"
        r = dict(r, q_in=q_in, q_in_rule=rule, q_gate=(None if gq is None else float(gq)))
        if self.kmax is not None and k > int(self.kmax):      # never a candidate (data.Recorder._row_out): no arrays held
            r = {key: v for key, v in r.items() if key not in ("u", "dup", "dup_prev", "kappa")}
        super().sub_row(r)
        self._reset_gate()

    def sub_end(self, accepted, reason, u):
        if self.sub is None:
            return
        s = self.sub
        self.sub = None
        s.update(accepted=int(bool(accepted)), reason="" if accepted else str(reason)[:80], u_acc=u)
        self._finish_piece(s)

    def _finish_piece(self, s):
        fb = s["kind"] == "fallback"
        ctx = "ctx_%07d.npz" % self.n_ctx
        self.n_ctx += 1
        self.ctx_pending[ctx] = s if fb else None
        pr0 = self.probe
        for r in s["rows"]:
            n0 = len(self.cand)
            self.probe = True                                 # data.Recorder._row_out: the candidate scalars only
            try:
                self._row_out(dict(r, accepted=s["accepted"], reason=s["reason"], attempt="one-step",
                                   step_fallback=int(fb)),
                              dict(kind="one", sub_kind=s["kind"], h=s["h"], parent_dt=self.parent_dt), s["t0"], ctx, True)
            finally:
                self.probe = pr0
            if len(self.cand) == n0:                          # k > kmax: counted, not a candidate
                continue
            sc = self.cand[-1]
            sc["q_in_rule"] = r.get("q_in_rule")
            if fb:
                self.n_piece_rows += 1
            else:
                self.n_ramp_rows += 1
            if fb and piece_eligible(sc, self.kmax):
                self._offer(sc, r, ctx)
        self.ctx_pending.pop(ctx, None)                       # the piece's device arrays are released here

    def _offer(self, sc, r, ctx):
        j = D.third_of(sc["t_step"], self.t0, self.T)
        self.seen[j] += 1
        if len(self.res[j]) < self.cap[j]:
            self._keep(sc, r, ctx, j)
            return
        m = int(self.rng_p.integers(0, self.seen[j]))         # Algorithm R
        if m < self.cap[j]:
            old = self.res[j][m]
            self._drop(old)
            self.res[j].remove(old)
            self._keep(sc, r, ctx, j, at=m)

    def _keep(self, sc, r, ctx, j, at=None):
        pos = int(sc["pos"])
        if not os.path.exists(os.path.join(self.d, ctx)):     # first member of this piece (only while it is finished)
            s = self.ctx_pending[ctx]
            arrs = dict(u0=np.asarray(s["u0"], dtype=np.float64), t0=np.float64(s["t0"]), h=np.float64(s["h"]),
                        uP=np.asarray(s["uP"], dtype=np.float64), kind=np.array("one"),
                        accepted=np.float64(s["accepted"]))
            if s["u_acc"] is not None:
                arrs["u_acc"] = np.asarray(s["u_acc"], dtype=np.float64)
            D._savez(os.path.join(self.d, ctx), **arrs)
        self.ctx_refs[ctx] = self.ctx_refs.get(ctx, 0) + 1
        self.ctx_of_pos[pos] = ctx
        out = {key: np.asarray(r[key], dtype=np.float64) for key in ("u", "dup", "dup_prev", "kappa")
               if r.get(key) is not None}
        out["_scalars"] = np.array(json.dumps(sc))
        f = os.path.join(self.d, "row_%07d.npz" % pos)
        D._savez(f, **out)
        self.files.append((pos, f))
        if at is None:
            self.res[j].append(pos)
        else:
            self.res[j].insert(at, pos)

    def _drop(self, pos):
        f = os.path.join(self.d, "row_%07d.npz" % pos)
        if os.path.exists(f):
            os.remove(f)
        self.files = [(p, ff) for p, ff in self.files if p != pos]
        ctx = self.ctx_of_pos.pop(pos)
        self.ctx_refs[ctx] -= 1
        if self.ctx_refs[ctx] == 0:
            cf = os.path.join(self.d, ctx)
            if os.path.exists(cf):
                os.remove(cf)

    def piece_picks(self):
        return sorted(p for r_ in self.res for p in r_)

    # -- three-step rows of a NON-stored step: scalars only (review M2)
    def _store(self, rows, S_hist, subs, keep, S_new, u_pred, h, formula_ok):
        """data.Recorder._store on a stored step (unchanged: arrays + ctx); on a step that is not stored (n_dt) the rows
        still become candidates WITHOUT arrays (stored 0), so the run's candidates.json.gz holds the pass-1 rate of
        EVERY attempt: data.rebuild_placeholders then replays p from candidates on every step (its candidate path)
        instead of reading the scheme's attempt_rates for non-stored steps, which the g10 step records do not provide
        in that form.  The draw takes stored rows only (draw_three: rows with a file), as the data lane's."""
        if keep or self.probe:
            return super()._store(rows, S_hist, subs, keep, S_new, u_pred, h, formula_ok)
        self.n_skipped += 1
        self.probe = True
        try:
            for r in rows:
                self._row_out(r, dict(kind="three", sub_kind="", h=float(h), parent_dt=self.parent_dt, stored=0),
                              S_hist["t"], None, True)
            for s_ in subs:                                    # (none: pieces are finished at sub_end)
                for r in s_["rows"]:
                    self._row_out(dict(r, accepted=s_["accepted"], reason=s_["reason"], attempt="one-step",
                                       step_fallback=int(s_["kind"] == "fallback")),
                                  dict(kind="one", sub_kind=s_["kind"], h=s_["h"], parent_dt=self.parent_dt, stored=0),
                                  s_["t0"], None, True)
        finally:
            self.probe = False


def draw_three(rec, key, t0, T, phase):
    """the data lane's training draw of one run over its three-step candidates (data.draw_run without the sub-step
    draw): 'thirds' (out of loop) or 'qquota' (in loop, data.cand_band bands); one generator per run"""
    kinds = [x["kind"] for x in rec.cand]
    rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
    k_all = np.asarray(rec.k_all, dtype=int)
    t_all = np.asarray(rec.t_all, dtype=float)
    have = set(p for p, _f in rec.files)                       # rows with arrays (stored steps)
    pos3 = np.array([i for i, kd in enumerate(kinds) if kd == "three" and i in have], dtype=int)
    if not len(pos3):
        return []
    if phase == "in":
        b3 = np.asarray([D.cand_band(x) for x in rec.cand], dtype=int)[pos3]
        sel = D.draw_thirds_qquota(rng, k_all[pos3], t_all[pos3], b3, t0, T, per_run=PER_RUN, kmax=KMAX)
    else:
        sel = D.draw_thirds(rng, k_all[pos3], t_all[pos3], t0, T, per_run=PER_RUN, kmax=KMAX)
    return sorted(int(x) for x in pos3[sel])


def write_run(sch, rec, root, case, N, phase, t0, T, dt, steps, info, net_meta=None, log=print):
    """after a finished run: the draws, the targets (data.ustar_of, per record numerical failures counted), the record
    files routed by time third into the train / val (or _loop) split folders; per split folder meta.json (written last),
    candidates.json.gz and steps.json.gz (the WHOLE run's: data.rebuild_placeholders replays the full trace; the rows
    keep their run-wide positions).  Returns the summary (also in each meta)."""
    D.set_variant("picard")
    key = "%s/%s/N%04d" % (phase, case, int(N))
    label = "N%04d" % int(N)
    picks3 = draw_three(rec, key, t0, T, phase)
    picksp = rec.piece_picks()
    pos2f = dict(rec.files)
    splits = [split_of(phase, j, case) for j in range(N_THIRDS)]
    dirs = {}
    for sp in sorted(set(splits)):
        d = os.path.join(D.sdir(root, sp), case, label)
        if os.path.isdir(d):
            shutil.rmtree(d)                                  # an interrupted earlier write of this run only
        os.makedirs(d)
        dirs[sp] = dict(dir=d, n=0, stats=dict(three=0, piece=0, with_target=0, no_root=0, target_error=0,
                                              per_third=[0] * N_THIRDS))
    cache = {}
    xp = sch.p.xp
    t1 = time.time()
    slim = ("xN",) if phase == "in" else ()
    for kind, picks in (("three", picks3), ("piece", picksp)):
        for i in picks:
            src = pos2f[int(i)]
            r = D.read_row(src)
            c = D.load_ctx(os.path.join(rec.d, r["ctx_file"]))
            third = D.third_of(r["t_step"], t0, T)
            sp = splits[third]
            st = dirs[sp]["stats"]
            try:
                ust, inf = target_solve(sch, c, cache, r["ctx_file"])
            except D.NUMERIC_ERRORS as e:
                ust, inf = None, dict(converged=False, start="predictor", error="%s: %s" % (type(e).__name__, str(e)[:160]))
                cache[r["ctx_file"]] = (None, inf)
                st["target_error"] += 1
            with np.load(src, allow_pickle=False) as z:
                arrs = {k: np.array(z[k]) for k in z.keys()}
            sc = json.loads(str(arrs["_scalars"]))
            ax = tuple(range(1, np.ndim(r["dup"])))
            sc.update(sd_field=np.max(np.abs(r["dup"]), axis=ax).tolist(),
                      su_field=np.max(np.abs(r["u"] - D.arrs_un(c)), axis=ax).tolist(),
                      third=third, window_third=third, val_third=VAL_THIRD[case], n2sf_kind=kind,
                      ustar_start=inf.get("start"), nk_res=inf.get("res"), nk_its=inf.get("its"),
                      nk_vs_accepted=inf.get("vs_accepted"), has_target=int(ust is not None),
                      target_jf=TARGET_JF, target_nk_tol=TARGET_NK_TOL,
                      target_rule="data.ustar_of with J.f exact and tol 1e-11 (Sanaa 8 Nov; the runs stay on FD J.f): the root of the record's own step equation (three-step at the macro dt "
                                  "/ one-step at the piece's h) by full-Jacobian NK from the predictor; no root -> no "
                                  "target (ml3d/g7/data.py:26-33, 962)")
            arrs["un"] = D.arrs_un(c)
            if ust is not None:
                arrs["ustar"] = np.asarray(ust, dtype=np.float64)
                e = float(sch.p.norm(xp.asarray(r["u"]) - xp.asarray(ust)))
                sc.update(e_k=e, q_exact=float(sch.p.norm(xp.asarray(r["u"]) + xp.asarray(r["dup"]) - xp.asarray(ust)))
                          / max(e, 1e-300))
                st["with_target"] += 1
            else:
                st["no_root"] += 1
                sc["nk_tried"] = inf.get("tried")
            for k_ in slim:
                arrs.pop(k_, None)
            arrs["_scalars"] = np.array(json.dumps(sc, default=D._jd))
            j = dirs[sp]["n"]
            D._savez(os.path.join(dirs[sp]["dir"], "r_%d.npz" % j), **arrs)
            dirs[sp]["n"] += 1
            st[kind] += 1
            st["per_third"][third] += 1
    wall_t = time.time() - t1
    cand = rec.cand
    summ = dict(key=key, picks_three=len(picks3), picks_piece=len(picksp), candidates=len(cand),
                candidates_three=sum(1 for x in cand if x["kind"] == "three"),
                candidates_piece=sum(1 for x in cand if x["kind"] == "one" and x.get("sub_kind") == "fallback"),
                piece_eligible_seen_per_third=list(rec.seen), piece_rows=rec.n_piece_rows, ramp_rows=rec.n_ramp_rows,
                n_rows_total=rec.n_rows_total, n_stored_steps=rec.n_stored, wall_targets_s=wall_t,
                splits={sp: dict(dirs[sp]["stats"], n=dirs[sp]["n"]) for sp in dirs})
    for sp, dd in dirs.items():
        D._wjson(os.path.join(dd["dir"], "candidates.json.gz"), cand, gz=True)
        D._wjson(os.path.join(dd["dir"], "steps.json.gz"), D._strip(steps), gz=True)
        meta = dict(label=label, key="%s/%s" % (case, label), split=sp, case=case, family=FAMILY[case], params={},
                    Nt=int(N), dt=float(dt), n_dt=n_dt_of(case, N), t0=float(t0), T=float(T), T_end=float(T),
                    variant=("picard" if net_meta else None), data_rule="g7", keep_rejected=D.KEEP_REJECTED,
                    n_stored_steps=rec.n_stored, rules=RULE_LABEL, finished=True, fail="",
                    n_rows_total=rec.n_rows_total, n_candidates=len(cand), selected_rows=None, n_selected=dd["n"],
                    per_run=PER_RUN, kmax=KMAX, seed=SEED, draw_rule=D.DRAW_RULE,
                    train_draw=("qquota" if phase == "in" else "thirds"), piece_per_run=PIECE_PER_RUN,
                    piece_rule="halves fallback pieces, passes 1 <= k <= %d, per-third reservoir (Algorithm R) of %s"
                               % (KMAX, rec.cap),
                    window_split=dict(thirds_in_split=[j for j in range(N_THIRDS) if splits[j] == sp],
                                      val_third=VAL_THIRD[case], rule="whole time thirds of [t0, T]; the val third is "
                                                                     "held out per case"),
                    stats=dd["stats"], run_summary=summ, loop_net=net_meta, info=info,
                    code_hash=D.code_hash(), solve_tol=os.environ.get("S5_SOLVE_TOL"),
                    nk=dict(tol=TARGET_NK_TOL, jf=TARGET_JF, maxit=D.NK_MAXIT, gmres_max=D.NEWTON_GMRES_MAX),
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        D._wjson(os.path.join(dd["dir"], "meta.json"), meta)
    log("[n2sf] %s: %d three-step + %d piece records drawn (candidates %d / %d), targets %.0f s: %s" % (
        key, len(picks3), len(picksp), summ["candidates_three"], summ["candidates_piece"], wall_t,
        {sp: (v["n"], v["with_target"]) for sp, v in summ["splits"].items()}))
    return summ


def rebuild_selfcheck(root, case, N, phase):
    """record only: data.rebuild_placeholders (the trainer's loader replay) on each written split folder of the run"""
    out = {}
    for sp in sorted(set(split_of(phase, j, case) for j in range(N_THIRDS))):
        dd = os.path.join(D.sdir(root, sp), case, "N%04d" % int(N))
        try:
            m = D._rjson(os.path.join(dd, "meta.json"))
            if int(m.get("n_selected", 0)):
                _f, S = D.rebuild_placeholders(dd, m)
                out[sp] = dict(ok=True, **{k: v for k, v in S.items() if k != "_flags"})
            else:
                out[sp] = dict(ok=True, note="no records in this split folder")
        except Exception as ex:                              # noqa: BLE001  a record; the trainer's loader decides
            out[sp] = dict(ok=False, error="%s: %s" % (type(ex).__name__, str(ex)[:400]))
    return out


def run_done(root, case, N, phase):
    """every split folder of the run has its meta.json (written last)"""
    D.set_variant("picard")
    return all(os.path.exists(os.path.join(D.sdir(root, sp), case, "N%04d" % int(N), "meta.json"))
               for sp in set(split_of(phase, j, case) for j in range(N_THIRDS)))
