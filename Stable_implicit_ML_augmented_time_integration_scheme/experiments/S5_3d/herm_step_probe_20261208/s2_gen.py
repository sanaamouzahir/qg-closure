"""s2_gen.py -- ONE stage-2 generation task (case, rung), d = 2 / 3: `v2_stageb.py gen` UNCHANGED on disk, run in this process
after four in-memory wrappers (the lead's rulings of 8 Dec evening, provisional; record_path_version "spec-v1, 8 Dec"):

  law    sp_tg_law.wire(law, coef, dim) FIRST (the probe's way, sp_tg_run.main): 'orig' = nothing installed (the census
         case's own law, the stage-1 path); 'const' / 'rho' / 't3' = the conduction law swapped in memory
  F4     v2_stageb.ustar wrapped: the label route runs PLAIN FIRST for every record kind (Picard continuation to 1e-12,
         a stall accepted at 1e-11), Newton to 1e-11 (+ the 1e-12 polish) only if the plain route fails -- the stage-1
         route itself, called with the order of its accepted classes (v2_stageb.ustar's `order` line); the twin class is
         kept for the records.  Which method gave u* is in the index (ustar_method, label_rule) and in the label log.
  F5     for an ACCEPTED attempt (and an accepted piece): u* bitwise equal to the accepted state, or |d(accepted)| / nu
         <= 1e-12 (the label start already converged) -> logged (f5 = true); s2_records drops and counts those records
  F1     CANCELLED by spec v2 section 5 (Sanaa 8 Dec 20:16: no piece records in 2-D / 3-D; new records from full-step
         attempts only).  The code below is kept, OFF by default: it runs only with --pieces, which no driver passes.
         (was:) fallback-piece records (new in 2-D / 3-D; 1-D had them): a pass recorder on the scheme's own pass_hook (kind
         'piece' events of rhem3._piece_v3: begin u0 / uP / t0 / h / nu / depth, every pass's iterate u_k and plain d_k)
         for the pieces of the task's selected L / E steps (the steps whose first full attempt was rejected), with the
         1-D gate (b1_select.piece_picks mirrored): k >= G1 (2), G3 (0.4) < q_k <= G4 (2.5) with q_k = |d_k| / |d_(k-1)|
         of the piece, not the pass an accepted piece stopped on, |d_k| >= min_d_over_floor (2) x the piece floor
         (floor_knobs piece_floor x nu, the piece's own stop floor); picks: the first, one seeded random among the rest
         (seed bn_select.sub_seed(seed, 'netoff_piece', case, rung, n, j)), and (F3) EVERY other pass with q in (1, 2.5].
         Labels on the piece's own map after the march: G1 = rhem3.onestep_full_ops(u0, t0, h) (the one-step member,
         L re-formed at u: the map the v3 piece iterates), d(u) = -G1(u), tight solves; route as F4 (plain first,
         Newton-Krylov on G1 with its central-difference Jacobian + the scheme's GMRES second); start: the piece's end
         state (accepted) or its iterate of smallest |d_k| (rejected), b1_job's rule.
         Files: <data>/steps/<case>_N<rung>_s<n>_p<j>.npz (S_u = u0, uP, ustar, w, h, dt, nu, t0, depth, e_ref NaN),
         <data>/recs/<case>_N<rung>_s<n>_p<j>_k<k>.npz (u, d_dep, d_tight, d_prev, D_prev), rows ->
         <data>/index_parts_piece/<case>_N<rung>.csv, stat -> <data>/gen_stat_piece/<case>_N<rung>.json
  F2     (NOT changed) the classes F and W stay out, as stage 1: spec section 4 says "the stage-1 record path, unchanged"
         and its record definition names neither class, so stage 1's eligible classes (M, S, L + E) are kept.

    <py> -B s2_gen.py --law L --coef C --dim D --log-dir DIR -- <v2_stageb gen arguments>
    (2-D: through tg2_chain.py entry / sp_tg256_chain.py entry, as every 2-D child)
Exit: gen's rc (0 ok, 5 identity / labels, 7 raised, 8 budget); 9 the piece stage raised (gen_stat_piece holds why)."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
V2 = os.path.join(S5, "v2_trainer_20261122")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (os.path.join(S5, "code"), BNV, V2, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

VERSION = "spec-v1, 8 Dec"
F5_TOL = 1e-12
PIECE_SEED_TAG = "netoff_piece"                     # = b1_select.PIECE_SEED_TAG
PIECE_COLS_EXTRA = ("piece_id", "piece_depth", "piece_h", "piece_outcome", "attempt", "pick", "floor", "label_res",
                    "d_norm", "nu", "record_path_version", "label_order")
LOG = {"dir": None}


def sha_arr(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def log(rec):
    if not LOG["dir"]:
        return
    os.makedirs(LOG["dir"], exist_ok=True)
    with open(os.path.join(LOG["dir"], "labels_%d.jsonl" % os.getpid()), "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


# ------------------------------------------------------------------------------------------------ F4 + F5, full steps
def wrap_ustar(SB, U):
    orig = SB.ustar

    def ustar(ops, C, sch, S, h, u_start, cls, nu, tol=1e-12, cap=None):
        import numpy as np
        us, info = orig(ops, C, sch, S, h, u_start, "M", nu, tol=tol, cap=cap)   # "M": the plain-first order
        rec = dict(kind="full", twin_class=cls, order="plain_first", method=info.get("method"), rule=info.get("rule"),
                   res_over_nu=info.get("res_over_nu"), t=float(S["t"]), h=float(h))
        if us is not None:
            rec["ustar_sha256"] = sha_arr(us)
            if cls not in SB.REJECT_CLASSES:
                same = bool(np.array_equal(np.asarray(us), np.asarray(u_start)))
                try:
                    r0 = float(U.wnorm(U.phi_forward(ops, C, S, h, u_start)[1], ops.w)) / float(nu)
                except Exception as ex:                  # noqa: BLE001
                    r0 = None
                    rec["f5_error"] = str(ex)[:200]
                rec.update(f5_same=same, f5_res_start_over_nu=r0, f5=bool(same or (r0 is not None and r0 <= F5_TOL)))
        log(rec)
        return us, info
    ustar.s2_wrapped = True
    SB.ustar = ustar


# ------------------------------------------------------------------------------------------------ F1 pieces: recorder
def _host(a):
    import numpy as np
    return None if a is None else np.asarray(a, dtype=np.float64)


class PieceRec(object):
    """record only: the fallback pieces of the wanted steps (kind 'piece' pass_hook events), picks at each piece's end"""

    def __init__(self, want, gate, mind, seed, case, rung):
        self.want, self.gate, self.mind, self.seed, self.case, self.rung = set(want), gate, mind, seed, case, int(rung)
        self.sch, self.cur, self.caps, self.err, self.count = None, None, {}, [], {}

    def install(self, K):
        import v2_rec as R
        inst0 = K.install
        me = self

        def install_(sch, rec, *a, **kw):
            out = inst0(sch, rec, *a, **kw)
            s = out if out is not None else sch
            r0 = s.pass_hook

            def hook(ev):
                if r0 is not None:
                    r0(ev)
                try:
                    me.handle(s, rec, ev, R)
                except Exception as ex:                  # noqa: BLE001  record only: never breaks the run
                    if len(me.err) < 20:
                        me.err.append("%s: %s" % (type(ex).__name__, str(ex)[:300]))
            s.pass_hook = hook
            me.sch = s
            return out
        K.install = install_

    def handle(self, s, rec, ev, R):
        if ev.get("kind") != "piece":
            return
        e = ev.get("ev")
        if e == "begin":
            n = R.step_of(rec)
            if n is None or int(n) not in self.want:
                self.cur = None
                return
            n = int(n)
            j = self.count.get(n, 0) + 1
            self.count[n] = j
            self.cur = dict(n=n, j=j, u0=ev["u0"], uP=ev.get("uP"), t0=float(ev["t0"]), h=float(ev["h"]),
                            nu=float(ev["nu"]), depth=int(ev.get("depth", 0)), passes=[], dev=[],
                            floor=float(s.floor_knobs["piece_floor"]) * float(ev["nu"]), w=_host(getattr(s.prob_raw, "w", None)))
            return
        cur = self.cur
        if cur is None:
            return
        if e == "pass":
            cur["dev"].append(dict(u=ev["u"], d=ev["d"]))
            cur["passes"].append(dict(k=int(ev["k"]), nd=float(ev.get("nd_d", ev["nd"])), q_ev=ev.get("q")))
            return
        if e == "end":
            self.cur = None
            self.finish(cur, bool(ev.get("ok")), ev.get("reason"), ev.get("u"))

    def picks(self, cur, ok):
        """b1_select.piece_picks' gate on this piece + F3: [(k, why, q, d_over_floor)]"""
        g = self.gate
        k1, lo, hi = int(g["G1_k_min"]), float(g["G3_q_lower"]), float(g["G4_q_upper"])
        ps = cur["passes"]
        last = len(ps) - 1
        cand = []
        for j, p in enumerate(ps):
            q = (p["nd"] / ps[j - 1]["nd"]) if (j > 0 and ps[j - 1]["nd"] > 0) else None
            if p["k"] < k1 or q is None or not (lo < q <= hi):
                continue
            if ok and j == last:
                continue
            if p["nd"] < self.mind * cur["floor"]:
                continue
            cand.append((p["k"], q, p["nd"] / cur["floor"]))
        if not cand:
            return []
        out = [(cand[0][0], "first", cand[0][1], cand[0][2])]
        rest = cand[1:]
        if rest:
            import bn_select as BS
            rng = random.Random(BS.sub_seed(self.seed, PIECE_SEED_TAG, self.case, self.rung, cur["n"], cur["j"]))
            k, q, dof = rng.choice(rest)
            out.append((k, "random", q, dof))
        have = {x[0] for x in out}
        out += [(k, "rate_1_2p5_all", q, dof) for k, q, dof in cand if q > 1.0 and k not in have]       # F3
        return out

    def finish(self, cur, ok, reason, u_end):
        pk = self.picks(cur, ok)
        P, D = cur["passes"], cur["dev"]
        keep = {}
        for k, why, q, dof in pk:
            i = next(i for i, p in enumerate(P) if p["k"] == k)
            keep[k] = dict(u=_host(D[i]["u"]), d=_host(D[i]["d"]), d_prev=_host(D[i - 1]["d"]) if i >= 1 else None,
                           why=why, q=q, dof=dof, nd=P[i]["nd"])
        start = None
        if pk:
            if ok and u_end is not None:
                start = _host(u_end)
            elif P:
                start = _host(D[min(range(len(P)), key=lambda i: P[i]["nd"])]["u"])
        self.caps.setdefault(cur["n"], []).append(dict(
            j=cur["j"], n=cur["n"], u0=_host(cur["u0"]), uP=_host(cur["uP"]), t0=cur["t0"], h=cur["h"], nu=cur["nu"],
            depth=cur["depth"], floor=cur["floor"], w=cur["w"], ok=ok, reason=reason, keep=keep, start=start,
            npass=len(P)))


# ------------------------------------------------------------------------------------------------ F1 pieces: labels
def piece_label(sch, pc):
    """(u*, info): plain continuation on d(u) = -G1(u) first, Newton-Krylov second (+ polish); tight solves"""
    import jax.numpy as jnp
    import n2d3_core as NK
    import n2d3_names as NM
    import v2_ops3d as O
    from v2_guard import scheme_guarded
    t0 = time.time()
    nu = float(pc["nu"])
    p = sch.p
    log_ = {}
    with scheme_guarded(sch, dict(solve_tol=O.TIGHT, warm_start="off")):
        G1, J = sch.onestep_full_ops(jnp.asarray(pc["u0"]), pc["t0"], pc["h"])

        def d(u):
            return -1.0 * G1(u)

        def norm(a):
            return float(p.norm(a))

        def cont(u):
            return NK.psi_continue(d, u, nu, norm, tol=float(NM.PICARD_TOL), cap=int(NM.PICARD_CAP))

        def newton(u):
            info = dict(converged=False, its=0)
            for it in range(21):
                g = G1(u)
                r = norm(g) / nu
                info.update(res=r, its=it)
                if not math.isfinite(r):
                    info["status"] = "nonfinite"
                    return None, info
                if r <= float(NM.NEWTON_TOL):
                    info["status"] = "converged"
                    return u, info
                uu = u
                x, gi = sch.gmres(lambda v: J(uu, v), -1.0 * g, 1e-10)
                lam, okd = 1.0, False
                for _ in range(12):
                    ut = u + lam * x
                    try:
                        rt = norm(G1(ut)) / nu
                    except Exception:                    # noqa: BLE001
                        rt = float("inf")
                    if math.isfinite(rt) and rt < r:
                        u, okd = ut, True
                        break
                    lam *= 0.5
                if not okd:
                    info["status"] = "no_descent"
                    return None, info
            info["status"] = "maxit"
            return None, info

        def safe(fn, u):
            try:
                return fn(u)
            except Exception as ex:                      # noqa: BLE001
                return None, dict(status="raised %s: %s" % (type(ex).__name__, str(ex)[:200]))
        u0 = jnp.asarray(pc["start"])
        for m in ("picard", "newton"):                   # F4: plain first for every record kind
            u, i = safe(cont if m == "picard" else newton, u0)
            log_[m] = {k: v for k, v in (i or {}).items() if k not in ("series", "_best_u")}
            if u is None:
                continue
            rule = "picard_" + str(i.get("status"))
            nres = None
            if m == "newton":
                nres = i.get("res")
                up, ip = safe(cont, u)
                log_["polish"] = {k: v for k, v in (ip or {}).items() if k not in ("series", "_best_u")}
                if up is not None and str(ip.get("status")) == "converged":
                    u, rule = up, "newton_1e-11+polish_1e-12"
                else:
                    rule = "newton_1e-11_root"
            res = norm(d(u))
            if not math.isfinite(res):
                continue
            dt_ = {k: _host(d(jnp.asarray(v["u"]))) for k, v in pc["keep"].items()}
            r0 = None
            if pc["ok"]:
                r0 = norm(d(u0)) / nu
            return _host(u), dict(method=m, rule=rule, res=res, res_over_nu=res / nu, newton_res=nres, log=log_,
                                  d_tight=dt_, f5_res_start_over_nu=r0, wall_s=time.time() - t0)
    return None, dict(method=None, rule=None, res=None, res_over_nu=None, log=log_, wall_s=time.time() - t0)


def pieces_stage(PR, a, sel_rows, census_d):
    """labels + files + index part of the recorded pieces of this task"""
    import numpy as np
    import bn_select as BS
    import v2_stageb as SB
    data, case, rung = a.data, a.case, int(a.rung)
    stat = dict(case=case, rung=rung, record_path_version=VERSION, want_steps=sorted(PR.want), rec_err=PR.err,
                pieces=sum(len(v) for v in PR.caps.values()), pieces_with_picks=0, records=0, no_label=[], f5_steps=[])
    rows = []
    sch = PR.sch
    if sch is not None and PR.caps:
        os.makedirs(os.path.join(data, "steps"), exist_ok=True)
        os.makedirs(os.path.join(data, "recs"), exist_ok=True)
    dt = None
    for n in sorted(PR.caps):
        sr = sel_rows.get(n, {})
        for pc in PR.caps[n]:
            if not pc["keep"]:
                continue
            stat["pieces_with_picks"] += 1
            us, ui = piece_label(sch, pc)
            lrec = dict(kind="piece", case=case, rung=rung, n=n, j=pc["j"], order="plain_first", method=ui.get("method"),
                        rule=ui.get("rule"), res_over_nu=ui.get("res_over_nu"))
            if us is None:
                stat["no_label"].append(dict(n=n, j=pc["j"], log=ui.get("log")))
                log(lrec)
                continue
            lrec["ustar_sha256"] = sha_arr(us)
            if pc["ok"]:
                same = bool(np.array_equal(us, pc["start"]))
                r0 = ui.get("f5_res_start_over_nu")
                lrec.update(f5_same=same, f5_res_start_over_nu=r0, f5=bool(same or (r0 is not None and r0 <= F5_TOL)))
                if lrec["f5"]:
                    stat["f5_steps"].append([n, pc["j"]])
            log(lrec)
            if dt is None:
                dt = float(census_d.get("dt") or "nan")
            name = "%s_N%04d_s%05d_p%d" % (case, rung, n, pc["j"])
            sf = os.path.join(data, "steps", name + ".npz")
            np.savez(sf, S_u=pc["u0"], uP=pc["uP"] if pc["uP"] is not None else np.zeros(0), ustar=us,
                     w=pc["w"] if pc["w"] is not None else np.ones(1), h=np.float64(pc["h"]), dt=np.float64(dt),
                     nu=np.float64(pc["nu"]), e_ref=np.float64(np.nan), t0=np.float64(pc["t0"]),
                     depth=np.float64(pc["depth"]))
            for k in sorted(pc["keep"]):
                kp = pc["keep"][k]
                dtk = ui["d_tight"][k]
                arr = dict(u=kp["u"], d_dep=kp["d"], d_tight=dtk, d_prev=kp["d_prev"], D_prev=kp["d_prev"])
                rf = os.path.join(data, "recs", "%s_k%02d.npz" % (name, k))
                np.savez(rf, **{x: y for x, y in arr.items() if y is not None})
                c7 = float(np.linalg.norm(dtk - kp["d"]) / max(np.linalg.norm(kp["d"]), 1e-300))
                rows.append(dict(rid="%s|%d|%d|p%d|%d|netoff|0" % (case, rung, n, pc["j"], k), case=case,
                                 kappa0=sr.get("kappa0", ""), flow=sr.get("flow", ""), rung=rung, dt=dt, n=n,
                                 level="piece", k=k, source="net-off", round=0, split=sr.get("split", ""),
                                 twin_class=sr.get("class", ""), class_index_k=sr.get("class", ""),
                                 q_phi=kp["q"], q_D=kp["q"], q_d=kp["q"], d_over_floor=kp["dof"], D_over_floor=kp["dof"],
                                 Dprev_over_floor="", net_prev=0, solve_tol="tight",
                                 ustar_residual_over_nu=ui["res_over_nu"], ustar_method=ui["method"],
                                 label_rule=ui["rule"], fallback_last3="",
                                 seed=BS.sub_seed(int(a.seed), PIECE_SEED_TAG, case, rung, n, pc["j"]),
                                 sha256=SB._sha_arrays(**arr), c7_rel=c7, census_d_over_floor="",
                                 step_file=os.path.relpath(sf, data), rec_file=os.path.relpath(rf, data), net_sha256="",
                                 nonconverged=0, piece_id="p%d" % pc["j"], piece_depth=pc["depth"], piece_h=pc["h"],
                                 piece_outcome="accepted" if pc["ok"] else "rejected",
                                 attempt="accepted" if pc["ok"] else "rejected", pick=kp["why"], floor=pc["floor"],
                                 label_res=ui["res"], d_norm=kp["nd"], nu=pc["nu"], record_path_version=VERSION,
                                 label_order="plain_first"))
                stat["records"] += 1
    part = os.path.join(data, "index_parts_piece", "%s_N%04d.csv" % (case, rung))
    os.makedirs(os.path.dirname(part), exist_ok=True)
    cols = tuple(SB.INDEX_COLS) + tuple(c for c in PIECE_COLS_EXTRA if c not in SB.INDEX_COLS)
    with open(part, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    stat["part"] = part
    return stat


# ------------------------------------------------------------------------------------------------ main
def gen_args(rest):
    ap = argparse.ArgumentParser()
    for k in ("--config", "--sel", "--case", "--data", "--out", "--census", "--net", "--arm"):
        ap.add_argument(k)
    ap.add_argument("--rung", type=int)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--cn", type=float, default=None)
    ap.add_argument("cmd")
    return ap.parse_args(rest)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--law", default="orig")
    ap.add_argument("--coef", type=float, default=0.0)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--no-pieces", action="store_true", help="kept for old command lines (pieces are off by default)")
    ap.add_argument("--pieces", action="store_true", help="F1 piece recorder ON (cancelled by spec v2; never passed)")
    ap.add_argument("--stage1", action="store_true", help="identity gates only: the stage-1 label route (no F4 wrapper)")
    a = ap.parse_args(argv[:i])
    rest = argv[i + 1:]
    g = gen_args(rest)
    if g.cmd != "gen" or g.net:
        raise SystemExit("s2_gen: only the out-of-loop gen (no --net)")
    LOG["dir"] = a.log_dir
    import sp_tg_law as LW
    LW.wire(a.law, a.coef, a.dim)                         # before any operator exists (sp_tg_run's order)
    import bn_lock_run  # noqa: F401  (its sys.path set-up: integrators of this tree first)
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    cfg = json.load(open(g.config))
    import v2_stageb as SB
    import v2_unroll as U
    if not a.stage1:
        wrap_ustar(SB, U)
    sel = {int(s["n"]): s for s in SB.read_csv(os.path.join(g.sel, "selected_steps.csv"))
           if s["case"] == g.case and int(s["rung"]) == int(g.rung)}
    want_p = sorted(n for n, s in sel.items() if s["class"] in SB.REJECT_CLASSES)
    PR = None
    if a.pieces and not a.no_pieces and want_p:
        PR = PieceRec(want_p, cfg["gate"], float(cfg["stage_c"]["min_d_over_floor"]), int(cfg["stage_b"]["seed"]),
                      g.case, g.rung)
        PR.install(K)
    rc = SB.main(rest)
    if PR is None:
        st = dict(case=g.case, rung=int(g.rung), record_path_version=VERSION, want_steps=[], pieces=0, records=0,
                  why=("spec v2 section 5: no piece records (recorder off)" if not a.pieces else
                       ("--no-pieces" if a.no_pieces else "no selected L / E step")))
    else:
        cen = next((r for r in SB.read_csv(g.census) if r["case"] == g.case and int(r["rung"]) == int(g.rung)), {})
        try:
            st = pieces_stage(PR, argparse.Namespace(data=g.data, case=g.case, rung=g.rung,
                                                     seed=int(cfg["stage_b"]["seed"])), sel, cen)
        except Exception as ex:                          # noqa: BLE001
            import traceback
            st = dict(case=g.case, rung=int(g.rung), raised="%s: %s" % (type(ex).__name__, str(ex)[:500]),
                      traceback=traceback.format_exc()[-3000:])
            rc = rc or 9
    st["gen_rc"] = rc
    st["label_route"] = "stage1 (L / E Newton first)" if a.stage1 else "plain first (F4)"
    os.makedirs(os.path.join(g.data, "gen_stat_piece"), exist_ok=True)
    with open(os.path.join(g.data, "gen_stat_piece", "%s_N%04d.json" % (g.case, int(g.rung))), "w") as fh:
        json.dump(st, fh, indent=1, default=str)
    return rc


if __name__ == "__main__":
    sys.exit(main())
