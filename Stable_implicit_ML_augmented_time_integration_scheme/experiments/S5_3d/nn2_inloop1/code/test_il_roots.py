"""test_il_roots.py -- laptop test of stage 2 (il_roots.py) on the toy.  numpy only, no jax.
    python -B experiments/S5_3d/nn2_inloop1/code/test_il_roots.py [--stage1 <B's toy job dir>]
Stage-1 input: B's toy output when --stage1 is given (or env IL_TEST_STAGE1), else a SYNTHETIC stage-1 job written here
in B's layout (contract scratchpad inloop1/D/STAGE1_LAYOUT_PROPOSAL.txt + B's deviations of 12 Nov): the production
rhem3.RHEM3 on test_nzm_entries' (5,4,4,4) toy with field weights w (|a|^2 = sum (w a)^2, as Prob3D), a stub v2.1 net
c = -0.2 d + offset, projected (per-field mean removed), in full steps and pieces; one file per full attempt (every
pass iterate it_u) and per piece with >= 1 net call.
Checks
 (1) roots: every written solve's u* is a fixed point of ITS map, re-evaluated independently (a fresh no-net scheme):
     |Psi(u*) - u*| / nu <= 1e-11 for Picard roots; the root route follows n2d3_core.solve_target;
 (2) leftovers: every record's per-field e_k, plain leftover (u* - u_k - d_tight), applied leftover (u* - u_k - d_k -
     c_k) and update equal a hand numpy evaluation sqrt(sum_cells (w (.))^2) from the stage-1 arrays and solve.npz;
     the per-field values square-sum to the total; the plain leftover = sd x y_fd_tight (float32 column);
 (3) drops: the toy's full-step Newton needs jax -> a diverged full attempt has no root on the laptop and its records
     are dropped and counted; an injected rootless piece and an injected corrupt solve file (raises) are counted too;
     per cell: stage-1 records = written + dropped; drops.jsonl lines = dropped; stage2/DONE.json written last and only
     when every solve is accounted for (rc 4 before);
 (4) format: every record is n2d3's (record_arrays + record_scalars keys; format n2v2-record-4, phase 'in', split
     *_loop, net sha) and loads in the trainer's lister (il_train.list_dir_records + eligible, when il_train.py is in
     this tree or IL_TRAIN_DIR names its folder; else n2v2_train.usable_reason);
 (5) work split: 2 workers cover every solve once; est_bound at the root is finite for full solves."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
SI = os.path.dirname(os.path.dirname(S5))
_MAIN = os.path.join("C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure",
                     "Stable_implicit_ML_augmented_time_integration_scheme")
os.environ.setdefault("S5_EXPERIMENTS", os.path.join(_MAIN, "experiments"))
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", os.environ["S5_EXPERIMENTS"])
for _d in (os.path.join(S5, "beat_ark3_night", "code"), os.path.join(S5, "nn2_lock2", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import il_roots as IR  # noqa: E402  (sets the tree first + n2d3 paths)
import numpy as np  # noqa: E402
import n2d3_core as K  # noqa: E402
import test_bn as TB  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402

OK = []
SHA = "ab" * 32
WF = np.array([1.0, 0.5, 2.0, 0.25, 3.0]).reshape(5, 1, 1, 1)     # field weights of the toy's solver norm (synthetic)
WF_B = np.ones((5, 1, 1, 1))                                     # B's toy: test_nzm_entries.Prob5, unweighted norm


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


# ------------------------------------------------------------------------------------------------ toy (test_nzm_entries')
class _L5:
    def __init__(self, L, shape):
        self._L, self.shape, self.dS = L, shape, L.dS

    def apply(self, v):
        return self._L.apply(v.reshape(-1)).reshape(self.shape)

    def solve(self, g, v, dt, cycles=None):
        w, n = self._L.solve(g, v.reshape(-1), dt, cycles)
        return w.reshape(self.shape), n

    def solve_x0(self, g, v, dt, x0=None):
        w, n = self._L.solve_x0(g, v.reshape(-1), dt, None if x0 is None else x0.reshape(-1))
        return w.reshape(self.shape), n

    def solve_tx(self, g, v, dt, tol, x0=None, warm=False):
        w, n = self._L.solve_tx(g, v.reshape(-1), dt, tol, None if x0 is None else x0.reshape(-1), warm)
        return w.reshape(self.shape), n

    def solve_pair(self, g1, g2, v, dt, tol, x0r=None, x0c=None):
        a, b, r = self._L.solve_pair(g1, g2, v.reshape(-1), dt, tol)
        return a.reshape(self.shape), b.reshape(self.shape), r


class Prob5W(TB.ToyProb):
    """(5,4,4,4) toy with the production norm form |a|^2 = sum (w a)^2, w per field (Prob3D's _dot)"""
    SHAPE = (5, 4, 4, 4)

    def __init__(self, w=None):
        TB.ToyProb.__init__(self, n=320, kappa=0.002)
        self.w = WF if w is None else w

    def f(self, u, t):
        return TB.ToyProb.f(self, u.reshape(-1), t).reshape(u.shape)

    def jvp(self, u, v, t=None):
        return TB.ToyProb.jvp(self, u.reshape(-1), v.reshape(-1), t).reshape(u.shape)

    def hvp(self, u, v, w, t=None):
        return TB.ToyProb.hvp(self, u.reshape(-1), v.reshape(-1), w.reshape(-1), t).reshape(u.shape)

    def dot(self, a, b):
        return float(np.sum((self.w * self.w) * np.real(a) * np.real(b)))

    def Lmake(self, u):
        return _L5(TB.ToyProb.Lmake(self, u.reshape(-1)), u.shape)


class StubNet:
    def __init__(self):
        self.meta = {"features_version": R3.G7_FEATURES_VERSION, "macs_per_point": 0,
                     "target_norm": {"rule": "dmax", "sigma": [1.0]}}


def opts():
    return dict(R3.RULES_G7, preset="g10p", warm_start="off", fallback_schedule="halves")


def net_scheme(prob):
    sch = R3.RHEM3(prob, pass_net=StubNet(), **dict(opts(), substep_net="on", v3_net_stop_reads="D"))

    def corr(d, d_prev, u, un, h, q_in):                      # stub net + the zero-mean projection (per-field mean)
        c = -0.2 * d + 0.01 * np.arange(1.0, 6.0).reshape(5, 1, 1, 1)
        return c - c.reshape(5, -1).mean(1).reshape(5, 1, 1, 1)
    sch._nn2_corr = corr
    return sch


def toy_featurize(dup, dup_prev, u, un, kappa, gamma, h, dx, q):
    AX = tuple(range(1, u.ndim))
    sd = np.maximum(np.max(np.abs(dup), axis=AX), 1e-300)
    su = np.maximum(np.max(np.abs(u - un), axis=AX), 1e-300)
    b = (-1,) + (1,) * (u.ndim - 1)
    x = np.concatenate([dup / sd.reshape(b), dup_prev / sd.reshape(b), (u - un) / su.reshape(b)] + [u * 0.0] * 4)[:19]
    return x, np.array([math.log10(h), 0.0, 0.0, math.log10(max(q, 1e-3))]), max(q, 1e-3) * sd, sd, su


def no_newton_full(ts, ctx, key):
    if ctx.get("kind") == "three":
        return None, dict(converged=False, status="laptop test: no full-step Newton (jax)")
    return K.newton_exact(ts, ctx, key)


FD_NEWTON_TOL = 1e-10


def fd_newton_full(ts, ctx, key):
    """TEST ONLY (the full-step newton_exact needs jax): Newton-Krylov on G(u) = Psi(u) - u of the full step's own map
    (finite-difference directional derivatives, scipy GMRES), from ctx['u_pred']; converged when |G| <= FD_NEWTON_TOL
    (1 + |u|) = 1e-10 (1 + |u|): the FD Jacobian floors the residual at ~1.5e-11 on this toy, just above n2d3's
    NEWTON_TOL 1e-11 (measured, 12 Nov); at most 12 Newton steps.  Pieces: the production newton_exact (numpy)."""
    if ctx.get("kind") != "three":
        return K.newton_exact(ts, ctx, key)
    from scipy.sparse.linalg import LinearOperator, gmres
    S = {k: ctx[k] for k in K.HIST_KEYS}
    sh = np.shape(ctx["u_pred"])
    G = lambda u: np.asarray(ts.phi_increment(S, ctx["h"], u)[0], dtype=np.float64)
    u = np.array(ctx["u_pred"], dtype=np.float64)
    res = None
    for it in range(12):
        g = G(u)
        res = ts.p.norm(g) / (1.0 + ts.p.norm(u))
        if not math.isfinite(res):
            break
        if res <= FD_NEWTON_TOL:
            return u, dict(converged=True, res=res, iters=it, tol=FD_NEWTON_TOL, status="laptop FD Newton-Krylov")
        un = float(np.linalg.norm(u))

        def mv(v, u=u, g=g, un=un):
            v = np.asarray(v).reshape(sh)
            nv = float(np.linalg.norm(v))
            if nv == 0.0:
                return np.zeros(v.size)
            e = 1e-7 * max(1.0, un) / nv
            return ((G(u + e * v) - g) / e).reshape(-1)
        A = LinearOperator((u.size, u.size), matvec=mv, dtype=np.float64)
        x, _info = gmres(A, -g.reshape(-1), rtol=1e-10, atol=0.0, restart=60, maxiter=2)
        u = u + x.reshape(sh)
    return None, dict(converged=False, res=res, status="laptop FD Newton-Krylov: no convergence in 12 steps")


class ToyBackend:
    """il_roots.Backend's surface on the toy"""

    def __init__(self, prob):
        self.prob, self.R3 = prob, R3
        self.host = lambda a: np.array(a, dtype=np.float64)
        self.dev = np.asarray
        self.featurize = toy_featurize
        self.newton_fn = fd_newton_full
        self.kappa_fn = None

    def tsch(self, meta):
        return R3.RHEM3(self.prob, **dict(opts(), substep_net="off"))

    def cfl_fn(self, meta):
        return None

    def gamma(self, meta):
        return None

    def dx(self, meta):
        return None

    def t0_h(self, meta):
        return 0.0, float(meta.get("h_rk3") or 1.0)            # the toy: t0 0; h_rk3 = the stage-1 label

    def peak(self):
        return None


# ------------------------------------------------------------------------------------------------ synthetic stage 1
class Rec1:
    """a stage-1 writer in B's layout (TEST ONLY; B's il_rec is the production writer)"""

    def __init__(self, run_dir, run, flow, N, step, dt, t_step, third):
        self.d, self.run, self.flow, self.N = run_dir, run, flow, N
        self.step, self.dt, self.t_step, self.third = step, dt, t_step, third
        self.S, self.cur, self.n_piece, self.files = None, None, 0, []

    def __call__(self, ev):
        e = ev.get("ev")
        if e == "begin":
            if ev["kind"] == "full":
                att, pidx = "main", 0
            else:
                self.n_piece += 1
                att, pidx = "piece", self.n_piece
            self.cur = dict(kind=ev["kind"], attempt=att, piece_idx=pidx, h=float(ev["h"]), nu=float(ev["nu"]),
                            t0=ev.get("t0"), t1=ev.get("t1"), depth=ev.get("depth"), u0=np.array(ev["u0"]),
                            uP=np.array(ev.get("uP", ev["u0"])), passes=[], it_u=[], recs=[], last=None)
            return
        s = self.cur
        if s is None:
            return
        if e == "pass":
            k = int(ev["k"])
            s["passes"].append(dict(k=k, q=ev.get("q"), nd=float(ev["nd"]), nu=float(ev["nu"]), nd_d=ev.get("nd_d"),
                                    nD=ev.get("nD"), q_gate=ev.get("q_gate"), q_D=ev.get("q_D"), rho=ev.get("q_D"),
                                    net_on=ev.get("net_on"), test=ev.get("test"), act=ev.get("act")))
            s["it_u"].append(np.array(ev["u"]))
            if ev.get("net_on") and ev.get("c") is not None:
                r = dict(k=k, nd=float(ev["nd"]), nu=float(ev["nu"]), q=float(ev["q"]), test=ev.get("test"),
                         act=ev.get("act"), q_phi=ev.get("q_gate"), rho=ev.get("q_D"),
                         pass_label=IR.pass_label(k), **{kk: ev.get(kk) for kk in K.NET_EVENT_KEYS})
                s["recs"].append((r, np.array(ev["u"]), np.array(ev["d"]), np.array(s.get("dprev") if
                                  s.get("dprev") is not None else np.zeros_like(ev["d"])), np.array(ev["c"])))
            s["dprev"] = np.array(ev["d"])
            s["last"] = np.array(ev["u"]) + np.array(ev["D"])
            return
        if e == "end":
            s["ok"], s["reason"] = bool(ev.get("ok")), str(ev.get("reason"))
            s["uacc"] = None if ev.get("u") is None else np.array(ev["u"])
            self.write(s)
            self.cur = None

    def write(self, s):
        if s["kind"] == "piece" and not s["recs"]:
            return
        fn = "s%05d_a%s_p%03d.npz" % (self.step, s["attempt"], s["piece_idx"])
        meta = dict(run=self.run, flow=self.flow, N=self.N, M=self.dt / 1.0, h_rk3=1.0, dt=self.dt, step=self.step,
                    t_step=self.t_step, third=self.third, kind=s["kind"], member=s["kind"], attempt=s["attempt"],
                    depth=s["depth"], piece_idx=s["piece_idx"], h=s["h"], t0=s["t0"], t1=s["t1"], nu=s["nu"],
                    h_over_dt=s["h"] / self.dt, end_ok=s["ok"], end_reason=s["reason"], net_sha=SHA,
                    net_path="toy stub", solve_id="%s/%s" % (self.run, fn[:-4]), attempt_ok=s["ok"],
                    passes=s["passes"], recs=[r for r, *_ in s["recs"]], rec_k=[r["k"] for r, *_ in s["recs"]],
                    n_rec=len(s["recs"]), would_fire=None)
        A = dict(uP=s["uP"])
        if s["kind"] == "full":
            for k in IR.S_KEYS:
                A["S_" + k] = np.array(self.S[k])
            meta["S_t"] = float(self.S["t"])
            A["it_u"] = np.stack(s["it_u"])
            if len(s["it_u"]) > 2:
                meta["would_fire"] = dict(k=2, value=None, thr=None)
        else:
            A["u0"] = s["u0"]
        if s["last"] is not None:
            A["u_last"] = s["last"]
        if s["uacc"] is not None:
            A["u_acc"] = s["uacc"]
        if s["recs"]:
            if s["kind"] == "piece":
                A["rec_u"] = np.stack([x[1] for x in s["recs"]])
            A["rec_d"] = np.stack([x[2] for x in s["recs"]])
            A["rec_dprev"] = np.stack([x[3] for x in s["recs"]]).astype(np.float32)
            A["rec_c"] = np.stack([x[4] for x in s["recs"]])
        A["_meta"] = np.array(json.dumps(meta, default=K._jd))
        os.makedirs(self.d, exist_ok=True)
        K.savez_atomic(os.path.join(self.d, fn), **A)
        self.files.append(fn)


def levels(prob, dt):
    u = TB.u0_of(320).reshape(Prob5W.SHAPE)
    lev = [u]
    for _ in range(2):
        v, m = lev[-1], 64
        k = dt / m
        for _ in range(m):
            a1 = prob.f(v, 0)
            a2 = prob.f(v + 0.5 * k * a1, 0)
            a3 = prob.f(v + 0.5 * k * a2, 0)
            a4 = prob.f(v + k * a3, 0)
            v = v + k / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        lev.append(v)
    return lev


def make_stage1(jd, prob):
    """two toy runs (KHr_64 N 80 at dt 0.12: full attempt + pieces; TGVL_64 N 65 at dt 0.05: full attempts), steps 0..1 (B's toy dts)"""
    total = 0
    for flow, N, dt in (("KHr_64", 80, 0.12), ("TGVL_64", 65, 0.05)):
        run = "%s_N%03d" % (flow, N)
        lev = levels(prob, dt)
        for step in (0, 1):
            sch = net_scheme(prob)
            S, _ = sch.exact_history(lev[0], lev[1], lev[2], 0.0, dt)
            if step == 1:                                      # a later step: start one step on (the accepted state)
                S, _ = sch.step(S, dt)
            rec = Rec1(os.path.join(jd, "stage1", "runs", run, "solves"), run, flow, N, step, dt, float(S["t"]),
                       min(2, 3 * step // N))
            rec.S = S
            sch.pass_hook = rec
            try:
                sch.step(S, dt)
            except R3.StepFail:
                pass
            finally:
                sch.pass_hook = None
            total += len(rec.files)
            print("stage 1 synthetic: %s step %d: %s" % (run, step, rec.files), flush=True)
    K.wjson(os.path.join(jd, "stage1", "DONE.json"), dict(runs=["toy"], n_solves=total))
    return total


# ------------------------------------------------------------------------------------------------ hand evaluation
def hand_field(a):
    """sqrt(sum_cells (w a)^2) per field, plain numpy (no FieldOps, no p.norm)"""
    a = np.asarray(a, dtype=np.float64)
    return [float(np.sqrt(np.sum((W_USED[0][f, 0, 0, 0] * a[f]) ** 2))) for f in range(a.shape[0])]


W_USED = [WF]


def close(a, b, rtol):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return bool(np.all(np.abs(a - b) <= rtol * np.maximum(np.abs(b), 1e-300)))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", nargs="*", default=([os.environ["IL_TEST_STAGE1"]] if os.environ.get("IL_TEST_STAGE1")
                                                    else None), help="B's toy job dir(s) (each holding stage1/runs)")
    a = ap.parse_args()
    if a.stage1:                                               # B's toy problem: unweighted (the class's own norm)
        W_USED[0] = WF_B
    prob = Prob5W(W_USED[0])
    be = ToyBackend(prob)
    tmp = tempfile.mkdtemp(prefix="il_roots_")
    try:
        jd = os.path.join(tmp, "job")
        if a.stage1:
            for i, src in enumerate(a.stage1):                 # several toy jobs -> one job, run folders kept apart
                for rd in sorted(glob.glob(os.path.join(src, "stage1", "runs", "*"))):
                    shutil.copytree(rd, os.path.join(jd, "stage1", "runs", "%s_j%d" % (os.path.basename(rd), i)))
            K.wjson(os.path.join(jd, "stage1", "DONE.json"), dict(runs="B toy", sources=a.stage1))
            print("stage 1 = B's toy output %s" % a.stage1)
            for f in IR.solve_files(jd):                       # B's toy runs a dummy net without a sha: label it
                with np.load(f, allow_pickle=False) as z:
                    A = {k: np.array(z[k]) for k in z.files}
                mt = json.loads(str(A["_meta"]))
                if mt.get("net_sha") is None:
                    mt["net_sha"] = SHA
                    A["_meta"] = np.array(json.dumps(mt, default=K._jd))
                    K.savez_atomic(f, **A)
        else:
            n = make_stage1(jd, prob)
            print("stage 1 = synthetic (B's layout): %d solve files" % n)
        files = IR.solve_files(jd)
        check("stage 1: solve files found (%d), incl. full and piece" % len(files),
              len(files) >= 2 and {IR.read_meta(f)["kind"] for f in files} == {"full", "piece"})
        # injected: a rootless piece (start / predictor non-finite) and a corrupt file (bad net sha -> raises)
        pc = [f for f in files if IR.read_meta(f)["kind"] == "piece" and IR.read_meta(f)["n_rec"] > 0][0]
        with np.load(pc, allow_pickle=False) as z:
            A = {k: np.array(z[k]) for k in z.files}
        mt = json.loads(str(A["_meta"]))
        mt.update(end_ok=False, end_reason="rate_gt1")        # diverged -> Newton from a non-finite start: no root
        A["uP"] = A["uP"] * np.nan
        A["rec_u"] = A["rec_u"].copy()
        A["rec_u"][:] = A["rec_u"] * np.nan
        A["_meta"] = np.array(json.dumps(mt, default=K._jd))
        bad1 = pc.replace(".npz", "") + "_x.npz"
        bad1 = os.path.join(os.path.dirname(pc), "s09998_apiece_p001.npz")
        mt.update(step=9998, solve_id="inj/rootless")
        A["_meta"] = np.array(json.dumps(mt, default=K._jd))
        K.savez_atomic(bad1, **A)
        mt2 = dict(mt, net_sha="short", step=9999, solve_id="inj/corrupt")
        A["_meta"] = np.array(json.dumps(mt2, default=K._jd))
        bad2 = os.path.join(os.path.dirname(pc), "s09999_apiece_p001.npz")
        K.savez_atomic(bad2, **A)
        files = IR.solve_files(jd)
        out2 = os.path.join(jd, "stage2")
        # (5) split covers every solve once
        sp, load = IR.work_split(files, 2)
        check("work split: 2 workers cover every solve exactly once (%s)" % [len(x) for x in sp],
              sorted(sum(sp, [])) == sorted(files))
        check("finish before any work: rc 4, no stage2/DONE.json", IR.finish(jd, log=lambda m: None) == 4 and
              not os.path.exists(os.path.join(out2, "DONE.json")))
        # FIX 12 Nov (job 28780482): one flow per worker; a case that cannot be built stops the worker, books nothing
        fw = IR.flow_workers(files, 6)
        flows = sorted({IR.flow_of(f) for f in files})
        check("flow_workers: every flow gets >= 1 worker, total <= max(6, n flows): %s" % fw,
              [f for f, _n in fw] == flows and all(n >= 1 for _f, n in fw) and sum(n for _f, n in fw) <= max(6, len(fw)))

        class BadCase(ToyBackend):
            def case(self, flow):
                raise FileNotFoundError("TEST: the case's state file is missing")
        rc_bad = IR.work(jd, 0, 1, be=BadCase(prob), log=print, flow=flows[0])
        check("a flow whose case cannot be built: worker rc 2, no solve folder, no error file, case_failed_*.json",
              rc_bad == 2 and not os.path.isdir(os.path.join(out2, "records")) and
              not os.path.isdir(os.path.join(out2, "errors")) and
              glob.glob(os.path.join(out2, "log", "case_failed_%s_w0.json" % flows[0])))
        # preflight (standing rule): run() builds every flow's case first; here (no jax) the case build fails -> rc 3
        rc_pf = IR.run(jd, 2, 0, log=print)
        check("run() preflight: a case that cannot be built stops the stage (rc %d) before any solve; nothing booked"
              % rc_pf, rc_pf == 3 and not os.path.isdir(os.path.join(out2, "records")) and
              not os.path.isdir(os.path.join(out2, "errors")) and not os.path.exists(os.path.join(out2, "DONE.json")))
        # IL_ROOTS_WORKERS (Sanaa 12 Nov): the first round's workers per flow as a setting; default unchanged
        dflt = IR.flow_workers(files, 6)
        st = IR.workers_setting({"IL_ROOTS_WORKERS": "KHr_64:4,TGVL_64:2"})
        refused = False
        try:
            IR.workers_setting({"IL_ROOTS_WORKERS": "KHr_64:0"})
        except SystemExit:
            refused = True
        check("IL_ROOTS_WORKERS: parsed %s; unset -> None (default split %s unchanged); applied to listed flows only "
              "(%s); n < 1 refused" % (st, dflt, IR.apply_setting([("KHr_64", 5), ("TGVL_64", 1), ("X", 3)], st)),
              st == {"KHr_64": 4, "TGVL_64": 2} and IR.workers_setting({}) is None and
              IR.apply_setting(dflt, None) == dflt and
              IR.apply_setting([("KHr_64", 5), ("TGVL_64", 1), ("X", 3)], st) == [("KHr_64", 4), ("TGVL_64", 2),
                                                                                    ("X", 3)] and refused)
        rcs = [IR.work(jd, i, 2, be=be, log=print) for i in (0, 1)]
        check("workers: rc 1 (the injected corrupt file raised, recorded): %s" % rcs, max(rcs) == 1 and
              os.path.exists(IR.err_path(out2, bad2)))
        # a restart keeps finished solves: per-solve DONE.json -> skipped (never rerun), under any worker split
        dones = sorted(glob.glob(os.path.join(out2, "records", "*", "*", "DONE.json")))
        mt = {p: os.path.getmtime(p) for p in dones}
        seen = []
        for nw in (1, 3):
            for i in range(nw):
                IR.work(jd, i, nw, be=be, log=lambda m: seen.append(m))
        check("restart: %d finished solves skipped under 1 and 3 workers (DONE.json untouched; only the raising "
              "file retried)" % len(dones), len(dones) > 0 and all(os.path.getmtime(p) == mt[p] for p in dones) and
              not any(": piece (" in m or ": full (" in m for m in seen))
        os.environ["IL_ROOTS_MAX_ERROR_FRAC"] = "0"
        rc5 = IR.finish(jd, log=print)
        check("finish with error fraction above the cap: rc 5, no stage2/DONE.json, FAILED_errors.json", rc5 == 5 and
              not os.path.exists(os.path.join(out2, "DONE.json")) and
              os.path.exists(os.path.join(out2, "FAILED_errors.json")))
        os.environ["IL_ROOTS_MAX_ERROR_FRAC"] = "0.5"
        rc = IR.finish(jd, log=print)
        dn = json.load(open(os.path.join(out2, "DONE.json")))
        check("finish: stage2/DONE.json written, rc %d, %d solve raised (counted); stage-1 %d = written %d + dropped %d"
              % (rc, dn["n_solves_error"], dn["n_stage1_records"], dn["n_records"], dn["n_dropped"]),
              rc == 0 and dn["n_solves_error"] == 1 and dn["n_stage1_records"] == dn["n_records"] + dn["n_dropped"] and dn["n_records"] > 0)
        nd_lines = sum(1 for _ in open(os.path.join(out2, "drops.jsonl")))
        check("drops.jsonl lines (%d) = dropped (%d); per cell stage-1 = written + dropped (%d cells)" % (
            nd_lines, dn["n_dropped"], len(dn["cells"])), nd_lines == dn["n_dropped"] and
              all(c["stage1_records"] == c["records"] + c["dropped"] for c in dn["cells"]) and
              sum(c["dropped"] for c in dn["cells"]) == dn["n_dropped"])
        drops = [json.loads(x) for x in open(os.path.join(out2, "drops.jsonl"))]
        n_inj1 = IR.read_meta(bad1)["n_rec"]
        check("rootless injected piece: its %d records dropped as 'no root' / Newton not converged" % n_inj1,
              sum(1 for x in drops if x["solve"].endswith("s09998_apiece_p001")) == n_inj1 and n_inj1 > 0)
        check("corrupt injected file: its %d records dropped as 'error'" % n_inj1,
              sum(1 for x in drops if x["solve"].endswith("s09999_apiece_p001") and x["reason"].startswith("error"))
              == n_inj1)
        fulls = [f for f in files if IR.read_meta(f)["kind"] == "full"]
        full_dn = [json.load(open(os.path.join(out2, "records", IR.solve_name(f), "DONE.json"))) for f in fulls]
        print("full solves: %s" % [(x["status"], x["target"].get("route"), x["n_records"], x["n_dropped"])
                                   for x in full_dn])
        check("full solves (laptop FD Newton-Krylov for the full map): each has a root (est_bound at the root finite "
              "and > 0, true leftover at every pass from it_u) or all its records dropped and counted; >= 1 root (%d)"
              % sum(1 for x in full_dn if x["ok"]),
              all((x["ok"] and math.isfinite(x["est"]["star"]) and x["est"]["star"] > 0 and len(x["est"]["passes"]) > 0)
                  or (not x["ok"] and x["n_dropped"] == x["n_stage1_records"]) for x in full_dn) and
              any(x["ok"] for x in full_dn))
        wf = [(x["est"].get("would_fire"), x["est"]["passes"]) for x in full_dn if x["est"].get("would_fire")]
        n_wf = sum(1 for f, x in zip(fulls, full_dn) if IR.read_meta(f).get("would_fire") and x["ok"])
        check("would-fire pass: true leftover recorded = the all-pass leftover at that k (%d of %d)" % (len(wf), n_wf),
              len(wf) == n_wf > 0 and all(w["e_k"] is not None and
                                          w["e_k"] == [p for p in ps if p["k"] == w["k"]][0]["e_k"] for w, ps in wf))
        # the all-pass leftovers == hand numpy from it_u and the root
        bad_ap = []
        for f, x in zip(fulls, full_dn):
            if not x["ok"]:
                continue
            us_ = np.load(os.path.join(out2, "records", IR.solve_name(f), "solve.npz"))["ustar"]
            itu = np.load(f)["it_u"]
            for p in x["est"]["passes"]:
                if not close(p["e_k_field"], hand_field(us_ - itu[p["k"]]), 1e-12):
                    bad_ap.append((IR.solve_name(f), p["k"]))
        check("all-pass true leftovers (full attempts) == hand numpy per field %s" % bad_ap[:2], not bad_ap)
        # (1) roots + (2) leftovers, per written record
        n_rec, bad_root, bad_left, bad_fmt, routes = 0, [], [], [], {}
        ts = be.tsch(None)
        ts_x = be.tsch(None)                                   # the exact-J.f map, switched as newton_exact does (the
        ts_x._fcache, ts_x.o["jf"] = None, K.NM.NEWTON_JF       # preset g10p overrides a jf= constructor option)
        for f in files:
            sd_ = os.path.join(out2, "records", IR.solve_name(f))
            if not os.path.exists(os.path.join(sd_, "DONE.json")):
                continue
            dj = json.load(open(os.path.join(sd_, "DONE.json")))
            if not dj["ok"]:
                continue
            s, S, meta = IR.load_solve(f)
            us = np.load(os.path.join(sd_, "solve.npz"))["ustar"]
            routes[dj["target"]["route"]] = routes.get(dj["target"]["route"], 0) + 1
            fn = K._step_fn(ts, s, S, np.asarray)               # an independent no-net scheme
            r = dj["target"]["route"]
            # the equation the label is a root of: Picard / polished = the scheme's FD-J.f map Psi; a piece's Newton
            # root = the one-step equation G1 (rhem3.onestep_full_ops, exact J.f: newton_exact's), its own residual
            # rule |G1(u)| <= NEWTON_TOL (1 + |u|) (the label rule of 10 Nov keeps that root)
            if s["kind"] == "piece" and r.endswith("newton_root"):
                G1, _J = ts_x.onestep_full_ops(np.asarray(s["_u0"]), float(s["t0"]), float(s["h"]))
                res = prob.norm(G1(us)) / s["nu"]
            else:
                res = prob.norm(fn(us)) / s["nu"]
            lim = 1e-11 if (r == "picard_psi" or r.endswith("fd_polish")) else                 (K.NM.NEWTON_TOL if s["kind"] == "piece" else FD_NEWTON_TOL) * (1.0 + prob.norm(us)) / s["nu"]
            if not res <= lim:
                bad_root.append((IR.solve_name(f), r, res, lim))
            for j, rn in enumerate(dj["records"]):
                with np.load(os.path.join(sd_, rn), allow_pickle=False) as z:
                    sc = json.loads(str(z["_scalars"]))
                    y, sdv, dk, ck = (np.array(z["y_fd_tight"], dtype=np.float64), np.array(z["sd"]),
                                      np.array(z["d_k"]), np.array(z["c_k"]))
                    keys = set(z.files)
                i = [r for r in s["keep"] if r["k"] == sc["k"]][0]
                uk, d, c = i["u"], i["d"], i["c"]
                dt_ = fn(uk)
                hand = dict(left_e_k_field=hand_field(us - uk), left_plain_field=hand_field(us - uk - dt_),
                            left_applied_field=hand_field(us - uk - d - c), upd_tight_field=hand_field(dt_))
                for kk, v in hand.items():
                    if not close(sc[kk], v, 1e-12):
                        bad_left.append((rn, kk, sc[kk], v))
                for kk in ("left_e_k", "left_plain", "left_applied", "upd_tight"):
                    if not close(sc[kk], math.sqrt(sum(x * x for x in sc[kk + "_field"])), 1e-12):
                        bad_left.append((rn, kk, "field square-sum"))
                if not close(hand_field(y * sdv.reshape(-1, 1, 1, 1)), hand["left_plain_field"], 1e-5):
                    bad_left.append((rn, "sd x y_fd_tight vs plain leftover"))
                if not close(dk, d.astype(np.float32), 0) or not close(ck, c.astype(np.float32), 0):
                    bad_left.append((rn, "d_k / c_k arrays"))
                want = {"x19", "raw4", "raw4_clean", "s", "sd", "su", "y_fd_tight", "y_fd", "d_k", "c_k", "_scalars"}
                if (keys != want or sc["format"] != "n2v2-record-4" or sc["phase"] != "in" or
                        not str(sc["split"]).endswith("_loop") or sc["net_weights_sha256"] != SHA or
                        sc["q_clean"] != sc["q_phi"] or sc["step"] != meta["step"] or sc["case"] != meta["flow"]):
                    bad_fmt.append((rn, sorted(keys ^ want), sc["format"], sc["phase"], sc["split"]))
                n_rec += 1
        check("roots: every root is a fixed point of its own map, re-evaluated on a fresh no-net scheme (Picard / "
              "polished: |Psi(u*)-u*|/nu <= 1e-11 in the FD-J.f map; piece Newton root: |G1(u*)| <= NEWTON_TOL (1 + |u*|) for its "
              "one-step equation G1 (exact J.f); full: the laptop FD tol 1e-10); "
              "routes %s %s" % (routes, bad_root[:2]), not bad_root and n_rec > 0)
        check("leftovers: %d records, per field (e_k, plain, applied, update) == hand numpy sqrt(sum (w a)^2) to 1e-12; "
              "fields square-sum to the total; sd x y_fd_tight == plain leftover (float32) %s" % (n_rec, bad_left[:2]),
              not bad_left)
        check("format: n2d3 record arrays + scalars, phase 'in', split *_loop, net sha, q_clean = q_phi %s" % bad_fmt[:2],
              not bad_fmt)
        # (4) the trainer's loader
        itd = os.environ.get("IL_TRAIN_DIR") or HERE
        if os.path.exists(os.path.join(itd, "il_train.py")):
            sys.path.insert(0, itd)
            import il_train as IT
            got = IT.list_dir_records(os.path.join(out2, "records"))
            el = [IT.eligible(sc, "y_fd_tight", "none") for _f, sc in got]
            check("trainer loader il_train.list_dir_records (%s): %d records listed (= written %d), eligible %d %s" % (
                itd, len(got), dn["n_records"], sum(1 for o, _ in el if o), [w for o, w in el if not o][:2]),
                  len(got) == dn["n_records"] and all(o for o, _ in el))
        else:
            import n2v2_train as TR
            fs = sorted(glob.glob(os.path.join(out2, "records", "*", "*", "r_*.npz")))
            bad = [TR.usable_reason(K.read_scalars(p), "y_fd_tight") for p in fs]
            check("trainer loader (il_train.py not in this tree): n2v2_train.usable_reason on %d records: %s" % (
                len(fs), [b for b in bad if b][:2]), len(fs) == dn["n_records"] and not any(bad))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    nf = sum(1 for _n, c in OK if not c)
    print("\n%d / %d checks passed" % (len(OK) - nf, len(OK)))
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
