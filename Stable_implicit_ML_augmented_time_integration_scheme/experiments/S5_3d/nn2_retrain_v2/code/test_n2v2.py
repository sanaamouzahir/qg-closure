"""test_n2v2.py -- laptop toys for NN2 training v2 (ONE python process + two short subprocesses, numpy only, no jax, no
sims).  A numpy stand-in scheme (StubScheme: the same method names rhem3 offers the data lane -- _onestep_ops, phi_increment,
fixed_point_full_nk, onestep_full_nk, gmres, p.norm, o['jf'] / _fcache) drives the REAL recorder, targets, record writer,
loader, memmap builder and EV function.  Checks: the C1 draw (gate, kmax, placeholder, drop rule, reservoir caps, measured
share, per-window quotas, one window per macro step), the C2 target roots (the frozen-L FD root IS the fixed point of the
map the passes iterate; it differs from the L-at-root root and from the exact-J.f root; the drop rule), the C6 splits
(disjoint, held-out rungs, a step's records together), C7 (EV0 / EVm against direct formulas and against v1's
1 - val / zero), the C3 parameter count, the restart paths that need no jax (target cache, memmap kill + rebuild), and
that the old entry points are bit-identical (models: every old arch, the torch-init table, dil2t init; v1's test suite).
    S5_EXPERIMENTS=<main tree>/experiments python -B test_n2v2.py"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="n2v2_test_")
for k in ("N2SF_OUT", "N2SF_POOL", "N2SF_SRC_OUT", "N2SF_SRC_WORK", "N2SF_PRICE_ROOT"):
    os.environ[k] = os.path.join(TMP, k.lower())
for k in ("N2SF_DRY", "N2V2_PER_WINDOW", "N2V2_KILL_AFTER_TARGETS", "N2V2_KILL_IN_MEMMAP", "N2V2_MODEL_TAG"):
    os.environ.pop(k, None)
import numpy as np  # noqa: E402
import n2v2_names as NM  # noqa: E402
import n2v2_data as V  # noqa: E402
import n2v2_train as TR  # noqa: E402
from ml3d.g7 import data as D  # noqa: E402
from ml3d.g7 import features as Fe  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


# ================================================================================================ a numpy stand-in scheme
SH = (5, 3, 3, 3)
GAMMA = 1.4
DX = (0.5, 0.5, 0.5)


class P:
    xp = np

    @staticmethod
    def norm(a):
        return float(np.sqrt(np.sum(np.square(np.asarray(a, dtype=np.float64)))))


class StubScheme:
    """f(u) = -K (u - ubar) + 0.3 sin(u - ubar) elementwise; L(u) = 0.3 x the diagonal Jacobian of f at u (a W-form L);
    one-step map Phi_L(u) = (I - h L)^-1 (u0 + h (f(u) - L u) + 0.5 h^2 (Jf(u) - L f(u)))  [an L-dependent fixed point];
    J.f by FD (o['jf'] 'fd', eps = sqrt(eps_mach) (1 + |u|) / |v|) or exact (_fcache None).  Three-step: the same map
    with u0 -> S['u'] and L formed at the iterate (as the g7 passes)."""

    def __init__(self, jf="fd"):
        self.p = P()
        self.o = {"jf": jf}
        self._fcache = [] if jf == "fd" else None
        self.gmres_max = 50
        self.ubar = np.zeros(SH)
        self.ubar[0], self.ubar[4] = 1.0, 2.5
        self.K = 3.0
        self.L = None

    def f(self, u, t=0.0):
        return -self.K * (u - self.ubar) + 0.3 * np.sin(u - self.ubar)

    def jdiag(self, u):
        return -self.K + 0.3 * np.cos(u - self.ubar)

    def jvp(self, u, v, t=0.0):
        if self._fcache is None:
            return self.jdiag(u) * v
        nv = self.p.norm(v)
        if nv == 0.0:
            return 0.0 * v
        eps = math.sqrt(2.220446049250313e-16) * (1.0 + self.p.norm(u)) / nv
        return (self.f(u + eps * v) - self.f(u)) / eps

    def _phi(self, u0, h, u):
        fu = self.f(u)
        Jf = self.jvp(u, fu)
        return (u0 + h * (fu - self.L * u) + 0.5 * h * h * (Jf - self.L * fu)) / (1.0 - h * self.L)

    def _onestep_ops(self, u0, t0, h):
        def setup(Lu):
            self.L = 0.3 * self.jdiag(Lu)               # a crude W-form L: the passes contract at q ~ 0.3-0.4

        def G(u):
            return u - self._phi(u0, h, u)
        return setup, G, (lambda which=None: u0 + h * self.f(u0))

    def onestep_full_nk(self, u0, t0, h, u_start, tol=1e-12, maxit=12, rtol=1e-8):
        setup, G, _ = self._onestep_ops(u0, t0, h)

        def G1(u):
            setup(u)
            return G(u)
        return _nk(self, G1, u_start, tol, maxit)

    def phi_increment(self, S, h, u):
        setup, G, _ = self._onestep_ops(S["u"], S["t"], h)
        setup(u)
        return -1.0 * G(u), self.f(u), None

    def fixed_point_full_nk(self, S, h, u_start, tol=1e-12, maxit=12, rtol=1e-8):
        return self.onestep_full_nk(S["u"], S["t"], h, u_start, tol, maxit)

    def gmres(self, A, b, rtol):
        n = b.size
        M = np.zeros((n, n))
        for i in range(n):
            e = np.zeros(n)
            e[i] = 1.0
            M[:, i] = np.asarray(A(e.reshape(b.shape))).ravel()
        x = np.linalg.solve(M, np.asarray(b).ravel()).reshape(b.shape)
        return x, {"its": n, "rel": 0.0, "status": "ok"}


def _nk(sch, G1, u, tol, maxit):
    info = {"converged": False, "its": 0}
    for it in range(maxit + 1):
        g = G1(u)
        nd, nu = sch.p.norm(g), 1.0 + sch.p.norm(u)
        info["res"] = nd / nu
        if nd <= tol * nu:
            info["converged"] = True
            break
        if it == maxit:
            info["reason"] = "maxit"
            break
        uu = u

        def J(v, uu=uu):
            e = 1e-5 * (1.0 + sch.p.norm(uu)) / max(sch.p.norm(v), 1e-300)
            return (G1(uu + e * v) - G1(uu - e * v)) * (0.5 / e)
        x, _ = sch.gmres(J, -1.0 * g, 1e-12)
        u = u + x
        info["its"] = it + 1
    return u, info


def state(seed):
    r = np.random.default_rng(seed)
    u = np.zeros(SH)
    u[0] = 1.0 + 0.05 * r.standard_normal(SH[1:])
    u[1:4] = 0.1 * r.standard_normal((3,) + SH[1:])
    u[4] = 2.5 + 0.05 * r.standard_normal(SH[1:])
    return u


def picard_piece(sch, u0, h, npass=12, refresh_at=(0,)):
    """the stand-in of rhem3._onestep_1d_solve's L convention: L at u0 for pass 0, re-formed at the iterate after the
    passes in refresh_at (rhem3: after pass 0, then on slow passes); rows as rhem3 writes them"""
    setup, G, uP0 = sch._onestep_ops(u0, 0.0, h)
    setup(u0)
    u = uP0()
    rows, Lpt, nd_prev, du_prev = [], u0, 0.0, None
    for it in range(npass):
        du = -1.0 * G(u)
        nd = sch.p.norm(du)
        rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0
        rows.append(dict(k=it, u=u, dup=du, dup_prev=du_prev, kappa=np.ones(SH[1:]) * 0.01, rate=float(rate),
                         q_unc=float(rate) if it else None, rho=float(rate) if it else None, Lfresh=int(Lpt is u),
                         placeholder=int(it == 0), net_on=0, dx=DX, refreshed=0))
        u = u + du
        if it in refresh_at:
            setup(u)
            Lpt = u
        nd_prev, du_prev = nd, du
    return rows, u, Lpt


# ================================================================================================ 1. C2 target roots
V.set_floor(2e-12, "test: the stand-in's FD floor ~1.7e-12")
sch = StubScheme("fd")
u0 = state(1)
h = 0.2
rows, u_end, Lpt = picard_piece(sch, u0, h, npass=60)
c = dict(kind="one", u0=u0, t0=0.0, h=h, uP=u0 + h * sch.f(u0), Lpts=np.stack([u0, rows[1]["u"]]), L_final=1,
         u_acc=u_end)
u_fd, inf = V.root_fd(sch, c)
check("A1 piece target: the piece's own map continued from u_acc (L at its last refresh point, FD J.f, tight solves): "
      "status %s, residual %.2e, %d passes" % (inf["status"], inf["res"], inf["passes"]),
      inf["status"] in ("converged", "stalled_accepted") and inf["start"] == "u_acc")
check("C2 the FD root IS the fixed point the piece's Picard passes converge to (L frozen at the final refresh point): "
      "|u*_fd - u_60| / (1 + |u|) = %.2e" % (sch.p.norm(u_fd - u_end) / (1 + sch.p.norm(u_end))),
      sch.p.norm(u_fd - u_end) / (1 + sch.p.norm(u_end)) < 1e-11)
u_root, _ = sch.onestep_full_nk(u0, 0.0, h, c["uP"], tol=1e-13)
off = sch.p.norm(u_root - u_fd) / (1 + sch.p.norm(u_fd))
check("C2 v1's 'L at the root' root is ANOTHER point (audit T1): offset %.2e >> tol" % off, off > 1e-8)
sche = StubScheme("exact")
sche.L = None
_s, Ge, _ = sche._onestep_ops(u0, 0.0, h)
_s(c["Lpts"][1])
ue, _ = V.frozen_nk(sche, Ge, c["uP"], 1e-13, 12)
dfe = sch.p.norm(ue - u_fd) / (1 + sch.p.norm(u_fd))
check("C2 the exact-J.f root of the same frozen map differs from the FD root by the FD J.f error (%.2e, > 1e-12, "
      "< 1e-6)" % dfe, 1e-12 < dfe < 1e-6)
sch.o["jf"] = "fd"
Ge2 = sch._onestep_ops(u0, 0.0, h)[1]
sch._onestep_ops(u0, 0.0, h)[0](c["Lpts"][1])
check("C2 the FD root solves the FD map (|G_fd(u*_fd)| / (1 + |u|) = %.2e) and the exact root does not to that level "
      "(%.2e)" % (sch.p.norm(Ge2(u_fd)) / (1 + sch.p.norm(u_fd)), sch.p.norm(Ge2(ue)) / (1 + sch.p.norm(ue))),
      sch.p.norm(Ge2(u_fd)) / (1 + sch.p.norm(u_fd)) <= V.thresholds()["accept"] and
      sch.p.norm(Ge2(ue)) > sch.p.norm(Ge2(u_fd)))
dt3 = V.d_tight(sch, c, rows[3]["u"], 1)
check("C2 d_tight at the record's own L point reproduces the recorded d_k (exact solves in the stand-in: %.1e)" %
      (sch.p.norm(dt3 - rows[3]["dup"]) / sch.p.norm(rows[3]["dup"])),
      sch.p.norm(dt3 - rows[3]["dup"]) / sch.p.norm(rows[3]["dup"]) < 1e-13)
dt3w = V.d_tight(sch, c, rows[3]["u"], 0)
check("C2 d_tight with the WRONG L point differs (the L index matters)", sch.p.norm(dt3w - rows[3]["dup"]) >
      1e-6 * sch.p.norm(rows[3]["dup"]))
c3 = dict(kind="three", u=u0, um=u0, uq=u0, f=sch.f(u0), fm=sch.f(u0), fq=sch.f(u0), Jf=sch.f(u0), t=0.0, h=h,
          u_pred=c["uP"], u_next=u_end)
u3, i3 = V.root_fd(sch, c3)
check("C2 three-step: fixed_point_full_nk with the scheme's own J.f converges (res %.1e)" % i3["res"],
      u3 is not None and i3["jf"] == "fd")
c3b = dict(c3, h=1.0)
u3b, i3b = V.root_fd(sch, c3b)
check("C2 a full-step NK that stalls on the FD noise above STALL_ACCEPT gives NO target (status %s, res %.1e)" % (
    i3b["status"], i3b["res"]), u3b is None and i3b["status"] not in ("converged", "stalled_accepted"))
check("A4 allocate: one per non-empty band first, then by weight, capped by the reservoir, shortfall passed on",
      V.allocate(10, [100, 50, 0, 0, 0, 1], [3, 9, 0, 2, 0, 1]) == [3, 5, 0, 1, 0, 1] and
      V.allocate(3, [1, 1, 1, 1, 1, 1], [5, 5, 5, 5, 5, 5]) == [1, 1, 1, 0, 0, 0] and
      V.allocate(50, [9, 1, 0, 0, 0, 0], [4, 4, 4, 0, 0, 0]) == [4, 4, 4, 0, 0, 0] and
      sum(V.allocate(7, [5, 3, 2], [9, 9, 9])) == 7)
check("C2 drop rule: |d| / (K x measured floor x (1 + |u^P|)) (margin 1 at the boundary)",
      abs(V.drop_margin(NM.DROP_K * V.THR["floor"] * 3.0, 3.0) - 1.0) < 1e-12 and V.drop_margin(1e-14, 2.0) < 1.0)


class LinStub(StubScheme):
    """G(u) = (1 - q)(u - u*) (+ noise): a Picard contraction at rate q exactly"""
    def __init__(self, q, noise=0.0):
        super().__init__("fd")
        self.q, self.noise, self.us, self.r = q, noise, state(77), np.random.default_rng(3)

    def _onestep_ops(self, u0, t0, h):
        return (lambda Lu: None), (lambda u: (1 - self.q) * (u - self.us) + self.noise * self.r.standard_normal(SH)), None


cl = dict(kind="one", u0=u0, t0=0.0, h=h, uP=u0, Lpts=np.stack([u0]), L_final=0, u_acc=state(78))
_u, i_slow = V.piece_root(LinStub(0.97), cl, cl["u_acc"])
_u, i_noise = V.piece_root(LinStub(0.3, noise=1e-9), cl, cl["u_acc"])
check("review 3: slow healthy convergence (q 0.97) is NOT flagged stalled (status %s after %d passes = the cap %d); a "
      "noise plateau is (status %s)" % (i_slow["status"], i_slow["passes"], NM.PIECE_CAP, i_noise["status"]),
      i_slow["status"] == "cap" and i_slow["passes"] == NM.PIECE_CAP and i_noise["status"] == "stalled")
_u, i_flat = V.piece_root(LinStub(0.9995), cl, cl["u_acc"])
check("review 3: a rate >= STALL_RATE (q 0.9995) is stalled within a few passes (%d)" % i_flat["passes"],
      i_flat["status"] == "stalled" and i_flat["passes"] < 10)

# ================================================================================================ 2. the recorder (C1)
os.environ["N2V2_PER_WINDOW"] = "4"
spool = os.path.join(TMP, "spool")
t0_, T_ = 0.0, 6.0


class Rsch(StubScheme):
    _last_gate_q = None
    _pdepth = 0


rs = Rsch("fd")
rec = V.V2Recorder(spool, GAMMA, "out/TOY/N0006", t0_, T_, "out", parent_dt=1.0, sch_ref=lambda: rs, probe_keep=3)
def all_res(rec_):
    return list(rec_.res["att"]) + [r_ for w_ in rec_.res["piece"] for r_ in w_]


check("C1 / A4 reservoir caps: pieces per (window, k band) ceil(0.5 x PW) = %d, attempts min(PW, ATT_CAP_W)" %
      rec.band_cap, rec.band_cap == 2 and all(r_.cap == 2 for w_ in rec.res["piece"] for r_ in w_) and
      len(rec.res["piece"][0]) == len(NM.K_BANDS) and all(r_.cap == min(4, NM.ATT_CAP_W) for r_ in rec.res["att"]))
n_pieces_rows = 0
expect_gate_open = {"piece": 0, "att": 0}
for step in range(6):                                       # one macro step per window
    rec.step_t = float(step)
    for half in range(2):
        u0s = state(10 + 2 * step + half)
        hp = 0.2 + 0.02 * step
        prow, ue_, _ = picard_piece(rs, u0s, hp, npass=9, refresh_at=(0, 3))
        rec.sub_begin("fallback", u0s, step + 0.5 * half, hp, u0s + hp * rs.f(u0s))       # piece 2 starts in the step's 2nd half
        for r_ in prow:
            if r_["k"] >= 1 and V.eligible_q(r_["rate"]):
                expect_gate_open["piece"] += 1
            rec.sub_row(r_)
        rec.sub_end(True, "stop", ue_)
        n_pieces_rows += len(prow)
    rec.begin("main", state(99))
    for k in range(8):
        qphi = [0.5, 0.1, 0.9, 0.95, 0.3, 0.6, 0.7, 0.8][k]
        if k > 0 and qphi > 0.2:
            expect_gate_open["att"] += 1
        uu = state(200 + 10 * step + k)
        rec.row(dict(k=k, u=uu, dup=0.01 * uu, dup_prev=None if k == 0 else 0.01 * uu, kappa=np.ones(SH[1:]) * 0.01,
                     rate=qphi, q_in=qphi, placeholder=int(k == 0), Lfresh=1, net_on=0, dx=DX,
                     ent=dict(d=P.norm(0.01 * uu), q_phi=min(1.0, qphi))))
    rec.end(False, "rate")
    rec.confirm(dict(t=float(step), u=u0, um=u0, uq=u0, f=u0, fm=u0, fq=u0, Jf=u0), dict(u=u0), False, True, 0.2)
sm = rec.summary()
check("C1 gate-open passes counted per kind (pieces k >= 1, attempts no placeholder, min(1, q) > 0.2, every k): %s vs %s"
      % (sm["gate_open"], expect_gate_open), sm["gate_open"] == expect_gate_open)
check("A4 passes k up to the pass cap are offered (pieces k 7, 8; attempt k 7), none above kmax %d" % NM.KMAX,
      sm["k_gt_kmax"] == {"piece": 0, "att": 0} and any(cd_["k"] >= 7 and cd_["kind"] == "one" for cd_ in rec.cand)
      and any(cd_["k"] == 7 and cd_["kind"] == "three" for cd_ in rec.cand))
check("C1 measured share = gate-open attempts / all gate-open (%.4f)" % sm["share_att"],
      abs(sm["share_att"] - expect_gate_open["att"] / float(sum(expect_gate_open.values()))) < 1e-15)
check("C1 every reservoir holds <= its cap; members are on disk (rows + ctx), evicted ones are gone",
      all(len(r_.items) <= r_.cap for r_ in all_res(rec)) and
      all(os.path.exists(s_["file"]) and os.path.exists(os.path.join(spool, s_["ctx"]))
          for r_ in all_res(rec) for s_ in r_.items) and
      len([f for f in os.listdir(spool) if f.startswith("row_")]) == sum(len(r_.items) for r_ in all_res(rec)))
slots, wtab_all, left = rec.select()
wtab, wtot = wtab_all[:-1], wtab_all[-1]
check("C1 / A4 / review 4 quota: total %d = 6 x 4; attempts %d <= floor(10 %% of drawn); pieces %d; no shortfall goes to "
      "attempts; refill lists hold the rest of every stratum" % (len(slots), wtot["total_att"], wtot["total_piece"]),
      len(slots) == 24 and wtot["total_att"] <= int(math.floor(0.1 * len(slots))) and
      wtot["total_piece"] + wtot["total_att"] == 24 and
      all(w["piece"] <= sum(w["piece_reservoir_per_band"]) for w in wtab) and
      sum(len(v) for v in left.values()) == sum(len(r_.items) for r_ in all_res(rec)) - 24)
# a window short of pieces: its shortfall goes to the other windows' pieces, never to attempts
rec.res["piece"][5] = [V.Reservoir(2, np.random.default_rng(0)) for _ in NM.K_BANDS]
slots_s, tab_s, _l = rec.select()
check("review 4: a window with NO piece records -> its quota moves to other windows' pieces (%d moved), attempts still "
      "<= 10 %% (%d of %d)" % (tab_s[-1]["moved_across_windows"], tab_s[-1]["total_att"], len(slots_s)),
      tab_s[-1]["moved_across_windows"] >= 3 and tab_s[-1]["total_att"] <= int(math.floor(0.1 * len(slots_s)))
      and len(slots_s) == 24)
slots = [dict(s_) for s_ in slots]
check("C1 one window per macro step: a piece starting in the step's second half is in the step's window",
      all(s_["sc"]["window"] == int(s_["sc"]["t_step"]) for s_ in slots) and
      any(cd_.get("t_piece") is not None and cd_["t_piece"] % 1 == 0.5 and cd_["window"] == int(cd_["t_step"])
          for cd_ in rec.cand))
check("C1 piece records carry the L point in force and the final one (refresh after passes 0 and 3: L_index 1 for k 1..3, "
      "2 after; L_final 2)", all((s_["sc"]["L_index"] == (1 if s_["sc"]["k"] <= 3 else 2)) and s_["sc"]["L_final"] == 2
                                for s_ in slots if s_["sc"]["v2kind"] == "piece"))
check("C1 no placeholder / pass-0 piece / k > kmax / gate-closed record drawn",
      all(int(s_["sc"]["k"]) <= NM.KMAX and (s_["sc"]["v2kind"] == "att" or s_["sc"]["k"] >= 1) and
          V.eligible_q(s_["sc"]["q_gate"] if s_["sc"]["v2kind"] == "att" else s_["sc"]["q_in"]) and
          int(s_["sc"].get("placeholder", 0)) == 0 for s_ in slots))
# drop rule inside the recorder
fp = os.path.join(TMP, "not_yet", "floor.json")               # the probe creates its folder (dry run 28498041)
fl = V.floor_probe(rs, rec, fp, log=lambda *_: None)
fj = json.load(open(fp))
check("review 1a floor probe: %d accepted pieces continued to their plateau, floor %.2e (the stand-in's FD noise ~1e-12 "
      "-- 1e-11), json written" % (fj["n"], fl), fj["n"] == 3 and fl is not None and 1e-13 < fl < 1e-10 and
      V.load_floor(fp) == fl)
rec2 = V.V2Recorder(os.path.join(TMP, "spool2"), GAMMA, "out/TOY/N0005", t0_, T_, "out", parent_dt=1.0,
                    sch_ref=lambda: rs)
rec2.begin("main", state(1))
for k in range(1, 4):
    uu = state(300 + k)
    tiny = 1e-16 * uu if k == 2 else 0.01 * uu
    rec2.row(dict(k=k, u=uu, dup=tiny, dup_prev=tiny, kappa=np.ones(SH[1:]), rate=0.9, q_in=0.9, placeholder=0,
                  Lfresh=1, net_on=0, dx=DX, ent=dict(d=P.norm(tiny), q_phi=0.9)))
rec2.end(False, "rate")
rec2.confirm(dict(t=0.0, u=u0, um=u0, uq=u0, f=u0, fm=u0, fq=u0, Jf=u0), dict(u=u0), False, True, 1.0)
check("C1/C2 drop rule in the recorder: the |d| ~ 1e-16 row is dropped (counted), the others offered",
      rec2.n_drop["att"][0] == 1 and rec2.n_offer["att"][0] == 2)

# ================================================================================================ 3. splits (C6)
cases_N = {"KHr_64": NM.HOLDOUT_RUNGS["KHr_64"] + (100, 20), "TGVL_64": NM.HOLDOUT_RUNGS["TGVL_64"] + (80, 20)}
seen = {}
for cs, Ns in cases_N.items():
    for Nn in Ns:
        for th in range(3):
            sp = V.split_of(cs, Nn, th, "out")
            seen.setdefault(sp, set()).add((cs, Nn, th))
check("C6 / A5 four disjoint splits (train / select / test_rung / test_both); held-out rungs only in the tests; third 2 "
      "only in select / test_both",
      set(seen) == set(NM.SPLITS) and all(Nn in NM.HOLDOUT_RUNGS[cs] for cs, Nn, _ in seen["test_rung"] | seen["test_both"])
      and all(Nn not in NM.HOLDOUT_RUNGS[cs] for cs, Nn, _ in seen["train"] | seen["select"])
      and all(th == 2 for sp in ("select", "test_both") for _c, _n, th in seen[sp])
      and all(th < 2 for sp in ("train", "test_rung") for _c, _n, th in seen[sp])
      and sum(len(v) for v in seen.values()) == len(set().union(*seen.values())))
check("C6 in-loop splits carry _loop; window -> third: windows 0,1 / 2,3 / 4,5",
      V.split_of("KHr_64", 100, 0, "in") == "train_loop" and [V.third_of_window(w) for w in range(6)] == [0, 0, 1, 1, 2, 2])
check("A5 held-out rungs alternate along each ladder (KH 80, 50, 33, 20; TGV 65, 40, 25)",
      [n for i, n in enumerate([100, 80, 65, 50, 40, 33, 25, 20]) if i % 2 == 1] == list(NM.HOLDOUT_RUNGS["KHr_64"]) and
      [n for i, n in enumerate([80, 65, 50, 40, 33, 25, 20]) if i % 2 == 1] == list(NM.HOLDOUT_RUNGS["TGVL_64"]))

# ================================================================================================ 4. write_run -> records -> loader
root = os.path.join(TMP, "records")
cdir = os.path.join(TMP, "tcache")
summ = V.write_run(rs, rec, root, cdir, "TGV16", 6, "out", 1.0, dict(toy=True), log=lambda *_: None)
recs = list(V.iter_records(root, list(NM.SPLITS)))
check("write_run: every usable record written once (failed ones -> meta, refilled), routed by third: %d usable of %d"
      % (summ["usable"], summ["drawn"]),
      len(recs) == summ["usable"] and summ["usable"] + summ["failed"] >= summ["drawn"] and
      set(sc["split"] for _f, sc in recs) <= {"train", "select"} and
      all(sc["split"] == ("select" if sc["third"] == 2 else "train") for _f, sc in recs))
check("write_run: compressed records with the three target columns, x19, raw4, s, u* - u_k and (pieces) Lpt - u_k "
      "(float32)", all(set(NM.TARGET_COLUMNS) | {"ustar_minus_u"} <= set(sc["_arrays"]) and
                       (sc["v2kind"] == "att" or "Lpt_minus_u" in sc["_arrays"]) for _f, sc in recs)
      and all(np.load(f)["ustar_minus_u"].dtype == np.float32 for f, _s in recs[:3]))
san = [sc for _f, sc in recs if sc.get("sanity_ok") is not None]
check("review 2: the sanity check |u* - u_acc| <= 10 x the piece's claimed final error is RECORDED (ratio), never a "
      "drop (%d checked, max ratio %.2g); attempts have none" % (len(san), max(sc["sanity_ratio"] for sc in san)),
      san and all(sc["sanity_ok"] == int(sc["acc_gap"] <= 10 * sc["claim"]) for sc in san) and
      all(int(sc["usable"]) == 1 for _f, sc in recs) and all(sc.get("sanity_ok") is None for _f, sc in recs
                                                              if sc["v2kind"] == "att"))
f0, sc0 = next((f, s) for f, s in recs if s["v2kind"] == "piece")
with np.load(f0) as z:
    x19, raw4, s_, y_t, y_f = z["x19"], z["raw4"], z["s"], z["y_fd_tight"], z["y_fd"]
check("write_run: y_fd_tight == y_fd when d_tight == d_rec (the stand-in solves exactly): max diff %.1e" %
      float(np.max(np.abs(y_t - y_f))), float(np.max(np.abs(y_t - y_f))) < 1e-5 * max(1.0, float(np.max(np.abs(y_f)))))
check("write_run: one root per solve (%d solves, %d cache entries incl. the exact column); the cache dir is deleted "
      "after the records are written" % (summ["n_solves"], summ["cache_new"]),
      summ["cache_new"] == 2 * summ["n_solves"] and summ["cache_hits"] == 0 and not os.path.exists(cdir))
tcd = os.path.join(TMP, "tc2")
tc = V.TargetCache(tcd)
tc.put("a" * 64, "fd", None, dict(status="stalled"))
tc.put("b" * 64, "fd", np.ones(3), dict(status="converged"))
hit_b, miss_a = tc.get("b" * 64, "fd"), tc.get("a" * 64, "fd")
V.set_floor(4e-12, "test: another floor")
tc2 = V.TargetCache(tcd)
check("review 5 cache: a failure is never cached; a success is; another floor (or factor, cap, code) is another key",
      miss_a is None and hit_b is not None and tc2.get("b" * 64, "fd") is None and tc2.salt != tc.salt)
V.set_floor(2e-12, "test: the stand-in's FD floor ~1.7e-12")
summ2 = V.write_run(rs, rec, os.path.join(TMP, "records_b"), os.path.join(TMP, "tcache_b"), "TGV16", 6, "out", 1.0,
                    dict(toy=True), log=lambda *_: None)
recs_b = list(V.iter_records(os.path.join(TMP, "records_b"), list(NM.SPLITS)))
same = len(recs_b) == len(recs) and all(np.array_equal(np.load(fa)["y_fd_tight"], np.load(fb)["y_fd_tight"])
                                        for (fa, _a), (fb, _b) in zip(recs, recs_b))
check("rerun of the same draw: byte-identical targets (deterministic draw and roots)", same)
V.set_floor(1e-17, "test: an unreachable floor")
summ3 = V.write_run(rs, rec, os.path.join(TMP, "records_c"), os.path.join(TMP, "tcache_c"), "TGV16", 6, "out", 1.0,
                    dict(toy=True), log=lambda *_: None)
check("review 1b/1c: every target fails -> nothing written, each failure refilled from its stratum until the stratum is "
      "empty (%d failed, %d refills), yield %.2f -> a WARN in the summary (record only, rc unchanged)" % (
          summ3["failed"], summ3["refills"], summ3["yield_"]),
      summ3["usable"] == 0 and summ3["refills"] > 0 and summ3["failed"] == summ3["drawn"] + summ3["refills"] and
      summ3["yield_warn"] and not list(V.iter_records(os.path.join(TMP, "records_c"), list(NM.SPLITS))))
V.set_floor(2e-12, "test: the stand-in's FD floor ~1.7e-12")
# features: x_of == features.pass_channels(consts) cast to float32, bit for bit
cons = (np.array([-1.0, -2.0, 0.5, -0.3]), np.array([0.7, 1.3, 0.9, 1.1]))
slot0 = next(s for s in slots if s["sc"]["v2kind"] == "piece" and s["sc"]["k"] >= 1)
rr = D.read_row(slot0["file"])
cc = D.load_ctx(os.path.join(spool, slot0["ctx"]))
x19b, raw4b, sb, sdb = V.features_of(rr, cc, GAMMA, slot0["sc"]["q_in"])
ref, s_ref = Fe.pass_channels(rr["dup"], rr["dup_prev"], rr["u"], cc["u0"], rr["kappa"], GAMMA, rr["h"], tuple(rr["dx"]),
                              cons, rate=slot0["sc"]["q_in"], xp=np)
mine = TR.x_of({"x19": V.cast32(x19b), "raw4": raw4b}, cons, "legacy")
check("features: the trainer's x (19 stored channels + standardised constants) == features.pass_channels(..., consts) "
      "cast to float32, bit for bit; s identical", np.array_equal(mine, ref.astype(np.float32)) and np.array_equal(sb, s_ref))

# ================================================================================================ 5. C7 EV + loader + memmaps
rng = np.random.default_rng(5)
Y = rng.standard_normal((6, 5, 3, 3, 3))
Pp = Y + 0.3 * rng.standard_normal(Y.shape)
w = rng.uniform(0.2, 1.0, 6)
S1 = TR.ev_final(TR.ev_sums(Y, Pp, w))
ev0 = 1 - np.sum(w[:, None, None, None, None] * (Y - Pp) ** 2) / np.sum(w[:, None, None, None, None] * Y ** 2)
m_ = np.sum(w[:, None, None, None, None] * Y, axis=(0, 2, 3, 4)) / (np.sum(w) * 27)
evm = 1 - np.sum(w[:, None, None, None, None] * (Y - Pp) ** 2) / np.sum(w[:, None, None, None, None] *
                                                                        (Y - m_[None, :, None, None, None]) ** 2)
check("C7 EV0 / EVm == the direct formulas (%.6f / %.6f)" % (S1["EV0"], S1["EVm"]),
      abs(S1["EV0"] - ev0) < 1e-12 and abs(S1["EVm"] - evm) < 1e-12)
Sa = TR.ev_merge(TR.ev_merge(None, TR.ev_sums(Y[:2], Pp[:2], w[:2])), TR.ev_sums(Y[2:], Pp[2:], w[2:]))
check("C7 sums merge exactly (batching does not change EV)", abs(TR.ev_final(Sa)["EV0"] - S1["EV0"]) < 1e-12)
check("C7 perfect net EV 1; zero net EV0 0; mean net EVm 0",
      TR.ev_final(TR.ev_sums(Y, Y, w))["EV0"] == 1.0 and abs(TR.ev_final(TR.ev_sums(Y, 0 * Y, w))["EV0"]) < 1e-15 and
      abs(TR.ev_final(TR.ev_sums(Y, np.broadcast_to(m_[None, :, None, None, None], Y.shape), w))["EVm"]) < 1e-12)
from ml3d.g7 import train as T  # noqa: E402
Gv = {3: (None, Y.astype(np.float32), (w / w.mean()).astype(np.float32))}
zv = T.zero_net_loss({3: (None, Y.astype(np.float32), (w / w.mean()).astype(np.float32))})
nv = float(np.sum((w / w.mean()).astype(np.float32).astype(np.float64)[:, None] *
                  ((Y.astype(np.float32) - Pp.astype(np.float32)).astype(np.float64).reshape(6, -1)) ** 2) / Y.size)
S2 = TR.ev_final(TR.ev_sums(Y.astype(np.float32), Pp.astype(np.float32), (w / w.mean()).astype(np.float32)))
check("C7 v1's explained fraction 1 - val / zero (train.zero_net_loss, one grid) == EV0 weight_w (%.6f vs %.6f)" % (
    1 - nv / zv, S2["EV0"]), abs((1 - nv / zv) - S2["EV0"]) < 1e-9)
check("C7 zero_val (chunked) == train.zero_net_loss", abs(TR.zero_val(Gv, chunk=2) - zv) < 1e-12 * max(zv, 1))
oracle = TR.ev_tables({"zero": TR.net_spec(lambda X: np.zeros((len(X), 5) + X.shape[2:]), cons, "legacy")}, recs,
                      list(NM.TARGET_COLUMNS))
g_all = list(oracle["tables"]["zero"]["y_fd_tight"])
check("C7 ev_tables: groups per split x case x rung x (third) x kind only -- no pooled rows; zero net EV0 == 0 in every "
      "group", g_all and all(abs(oracle["tables"]["zero"]["y_fd_tight"][g]["weight_w"]["EV0"]) < 1e-12 for g in g_all
                    if oracle["tables"]["zero"]["y_fd_tight"][g]["weight_w"]["n"])
      and not any("all_rungs" in g or g.endswith("|all") for g in g_all)
      and all(g.split("|")[2].startswith("N") and g.split("|")[4] in ("piece", "att") for g in g_all))
sel, nread = TR.select(root, ["train"], "y_fd_tight")
consts = TR.consts_of(sel)
sig = TR.sigma_of(sel, "y_fd_tight")
mmd = os.path.join(TMP, "mm")
X_, Y_, w_ = TR.build_memmap(mmd, "fit", sel, consts, "y_fd_tight", sig)
with np.load(sel[1][0]) as z:
    okx = np.array_equal(X_[1], TR.x_of(z, consts)) and np.array_equal(
        Y_[1], (np.asarray(z["y_fd_tight"], dtype=np.float64) / sig[:, None, None, None]).astype(np.float32))
check("memmap: X / Y rows == the record's x_of (clean q) / target column / sigma; w = min(1, max(q_clean, 1e-2))",
      okx and abs(float(w_[1]) - TR.weight_of(sel[1][1])) < 1e-7)
st0 = os.stat(os.path.join(mmd, "fit.X19.npy")).st_mtime_ns
TR.build_memmap(mmd, "fit", sel, consts, "y_fd_tight", sig)
check("memmap: reused when the same records / constants / column (no rewrite)",
      os.stat(os.path.join(mmd, "fit.X19.npy")).st_mtime_ns == st0)
G_plain = {3: (np.asarray(X_[0:len(X_)]), np.asarray(Y_), w_)}
check("review 6 memmap: X stored as 19 field channels + (n, 4) constants (X23 broadcasts them; X23[a:b] == the 23-channel "
      "rows); digest_v2 == train._digest on plain arrays",
      X_.base.shape[1] == 19 and np.array_equal(X_[0:2], np.stack([X_[0], X_[1]])) and
      TR.digest_v2(G_plain, G_plain) == T._digest(G_plain, G_plain))
# memmap restart: a killed build (subprocess, N2V2_KILL_IN_MEMMAP=1) leaves no json; the rebuild equals a clean build
kdir = os.path.join(TMP, "mmk")
code = ("import sys; sys.path.insert(0, %r); import numpy as np, n2v2_train as TR; sel, _ = TR.select(%r, ['train'], "
        "'y_fd_tight'); TR.build_memmap(%r, 'fit', sel, TR.consts_of(sel), 'y_fd_tight', "
        "TR.sigma_of(sel, 'y_fd_tight'))" % (HERE, root, kdir))
rk = subprocess.run([sys.executable, "-B", "-c", code], env=dict(os.environ, N2V2_KILL_IN_MEMMAP="1"),
                    capture_output=True, text=True)
nojson = not os.path.exists(os.path.join(kdir, "fit.json"))
rr2 = subprocess.run([sys.executable, "-B", "-c", code], env={k: v for k, v in os.environ.items()
                                                             if k != "N2V2_KILL_IN_MEMMAP"}, capture_output=True, text=True)
Xk = np.load(os.path.join(kdir, "fit.X19.npy"))
check("restart (memmap): a build killed mid-way (rc %d) leaves no meta; the rerun (rc %d) equals the clean build" % (
    rk.returncode, rr2.returncode), rk.returncode == 137 and nojson and rr2.returncode == 0 and np.array_equal(Xk, X_.base))

# ================================================================================================ 6. C3 + old entry points
net = Mo.build("N2", NM.ARCH, 23, 5, d=3, seed=0)
check("C3 dil2t_w8: %d parameters (>= 549 of dil2t), %d MAC per cell, receptive field %d" % (
    net.meta["params"], net.macs_per_point(), net.meta["receptive_field"]),
      net.meta["params"] == 2613 and net.macs_per_point() == 2592 and net.meta["receptive_field"] == 27)
IN_GIT = subprocess.run(["git", "-C", HERE, "rev-parse", "--git-dir"], capture_output=True, text=True).returncode == 0
if not IN_GIT:                                              # a deployed tree (ORCD): no git; these two are laptop checks
    print("SKIP old-entry-point and byte-identity checks: no git repository here (they run on the laptop)", flush=True)
base = subprocess.run(["git", "-C", HERE, "show", "nn2-smoothflux-retrain-20261108:Stable_implicit_ML_augmented_time_"
                       "integration_scheme/ml3d/g7/models.py"], capture_output=True, text=True)
if not IN_GIT:
    pass
elif base.returncode == 0:
    ns = {"__name__": "models_base", "__file__": Mo.__file__}
    exec(compile(base.stdout, "models_base", "exec"), ns)
    same_archs = {k: v for k, v in Mo.ARCHS.items() if k != "dil2t_w8"} == ns["ARCHS"]
    nb = ns["build"]("N2", "dil2t", 23, 5, d=3, seed=0)
    nn = Mo.build("N2", "dil2t", 23, 5, d=3, seed=0)
    bit = all(np.array_equal(a, b) for (W1, b1), (W2, b2) in zip(nb.params, nn.params) for a, b in ((W1, W2), (b1, b2)))
    check("old entry points: every old arch and the torch-init table unchanged; dil2t build (torch-drawn init) bit-identical "
          "to the base branch's models.py; meta equal", same_archs and ns["TORCH_INIT"] == Mo.TORCH_INIT and bit
          and nb.meta == nn.meta)
else:
    check("old entry points: base branch models.py readable by git (%s)" % base.stderr.strip()[:100], False)
diff = subprocess.run(["git", "-C", HERE, "diff", "--stat", "nn2-smoothflux-retrain-20261108", "--",
                       os.path.join(V.SI, "ml3d", "g7", "train.py"), os.path.join(V.SI, "ml3d", "g7", "data.py")],
                      capture_output=True, text=True)
if IN_GIT:
    check("ml3d/g7 train.py / data.py: byte-identical to the base branch",
          diff.returncode == 0 and diff.stdout.strip() == "")
    # v2.1: features.py and rhem3.py change ADDITIVELY (behind target_norm); every other integrators file is unchanged
    nd = subprocess.run(["git", "-C", HERE, "diff", "--numstat", "nn2-smoothflux-retrain-20261108", "--",
                         os.path.join(V.SI, "integrators")], capture_output=True, text=True).stdout.split("\n")
    nd = [x.split("\t") for x in nd if x.strip()]
    # 10 Nov (ruling 3): rhem3.py also carries the g10p merge (bb022135); its removed lines are exactly g10p's own
    rm_ = lambda a, b: sorted(x for x in subprocess.run(                                   # noqa: E731
        ["git", "-C", HERE, "diff", "-U0", a, b, "--", os.path.join(V.SI, "integrators", "scheme", "rhem3.py")],
        capture_output=True, text=True).stdout.split("\n") if x.startswith("-") and not x.startswith("---"))
    rm_ours_wt = sorted(x for x in subprocess.run(
        ["git", "-C", HERE, "diff", "-U0", "nn2-smoothflux-retrain-20261108", "--",
         os.path.join(V.SI, "integrators", "scheme", "rhem3.py")], capture_output=True, text=True).stdout.split("\n")
        if x.startswith("-") and not x.startswith("---"))
    rm_g10p = rm_("4db4917c", "bb022135")
    # 11 Nov (Sanaa): the plain-Phi pre-test change (nn2-phipre-20261111) adds ONE new test file, allowed explicitly
    # and only as a pure addition; rhem3.py is still additive except g10p's own replaced lines
    nd_r = [x for x in nd if x[2].endswith("integrators/scheme/rhem3.py")]
    nd_t = [x for x in nd if x[2].endswith("integrators/tests/test_rhem3_phi_pretest.py")]
    check("v2.1 integrators: only rhem3.py (by insertions plus exactly the lines the g10p merge (bb022135) itself "
          "replaces (%d)) and the new test_rhem3_phi_pretest.py (pure addition) differ from the base branch: %s" % (
              len(rm_g10p), nd),
          len(nd) == 2 and len(nd_r) == 1 and len(nd_t) == 1 and rm_ours_wt == rm_g10p and
          int(nd_r[0][1]) == len(rm_g10p) and int(nd_t[0][1]) == 0 and int(nd_t[0][0]) > 0)
    fd = subprocess.run(["git", "-C", HERE, "diff", "-U0", "nn2-smoothflux-retrain-20261108", "--",
                         os.path.join(V.SI, "ml3d", "g7", "features.py")], capture_output=True, text=True).stdout
    removed = [x for x in fd.split("\n") if x.startswith("-") and not x.startswith("---")]
    check("v2.1 features.py: the one removed line is the pass_channels signature (gains target_norm=None): %s" % removed,
          len(removed) == 1 and removed[0].startswith("-def pass_channels(") and "target_norm" not in removed[0])
    bf = subprocess.run(["git", "-C", HERE, "show", "nn2-smoothflux-retrain-20261108:Stable_implicit_ML_augmented_time_"
                         "integration_scheme/ml3d/g7/features.py"], capture_output=True, text=True)
    nsf = {"__name__": "features_base"}
    exec(compile(bf.stdout, "features_base", "exec"), nsf)
    rb = np.random.default_rng(11)
    same_f = True
    for qq in (0.0, 0.05, 0.5, 0.97, 3.0):
        ub = state(500 + int(100 * qq))
        dpb, dpp = 1e-3 * rb.standard_normal(SH), 1e-3 * rb.standard_normal(SH)
        for cs_ in (None, cons):
            a_, sa = nsf["pass_channels"](dpb, dpp, ub, u0, np.ones(SH[1:]) * 0.02, GAMMA, 0.1, DX, cs_, rate=qq, xp=np)
            b_, sb_ = Fe.pass_channels(dpb, dpp, ub, u0, np.ones(SH[1:]) * 0.02, GAMMA, 0.1, DX, cs_, rate=qq, xp=np)
            same_f = same_f and np.array_equal(a_, b_) and np.array_equal(sa, sb_)
    check("old entry point: features.pass_channels WITHOUT target_norm == the base branch's, bit for bit (x and s; q in "
          "{0, 0.05, 0.5, 0.97, 3}, with / without consts)", same_f)

# ================================================================================================ 6b. v2.1 (Sanaa's list, 9 Nov)
import types  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402

# ---- items 2-3: the clean q on a synthetic pass series with KNOWN refresh points (the real recorder)
recq = V.V2Recorder(os.path.join(TMP, "spool_q"), GAMMA, "out/TOY/N0007", t0_, T_, "out", parent_dt=1.0,
                    sch_ref=lambda: rs)
recq.step_t = 0.0
u0q = state(901)
prq, ueq, _ = picard_piece(rs, u0q, 0.2, npass=10, refresh_at=(0, 3, 6))
recq.sub_begin("fallback", u0q, 0.0, 0.2, u0q + 0.2 * rs.f(u0q))
for r_ in prq:
    recq.sub_row(r_)
recq.sub_end(True, "stop", ueq)
cq = {int(c_["k"]): c_ for c_ in recq.cand if c_["kind"] == "one"}
want_L = {1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3}
want_clean = {2, 3, 5, 6, 8, 9}
check("items 2-3 clean q (pieces, L refreshed after passes 0, 3, 6): L index per pass %s; clean (same-L) q at passes "
      "%s = |d_k| / |d_(k-1)| exactly; missing (cross-L) at 1, 4, 7 -- never the cross-L secant" % (
          {k: cq[k]["L_index"] for k in sorted(cq)}, sorted(want_clean)),
      sorted(cq) == list(range(1, 10)) and all(cq[k]["L_index"] == want_L[k] for k in cq)
      and all((cq[k]["q_clean"] is not None) == (k in want_clean) for k in cq)
      and all(cq[k]["q_clean"] == prq[k]["rate"] for k in want_clean)
      and all(cq[k]["q_clean_status"].startswith("missing: cross-L") for k in (1, 4, 7)))
recq.begin("main", state(902))
lf_pat = [1, 1, 0, 0, 1, 0]                                  # L kept on passes 2, 3 and 5 (a 'keep L' rule)
for k in range(6):
    uu = state(910 + k)
    recq.row(dict(k=k, u=uu, dup=0.01 * uu, dup_prev=None if k == 0 else 0.01 * uu, kappa=np.ones(SH[1:]) * 0.01,
                  rate=0.5, q_in=0.5, placeholder=int(k == 0), Lfresh=lf_pat[k], net_on=int(k == 2), dx=DX,
                  ent=dict(d=P.norm(0.01 * uu), q_phi=min(1.0, 0.3 + 0.2 * k), q_phi_uncapped=0.3 + 0.2 * k)))
recq.end(False, "rate")
recq.confirm(dict(t=0.0, u=u0, um=u0, uq=u0, f=u0, fm=u0, fq=u0, Jf=u0), dict(u=u0), False, True, 0.2)
ca = {int(c_["k"]): c_ for c_ in recq.cand if c_["kind"] == "three"}
check("items 2-3 clean q (full-step attempt, Lfresh 1,1,0,0,1,0): L index 1,1,1,2,2 at passes 1-5; clean q at passes "
      "2, 3 (same L) and 5; missing at 1 and 4; the clean q is the uncapped gate secant: %s" % (
          {k: (ca[k]["L_index"], ca[k]["q_clean"]) for k in sorted(ca)}),
      [ca[k]["L_index"] for k in range(1, 6)] == [1, 1, 1, 2, 2]
      and [ca[k]["q_clean"] is not None for k in range(1, 6)] == [False, True, True, False, True]
      and abs(ca[3]["q_clean"] - 0.9) < 1e-15 and abs(ca[5]["q_clean"] - 1.3) < 1e-15)
qa, qia, _s = V.clean_q(3, 1, 1, 1.3, True)
qb_, qib, _s = V.clean_q(3, 1, 1, 1.3, False)
check("items 2-3 q_in_clean = rhem3.g7_q_in on the clean secant (capped at 1 after a net pass, uncapped otherwise); a "
      "non-finite secant / pass 0 / cross-L -> missing",
      (qa, qia, qb_, qib) == (1.3, 1.0, 1.3, 1.3) and V.clean_q(3, 1, 1, float("nan"), False)[0] is None
      and V.clean_q(0, 0, None, 0.5, False)[0] is None and V.clean_q(2, 2, 1, 0.5, False)[0] is None)
# ---- cross-L fix (Sanaa 9 Nov): L re-formed at the iterate on passes k-1 AND k (k >= 2) = ONE map Psi (g10p): clean
tt_ = {(k_, f_, fp_): R3.v21_cross_l(k_, f_, fp_) for k_ in (0, 1, 2, 5) for f_ in (False, True) for fp_ in (False, True)}
check("cross-L fix: rhem3.v21_cross_l -- pass 0 always cross; frozen pass (no re-form) clean; re-formed after re-formed "
      "clean from k 2; re-formed after frozen (a true switch) cross; k 1 re-formed always cross: %s" % tt_,
      all(tt_[(0, f_, fp_)] for f_ in (False, True) for fp_ in (False, True))
      and all(not tt_[(k_, False, fp_)] for k_ in (1, 2, 5) for fp_ in (False, True))
      and not tt_[(2, True, True)] and not tt_[(5, True, True)] and tt_[(2, True, False)] and tt_[(5, True, False)]
      and tt_[(1, True, True)] and tt_[(1, True, False)])
recp = V.V2Recorder(os.path.join(TMP, "spool_q_every"), GAMMA, "out/TOY/N0007", t0_, T_, "out", parent_dt=1.0,
                    sch_ref=lambda: rs)
recp.step_t = 0.0
pre_, uee_, _ = picard_piece(rs, u0q, 0.2, npass=8, refresh_at=tuple(range(8)))   # L at the iterate EVERY pass
recp.sub_begin("fallback", u0q, 0.0, 0.2, u0q + 0.2 * rs.f(u0q))
for r_ in pre_:
    recp.sub_row(r_)
recp.sub_end(True, "stop", uee_)
ce_ = {int(c_["k"]): c_ for c_ in recp.cand if c_["kind"] == "one"}
check("cross-L fix (pieces, L re-formed at the iterate every pass, as g10p): Lfresh %s; clean q at every pass k >= 2 "
      "(= |d_k| / |d_(k-1)| exactly, status 'same map Psi'), missing at k 1 (frozen L(u0) -> re-formed): %s" % (
          [r_["Lfresh"] for r_ in pre_], {k: ce_[k]["q_clean_status"][:14] for k in sorted(ce_)}),
      [r_["Lfresh"] for r_ in pre_] == [0] + [1] * 7 and sorted(ce_) == list(range(1, 8))
      and ce_[1]["q_clean"] is None and all(ce_[k]["q_clean"] == pre_[k]["rate"] and
                                            ce_[k]["q_clean_status"].startswith("same map Psi") for k in range(2, 8)))
recp.begin("main", state(903))
lf2_ = [1, 1, 1, 0, 1, 1, 0]                                # re-formed, kept once (same L), a frozen -> re-formed switch
for k in range(7):
    uu = state(920 + k)
    recp.row(dict(k=k, u=uu, dup=0.01 * uu, dup_prev=None if k == 0 else 0.01 * uu, kappa=np.ones(SH[1:]) * 0.01,
                  rate=0.5, q_in=0.5, placeholder=int(k == 0), Lfresh=lf2_[k], net_on=0, dx=DX,
                  ent=dict(d=P.norm(0.01 * uu), q_phi=0.5, q_phi_uncapped=0.5)))
recp.end(False, "rate")
recp.confirm(dict(t=0.0, u=u0, um=u0, uq=u0, f=u0, fm=u0, fq=u0, Jf=u0), dict(u=u0), False, True, 0.2)
cf_ = {int(c_["k"]): c_ for c_ in recp.cand if c_["kind"] == "three"}
check("cross-L fix (full-step attempt, Lfresh 1,1,1,0,1,1,0): clean at 2 (Psi), 3 (same L), 5 (Psi), 6 (same L); "
      "missing at 1 (pass 1) and 4 (frozen -> re-formed switch): %s" % {k: cf_[k]["q_clean"] for k in sorted(cf_)},
      [cf_[k]["q_clean"] is not None for k in range(1, 7)] == [False, True, True, False, True, True])
src_ = open(R3.__file__, encoding="utf-8").read()
check("cross-L fix, run time: both pass loops (pieces _onestep_1d_solve, full steps _passes_g7) decide by "
      "v21_cross_l (no 'Lpt is u' / 'Lpoint is u' cross-L test left)", src_.count("v21_cross_l(it, fresh_, fresh_prev_)")
      == 2 and "bool(it == 0 or Lpt is u)" not in src_ and "(it == 0 or self.Lpoint is u)" not in src_)
check("the attempt draw is UNCHANGED (data generation out of scope): the cross-L attempt pass 1 is still offered on "
      "today's q (k %s offered)" % sorted(ca), 1 in ca)

# ---- items 4-5: the gate on the clean q and the Picard-floor drop
fl_ = NM.FLOOR_DROP_FACTOR * NM.PICARD_FLOOR
base_sc = dict(q_clean=0.5, q_in_clean=0.5, nd=10 * fl_, nu=1.0)
cases_f = [(dict(base_sc), True), (dict(base_sc, q_clean=None, q_in_clean=None), False),
           (dict(base_sc, q_clean=0.2, q_in_clean=0.2), False), (dict(base_sc, q_clean=0.2001, q_in_clean=0.2001), True),
           (dict(base_sc, q_clean=float("nan"), q_in_clean=float("nan")), False), (dict(base_sc, q_clean=4.0), True),
           (dict(base_sc, nd=fl_ * 2.0, nu=2.0), False), (dict(base_sc, nd=fl_ * 2.0 * 1.0001, nu=2.0), True)]
got_f = [V.train_filter(sc_)[0] for sc_, _w in cases_f]
check("items 4-5 train_filter: no clean q -> out; min(1, q_clean) <= 0.2 -> out (0.2 out, 0.2001 in, NaN out, 4 in); "
      "|d_k| / nu <= %g x %g -> out (boundary out, 1.0001 x in): %s" % (NM.FLOOR_DROP_FACTOR, NM.PICARD_FLOOR, got_f),
      got_f == [w_ for _s, w_ in cases_f])
tally = {}
sel_all, nr_all = TR.select(root, ["train", "select"], "y_fd_tight", tally=tally)
check("items 2-5 on the written records: every selected record has a clean q, an open gate on it and is above the floor; "
      "the excluded are counted per reason %s; no k = 1 piece record (always cross-L: L refreshed after pass 0) and no "
      "attempt (L re-formed every pass) is selected" % tally,
      sel_all and all(V.train_filter(s_)[0] for _f, s_ in sel_all) and sum(tally.values()) + len(sel_all) == nr_all
      and any(k_.startswith("no clean q | piece | kband 0") for k_ in tally) and not any(s_["v2kind"] == "piece" and int(s_["k"]) == 1 for _f, s_ in sel_all)
      and not any(s_["v2kind"] == "att" for _f, s_ in sel_all))

# ---- item 7: the four constants are stored as scalars and broadcast at load: X == the old 23-field version, byte for byte
slot1 = next(s for s in slots if s["sc"]["v2kind"] == "piece" and s["sc"].get("q_in_clean") is not None)
rr1 = D.read_row(slot1["file"])
cc1 = D.load_ctx(os.path.join(spool, slot1["ctx"]))
x19c, raw4c, sc1, sd1 = V.features_of(rr1, cc1, GAMMA, slot1["sc"]["q_in"])
refc, _sref = Fe.pass_channels(rr1["dup"], rr1["dup_prev"], rr1["u"], cc1["u0"], rr1["kappa"], GAMMA, rr1["h"],
                               tuple(rr1["dx"]), cons, rate=slot1["sc"]["q_in_clean"], xp=np)
minec = TR.x_of({"x19": V.cast32(x19c), "raw4_clean": V.raw_of(rr1, GAMMA, slot1["sc"]["q_in_clean"])}, cons, "clean")
idx = np.array([2, 0, len(sel) - 1])
old23 = []
for i_ in idx:
    with np.load(sel[int(i_)][0]) as z:
        old23.append(TR.x_of(z, consts))
check("item 7: the clean-q x (19 stored channels + 4 scalars broadcast) == features.pass_channels(..., consts, rate = "
      "q_in_clean) cast to float32 byte for byte; the memmap X23[index array] == the stacked 23-field arrays byte for "
      "byte (%s channels on disk)" % X_.base.shape[1],
      np.array_equal(minec, refc.astype(np.float32)) and minec.tobytes() == refc.astype(np.float32).tobytes()
      and X_[idx].tobytes() == np.stack(old23).tobytes() and X_.base.shape[1] == 19)

# ---- item 1: the q-free normalisation (train-only sigma) and its inverse at RUN TIME (rhem3._nn2_corr), round trip
with np.load(sel[0][0]) as z:
    t_q = np.asarray(z["y_fd_tight"], dtype=np.float64)
    sd_r, s_r = np.asarray(z["sd"]), np.asarray(z["s"])
    u_m = np.asarray(z["ustar_minus_u"], dtype=np.float64)
tt_ = sum(np.sum(np.asarray(np.load(f_)["y_fd_tight"], dtype=np.float64).reshape(5, -1) ** 2, axis=1) for f_, _s in sel)
n_ = sum(int(np.prod(np.load(f_)["y_fd_tight"].shape[1:])) for f_, _s in sel)
sig_sel = TR.sigma_of(sel_all, "y_fd_tight")
check("item 1 sigma = the per-field rms of the q-free target over the TRAIN records only (%s); a set incl. select gives "
      "another sigma; s_legacy / sd = max(q_in, 1e-3) (q-free sd from the same builder)" % np.round(sig, 4),
      np.allclose(sig, np.sqrt(tt_ / n_), rtol=1e-12, atol=0) and not np.allclose(sig, sig_sel, rtol=1e-9, atol=0)
      and np.allclose(s_r / sd_r, max(float(sel[0][1]["q_in"]), 1e-3), rtol=1e-14, atol=0))
tn = TR.target_norm_of(sig)
_xr, s_run = Fe.pass_channels(rr1["dup"], rr1["dup_prev"], rr1["u"], cc1["u0"], rr1["kappa"], GAMMA, rr1["h"],
                              tuple(rr1["dx"]), cons, rate=0.37, xp=np, target_norm=tn)
_xl, s_leg = Fe.pass_channels(rr1["dup"], rr1["dup_prev"], rr1["u"], cc1["u0"], rr1["kappa"], GAMMA, rr1["h"],
                              tuple(rr1["dx"]), cons, rate=0.37, xp=np)
check("item 1 run-time scale s = sigma x max|d_k| per field, q-free (rate 0.37 changes the legacy s by 0.37, not this "
      "one); the inputs x are unchanged by target_norm",
      np.allclose(s_run, sig * sd1, rtol=1e-15, atol=0) and np.allclose(s_leg, 0.37 * sd1, rtol=1e-15, atol=0)
      and np.array_equal(_xr, _xl))


class _FakeScheme:
    """the attributes rhem3.RHEM3._nn2_corr touches: the production method runs on them unchanged"""

    def __init__(self, net, y):
        self.pass_net, self.p, self._y = net, P(), y
        self.fields = types.SimpleNamespace(g=GAMMA, dx=tuple(rr1["dx"]))
        self.cnt = types.SimpleNamespace(d={"n_MAC": 0})

    def kappa(self, u):
        return rr1["kappa"]

    def _feat(self, fn, key=None):
        return fn()

    def _nn(self, net, x):
        self.x_seen = x
        return self._y

    def _V(self, *a):
        pass


Ytr = (t_q / sig[:, None, None, None])                       # the trained target of record sel[0] (training units)
net_v21 = types.SimpleNamespace(meta=dict(features_version=Fe.FEATURES_VERSION, consts=[list(cons[0]), list(cons[1])],
                                          macs_per_point=2592, target_norm=tn))
fk = _FakeScheme(net_v21, Ytr)
rrk, cck, sdk, rk = rr1, cc1, sd1, slot1                    # a drawn piece pass with a clean q
c_run = R3.RHEM3._nn2_corr(fk, rrk["dup"], rrk["dup_prev"], rrk["u"], cck["u0"], rrk["h"], rk["sc"]["q_in_clean"])
check("item 1 round trip through the PRODUCTION run-time path (rhem3._nn2_corr with a v2.1 manifest): a net that outputs "
      "the trained target y = t / sigma gives c_k = sigma max|d_k| y == t max|d_k| (the q-free target x its scale)",
      np.allclose(c_run, (Ytr * sig[:, None, None, None]) * sdk[:, None, None, None], rtol=1e-14, atol=0)
      and np.allclose(Ytr * sig[:, None, None, None], t_q, rtol=1e-14, atol=0))
net_leg = types.SimpleNamespace(meta=dict(features_version=Fe.FEATURES_VERSION, consts=[list(cons[0]), list(cons[1])],
                                          macs_per_point=549))
fl2 = _FakeScheme(net_leg, Ytr)
c_leg = R3.RHEM3._nn2_corr(fl2, rrk["dup"], rrk["dup_prev"], rrk["u"], cck["u0"], rrk["h"], 0.37)
_xx, s_l2 = Fe.pass_channels(rrk["dup"], rrk["dup_prev"], rrk["u"], cck["u0"], rrk["kappa"], GAMMA, rrk["h"],
                             tuple(rrk["dx"]), cons, rate=0.37, xp=np)
check("old entry point: a manifest WITHOUT target_norm (nets A / B / v1) takes rhem3's unchanged path: c = max(q, 1e-3) "
      "max|d_k| y, bit for bit", np.array_equal(c_leg, s_l2[:, None, None, None] * Ytr))
fl3 = _FakeScheme(net_v21, Ytr)
fl3.pass_net = types.SimpleNamespace(meta=dict(net_v21.meta, target_norm={"rule": "bogus", "sigma": [1] * 5}))
try:
    R3.RHEM3._nn2_corr(fl3, rrk["dup"], rrk["dup_prev"], rrk["u"], cck["u0"], rrk["h"], 0.37)
    bad_rule = False
except ValueError:
    bad_rule = True
check("item 1: an unknown target_norm rule is refused at run time (units are a contract)", bad_rule)

# ---- item 8: splits on written records (a held-out rung written too)
summ5 = V.write_run(rs, rec, root, os.path.join(TMP, "tcache5"), "TGV16", 5, "out", 1.0, dict(toy=True),
                    log=lambda *_: None)
allr = list(V.iter_records(root, list(NM.SPLITS)))
by_sp = {}
for f_, s_ in allr:
    by_sp.setdefault(s_["split"], []).append((f_, s_))
files_ = [f_ for f_, _s in allr]
rungs = {sp: set((s_["case"], int(s_["N"])) for _f, s_ in v) for sp, v in by_sp.items()}
times = {sp: set(int(s_["third"]) for _f, s_ in v) for sp, v in by_sp.items()}
check("item 8 splits on written records: 4 splits, no file in two; train / select rungs never in a test; test_both = "
      "held-out rung AND the last third; select = training rungs' last third only: %s" % {k: len(v) for k, v in by_sp.items()},
      set(by_sp) == set(NM.SPLITS) and len(files_) == len(set(files_))
      and not ((rungs["train"] | rungs["select"]) & (rungs["test_rung"] | rungs["test_both"]))
      and times["test_both"] == {2} and times["select"] == {2} and 2 not in times["train"] | times["test_rung"]
      and all(int(s_["N"]) in NM.HOLDOUT_RUNGS["TGV16"] for sp in ("test_rung", "test_both") for _f, s_ in by_sp[sp]))
check("item 9: the fit uses train, early stopping select only; evalnets scores the test splits only (never select)",
      NM.FIT_SPLIT == "train" and NM.STOP_SPLIT == "select" and set(NM.SCORED_SPLITS) == {"test_both", "test_rung"}
      and NM.HEADLINE_TEST == "test_both")

# ---- item 10: ONE score function, identical numbers for identical inputs across nets (legacy and v2.1 specs)
test_recs = [x for x in allr if x[1]["split"] in NM.SCORED_SPLITS]
rq = np.random.default_rng(21)
want_p = {}
for f_, s_ in test_recs:
    if TR.usable(s_, "y_fd_tight"):
        with np.load(f_) as z:
            t_ = np.asarray(z["y_fd_tight"], dtype=np.float64)
            key_ = np.asarray(z["x19"], dtype=np.float32).tobytes()
            want_p[key_] = (t_ + 0.3 * rq.standard_normal(t_.shape) * np.std(t_), np.asarray(z["s"]) / np.asarray(z["sd"]))


def lookup_predict(kind):
    def pr(X):
        out = []
        for x_ in np.asarray(X):
            p_, f_leg = want_p[np.ascontiguousarray(x_[:19]).tobytes()]
            out.append(p_ / (sig if kind == "v21" else f_leg)[:, None, None, None])
        return np.stack(out)
    return pr


nets_ = {"v21_a": TR.net_spec(lookup_predict("v21"), consts, "clean", tn),
         "v21_b": TR.net_spec(lookup_predict("v21"), consts, "clean", tn),
         "legacy": TR.net_spec(lookup_predict("leg"), cons, "legacy")}
evx = TR.ev_tables(nets_, test_recs, ["y_fd_tight"])
ta, tb, tl = (evx["tables"][k]["y_fd_tight"] for k in ("v21_a", "v21_b", "legacy"))
same_ab = ta == tb
close_l = set(ta) == set(tl) and all(
    ta[g][w]["n"] == tl[g][w]["n"] and (ta[g][w]["n"] == 0 or (abs(ta[g][w]["EV0"] - tl[g][w]["EV0"]) < 1e-12
                                                               and abs(ta[g][w]["EVm"] - tl[g][w]["EVm"]) < 1e-12))
    for g in ta for w in ta[g])
gk = list(ta)
check("item 10 one score: two v2.1 nets with identical outputs -> identical tables; a legacy net (own consts, q_in, own "
      "scale s) predicting the SAME q-free correction -> the same n, EV0 and EVm in every group (|diff| < 1e-12): %d "
      "groups, all test splits, per kind and per clean-q band, centred and uncentred" % len(gk),
      same_ab and close_l and gk and all(g.split("|")[0] in NM.SCORED_SPLITS for g in gk)
      and any(g.split("|")[-1].startswith("q(") for g in gk)
      and all("EV0" in ta[g]["weight_w"] and "EVm" in ta[g]["weight_w"] for g in gk))
att_rows = [g for g in gk if g.endswith("|att") or "|att|" in g]
check("review BLOCKER: every kind and every clean-q band of every scored (split, case, rung) has a row; the full-step "
      "('att') rows exist with n = 0 and EV 'not recorded' (no full-step record has a clean q under L re-formed every "
      "pass): %d att rows" % len(att_rows),
      att_rows and all(ta[g]["weight_w"]["n"] == 0 and ta[g]["weight_w"]["EV0"] is None for g in att_rows)
      and all(any(g.endswith("|piece|" + NM.q_band_label(i)) for g in gk) for i in range(len(NM.Q_BANDS))))
kc = TR.kind_counts(sel)
check("review BLOCKER: the fit set's counts per kind (and per k band / L index) are recorded: %s" % {
    k_: v_["n"] for k_, v_ in kc.items()}, kc["att"]["n"] == 0 and kc["piece"]["n"] == len(sel)
      and sum(kc["piece"]["per_k_band"].values()) == len(sel))


class _FakeSub:
    """the attributes rhem3.RHEM3._subnet_pass touches (the production method runs on them unchanged)"""

    def __init__(self, net, crossL):
        self.pass_net, self.p, self._v21_crossL = net, P(), crossL
        self.o = {"pass_gate": 0.2}
        self.subnet = {"n_gate_off": 0, "n_pass": 0, "n_nonfinite": 0}
        self.piece_log = None
        self.called = 0

    def _V(self, *a):
        pass

    def _nn2_corr(self, d, d_prev, u, un, h, q_in):
        self.called += 1
        return 0.1 * d


dd_ = 0.01 * state(950)
runs_ = {}
for lab_, net_ in (("v21", net_v21), ("legacy", net_leg)):
    for cl_ in (True, False):
        fs = _FakeSub(net_, cl_)
        out_ = R3.RHEM3._subnet_pass(fs, dd_, P.norm(dd_), 0.5, 0.02 * dd_, 0.02 * dd_, P.norm(0.02 * dd_), False,
                                     state(951), u0, 0.2, {"n_net": 0, "n_nonfinite": 0})
        runs_[(lab_, cl_)] = (bool(out_[3]), fs.called)
check("review MAJOR, run time (production rhem3._subnet_pass): a v2.1 net is NOT applied on a pass right after an L "
      "refresh (no clean q) and IS applied on a same-L pass; a legacy net is applied in both (unchanged): %s" % runs_,
      runs_ == {("v21", True): (False, 0), ("v21", False): (True, 1), ("legacy", True): (True, 1),
                ("legacy", False): (True, 1)} and R3._is_v21_net(net_v21) and not R3._is_v21_net(net_leg))
check("item 10: the population is the SAME for every net (one skip count per reason): %s" % evx["skipped"]["y_fd_tight"],
      bool(evx["skipped"]["y_fd_tight"]) and all(ta[g]["weight_1"]["n"] == tl[g]["weight_1"]["n"] for g in ta))
try:
    TR.ev_tables({"bad": (lambda X: X, cons)}, test_recs, ["y_fd_tight"])
    tup_ok = False
except ValueError:
    tup_ok = True
check("item 10: a net without a declared q input / output scale (the old tuple) is refused", tup_ok)

# ---- item 11: the loss share per (kind, clean-q band)
wz = (w_ / w_.mean()).astype(np.float32)
shz = TR.loss_share(Y_, None, wz, [s_ for _f, s_ in sel])
direct = {}
for i_, (_f, s_) in enumerate(sel):
    g_ = "%s|%s" % (s_["v2kind"], NM.q_band_label(NM.q_band(s_["q_clean"])))
    direct[g_] = direct.get(g_, 0.0) + float(wz[i_]) * float(np.sum(np.asarray(Y_[i_], dtype=np.float64) ** 2))
tot_d = sum(direct.values())
check("item 11 loss share per kind x clean-q band (zero net = the targets' own weighted loss): == the direct sums, total "
      "1: %s" % {g: round(v["share"], 4) for g, v in shz.items()},
      set(shz) == set(direct) and abs(sum(v["share"] for v in shz.values()) - 1.0) < 1e-12
      and all(abs(shz[g]["share"] - direct[g] / tot_d) < 1e-12 for g in shz))

# ================================================================================================ 7. driver: task graph
import n2v2 as N2  # noqa: E402
cfg = N2.task_config("PY")
Tk = {t["id"]: t for t in cfg["tasks"]}
check("task graph: seed -> floorprobe -> gen_out (gate) -> train_out -> gen_in -> train_in -> evalnets (after "
      "train_out, ~train_in) -> report (~evalnets)",
      sorted(Tk) == sorted(["seed", "floorprobe:KHr_64", "floorprobe:TGVL_64", "gen_out:KHr_64", "gen_out:TGVL_64",
                            "train_out", "gen_in:KHr_64", "gen_in:TGVL_64", "train_in", "evalnets", "report"])
      and Tk["floorprobe:KHr_64"]["deps"] == ["seed"]
      and Tk["gen_out:KHr_64"]["deps"] == ["floorprobe:KHr_64"] and Tk["gen_out:KHr_64"].get("gate")
      and sorted(Tk["train_out"]["deps"]) == ["gen_out:KHr_64", "gen_out:TGVL_64"]
      and Tk["gen_in:TGVL_64"]["deps"] == ["train_out"] and sorted(Tk["train_in"]["deps"]) == ["gen_in:KHr_64", "gen_in:TGVL_64"]
      and Tk["evalnets"]["deps"] == ["train_out", "~train_in"] and Tk["report"]["deps"] == ["~evalnets"])
check("every task type has a declared memory; v1's net resolver names the v2 nets",
      all(t["type"] in cfg["declared_mib"] for t in cfg["tasks"]) and N2.N.NAME == {"out": "n2v2_out", "in": "n2v2_in"}
      and N2.N.model_dir("out").endswith(os.path.join("models", "n2v2_out")))
check("A6 the preset is a config value (g10s default, g10 allowed) and names the arms: %s / %s" % (NM.ARM_PLAIN, NM.ARM_NET),
      NM.PRESET == "g10s" and NM.ARM_PLAIN == "g10s_plain" and "g10" in NM.PRESETS_ALLOWED and
      subprocess.run([sys.executable, "-B", "-c", "import n2v2_names as M; print(M.ARM_NET)"], cwd=HERE,
                     env=dict(os.environ, N2V2_PRESET="g10"), capture_output=True, text=True).stdout.strip() == "g10_net")
N2.N.wjson(N2.gen_marker("out", "TGV16", 6), dict(summ, case="TGV16", N=6, phase="out", kind="completed"))
os.makedirs(os.path.dirname(N2.floor_json("TGV16")), exist_ok=True)
shutil.copy(fp, N2.floor_json("TGV16"))
rc_rep = N2.report(None)
rep_txt = open(os.path.join(N2.N.out_eval(), "md", "N2V2_REPORT.md")).read()
check("report on a real write_run summary + a floor json (dry run 28498041 crashed on the totals row): rc %s" % rc_rep,
      rc_rep == 0 and "| out | TGV16 | 6 |" in rep_txt and "TGV16: floor" in rep_txt)
check("the ladders are v1's (KH 8 rungs, TGV 7) and the held-out rungs are on them",
      N2.ladder("KHr_64") == [100, 80, 65, 50, 40, 33, 25, 20] and N2.ladder("TGVL_64") == [80, 65, 50, 40, 33, 25, 20]
      and all(n in N2.ladder(c) for c in ("KHr_64", "TGVL_64") for n in NM.HOLDOUT_RUNGS[c]))

# ================================================================================================ 8. job inputs (Sanaa 10 Nov)
# ruling 1: the records root is a required job input (no default, no fallback); ruling 2: g10p allowed, the label read
# from the data, refused on mismatch with the flag; the run manifest records the resolved paths and the data sha


def fake_root(root, preset="g10p", fmt=None, splits=("train", "select", "test_both"), sc_preset="same", n=2):
    for sp in splits:
        d = os.path.join(root, "out", sp, "KHr_64", "N0100")
        os.makedirs(d, exist_ok=True)
        for j in range(n):
            sc = dict(split=sp, case="KHr_64", N=100, v2kind="att", j=j)
            if sc_preset is not None:
                sc["preset"] = preset if sc_preset == "same" else sc_preset
            np.savez(os.path.join(d, "r_%d.npz" % j), x=np.zeros(2), _scalars=np.array(json.dumps(sc)))
        m = dict(format=fmt or NM.FORMAT, n_records=n, split=sp, case="KHr_64", N=100)
        if preset is not None:
            m["preset"] = preset
        with open(os.path.join(d, "meta.json"), "w") as fh:
            json.dump(m, fh)
    return root


def refused_with(fn, word):
    try:
        fn()
        return False
    except (V.InputRefused, N2.Refused) as ex:
        return word in str(ex)


IR = os.path.join(TMP, "inputs")
os.environ.pop("N2V2_RECORDS", None)
os.environ.pop("N2V2_PRESET", None)
check("ruling 1: records_root() refuses when N2V2_RECORDS is unset (no default)",
      refused_with(N2.records_root, "N2V2_RECORDS is not set"))
os.environ["N2V2_RECORDS"] = os.path.join(IR, "does_not_exist")
check("ruling 1: records_root() refuses a path that does not exist", refused_with(N2.records_root, "does not exist"))
src_n2v2 = open(os.path.join(HERE, "n2v2.py"), encoding="utf-8").read()
body = open(os.path.join(HERE, "n2v2_body.sh"), encoding="utf-8").read()
slurm = open(os.path.join(os.path.dirname(HERE), "n2v2.slurm"), encoding="utf-8").read()
rr_src = src_n2v2.split("def records_root():", 1)[1].split("\ndef ", 1)[0].split('"""')[-1]   # code only
check("ruling 1: no hard-coded data / output path left: records_root has no POOL/records_v2 fallback; the body has no "
      "default OUT / POOL / records / price root / comparison nets / sources and refuses each required input unset; the "
      "slurm header has no -o path",
      "records_v2" not in rr_src and "N.pool()" not in rr_src and "/orcd/pool" not in body and "N2SF_PRICE_ROOT=" not in body
      and "run_ltj2" not in body and "N2V2_OUT:-" not in body and "N2V2_POOL:-" not in body and
      "for v in N2V2_RECORDS N2V2_OUT N2V2_POOL N2V2_COMPARE_NETS" in body and '[ -d "$N2V2_RECORDS" ]' in body
      and "#SBATCH -o" not in slurm and "N2V2_PRESET:-g" not in body and "N2V2_RECORDS:-" not in body)
check("ruling 2: g10p is an allowed data label; the generator's own arms stay g10s / g10 (g10p data: nn2_data_v3)",
      "g10p" in NM.PRESETS_ALLOWED and "g10p" not in NM.GEN_PRESETS and
      subprocess.run([sys.executable, "-B", "-c", "import n2v2_names as M; print(M.PRESET)"], cwd=HERE,
                     env=dict(os.environ, N2V2_PRESET="g10p"), capture_output=True, text=True).stdout.strip() == "g10p")
r1 = fake_root(os.path.join(IR, "r1"))
a1 = V.data_inputs(r1)
a1b = V.data_inputs(r1)
check("ruling 2: the label is READ FROM THE DATA (g10p, %s); counts per split %s; the data manifest sha is stable (%s)"
      % (a1["preset_source"], a1["per_split"], a1["data_manifest_sha256"][:12]),
      a1["preset"] == "g10p" and a1["per_split"] == {"train": 2, "select": 2, "test_both": 2} and a1["n_folders"] == 3 and
      a1["data_manifest_sha256"] == a1b["data_manifest_sha256"] and a1["preset_source"].startswith("data"))
check("ruling 2: N2V2_PRESET=g10s against g10p data is REFUSED; N2V2_PRESET=g10p is accepted",
      refused_with(lambda: V.data_inputs(r1, env_preset="g10s"), "the data say g10p") and
      V.data_inputs(r1, env_preset="g10p")["preset"] == "g10p")
r2 = fake_root(os.path.join(IR, "r2"))
fake_root(os.path.join(IR, "r2x"), preset="g10s", splits=("train",))
shutil.copytree(os.path.join(IR, "r2x", "out", "train", "KHr_64", "N0100"), os.path.join(r2, "out", "train", "TGVL_64", "N0080"))
check("refused: records with two preset labels (one run reads ONE scheme's data)",
      refused_with(lambda: V.data_inputs(r2), "2 preset labels"))
check("refused: unlabelled data (a meta.json without preset)",
      refused_with(lambda: V.data_inputs(fake_root(os.path.join(IR, "r3"), preset=None)), "no preset label"))
check("refused: a label outside PRESETS_ALLOWED",
      refused_with(lambda: V.data_inputs(fake_root(os.path.join(IR, "r4"), preset="g99")), "not allowed"))
check("refused: a record's scalars naming another preset than its meta.json",
      refused_with(lambda: V.data_inputs(fake_root(os.path.join(IR, "r5"), sc_preset="g10s")), "record r_0 says"))
check("refused: another record format",
      refused_with(lambda: V.data_inputs(fake_root(os.path.join(IR, "r6"), fmt="n2v2-record-3")), "record format"))
r7 = fake_root(os.path.join(IR, "r7"))
os.remove(os.path.join(r7, "out", "select", "KHr_64", "N0100", "r_1.npz"))
check("refused: a record file missing", refused_with(lambda: V.data_inputs(r7), "r_1.npz missing"))
os.makedirs(os.path.join(IR, "empty"))
check("refused: an empty records root (outofloop); allow_empty (plan full) passes with no label",
      refused_with(lambda: V.data_inputs(os.path.join(IR, "empty")), "holds no finished") and
      V.data_inputs(os.path.join(IR, "empty"), allow_empty=True)["preset"] is None)
r8 = fake_root(os.path.join(IR, "r8"))
s0 = V.data_inputs(r8)["data_manifest_sha256"]
np.savez(os.path.join(r8, "out", "train", "KHr_64", "N0100", "r_1.npz"), x=np.zeros(2),
         _scalars=np.array(json.dumps(dict(split="train", case="KHr_64", N=100, v2kind="piece", j=1, preset="g10p"))))
s1 = V.data_inputs(r8)["data_manifest_sha256"]
with open(os.path.join(r8, "out", "train", "KHr_64", "N0100", "meta.json"), "a") as fh:
    fh.write(" ")
s2 = V.data_inputs(r8)["data_manifest_sha256"]
check("the data manifest sha changes with a record's scalars and with a meta.json byte", len({s0, s1, s2}) == 3)
# the job step `n2v2.py inputs` -> RUN_MANIFEST.json, and the resume guard
import io  # noqa: E402
import contextlib  # noqa: E402
os.environ["N2V2_RECORDS"] = r1
os.environ["N2V2_COMPARE_NETS"] = "none"
os.environ.pop("N2V2_PLAN", None)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_in = N2.main(["inputs"])
man = json.load(open(N2.run_manifest_path()))
check("`n2v2.py inputs`: rc 0, RUN_MANIFEST.json in N2V2_OUT with the resolved records / out / pool / models paths, the "
      "data's label g10p, the data manifest sha, the plan; the last stdout line is N2V2_DATA_PRESET=g10p (rc %s)" % rc_in,
      rc_in == 0 and man["data"]["preset"] == "g10p" and man["paths"]["records_resolved"] == os.path.realpath(r1) and
      man["paths"]["out"] == os.path.realpath(os.environ["N2SF_OUT"]) and man["paths"]["pool"] ==
      os.path.realpath(os.environ["N2SF_POOL"]) and man["data"]["data_manifest_sha256"] == a1["data_manifest_sha256"] and
      man["plan"] == "outofloop" and man["paths"]["compare_nets"] == {} and
      buf.getvalue().strip().splitlines()[-1] == "N2V2_DATA_PRESET=g10p")
os.environ["N2V2_PRESET"] = "g10s"
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    rc_mis = N2.main(["inputs"])
os.environ.pop("N2V2_PRESET")
np.savez(os.path.join(r1, "out", "train", "KHr_64", "N0100", "r_0.npz"), x=np.ones(2),
         _scalars=np.array(json.dumps(dict(split="train", case="KHr_64", N=100, v2kind="att", j=7, preset="g10p"))))
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    rc_chg = N2.main(["inputs"])
os.environ["N2V2_RECORDS"] = r8
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    rc_oth = N2.main(["inputs"])
check("refused (rc 2): flag/data label mismatch %s; data changed under the same run %s; another records root for the "
      "same run %s" % (rc_mis, rc_chg, rc_oth), rc_mis == 2 and rc_chg == 2 and rc_oth == 2)
os.remove(N2.run_manifest_path())
cfo = N2.task_config("PY", plan_="outofloop")
check("plan outofloop (default): train_out -> evalnets -> report only (no seed / gen / in-loop round); N2V2_PLAN checked",
      [t["id"] for t in cfo["tasks"]] == ["train_out", "evalnets", "report"] and cfo["tasks"][1]["deps"] == ["train_out"]
      and N2.plan() == "outofloop" and refused_with(lambda: (os.environ.__setitem__("N2V2_PLAN", "x"), N2.plan()), "N2V2_PLAN"))
os.environ.pop("N2V2_PLAN", None)
keep_p = NM.PRESET
NM.PRESET = "g10p"
g_ref = refused_with(N2.gen_preset_ok, "no arm in this generator")
NM.PRESET = keep_p
check("the generator refuses a g10p preset (its arms are g10s / g10 only)", g_ref)
BASH = shutil.which("bash")
if BASH and os.name != "nt":
    def body_rc(**kw):
        e = {k: v for k, v in os.environ.items() if not k.startswith("N2V2_")}
        e.update(S5_CODE_ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))), **kw)
        r = subprocess.run([BASH, os.path.join(HERE, "n2v2_body.sh")], env=e, capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout
    b1 = body_rc(N2V2_OUT=os.path.join(TMP, "bo"), N2V2_POOL=os.path.join(TMP, "bp"), N2V2_COMPARE_NETS="none")
    b2 = body_rc(N2V2_RECORDS=os.path.join(IR, "nope"), N2V2_OUT=os.path.join(TMP, "bo"), N2V2_POOL=os.path.join(TMP, "bp"),
                 N2V2_COMPARE_NETS="none")
    b3 = body_rc(N2V2_RECORDS=r8, N2V2_OUT=os.path.join(TMP, "bo"), N2V2_POOL=os.path.join(TMP, "bp"),
                 N2V2_COMPARE_NETS="x=" + os.path.join(IR, "nope"))
    check("the job body refuses (exit 2, before anything runs): N2V2_RECORDS unset %s; records path missing %s; a "
          "comparison net dir missing %s" % (b1[0], b2[0], b3[0]),
          b1[0] == 2 and "N2V2_RECORDS is not set" in b1[1] and b2[0] == 2 and "does not exist" in b2[1] and b3[0] == 2
          and not os.path.exists(os.path.join(TMP, "bo")))
else:
    print("SKIP the body refusal check (no POSIX bash here; the ORCD dry run runs it)")
os.environ.pop("N2V2_RECORDS", None)
os.environ.pop("N2V2_COMPARE_NETS", None)

KEEP = os.environ.get("N2V2_KEEP_RECORDS_TO")                 # speed fix B's bit-identity test reads these records
if KEEP:
    if os.path.exists(KEEP):
        print("N2V2_KEEP_RECORDS_TO=%s exists: not overwritten" % KEEP)
    else:
        shutil.copytree(root, KEEP)
        print("records kept for test_n2v2_fit_overlap.py: %s" % KEEP)
shutil.rmtree(TMP, ignore_errors=True)
n_bad = sum(1 for _n, ok in OK if not ok)
print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
sys.exit(1 if n_bad else 0)
