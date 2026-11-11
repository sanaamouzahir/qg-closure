"""n2d3.py -- the driver of the NN2 data v3 generation (spec experiments/S5_3d/spec/NN2_DATA_V3_spec.md).
Every sampled time step is INDEPENDENT: it starts from the exact reference history at its own time (run_ltj2's smooth-flux
reference record, READ ONLY, continued by its own step RK3 at h_RK3/4), runs the g10p full-dt attempt and the fallback
tree under the Collector (n2d3_core: at most 10 useful passes, full attempt first), solves one target per solve, writes
the records, and is marked done.  Thin: the case, smooth flux, scheme wiring = the phase-1 driver g10p.py (wire,
make_scheme), unchanged.  All numerics of the data: n2d3_core.py; every number: n2d3_names.py.
Commands
  python -B n2d3.py plan [--which pilot|reduced|full]       the sampling table and totals (no jax; default reduced)
  python -B n2d3.py makeplan --map-dir D                    freeze the useful-iteration map into plan/plan_map_steps.csv
  <jax py> -B n2d3.py lane --case C --which pilot|full|reduced|all [--diag-both]   every planned step of case C (resumable)
  <jax py> -B n2d3.py smoke                                 ONE pilot step (KH N 100, step 33) end to end + diag
  <jax py> -B n2d3.py toy16 --out O                         CPU dry run: the 16^3 wiring case through the same path
  python -B n2d3.py assemble [--root R]                     the trainer's layout (hard links) + meta.json (no jax)
  python -B n2d3.py summary                                 tables (no jax)
  python -B n2d3.py queue --which W                         (re)build the shared work queue (no jax; at every job start)
  python -B n2d3.py pcount --which W                        P workers from the smoke's measured peak memory (no jax)
  <jax py> -B n2d3.py worker --case C --which W --wid i     one worker: claim groups (atomic rename) until the queue is empty
  <jax py> -B n2d3.py dummynet --out D [--label g10p]      TEST ONLY: a tiny untrained v2.1-format net (dry runs of the
                                                            net path; never a data net)
Environment: N2D3_OUT (results; nothing else is written), G10P_SRC_OUT / G10P_SRC_WORK (run_ltj2 OUT / WORK, read only;
the names of the phase-1 driver, which reads them), N2D3_NET (REQUIRED by every command that runs the scheme, merge
10 Nov: 'none' = plain g10p, or a v2.1 net checkpoint directory trained on g10p data -- the net then acts in full steps
and pieces (substep_net 'on'), and every record keeps d_k, c_k and the rates; refused on a preset label mismatch, rc 2); in-loop round
11 Nov: N2D3_NET_SHA256 pins the weights sha (refused on mismatch, rc 2), N2D3_V3_NET_STOP_READS 'D' (default, Sanaa's
ruling 11 Nov: with the net on the stop reads D = d + c) | 'd'; a net run's records are phase 'in', split <base>_loop).
Exit: the worst rc (0 ok, 1 a step failed, 2 net input refused, 5 smoke check, 7 disk)."""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                          # the stamped tree FIRST
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import n2d3_names as NM  # noqa: E402  (stdlib)
import n2d3_core as K  # noqa: E402  (numpy)

SMOKE = dict(case="KHr_64", N=100, step=33)              # a pilot step whose full attempt had useful passes in the map


def say(msg):
    print("[n2d3 %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def env(k):
    v = os.environ.get(k)
    if not v:
        raise SystemExit("n2d3: %s is not set" % k)
    return v


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ plan (no jax)
def plan(a):
    pl = K.plan_list(a.which)
    tab = {}
    for r in pl:
        tab.setdefault((r["case"], r["N"]), []).append(r)
    print("| case | N | dt/h_RK3 | steps | full-first steps | train | select | test_rung | test_both | map useful (full / piece) | "
          "map records at <= 10 per step | step indices |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (c, N), rs in sorted(tab.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        sp = {k: sum(1 for r in rs if r["split"] == k) for k in ("train", "select", "test_rung", "test_both")}
        capf = sum(min(NM.BUDGET, r["map_full"]) for r in rs)
        capt = sum(min(NM.BUDGET, r["map_tot"]) for r in rs)
        print("| %s | %d | %.4g | %d | %d | %d | %d | %d | %d | %d / %d | %d (full %d, pieces %d) | %s |" % (
            c, N, K.M_of(N), len(rs), sum(1 for r in rs if r["priority"] == "full"), sp["train"], sp["select"],
            sp["test_rung"], sp["test_both"], sum(r["map_full"] for r in rs), sum(r["map_piece"] for r in rs), capt, capf,
            capt - capf, " ".join(str(r["step"]) for r in sorted(rs, key=lambda r: r["step"]))))
    say("%s plan: %d steps (%s)" % (a.which, len(pl), {sp: sum(1 for r in pl if r["split"] == sp) for sp in
                                                         ("train", "select", "test_rung", "test_both")}))
    return 0


def makeplan(a):
    """freeze the map (laptop): --map-dir holds useful_iter_map_per_step.csv and useful_iter_map_rows.csv"""
    out = os.path.join(STUDY, "plan", NM.PLAN_CSV)
    rows = K.make_plan(os.path.join(a.map_dir, "useful_iter_map_per_step.csv"),
                       os.path.join(a.map_dir, "useful_iter_map_rows.csv"), out)
    say("plan file %s: %d map steps" % (out, len(rows)))
    return 0


# ------------------------------------------------------------------------------------------------ the reference history
class RefSweep:
    """the smooth-flux reference at any c of the window, IN MEMORY (nothing saved): the stored grid state of run_ltj2's
    record (every 100 h_RK3, read only) at or below c, continued by the reference's own step (RK3 at h_RK3/4) on this
    process's f.  The sweep keeps its position: requests in increasing c only march forward; a request behind the
    position, or past a later stored state, restarts from that stored state.  A fractional c (rungs 65, 33) branches off
    the integer level below it with ceil(4 r) equal substeps (<= h/4).  Record only: when the march passes a stored state
    it is compared with it (bit-exact or not)."""

    def __init__(self, case, rf_state, jax, jnp, np):
        from integrators.baseline import rk3 as RK
        self.case, self.rf_state, self.jnp, self.np = case, rf_state, jnp, np
        self.step = RK.make_rk3(case.prob._f, jit=jax.jit)
        self.c, self.u = None, None
        self.checks, self.n_sub, self.n_restart = {}, 0, 0

    def _stored(self, c):
        u = self.rf_state(int(c))
        if u is None:
            raise RuntimeError("n2d3: no stored reference state at c %d" % c)     # review 8: a sample error, not exit
        return self.jnp.asarray(self.np.asarray(u))

    def _goto(self, ci):
        s = 100 * (ci // 100)
        if self.c is None or self.c > ci or s > self.c:
            self.u, self.c = self._stored(s), s
            self.n_restart += 1
        h = self.case.h
        while self.c < ci:
            for _ in range(4):
                self.u = self.step(self.u, h / 4)
            self.n_sub += 4
            self.c += 1
            if self.c % 100 == 0 and str(self.c) not in self.checks:
                us = self.rf_state(self.c)
                if us is not None:
                    dm = float(self.np.max(self.np.abs(self.np.asarray(self.u) - self.np.asarray(us))))
                    self.checks[str(self.c)] = dict(max_abs_diff=dm, bit_exact=bool(dm == 0.0), rule="record only")

    def levels(self, cs):
        """{c: (u, provenance)} for every c of a group, in ONE forward sweep (sorted c; the march never goes back)"""
        return {c: self.at(c) for c in sorted(set(float(x) for x in cs))}

    def at(self, c):
        """(u at c, provenance string)"""
        ci = int(math.floor(float(c) + 1e-9))
        self._goto(ci)
        r = float(c) - ci
        if r < 1e-9:
            return self.u, "stored state c %d + %d h_RK3 of RK3 h/4" % (100 * (ci // 100), ci % 100)
        n = int(math.ceil(4.0 * r - 1e-9))
        sub = r * self.case.h / n
        u = self.u
        for _ in range(n):
            u = self.step(u, sub)
        self.n_sub += n
        return u, "stored state c %d + %d h_RK3 of RK3 h/4 + %d substeps of %.6g h_RK3" % (
            100 * (ci // 100), ci % 100, n, sub / self.case.h)


# ------------------------------------------------------------------------------------------------ the net input
_NET = {}


def net_in():
    """N2D3_NET, REQUIRED (no default): checked once per process by n2d3_core.net_input (label g10p, v2.1, sha);
    N2D3_NET_SHA256 (in-loop round, 11 Nov): when set, the weights sha256 must equal it (the job body requires it for a
    net outside the dry run)"""
    if "rec" not in _NET:
        _NET["rec"] = K.net_input(os.environ.get("N2D3_NET"), NM.PRESET, expect_sha=os.environ.get("N2D3_NET_SHA256"))
        if _NET["rec"]["net"] != "none":
            stop_reads_in()                                    # refused here, before any jax / reference work
        say("net input: %s" % (_NET["rec"]["net"] if _NET["rec"]["net"] == "none" else "%s (sha %s, data preset %s)" % (
            _NET["rec"]["net"], _NET["rec"]["net_weights_sha256"][:16], _NET["rec"]["net_preset"])))
    return _NET["rec"]


def make_scheme_net(G1, H, NJ, case, preset, rec):
    """the production scheme: no net -> the phase-1 driver's make_scheme (unchanged, the 86eeec09 data); a net -> the
    same wiring with the v2.1 net as pass net and substep_net 'on' (full steps and fallback pieces), stop rule option
    v3_net_stop_reads = the job input N2D3_V3_NET_STOP_READS (stop_reads_in; default 'D' = Sanaa's ruling of 11 Nov:
    with the net on, the floor / stop / reject read D = d + c; recorded per record)"""
    if rec["net"] == "none":
        return G1.make_scheme(H, NJ, case, preset)
    if "net" not in _NET:
        from ml3d.g7 import models as Mo
        _NET["net"] = Mo.load_net(rec["net"])
    sr = stop_reads_in()
    H._CUR.update(steps=None, substep_net="on", arm_opts={"preset": preset, "v3_net_stop_reads": sr})
    try:
        sch = NJ.scheme(case, opts={}, pass_net=_NET["net"])
    finally:
        H._CUR.update(substep_net="off")
    assert sch.o["preset"] == preset and sch.pass_net is _NET["net"] and sch.o["substep_net"] == "on", (sch.o["preset"],)
    assert sch.o["v3_net_stop_reads"] == sr, (sch.o["v3_net_stop_reads"], sr)
    return sch


STOP_READS_DEFAULT = "D"     # Sanaa's ruling (11 Nov, SETTLED): with the net on, the stop reads D = d + c


def stop_reads_in():
    """N2D3_V3_NET_STOP_READS (job input, default 'D' by Sanaa's ruling of 11 Nov): 'D' | 'd'; anything else refused"""
    v = (os.environ.get("N2D3_V3_NET_STOP_READS") or STOP_READS_DEFAULT).strip()
    if v not in ("D", "d"):
        raise K.NetRefused("n2d3: N2D3_V3_NET_STOP_READS=%r: 'D' (default, Sanaa 11 Nov) | 'd'" % v)
    return v


def dummynet(a):
    """TEST ONLY: a tiny untrained net in the v2.1 manifest format (g7 features, target_norm, consts, data preset label),
    for the dry run of the net path (wiring, label refusal); its corrections are meaningless"""
    import numpy as np
    from ml3d.g7 import models as Mo
    from integrators.scheme import rhem3 as R3
    net = Mo.build("N2", arch="tiny", cin=23, cout=5, d=3, seed=0, name="dummy_v21")
    meta = dict(features_version=R3.G7_FEATURES_VERSION, target_norm={"rule": "dmax", "sigma": [1.0e-3] * 5},
                consts=[np.zeros(4).tolist(), np.ones(4).tolist()], inputs=dict(preset=a.label), complete=True,
                test_only="n2d3 dummynet: untrained, for dry runs of the net path only")
    Mo.save_net(a.out, net, meta)
    say("dummy v2.1 net (label %s) -> %s" % (a.label, a.out))
    return 0


# ------------------------------------------------------------------------------------------------ jax side
def jax_side(toy=False):
    import g10p as G1
    L, H = G1.wire(toy=toy)
    import nnj as NJ
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.scheme import rhem3 as R3
    return G1, H, NJ, np, jax, jnp, R3


def provenance(H, ns, case, R3):
    rj = H.ref_json(ns.out, case.name)
    return dict(reference_record=rj, reference_record_sha256=sha_file(rj), tree=SI,
                tree_commit=(open(os.path.join(SI, "DEPLOY_COMMIT.txt")).read().split()[1]
                             if os.path.exists(os.path.join(SI, "DEPLOY_COMMIT.txt")) else None),
                rhem3_sha256=sha_file(R3.__file__), core_sha256=sha_file(K.__file__), names_sha256=sha_file(NM.__file__),
                driver_sha256=sha_file(os.path.abspath(__file__)),
                smooth_flux=dict((k, case.sfc.get(k)) for k in ("d_repr", "record_sha256", "start_sha256")))


class CaseCtx:
    """one process = one case (nnj.case_of): wiring, reference record, sweep, the per-sample step function"""

    def __init__(self, name, out, diag_both=False):
        self.G1, self.H, self.NJ, self.np, self.jax, self.jnp, self.R3 = jax_side()
        import jaxstats
        self.mem = jaxstats.peak_memory
        self.case = self.NJ.case_of(name, NM.WINDOW)
        if getattr(self.case, "sfc", None) is None:
            raise SystemExit("n2d3: the case is not on the smooth flux")
        ns = argparse.Namespace(out=env("G10P_SRC_OUT"), work=env("G10P_SRC_WORK"))
        rf, _rrec = self.H.load_ref(ns, self.case)
        self.grid = RefSweep(self.case, rf.state, self.jax, self.jnp, self.np)
        self.prov0 = provenance(self.H, ns, self.case, self.R3)
        self.fl = self.NJ.fields_of(self.case)
        self.out, self.diag_both = out, diag_both
        self.levels = {}

    def prepare(self, rows):
        """the reference levels of a group of samples by one forward sweep (kept in device memory for the group)"""
        t1 = time.perf_counter()
        cs = [c for r in rows for c in (r["c0"], r["c0"] + r["M"], r["c0"] + 2.0 * r["M"])]
        self.levels = self.grid.levels(cs)
        self.w_levels = time.perf_counter() - t1
        say("reference levels: %d in %.1f s (sweep restarts %d, RK3 substeps %d)" % (
            len(self.levels), self.w_levels, self.grid.n_restart, self.grid.n_sub))

    def do_step(self, pr):
        case, np, jax, jnp = self.case, self.np, self.jax, self.jnp
        M, h = pr["M"], case.h
        hist, srcs = [], []
        for c in (pr["c0"], pr["c0"] + M, pr["c0"] + 2.0 * M):
            u, src = self.levels[float(c)] if float(c) in self.levels else self.grid.at(c)
            hist.append(u)
            srcs.append(dict(c=c, source=src))
        prov = dict(self.prov0, history=srcs, wall_group_levels_s=getattr(self, "w_levels", None), net_input=net_in(),
                    sweep_checks=dict(self.grid.checks), device=str(jax.devices()[0]), job=os.environ.get("SLURM_JOB_ID"),
                    restart=os.environ.get("SLURM_RESTART_COUNT"), worker=os.environ.get("N2D3_WID"),
                    workers_sharing_gpu=os.environ.get("N2D3_P", "1"))
        G1, H, NJ = self.G1, self.H, self.NJ
        rec = net_in()
        K.run_step(pr, self.out, lambda: make_scheme_net(G1, H, NJ, case, NM.PRESET, rec),
                   lambda: G1.make_scheme(H, NJ, case, NM.PRESET),
                   hist, case.t0 + pr["c0"] * h, M * h, h, (lambda a: np.array(a, dtype=np.float64)), jnp.asarray, self.fl.g,
                   tuple(case.dx), self.R3.StepFail, kappa_fn=(lambda ts, u: ts.kappa(u)),
                   cfl_fn=(lambda u, hh: NJ.acfl(case, u, hh)), diag_both=self.diag_both, prov=prov,
                   block=jax.block_until_ready, log=say, mem_fn=self.mem, net=rec)


def run_lane(name, which, out, diag_both=False, only=None):
    """ONE process, the whole case in plan order (the smoke and single-lane runs)"""
    net_in()                                                   # refused before any jax / reference work
    cx = CaseCtx(name, out, diag_both)
    rows = [r for r in K.plan_list(which, [name]) if (only is None or r["sid"] in only)]
    rc, cnt = K.lane_loop(rows, out, cx.do_step, log=say)
    say("%s lane %s: %s, rc %d" % (name, which, cnt, rc))
    return rc


def qdir_of(out, which):
    return os.path.join(out, "queue_" + which)


def queue(a):
    """(re)build the work queue at a job (re)start (no jax): stale claims dropped, finished samples skipped"""
    out = env("N2D3_OUT")
    K.queue_build(qdir_of(out, a.which), K.plan_list(a.which), out, log=say)
    return 0


def worker(a):
    """one of the P worker processes: claims groups of its case (atomic rename), longest expected first, until empty"""
    out = env("N2D3_OUT")
    os.environ["N2D3_WID"] = str(a.wid)
    net_in()                                                   # refused before any jax / reference work
    cx = CaseCtx(a.case, out, a.diag_both)

    def run_group(g):
        rows = [r for r in g["rows"] if not K.step_done(out, r["sid"])]
        if not rows:
            return 0
        cx.prepare(rows)
        rc, cnt = K.lane_loop(rows, out, cx.do_step, log=say)
        cx.levels = {}
        say("group %s: %s rc %d" % (g["gid"], cnt, rc))
        return rc
    return K.worker_loop(qdir_of(out, a.which), a.case, a.wid, run_group, log=say)


def pcount(a):
    """P from the smoke's measured peak (DONE.json peak_memory) and the GPU's bytes_limit; prints 'P <n> <n_KH> <n_TGV>'
    (workers per case in proportion to the expected cost of the PENDING queue, each case >= 1 while it has work);
    exit 8 = the OOM preflight refuses (one sample does not fit)"""
    out = env("N2D3_OUT")
    pk = lim = None                 # the LARGEST measured peak of the smoke and of every step already done (10 Nov)
    for p in (glob.glob(os.path.join(out, "smoke", "steps", "*", "DONE.json")) +
              glob.glob(os.path.join(out, "steps", "*", "DONE.json"))):
        pm = (json.load(open(p)).get("peak_memory") or {})
        if pm.get("peak_bytes_in_use") is not None and (pk is None or pm["peak_bytes_in_use"] > pk):
            pk = pm["peak_bytes_in_use"]
        lim = pm.get("bytes_limit") or lim
    tg = os.environ.get("N2D3_GPU_TOTAL_GB")
    P, per, budget, why = K.choose_p(pk, lim, float(tg) if tg else None)
    if P == 0:
        say("OOM PREFLIGHT: %s" % why)
        print("P 0 0 0")
        return 8
    ov = os.environ.get("N2D3_P_OVERRIDE") or (str(NM.P_THROUGHPUT) if NM.P_THROUGHPUT else "")
    if ov:                          # 10 Nov: P by measured THROUGHPUT, never above the memory P (the OOM bound)
        say("P by memory %d; throughput choice %s -> P %d" % (P, ov, min(P, int(ov))))
        P = max(1, min(P, int(ov)))
    cost = {c: 0.0 for c in NM.CASES}
    for r in K.plan_list(a.which):
        if not K.step_done(out, r["sid"]):
            cost[r["case"]] += K.est_cost(r)
    tot = sum(cost.values())
    if tot <= 0:
        print("P %d 0 0" % P)
        return 0
    nk = int(round(P * cost["KHr_64"] / tot))
    nk = max(1 if cost["KHr_64"] > 0 else 0, min(nk, P - (1 if cost["TGVL_64"] > 0 else 0)))
    say("P %d workers (per worker %.1f GB, budget %.1f GB = %.0f %% of the GPU; %s); KH %d, TGV %d; expected single-worker "
        "sample time KH %.1f h, TGV %.1f h" % (P, per, budget, 100 * NM.GPU_FILL, why, nk, P - nk, cost["KHr_64"] / 3600,
                                               cost["TGVL_64"] / 3600))
    print("P %d %d %d" % (P, nk, P - nk))
    return 0


def nextcase(a):
    """the dynamic re-split (no jax): prints the case a free worker slot should take, or 'none'.  --running
    'KHr_64=2,TGVL_64=1' = the workers of each case still alive"""
    run = {}
    for kv in (a.running or "").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            run[k.strip()] = int(v)
    c = K.next_case(qdir_of(env("N2D3_OUT"), a.which), run)
    print(c or "none")
    return 0


def lane(a):
    return run_lane(a.case, a.which, env("N2D3_OUT"), diag_both=a.diag_both)


def smoke(_a):
    out = os.path.join(env("N2D3_OUT"), "smoke")
    sid = K.sample_id(SMOKE["case"], SMOKE["N"], SMOKE["step"])
    rc = run_lane(SMOKE["case"], "pilot", out, diag_both=True, only={sid})
    p = os.path.join(K.step_dir(out, sid), "DONE.json")
    if not os.path.exists(p):
        say("SMOKE FAIL: no DONE.json (%s)" % p)
        return max(rc, 5)
    dn = json.load(open(p))
    ok = [("the step ran (outcome %s)" % dn["outcome"], dn["outcome"] is not None),
          ("at most %d records (%d)" % (NM.BUDGET, dn["n_records"]), dn["n_records"] <= NM.BUDGET),
          ("every record file exists", all(os.path.exists(os.path.join(K.step_dir(out, sid), f)) for f in dn["records"])),
          ("solves logged (%d)" % len(dn["solves"]), len(dn["solves"]) >= 1)]
    if dn["records"]:
        sc = K.read_scalars(os.path.join(K.step_dir(out, sid), dn["records"][0]))
        ok.append(("record format %s, arrays %s" % (sc["format"], sc["_arrays"]), sc["format"] == NM.FORMAT and
                   {"x19", "raw4", "raw4_clean", "s", "sd", "y_fd_tight", "y_fd"} <= set(sc["_arrays"])))
    for k, v in ok:
        say("smoke: %s %s" % ("OK  " if v else "FAIL", k))
    return max(rc, 0 if all(v for _k, v in ok) else 5)


def toy16(a):
    """CPU dry run: the 16^3 wiring case (no smooth-flux record), in-process RK3 h/4 levels, two steps (M 1 and 6) through
    run_step, then assemble and summary on that output; N2D3_NET as in production ('none' or a checkpoint)"""
    rec = net_in()
    G1, H, NJ, np, jax, jnp, R3 = jax_side(toy=True)
    from integrators.baseline import rk3 as RK
    case = NJ.case_of("TGV16", 12)
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    fl = NJ.fields_of(case)
    rc = 0
    for M in (1, 6):
        lev = [case.u0]
        u = case.u0
        for _c in range(2 * M):
            for _ in range(4):
                u = step(u, case.h / 4)
            lev.append(u)
        pr = dict(case="TGV16", N=12, M=float(M), c_start=2 * M, c0=0.0, third=0, window=0, split="train",
                  sid="TGV16__M%02d" % M)
        try:
            K.run_step(pr, a.out, lambda: make_scheme_net(G1, H, NJ, case, NM.PRESET, rec),
                       lambda: G1.make_scheme(H, NJ, case, NM.PRESET),
                       (lev[0], lev[M], lev[2 * M]), case.t0, M * case.h, case.h, (lambda x: np.array(x, dtype=np.float64)),
                       jnp.asarray, fl.g, tuple(case.dx), R3.StepFail, kappa_fn=(lambda ts, u: ts.kappa(u)),
                       cfl_fn=(lambda u, hh: NJ.acfl(case, u, hh)), diag_both=True, prov=dict(toy="TGV16", net_input=rec),
                       block=jax.block_until_ready, log=say, net=rec)
        except Exception as ex:                                # noqa: BLE001
            rc = 1
            say("TOY16 M %d FAILED %s\n%s" % (M, ex, traceback.format_exc()))
    n, _g = K.assemble(a.out, os.path.join(a.out, "trainer_root"), log=say)
    say("TOY16 assembled %d records" % n)
    return rc


# ------------------------------------------------------------------------------------------------ no jax
def assemble(a):
    out = env("N2D3_OUT")
    K.assemble(out, a.root or os.path.join(out, "trainer_root"), log=say)
    return 0


def fmt(x, f="%.3g"):
    return (f % x) if isinstance(x, (int, float)) and math.isfinite(x) else "-"


def summary(_a=None):
    out = env("N2D3_OUT")
    dn = []
    for p in sorted(glob.glob(os.path.join(out, "steps", "*", "DONE.json"))):
        dn.append(json.load(open(p)))
    L = ["# NN2 data v3: generation summary (spec NN2_DATA_V3)", "",
         "Per (case, rung, split): sampled steps done, records kept (full attempt / pieces), records per step, dropped "
         "(no target root), target routes, walls per step (s), MB per record. Never pooled across cases or rungs.", "",
         "| case | N | split | steps | rec full | rec piece | rec/step | steps at budget | dropped | picard / newton | "
         "prod s | target s | records s | write wait s | MB/rec |", "|" + "---|" * 15]
    grp = {}
    for d in dn:
        p_ = d["plan"]
        grp.setdefault((p_["case"], int(p_["N"]), p_["split"]), []).append(d)
    for k in sorted(grp, key=lambda k: (k[0], -k[1], k[2])):
        ds = grp[k]
        nf = sum(d["kept"]["full"] for d in ds)
        npc = sum(d["kept"]["piece"] for d in ds)
        nrec = sum(d["n_records"] for d in ds)
        routes = {}
        for d in ds:
            for t in d["targets"].values():
                routes[str(t.get("route"))] = routes.get(str(t.get("route")), 0) + 1
        w = lambda key: sum(d["walls"].get(key, 0.0) for d in ds) / len(ds)            # noqa: E731
        L.append("| %s | %d | %s | %d | %d | %d | %s | %d | %d | %d / %d | %s | %s | %s | %s | %s |" % (
            k[0], k[1], k[2], len(ds), nf, npc, fmt(nrec / len(ds)), sum(1 for d in ds if d["n_records"] >= NM.BUDGET),
            sum(d["n_dropped"] for d in ds), routes.get("picard_psi", 0),
            sum(v for r, v in routes.items() if r.startswith("newton")), fmt(w("production_s")), fmt(w("targets_s")),
            fmt(w("records_s")), fmt(w("write_wait_s")), fmt(sum(d["bytes"] for d in ds) / 1e6 / max(nrec, 1))))
    L += ["", "## Useful passes seen per solve kind (all passes logged, kept or not)", "",
          "| case | N | kind | solves | passes | useful (q in [0.4, 1], k >= 2) | q > 1 stops | converged | diverged | cut |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    tab = {}
    for d in dn:
        for s in d["solves"]:
            key = (d["plan"]["case"], int(d["plan"]["N"]), s["kind"])
            t = tab.setdefault(key, dict(n=0, p=0, u=0, st=0, conv=0, div=0, cut=0))
            t["n"] += 1
            t["p"] += s["npass"]
            t["u"] += s["useful_seen"]
            t["st"] += int(s["rec_stopped_at"] is not None)
            t["conv"] += int(s["status"] == "converged")
            t["div"] += int(s["status"] == "diverged")
            t["cut"] += int(s["status"] == "cut")
    for k in sorted(tab, key=lambda k: (k[0], -k[1], k[2])):
        t = tab[k]
        L.append("| %s | %d | %s | %d | %d | %d | %d | %d | %d | %d |" % (k + (t["n"], t["p"], t["u"], t["st"], t["conv"],
                                                                         t["div"], t["cut"])))
    gaps = [(d["sample"], sid, t["diag_newton"]) for d in dn for sid, t in d["targets"].items() if t.get("diag_newton")]
    if gaps:
        L += ["", "## Pilot diagnostic: the Picard target vs the exact-J.f Newton root on the same solve", "",
              "| step | solve | Newton converged | Newton res | gap / nu | Newton wall s |", "|---|---|---|---|---|---|"]
        for sm, sid, g in gaps:
            L.append("| %s | %s | %s | %s | %s | %s |" % (sm, sid, g.get("converged"), fmt(g.get("res")),
                                                         fmt(g.get("gap_over_nu")), fmt(g.get("wall_s"))))
    # per solve with records (Sanaa 10 Nov: label route, Newton residual, polish status + reached level, gaps)
    L += ["", "## Targets per solve (every solve that had useful passes; never pooled)", "",
          "label: picard = continuation root; newton_root = the converged Newton root itself (polish not required, "
          "Sanaa 10 Nov); fd_polish = Newton root polished to 1e-12. Newton res = |Phi(u) - u| / (1 + |u|). "
          "cont / polish best = the lowest |d| / nu the FD map reached. gaps / nu: Newton root vs the continuation's "
          "best iterate (cont), vs the polish's best iterate (polish), Picard root vs a diagnostic Newton (diag).", "",
          "| case | N | step | solve | kind | solve status | useful kept | records | dropped | route | cont status | "
          "cont best | Newton conv | Newton res | polish status | polish best | gap cont | gap polish | gap diag |",
          "|" + "---|" * 19]
    for d in sorted(dn, key=lambda d: (d["plan"]["case"], -int(d["plan"]["N"]), d["sample"])):
        drop_n = {}
        for x in d["dropped"]:
            drop_n[str(x["solve"])] = drop_n.get(str(x["solve"]), 0) + int(x["n"])
        for sv in d["solves"]:
            t = d["targets"].get(str(sv["id"]))
            if t is None:
                continue
            c, nw, po = t.get("cont") or {}, t.get("newton") or {}, t.get("polish") or {}
            nd_ = drop_n.get(str(sv["id"]), 0)
            L.append("| %s | %d | %s | %d | %s | %s | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                d["plan"]["case"], int(d["plan"]["N"]), d["sample"], sv["id"], sv["kind"], sv["status"], sv["kept"],
                sv["kept"] - nd_, nd_, t.get("route") if t.get("ok") else "DROPPED (%s)" % t.get("route"),
                c.get("status", "-"), fmt(c.get("best")), nw.get("converged", "-"), fmt(nw.get("res")),
                po.get("status", "-"), fmt(po.get("best")), fmt(t.get("cont_gap_over_nu")),
                fmt(t.get("polish_gap_over_nu")), fmt((t.get("diag_newton") or {}).get("gap_over_nu"))))
    os.makedirs(os.path.join(out, "md"), exist_ok=True)
    with open(os.path.join(out, "md", "N2D3_SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    say("summary: %d steps -> md/N2D3_SUMMARY.md" % len(dn))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "makeplan", "lane", "smoke", "toy16", "assemble", "summary", "queue", "worker",
                                    "pcount", "nextcase", "dummynet"))
    ap.add_argument("--label", default=NM.PRESET)
    ap.add_argument("--wid", default="0")
    ap.add_argument("--case", default=None)
    ap.add_argument("--which", default=NM.DEFAULT_WHICH, choices=("pilot", "full", "reduced", "all"))   # ruling 1: reduced
    ap.add_argument("--map-dir", default=None)
    ap.add_argument("--diag-both", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--running", default="")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        return plan(a)
    if a.cmd == "makeplan":
        return makeplan(a)
    if a.cmd == "queue":
        return queue(a)
    if a.cmd == "pcount":
        return pcount(a)
    if a.cmd == "nextcase":
        return nextcase(a)
    if a.cmd == "summary":
        return summary(a)
    if a.cmd == "assemble":
        return assemble(a)
    if a.cmd == "dummynet":
        return dummynet(a)
    try:
        if a.cmd == "toy16":
            return toy16(a)
        if a.cmd == "smoke":
            return smoke(a)
    except K.NetRefused as ex:
        say("NET INPUT REFUSED: %s" % ex)
        return 2
    if a.case not in NM.CASES:
        raise SystemExit("n2d3 %s --case %s" % (a.cmd, "|".join(NM.CASES)))
    try:
        if a.cmd == "worker":
            return worker(a)
        return lane(a)
    except K.NetRefused as ex:
        say("NET INPUT REFUSED: %s" % ex)
        return 2


if __name__ == "__main__":
    sys.exit(main())
