"""E9 Part A, FLOORED-MOMENTUM norm arm on the seeded plane waves (user approval 2026-10-06; separate job,
results/partA_floor).  Imports jax -> Slurm GPU jobs only, NEVER the login node (--remaining/--groups/--ready: no jax).

Norm change (this arm only, in memory; no file is edited): the step norm e8_scheme.Norm (spec-2.9 norm, s_i = max|u_n,i|)
is replaced, inside this process only, by FlooredNorm (subclass below) with
    s_m = max(max|m_field|, rho_bar * c_bar)   for the three momentum fields (rho_bar, c_bar = the wave state's
                                               background density and sound speed, from Part A's build entry)
and every other field's scale unchanged.  The replacement is bound to the two module globals the schemes read:
    e8_step.Norm   (Step8.__init__: self.norm = Norm(self.un), e8_step.py:162 -> stop test, FGMRES scaling w, logs)
    e8_scheme.Norm (Step6.run: nrm = Norm(un), e8_scheme.py:318 -> same for the earlier scheme; also e8_worker.run_march's
                    reference-norm column S6.Norm(uref_new), e8_worker.py:289)
Schemes: N = e8_paths.NEW (E8 production, Step8), O = e8_paths.cfg(CTL, tau_P=1e-6) (Step6, E8 fair control).
Slope = FD (c = 1e-7) in both.  Waves and M = y / y1_arnoldi from Part A (read-only).
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e9a_gpu as A  # noqa: E402

RES_F = os.path.join(A.E9, "results", "partA_floor")
ENT_F = os.path.join(RES_F, "entries")
LOGS_F = os.path.join(A.E9, "logs", "partA_floor")
Y_N = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
Y_O = (0.5, 1.0, 1.5, 2.0, 2.5)
STEPS_F = 20


def plan():
    out = []
    for n in A.NS:
        ents = []
        for y in Y_N:
            ents.append("F|N|n%d|y%s" % (n, A.ytag(y)))
            if y in Y_O:
                ents.append("F|O|n%d|y%s" % (n, A.ytag(y)))
        out.append(("F_n%d" % n, ents))
    return out


def epath(eid):
    return os.path.join(ENT_F, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def remaining():
    return sum(0 if done(e) else 1 for _, ents in plan() for e in ents)


def build_ok(n):
    return A.done("A1|build|n%d" % n) and A.load("A1|build|n%d" % n).get("status") == "ok"


def ready():
    return [g for g, ents in plan() if build_ok(int(g[3:])) and not all(done(e) for e in ents)]


def log(msg):
    os.makedirs(LOGS_F, exist_ok=True)
    with open(os.path.join(LOGS_F, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (A._now(), msg))
    print(msg, flush=True)


def write(eid, row):
    os.makedirs(ENT_F, exist_ok=True)
    rec = {"entry_id": eid, "row": A.WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": A._now(),
           "norm": "FLOORED momentum: s_m = max(max|m|, rho_bar c_bar) (e9aF_gpu.FlooredNorm bound to e8_step.Norm and "
                   "e8_scheme.Norm in memory)", "slope": "FD (c = 1e-7)"}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def install_floor(floor):
    """Bind FlooredNorm (s_m = max(max|m|, floor)) to e8_step.Norm and e8_scheme.Norm in this process."""
    np, jnp, S6, S8 = A.np, A.jnp, A.S6, A.S8
    Base = S6.Norm if not getattr(S6.Norm, "_e9_floored", False) else S6.Norm._e9_base

    class FlooredNorm(Base):
        _e9_floored = True
        _e9_base = Base
        FLOOR = float(floor)

        def __init__(self, un):
            super().__init__(un)
            s = np.asarray(self.scales, dtype=np.float64)              # production scales (0 -> 1 already applied)
            raw = np.asarray(jnp.max(jnp.abs(un.reshape(5, -1)), axis=1), dtype=np.float64)
            self.raw_scales = [float(x) for x in raw]
            s[1:4] = np.maximum(raw[1:4], self.FLOOR)                  # max(max|m_field|, rho_bar c_bar)
            s = np.where(s == 0.0, 1.0, s)
            self.scales = [float(x) for x in s]
            ncell = int(np.prod(un.shape[1:]))
            w = 1.0 / (s * np.sqrt(5.0 * ncell))
            self.w = jnp.asarray(w).reshape((5,) + (1,) * (un.ndim - 1))

    S6.Norm = FlooredNorm
    S8.Norm = FlooredNorm
    return FlooredNorm


def run_F(cx, scheme, n, y):
    P = A.P
    b = A.load("A1|build|n%d" % n)
    y1, y1l, cfl = b["y1_arnoldi"], b["y1_lin"], b["CFL_ac_RK3"]
    M = y / y1
    c = P.cfg(P.NEW) if scheme == "N" else P.cfg(P.CTL, tau_P=1e-6)
    eid = "F|%s|n%d|y%s" % (scheme, n, A.ytag(y))
    e = {"entry_id": eid, "kind": "MARCH", "h_mult": M, "cfg": c, "nsteps": STEPS_F, "wave": True,
         "section": "E9 A-floor", "label": "floored norm, scheme %s, sound wave n=%d y=%g" % (scheme, n, y)}
    row, extra = A.WK.run_march(cx, e)
    per = A.summarise_march(row, b["p0"])
    for p_, s in zip(per, row.get("steps") or []):
        p_["stalled"] = s.get("stalled")
    probe = A.S8.Norm(cx.S.u)                               # the scales the step actually used (state at t0)
    row.update({"scheme": scheme, "n": n, "y_target": y, "y1_arnoldi": y1, "y1_lin": y1l, "M": M, "y_lin": M * y1l,
                "CFL_ac": M * cfl, "CFL_ac_RK3": cfl, "per_step": per, "extra": extra, "cfg_used": c,
                "norm_floor": probe.FLOOR, "norm_scales_t0": probe.scales, "norm_raw_scales_t0": probe.raw_scales})
    return row


def run_group(g):
    ents = dict(plan())[g]
    n = int(g[3:])
    if all(done(e) for e in ents) or not build_ok(n):
        return
    guard = float(os.environ.get("E9AF_GUARD_S", "19800"))
    tj = float(os.environ.get("E9AF_JOB_T0", time.time()))
    A._jax_imports()
    P = A.P
    for k, v in (("RESULTS_DIR", RES_F), ("ENTRIES_DIR", os.path.join(RES_F, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES_F, "histories")), ("STEPS_DIR", os.path.join(RES_F, "steps")),
                 ("ATTEMPTS_DIR", os.path.join(RES_F, "attempts")), ("CLAIMS_DIR", os.path.join(RES_F, "claims")),
                 ("LOGS_DIR", LOGS_F), ("PROGRESS_LOG", os.path.join(LOGS_F, "e8_redirect.log")),
                 ("STOP_FILE", os.path.join(RES_F, "STOP"))):
        setattr(P, k, v)
    A.E.assert_l40s()
    b = A.load("A1|build|n%d" % n)
    floor = b["rho0"] * b["c0"]
    try:
        cx = A.make_ctx("WAVEn%d" % n, A.GRID)
        FN = install_floor(floor)
        assert A.S8.Norm is FN and A.S6.Norm is FN
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not done(e):
                write(e, {"status": "error:context:%s" % type(ex).__name__, "error": A.E.short_error(ex),
                          "traceback": tb[-3000:]})
        return
    log("floor rho_bar c_bar = %.6g installed for n=%d" % (floor, n))
    for e in ents:
        if done(e):
            continue
        if time.time() - tj > guard:
            log("guard reached before %s: leaving it to the successor job" % e)
            return
        log("start %s" % e)
        p = e.split("|")
        row = A.guarded(run_F, cx, p[1], n, float(p[3][1:].replace("p", ".")))
        row.setdefault("unit", cx.unit)
        write(e, row)
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--ready", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining())
    elif a.groups:
        print(" ".join(g for g, _ in plan()))
    elif a.ready:
        print(" ".join(ready()))
    else:
        run_group(a.group)


if __name__ == "__main__":
    main()
