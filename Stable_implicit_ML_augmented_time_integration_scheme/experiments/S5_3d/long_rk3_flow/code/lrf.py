"""lrf.py -- one long fine-step RK3 run of one 3-D 64^3 case (Kelvin-Helmholtz KHr_64 or Taylor-Green TGVL_64), with
the full state saved periodically, a scalar time series, a finiteness guard and resume (plan: ../PLAN.md, log ../LOG.md).

Number path (nothing numerical is written here; the hfa.py reference stage, statement for statement):
  case   s5_run.Case(name, refs=False): the E31 context (e31_run_x4r2_v3.make_ctx31, UPWIND5), u0 at t0, h = h_RK3
  step   integrators/baseline/rk3.make_rk3(case.prob._f, jit=jax.jit), called as step(u, case.h / 4) once per step
  CFL    integrators/rhs/jaxfluids_heat.acoustic_cfl(case.smax, ...) (canonical, at every frame) + max(|u| + c) dt / dx
         from ml3d.fields3d.Fields.speed at every scalar row
Identity (record; STOP only above roundoff): the state at c = 0, 1, 100, c_base (E31 base reference files) and c = 1000,
2000 (the job-27728303 extension files) is compared with the stored h_RK3/4 reference: bit-equal expected.

    python -B lrf.py plan                                                         (no jax)
    <jax python> -B lrf.py run --case C --out OUT [--window-h W] [--frame-every K] [--scalar-every S]
Outputs under OUT/<case>/: frames/u_<step:07d>.npy (float64 (5, N, N, N), state at t0 + step h/4; every frame is also
the resume checkpoint), scalars.jsonl (one row per S steps), meta.json, DONE.json | FAILED.json (+ last_clean_<step>.npy).
Exit 0 done; 2 refused; 3 the guard fired (non-finite / non-admissible scalars); 4 identity beyond roundoff."""
import argparse
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "code"), CODE, SI):
    if _d not in sys.path:
        sys.path.insert(0, _d)

CASES = {   # window in h_RK3 units (PLAN.md): KH to t ~ 16.9, TGV to t ~ 11.4 (t k V0 ~ 25)
    "KHr_64": dict(window=40000, words="Kelvin-Helmholtz 64^3"),
    "TGVL_64": dict(window=25000, words="Taylor-Green 64^3"),
    # the heat cases (FLOW_PLOTS_VIDEOS spec v3, 5 Nov): window = the last stored E31 h/4 reference of the case, so the
    # identity record covers the whole run; frame_every / scalar_every give ~1000-1250 saved states per case
    "H1_64": dict(window=3393, words="strong heater 64^3", fe=12, se=6),        # 13572 steps, 1132 states
    "Q1a_64": dict(window=1010, words="weak heater 64^3", fe=4, se=4),          # 4040 steps, 1011 states
    "HOT_64": dict(window=93000, words="hot conduction bump 64^3", fe=300, se=10),   # 372000 steps, 1241 states
}
FRAME_EVERY = 200          # steps of h/4 between saved states (= 50 h_RK3)
SCALAR_EVERY = 10          # steps between scalar rows (the guard fires within 10 steps of a non-finite state)
BASE_DIRS = {"KHr_64": "/orcd/pool/005/sanaamz/E31/DS/ref/KHr_64",          # = hfa.BASE_DIRS (read only)
             "TGVL_64": "/orcd/pool/005/sanaamz/E31/DS/ref/TGV64",
             "H1_64": "/orcd/pool/005/sanaamz/E31/ref/H1_64",               # E31 heat references (read only)
             "Q1a_64": "/orcd/pool/005/sanaamz/E31/ref/Q1a_64",
             "HOT_64": "/orcd/pool/005/sanaamz/E31/ref/HOT_64"}
EXT_DIR = "/orcd/pool/005/sanaamz/S5_3d/halves_fullT_vs_ark3/work/reference"  # job 27728303 extension (read only)
C_BASE = {"KHr_64": 400, "TGVL_64": 600,                                      # last stored base file (hfa ref records)
          "H1_64": 3393, "Q1a_64": 1010, "HOT_64": 93000}
IDENTITY_C = {"KHr_64": (0, 1, 100, 400, 1000, 2000), "TGVL_64": (0, 1, 100, 600, 1000, 2000),
              "H1_64": (1, 100, 904, 2034, 3393), "Q1a_64": (1, 100, 670, 1010),
              "HOT_64": (50, 1000, 10000, 31000, 93000)}
# a difference beyond roundoff STOPS the flow runs (KH, TGV: the hfa number path, checked bit-equal); the heat cases'
# E31 references were made by another runner (e31 ref stage), so there it is RECORDED only (the videos need the run, not
# the identity; the record says whether it is the same number path)
IDENTITY_STOP = {"KHr_64": True, "TGVL_64": True, "H1_64": False, "Q1a_64": False, "HOT_64": False}
IDENTITY_REL_STOP = 1e-9   # rel l2 above this = not the same number path -> STOP (roundoff growth is << 1e-12 here)


def say(msg):
    print("[lrf %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, p)


def rjson(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def save_npy(path, a):
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(a))
    os.replace(tmp, path)


def frame_path(cdir, k):
    return os.path.join(cdir, "frames", "u_%07d.npy" % k)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def plan(_a=None):
    for c, s in CASES.items():
        n = 4 * s["window"]
        fe, se = s.get("fe", FRAME_EVERY), s.get("se", SCALAR_EVERY)
        assert n % fe == 0 and fe % se == 0, (c, n, fe, se)
        nf = n // fe + 1
        print("%s: window %d h_RK3, %d steps of h_RK3/4, %d frames (every %d steps), %d scalar rows, frames %.2f GB"
              % (c, s["window"], n, nf, fe, n // se + 1, nf * 5 * 64 ** 3 * 8 / 1e9))
    return 0


def stops(case_name, rec):
    """an identity record that ends the run (exit 4)"""
    return IDENTITY_STOP[case_name] and rec["status"].startswith(("DIFFERS", "shape"))


# ------------------------------------------------------------------------------------------------ resume
def last_frame(cdir, shape, nsteps):
    """the largest saved step whose file loads with the right dtype / shape and is finite (a torn write never shows:
    frames are written to a temp name and renamed), or None"""
    import numpy as np
    d = os.path.join(cdir, "frames")
    if not os.path.isdir(d):
        return None
    ks = sorted((int(f[2:9]) for f in os.listdir(d) if f.startswith("u_") and f.endswith(".npy") and len(f) == 13),
                reverse=True)
    for k in ks:
        if k > nsteps:
            continue
        try:
            a = np.load(frame_path(cdir, k))
        except Exception as ex:                                  # noqa: BLE001
            say("frame %d unreadable (%s): skipped" % (k, ex))
            continue
        if a.dtype == np.float64 and tuple(a.shape) == tuple(shape) and bool(np.all(np.isfinite(a))):
            return k
        say("frame %d has dtype %s shape %s or non-finite values: skipped" % (k, a.dtype, a.shape))
    return None


def load_rows(p, kmax):
    rows = []
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue                                     # a torn last line
                if int(r["step"]) <= kmax:
                    rows.append(r)
    seen, out = set(), []
    for r in rows:
        if r["step"] not in seen:
            seen.add(r["step"])
            out.append(r)
    out.sort(key=lambda r: r["step"])
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    os.replace(tmp, p)
    return out


# ------------------------------------------------------------------------------------------------ identity
def ref_file(case_name, c):
    if c <= C_BASE[case_name]:
        return os.path.join(BASE_DIRS[case_name], "h4_%06d.npy" % c)
    return os.path.join(EXT_DIR, case_name, "h4_%06d.npy" % c)


def identity_check(case_name, c, u):
    import numpy as np
    p = ref_file(case_name, c)
    if not os.path.exists(p):
        return dict(c=c, path=p, status="absent")
    r = np.load(p)
    a = np.asarray(u)
    if r.shape != a.shape or r.dtype != a.dtype:
        return dict(c=c, path=p, status="shape/dtype differ", ref_shape=list(r.shape), ref_dtype=str(r.dtype))
    d = a - r
    rel = float(np.sqrt(np.sum(d * d)) / max(np.sqrt(np.sum(r * r)), 1e-300))
    st = "bit-equal" if np.array_equal(a, r) else ("roundoff (rel l2 %.3g)" % rel if rel <= IDENTITY_REL_STOP
                                                    else "DIFFERS (rel l2 %.3g)" % rel)
    return dict(c=c, path=p, sha256=sha256_file(p), status=st, bit_equal=bool(np.array_equal(a, r)), rel_l2=rel,
                max_abs_diff=float(np.max(np.abs(d))))


# ------------------------------------------------------------------------------------------------ the run
def run(a):
    import s5_run as S5R                     # FIRST: e31ctx imports the E31 runner before jax (its assert)
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    from integrators.rhs import jaxfluids_heat as JH
    from ml3d.fields3d import Fields
    from ml3d.features3d import sigma_sum
    import lrf_ops as O

    if a.case not in CASES:
        say("unknown case %s" % a.case)
        return 2
    window = int(a.window_h or CASES[a.case]["window"])
    fe = int(a.frame_every or CASES[a.case].get("fe", FRAME_EVERY))
    se = int(a.scalar_every or CASES[a.case].get("se", SCALAR_EVERY))
    nsteps = 4 * window
    if fe % se or nsteps % fe:
        say("refused: frame-every %d must be a multiple of scalar-every %d and divide %d steps" % (fe, se, nsteps))
        return 2
    cdir = os.path.join(a.out, a.case)
    os.makedirs(cdir, exist_ok=True)
    if os.path.exists(os.path.join(cdir, "DONE.json")):
        say("%s: DONE.json present, nothing to do" % a.case)
        return 0
    if os.path.exists(os.path.join(cdir, "FAILED.json")):
        say("%s: FAILED.json present (%s): not rerun (delete it to retry)" % (
            a.case, rjson(os.path.join(cdir, "FAILED.json")).get("reason")))
        return 3
    if not S5R.e31ctx.deterministic_flag_ok():
        say("refused: XLA deterministic flag missing")
        return 2
    case = S5R.Case(a.case, refs=False)
    u0 = case.u0
    if u0.dtype != jnp.float64 or u0.ndim != 4 or u0.shape[0] != 5:
        say("refused: u0 is %s %s, not float64 (5, N, N, N)" % (u0.dtype, u0.shape))
        return 2
    h = case.h
    dt = case.h / 4                                      # the hfa reference stage's expression, unchanged
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    F = Fields.from_context(case.cx, case.prob.w)
    dx = tuple(float(x) for x in case.dx)
    if abs(u0.shape[-1] ** 3 * dx[0] * dx[1] * dx[2] - 1.0) > 1e-12:     # the unit box: integrals = sums dV, Parseval
        say("refused: N^3 dV = %r, not the unit box" % (u0.shape[-1] ** 3 * dx[0] * dx[1] * dx[2]))
        return 2
    scal = jax.jit(lambda u: O.scalars(u, dx, F, jnp))
    mp = os.path.join(cdir, "meta.json")
    meta = rjson(mp) if os.path.exists(mp) else {}
    if meta and (int(meta.get("window_h_rk3", -1)) != window or int(meta.get("frame_every", -1)) != fe
                 or int(meta.get("scalar_every", -1)) != se or float(meta.get("h_rk3", -1.0)) != float(h)):
        say("refused: meta.json was written for another configuration (%s)" % {
            k: meta.get(k) for k in ("window_h_rk3", "frame_every", "scalar_every", "h_rk3")})
        return 2
    if not meta:
        vx = np.asarray(u0[1] / u0[0])
        meta = dict(case=a.case, words=CASES[a.case]["words"], h_rk3=float(h), dt=float(dt), dt_over_h_rk3=0.25,
                    t0=float(case.t0), window_h_rk3=window, nsteps=nsteps, T_end=float(case.t0) + window * float(h),
                    frame_every=fe, scalar_every=se, frame_dt=fe * float(dt), N=int(u0.shape[-1]), dx=list(dx),
                    shape=list(u0.shape), fields=["rho", "rho_u", "rho_v", "rho_w", "E"], axes="(x, y, z)",
                    gas=F.describe(), scalar_names=list(O.SCALAR_NAMES), info=S5R.jsonable(case.info),
                    rule="SSP-RK3 (integrators/baseline/rk3.make_rk3, jitted) on case.prob._f at dt = h_RK3/4, float64,"
                         " XLA deterministic ops", xla_flags=os.environ.get("XLA_FLAGS"),
                    device="%s:%s" % (jax.devices()[0].platform, jax.devices()[0].device_kind),
                    # record only: the std over the other two axes' plane means of the x-velocity, per array axis
                    # (Kelvin-Helmholtz: the mean shear varies along y = axis 1)
                    orientation_u_profile_std=[float(np.std(np.mean(vx, axis=tuple(j for j in range(3) if j != i))))
                                               for i in range(3)],
                    identity={}, restarts=[], job=os.environ.get("SLURM_JOB_ID"))
    meta["restarts"].append(dict(job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT"),
                                 host=os.uname().nodename if hasattr(os, "uname") else None,
                                 utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    k0 = last_frame(cdir, u0.shape, nsteps)
    sp = os.path.join(cdir, "scalars.jsonl")
    if k0 is None:
        k0 = 0
        u = u0
        load_rows(sp, -1)
    else:
        u = jnp.asarray(np.load(frame_path(cdir, k0)))
        load_rows(sp, k0)
        say("%s: resume from frame %d (t = %.6g)" % (a.case, k0, case.t0 + k0 * dt))
    t0 = float(case.t0)

    def row_of(k, v):
        r = dict(step=k, c=k / 4.0, t=t0 + k * float(dt))
        r.update({n: float(x) for n, x in zip(O.SCALAR_NAMES, v)})
        r["acfl_wave"] = r["max_wave_speed"] * float(dt) / min(dx)
        return r

    def bad(r):
        return (not all(fin(r[n]) for n in O.SCALAR_NAMES)) or r["rho_min"] <= 0.0 or r["p_min"] <= 0.0

    def frame_extras(k, uu):
        ex = dict(step=k, t=t0 + k * float(dt))
        try:
            ex["acfl_canonical"] = float(JH.acoustic_cfl(case.smax, uu, dt, case.dx))
        except Exception as e:                                   # noqa: BLE001
            ex["acfl_canonical_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        try:
            ex["diffusion_number"] = float(dt) * float(jnp.max(F.kappa(uu))) * sigma_sum(dx)
        except Exception as e:                                   # noqa: BLE001
            ex["diffusion_number_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        return ex

    pending = []
    fx = meta.setdefault("frame_extras", [])
    if k0 == 0:
        r = row_of(0, np.asarray(scal(u)))
        if bad(r):
            wjson(os.path.join(cdir, "FAILED.json"), dict(reason="u0 fails the guard", row=r))
            return 3
        pending.append(r)
        meta["identity"]["0"] = identity_check(a.case, 0, u)
        say("%s: identity at c 0: %s" % (a.case, meta["identity"]["0"]["status"]))
        if stops(a.case, meta["identity"]["0"]):
            wjson(os.path.join(cdir, "FAILED.json"), dict(reason="identity at c 0: %s" % meta["identity"]["0"]["status"],
                                                          rec=meta["identity"]["0"]))
            wjson(mp, meta)
            return 4
        with open(sp, "a", encoding="utf-8") as fh:
            for r in pending:
                fh.write(json.dumps(r) + "\n")
        pending = []
        save_npy(frame_path(cdir, 0), u)
        fx[:] = [e for e in fx if e["step"] < 0] + [frame_extras(0, u)]
        wjson(mp, meta)
    else:
        fx[:] = [e for e in fx if e["step"] <= k0]
        if not any(e["step"] == k0 for e in fx):          # lost if a kill fell between the frame save and meta write
            fx.append(frame_extras(k0, u))
    idc = [c for c in IDENTITY_C[a.case] if 4 * c >= k0 and str(c) not in meta["identity"]]
    if idc and 4 * idc[0] == k0:                          # the frame k0 = 4c was saved but its record was lost
        c = idc.pop(0)
        meta["identity"][str(c)] = rec = identity_check(a.case, c, u)
        say("%s: identity at c %d (resume): %s" % (a.case, c, rec["status"]))
        if stops(a.case, rec):
            wjson(os.path.join(cdir, "FAILED.json"), dict(reason="identity at c %d: %s" % (c, rec["status"]), rec=rec))
            wjson(mp, meta)
            return 4
    wjson(mp, meta)                                       # the restart entry, now
    u_clean, k_clean = u, k0
    tw = time.perf_counter()
    k_w = k0
    say("%s: steps %d..%d at dt %.6g (h_RK3 %.6g / 4), t %.6g -> %.6g; frames every %d, scalars every %d" % (
        a.case, k0 + 1, nsteps, dt, h, t0 + k0 * dt, meta["T_end"], fe, se))
    for k in range(k0 + 1, nsteps + 1):
        u = step(u, dt)
        if k % se == 0:
            r = row_of(k, np.asarray(scal(u)))          # host sync every se steps: the guard
            if bad(r):
                pc = os.path.join(cdir, "last_clean_%07d.npy" % k_clean)
                save_npy(pc, u_clean)
                with open(sp, "a", encoding="utf-8") as fh:
                    for rr in pending + [r]:
                        fh.write(json.dumps(rr) + "\n")
                wjson(os.path.join(cdir, "FAILED.json"), dict(
                    reason="guard: non-finite or non-admissible scalars at step %d (t %.6g)" % (k, r["t"]), row=r,
                    last_clean_step=k_clean, last_clean_file=pc, job=os.environ.get("SLURM_JOB_ID")))
                wjson(mp, meta)
                say("%s: GUARD FIRED at step %d; last clean state (step %d) -> %s" % (a.case, k, k_clean, pc))
                return 3
            pending.append(r)
            u_clean, k_clean = u, k
        if k % 4 == 0 and idc and k // 4 == idc[0]:
            c = idc.pop(0)
            rec = identity_check(a.case, c, u)
            meta["identity"][str(c)] = rec
            say("%s: identity at c %d: %s" % (a.case, c, rec["status"]))
            if stops(a.case, rec):
                wjson(os.path.join(cdir, "FAILED.json"), dict(reason="identity at c %d: %s" % (c, rec["status"]),
                                                              rec=rec, job=os.environ.get("SLURM_JOB_ID")))
                wjson(mp, meta)
                return 4
        if k % fe == 0:
            with open(sp, "a", encoding="utf-8") as fh:  # scalars first: a kill between the two only re-runs steps
                for rr in pending:
                    fh.write(json.dumps(rr) + "\n")
            pending = []
            save_npy(frame_path(cdir, k), u)
            fx.append(frame_extras(k, u))
            wall = time.perf_counter() - tw
            meta["progress"] = dict(step=k, t=t0 + k * float(dt), ms_per_step=1e3 * wall / max(k - k_w, 1),
                                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            wjson(mp, meta)
            if (k // fe) % 25 == 0:
                say("%s: step %d / %d  t %.5g  KE %.6g  enstrophy %.6g  T [%.4g, %.4g]  acfl %.3g  %.2f ms/step" % (
                    a.case, k, nsteps, r["t"], r["kinetic_energy"], r["enstrophy"], r["T_min"], r["T_max"],
                    r["acfl_wave"], meta["progress"]["ms_per_step"]))
    jax.block_until_ready(u)
    rows = load_rows(sp, nsteps)
    m0, e0 = rows[0]["mass"], rows[0]["total_energy"]
    done = dict(case=a.case, nsteps=nsteps, T_end=meta["T_end"], frames=nsteps // fe + 1, scalar_rows=len(rows),
                max_rel_mass_drift=max(abs(r["mass"] / m0 - 1.0) for r in rows),
                max_rel_total_energy_drift=max(abs(r["total_energy"] / e0 - 1.0) for r in rows),
                identity=meta["identity"], job=os.environ.get("SLURM_JOB_ID"),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    wjson(mp, meta)
    wjson(os.path.join(cdir, "DONE.json"), done)
    say("%s: DONE, %d frames, mass drift %.3g, total energy drift %.3g" % (
        a.case, done["frames"], done["max_rel_mass_drift"], done["max_rel_total_energy_drift"]))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("plan", "run"))
    p.add_argument("--case")
    p.add_argument("--out")
    p.add_argument("--window-h", type=int, default=None)
    p.add_argument("--frame-every", type=int, default=None, help="default: the case's fe, else %d" % FRAME_EVERY)
    p.add_argument("--scalar-every", type=int, default=None, help="default: the case's se, else %d" % SCALAR_EVERY)
    a = p.parse_args(argv)
    if a.cmd == "plan":
        return plan(a)
    if not a.case or not a.out:
        say("run needs --case and --out")
        return 2
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
