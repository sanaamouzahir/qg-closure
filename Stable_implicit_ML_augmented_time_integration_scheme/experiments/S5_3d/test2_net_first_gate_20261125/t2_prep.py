"""t2_prep.py -- Test 2 data (DRAFT spec SPEC_test2_net_first_gate_20261125, section 3).  Two commands:

    plan  --data D --sel S --test1 T1CSV --run RUN        (CPU) the first gate-open records of arm A (t1_run's join),
          split by step (n % 5), every record joined to Test 1's first gate-open row (STOP if one is missing); the
          memmaps created empty: x19_<split>.npy (n, 19, N, N, N) float32 and t_<split>.npy (n, 5, N, N, N) float64
          (t = (u* - u_k - d_k) / max|d_k|); a disk check first (free >= 1.2 x the bytes, else STOP)
    case  --config CFG --data D --run RUN --case C         (GPU, one process per case) the case's live scheme FIRST
          (v2_train.case_scheme: the lock6 1-step march, before any jax import), then its Ops3D (kappa field, gamma, dx,
          stop-norm weights).  Per record: the 26 input channels by v2_unroll.pass_inputs with a RAW meta (sigma 1,
          mu 0, sd 1), so channels 0..18 are stored and the 7 scalars kept raw (standardised later per network);
          q_in = rhem3.g7_q_in(k, 1.0, q_gate, prev_net False), q_gate = |d_k|_S / |D_(k-1)|_S (v2_unroll.forward).
          Checks per record (STOP the case on any failure): prob.w == the step file's w; the raw log10 h, log10 sigma dt
          (reads max kappa) and log10 C equal the stored ch19..ch21 to 1e-9; ch23 == k; ch25 == log2(dt / h).
Writes only under RUN."""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import t2_core as C  # noqa: E402

S5 = C.S5
V2 = os.path.join(S5, "v2_trainer_20261122")
if V2 not in sys.path:
    sys.path.insert(0, V2)
CHK_TOL = 1e-9
W_TOL = 1e-14


def say(m):
    C.say("t2_prep", m)


def wjson(p, o):
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


# ------------------------------------------------------------------------------------------------ plan
def plan(a):
    idx = C.read_csv(os.path.join(a.data, "record_index.csv"))
    sel = C.read_csv(a.sel)
    firsts = C.first_records(idx, sel)
    rows, cnt = C.plan_rows(firsts)
    t1 = {C.key_of(r): r for r in C.read_csv(a.test1) if r["first_gate_open"] == "True"}
    miss = [r["rid"] for r in rows if C.key_of(r) not in t1]
    if miss:
        raise SystemExit("t2 plan: %d records not in Test 1's first gate-open rows (e.g. %s): STOP" % (len(miss), miss[:3]))
    if len(t1) != len(rows):
        raise SystemExit("t2 plan: Test 1 has %d first gate-open rows, the data %d: STOP" % (len(t1), len(rows)))
    z = np.load(os.path.join(a.data, rows[0]["rec_file"]))
    shp = tuple(np.shape(z["u"]))
    if len(shp) != 4 or shp[0] != 5:
        raise SystemExit("t2 plan: u shape %s" % (shp,))
    cell = int(np.prod(shp[1:]))
    need = sum(cnt.values()) * cell * (19 * 4 + 5 * 8)
    free = shutil.disk_usage(a.run).free
    if free < 1.2 * need:
        raise SystemExit("t2 plan: %.1f GB free under %s < 1.2 x %.1f GB: STOP" % (free / 1e9, a.run, need / 1e9))
    for sp, n in cnt.items():
        for name, ch, dt in (("x19", 19, np.float32), ("t", 5, np.float64)):
            p = os.path.join(a.run, "%s_%s.npy" % (name, sp))
            if os.path.exists(p):
                raise SystemExit("t2 plan: %s exists (never overwritten): STOP" % p)
            np.lib.format.open_memmap(p, mode="w+", dtype=dt, shape=(n, ch) + shp[1:]).flush()
    C.write_csv(os.path.join(a.run, "index.csv"), rows)
    wjson(os.path.join(a.run, "plan.json"), dict(n=cnt, shape=list(shp), bytes=need, free_bytes=free,
                                                 cases=sorted({r["case"] for r in rows}), data=a.data, sel=a.sel,
                                                 test1=a.test1, split="held = step n % 5 == 0 (Test 1 Q8)"))
    say("plan: %s records (fit %d, held %d), grid %s, %.1f GB of memmaps" % (len(rows), cnt["fit"], cnt["held"], shp[1:],
                                                                           need / 1e9))
    return 0


# ------------------------------------------------------------------------------------------------ one case
def load_cfg(p):
    raw = open(p, "rb").read()
    cfg = json.loads(raw.decode())
    cfg["_sha256"] = hashlib.sha256(raw).hexdigest()
    cfg["_path"] = p
    return cfg


def one_record(r, s, z, wp, kappa_fn, gamma, dx):
    """one record -> (x19 float32, t float64, scalar row, why).  s / z: the step and record npz; wp: the live problem's
    stop-norm weights; kappa_fn(u_jax): the case's diffusivity field (Ops3D.kappa); gamma, dx: the case's"""
    import jax.numpy as jnp
    import v2_unroll as U
    u, d, dp, Dp = (np.asarray(z[x], np.float64) for x in ("u", "d_tight", "d_prev", "D_prev"))
    un, us, w = np.asarray(s["S_u"], np.float64), np.asarray(s["ustar"], np.float64), np.asarray(s["w"], np.float64)
    h, dt, k = float(s["h"]), float(s["dt"]), int(r["k"])
    why = []
    wr = float(np.max(np.abs(np.asarray(wp, np.float64).reshape(-1) - w.reshape(-1))) / np.max(np.abs(w)))
    if w.size != 5 or wr > W_TOL:
        why.append("prob.w != step w (rel %.2e)" % wr)
    nd, nDp = C.nrm(d, w), C.nrm(Dp, w)
    qg = nd / nDp if nDp > 0 else 1.0
    q_in = U.g7_q_in(k, 1.0, qg, False)
    kap = kappa_fn(jnp.asarray(u))
    ch, sk, c4, e3 = U.pass_inputs(C.RAW_META, jnp.asarray(d), jnp.asarray(dp), jnp.asarray(u), jnp.asarray(un), kap,
                                   gamma, h, dx, q_in, k, dt)
    ch, sk, c4, e3 = np.asarray(ch), np.asarray(sk, np.float64), np.asarray(c4, np.float64), np.asarray(e3, np.float64)
    sd = np.max(np.abs(d), axis=(1, 2, 3))
    if np.max(np.abs(sk - sd)) > 0:
        why.append("s (sigma 1) != max|d_k|")
    dev = [abs(c4[i] - C.fnum(r["ch%d" % (19 + i)])) for i in range(3)]
    if not max(dev) <= CHK_TOL:
        why.append("raw constants vs stored ch19..21: %s" % dev)
    if abs(e3[0] - k) > 0 or abs(C.fnum(r["ch23"]) - k) > 0 or abs(e3[2] - C.fnum(r["ch25"])) > 0:
        why.append("extra raw (k, log2 dt/h) %s vs stored ch23 %s ch25 %s" % (e3.tolist(), r["ch23"], r["ch25"]))
    e = us - u - d
    ne = C.nrm(e, w)
    t = e / sd[:, None, None, None]
    if not (np.all(np.isfinite(ch)) and np.all(np.isfinite(t)) and ne > 0):
        why.append("non-finite channels / target")
    o = dict(rid=r["rid"], case=r["case"], N=r["N"], step=r["step"], k=k, split=r["split"], row=int(r["row"]),
             q_k=C.fnum(r["q_k"]), band=r["band"], nd=nd, ne=ne, qhat=ne / C.nrm(e + d, w),
             ncell=float(np.prod(u.shape[1:])), qg=qg, q_in=q_in, r_zm_floor=C.mean_floor(e, w),
             dev_ch19_21=max(dev), w_rel=wr)
    for n_, v in (("sd", sd), ("w", w.reshape(-1)), ("ss", np.sum(t.reshape(5, -1) ** 2, axis=1)), ("c4", c4),
                  ("e3", e3)):
        for i, x in enumerate(v):
            o["%s%d" % (n_, i)] = float(x)
    return ch[0:19].astype(np.float32), t, o, why


PREP_COLS = ["rid", "case", "N", "step", "k", "split", "row", "q_k", "band", "nd", "ne", "qhat", "ncell", "qg", "q_in",
             "r_zm_floor", "dev_ch19_21", "w_rel"] + C.scal_cols()


def write_case(run, data, case_, rows, wp, kappa_fn, gamma, dx, extra=None):
    """every record of one case -> its memmap rows + prep/<case>.csv (+ .json with the checks); (rc, n written).
    rc 6 = a record failed a check (nothing of the case's csv is written)"""
    out_csv = os.path.join(run, "prep", "%s.csv" % case_)
    mm = {sp: (np.load(os.path.join(run, "x19_%s.npy" % sp), mmap_mode="r+"),
               np.load(os.path.join(run, "t_%s.npy" % sp), mmap_mode="r+")) for sp in ("fit", "held")}
    out, bad = [], []
    for r in rows:
        x19r, t, o, why = one_record(r, np.load(os.path.join(data, r["step_file"])),
                                     np.load(os.path.join(data, r["rec_file"])), wp, kappa_fn, gamma, dx)
        if why:
            bad.append(dict(rid=r["rid"], why=why))
            continue
        x19, tt = mm[r["split"]]
        x19[int(r["row"])] = x19r
        tt[int(r["row"])] = t
        out.append(o)
    for x19, tt in mm.values():
        x19.flush()
        tt.flush()
    os.makedirs(os.path.join(run, "prep"), exist_ok=True)
    info = dict(extra or {}, case=case_, n=len(rows), written=len(out), bad=bad, gamma=gamma, dx=list(dx),
                w=np.asarray(wp, np.float64).reshape(-1).tolist(), checks=dict(ch19_21_tol=CHK_TOL, w_tol=W_TOL))
    wjson(os.path.join(run, "prep", "%s.json" % case_), info)
    if bad:
        say("%s: %d of %d records FAILED the checks (prep/%s.json): STOP" % (case_, len(bad), len(rows), case_))
        return 6, len(out)
    C.write_csv(out_csv, out, PREP_COLS)
    return 0, len(out)


def case(a):
    t0 = time.time()
    out_csv = os.path.join(a.run, "prep", "%s.csv" % a.case)
    if os.path.exists(out_csv):
        say("%s: done already" % a.case)
        return 0
    os.makedirs(os.path.join(a.run, "prep"), exist_ok=True)
    rows = [r for r in C.read_csv(os.path.join(a.run, "index.csv")) if r["case"] == a.case]
    if not rows:
        raise SystemExit("t2 prep: no records of %s" % a.case)
    cfg = load_cfg(a.config)
    if V2 not in sys.path:
        sys.path.insert(0, V2)
    import v2_train as VT                                 # no jax at import (v2_train / v2_unroll import numpy only)
    if "jax" in sys.modules:
        raise RuntimeError("t2 prep: jax imported before the case scheme (s5_run's import-order assert)")
    sch = VT.case_scheme(cfg, a.case, os.path.join(a.run, "casebuild", a.case))
    t_build = time.time() - t0
    import jax
    jax.config.update("jax_enable_x64", True)
    import v2_ops3d as O
    ops = O.Ops3D(sch)
    wp = np.asarray(ops.w, np.float64).reshape(-1)
    say("%s: scheme built in %.0f s; gamma %.6g dx %s w %s" % (a.case, t_build, ops.gamma, ops.dx, wp.tolist()))
    rc, n = write_case(a.run, a.data, a.case, rows, wp, ops.kappa, ops.gamma, ops.dx,
                       dict(build_s=t_build, wall_s=time.time() - t0))
    if rc:
        return rc
    say("%s: %d records in %.0f s (build %.0f s)" % (a.case, n, time.time() - t0, t_build))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("plan", "case"))
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--sel")
    p.add_argument("--test1")
    p.add_argument("--config")
    p.add_argument("--case")
    a = p.parse_args(argv)
    os.makedirs(a.run, exist_ok=True)
    return plan(a) if a.cmd == "plan" else case(a)


if __name__ == "__main__":
    sys.exit(main())
