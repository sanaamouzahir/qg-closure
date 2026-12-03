"""b1_rec.py -- ONE record path for d = 1, 2, 3 (order TO_LANE_BIG_TRAINING_STAGE1_20261203, sections 4-7; deliverable D2).
New file, numpy only at import.  Every source writes arm A's raw format (v2_stageb gen; scratchpad BIG1_RECORD_FORMAT.md):
  <data>/steps/<case>_N<rung>_s<n>.npz   S_u, ustar, w, h, dt, nu, e_ref (+ history)
  <data>/recs/<case>_N<rung>_s<n>[_p<j>]_k<k>.npz   u (= u_k), d_tight (= d_k), d_dep, d_prev (absent / zeros at k = 0), D_prev
  <data>/record_index.csv   v2_stageb.INDEX_COLS (+ d, attempt, level, pick, part, n_f, label_res_over_e, ne for d = 1, 2)
This file reads any of them into the network's view (section 4):
  d = 3: 5 fields on (64, 64, 64) as stored.
  d = 2: the slab (5, N, N, 5): z = 0 taken and field 3 (rho w) dropped AFTER checking z-uniformity (bitwise) and rho w == 0
         (bitwise) on every array used -> 4 fields on (N, N).  A record failing that is refused (never silently sliced).
  d = 1: (1, M) as stored.
  s_f = max_i |(d_k)_f|; X = (d_k / s, d_(k-1) / s) float32 (the x19 rule: float64 division, then the cast); T = (u* - u_k -
  d_k) / s float64; e = u* - u_k - d_k; |.|_S with the step file's w (w_f^2 sum_i, j4 / t1_geom.ipf).
Roles (sections 5 and 6.1), per case:
  train   3-D TGVL_64 (k0 0.05), TGVk0p1_64, TGVk0p2_64, TGVk0p8_64 (arm A; carried as selected, labels as stored);
          2-D / 1-D: the training cases of 5.1 (their own sources)
          within a training case: step n % 5 != 0 -> 'fit' (trained), n % 5 == 0 -> 'V' (held steps, evaluated only)
  select  3-D TGVk0p252_64 (arm A), TGVk0p4_64 (D1); 2-D / 1-D validation cases of 5.2 -- selection only, never trained
  eval    3-D KHr_64 (k0 0.003), KHk0p0336_64 (arm A), KHk0p048_64 (D1) -- evaluation only
  unused  D1's KHk0p024_64, TGC_64 (not in the order's tables)
pick: 'first' = the lowest k of the step's records, 'random' = the other (bn_select.netoff_passes' rule; checked against arm
A's sel csv in the tests)."""
import csv
import hashlib
import math
import os

import numpy as np

ROLES3 = {"TGVL_64": ("train", "armA", 0.05), "TGVk0p1_64": ("train", "armA", 0.1), "TGVk0p2_64": ("train", "armA", 0.2),
          "TGVk0p8_64": ("train", "armA", 0.8), "TGVk0p252_64": ("select", "armA", 0.252),
          "TGVk0p4_64": ("select", "d1", 0.4), "KHr_64": ("eval", "armA", 0.003),
          "KHk0p0336_64": ("eval", "armA", 0.0336), "KHk0p048_64": ("eval", "d1", 0.048)}
UNUSED3 = ("KHk0p024_64", "TGC_64")
SOURCES3 = {"armA": "/orcd/scratch/orcd/010/sanaamz/v2_trainer/armA/data_r0",
            "d1": "/orcd/scratch/orcd/010/sanaamz/hermes_night_20261129/d1/run/data_d1"}
NF = {1: 1, 2: 4, 3: 5}
RHOW = 3                                                  # the rho w field of the 5-field slab (d = 2)
MAN_COLS = ("d", "case", "role", "split", "source", "rid", "rung", "n", "k", "pick", "level", "attempt", "twin_class",
            "q_phi", "kappa0", "step_file", "rec_file", "index_sha256", "ustar_method", "label_rule",
            "ustar_residual_over_nu")
REC_ARR = ("u", "d_dep", "d_tight", "d_prev", "D_prev")


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(p, rows, cols=None):
    cols = list(cols or (rows[0].keys() if rows else []))
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(t, p)


def sha256_file(p, n=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha_arrays(**a):
    """= v2_stageb._sha_arrays (the index's sha256 column: the record's arrays, sorted by name)"""
    h = hashlib.sha256()
    for k in sorted(a):
        if a[k] is not None:
            h.update(k.encode())
            h.update(np.ascontiguousarray(a[k]).tobytes())
    return h.hexdigest()


def fnum(x, default=math.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------ manifest
def picks_of(rows):
    """pick per row: the lowest k of its (case, rung, n) = 'first', any other = 'random'"""
    lo = {}
    for r in rows:
        key = (r["case"], r["rung"], r["n"])
        lo[key] = min(lo.get(key, 10 ** 9), int(r["k"]))
    return ["first" if int(r["k"]) == lo[(r["case"], r["rung"], r["n"])] else "random" for r in rows]


def split_of(role, n):
    if role == "train":
        return "fit" if int(n) % 5 != 0 else "V"
    return role


def manifest_rows(d, index_rows, source, roles):
    """index rows of one source -> manifest rows (cases not in `roles` are left out and counted)"""
    out, skipped = [], {}
    pk = picks_of(index_rows)
    for r, p in zip(index_rows, pk):
        if r["case"] not in roles:
            skipped[r["case"]] = skipped.get(r["case"], 0) + 1
            continue
        role = roles[r["case"]][0]
        out.append(dict(d=d, case=r["case"], role=role, split=split_of(role, r["n"]), source=source, rid=r["rid"],
                        rung=r["rung"], n=r["n"], k=r["k"], pick=r.get("pick") or p, level=r.get("level") or "full",
                        attempt=r.get("attempt") or ("rejected" if r.get("twin_class") in ("L", "E") else "accepted"),
                        twin_class=r.get("twin_class", ""), q_phi=r.get("q_phi", ""), kappa0=r.get("kappa0", ""),
                        step_file=r["step_file"], rec_file=r["rec_file"], index_sha256=r.get("sha256", ""),
                        ustar_method=r.get("ustar_method", ""), label_rule=r.get("label_rule", ""),
                        ustar_residual_over_nu=r.get("ustar_residual_over_nu", "")))
    return out, skipped


def manifest3(index_by_source):
    """3-D: {source: index rows} -> (manifest rows, skipped counts); the order's roles (ROLES3) and sources"""
    rows, skipped = [], {}
    for src, idx in index_by_source.items():
        roles = {c: v for c, v in ROLES3.items() if v[1] == src}
        m, s = manifest_rows(3, idx, src, roles)
        rows += m
        skipped.update(s)
    return rows, skipped


# ------------------------------------------------------------------------------------------------ one record
class RecordError(Exception):
    pass


SLAB_REL_TOL = float(os.environ.get("B1_SLAB_REL_TOL", "0"))   # 0 = bitwise (default); a ruling may set a tolerance


def _slab_view(a, name):
    """d = 2: (5, N, N, nz) -> (4, N, N) after the checks: z-uniform and rho w == 0, bitwise by default; with
    B1_SLAB_REL_TOL = t > 0: max|a - a(z=0)| <= t max|a_f| per field and max|rho w| <= t max|rho u, rho v| (the 2-D lane
    measured, on real 16^2 records: states 1e-10, updates d up to 4e-3 of themselves, rho w of d up to 3.2e-4)"""
    a = np.asarray(a)
    if a.ndim != 4 or a.shape[0] != 5:
        raise RecordError("%s: slab shape %s, expected (5, N, N, nz)" % (name, a.shape))
    if SLAB_REL_TOL <= 0:
        if not np.all(a == a[..., :1]):
            raise RecordError("%s: not uniform in z (bitwise)" % name)
        if not np.all(a[RHOW] == 0):
            raise RecordError("%s: rho w is not zero (bitwise)" % name)
    else:
        sc = np.max(np.abs(a.reshape(5, -1)), axis=1)
        dz = np.max(np.abs(a - a[..., :1]).reshape(5, -1), axis=1)
        dz[RHOW] = 0.0                                   # rho w is tested against rho u, rho v below
        if np.any(dz > SLAB_REL_TOL * np.maximum(sc, 1e-300)):
            raise RecordError("%s: z variation %s above %g of max|a_f|" % (name, (dz / np.maximum(sc, 1e-300)).tolist(), SLAB_REL_TOL))
        if sc[RHOW] > SLAB_REL_TOL * max(sc[1], sc[2], 1e-300):
            raise RecordError("%s: rho w %.3e above %g of max|rho u, rho v|" % (name, sc[RHOW], SLAB_REL_TOL))
    return np.delete(a[..., 0], RHOW, axis=0)


def view(a, d, name):
    a = np.asarray(a, np.float64)
    if d == 2:
        return _slab_view(a, name)
    if a.ndim != d + 1 or a.shape[0] != NF[d]:
        raise RecordError("%s: shape %s for d = %d" % (name, a.shape, d))
    return a


def w_view(w, d):
    w = np.asarray(w, np.float64).reshape(-1)
    if d == 2:
        if w.size != 5:
            raise RecordError("w of size %d for the slab" % w.size)
        return np.delete(w, RHOW)
    if d == 1 and w.size == 1:
        return w
    if w.size != NF[d]:
        raise RecordError("w of size %d for d = %d" % (w.size, d))
    return w


def nrm_S(a, w):
    w2 = np.asarray(w, np.float64) ** 2
    return math.sqrt(float(np.sum(w2 * np.einsum("fi,fi->f", a.reshape(a.shape[0], -1), a.reshape(a.shape[0], -1)))))


def load(data_root, m, check_sha=True):
    """one manifest row -> the record in the network's view (dict); raises RecordError on any check"""
    d = int(m["d"])
    z = np.load(os.path.join(data_root, m["rec_file"]))
    s = np.load(os.path.join(data_root, m["step_file"]))
    arr = {k: (np.asarray(z[k]) if k in z.files else None) for k in REC_ARR}
    if check_sha and m.get("index_sha256"):
        got = sha_arrays(**arr)                         # 3-D (v2_stageb): the arrays' sha; 1-D / 2-D writers: the file's
        if got != m["index_sha256"] and sha256_file(os.path.join(data_root, m["rec_file"])) != m["index_sha256"]:
            raise RecordError("%s: arrays sha256 %s != index %s" % (m["rid"], got[:12], m["index_sha256"][:12]))
    uk, dk = view(arr["u"], d, "u"), view(arr["d_tight"], d, "d_tight")
    dp = np.zeros_like(dk) if arr["d_prev"] is None else view(arr["d_prev"], d, "d_prev")
    us = view(s["ustar"], d, "ustar")
    w = w_view(s["w"], d)
    nu = float(s["nu"]) if "nu" in s.files else math.nan
    for nm, a in (("u", uk), ("d_k", dk), ("d_prev", dp), ("ustar", us)):
        if not np.all(np.isfinite(a)):
            raise RecordError("%s: non-finite %s" % (m["rid"], nm))
    return dict(m=m, d=d, uk=uk, dk=dk, dprev=dp, ustar=us, w=w, nu=nu, h=float(s["h"]), dt=float(s["dt"]))


def xy(rec):
    """-> dict X (n_f, 2, *grid) float32, T (n_f, *grid) float64, s (n_f,), e, ne = |e|_S, nd = |d_k|_S, om (n_f,) =
    w_f^2 s_f^2 / |e|_S^2 (so sum_f om_f sum_i T^2 = 1: r^2 = sum_f om_f sum_i (T - y)^2), label_res_over_e"""
    dk, dp, w = rec["dk"], rec["dprev"], rec["w"]
    s = np.max(np.abs(dk.reshape(dk.shape[0], -1)), axis=1)
    inv = np.where(s > 0, 1.0 / np.where(s > 0, s, 1.0), 0.0).reshape((-1,) + (1,) * (dk.ndim - 1))
    X = np.stack([dk * inv, dp * inv], axis=1).astype(np.float32)
    e = rec["ustar"] - rec["uk"] - dk
    T = e * inv
    ne, nd = nrm_S(e, w), nrm_S(dk, w)
    if not ne > 0:
        raise RecordError("%s: |e|_S = %r" % (rec["m"]["rid"], ne))
    om = w ** 2 * s ** 2 / ne ** 2
    lr = fnum(rec["m"].get("ustar_residual_over_nu"))
    return dict(X=X, T=T, s=s, e=e, ne=ne, nd=nd, om=om, w=w,
                label_res_over_e=(lr * rec["nu"] / ne) if math.isfinite(lr) and math.isfinite(rec["nu"]) else math.nan)


def r_of(e, c, w):
    """r = |e - c|_S / |e|_S, and per field |e_f - c_f| / |e_f|"""
    R = (e - c).reshape(e.shape[0], -1)
    E = e.reshape(e.shape[0], -1)
    rf = np.sqrt(np.sum(R * R, axis=1) / np.maximum(np.sum(E * E, axis=1), 1e-300))
    return nrm_S(e - c, w) / nrm_S(e, w), rf


# ------------------------------------------------------------------------------------------------ the 3-D linear maps
def lin_W(path, key="W1"):
    """A-L1 (j4_cf save format: W, sigma -> W1 = W[0] sigma[0][:, None]) or R-1_nn.npz (W1 (5, 70)), A-L1's column order"""
    z = np.load(path)
    if key in z.files:
        W = np.asarray(z[key], np.float64)
    else:
        W = np.asarray(z["W"][0], np.float64) * np.asarray(z["sigma"][0], np.float64)[:, None]
    if W.shape != (5, 70):
        raise RecordError("%s: W1 shape %s, expected (5, 70)" % (path, W.shape))
    return W


OFF7 = [(None, 0), (0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]   # = j4_cf.offs_of((1,)), value at i + o e_ax


def lin_apply_np(W1, X):
    """y (5, *grid) = W1 x on A-L1's 70 features of the per-field inputs X (5, 2, n, n, n): column g * 7 + o, g < 5 the
    d_k / s of field g, g >= 5 the d_(k-1) / s of field g - 5 (x19 channels 0-9)"""
    F = np.concatenate([X[:, 0], X[:, 1]], axis=0).astype(np.float64)
    y = np.zeros((5,) + F.shape[1:])
    for oi, (ax, o) in enumerate(OFF7):
        Fs = F if ax is None else np.roll(F, -o, axis=1 + ax)
        y += np.einsum("fg,g...->f...", W1[:, oi::7], Fs)
    return y


def lin_apply_jax(W1, X):
    """the same in jax; X (B, 5, 2, n, n, n) -> (B, 5, n, n, n) float64"""
    import jax.numpy as jnp
    F = jnp.concatenate([X[:, :, 0], X[:, :, 1]], axis=1).astype(jnp.float64)
    y = 0.0
    W1 = jnp.asarray(W1, jnp.float64)
    for oi, (ax, o) in enumerate(OFF7):
        Fs = F if ax is None else jnp.roll(F, -o, axis=2 + ax)
        y = y + jnp.einsum("fg,bg...->bf...", W1[:, oi::7], Fs)
    return y
