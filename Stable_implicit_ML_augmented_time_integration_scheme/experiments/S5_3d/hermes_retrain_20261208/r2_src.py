"""r2_src.py -- the record set of the 8 Dec retrain (TRAINING_DATA_SPEC v2 + HERMES_LOCK_SPEC 2-5): the PRESENT records
(stage-1 path, the exact sources of stage 1c) MERGED with the NEW out-of-loop records of stage 2 (s2_record_index.csv,
record_path_version != 'stage1'), one manifest.  Numpy only; reads, never writes, a data folder.

A source (sources json, one entry per data folder):
  {"name", "kind": "lab" | "repo", "root", "d", "index" (lab; default record_index.csv), "version" ("stage1" = present,
   anything else = new), "roles" {case: train|select|eval} and / or "roles_file"}
  json top level: "sources": [...], "drop_cases": [...] (ruling of 3 Dec), "rho": {case: rho(L_cond) at the start state}
Inclusion rules, in this order (the first that applies is the record's `reason`; include = 1 only when none applies):
  piece                  level (or s2_level) == 'piece'                 spec v2 5: no piece record trains, in any d
  in_training_0          the row carries in_training = 0                (s2_tag_v2 / s2_records tags; never deleted)
  (fd_off = 1, the u* residual on the deployed map above 1e-11, is NOT a rule: Sanaa 9 Dec ~22:45 keeps those records,
  new and present alike, as stage 1c did; the 1 % label filter is the quality gate.  The flag is counted per source.)
  stage1_row_in_new_source  a new source's row with record_path_version 'stage1' (present records come from the present
                         sources only: no double count)
  keep_0, label_filter   new sources only: keep = 0 (cap, F5, no label log) or label_filter_ok = 0 (the 1 % filter).
                         Present records keep stage 1c's handling (no per-record filter); their 1 % count is reported.
  dropped_case           case named in drop_cases
  no_role / role_x       no role, or a role other than train / select / eval
  A case of the never-trained list (every KH case, the five 1-D test equations, kappa0 T^1.4, kappa0 T^3/rho) with role
  train is REFUSED (SourceError), never silently kept.
Splits: train -> 'fit' (n % 5 != 0) and 'V' (held, n % 5 == 0); select; eval.  A record id must be unique across sources
and one pass (d, case, N, n, k, level) may enter only once.  D = dt x rho(case) (or the row's own D column)."""
import csv
import hashlib
import json
import math
import os

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
STAGE1 = "stage1"
BANDS = (("0.4-0.6", 0.4, 0.6), ("0.6-1", 0.6, 1.0), ("1-2.5", 1.0, 2.5))
NEVER_TRAIN = ("KH", "F5_", "F7_", "F8_", "F9_", "F10_", "lecoanet", "sanmaulik", "T1p4", "T3rho", "T3_over_rho")
D_BANDS = ((0.0, 0.03), (0.03, 0.3), (0.3, 3.0), (3.0, 30.0), (30.0, 300.0), (300.0, math.inf))
MAN_COLS = ("d", "case", "role", "split", "source", "rid", "rung", "n", "k", "pick", "level", "attempt", "twin_class",
            "q_phi", "kappa0", "step_file", "rec_file", "index_sha256", "ustar_method", "label_rule",
            "ustar_residual_over_nu", "kind", "version", "include", "reason", "dt", "D", "band", "label_res_over_e",
            "rec_index", "rec_sha256", "step_sha256", "fd_off_flag", "case_label", "index_split")


class SourceError(Exception):
    pass


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(p, rows, cols):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    t = "%s.tmp%d" % (p, os.getpid())
    with open(t, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(t, p)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fnum(x, default=math.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def falsy(x):
    return str(x).strip() in ("0", "False", "false", "no")


def band_of(q):
    q = fnum(q)
    for nm, lo, hi in BANDS:
        if lo < q <= hi:
            return nm
    return "other"


def split_of(role, n, hold_every=5):
    if role == "train":
        return "fit" if int(n) % hold_every != 0 else "V"
    return role


def d_band(D):
    D = fnum(D)
    if not math.isfinite(D):
        return "unknown"
    for lo, hi in D_BANDS:
        if lo <= D < hi:
            return ("%g-%g" % (lo, hi)) if math.isfinite(hi) else (">=%g" % lo)
    return "unknown"


def load_sources(path):
    with open(path) as fh:
        J = json.load(fh)
    base = os.path.dirname(os.path.abspath(path))
    out = []
    for s in J["sources"]:
        s = dict(s)
        for k in ("name", "kind", "root", "d"):
            if k not in s:
                raise SourceError("source %r lacks %r" % (s.get("name"), k))
        if s["kind"] not in ("lab", "repo"):
            raise SourceError("source %s: kind %r" % (s["name"], s["kind"]))
        roles = {}
        rf = s.get("roles_file")
        if rf:
            for cand in (rf, os.path.join(base, rf), os.path.join(CODE, rf)):
                if os.path.isfile(cand):
                    roles.update(json.load(open(cand)))
                    break
            else:
                raise SourceError("source %s: roles_file %s not found" % (s["name"], rf))
        roles.update(s.get("roles") or {})
        s["roles"] = roles
        s.setdefault("version", STAGE1)
        s.setdefault("index", "record_index.csv")
        out.append(s)
    names = [s["name"] for s in out]
    if len(set(names)) != len(names):
        raise SourceError("duplicate source names %s" % names)
    return out, dict(drop_cases=list(J.get("drop_cases") or []), rho=dict(J.get("rho") or {}),
                     case_alias=dict(J.get("case_alias") or {}), D_case=dict(J.get("D_case") or {}))


def decide(src, row, drop_cases=()):
    """-> (role or None, reason; '' = included)"""
    lvl = (row.get("s2_level") or row.get("level") or "full").strip()
    role = src["roles"].get(row["case"]) or (row.get("role") or "").strip() or None
    if lvl == "piece":
        return role, "piece"
    if row.get("in_training") not in (None, "") and falsy(row["in_training"]):
        return role, "in_training_0:%s" % (row.get("in_training_reason") or "")
    if src["version"] != STAGE1:
        if (row.get("record_path_version") or "").strip() == STAGE1:
            return role, "stage1_row_in_new_source"
        if row.get("keep") not in (None, "") and falsy(row["keep"]):
            return role, "keep_0:%s" % (row.get("drop_reason") or "")
        if row.get("label_filter_ok") not in (None, "") and falsy(row["label_filter_ok"]):
            return role, "label_filter"
    if row["case"] in drop_cases:
        return role, "dropped_case"
    if role is None:
        return None, "no_role"
    if role not in ("train", "select", "eval"):
        return role, "role_%s" % role
    if role == "train" and any(p in row["case"] for p in NEVER_TRAIN):
        raise SourceError("case %s is never trained on but has role train (source %s)" % (row["case"], src["name"]))
    return role, ""


def _D(row, dt, rho):
    for k in ("D", "D_stiffness", "D_step"):
        v = fnum(row.get(k))
        if math.isfinite(v):
            return v
    v = fnum(rho)
    return dt * v if math.isfinite(v) and math.isfinite(dt) else math.nan


def _picks(rows):
    lo = {}
    for r in rows:
        key = (r["case"], r.get("rung"), r["n"])
        lo[key] = min(lo.get(key, 10 ** 9), int(r["k"]))
    return ["first" if int(r["k"]) == lo[(r["case"], r.get("rung"), r["n"])] else "random" for r in rows]


def lab_rows(src, drop_cases=(), hold_every=5, rho=None, alias=None):
    """alias {index case label: case}: records of a top-up label join their case (the one-record-per-case draw, the
    gate and the tables see ONE case); the index label is kept in case_label"""
    p = src["index"] if os.path.isabs(src["index"]) else os.path.join(src["root"], src["index"])
    rows = read_csv(p)
    for r in rows:
        r["case_label"] = r["case"]
        r["case"] = (alias or {}).get(r["case"], r["case"])
    pk = _picks(rows)
    out = []
    for r, pick in zip(rows, pk):
        role, why = decide(src, r, drop_cases)
        ver = STAGE1 if src["version"] == STAGE1 else (r.get("record_path_version") or src["version"])
        q = r.get("q_phi") if r.get("q_phi") not in (None, "") else r.get("rate_before")
        lr = fnum(r.get("label_res_over_ne"))
        dt = fnum(r.get("dt"))
        out.append(dict(d=int(src["d"]), case=r["case"], case_label=r["case_label"], index_split=r.get("split", ""),
                        role=role or "", split=split_of(role, r["n"], hold_every) if role else "",
                        source=src["name"], rid=r["rid"], rung=r.get("rung", ""), n=int(r["n"]), k=int(r["k"]),
                        pick=r.get("pick") or pick, level=(r.get("s2_level") or r.get("level") or "full"),
                        attempt=r.get("s2_attempt") or r.get("attempt") or
                        ("rejected" if r.get("twin_class") in ("L", "E") else "accepted"),
                        twin_class=r.get("twin_class", ""), q_phi=q if q is not None else "", kappa0=r.get("kappa0", ""),
                        step_file=r["step_file"], rec_file=r["rec_file"], index_sha256=r.get("sha256", ""),
                        ustar_method=r.get("ustar_method", ""), label_rule=r.get("label_rule", ""),
                        ustar_residual_over_nu=r.get("ustar_residual_over_nu", ""), kind="lab", version=ver,
                        include=int(not why), reason=why, dt=dt, D=_D(r, dt, (rho or {}).get(r["case"])), band=band_of(q),
                        label_res_over_e=lr if math.isfinite(lr) else "", rec_index="",
                        fd_off_flag=int(str(r.get("fd_off", "")).strip() in ("1", "True", "true"))))
    return out


def read_repo_file(p):
    z = np.load(p, allow_pickle=False)
    n = int(z["n"])
    recs = [dict() for _ in range(n)]
    for k in z.files:
        if "." in k and k.startswith("r"):
            i, name = k[1:].split(".", 1)
            recs[int(i)][name] = z[k]
    meta = json.loads(str(z["meta"]))
    return recs, meta.get("records", [{}] * n)


def repo_rows(src, drop_cases=(), hold_every=5, rho=None, tol=0.01):
    import glob
    out = []
    for p in sorted(glob.glob(os.path.join(src["root"], src.get("pattern", "*.npz")))):
        _, metas = read_repo_file(p)
        for i, m in enumerate(metas):
            case = m.get("case", "")
            role = src["roles"].get(case) or m.get("role") or None
            why = ("piece" if m.get("piece") else
                   "in_training_0" if m.get("in_training") is not None and falsy(m["in_training"]) else
                   "label_filter" if (not m.get("ustar_ok", True)) or not fnum(m.get("label_res")) < tol else
                   "dropped_case" if case in drop_cases else "no_role" if not role else "")
            if role == "train" and not why and any(x in case for x in NEVER_TRAIN):
                raise SourceError("case %s is never trained on but has role train (source %s)" % (case, src["name"]))
            dt = fnum(m.get("dt"))
            q = m.get("q_gate")
            out.append(dict(d=int(src["d"]), case=case, role=role or "", split=split_of(role, m.get("n", 0), hold_every) if role else "",
                            source=src["name"], rid="%s#%d" % (os.path.basename(p), i), rung=m.get("N", ""),
                            n=int(m.get("n", 0)), k=int(m.get("k", 0)), pick="", level="piece" if m.get("piece") else "full",
                            attempt=m.get("outcome") or "", twin_class="", q_phi=q if q is not None else "", kappa0="",
                            step_file="", rec_file=os.path.basename(p), index_sha256="", ustar_method=m.get("ustar_method") or "",
                            label_rule="", ustar_residual_over_nu="", kind="repo", version=m.get("record_path_version") or src["version"],
                            include=int(not why), reason=why, dt=dt, D=_D(m, dt, (rho or {}).get(case)), band=band_of(q),
                            label_res_over_e=fnum(m.get("label_res")), rec_index=i))
    return out


def fd_off_counts(rows):
    """{source: (records with fd_off = 1, of them included)} -- reported only, never a gate (Sanaa 9 Dec ~22:45)"""
    out = {}
    for r in rows:
        if r.get("fd_off_flag"):
            n, i = out.get(r["source"], (0, 0))
            out[r["source"]] = (n + 1, i + int(r["include"]))
    return out


def _hash_or_missing(p):
    return p, (sha256_file(p) if os.path.exists(p) else "MISSING")


def hash_paths(paths, workers=1):
    """{path: sha256 | 'MISSING'}; workers > 1 = a thread pool over the paths (hashlib releases the GIL on the 4 MiB
    updates; same values as the serial loop)"""
    paths = list(dict.fromkeys(paths))
    if workers <= 1 or len(paths) < 2:
        return dict(_hash_or_missing(p) for p in paths)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(_hash_or_missing, paths))


def manifest(sources, extra, hold_every=5, hash_files=True, hash_workers=1):
    rows = []
    for s in sources:
        if s["kind"] == "lab":
            rows += lab_rows(s, extra.get("drop_cases", ()), hold_every, extra.get("rho"), extra.get("case_alias"))
        else:
            rows += repo_rows(s, extra.get("drop_cases", ()), hold_every, extra.get("rho"))
    for r in rows:
        if r["case"] in (extra.get("D_case") or {}):
            r["D"] = float(extra["D_case"][r["case"]])
    seen, passes = {}, {}
    for r in rows:
        if r["rid"] in seen:
            raise SourceError("record id %s in sources %s and %s" % (r["rid"], seen[r["rid"]], r["source"]))
        seen[r["rid"]] = r["source"]
        if r["include"]:
            k = (r["d"], r["case"], str(r["rung"]), str(r["dt"]) if r["kind"] == "repo" else "", r["n"], r["k"], r["level"])
            if k in passes:
                raise SourceError("records %s and %s are the same pass" % (passes[k], r["rid"]))
            passes[k] = r["rid"]
    if hash_files:
        roots = {s["name"]: s["root"] for s in sources}
        cache = {}
        if hash_workers > 1:
            cache = hash_paths([os.path.join(roots[r["source"]], r[f]) for r in rows
                                for f in ("rec_file", "step_file") if r[f]], hash_workers)
        for r in rows:
            for f, c in (("rec_file", "rec_sha256"), ("step_file", "step_sha256")):
                if r[f]:
                    p = os.path.join(roots[r["source"]], r[f])
                    if p not in cache:
                        cache[p] = sha256_file(p) if os.path.exists(p) else "MISSING"
                    r[c] = cache[p]
    return rows


def counts(rows):
    inc, exc = {}, {}
    for r in rows:
        if int(r["include"]):
            k = (int(r["d"]), r["case"], r["role"], r["split"], r["version"])
            inc[k] = inc.get(k, 0) + 1
        else:
            k = (int(r["d"]), r["case"], r["source"], r["reason"].split(":")[0])
            exc[k] = exc.get(k, 0) + 1
    return inc, exc


def coverage(rows, roles=("train",)):
    """{(d, D band, present | new, fit | V): records}: INCLUDED records only (pieces and every other exclusion are out),
    role train, split kept apart (fit = trained on; V = held steps n % 5 == 0, evaluated only)"""
    out = {}
    for r in rows:
        if not int(r["include"]) or r["role"] not in roles:
            continue
        k = (int(r["d"]), d_band(r["D"]), "present" if r["version"] == STAGE1 else "new", r["split"])
        out[k] = out.get(k, 0) + 1
    return out


def coverage_md(rows):
    cov = coverage(rows)
    bands = [d_band(lo) for lo, _ in D_BANDS] + ["unknown"]
    L = ["# Records of the training cases per stiffness band D = dt x rho(L_cond) at the record's step size", "",
         "Population: INCLUDED records only (piece records, in_training 0, new-source keep 0 / label-filter failures, "
         "stage-1 rows in a new index and the ruled-out cases are NOT counted), role train. 'fit' = the records the "
         "network is trained on; 'held' = the held steps (n % 5 == 0) of the same cases, evaluated only, never trained on. "
         "'unknown' = no rho for the case yet.", "",
         "| d | D band | present fit | present held | new fit | new held | fit total |", "|---|---|---|---|---|---|---|"]
    for d in sorted({k[0] for k in cov}):
        for b in bands:
            v = [cov.get((d, b, g, sp), 0) for g, sp in (("present", "fit"), ("present", "V"), ("new", "fit"), ("new", "V"))]
            if any(v):
                L.append("| %d | %s | %d | %d | %d | %d | %d |" % (d, b, v[0], v[1], v[2], v[3], v[0] + v[2]))
        tot = [sum(cov.get((d, b, g, sp), 0) for b in bands) for g, sp in (("present", "fit"), ("present", "V"), ("new", "fit"), ("new", "V"))]
        L.append("| %d | all | %d | %d | %d | %d | %d |" % (d, tot[0], tot[1], tot[2], tot[3], tot[0] + tot[2]))
    return "\n".join(L) + "\n"


def load_repo_record(root, m):
    """repo-format record -> the b1_rec.load dict (uk = 0, ustar = e + d_k, so e = ustar - uk - d_k exactly)"""
    recs, _ = read_repo_file(os.path.join(root, m["rec_file"]))
    r = recs[int(m["rec_index"])]
    dk = np.asarray(r["dk"], np.float64)
    e = np.asarray(r["e"], np.float64)
    if not (np.all(np.isfinite(dk)) and np.all(np.isfinite(e)) and np.all(np.isfinite(r["dprev"]))):
        raise SourceError("%s: non-finite arrays" % m["rid"])
    return dict(m=m, d=int(m["d"]), uk=np.zeros_like(dk), dk=dk, dprev=np.asarray(r["dprev"], np.float64),
                ustar=e + dk, w=np.asarray(r["w"], np.float64).reshape(-1), nu=math.nan, h=math.nan, dt=fnum(m.get("dt")))
