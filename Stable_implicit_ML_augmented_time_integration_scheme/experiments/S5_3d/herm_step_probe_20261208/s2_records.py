"""s2_records.py -- stage 2 of TRAINING_DATA_SPEC (8 Dec 2026), sections 5-7 and 10, ADDITIVE over the stage-1 record path.
Numpy only.  It never writes into, renames or deletes a stage-1 file: it READS a finished stage-1-format data folder
(<data>/record_index.csv + steps/ + recs/, written by the unchanged writers: v2_stageb gen (d = 2, 3) or b1_job (d = 1))
and writes NEW files beside it:
  <data>/s2_record_index.csv   every index row + the S2_COLS below (the stage-1 columns are copied, never changed)
  <out>/RECORDS_MANIFEST.csv   one row per record: the non-array fields of spec section 6 (+ the file sha256s)
  <out>/RECORD_COUNTS.md       the section-7 counts (step size x rate band x full / piece x accepted / rejected), cells < 20
                               flagged, the label-filter share, the STOP flags
  <out>/s2_checks.json         every section-7 check, per case, machine-readable
  <out>/SHA256_MANIFEST.csv    path, bytes, sha256 of every file of <data> (section 7: sha256 of every file)

What is ADDED to each record (S2_COLS), and why (spec item -> column):
  6   case meta from the case json: dim, grid, law, coef (the conduction level), matched_to, role, ladder_status (lead's
      rule 8 Dec: "proposed, not confirmed by Sanaa" until she confirms the ladder), lock, exit_rule, source = out-of-loop
  6   level (full | piece) and piece_depth, attempt (accepted | rejected), rate_before (the plain rate q at the pass)
  6   label method / rule (stage-1 columns ustar_method / label_rule, copied), label_res (|d(u*)| in the stop norm),
      ne = |u* - u_k - d_k| in the stop norm (the target norm), label_res_over_ne = label_res / ne
  5   label_filter_ok = label_res_over_ne < 0.01 (the 1 % filter; stage 1 has no such per-record filter: it is MISSING
      there and added here; a failing record is KEPT in the index with label_filter_ok = 0, never deleted)
  4   held = 1 on every 5th step (n % 5 == 0) of a training case (stage 1's rule, b1_rec.split_of / b1_job fitv)
  7   rate_band (0.4-0.6 | 0.6-1 | 1-2.5), d_norm_rec / d_over_floor_rec (|d_k| of the stored solver's d_k, recomputed),
      identity_rec_ok (recomputed |d_k| == the run's value to 1e-5), finite_ok, ne_index_ok (the stage-1 ne, where the
      writer stored one, equals the recomputed one to 1e-8)
Norms: the weighted norm of the stop test, |a|_S = sqrt(sum_f w_f^2 sum_i a_fi^2) with the step file's w (v2_unroll.wnorm
on (n_f, ...) arrays, w per field; d = 1: w = (1,), the 1-D stop norm is the plain 2-norm).  floor = 3e-10 nu (full steps,
the lock threshold); 1-D pieces: piece tolerance 1e-7 x nu_piece (b1_select.piece_picks), taken from the index's floor."""
import csv
import hashlib
import json
import math
import os

import numpy as np

FLOOR_OVER_NU = 3.0e-10
FILTER = 0.01                      # spec 5: keep only label residual < 1 % of the target norm
STOP_FILTER_FRAC = 0.10            # spec 11: > 10 % of a case's records fail the filter -> STOP
MIN_CELL = 20                      # spec 7: cells with fewer than 20 records are flagged
ID_TOL = 1e-5                      # spec 7: |d_k| of every picked pass equals the run's value to 1e-5
NE_TOL = 1e-8
LADDER_UNCONFIRMED = "proposed, not confirmed by Sanaa"
V_STAGE1 = "stage1"                # record_path_version: a reproduced / present record of the stage-1 path
V_NEW = "spec-v1, 8 Dec"           # the stage-2 path of the lead's rulings of 8 Dec evening (s2_gen / s2_1d_wrap)
F5_TOL = 1e-12
RECORD_CAP = 650                   # lead's ruling (8 Dec, provisional): kept records per case and version stay <= ~650
EXTRA_PICK = "rate_1_2p5_all"      # F3 extras (s2_job / s2_gen / s2_1d_wrap): counted inside the cap, thinned last
BANDS = (("0.4-0.6", 0.4, 0.6), ("0.6-1", 0.6, 1.0), ("1-2.5", 1.0, 2.5))
S2_COLS = ("chain", "case_keep", "case_level_coef", "case_level_D", "case_D_window", "case_level_rho", "case_D_at_largest_step",
           "case_start_sha256", "record_path_version", "case_id", "in_training", "in_training_reason", "keep", "drop_reason", "f5", "label_order", "dim", "grid", "law", "coef", "matched_to", "role", "ladder_status", "lock", "exit_rule", "s2_source",
           "s2_level", "piece_depth", "s2_attempt", "rate_before", "rate_band", "held", "label_method", "label_rule_s2",
           "label_res", "ne_rec", "label_res_over_ne", "label_filter_ok", "d_norm_rec", "d_over_floor_rec",
           "identity_rec_ok", "census_identity_ok", "finite_ok", "ne_index_ok", "rec_sha256_file", "step_sha256_file")
MAN_COLS = ("record_path_version", "gen_node", "gen_cpu_model", "rid", "case", "case_id", "dim", "grid", "law", "coef", "matched_to", "role", "ladder_status", "lock", "exit_rule", "dt",
            "N", "n", "k", "s2_level", "piece_depth", "s2_attempt", "s2_source", "rate_before", "rate_band", "held",
            "twin_class", "pick", "label_method", "label_rule_s2", "label_res", "ne_rec", "label_res_over_ne",
            "label_filter_ok", "d_over_floor_rec", "identity_rec_ok", "census_identity_ok", "finite_ok", "step_file",
            "rec_file", "step_sha256_file", "rec_sha256_file", "keep", "drop_reason", "f5", "label_order", "in_training",
            "in_training_reason", "level", "label_filter_ok") + ("chain",) + tuple("case_" + k for k in ("keep", "level_coef",
                                                                                                    "level_D", "D_window", "level_rho",
                                                                                                    "D_at_largest_step",
                                                                                                    "start_sha256"))
CASE_META = ("keep", "level_coef", "level_D", "D_window", "level_rho", "D_at_largest_step", "start_sha256")
# D definitions (main session ruling 9 Dec): level_D = D_level = dt_ref x rho(L_cond) at the setup state (t0 1.2);
# D_window = dt_ref x rho(L_cond) at the probe / record window start (t0 + the reference build's warm-up), the state the
# records come from -- the coverage table and the retrain manifest use D_window
PIECES_OUT = "v2: pieces excluded"  # spec v2 section 5 (Sanaa 8 Dec 20:16): piece records stay in their files, out of training


def set_in_training(rows):
    """in_training = kept AND a full-step record (spec v2 5: no piece record trains, in any dimension); the reason when not"""
    for r in rows:
        piece = (r.get("s2_level") or r.get("level") or "full") == "piece"
        keep = str(r.get("keep", "1")) == "1"
        r["in_training"] = int(keep and not piece)
        r["in_training_reason"] = PIECES_OUT if piece else ("" if keep else (r.get("drop_reason") or "dropped"))
    return rows
REC_ARR = ("u", "d_dep", "d_tight", "d_prev", "D_prev")
FINITE_EXEMPT = ("e_ref",)          # the step file's e_ref is NaN by design on pieces / the first steps (tg2_job FINITE_EXEMPT)


# ------------------------------------------------------------------------------------------------ io
def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(p, rows, cols):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(t, p)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha_arrays(**a):
    """= v2_stageb._sha_arrays (the 3-D index's sha256 column)"""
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


def _f(x):
    """floats by repr (shortest round-trip, always with a decimal point or exponent); None -> ''"""
    if x is None:
        return ""
    if isinstance(x, float):
        return repr(x)
    return x


# ------------------------------------------------------------------------------------------------ norms
def wnorm(a, w):
    """|a|_S = sqrt(sum_f w_f^2 sum_i a_fi^2); a (n_f, ...), w (n_f,) or (1,)"""
    a = np.asarray(a, np.float64)
    w = np.asarray(w, np.float64).reshape(-1)
    nf = a.shape[0]
    if w.size == 1 and nf != 1:
        w = np.full(nf, float(w[0]))
    if w.size != nf:
        raise ValueError("w of size %d for %d fields" % (w.size, nf))
    s = np.einsum("fi,fi->f", a.reshape(nf, -1), a.reshape(nf, -1))
    return math.sqrt(float(np.sum(w * w * s)))


def band_of(q):
    q = fnum(q)
    if not math.isfinite(q):
        return ""
    for name, lo, hi in BANDS:
        if lo < q <= hi:
            return name
    return "out"


# ------------------------------------------------------------------------------------------------ one record
def label_logs(data):
    """{ustar sha256: entry} of every label-log line under <data>/s2_label_log (s2_gen / s2_1d_wrap; the later line wins)"""
    out = {}
    d = os.path.join(data, "s2_label_log")
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if not f.endswith(".jsonl"):
            continue
        for line in open(os.path.join(d, f)):
            line = line.strip()
            if line:
                e = json.loads(line)
                if e.get("ustar_sha256"):
                    out[e["ustar_sha256"]] = e
    return out


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def augment_row(data, r, meta, d, logs=None):
    """one index row -> the S2_COLS dict (reads its step / rec files; the row itself is not modified).  logs = the label
    logs ({ustar sha: entry}); the new path (V_NEW) needs its row's entry (the F5 flag, the label order)"""
    s = np.load(os.path.join(data, r["step_file"]))
    z = np.load(os.path.join(data, r["rec_file"]))
    arr = {k: (np.asarray(z[k], np.float64) if k in z.files else None) for k in REC_ARR}
    u, dt_, dd = arr["u"], arr["d_tight"], arr["d_dep"]
    us = np.asarray(s["ustar"], np.float64)
    w = np.asarray(s["w"], np.float64).reshape(-1)
    nu = float(s["nu"])
    fin = all(np.all(np.isfinite(np.asarray(z[k], np.float64))) for k in z.files) and all(
        np.all(np.isfinite(np.asarray(s[k], np.float64))) for k in s.files if k not in FINITE_EXEMPT)
    e = us - u - dt_
    ne = wnorm(e, w)
    level = r.get("level") or "full"
    floor = fnum(r.get("floor"))
    if not math.isfinite(floor):
        floor = FLOOR_OVER_NU * nu
    dn = wnorm(dd, w)
    dof = dn / floor if floor > 0 else math.nan
    ref = fnum(r.get("d_over_floor"))
    id_ok = math.isfinite(ref) and abs(dof - ref) <= ID_TOL * max(abs(ref), 1e-300)
    cref = fnum(r.get("census_d_over_floor"))
    cen_ok = "" if not math.isfinite(cref) else int(abs(ref - cref) <= ID_TOL * max(abs(cref), 1e-300))
    # the label residual |d(u*)| in the stop norm: the writer's own number (|Psi(u*) - u*|_S / nu x nu); d = 1 stores
    # label_res directly (b1_job), d = 2, 3 store ustar_residual_over_nu (v2_stageb gen)
    lres = fnum(r.get("label_res"))
    if not math.isfinite(lres):
        lres = fnum(r.get("ustar_residual_over_nu")) * nu
    ratio = lres / ne if ne > 0 else math.inf
    nei = fnum(r.get("ne"))
    ne_ok = "" if not math.isfinite(nei) else int(abs(nei - ne) <= NE_TOL * max(ne, 1e-300))
    att = r.get("attempt") or ("rejected" if r.get("twin_class") in ("L", "E") else "accepted")
    q = fnum(r.get("q_phi"))
    role = meta.get("role", "")
    ver = r.get("record_path_version") or meta.get("record_path_version") or V_NEW
    ent = (logs or {}).get(sha_arr(us)) if ver == V_NEW else None
    f5 = "" if ent is None else int(bool(ent.get("f5")))
    filt = int(math.isfinite(ratio) and ratio < FILTER)
    why = []
    if not filt:
        why.append("label_filter_1pct")
    if f5 == 1:
        why.append("f5_ustar_is_accepted_state")
    if ver == V_NEW and ent is None:
        why.append("no_label_log")
    return dict(chain=meta.get("chain", ""), **{"case_" + k: _f(meta.get(k)) if isinstance(meta.get(k), float) else
                                                 meta.get(k, "") for k in CASE_META},
                record_path_version=ver, case_id=meta.get("case", r["case"]), keep=int(not why), drop_reason="+".join(why),
                f5=f5, label_order=(ent or {}).get("order", "stage1 (L / E Newton first)" if ver == V_STAGE1 else ""),
                dim=d, grid=meta.get("grid", ""), law=meta.get("law", ""), coef=_f(meta.get("coef")),
                matched_to=_f(meta.get("matched_to")), role=role,
                ladder_status=meta.get("ladder_status") or LADDER_UNCONFIRMED, lock=meta.get("lock", ""),
                exit_rule=meta.get("exit_rule", "ON"), s2_source="out-of-loop", s2_level=level,
                piece_depth=r.get("piece_depth", "") if level == "piece" else "", s2_attempt=att,
                rate_before=_f(q), rate_band=band_of(q),
                held=int(role == "train" and int(r["n"]) % 5 == 0), label_method=r.get("ustar_method", ""),
                label_rule_s2=r.get("label_rule", ""), label_res=_f(lres), ne_rec=_f(ne), label_res_over_ne=_f(ratio),
                label_filter_ok=filt, d_norm_rec=_f(dn), d_over_floor_rec=_f(dof),
                identity_rec_ok=int(id_ok), census_identity_ok=cen_ok, finite_ok=int(fin), ne_index_ok=ne_ok,
                rec_sha256_file=sha_file(os.path.join(data, r["rec_file"])),
                step_sha256_file=sha_file(os.path.join(data, r["step_file"])))


def augment(data, metas, d, index_names=("record_index.csv", "piece_record_index.csv"), out_name="s2_record_index.csv"):
    """every row of <data>/<index_names> (those present) -> <data>/<out_name> (the row + S2_COLS); metas = {index case
    label: case-json entry}; a row of a case not in metas is refused (the driver ran only the json's cases)"""
    if isinstance(index_names, str):
        index_names = (index_names,)
    rows, cols = [], []
    for nm in index_names:
        p = os.path.join(data, nm)
        if not os.path.isfile(p):
            continue
        rs = read_csv(p)
        for c in (list(rs[0].keys()) if rs else []):
            if c not in cols:
                cols.append(c)
        rows += rs
    logs = label_logs(data)
    out = []
    for r in rows:
        if r["case"] not in metas:
            raise KeyError("s2_records: case %s of %s is not in the case json" % (r["case"], index_names))
        out.append(dict(r, **augment_row(data, r, metas[r["case"]], d, logs)))
    write_csv(os.path.join(data, out_name), out, cols + [c for c in S2_COLS if c not in cols])
    return out


# ------------------------------------------------------------------------------------------------ the record cap
def group_key(r):
    """the unit of the counts, checks and cap: one case of the json on one grid / census label, one record path version
    ('case_id [index label] | version'; 1-D: one grid of the case, as stage 1 counted its 1-D cases)"""
    cid, lab = r.get("case_id") or r["case"], r["case"]
    return "%s | %s" % (cid if cid == lab else "%s [%s]" % (cid, lab), r.get("record_path_version", ""))


def _water(sizes, budget):
    """even allocation of `budget` over cells of `sizes` ({cell: n}): the largest level L with sum min(n, L) <= budget, the
    remainder (budget - that sum) one each to the still-unsatisfied cells in sorted cell order -> {cell: kept}"""
    cells = sorted(sizes)
    if budget >= sum(sizes.values()):
        return dict(sizes)
    if budget <= 0:
        return {c: 0 for c in cells}
    lo, hi = 0, max(sizes.values())
    while lo < hi:                                       # the largest L with sum min(n, L) <= budget
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in sizes.values()) <= budget:
            lo = mid
        else:
            hi = mid - 1
    out = {c: min(sizes[c], lo) for c in cells}
    rest = budget - sum(out.values())
    for c in cells:
        if rest <= 0:
            break
        if sizes[c] > out[c]:
            out[c] += 1
            rest -= 1
    return out


def _order(rows, tag):
    """a seeded, deterministic order of rows (by sha256 of tag + rid): which records of a cell are kept first"""
    return sorted(rows, key=lambda r: hashlib.sha256(("%s|%s" % (tag, r["rid"])).encode()).hexdigest())


def thin(rows, cap=RECORD_CAP):
    """the per-case cap on the KEPT new-path records (rows of one data folder; stage-1 records are never thinned):
    cell = (step size N, rate band); non-extra records are thinned first, evenly over the cells (water-filling, the
    budget = cap - extras when >= 0), then -- only if the extras alone exceed the cap -- the F3 extras the same way.  Inside
    a cell the kept records are the first of a seeded order (sha256 of case | version | cell | rid).  Thinned records get
    keep = 0, drop_reason 'cap_<cap>'.  -> {case | version: report} (cap, before, after, per-cell kept / thinned)"""
    rep = {}
    by = {}
    for r in rows:
        if r.get("record_path_version") == V_NEW and str(r.get("keep")) == "1" and r.get("s2_level", "full") != "piece":
            by.setdefault(group_key(r), []).append(r)
    for key, rs in sorted(by.items()):
        n0 = len(rs)
        cells = {}
        for r in rs:
            cells.setdefault((int(r["rung"]), r["rate_band"]), {"x": [], "o": []})[
                "x" if r.get("pick") == EXTRA_PICK else "o"].append(r)
        before = {c: (len(v["o"]), len(v["x"])) for c, v in cells.items()}
        if n0 > cap:
            nx = sum(len(v["x"]) for v in cells.values())
            ko = _water({c: len(v["o"]) for c, v in cells.items()}, max(0, cap - nx))
            kx = _water({c: len(v["x"]) for c, v in cells.items()}, cap - sum(ko.values()))
            for c, v in cells.items():
                for grp, k in (("o", ko[c]), ("x", kx[c])):
                    for r in _order(v[grp], "%s|%s|%s" % (key, c, grp))[k:]:
                        r["keep"] = 0
                        r["drop_reason"] = "+".join(x for x in (r.get("drop_reason"), "cap_%d" % cap) if x)
        after = {c: (sum(1 for r in v["o"] if str(r["keep"]) == "1"), sum(1 for r in v["x"] if str(r["keep"]) == "1"))
                 for c, v in cells.items()}
        rep[key] = dict(cap=cap, before=n0, after=sum(a + b for a, b in after.values()), thinned=n0 > cap,
                        cells={"N%d|%s" % c: dict(before_other=before[c][0], before_extra=before[c][1],
                                                 kept_other=after[c][0], kept_extra=after[c][1])
                               for c in sorted(cells)},
                        rule="cells = (N, rate band); other records thinned first, evenly (water-filling), then the F3 "
                             "extras; seeded by sha256(case | version | cell | rid)")
    return rep


# ------------------------------------------------------------------------------------------------ the pre-generation cap
PRECAP_MARGIN_FRAC = 0.15          # scratch incident 9 Dec (s2 A 32405604, ~170 GB/h): the cap is replayed on the SELECTED
PRECAP_MARGIN_MIN = 3              # passes before generation; each truncated cell keeps its thin() allocation + this margin


def precap_rows(passes, meta, label):
    """selected net-off passes (sel_s2/selected_passes_netoff.csv rows of one case label) -> the pseudo index rows thin()
    sees for them: rid = v2_stageb gen's '%s|%d|%d|%d|netoff|0', rate band of the pass's census rate (q_phi), and NO pick
    column (v2_stageb INDEX_COLS carries none: every full-step record is an 'o' row in thin())"""
    out = []
    for p in passes:
        if p["case"] != label:
            continue
        out.append(dict(rid="%s|%d|%d|%d|netoff|0" % (label, int(p["rung"]), int(p["n"]), int(p["k"])), case=label,
                        case_id=meta.get("case", label), rung=int(p["rung"]), n=int(p["n"]), k=int(p["k"]),
                        rate_band=band_of(p.get("q_phi")), record_path_version=V_NEW, keep=1, s2_level="full"))
    return out


def precap(passes, meta, label, cap, frac=PRECAP_MARGIN_FRAC, mn=PRECAP_MARGIN_MIN):
    """-> (kept pass rows, report).  thin() on the pseudo rows gives each (N, band) cell its allocation k_c; a cell keeps
    the first min(n_c, k_c + max(mn, ceil(frac k_c))) passes of thin()'s own seeded order.  The final thin() after
    generation then keeps exactly the records an unfixed run keeps whenever every truncated cell still holds at least
    one unkept survivor (precap_check verifies it on the finished index)."""
    rows = precap_rows(passes, meta, label)
    n0 = len(rows)
    rep = dict(cap=int(cap), passes_before=n0, margin_frac=frac, margin_min=mn, truncated_cells={}, cells={})
    if n0 <= int(cap):
        rep.update(passes_after=n0, truncated=False)
        return [p for p in passes if p["case"] == label], rep
    tr = [dict(r) for r in rows]
    caps = thin(tr, int(cap))
    if len(caps) != 1:
        raise ValueError("precap: %d thin groups for label %s (one expected)" % (len(caps), label))
    key = list(caps)[0]
    cells = {}
    for r in tr:
        cells.setdefault((int(r["rung"]), r["rate_band"]), []).append(r)
    keep = set()
    for c, v in sorted(cells.items()):
        kc = sum(1 for r in v if str(r["keep"]) == "1")
        m = min(len(v), kc + max(int(mn), int(math.ceil(frac * kc))))
        order = _order(v, "%s|%s|%s" % (key, c, "o"))
        keep.update(r["rid"] for r in order[:m])
        rep["cells"]["N%d|%s" % c] = dict(n=len(v), alloc=kc, generated=m)
        if m < len(v):
            rep["truncated_cells"]["N%d|%s" % c] = dict(n=len(v), alloc=kc, generated=m,
                                                         rids=sorted(r["rid"] for r in order[:m]))
    rid_of = lambda p: "%s|%d|%d|%d|netoff|0" % (label, int(p["rung"]), int(p["n"]), int(p["k"]))   # noqa: E731
    kept = [p for p in passes if p["case"] == label and rid_of(p) in keep]
    rep.update(passes_after=len(kept), truncated=bool(rep["truncated_cells"]), group=key)
    return kept, rep


def precap_check(rows, rep):
    """on the finished, thinned s2_record_index rows of the case: (a) every record's final rate band equals the pre-cap
    band of its pass; (b) every truncated cell holds at least one survivor (keep-eligible before the cap) that the final
    cap did NOT keep -- then the final thin() over the generated subset equals thin() over every selected pass (same
    water level, same seeded-order prefix).  -> (ok, detail)"""
    bad = []
    tc = rep.get("truncated_cells") or {}
    want = {}
    for cell, v in tc.items():
        for rid in v["rids"]:
            want[rid] = cell
    seen = {}
    for r in rows:
        if r.get("record_path_version") != V_NEW or r.get("s2_level", "full") == "piece":
            continue
        cell = "N%d|%s" % (int(r["rung"]), r["rate_band"])
        if r["rid"] in want and want[r["rid"]] != cell:
            bad.append("band moved: %s pre-cap %s final %s" % (r["rid"], want[r["rid"]], cell))
        if cell in tc:
            s = seen.setdefault(cell, dict(survivors=0, kept=0))
            dr = str(r.get("drop_reason") or "")
            surv = str(r["keep"]) == "1" or (dr and all(x.startswith("cap_") for x in dr.split("+")))
            s["survivors"] += int(bool(surv))
            s["kept"] += int(str(r["keep"]) == "1")
    for cell in tc:
        s = seen.get(cell, dict(survivors=0, kept=0))
        if not s["survivors"] > s["kept"]:
            bad.append("truncated cell %s exhausted: %d survivors, %d kept" % (cell, s["survivors"], s["kept"]))
    return not bad, dict(bad=bad, cells=seen, truncated=len(tc))


# ------------------------------------------------------------------------------------------------ section 7
def counts(rows):
    """{(case, dt, N, band, level, attempt): n}"""
    c = {}
    for r in rows:
        if str(r.get("keep", "1")) != "1" or r.get("s2_level", "full") == "piece":
            continue
        key = (r["case"], r["dt"], str(r["rung"]), r["rate_band"], r["s2_level"], r["s2_attempt"])
        c[key] = c.get(key, 0) + 1
    return c


def checks(rows, metas):
    """section 7 per case -> dict; STOP flags: identity, finite, label filter > 10 %, ne mismatch"""
    by = {}
    for r in rows:
        by.setdefault(group_key(r), []).append(r)
    out = {}
    for case, rs in sorted(by.items()):
        n = len(rs)
        f5n = sum(1 for r in rs if str(r.get("f5")) == "1")
        nolog = sum(1 for r in rs if "no_label_log" in (r.get("drop_reason") or ""))
        kept = sum(1 for r in rs if str(r.get("keep", "1")) == "1" and r.get("s2_level", "full") != "piece")
        npiece = sum(1 for r in rs if r.get("s2_level") == "piece")
        nf = sum(1 for r in rs if str(r["label_filter_ok"]) != "1")
        cen_bad = [r["rid"] for r in rs if str(r["census_identity_ok"]) == "0"]
        cells = {}
        for k, v in counts(rs).items():
            cells["|".join(k[1:])] = v
        expected = []
        for N in sorted({str(r["rung"]) for r in rs}, key=int):
            dt = next(r["dt"] for r in rs if str(r["rung"]) == N)
            for b, _, _ in BANDS:
                for lv in sorted({r["s2_level"] for r in rs if r["s2_level"] != "piece"} or {"full"}):
                    for at in ("accepted", "rejected"):
                        expected.append("|".join((dt, N, b, lv, at)))
        small = {k: cells.get(k, 0) for k in expected if cells.get(k, 0) < MIN_CELL}
        o = dict(records=n, identity_rec_bad=[r["rid"] for r in rs if str(r["identity_rec_ok"]) != "1"],
                 census_identity_bad=cen_bad, nonfinite=[r["rid"] for r in rs if str(r["finite_ok"]) != "1"],
                 ne_index_bad=[r["rid"] for r in rs if str(r["ne_index_ok"]) == "0"],
                 label_filter_fail=nf, label_filter_fail_frac=(nf / n if n else 0.0),
                 band_out=[r["rid"] for r in rs if r["rate_band"] not in [b[0] for b in BANDS]],
                 cells=cells, cells_under_20=small, kept=kept, pieces_out_of_training=npiece, dropped_f5=f5n, dropped_no_label_log=nolog,
                 record_path_version=rs[0].get("record_path_version", ""),
                 ladder_status=rs[0].get("ladder_status") or LADDER_UNCONFIRMED)
        stop = []
        if o["identity_rec_bad"] or cen_bad:
            stop.append("identity: |d_k| differs from the run's value by more than 1e-5")
        if o["nonfinite"]:
            stop.append("non-finite values")
        if o["ne_index_bad"]:
            stop.append("target norm recomputed != the writer's ne")
        if o["label_filter_fail_frac"] > STOP_FILTER_FRAC:
            stop.append("more than 10 %% of the records fail the 1 %% label filter (%d / %d)" % (nf, n))
        if o["band_out"]:
            stop.append("records outside 0.4 < rate <= 2.5")
        if nolog:
            stop.append("%d new-path records without a label-log entry" % nolog)
        o["stop"] = stop
        out[case] = o
    return out


def counts_md(chk, rows, caps=None):
    L = ["# RECORD_COUNTS (stage 2, out-of-loop, plain locked HERM, no network)", "",
         "Counts per case AND per record_path_version ('%s' = the stage-1 path, '%s' = the stage-2 path of the 8 Dec "
         "rulings; never mixed): step size (dt, N) x rate band x full step / piece x accepted / rejected attempt, KEPT "
         "records only. Cells with fewer than %d records are marked **<20**. Dropped records (the 1 %% label filter; F5: u* "
         "= the accepted state) are counted below each case and listed in DROPPED_RECORDS.csv." % (V_STAGE1, V_NEW, MIN_CELL),
         ""]
    for case, o in sorted(chk.items()):
        L += ["## %s" % case, "",
              "- record path version: %s" % o["record_path_version"],
              "- ladder status: %s" % o["ladder_status"],
              "- records: %d; kept: %d; dropped by the 1 %% label filter: %d (%.1f %%); dropped by F5 (u* = the accepted "
              "state): %d; piece records out of training (%s): %d" % (
                  o["records"], o["kept"], o["label_filter_fail"], 100.0 * o["label_filter_fail_frac"], o["dropped_f5"],
                  PIECES_OUT, o["pieces_out_of_training"]),
              "- STOP: %s" % ("; ".join(o["stop"]) if o["stop"] else "none"), ""]
        cp = (caps or {}).get(case)
        if cp:
            L += ["- record cap %d: kept before the cap %d, after %d (%s)" % (
                cp["cap"], cp["before"], cp["after"], "thinned: " + cp["rule"] if cp["thinned"] else "under the cap, "
                "nothing thinned"), "",
                  "| cap cell (N, rate band) | other before | F3 extras before | other kept | F3 extras kept |",
                  "|---|---|---|---|---|"]
            for cc, v in cp["cells"].items():
                L.append("| %s | %d | %d | %d | %d |" % (cc, v["before_other"], v["before_extra"], v["kept_other"],
                                                        v["kept_extra"]))
            L.append("")
        L += ["| dt | N | rate band | full / piece | attempt | records | flag |", "|---|---|---|---|---|---|---|"]
        keys = sorted(set(o["cells"]) | set(o["cells_under_20"]), key=lambda k: (int(k.split("|")[1]), k))
        for k in keys:
            dt, N, b, lv, at = k.split("|")
            v = o["cells"].get(k, 0)
            L.append("| %s | %s | %s | %s | %s | %d | %s |" % (dt, N, b, lv, at, v, "**<20**" if v < MIN_CELL else ""))
        L.append("")
    return "\n".join(L) + "\n"


def sha_manifest(data, out_csv):
    rows = []
    for root, _d, files in os.walk(data):
        for f in sorted(files):
            p = os.path.join(root, f)
            if ".tmp" in f:
                continue
            rows.append(dict(path=os.path.relpath(p, data).replace(os.sep, "/"), bytes=os.path.getsize(p), sha256=sha_file(p)))
    rows.sort(key=lambda x: x["path"])
    write_csv(out_csv, rows, ("path", "bytes", "sha256"))
    return rows


def hardware():
    """node name and CPU model of the process writing the records (main session ruling 9 Dec: mixed-hardware records
    must be traceable; cross-CPU round-off changed 1-D record selection near the stop floor)"""
    import platform
    node = os.environ.get("SLURMD_NODENAME") or platform.node()
    model = ""
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.lower().startswith("model name"):
                model = ln.split(":", 1)[1].strip()
                break
    except OSError:
        model = platform.processor() or ""
    return dict(node=node, cpu_model=model)


def finish(data, metas, d, out, index_name=("record_index.csv", "piece_record_index.csv"), cap=None):
    """augment + the record cap (new path) + checks + RECORDS_MANIFEST.csv + RECORD_COUNTS.md + s2_checks.json +
    SHA256_MANIFEST.csv -> checks.  cap: the per-case cap (default: the case json's record_cap, else RECORD_CAP)"""
    rows = augment(data, metas, d, index_name)
    if cap is None:
        cs = {int(m.get("record_cap")) for m in metas.values() if m.get("record_cap") is not None}
        cap = cs.pop() if len(cs) == 1 else RECORD_CAP
    caps = thin(rows, cap)
    set_in_training(rows)
    hw = hardware()
    for r in rows:
        r.setdefault("gen_node", hw["node"])
        r.setdefault("gen_cpu_model", hw["cpu_model"])
    if rows:
        write_csv(os.path.join(data, "s2_record_index.csv"), rows, list(rows[0].keys()))
    man = [dict(r, N=r["rung"]) for r in rows if str(r["keep"]) == "1"]
    write_csv(os.path.join(out, "RECORDS_MANIFEST.csv"), man, MAN_COLS)
    write_csv(os.path.join(out, "DROPPED_RECORDS.csv"), [dict(r, N=r["rung"]) for r in rows if str(r["keep"]) != "1"],
              MAN_COLS + ("label_res_over_ne",))
    chk = checks(rows, metas)
    with open(os.path.join(out, "RECORD_COUNTS.md"), "w") as fh:
        fh.write(counts_md(chk, rows, caps))
    sm = sha_manifest(data, os.path.join(out, "SHA256_MANIFEST.csv"))
    res = dict(cases=chk, records=len(rows), kept=len(man), files=len(sm), caps=caps,
               stop={c: o["stop"] for c, o in chk.items() if o["stop"]})
    with open(os.path.join(out, "s2_checks.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    return res


# ------------------------------------------------------------------------------------------------ case json
REQ = ("case", "dim", "grid", "law", "coef", "role", "ladder", "ladder_status")


def load_cases(p):
    """the lead's case json: {"cases": [ {case, dim, grid, law, coef, matched_to, role, ladder [N...], ladder_status,
    + per dimension: d = 2 / 3 'config', 'probe_run' (2-D), 'census_from'; d = 1 'base', 'family', 'kw_change', 'grids'}]}
    -> list (checked: required keys, ladder status present, N whole numbers, role train | select)"""
    raw = open(p, "rb").read()
    J = json.loads(raw.decode())
    out = []
    for c in J["cases"]:
        miss = [k for k in REQ if k not in c]
        if miss:
            raise ValueError("case json %s: %s lacks %s" % (p, c.get("case"), miss))
        if c["role"] not in ("train", "select"):
            raise ValueError("case %s: role %r" % (c["case"], c["role"]))
        if not c["ladder"] or any(int(N) != N or N <= 0 for N in c["ladder"]):
            raise ValueError("case %s: ladder %r" % (c["case"], c["ladder"]))
        if not str(c["ladder_status"]).strip():
            raise ValueError("case %s: empty ladder_status" % c["case"])
        out.append(dict(c, lock=c.get("lock") or ("1-D lock" if int(c["dim"]) == 1 else "lock6"), exit_rule="ON",
                        record_path_version=c.get("record_path_version") or V_NEW))
    return out, hashlib.sha256(raw).hexdigest()
