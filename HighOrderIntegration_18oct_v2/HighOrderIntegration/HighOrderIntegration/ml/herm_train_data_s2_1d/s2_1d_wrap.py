"""s2_1d_wrap.py -- the stage-2 path of the lead's rulings of 8 Dec evening (provisional; record_path_version "spec-v1, 8 Dec")
for d = 1, as IN-MEMORY wrappers of ml/big1_rec1d (nothing on disk changes; b1_job._case looks these names up at call time,
so a wrapped module attribute is what the unchanged job calls).  install(log_dir) installs all three, once per process
(before the worker pool forks: the workers inherit them).

  F4  b1_label.label -> plain first for EVERY record kind (full steps, accepted / rejected; pieces): the stage-1 route with
      rejected = False (b1_label.label's `order` line: continuation to 1e-12, a stall accepted at 1e-11, Newton-Krylov to
      1e-11 + the polish only if the continuation fails).  The index keeps ustar_method / label_rule = the method that gave
      u*; the label log keeps the order and the twin's own verdict.
  F5  for an accepted attempt / accepted piece (the original call's rejected = False): u* bitwise equal to the label start
      (the accepted state / the piece's end state, b1_job's starts), or |d(start)| / nu <= 1e-12 -> f5 in the label log;
      s2_records drops and counts those records.
  F3  b1_select.select -> + every gate-open pass (census gate_open_ks, |d_k| >= 2 floors) with q in (1, 2.5] on every
      eligible census step (class_v2 in M S L E, n >= drop, split not TEST), beyond the two picks, outside the quotas
      (pick 'rate_1_2p5_all').
  v2  spec v2 section 5 (Sanaa 8 Dec 20:16): NO piece records in the new path, in any dimension -> b1_select.piece_picks
      returns [] (no piece pass is picked, so no piece is labelled or written).  NO_PIECES = False restores the 8 Dec
      wrapper (piece picks + their q in (1, 2.5] extras); kept, never used.
  F2  NOT changed: classes F and W stay out (stage 1's eligible classes; spec 4 "the stage-1 record path, unchanged", and
      its record definition names neither class).
Label log: <log_dir>/labels_<pid>.jsonl, one line per label: ustar_sha256 (of the float64 array as written), kind, order,
method, rule, f5 fields (s2_records maps the step file's u* to it)."""
import hashlib
import json
import os

VERSION = "spec-v1, 8 Dec"
EXTRA_PICK = "rate_1_2p5_all"
NO_PIECES = True                    # spec v2 section 5
F5_TOL = 1e-12
STATE = dict(installed=False, log_dir=None)


def _sha(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(1, -1)).tobytes()).hexdigest()


def _log(rec):
    d = STATE["log_dir"]
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "labels_%d.jsonl" % os.getpid()), "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


def wrap_label(LB):
    orig = LB.label

    def label(mp, u_start, nu, rejected, NK):
        import numpy as np
        u, info = orig(mp, u_start, nu, False, NK)         # F4: plain first, whatever the attempt did
        rec = dict(kind="piece" if isinstance(mp, LB.PieceMap) else "full", twin_rejected=bool(rejected),
                   order="plain_first", method=info.get("method"), rule=info.get("rule"), res_over_nu=info.get("res_over_nu"))
        if u is not None:
            rec["ustar_sha256"] = _sha(u)
            if not rejected:                                # F5: the label start is the accepted state
                same = bool(np.array_equal(np.asarray(u, float), np.asarray(u_start, float)))
                try:
                    r0 = float(np.linalg.norm(mp.d(u_start))) / float(nu)
                except Exception as ex:                     # noqa: BLE001
                    r0 = None
                    rec["f5_error"] = str(ex)[:200]
                rec.update(f5_same=same, f5_res_start_over_nu=r0, f5=bool(same or (r0 is not None and r0 <= F5_TOL)))
        _log(rec)
        return u, info
    label.s2_wrapped = True
    LB.label = label


def extras_full(tree, dc, rows, sel, ps):
    """F3 on full steps (s2_job.extras' rule, d = 1 columns) -> (extra step rows, extra pass rows)"""
    import b1_select as SL
    BN, BC, BS, VS, NK, NM = SL.s5(tree)
    drop, lo = int(dc["stage_b"]["drop_first_steps"]), float(dc["stage_c"]["min_d_over_floor"])
    el = dc["classes"]["eligible"]
    cuts = BS.tail_cuts(rows, dc["split"]["select_tail_frac"])
    have_s = {(s["case"], str(s["rung"]), str(s["n"])) for s in sel}
    have_p = {(p["case"], str(p["rung"]), str(p["n"]), int(p["k"])) for p in ps}
    xs, xp = [], []
    for r in rows:
        cls = r.get("class_v2")
        if r["split"] == "TEST" or int(r["n"]) < drop or cls not in el:
            continue
        ks, dof, rates = json.loads(r["gate_open_ks"]), json.loads(r["d_over_floor"]), json.loads(r["rates"])
        key = (r["case"], str(r["rung"]), str(r["n"]))
        ext = [k for k in ks if dof[k] is not None and dof[k] >= lo and rates[k] is not None and float(rates[k]) > 1.0
               and key + (int(k),) not in have_p]
        if not ext:
            continue
        sp = BS.split_of_step(r, dc, cuts)
        if key not in have_s:
            xs.append(dict(case=r["case"], flow=r["flow"], kappa0=r["kappa0"], rung=r["rung"], n=r["n"], **{"class": cls},
                           third=r["third"], t_mid=r["t_mid"], split=sp, seed="", draw_order="", quota=0,
                           select_case=int(r["split"] == "SELECT")))
            have_s.add(key)
        for k in ext:
            xp.append(dict(case=r["case"], rung=r["rung"], n=r["n"], **{"class": cls}, split=sp, k=k, source="net-off",
                           round=0, pick=EXTRA_PICK, d_over_floor=dof[k], q_phi=rates[k], seed=""))
    return xs, xp


def wrap_select(SL):
    orig = SL.select

    def select(tree, dc, rows):
        sel, ps, flags = orig(tree, dc, rows)
        xs, xp = extras_full(tree, dc, rows, sel, ps)
        return list(sel) + xs, list(ps) + xp, flags
    select.s2_wrapped = True
    SL.select = select


def wrap_piece_picks(SL):
    orig = SL.piece_picks

    def piece_picks(tree, dc, case, rung, n, piece, piece_tol):
        import numpy as np
        if NO_PIECES:
            return []
        out = list(orig(tree, dc, case, rung, n, piece, piece_tol))
        g = dc["gate"]
        k1, lo, hi = int(g["G1_k_min"]), float(g["G3_q_lower"]), float(g["G4_q_upper"])
        mind = float(dc["stage_c"]["min_d_over_floor"])
        ps = piece["passes"]
        if not ps:
            return out
        fl = float(piece_tol) * (1.0 + float(np.linalg.norm(ps[0]["u"])))
        last = len(ps) - 1
        have = {x[0] for x in out}
        for j, p in enumerate(ps):
            k = int(p["k"])
            q = (p["nd"] / ps[j - 1]["nd"]) if (j > 0 and ps[j - 1]["nd"] > 0) else None
            if k in have or k < k1 or q is None or not (lo < q <= hi) or q <= 1.0:
                continue
            if piece["outcome"] == "accepted" and j == last:
                continue
            if p["nd"] < mind * fl:
                continue
            out.append((k, EXTRA_PICK, q, p["nd"] / fl))
        return out
    piece_picks.s2_wrapped = True
    SL.piece_picks = piece_picks


def install(log_dir):
    if STATE["installed"]:
        return STATE
    import b1_label as LB
    import b1_select as SL
    STATE["log_dir"] = log_dir
    wrap_label(LB)
    wrap_select(SL)
    wrap_piece_picks(SL)
    STATE["installed"] = True
    return STATE
