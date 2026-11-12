"""test_il_cells.py -- laptop tests of il_cells.py (spec s6, s8d) and il_accept.py (s8e), numpy only (no jax, no net).
    python -B experiments/S5_3d/nn2_inloop1/code/test_il_cells.py
Records: synthetic records in the n2d3 on-disk record format (npz: _scalars JSON + x19 / sd / y_fd / y_fd_tight /
d_k / c_k), built here from field-unit d, e, c that the test keeps, so every expected number is computed by hand from
those (never through the code under test).  Record contract (lead, 12 Nov): scalars made by n2d3_core.record_scalars
with a net record + step / t_step / rho / cell (the fixture), drops in <stage2>/drops.jsonl, stage DONE.json files.
(1) cell labels: flow / member / size (from dt / h; an out-of-loop piece of depth 0 is dt/2) / pass (2, 3, >=4, <2) /
    third; a record's own 'cell' labels must agree (refused otherwise); a non power-of-two dt / h is refused.
(2) shares: per cell = hand sum of weight_of x |e|_S^2 / |d|_S^2 over the cell / hand total; shares sum to 1; the
    unweighted shares too; median |e|_S / |d|_S and median q_phi per cell = hand medians; record counts.
(3) dropped exact-root counts per cell = the drop log, by hand; records outside the trainer's population counted, not
    in the share.
(4) s8d trigger: fires on the cell above half (and only on it); silent when no cell is above half.
(5) projection (il_accept): the projected corrections = an independent per-field numpy projection (explicit loop over
    fields, mean = sum / count), NOT nzm.project_np; a correction that is e + a per-field constant is made worse
    unprojected and NOT made worse once projected (the projection is applied in the score).
(6) made-worse counts per cell, new net vs generating net = a hand count (independent projection + independent norm).
(7) the table writer: CSV rows = cells, summary JSON.
(10) il_accept compare: per-flow tables trained / net off / FA from each summary; consistency flags; refusals.
(9) stage helpers: one-line JSONL drop log, select_filter, the il_train population hook (stub).
(8) contract / stage: record_scalars-made records: derived cell = the record's own 'cell'; stage 3 waits for
    stage2/DONE.json, reads drops.jsonl into the cells, writes stage3/DONE.json last; shares = hand."""
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import il_cells as IC  # noqa: E402
import il_accept as IA  # noqa: E402

FAILS = []
NPASS = [0]
W = {"KHr_64": np.array([1.0, 2.0, 0.5, 3.0, 0.25]), "TGVL_64": np.array([0.7, 1.3, 1.1, 0.9, 2.0])}
SHA_GEN = "8ddd6f83" + "0" * 56
SHA_OTHER = "deadbeef" + "1" * 56


def check(cond, msg):
    if cond:
        NPASS[0] += 1
    else:
        FAILS.append(msg)
        print("FAIL:", msg, flush=True)


def close(a, b, rtol=1e-9):
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-300)


# ------------------------------------------------------------------------------------------------ synthetic records
def hand_norm2(x, w):
    s = 0.0
    for f in range(5):
        s += w[f] ** 2 * float(np.sum(np.asarray(x[f], dtype=np.float64) ** 2))
    return s


def hand_project(c):
    out = np.empty_like(np.asarray(c, dtype=np.float64))
    for f in range(c.shape[0]):
        m = float(np.sum(c[f])) / c[f].size
        out[f] = c[f] - m
    return out


def write_record(path, sc, d, e_tight, e, c=None):
    """field-unit d, e (tight column), e (y_fd column) -> the record format; returns the float64 fields as stored"""
    sd = np.max(np.abs(d).reshape(5, -1), axis=1)
    b = sd[:, None, None, None]
    x19 = np.zeros((19,) + d.shape[1:], dtype=np.float32)
    x19[0:5] = (d / b).astype(np.float32)
    arrs = dict(x19=x19, sd=sd, raw4=np.zeros(4), raw4_clean=np.zeros(4), s=sd, su=sd,
                y_fd_tight=(e_tight / b).astype(np.float32), y_fd=(e / b).astype(np.float32))
    if c is not None:
        arrs.update(d_k=d.astype(np.float32), c_k=c.astype(np.float32))
    st_d = x19[0:5].astype(np.float64) * b
    sc = dict(sc)
    if sc.get("phase") != "in":
        sc["nd"] = math.sqrt(hand_norm2(st_d, W[sc["case"]]))
    np.savez(path, _scalars=np.array(json.dumps(sc)), **arrs)
    return dict(d=st_d, e_t=arrs["y_fd_tight"].astype(np.float64) * b, e=arrs["y_fd"].astype(np.float64) * b)


def base_scalars(case, v2kind, h, dt, k, third, q, loop, sha=SHA_GEN):
    sc = dict(format="n2v2-record-4", usable=1, case=case, N=65, v2kind=v2kind, kind_v3=("full" if v2kind == "att"
              else "piece"), h=h, dt=dt, k=k, third=third, window=3 * third, q_in_clean=0.5, q_clean=q, nu=1.0,
              nd=1.0, solve_id="s%d" % np.random.randint(1 << 30))
    if loop:
        sc.update(phase="in", split="train_loop", q_gate=q, net_weights_sha256=sha, net_on=1)
    else:
        sc.update(phase="out", split="train", net_weights_sha256=None)
    return sc


def make_set(root, rng, specs):
    """specs: [(cell scalars dict, n records, e scale)] -> [(path, scalars, fields)]"""
    out = []
    j = 0
    for sc0, n, amp in specs:
        for _ in range(n):
            sh = (5, 3, 3, 3)
            d = rng.standard_normal(sh) * (1.0 + rng.random())
            et = amp * rng.standard_normal(sh)
            e = amp * rng.standard_normal(sh)
            c = hand_project(rng.standard_normal(sh) * amp) if sc0.get("phase") == "in" else None   # in-run: projected
            p = os.path.join(root, "r_%d.npz" % j)
            j += 1
            sc = dict(sc0, q_clean=float(0.25 + 0.7 * rng.random()))
            if sc.get("phase") == "in":
                sc["q_gate"] = sc["q_clean"]
            fl = write_record(p, sc, d, et, e, c)
            out.append((p, IC.V.read_scalars(p), fl))
    return out


# ------------------------------------------------------------------------------------------------ (1) labels
def test_labels():
    dt = 0.0306767
    for h, want in ((dt, "dt"), (dt / 2, "dt/2"), (dt / 4, "dt/4"), (dt / 8, "dt/8"), (dt / 16, "dt/16")):
        check(IC.size_label(h, dt) == want, "size_label dt/h=%g -> %s" % (dt / h, IC.size_label(h, dt)))
    try:
        IC.size_label(dt / 3, dt)
        check(False, "dt/3 accepted")
    except ValueError:
        check(True, "")
    for k, want in ((1, "<2"), (2, "2"), (3, "3"), (4, ">=4"), (9, ">=4")):
        check(IC.pass_label(k) == want, "pass_label %d" % k)
    # the H1 inventory's real out-of-loop scalars: a piece of depth 0 has h = dt/2
    sc = {"case": "KHr_64", "third": 2, "k": 3, "v2kind": "piece", "depth": 0, "h": 0.015338374206294064,
          "dt": 0.030676748412588127}
    check(IC.cell_of(sc) == ("KHr_64", "piece", "dt/2", "3", 2), "out-of-loop depth-0 piece -> %s" % (IC.cell_of(sc),))
    sc = {"case": "KHr_64", "third": 2, "k": 2, "v2kind": "att", "h": 0.01917296775786758, "dt": 0.01917296775786758}
    check(IC.cell_of(sc) == ("KHr_64", "full step", "dt", "2", 2), "full step label")
    sc2 = dict(sc, cell=dict(flow="KHr_64", member="full step", size="dt", **{"pass": "2", "third": 2}))
    check(IC.cell_of(sc2) == IC.cell_of(sc), "own labels agree")
    try:
        IC.cell_of(dict(sc, cell=dict(flow="KHr_64", member="piece", size="dt", **{"pass": "2", "third": 2})))
        check(False, "disagreeing own labels accepted")
    except ValueError:
        check(True, "")


# ------------------------------------------------------------------------------------------------ (2)-(4) the table
def hand_table(recs):
    agg = {}
    for p, sc, fl in recs:
        c = IC.cell_of(sc)
        z = hand_norm2(fl["e_t"], W[sc["case"]]) / hand_norm2(fl["d"], W[sc["case"]])
        wq = min(1.0, max(float(sc.get("q_gate", sc["q_clean"])), 1e-2))
        g = agg.setdefault(c, dict(n=0, L=0.0, Lu=0.0, r=[], q=[]))
        g["n"] += 1
        g["L"] += wq * z
        g["Lu"] += z
        g["r"].append(math.sqrt(z))
        g["q"].append(float(sc.get("q_gate", sc["q_clean"])))
    return agg


def test_table(tmp):
    rng = np.random.default_rng(1)
    dt = 0.02
    specs = [(base_scalars("KHr_64", "att", dt, dt, 2, 0, 0.5, True), 4, 0.1),
             (base_scalars("KHr_64", "att", dt, dt, 3, 0, 0.5, True), 3, 0.2),
             (base_scalars("KHr_64", "piece", dt / 2, dt, 2, 1, 0.5, True), 5, 0.05),
             (base_scalars("KHr_64", "piece", dt / 4, dt, 4, 2, 0.5, True, SHA_OTHER), 2, 0.3),
             (base_scalars("KHr_64", "piece", dt / 8, dt, 6, 2, 0.5, False), 3, 0.1),
             (base_scalars("TGVL_64", "att", dt, dt, 2, 2, 0.5, False), 4, 0.15),
             (base_scalars("TGVL_64", "piece", dt / 2, dt, 3, 1, 0.5, True), 3, 0.08)]
    d1 = os.path.join(tmp, "t1")
    os.makedirs(d1)
    recs = make_set(d1, rng, specs)
    # one record outside the trainer's population (gate closed: q_phi 0.1) -> excluded, not in the shares
    p_ex = os.path.join(d1, "r_ex.npz")
    sh = (5, 3, 3, 3)
    write_record(p_ex, dict(base_scalars("KHr_64", "att", dt, dt, 2, 0, 0.1, True), q_clean=0.1, q_gate=0.1),
                 rng.standard_normal(sh), rng.standard_normal(sh), rng.standard_normal(sh), rng.standard_normal(sh))
    drops = [dict(case="KHr_64", v2kind="att", h=dt, dt=dt, k=2, third=0)] * 2 + \
            [dict(case="TGVL_64", v2kind="piece", h=dt / 4, dt=dt, k=5, third=1)]
    lst = [(p, sc) for p, sc, _ in recs] + [(p_ex, IC.V.read_scalars(p_ex))]
    rows, foot, summ = IC.cell_table(lst, W, "y_fd_tight", drops)
    hand = hand_table(recs)
    tot = sum(g["L"] for g in hand.values())
    totu = sum(g["Lu"] for g in hand.values())
    byc = {tuple(r[k] for k in IC.CELL_KEYS): r for r in rows}
    check(set(hand) <= set(byc), "every hand cell in the table")
    for c, g in hand.items():
        r = byc[c]
        check(r["records"] == g["n"], "records %s: %d vs %d" % (c, r["records"], g["n"]))
        check(close(r["share_zero_loss"], g["L"] / tot, 1e-6), "share %s: %r vs hand %r" % (c, r["share_zero_loss"],
                                                                                          g["L"] / tot))
        check(close(r["share_zero_loss_unweighted"], g["Lu"] / totu, 1e-6), "unweighted share %s" % (c,))
        check(close(r["median_leftover_over_update"], float(np.median(g["r"])), 1e-6), "median |e|/|d| %s" % (c,))
        check(close(r["median_q_phi"], float(np.median(g["q"])), 1e-12), "median q_phi %s" % (c,))
    check(close(sum(r["share_zero_loss"] for r in rows if r["records"]), 1.0, 1e-12), "shares sum to 1")
    check(close(sum(g["L"] / tot for g in hand.values()), 1.0, 1e-12), "hand shares sum to 1")
    check(close(summ["share_sum"], 1.0, 1e-12), "summary share_sum")
    # (3) drops and exclusions
    check(byc[("KHr_64", "full step", "dt", "2", 0)]["dropped_exact_root"] == 2, "2 drops in KH full dt pass 2 third 0")
    dc = ("TGVL_64", "piece", "dt/4", ">=4", 1)
    check(dc in byc and byc[dc]["dropped_exact_root"] == 1 and byc[dc]["records"] == 0,
          "a drop-only cell is listed with 0 records and 1 drop")
    check(sum(r["dropped_exact_root"] for r in rows) == 3 == summ["dropped_exact_root"], "3 drops in all")
    check(byc[("KHr_64", "full step", "dt", "2", 0)]["excluded_by_trainer"] == 1 and summ["excluded_by_trainer"] == 1,
          "the gate-closed record is excluded and counted")
    check(byc[("KHr_64", "full step", "dt", "2", 0)]["records"] == 4, "the excluded record is not in the count")
    check(byc[("KHr_64", "piece", "dt/4", ">=4", 2)]["nets"] == "deadbeef:2", "net sha column")
    check(byc[("KHr_64", "piece", "dt/8", ">=4", 2)]["nets"] == "none:3", "net-off records merge, sha 'none'")
    # (4) trigger
    want = {c for c, g in hand.items() if g["L"] / tot > 0.5}
    got = {tuple(r[k] for k in IC.CELL_KEYS) for r in rows if r["rebalance_trigger"]}
    check(got == want and summ["rebalance_trigger_fired"] == bool(want), "trigger = hand (%s vs %s)" % (got, want))
    # a set with one dominant cell
    d2 = os.path.join(tmp, "t2")
    os.makedirs(d2)
    rec2 = make_set(d2, rng, [(base_scalars("KHr_64", "att", dt, dt, 2, 0, 0.5, True), 2, 5.0),
                              (base_scalars("KHr_64", "piece", dt / 2, dt, 3, 1, 0.5, True), 6, 0.01)])
    rows2, _f2, s2 = IC.cell_table([(p, sc) for p, sc, _ in rec2], W)
    fl = [r for r in rows2 if r["rebalance_trigger"]]
    check(len(fl) == 1 and fl[0]["member"] == "full step" and fl[0]["share_zero_loss"] > 0.5 and
          s2["rebalance_trigger_fired"], "dominant cell flagged")
    # (7) writer
    IC.write_table(os.path.join(tmp, "out"), rows, foot, summ)
    with open(os.path.join(tmp, "out", "il_cells_table.csv")) as fh:
        n_csv = sum(1 for _ in fh) - 1
    check(n_csv == len(rows), "csv rows = cells")
    with open(os.path.join(tmp, "out", "il_cells_summary.json")) as fh:
        check(json.load(fh)["records"] == sum(g["n"] for g in hand.values()), "summary records")
    print("[table] %d cells, shares %s" % (len(rows), ["%.4f" % r["share_zero_loss"] for r in rows if r["records"]]))


# ------------------------------------------------------------------------------------------------ (5)-(6) il_accept
def test_projection():
    rng = np.random.default_rng(2)
    sh = (5, 4, 4, 4)
    c = rng.standard_normal(sh) + np.arange(1, 6)[:, None, None, None] * 3.0
    s = IA.score_record(np.ones(sh), c, c, W["KHr_64"])
    ind = hand_project(c)
    check(np.max(np.abs(s["proj_new"] - ind)) < 1e-12 and np.max(np.abs(s["proj_gen"] - ind)) < 1e-12,
          "projection = independent per-field numpy projection")
    check(np.max(np.abs(ind.reshape(5, -1).sum(1))) < 1e-10, "independent projection: each field's sum ~0")
    glob = c - c.mean()
    check(np.max(np.abs(s["proj_new"] - glob)) > 1.0, "not a global-mean projection")
    # e zero-mean per field; c = e + per-field constant: made worse unprojected, exact once projected
    e = hand_project(rng.standard_normal(sh))
    c2 = e + np.array([5.0, -4.0, 3.0, -2.0, 6.0])[:, None, None, None]
    check(hand_norm2(e - c2, W["KHr_64"]) > hand_norm2(e, W["KHr_64"]), "unprojected c2 would be made worse")
    s2 = IA.score_record(e, c2, np.zeros(sh), W["KHr_64"])
    check(s2["worse_gen"] == 0 and s2["ratio_gen"] < 1e-12, "projected c2 is exact: not made worse")
    check(s2["worse_new"] == 0 and close(s2["ratio_new"], 1.0), "zero correction: ratio 1, not made worse")
    # a pure per-field constant: projected to zero
    s3 = IA.score_record(e, np.ones(sh) * 7.0, -e, W["KHr_64"])
    check(s3["worse_gen"] == 0 and close(s3["ratio_gen"], 1.0) and s3["worse_new"] == 1, "constant -> 0; -e worse")


def test_accept(tmp):
    rng = np.random.default_rng(3)
    dt = 0.02
    d3 = os.path.join(tmp, "t3")
    os.makedirs(d3)
    specs = [(base_scalars("KHr_64", "att", dt, dt, 2, 0, 0.5, True), 6, 0.1),
             (base_scalars("KHr_64", "piece", dt / 2, dt, 3, 2, 0.5, True), 7, 0.1),
             (base_scalars("TGVL_64", "piece", dt / 4, dt, 5, 1, 0.5, False), 5, 0.1)]
    recs = make_set(d3, rng, specs)
    corr = {}
    for p, sc, fl in recs:            # gen: e plus noise plus a mean (sometimes worse); new: a scaled e, some flipped
        a = rng.standard_normal()
        corr[p] = dict(gen=fl["e"] + rng.standard_normal(fl["e"].shape) * 0.12 + 3.0,
                       new=(1.0 if a > -0.6 else -1.0) * fl["e"] * (0.4 + rng.random()))
    rows, foot, per = IA.accept_table([(p, sc) for p, sc, _ in recs], lambda f, z, sc: corr[f]["gen"],
                                      lambda f, z, sc: corr[f]["new"], W)
    hand = {}
    for p, sc, fl in recs:
        w = W[sc["case"]]
        ne = hand_norm2(fl["e"], w)
        wg = int(hand_norm2(fl["e"] - hand_project(corr[p]["gen"]), w) > ne)
        wn = int(hand_norm2(fl["e"] - hand_project(corr[p]["new"]), w) > ne)
        g = hand.setdefault(IC.cell_of(sc), [0, 0, 0])
        g[0] += 1
        g[1] += wg
        g[2] += wn
    byc = {tuple(r[k] for k in IC.CELL_KEYS): r for r in rows}
    for c, (n, wg, wn) in hand.items():
        r = byc[c]
        check((r["records"], r["made_worse_gen"], r["made_worse_new"]) == (n, wg, wn),
              "made worse %s: %s vs hand %s" % (c, (r["records"], r["made_worse_gen"], r["made_worse_new"]), (n, wg, wn)))
        check(close(r["made_worse_share_new"], wn / n) and close(r["made_worse_share_gen"], wg / n), "shares %s" % (c,))
    check(sum(h[2] for h in hand.values()) > 0 and sum(h[1] for h in hand.values()) < sum(h[0] for h in hand.values()),
          "the hand set has made-worse records and non-made-worse ones (the count is not trivial)")
    check(len(per) == len(recs), "per-record rows")
    print("[accept] hand (n, worse gen, worse new) per cell: %s" % {c: tuple(v) for c, v in hand.items()})
    # stored c_k consistency column (record only): a generating corrector that reproduces the run's (projected) c_k
    # -> float32 round-off; one that adds a per-field constant -> still round-off (the projection removes it); one that
    # scales it -> seen
    inl = [(p, sc) for p, sc, _ in recs if sc.get("phase") == "in"]
    for fn, lo, hi, what in ((lambda f, z, sc: np.asarray(z["c_k"], dtype=np.float64), 0.0, 1e-6, "same"),
                             (lambda f, z, sc: np.asarray(z["c_k"], dtype=np.float64) + 2.5, 0.0, 1e-6, "+const"),
                             (lambda f, z, sc: 1.1 * np.asarray(z["c_k"], dtype=np.float64), 0.05, 0.15, "x1.1")):
        rows2, _f, _p = IA.accept_table(inl, fn, lambda f, z, sc: corr[f]["new"], W, gen_sha=SHA_GEN)
        check(all(lo <= r["gen_vs_stored_c_k_max_rel"] <= hi for r in rows2 if r["records"]),
              "stored c_k check (%s): %s" % (what, [r["gen_vs_stored_c_k_max_rel"] for r in rows2]))


# ------------------------------------------------------------------------------------------------ the record contract
def contract_scalars(case, N, kind, depth, k, third, q_phi, rho, step, sha=SHA_GEN):
    """the lead's record contract (12 Nov): scalars = n2d3_core.record_scalars with a net record (the fixture), plus
    step, t_step, rho and cell = dict(flow, member, size, pass, third)"""
    import n2d3_core as NC
    h_rk3 = 1e-3
    M = 2000.0 / N
    dt = M * h_rk3
    h = dt if kind == "full" else dt / 2 ** (depth + 1)
    plan = dict(case=case, N=N, split=("select" if third == 2 else "train"), third=third, window=3 * third, M=M,
                c0=0.0, c_start=10.0, step=step)
    sv = dict(kind=kind, attempt=("main" if kind == "full" else None), depth=depth, h=h, t0=None, id=step, status="ok",
              reason="conv", passes=list(range(k + 1)), useful_seen=1, rec_stopped_at=None)
    r = dict(q=rho, k=k, nd=1e-3, nu=1.0, test=None, net=dict(net_on=1, q_gate=q_phi, q_D=rho, stop_reads="D"),
             q_sel=q_phi)
    sc = NC.record_scalars(plan, sv, r, {}, dict(h_rk3=h_rk3, t_step=0.1 * step, net="/x/net", net_weights_sha256=sha),
                           "%s__N%03d__s%03d" % (case, N, step), k)
    sc.update(step=step, t_step=0.1 * step, rho=rho,
              cell=dict(flow=case, member=("full step" if kind == "full" else "piece"),
                        size=("dt" if kind == "full" else "dt/%d" % 2 ** (depth + 1)),
                        **{"pass": IC.pass_label(k), "third": third}))
    return sc


def test_contract_stage(tmp):
    """stage 2 -> 3 on records whose scalars are made by n2d3_core.record_scalars (the lead's contract): labels from
    the real writer agree with the record's own 'cell'; drops.jsonl; DONE.json waited on and written last; shares
    = hand"""
    import n2d3_core as NC
    rng = np.random.default_rng(4)
    st2 = os.path.join(tmp, "run", "stage2")
    os.makedirs(st2)
    specs = [("KHr_64", 65, "full", 0, 2, 0), ("KHr_64", 65, "full", 0, 3, 0), ("KHr_64", 80, "piece", 0, 2, 1),
             ("KHr_64", 100, "piece", 1, 5, 2), ("TGVL_64", 50, "piece", 2, 4, 2), ("TGVL_64", 80, "full", 0, 2, 1)]
    recs = []
    for j, (case, N, kind, depth, k, third) in enumerate(specs * 2):
        sc = contract_scalars(case, N, kind, depth, k, third, float(0.3 + 0.6 * rng.random()), 0.7, j)
        check(sc["phase"] == "in" and sc["split"].endswith("_loop") and sc["q_gate"] == sc["q_phi"] == sc["q_clean"],
              "record_scalars: in-loop phase / split / q_phi")
        sh = (5, 3, 3, 3)
        d = rng.standard_normal(sh)
        p = os.path.join(st2, "steps", "s%03d" % j, "r_0.npz")
        os.makedirs(os.path.dirname(p))
        fl = write_record(p, sc, d, 0.1 * rng.standard_normal(sh), 0.1 * rng.standard_normal(sh),
                          hand_project(rng.standard_normal(sh)))
        sc2 = NC.read_scalars(p)
        check(IC.cell_of(sc2) == tuple(sc["cell"][kk] for kk in IC.CELL_KEYS), "derived cell = the record's own cell %s"
              % (sc["cell"],))
        recs.append((p, sc2, fl))
    drops = [dict(contract_scalars("KHr_64", 65, "full", 0, 2, 0, 0.5, 0.7, 99), reason="newton not converged"),
             dict(contract_scalars("TGVL_64", 50, "piece", 2, 4, 2, 0.5, 0.7, 98), reason="no root")]
    with open(os.path.join(st2, "drops.jsonl"), "w") as fh:
        for e in drops:
            fh.write(json.dumps(e) + chr(10))
    try:
        IC.stage_inputs(st2, hours=1e-9)
        check(False, "stage_inputs did not wait for DONE.json")
    except SystemExit:
        check(True, "")
    IC.write_done(os.path.join(st2, "DONE.json"), dict(stage="2"))
    dirs, dls = IC.stage_inputs(st2)
    got = list(IC.iter_dirs(dirs))
    check(len(got) == len(recs), "stage records found: %d vs %d" % (len(got), len(recs)))
    done = os.path.join(tmp, "run", "stage3", "DONE.json")
    rows, summ = IC.run(got, W, os.path.join(tmp, "run", "stage3"), drops=IC.read_drops(dls), done=done)
    check(os.path.exists(done) and summ["dropped_exact_root"] == 2, "stage3 DONE.json written, 2 drops")
    byc = {tuple(r[k] for k in IC.CELL_KEYS): r for r in rows}
    check(byc[("KHr_64", "full step", "dt", "2", 0)]["dropped_exact_root"] == 1 and
          byc[("TGVL_64", "piece", "dt/8", ">=4", 2)]["dropped_exact_root"] == 1, "drops land in their cells")
    hand = hand_table(recs)
    tot = sum(g["L"] for g in hand.values())
    for c, g in hand.items():
        check(byc[c]["records"] == g["n"] and close(byc[c]["share_zero_loss"], g["L"] / tot, 1e-6),
              "contract share %s" % (c,))
    check(close(summ["share_sum"], 1.0, 1e-12), "contract shares sum to 1")
    check({r["size"] for r in rows} == {"dt", "dt/2", "dt/4", "dt/8"}, "sizes dt..dt/8 present: %s"
          % sorted({r["size"] for r in rows}))


def test_stage_helpers(tmp):
    """(9) drop logs: a ONE-line JSONL (parses as a single JSON object) counts as one drop (the smoke caught it), a
    list and {'drops': [...]} too; il_accept.select_filter = step % every == offset by hand; the 'il_train' population
    routes through il_train.eligible / loopified (a stub module here: the wiring, not H1's rule)"""
    import types
    e = dict(case="KHr_64", v2kind="att", h=0.02, dt=0.02, k=2, third=0)
    for name, txt in (("one.jsonl", json.dumps(e) + "\n"), ("two.jsonl", json.dumps(e) + "\n" + json.dumps(e) + "\n"),
                      ("list.json", json.dumps([e, e, e])), ("dict.json", json.dumps(dict(drops=[e])))):
        p = os.path.join(tmp, name)
        with open(p, "w") as fh:
            fh.write(txt)
        want = {"one.jsonl": 1, "two.jsonl": 2, "list.json": 3, "dict.json": 1}[name]
        check(len(IC.read_drops([p])) == want, "read_drops %s: %d" % (name, len(IC.read_drops([p]))))
    recs = [("p%d" % s, dict(step=s)) for s in range(23)]
    got = [sc["step"] for _f, sc in IA.select_filter(recs, 5, 0)]
    check(got == [0, 5, 10, 15, 20], "select_filter every 5 offset 0: %s" % got)
    check([sc["step"] for _f, sc in IA.select_filter(recs, 5, 2)] == [2, 7, 12, 17, 22], "select_filter offset 2")
    calls = []
    stub = types.ModuleType("il_train")
    stub.eligible = lambda sc, col, oolf: (calls.append((col, oolf)) or (sc.get("ok", True), "stub"))
    stub.loopified = lambda sc: dict(sc, _loopified=True)
    old = sys.modules.get("il_train")
    sys.modules["il_train"] = stub
    try:
        u, v = IC.population("il_train")
        check(u(dict(ok=False), "y_fd_tight") == (False, "stub") and calls[-1] == ("y_fd_tight", "round1"),
              "il_train population: eligible called with the column and IL_OOL_FILTER default 'round1' (= stage 4)")
        check(v(dict(a=1)).get("_loopified") is True, "il_train population: loopified view")
    finally:
        if old is None:
            del sys.modules["il_train"]
        else:
            sys.modules["il_train"] = old
    try:
        IC.population("nope")
        check(False, "unknown population accepted")
    except ValueError:
        check(True, "")


def fake_summary(case, N, arm, n_steps, err, cost, completed=True, dt_over_h=25.0):
    rq = {q: dict(median=0.5, max=0.9, n=10) for q in ("q_phi", "q_in", "q_D")}
    return dict(case=case, N=N, arm=arm, n_steps=n_steps, n_steps_planned=n_steps, completed=completed,
                dt_over_h=dt_over_h, window=2000, t0=0.0, tree_commit=arm * 8, err_T_scheme_norm=err, err_T_rel_l2=err / 2,
                cost=dict(cost_head=cost, cost_total=cost * 1.1), passes_per_step=3.0, pieces_ok=1, pieces_failed=0,
                net_calls_full=5, net_calls_pieces=2, rates_full=rq, rates_pieces=rq)


def test_compare(tmp):
    """(10) the run comparison: one table per flow, three columns in the order trained / net off / FA, each value from
    its own summary; the consistency line flags a different dt / step count; refusals: a missing reference, a summary
    of the wrong flow, a smoke run"""
    root = os.path.join(tmp, "cmp")
    refs = {}
    want = {}
    for case, N in (("KHr_64", 80), ("TGVL_64", 65)):
        for role, arm, err, cost in (("trained", "IL2", 1e-5, 100.0), ("net off", "A", 3e-5, 150.0),
                                     ("FA", "FA", 2e-5, 120.0)):
            d = os.path.join(root, role.replace(" ", "_"), case, "N%04d" % N, arm)
            os.makedirs(d)
            s = fake_summary(case, N, arm, 80 if case == "KHr_64" else 65, err, cost,
                             dt_over_h=(26.0 if (role == "FA" and case == "TGVL_64") else 25.0))
            with open(os.path.join(d, "summary.json"), "w") as fh:
                json.dump(s, fh)
            want[(case, role)] = (err, cost)
            if role != "trained":
                refs.setdefault("%s:%d" % (case, N), {})[role] = d if role == "net off" else os.path.join(d, "summary.json")
    md, res = IA.compare_runs(os.path.join(root, "trained"), "IL2", refs, ["KHr_64:80", "TGVL_64:65"],
                              os.path.join(tmp, "cmp_out"))
    for (case, role), (err, cost) in want.items():
        cn = "%s:%d" % (case, 80 if case == "KHr_64" else 65)
        r = res[cn]["values"]["%s (IL2)" % role if role == "trained" else role]
        check(r["err_T_scheme_norm"] == err and r["cost_head"] == cost, "compare values %s %s" % (case, role))
    check(res["KHr_64:80"]["consistency"] == [], "KH: consistent")
    check(any("dt_over_h" in x for x in res["TGVL_64:65"]["consistency"]), "TGV: FA dt flagged")
    hdr = [ln for ln in md if ln.startswith("| quantity |")]
    check(len(hdr) == 2 and all(h.index("trained") < h.index("net off") < h.index("FA") for h in hdr),
          "one table per flow, columns trained / net off / FA: %s" % hdr)
    check(os.path.exists(os.path.join(tmp, "cmp_out", "compare_runs.md")), "compare_runs.md written")
    for bad, why in (({"KHr_64:80": {"net off": refs["KHr_64:80"]["net off"]}}, "missing FA"),
                     ({"KHr_64:80": {"net off": refs["TGVL_64:65"]["net off"], "FA": refs["KHr_64:80"]["FA"]}},
                      "wrong flow")):
        try:
            IA.compare_runs(os.path.join(root, "trained"), "IL2", bad, ["KHr_64:80"], os.path.join(tmp, "cmp_bad"))
            check(False, "compare accepted: %s" % why)
        except SystemExit:
            check(True, "")
    sm = os.path.join(root, "x", "IL2_smoke")
    os.makedirs(sm)
    with open(os.path.join(sm, "summary.json"), "w") as fh:
        json.dump(fake_summary("KHr_64", 80, "IL2", 2, 1.0, 1.0), fh)
    try:
        IA._summary(sm)
        check(False, "smoke summary accepted")
    except SystemExit:
        check(True, "")


def main():
    tmp = tempfile.mkdtemp(prefix="il_cells_test_")
    try:
        test_labels()
        test_table(tmp)
        test_projection()
        test_accept(tmp)
        test_contract_stage(tmp)
        test_stage_helpers(tmp)
        test_compare(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_il_cells: %d passed, %d failed" % (NPASS[0], len(FAILS)), flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
