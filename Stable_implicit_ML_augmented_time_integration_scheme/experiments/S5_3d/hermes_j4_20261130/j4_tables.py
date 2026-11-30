"""j4_tables.py -- J4 results csv in the columns of TO_LANE_012 A10 (j4_common.A10_COLS first, extra columns after), one
row per task x set x case x iteration x band (A8), blocks in the order inputs, architecture, scaling, loss, data.
Built from per-record csvs (closed forms: j4_cf rec/; networks: j4_score rec/) and the price table of task P.
A task without scores gets ONE row that names it and why (A10: 'the failed one is named with its error').
Rows from old training logs (no new process) carry only the two numbers the logs hold (validation median r and mean
ln r, the validation steps of the four old FIT cases, band 0.4-1, pooled) and say so."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_model as M  # noqa: E402

BLOCK_ORDER = {"-": 0, "I": 1, "A": 2, "S": 3, "L": 4, "D": 5}
CF_PRICE = {"A-L0": "A-L0", "A-L1": "A-L1", "A-L2": "A-L2", "A-L3": "A-L3", "A-L4": "A-L4", "A-L5": "A-L5", "A-L6": "A-L6"}
LIN_LIKE = ("LIN5", "LIN4b", "I-L2", "I-G", "S-L", "L-L", "D-L")


def prices(taskp_csv):
    """{map: (price_per_fire, ratio_to_N2, n2 price, axpy)} of task P, {} when it is missing"""
    if not taskp_csv or not os.path.exists(taskp_csv):
        return {}
    out = {}
    for r in JC.read_csv(taskp_csv):
        c0 = [k for k in r if k.startswith("n2_price_")]
        out[r["map"]] = (JC.fnum(r.get("price_per_fire")), JC.fnum(r["ratio_to_N2"]),
                         JC.fnum(r[c0[0]]) if c0 else float("nan"),
                         JC.fnum(r[c0[0].replace("n2_price_", "axpy_")]) if c0 else float("nan"))
    return out


def price_cf(name, P):
    k = CF_PRICE.get(name) or ("A-L3" if name.startswith(LIN_LIKE) else None)
    return (P[k][0], "") if k in P else ("", "" if k else "not timed by task P")


def price_train(cfg, P):
    """measured map when task P timed it (N2, LIN+N2, A-L1+N2); else the sum of its parts' times (stencil + network)"""
    if not P:
        return "", ""
    w, d = tuple(cfg["widths"]), tuple(cfg["dils"])
    net = "N2" if (w, d) == ((8, 8), (1, 4, 8)) else "N2_w%d" % w[0] if d == (1, 4, 8) else "N2_d111"
    note = "" if len(cfg["nin"]) == 26 else "timed with 26 input channels"
    if cfg["net"] == "N2":
        return P[net][0], note
    st = "A-L1" if cfg["wkey"] == "A-L1" else "A-L3"
    direct = {("A-L3", "N2"): "LIN+N2", ("A-L1", "N2"): "A-L1+N2"}.get((st, net))
    if direct in P:
        return P[direct][0], note
    ratio = P[st][1] + P[net][1]
    return ratio * P[net][2] + P[net][3], (note + "; " if note else "") + "sum of the stencil's and the network's times"


def rows_cf(cf_dir, P, only_missing_note="not scored yet"):
    tj = JC.rjson(os.path.join(cf_dir, "tasks.json"))
    info = JC.rjson(os.path.join(cf_dir, "fit_info.json"), {}) or {}
    out = []
    if not tj:
        return [dict(block="-", task="closed-form tasks", kind="closed form", note="no fit (tasks.json missing)")]
    cache = {}

    def rec(name):
        if name not in cache:
            p = os.path.join(cf_dir, "rec", "%s.csv" % name)
            cache[name] = JC.read_recs(p) if os.path.exists(p) else None
        return cache[name]
    for t in tj["tasks"]:
        pr, pn = price_cf(t["name"], P)
        fi = info.get(t.get("alias_of") or t["name"], {})
        bins = fi.get("bins") or []
        cm = [b.get("cond_max") for b in bins if b.get("cond_max") is not None]
        note = "; ".join(x for x in (t.get("note"), pn, ("condition number %.3g" % max(cm)) if cm else "",
                                     "solved by SVD (condition number above 1e10)" if any(b.get("svd") for b in bins) else "",
                                     ("L per iteration %s" % ["%.5f" % x["L"] for x in fi["irls"]]) if fi.get("irls") else "",
                                     ("records per bin %s" % [b.get("n_records") for b in bins]) if len(bins) > 1 else "")
                         if x)
        meta = dict(block=t["block"], task=t["name"], kind="closed form", tier="", features_or_parameters=t["features"],
                    price_per_fire=pr, reference=t["ref"] or "", note=note)
        rs = rec(t["name"])
        if rs is None:
            out.append(dict(meta, note=(note + "; " if note else "") + only_missing_note))
            continue
        ref = None
        if t["ref"] and rec(t["ref"]) is not None:
            ref = {r["rid"]: r["r"] for r in rec(t["ref"])}
        rp = t.get("report") or {}
        out += JC.cell_rows(meta, rs, ref, cases=rp.get("cases"), sets=tuple(rp.get("sets") or ("V", "H")))
    return out


def rows_net(name, rec_dir, ref_rec, P, cfg=None, block=None, tier=None, ref_name=None, cases=None, note="", status=None):
    """rows of one scored network.  cfg: its j4_model row (None for an old network)"""
    cfg = cfg or {}
    pr, pn = price_train(cfg, P) if cfg else ("", "")
    ni = JC.rjson(os.path.join(os.path.dirname(rec_dir.rstrip("/")), "netinfo", "%s.json" % name), {}) or {}
    meta = dict(block=block or cfg.get("block", "-"), task=name, kind="training", tier=tier if tier is not None else
                cfg.get("tier", ""), features_or_parameters=ni.get("params", ""), price_per_fire=pr,
                reference=ref_name or cfg.get("ref") or "", step=ni.get("step", ""), wall_s=ni.get("wall_s", ""),
                note="; ".join(x for x in (cfg.get("change"), note, pn) if x and x != "none"))
    p = os.path.join(rec_dir, "%s.csv" % name)
    if not os.path.exists(p):
        return [dict(meta, note=(meta["note"] + "; " if meta["note"] else "") + (status or "not scored (not finished or failed)"))]
    ref = None
    if ref_rec and os.path.exists(ref_rec):
        ref = {r["rid"]: r["r"] for r in JC.read_recs(ref_rec)}
    return JC.cell_rows(meta, JC.read_recs(p), ref, cases=cases)


def rows_log(name, log_csv, step, block="L", flag="", label=None):
    """one row from an old training log at `step`: validation median r and mean ln r only"""
    meta = dict(block=block, task=label or name, kind="training (old log, no new process)", tier="", step=step,
                set="V (validation steps of the four FIT cases)", case="pooled", iteration="first", band="0.4-1")
    fl = ("; " + flag) if flag else ""
    if not os.path.exists(log_csv):
        return [dict(meta, note="log missing: %s%s" % (log_csv, fl))]
    g = [r for r in JC.read_csv(log_csv) if int(float(r["step"])) == int(step)]
    if not g:
        return [dict(meta, note="no row at step %d in %s%s" % (step, log_csv, fl))]
    r = g[-1]
    return [dict(meta, n=int(float(r["val_n"])), r_median=JC.fnum(r["val_median_r"]), val_mean_ln_r=JC.fnum(r["val_mean_ln_r"]),
                 wall_s=JC.fnum(r.get("wall_s")), note="; ".join(x for x in (
                     "four FIT cases; from the training log: only median r and mean ln r exist", flag) if x))]


def write(path, rows):
    rows = sorted(rows, key=lambda r: BLOCK_ORDER.get(r.get("block"), 9))          # stable: tasks keep their order
    JC.write_csv(path, rows, JC.RESULT_COLS)
    return len(rows)


def train_rows(names, score_dir, P, ref_dir=None, status=None):
    out = []
    for n in names:
        cfg = M.TRAININGS[n]
        rd = os.path.join(score_dir, "rec")
        ref = cfg.get("ref")
        ref_rec = None
        if ref:
            ref_rec = os.path.join(rd, "%s.csv" % ref)
            if not os.path.exists(ref_rec) and ref_dir:
                ref_rec = os.path.join(ref_dir, "%s.csv" % ref)
        out += rows_net(n, rd, ref_rec, P, cfg, cases=(cfg["fit"] + list(JC.HSET)) if cfg["fit"] != list(JC.FIT5) else None,
                        status=(status or {}).get(n))
    return out
