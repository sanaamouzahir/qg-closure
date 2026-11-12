"""il_accept.py -- in-loop round 1, spec section 8e (first half): the per-cell MADE-WORSE share against exact roots,
new net vs generating net, in the solver measure, with the projection applied.  (The second half of 8e, one solver run
per flow against net off, is a later job and is not built here.)

Per record (the trainer's population: n2v2_train.usable_reason on the scored column):
  e      = the leftover against the EXACT root after the plain update = y_fd x max|d_k|_f = u* - u_k - d_k (field units;
           --column y_fd, the rescore's e1 and its 583/2608 definition)
  c_net  = the net's correction in field units = to_qfree(net output) x max|d_k|_f (n2v2_train.predictor / x_of /
           to_qfree), then the lock-2 projection nzm.project_np (each field's cell mean removed) -- ALWAYS applied
  made worse (net) <=> |e - P c_net|_S > |e|_S,  |x|_S^2 = sum_f w_f^2 sum_cells x_f^2 (the solver's per-field weights,
           the loss-E pins; any constant factor of the solver's dot cancels in the comparison)
Per cell (il_cells.cell_of: flow x member x size x pass x third):
  records, made_worse_gen, made_worse_new, made_worse_share_gen, made_worse_share_new, new_worse_than_gen
  (|e - P c_new|_S > |e - P c_gen|_S), median |e - P c|_S / |e|_S per net, and (record only) the largest relative
  difference between the generating net's recomputed projected correction and the c_k the record stored in the run
  (records whose net sha is the generating net's).
Footnote rows per flow come after the full table.

  python il_accept.py --gen-net DIR --new-net DIR --out DIR [--root R --splits ...] [--dirs ...] [--column y_fd]
                      [--wait <run>/stage4/DONE.json] [--done <run>/stage5/DONE.json]
The new net may carry the round-1 extra inputs (cin != 23): its x builder is il_net.x_of(z, sc, consts, q_input,
manifest extra_inputs) (H1's il_net.py), after il_net.activate(); without them such a net is refused."""
import argparse
import csv
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import il_cells as IC  # noqa: E402  (sets the paths)
import n2v2_train as TR  # noqa: E402
import nzm  # noqa: E402

COLUMN = "y_fd"


def snorm2(x, w):
    """|x|_S^2 = sum_f w_f^2 sum_cells x_f^2 (fields on axis 0)"""
    x = np.asarray(x, dtype=np.float64)
    return float(np.sum(np.asarray(w, dtype=np.float64).reshape(5) ** 2 * np.sum(x.reshape(5, -1) ** 2, axis=1)))


def leftover(z, column=COLUMN):
    """e in field units: column x max|d_k|_f"""
    return np.asarray(z[column], dtype=np.float64) * np.asarray(z["sd"], dtype=np.float64)[:, None, None, None]


def score_record(e, c_gen, c_new, w):
    """the projected corrections and the made-worse flags of one record"""
    pg, pn = nzm.project_np(np.asarray(c_gen, dtype=np.float64)), nzm.project_np(np.asarray(c_new, dtype=np.float64))
    ne, rg, rn = snorm2(e, w), snorm2(e - pg, w), snorm2(e - pn, w)
    return dict(worse_gen=int(rg > ne), worse_new=int(rn > ne), new_worse_than_gen=int(rn > rg),
                ratio_gen=(float(np.sqrt(rg / ne)) if ne > 0 else float("nan")),
                ratio_new=(float(np.sqrt(rn / ne)) if ne > 0 else float("nan")), proj_gen=pg, proj_new=pn)


def select_filter(recs, every, offset):
    """the selection set (spec s8b, H1's split rule): records whose run step % every == offset (every pass of a step)"""
    return [(f, sc) for f, sc in recs if int(sc["step"]) % int(every) == int(offset)]


def accept_table(recs, corr_gen, corr_new, w_of_case, column=COLUMN, gen_sha=None, pop="trainer"):
    """recs [(path, scalars)]; corr_gen / corr_new (path, z, sc) -> correction in field units (unprojected or not:
    the projection is applied here).  Returns (rows, foot, per_record)."""
    usable, view = IC.population(pop)
    cells, per = {}, []
    for f, sc in recs:
        c = IC.cell_of(sc)
        g = cells.setdefault(c, dict(n=0, wg=0, wn=0, nwg=0, rg=[], rn=[], excl=0, ck=0.0))
        ok, _why = usable(sc, column)
        sc = view(sc)
        if not ok:
            g["excl"] += 1
            continue
        with np.load(f, allow_pickle=False) as z:
            e = leftover(z, column)
            s = score_record(e, corr_gen(f, z, sc), corr_new(f, z, sc), w_of_case[sc["case"]])
            if "c_k" in z.files and gen_sha is not None and sc.get("net_weights_sha256") == gen_sha:
                ck = np.asarray(z["c_k"], dtype=np.float64)
                g["ck"] = max(g["ck"], float(np.max(np.abs(s["proj_gen"] - ck)) / max(float(np.max(np.abs(ck))), 1e-300)))
        g["n"] += 1
        g["wg"] += s["worse_gen"]
        g["wn"] += s["worse_new"]
        g["nwg"] += s["new_worse_than_gen"]
        g["rg"].append(s["ratio_gen"])
        g["rn"].append(s["ratio_new"])
        per.append(dict(path=f, **dict(zip(IC.CELL_KEYS, c)),
                        **{k: s[k] for k in ("worse_gen", "worse_new", "new_worse_than_gen", "ratio_gen", "ratio_new")}))
    rows = []
    for c in sorted(cells, key=IC.cell_sort_key):
        g = cells[c]
        n = g["n"]
        rows.append(dict(zip(IC.CELL_KEYS, c), records=n, made_worse_gen=g["wg"], made_worse_new=g["wn"],
                         made_worse_share_gen=(g["wg"] / n if n else float("nan")),
                         made_worse_share_new=(g["wn"] / n if n else float("nan")), new_worse_than_gen=g["nwg"],
                         median_resid_over_e_gen=(float(np.median(g["rg"])) if n else float("nan")),
                         median_resid_over_e_new=(float(np.median(g["rn"])) if n else float("nan")),
                         excluded_by_trainer=g["excl"], gen_vs_stored_c_k_max_rel=g["ck"]))
    foot = []
    for fl in sorted({r["flow"] for r in rows}):
        rr = [r for r in rows if r["flow"] == fl]
        n = sum(r["records"] for r in rr)
        foot.append(dict(flow=fl, records=n, made_worse_gen=sum(r["made_worse_gen"] for r in rr),
                         made_worse_new=sum(r["made_worse_new"] for r in rr),
                         new_worse_than_gen=sum(r["new_worse_than_gen"] for r in rr)))
    return rows, foot, per


# ------------------------------------------------------------------------------------------------ nets (ORCD)
def net_corrector(d):
    """(path, z, sc) -> the net's correction in field units (unprojected; accept_table projects).  A stamped zero-mean
    dir is loaded through nzm.load_net and its INNER net evaluated (the projection is applied by accept_table)."""
    with open(os.path.join(d, "manifest.json")) as fh:
        m = json.load(fh)
    cin = int(m.get("cin", 23))
    if cin != 23:
        import il_net                               # H1's builder of the round-1 extra input channels
        if not hasattr(il_net, "x_of") or m.get("extra_inputs") is None:
            raise SystemExit("il_accept: net %s has cin %d; needs il_net.x_of and manifest extra_inputs" % (d, cin))
        il_net.activate()                           # H1: required before the first load / forward of a cin-26 net
        ex = m["extra_inputs"]
    zm = nzm.is_stamped(d)
    net = nzm.load_net(d, zero_mean=zm)
    inner = net.inner if zm else net
    spec = TR.net_spec_of_manifest(TR.predictor(inner), m)
    if int(inner.meta.get("cin", cin)) != cin:
        raise SystemExit("il_accept: net %s: manifest cin %d != loaded %s" % (d, cin, inner.meta.get("cin")))
    if cin == 23:
        def xb(z, sc):
            return TR.x_of(z, spec["consts"], spec["q_input"])
    else:

        def xb(z, sc):
            return il_net.x_of(z, sc, spec["consts"], spec["q_input"], ex)

    def corr(_f, z, sc):
        x = xb(z, sc)
        if x.shape[0] != cin:
            raise SystemExit("il_accept: built %d input channels for a cin %d net" % (x.shape[0], cin))
        y = spec["predict"](x[None])[0]
        return TR.to_qfree(spec, y, z) * np.asarray(z["sd"], dtype=np.float64)[:, None, None, None]
    return corr, m.get("weights_sha256")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-net", required=True)
    ap.add_argument("--new-net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root")
    ap.add_argument("--splits", nargs="*", default=())
    ap.add_argument("--dirs", nargs="*", default=())
    ap.add_argument("--column", default=COLUMN)
    ap.add_argument("--wait", help="a stage DONE.json to wait for first (stage 4, the training)")
    ap.add_argument("--done", help="this stage's DONE.json, written last")
    ap.add_argument("--wait-hours", type=float, default=48.0)
    ap.add_argument("--population", default="trainer", choices=IC.POPULATIONS)
    ap.add_argument("--select-every", type=int, default=0, help="> 0: score only the selection set (step %% every)")
    ap.add_argument("--select-offset", type=int, default=0)
    a = ap.parse_args(argv)
    if a.wait:
        IC.wait_for(a.wait, a.wait_hours)
    recs = list(IC.V.iter_records(a.root, a.splits)) if a.root else []
    recs += list(IC.iter_dirs(a.dirs))
    n_all = len(recs)
    if a.select_every > 0:
        recs = select_filter(recs, a.select_every, a.select_offset)
    if not recs:
        raise SystemExit("il_accept: no records")
    W = TR.solver_weights()
    cg, gsha = net_corrector(a.gen_net)
    cn, nsha = net_corrector(a.new_net)
    rows, foot, per = accept_table(recs, cg, cn, W["w"], a.column, gen_sha=gsha, pop=a.population)
    os.makedirs(a.out, exist_ok=True)
    for name, rr in (("il_accept_cells.csv", rows), ("il_accept_footnote_per_flow.csv", foot),
                     ("il_accept_per_record.csv", per)):
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            if rr:
                w = csv.DictWriter(fh, fieldnames=list(rr[0].keys()))
                w.writeheader()
                w.writerows(rr)
    with open(os.path.join(a.out, "il_accept_summary.json"), "w") as fh:
        json.dump(dict(gen_net=os.path.abspath(a.gen_net), gen_sha=gsha, new_net=os.path.abspath(a.new_net),
                       new_sha=nsha, column=a.column, projection="nzm.project_np on both nets' corrections",
                       solver_weights_sha256_all=W["sha256_all"], records=len(per), cells=len(rows),
                       records_read=n_all, population=a.population,
                       select=(dict(every=a.select_every, offset=a.select_offset) if a.select_every > 0 else "all")),
                  fh, indent=1)
    if a.done:
        IC.write_done(a.done, dict(stage="il_accept (spec s8e, first half)", out=os.path.abspath(a.out), gen_sha=gsha,
                                   new_sha=nsha, records=len(per), cells=len(rows)))
    for r in rows:
        print("%-8s %-9s %-5s %-3s %d  n %5d  made worse gen %d (%.3f)  new %d (%.3f)" % (
            r["flow"], r["member"], r["size"], r["pass"], r["third"], r["records"], r["made_worse_gen"],
            r["made_worse_share_gen"], r["made_worse_new"], r["made_worse_share_new"]))
    return rows


if __name__ == "__main__":
    main()
