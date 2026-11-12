"""il_accept.py -- in-loop round 1, spec section 8e: (1) the per-cell MADE-WORSE share against exact roots, new net vs
generating net, in the solver measure, with the projection applied; (2) 'compare': the side-by-side table of the solver
runs per flow -- the trained net vs net off vs job 28774270's FA arm (floor reads d, current net), from EXISTING outputs
of the two references (nothing rerun), through nof_core.side_by_side (the diag jobs' own table, one table per flow).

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

  python il_accept.py compare --trained ROOT --arm IL2 --refs REFS.json --runs "KHr_64:80 TGVL_64:65" --out DIR
      REFS.json = {"KHr_64:80": {"net off": <dir or summary.json>, "FA": <dir or summary.json>}, ...}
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
_NOF = os.path.join(os.path.dirname(os.path.dirname(CODE)), "nn2_netonoff", "code")
if _NOF not in sys.path:
    sys.path.insert(1, _NOF)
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


# ------------------------------------------------------------------------------------------------ run comparison
def _summary(p):
    """a run's summary.json (p = the file or its arm folder); refused if missing / a smoke run"""
    f = p if p.endswith(".json") else os.path.join(p, "summary.json")
    if not os.path.isfile(f):
        raise SystemExit("il_accept compare: REFUSED: no %s" % f)
    if os.path.basename(os.path.dirname(os.path.abspath(f))).endswith("_smoke"):
        raise SystemExit("il_accept compare: REFUSED: %s is a smoke run" % f)
    with open(f, encoding="utf-8") as fh:
        return json.load(fh), os.path.abspath(f)


def compare_runs(trained_root, arm, refs, runs, out, label="trained"):
    """per flow (case:N in runs): the trained net's run (<trained_root>/<case>/N%04d/<arm>/summary.json) vs the
    references' EXISTING summaries refs[case:N] = {'net off': ..., 'FA': ...}; one markdown table per flow
    (nof_core.side_by_side: never pooled) + a JSON of the same numbers.  Consistency (record only): the same flow, N,
    dt / h, window, planned steps and t0 (nof_core.SAME_KEYS minus the tree / ledger keys, which differ by design across
    jobs), and the step count of completed runs.  Returns (md lines, json dict)."""
    import nof_core as K
    md = ["# In-loop round 1: %s net vs net off vs FA (floor reads d, current net), per flow" % label, "",
          "One table per flow and size; nothing pooled. Net off and FA are the EXISTING outputs of their jobs (not "
          "rerun). Walls were measured on shared GPUs in different jobs: compare costs in f-eq, not walls.", ""]
    res = {}
    for cn in runs:
        case, N = cn.split(":")[0], int(cn.split(":")[1])
        if cn not in refs:
            raise SystemExit("il_accept compare: REFUSED: no references for %s in the refs file" % cn)
        st, ft = _summary(os.path.join(trained_root, case, "N%04d" % N, arm))
        srcs = [("%s (%s)" % (label, arm), st, ft)]
        for role in ("net off", "FA"):
            if role not in refs[cn]:
                raise SystemExit("il_accept compare: REFUSED: refs[%s] has no %r" % (cn, role))
            s_, f_ = _summary(refs[cn][role])
            srcs.append((role, s_, f_))
        chk = []
        for role, s_, f_ in srcs:
            if s_.get("case") != case or int(s_.get("N", -1)) != N:
                raise SystemExit("il_accept compare: REFUSED: %s summary %s is %s N %s, want %s N %d" % (
                    role, f_, s_.get("case"), s_.get("N"), case, N))
        off = srcs[1][1]
        for role, s_, _f in (srcs[0], srcs[2]):
            for k in ("dt_over_h", "window", "n_steps_planned", "t0"):
                if off.get(k) != s_.get(k):
                    chk.append("%s vs net off: %s %r vs %r" % (role, k, s_.get(k), off.get(k)))
            if off.get("completed") and s_.get("completed") and off.get("n_steps") != s_.get("n_steps"):
                chk.append("%s vs net off: n_steps %r vs %r" % (role, s_.get("n_steps"), off.get("n_steps")))
        sums = []
        for i, (role, s_, _f) in enumerate(srcs):     # side_by_side orders 'A' / 'plain' first: column order by label
            sums.append(dict(s_, arm="%d %s" % (i + 1, role)))
        md += ["## %s N %d" % (case, N), ""] + ["- %s: %s (arm %s, tree %s)" % (role, f_, s_.get("arm"),
                                                                              str(s_.get("tree_commit"))[:8])
                                                 for role, s_, f_ in srcs]
        md += ["- same flow / size / dt / window / planned steps / t0 / steps: %s" % ("YES" if not chk else
                                                                                     "NO: " + "; ".join(chk)), ""]
        md += K.side_by_side(sums)
        res[cn] = dict(sources={role: f_ for role, _s, f_ in srcs}, consistency=chk,
                       values={role: {key: ((s_.get("cost") or {}).get(key) if key in ("cost_head", "cost_total")
                                            else s_.get(key)) for _n, key, _f in K.SIDE_COLS if key}
                               for role, s_, _f in srcs})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "compare_runs.md"), "w", encoding="utf-8") as fh:
        fh.write(chr(10).join(md) + chr(10))
    with open(os.path.join(out, "compare_runs.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return md, res


def main_compare(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", required=True, help="the trained net's run root (<root>/<case>/N%%04d/<arm>)")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="trained")
    a = ap.parse_args(argv)
    with open(a.refs) as fh:
        refs = json.load(fh)
    md, _res = compare_runs(a.trained, a.arm, refs, a.runs.split(), a.out, a.label)
    print(chr(10).join(md), flush=True)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "compare":
        return main_compare(argv[1:])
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
