"""s8_combo_work.py -- the work tables of SPEC_5 section 1 (29 Dec 2026), built from the combined job's records (read only).

    python -B s8_combo_work.py --root ROOT [--phaseb CSV] [--grid DIR] [--stage N=CSV ...] [--s4out DIR ...]
                               [--recost CSV] [--dest DIR]
    (s8_combo.py post calls build() with the job's own paths; ROOT/work/ by default)

Sources (every one optional; a missing one is listed in work.json 'sources'):
  phaseB   OUTB/runs.csv (s8_lref_collect.py) + each run's end.json            -> linear part Lref, rules = arm (R3b ...)
  grid     OUTG/runs/<ladder>_C<c>/end.json + OUTG/ladders/<ladder>.json         -> lin / scheme / rules of the ladder
  stage    Stage 3 (d = 2) / Stage 4 (d = 3) report runs.csv (S8_COMBO_STAGE_CSV 'N=path;...'), the end.json of each run
           looked up under <csv>/../.. and the --s4out dirs.  part lambda0+mu -> 'Llock' (conduction + viscosity in L,
           formed at the iterate: the paper's L_lock), lambda0 -> 'Llock_l0' (conduction only).  HERM31 rules 'RL'.
  recost   ROOT/recost/recost.csv: C_combo = the run's ledger x the combined job's f-paired prices (shared c_f).
Keys of every row: d, case, D, lin, scheme, rules (+ source).  Case names: d = 2 K1/K2/K3 = D 2/10/50, K4 = warm D 10
  (the grid's); Stage 4 (d = 3) the same names with '_3d'.  Phase B Mach-scan runs: K<D>_M<mach>.

Outputs in DEST (ROOT/work):
  work_runs.csv     every run, losers and failures included (status column), with C_combo and C_runner, the error, and
                    for HERM runs: mean passes per counted step, the largest passes in one full-step attempt, the median
                    observed rate q, the fallback (halved) steps.
  work_matched.csv  per (d, case, D, lin, scheme, rules, tol, source) and eps in {1e-6, 1e-8, 1e-10}: C(eps) = the smallest
                    C_combo over the group's ok runs with error <= eps ('cheapest_below', the Stage 3 rule);
                    C_loglog = log-log interpolation of C between the bracketing ok rungs (error just above / just below
                    eps), when both exist; ratio_same_lin = C(eps) / min C(eps) over all groups with the same (d, case, D,
                    lin); ratio_all = C(eps) / min C(eps) over all groups of (d, case, D).  Reductions over FINITE values
                    only (L016); a group with no priced run below eps has C empty and a 'why'.
  work_herm.csv     per HERM group: the largest Courant that ran ok with no fallback, the smallest Courant with a
                    fallback, and the rung list.
  work.json         definitions, sources, counts.
C is the work after the start (the start work C_start is a separate column, as in every runner).  The error is the
relative 2-norm over all cells and the 5 conserved fields against the case's h/2 reference (the same formula in every
source)."""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time

TARGETS = (1e-6, 1e-8, 1e-10)
CASE_OF_D = {2.0: "K1", 10.0: "K2", 50.0: "K3"}
D_OF_CASE = {"K1": 2.0, "K2": 10.0, "K3": 50.0, "K4": 10.0}
PART_LIN = {"lambda0+mu": "Llock", "lambda0": "Llock_l0"}
STAGE_DIM = {"3": 2, "4": 3}
TOL_DEFAULT = 3.0e-10              # full-step tolerance of every run but the G3 tolerance ladders
TOL_NA = "not applicable"          # tol_source of a scheme without a full-step iteration tolerance (competing methods)
COLS = ("source", "d", "case", "D", "lin", "scheme", "rules", "tol", "tol_source", "courant", "courant_actual", "N", "dt", "status", "err",
        "C_combo", "C_runner", "C_start", "unpriced", "passes_mean", "passes_max_full_attempt", "passes_max_step",
        "q_median", "q_max", "fallback_steps", "counted_steps", "run", "path")
KEYF = ("d", "case", "D", "lin", "scheme", "rules", "tol", "tol_source", "source")
MCOLS = ("d", "case", "D", "lin", "scheme", "rules", "tol", "tol_source", "source", "eps", "C", "courant_at_C", "err_at_C", "N_at_C", "how",
         "C_loglog", "ratio_same_lin", "best_same_lin", "ratio_all", "best_all", "n_ok", "n_runs", "why")
HCOLS = ("d", "case", "D", "lin", "scheme", "rules", "tol", "tol_source", "source", "courant_max_no_fallback", "courant_min_with_fallback",
         "fallback_steps_by_courant", "passes_mean_by_courant", "q_median_by_courant", "passes_max_by_courant")


def fin(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def winpath(p):
    if os.name == "nt" and p and p.startswith("/mnt/") and len(p) > 6:
        return p[5].upper() + ":" + p[6:]
    return p


def npath(p):
    return os.path.normcase(os.path.normpath(winpath(p))) if p else p


def is_herm(s):
    return str(s or "").upper().startswith("HERM")


def steps_max(d):
    """largest npass of one step record (start records excluded) in d/steps.jsonl or d/*/steps.jsonl; None if none"""
    best = None
    for p in [os.path.join(d, "steps.jsonl")] + sorted(glob.glob(os.path.join(d, "*", "steps.jsonl"))):
        if not os.path.isfile(p):
            continue
        with open(p) as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if str(r.get("kind") or "").startswith("start"):
                    continue
                n = fin(r.get("npass"))
                if n is not None:
                    best = n if best is None else max(best, n)
        break
    return best


def herm_of(e):
    h = (e or {}).get("herm") or {}
    return dict(passes_mean=fin(h.get("Nbar_k")), passes_max_full_attempt=fin(h.get("max_passes_full_attempt")),
                q_median=fin(h.get("q_full_median")), q_max=fin(h.get("q_full_max")),
                fallback_steps=fin(h.get("steps_fell_back")), counted_steps=fin(h.get("counted_steps")))


def load_recost(p):
    out = {}
    if not p or not os.path.isfile(p):
        return out
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            k = r["path"]
            if "#" in k:
                a, b = k.rsplit("#", 1)
                k = npath(a) + "#" + b
            else:
                k = npath(k)
            out[k] = r
    return out


def put_C(row, rc, key, runner_C):
    r = rc.get(key)
    row["C_runner"] = fin(runner_C)
    row["C_combo"] = fin(r.get("C_combo")) if r else None
    row["unpriced"] = (r.get("unpriced") if r else "not in recost.csv")


# ------------------------------------------------------------------------------------------------ sources
def ladder_tol(name, lad):
    """(full-step tolerance, tol_source) of a grid HERM ladder: 'ladder_file' (its ladder file's 'tol'), else 'name_suffix'
    (the G3 suffix _t<a>em<bb>), else 'default': NO record of the tolerance (a ladder file is written only when the ladder
    stops; a ladder cut by the deadline has none).  A 'default' row gets tol None, so it forms its own flagged group and is
    never pooled with a 3e-10 group under a neutral key (lesson L010)"""
    t = fin((lad or {}).get("tol"))
    if t is not None:
        return t, "ladder_file"
    m = re.search(r"_t(\d+)em(\d+)$", name or "")
    if m:
        return float("%se-%s" % m.groups()), "name_suffix"
    return None, "default"


def rows_phaseb(csvp, rc):
    out = []
    if not csvp or not os.path.isfile(csvp):
        return out
    with open(csvp, newline="") as fh:
        for r in csv.DictReader(fh):
            D = fin(r.get("D"))
            mach = r.get("mach_target")
            case = CASE_OF_D.get(D, "D%g" % D if D is not None else "?")
            if mach not in (None, ""):
                case = "%s_M%s" % (case, mach)
            d = os.path.dirname(winpath(r["path"]))
            e = rjson(os.path.join(d, "end.json"), {})
            hm = herm_of(e)
            row = dict(source="phaseB", d=2, case=case, D=D, lin="Lref", scheme="HERM31", rules=r.get("arm"), tol=TOL_DEFAULT,
                       tol_source="locked_path",
                       courant=fin(r.get("courant")), courant_actual=fin(r.get("courant_actual")), N=r.get("N"),
                       dt=fin(r.get("dt")), status=r.get("status"), err=fin(r.get("eps_T")), C_start=fin(r.get("C_start")),
                       passes_mean=fin(r.get("Nbar_k")), passes_max_full_attempt=hm["passes_max_full_attempt"],
                       passes_max_step=steps_max(d), q_median=fin(r.get("q_median")), q_max=fin(r.get("q_max")),
                       fallback_steps=fin(r.get("steps_halved")), counted_steps=fin(r.get("counted_steps")),
                       run=r.get("run"), path=d)
            put_C(row, rc, npath(d), r.get("C"))
            out.append(row)
    return out


def rows_grid(gdir, rc):
    out = []
    if not gdir or not os.path.isdir(os.path.join(gdir, "runs")):
        return out
    lad = {}
    for p in glob.glob(os.path.join(gdir, "ladders", "*.json")):
        x = rjson(p, {})
        if x.get("name"):
            lad[x["name"]] = x
    for ep in sorted(glob.glob(os.path.join(gdir, "runs", "*", "end.json"))):
        d = os.path.dirname(ep)
        e = rjson(ep, {})
        name = os.path.basename(d).rsplit("_C", 1)[0]
        L = lad.get(name, {})
        case = e.get("case") or L.get("case")
        lin = e.get("lin") or L.get("lin")
        sch = e.get("scheme") or L.get("scheme") or e.get("arm")
        rules = e.get("rules") or L.get("rules")
        r = e.get("rung") or {}
        hm = herm_of(e)
        if e.get("s3_end"):                       # the locked lane's runs carry the Stage-3-style record beside them
            hm = herm_of(rjson(os.path.join(d, e["s3_end"]), {}))
        cnt = e.get("counters") or {}
        row = dict(source="grid", d=2, case=case, D=D_OF_CASE.get(case), lin=lin, scheme=sch, rules=rules,
                   tol=None, tol_source=TOL_NA,
                   courant=fin(e.get("courant", r.get("courant"))), courant_actual=fin(e.get("courant_actual",
                                                                                                r.get("courant_actual"))),
                   N=e.get("N", r.get("N")), dt=fin(e.get("dt", r.get("dt"))), status=e.get("status"), err=fin(e.get("eps_T")),
                   C_start=fin((e.get("work") or {}).get("C_start")),
                   passes_mean=fin(e.get("passes_per_step")) if e.get("passes_per_step") is not None else hm["passes_mean"],
                   passes_max_full_attempt=hm["passes_max_full_attempt"], passes_max_step=steps_max(d),
                   q_median=fin(e.get("q_median")) if e.get("q_median") is not None else hm["q_median"],
                   q_max=fin(e.get("q_max")) if e.get("q_max") is not None else hm["q_max"],
                   fallback_steps=fin(cnt.get("fell_back")) if cnt.get("fell_back") is not None else hm["fallback_steps"],
                   counted_steps=fin(e.get("counted_steps")) if e.get("counted_steps") is not None else hm["counted_steps"],
                   run=os.path.basename(d), path=d)
        if is_herm(sch):
            row["tol"], row["tol_source"] = ladder_tol(name, L)
        if not is_herm(sch):
            for k in ("passes_mean", "passes_max_full_attempt", "passes_max_step", "q_median", "q_max", "fallback_steps"):
                row[k] = None
        put_C(row, rc, npath(d), (e.get("work") or {}).get("C"))
        out.append(row)
    return out


def rows_stage(st, csvp, rc, s4outs):
    out = []
    if not os.path.isfile(winpath(csvp)):
        return out
    dim = STAGE_DIM.get(str(st), 0)
    bases = [os.path.dirname(os.path.dirname(winpath(csvp)))] + [winpath(x) for x in s4outs]
    with open(winpath(csvp), newline="") as fh:
        for r in csv.DictReader(fh):
            D = fin(r.get("D"))
            case = CASE_OF_D.get(D, "D%g" % D if D is not None else "?") + ("_3d" if dim == 3 else "")
            e, rd = {}, None
            for b in bases:
                p = os.path.join(b, "runs", r["id"], "end.json")
                if os.path.isfile(p):
                    e, rd = rjson(p, {}), os.path.dirname(p)
                    break
            ad = os.path.join(rd, e["attempt_dir"]) if (rd and e.get("attempt_dir")) else rd
            hm = herm_of(e)
            h = is_herm(r.get("method"))
            row = dict(source="stage%s" % st, d=dim, case=case, D=D, lin=PART_LIN.get(r.get("part"), r.get("part")),
                       scheme=r.get("method"), rules=("RL" if h else "none"), tol=(TOL_DEFAULT if h else None),
                       tol_source=("stage_spec" if h else TOL_NA), courant=fin(r.get("courant")),
                       courant_actual=fin(r.get("courant_actual")), N=r.get("N"), dt=fin(r.get("dt")),
                       status=r.get("status"), err=fin(r.get("err_l2")), C_start=fin(r.get("C_start")),
                       passes_mean=fin(r.get("mean_iter_per_step")) if h else None,
                       passes_max_full_attempt=hm["passes_max_full_attempt"] if h else None,
                       passes_max_step=(steps_max(ad) if (h and ad) else None),
                       q_median=fin(r.get("q_full_median")) if h else None, q_max=fin(r.get("q_full_max")) if h else None,
                       fallback_steps=fin(r.get("steps_halved")) if h else None,
                       counted_steps=(fin(r.get("full_steps_kept") or 0) + fin(r.get("steps_halved") or 0)
                                      if (h and r.get("status") == "ok") else None),
                       run=r["id"], path=rd or "")
            put_C(row, rc, npath(csvp) + "#" + r["id"], r.get("C"))
            out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ tables
def gkey(r):
    """group of a ladder: the full-step tolerance is part of it (fix 29 Dec: the G3 3e-9 / 3e-8 / 3e-7 ladders were
    pooled with the 3e-10 ladder of the same member and rule set)"""
    return tuple(r[k] for k in KEYF)


def matched(rows):
    groups = {}
    for r in rows:
        groups.setdefault(gkey(r), []).append(r)
    out = []
    for k, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        ok = [r for r in rs if r["status"] == "ok" and r["err"] is not None]
        for eps in TARGETS:
            below = [r for r in ok if r["err"] <= eps and r["C_combo"] is not None and r["C_combo"] > 0]
            m = dict(zip(KEYF, k), eps=eps, n_ok=len(ok), n_runs=len(rs))
            if below:
                b = min(below, key=lambda r: r["C_combo"])
                m.update(C=b["C_combo"], courant_at_C=b["courant"], err_at_C=b["err"], N_at_C=b["N"], how="cheapest_below")
                above = [r for r in ok if r["err"] > eps and r["C_combo"] is not None and r["C_combo"] > 0 and
                         r["courant"] is not None and b["courant"] is not None and r["courant"] > b["courant"]]
                if above and b["err"] > 0:
                    a = min(above, key=lambda r: r["courant"])
                    t = (math.log(eps) - math.log(b["err"])) / (math.log(a["err"]) - math.log(b["err"]))
                    m["C_loglog"] = math.exp(math.log(b["C_combo"]) + t * (math.log(a["C_combo"]) - math.log(b["C_combo"])))
            else:
                if not ok:
                    st = sorted(set(str(r["status"]) for r in rs))
                    m["why"] = "no ok run with a finite error (statuses: %s)" % ",".join(st)
                elif not [r for r in ok if r["err"] <= eps]:
                    m["why"] = "not reached (smallest error %.3g)" % min(r["err"] for r in ok)
                else:
                    m["why"] = "reached, but no run with a finite C_combo (not f-paired)"
            out.append(m)

    def lab(m):
        return "%s/%s/%s" % (m["scheme"], m["rules"], m["source"]) + (
            "" if (m["tol"] == TOL_DEFAULT or m["tol_source"] == TOL_NA) else "/tol %s" % (
                "%g" % m["tol"] if m["tol"] is not None else "UNKNOWN"))
    for eps in TARGETS:
        cur = [m for m in out if m["eps"] == eps]
        for m in cur:
            if m.get("C") is None:
                continue
            same = [x for x in cur if x.get("C") is not None and (x["d"], x["case"], x["D"], x["lin"]) ==
                    (m["d"], m["case"], m["D"], m["lin"])]
            allc = [x for x in cur if x.get("C") is not None and (x["d"], x["case"], x["D"]) == (m["d"], m["case"], m["D"])]
            bs, ba = min(same, key=lambda x: x["C"]), min(allc, key=lambda x: x["C"])
            m.update(ratio_same_lin=m["C"] / bs["C"], best_same_lin=lab(bs), ratio_all=m["C"] / ba["C"],
                     best_all="%s on %s" % (lab(ba), ba["lin"]))
    return out


def herm_limits(rows):
    groups = {}
    for r in rows:
        if is_herm(r["scheme"]):
            groups.setdefault(gkey(r), []).append(r)
    out = []
    for k, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        ok = sorted([r for r in rs if r["status"] == "ok" and r["courant"] is not None], key=lambda r: r["courant"])
        nofb = [r["courant"] for r in ok if r["fallback_steps"] is not None and r["fallback_steps"] == 0]
        fb = [r["courant"] for r in ok if r["fallback_steps"] is not None and r["fallback_steps"] > 0]

        def ser(f):
            return ";".join("%g:%s" % (r["courant"], ("" if r[f] is None else "%.4g" % r[f])) for r in ok)
        out.append(dict(zip(KEYF, k),
                        courant_max_no_fallback=(max(nofb) if nofb else None),
                        courant_min_with_fallback=(min(fb) if fb else None),
                        fallback_steps_by_courant=ser("fallback_steps"), passes_mean_by_courant=ser("passes_mean"),
                        q_median_by_courant=ser("q_median"), passes_max_by_courant=ser("passes_max_full_attempt")))
    return out


def wcsv(p, cols, rows):
    tmp = p + ".tmp%d" % os.getpid()
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
    os.replace(tmp, p)


def build(root, phaseb=None, grid=None, stages=(), s4outs=(), recost=None, dest=None):
    dest = dest or os.path.join(root, "work")
    os.makedirs(dest, exist_ok=True)
    rc = load_recost(recost or os.path.join(root, "recost", "recost.csv"))
    src = dict(phaseB=phaseb, grid=grid, stages=list(stages), s4outs=list(s4outs),
               recost=recost or os.path.join(root, "recost", "recost.csv"), recost_rows=len(rc))
    rows = rows_phaseb(phaseb, rc) + rows_grid(grid, rc)
    for st, p in stages:
        rows += rows_stage(st, p, rc, s4outs)
    rows.sort(key=lambda r: (str(r["d"]), str(r["case"]), str(r["lin"]), str(r["scheme"]), str(r["rules"]), (r["tol"] if r["tol"] is not None else -1.0),
                             r["courant"] if r["courant"] is not None else -1.0))
    M = matched(rows)
    H = herm_limits(rows)
    wcsv(os.path.join(dest, "work_runs.csv"), COLS, rows)
    wcsv(os.path.join(dest, "work_matched.csv"), MCOLS, M)
    wcsv(os.path.join(dest, "work_herm.csv"), HCOLS, H)
    info = dict(utc=time.strftime("%FT%TZ", time.gmtime()), sources=src, n_runs=len(rows),
                n_runs_by_source={s: sum(1 for r in rows if r["source"] == s) for s in sorted(set(r["source"] for r in rows))},
                n_runs_without_C_combo=sum(1 for r in rows if r["C_combo"] is None),
                n_runs_tol_source={k: sum(1 for r in rows if r["tol_source"] == k) for k in
                                   sorted(set(r["tol_source"] for r in rows))},
                runs_tol_unknown=sorted(r["run"] for r in rows if r["tol_source"] == "default"),
                n_matched_cells=len(M), n_matched_with_C=sum(1 for m in M if m.get("C") is not None),
                targets=TARGETS, definitions=__doc__)
    with open(os.path.join(dest, "work.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print("work: %d runs, %d matched cells (%d with C), %d HERM groups -> %s" % (
        len(rows), len(M), info["n_matched_with_C"], len(H), dest), flush=True)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--phaseb")
    ap.add_argument("--grid")
    ap.add_argument("--stage", action="append", default=[], help="N=path of a Stage N report runs.csv")
    ap.add_argument("--s4out", action="append", default=[])
    ap.add_argument("--recost")
    ap.add_argument("--dest")
    a = ap.parse_args(argv)
    st = [tuple(x.split("=", 1)) for x in a.stage]
    build(a.root, a.phaseb, a.grid, st, a.s4out, a.recost, a.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
