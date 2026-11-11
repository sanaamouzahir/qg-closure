"""g1s_verify.py -- reads the WRITTEN records of a g1s run and prints quantity -> file / key -> value seen; exit 1 if anything
required is absent, non-finite where numeric, or trivial (all zero / all None where it must vary).  No jax.
    python -B g1s.py verify --out OUT [--toy-case TGV16]
--toy-case: the dry-run toy.  Quantities the toy cannot produce are printed NOT EXERCISED with the reason, and are only
accepted for that case; the job's own rows get no such pass.  Rows tagged dry_fake (stored control rows used to exercise
the report) are not science rows: they count for the report-stage checks only.
Per piece: which test stopped it (stop_kind: theta = the relative test, floor), e_ref source and value, passes, size, depth,
final |D| and q.  Per step: fallbacks, skipped attempts, accepted full steps, attempts' rates.  Per run: ledger, cost columns
(start in its own column), errors at T and on the grid in both norms, min rho, min p, theta < 1 census, final field file,
node, tree sha.  Report stage: orders against the old-rule rows; equal error, 'not bracketed' where missing."""
import argparse
import csv
import glob
import json
import math
import os
import re

import g1s as G

STATUS_BAD = "MISSING"


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class V:
    def __init__(self):
        self.rows, self.bad, self.notex = [], 0, 0

    def add(self, q, where, seen, ok, note=""):
        st = "OK" if ok else STATUS_BAD
        self.bad += int(not ok)
        self.rows.append((q, where, str(seen)[:90], st + (" " + note if note else "")))

    def skip(self, q, where, why):
        self.notex += 1
        self.rows.append((q, where, "-", "NOT EXERCISED: " + why))

    def show(self):
        w = [max(len(r[i]) for r in self.rows) for i in range(3)]
        print("%-*s | %-*s | %-*s | status" % (w[0], "quantity", w[1], "file / key", w[2], "value seen"))
        for r in self.rows:
            print("%-*s | %-*s | %-*s | %s" % (w[0], r[0], w[1], r[1], w[2], r[2], r[3]))


def nontrivial(xs):
    v = [x for x in xs if x is not None]
    return bool(v) and any(x != 0 for x in v)


def check_row(v, r, rel, toy):
    tag = "%s N %s" % (r.get("case"), r.get("N"))
    sd = r.get("steps_detail") or []
    pcs = [p for s in sd for p in (s.get("pieces") or [])]
    ok_p = [p for p in pcs if p.get("ok")]
    # ---- per piece
    if pcs:
        v.add("[%s] piece stop test" % tag, rel + ":steps_detail[].pieces[].stop_kind",
              sorted({str(p.get("stop_kind")) for p in ok_p}), bool(ok_p) and all(p.get("stop_kind") in ("theta", "floor") for p in ok_p))
        v.add("[%s] piece e_ref source" % tag, rel + ":..pieces[].e_ref_src", sorted({str(p.get("e_ref_src")) for p in ok_p}),
              all(p.get("e_ref_src") in ("full_step", "piece", "none") for p in ok_p))
        v.add("[%s] piece four-level flag + estimate" % tag, rel + ":..pieces[].four_levels / est_prev", "%d of %d with four levels" % (
            sum(1 for p in ok_p if p.get("four_levels")), len(ok_p)), all(isinstance(p.get("four_levels"), bool) for p in ok_p) and
            all(fin(p.get("est_prev")) and p["est_prev"] > 0 for p in ok_p if p.get("four_levels")))
        acc = [p for p in ok_p if p.get("e_ref_src") in ("full_step", "piece")]
        v.add("[%s] piece e_ref value" % tag, rel + ":..pieces[].e_ref / e_piece", "%d with value" % len(acc),
              all(fin(p.get("e_ref")) and p["e_ref"] > 0 and fin(p.get("e_piece")) and p["e_piece"] > 0 for p in acc) and
              all(p.get("e_ref") is None for p in ok_p if p.get("e_ref_src") == "none"))
        v.add("[%s] piece passes" % tag, rel + ":..pieces[].npass", "%s..%s" % (min(p["npass"] for p in pcs), max(p["npass"] for p in pcs)),
              all(isinstance(p.get("npass"), int) for p in pcs) and nontrivial([p["npass"] for p in pcs]))
        v.add("[%s] piece size, depth" % tag, rel + ":..pieces[].h, depth", sorted({str(p.get("depth")) for p in pcs}),
              all(fin(p.get("h")) and p["h"] > 0 and isinstance(p.get("depth"), int) for p in pcs))
        v.add("[%s] piece final |D|, q" % tag, rel + ":..pieces[].D[-1], rates[-1]", "%d pieces" % len(ok_p),
              all((p.get("D") or [None])[-1] is not None and fin(p["D"][-1]) for p in ok_p) and
              nontrivial([p["D"][-1] for p in ok_p]) and all(fin(x) for p in ok_p for x in (p.get("rates") or [])))
        v.add("[%s] piece stop values" % tag, rel + ":..pieces[].stop_value", "len 4", all(
            len(p.get("stop_value") or []) == 4 and fin(p["stop_value"][0]) and fin(p["stop_value"][3]) for p in ok_p))
    # ---- per step
    v.add("[%s] steps recorded" % tag, rel + ":steps_detail", len(sd), len(sd) > 0)
    v.add("[%s] fallbacks" % tag, rel + ":nsubfb, steps_detail[].fell_back", r.get("nsubfb"),
          isinstance(r.get("nsubfb"), int) and all(isinstance(s.get("fell_back"), bool) for s in sd))
    v.add("[%s] skipped attempts" % tag, rel + ":skip_counts.n_skipped", (r.get("skip_counts") or {}).get("n_skipped"),
          isinstance((r.get("skip_counts") or {}).get("n_skipped"), int))
    acc_s = [s for s in sd if not s.get("fell_back") and not s.get("failed")]
    v.add("[%s] accepted full steps; stop kind" % tag, rel + ":steps_detail[].stop", "%d, %s" % (len(acc_s), sorted({
        str(s.get("stop")) for s in acc_s})), all(s.get("stop") in ("theta", "floor", "phi_first") for s in acc_s))
    atts = [a for s in sd for a in (s.get("attempts") or [])]
    rts = [e.get("q_D") for a in atts for e in (a.get("passes") or []) if e.get("q_D") is not None]
    if atts:
        v.add("[%s] attempts' rates" % tag, rel + ":..attempts[].passes[].q_D", "%d values" % len(rts),
              bool(rts) and all(fin(x) for x in rts))
        v.add("[%s] attempts' e_ref flag" % tag, rel + ":..attempts[].e_ref_exists", sorted({str(a.get("e_ref_exists")) for a in atts}),
              all(isinstance(a.get("e_ref_exists"), bool) for a in atts))
        v.add("[%s] attempts' e_ref source" % tag, rel + ":..attempts[].e_ref_src", sorted({str(a.get("e_ref_src")) for a in atts}),
              all(a.get("e_ref_src") in ("full_step", "piece", "none") for a in atts))
    # ---- per run
    led = r.get("ledger") or {}
    v.add("[%s] ledger" % tag, rel + ":ledger", "f %s, %d keys" % (led.get("f"), len(led)), fin(led.get("f")) and led.get("f") > 0)
    v.add("[%s] ledger start component" % tag, rel + ":ledger_by_comp.start", len((r.get("ledger_by_comp") or {}).get("start") or {}),
          bool((r.get("ledger_by_comp") or {}).get("start")))
    for nm, k in (("rel l2", "err_T_rel_l2"), ("scheme norm", "err_T_scheme_norm")):
        v.add("[%s] error at T, %s" % (tag, nm), rel + ":" + k, r.get(k), fin(r.get(k)) and r.get(k) > 0)
    for nm, k in (("rel l2", "errors_rel_l2"), ("scheme norm", "errors")):
        g = r.get(k) or {}
        v.add("[%s] error on the grid, %s" % (tag, nm), rel + ":" + k, "%d points" % len(g), len(g) >= 2 and all(fin(x) for x in g.values()))
    lm = r.get("lean_monitor") or {}
    if lm.get("n_observed"):
        v.add("[%s] min rho, min p" % tag, rel + ":lean_monitor.rho_min, p_min", (lm.get("rho_min"), lm.get("p_min")),
              fin(lm.get("rho_min")) and fin(lm.get("p_min")))
        v.add("[%s] theta < 1 census" % tag, rel + ":lean_monitor.steps_with_theta_lt_1, faces_theta_lt_1_max", (
            lm.get("steps_with_theta_lt_1"), lm.get("faces_theta_lt_1_max")), isinstance(lm.get("steps_with_theta_lt_1"), int)
            and fin(lm.get("faces_theta_lt_1_max")))
    elif toy:
        v.skip("[%s] min rho, min p, theta census" % tag, rel + ":lean_monitor", "the per-step probe was not available on the toy")
    else:
        v.add("[%s] min rho, min p, theta census" % tag, rel + ":lean_monitor", lm, False)
    lf = r.get("last_field") or {}
    if toy and not lf.get("saved") and not os.environ.get(G.F.LF_ENV):
        v.skip("[%s] final field" % tag, rel + ":last_field", "FOC_LASTFIELD not set in this process")
    else:
        v.add("[%s] final field file" % tag, rel + ":last_field.path, sha256", lf.get("path"),
              bool(lf.get("saved")) and bool(lf.get("sha256")) and (not lf.get("path") or os.path.exists(lf["path"])))
    v.add("[%s] node" % tag, rel + ":node", r.get("node"), bool(r.get("node")))
    v.add("[%s] tree sha" % tag, rel + ":code_commit", r.get("code_commit"), bool(re.fullmatch(r"[0-9a-f]{40}", str(r.get("code_commit")))))
    fk = r.get("floor_knobs") or {}
    v.add("[%s] rule in force" % tag, rel + ":floor_knobs", (fk.get("stop_unified"), fk.get("newton_tol"), fk.get("piece_floor")),
          fk.get("stop_unified") == "on" and fk.get("newton_tol") == G.FLOOR and fk.get("piece_floor") == G.FLOOR)
    return len(pcs), acc_s, {p.get("e_ref_src") for p in ok_p}


def csv_rows(out, name):
    p = os.path.join(out, "csv", "%s.csv" % name)
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--toy-case", default=None)
    a = ap.parse_args(argv)
    v = V()
    ps = sorted(p for root in (G.jroot(a.out), G.n2sf_rows_root())
                for p in glob.glob(os.path.join(root, "runs", G.ARM + "*", "*_N*.json")) if G._json_ok(p))
    v.add("run rows of %s" % G.ARM, "json/<camp>/runs/%s*" % G.ARM, len(ps), bool(ps))
    npieces, naccepted, srcs, nreal = 0, 0, set(), 0
    for p in ps:
        r = json.load(open(p, encoding="utf-8"))
        if r.get("dry_fake"):
            continue
        toy = bool(a.toy_case and r.get("case") == a.toy_case)
        nreal += 1
        n, acc, sr = check_row(v, r, os.path.relpath(p, a.out), toy)
        npieces += n
        naccepted += len(acc)
        srcs |= sr
    v.add("science rows checked", "(not dry_fake)", nreal, nreal > 0)
    v.add("pieces exist (non-trivial piece records)", "steps_detail[].pieces[]", npieces, npieces > 0)
    v.add("accepted full steps exist", "steps_detail[]", naccepted, naccepted > 0)
    v.add("both e_ref sources seen across the rows", "pieces[].e_ref_src", sorted(str(x) for x in srcs),
          (bool(a.toy_case) and {"full_step", "piece"} <= srcs) or (not a.toy_case and bool(srcs)))
    # ---- report stage
    rows = csv_rows(a.out, "g1s_rows")
    v.add("report: rung table", "csv/g1s_rows.csv", None if rows is None else len(rows), bool(rows))
    for r in rows or []:
        tag = "%s N %s" % (r["case"], r["N"])
        if not r.get("e_rel_new"):
            continue
        toy = bool(a.toy_case and r["case"] == a.toy_case)
        cols = ("feq_head_new", "feq_start_new", "feq_total_new")
        fv = {k: float(r[k]) if r.get(k) not in ("", None) else None for k in cols}
        good = all(fin(x) for x in fv.values())
        if toy and not good:
            v.skip("[%s] cost columns" % tag, "csv/g1s_rows.csv", "no L40S price table for the 16^3 toy (status: %s)" % r.get("cost_status_new"))
        else:
            v.add("[%s] cost columns, start apart" % tag, "csv/g1s_rows.csv:" + ",".join(cols), fv,
                  good and fv["feq_start_new"] > 0 and fv["feq_total_new"] > fv["feq_head_new"] > 0)
    orows = csv_rows(a.out, "g1s_orders")
    fit = [x for x in orows or [] if x.get("fitted") not in ("", None)]
    v.add("report: orders against the old-rule rows", "csv/g1s_orders.csv:fitted", "%d fitted of %d" % (len(fit), len(orows or [])),
          bool(fit) and {"g10s_plain (new)", "g10_plain (control)"} <= {x["arm"] for x in fit})
    erows = csv_rows(a.out, "g1s_eqerr")
    st = sorted({x["status"] for x in erows or []})
    v.add("report: equal error against stored comparators", "csv/g1s_eqerr.csv:status", "%d cells %s" % (len(erows or []), st), bool(erows))
    v.add("report: 'not bracketed' recorded where stored runs are missing", "csv/g1s_eqerr.csv", st, "not bracketed" in st)
    v.add("report md", "md/G10_STOP_FIX.md", os.path.exists(os.path.join(a.out, "md", "G10_STOP_FIX.md")),
          os.path.exists(os.path.join(a.out, "md", "G10_STOP_FIX.md")))
    v.show()
    print("[g1s verify] %d rows, %d MISSING / non-finite / trivial, %d NOT EXERCISED" % (len(v.rows), v.bad, v.notex))
    return 1 if v.bad else 0
