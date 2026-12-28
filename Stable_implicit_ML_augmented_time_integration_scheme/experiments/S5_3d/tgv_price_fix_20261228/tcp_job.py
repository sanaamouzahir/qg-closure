"""tcp_job.py -- the TGV training-case comparator PRICING FIX (28 Dec; job 34485223 died in its price phase).  Works in
the finished output OUT = tgv_train_cmp_1 of job 34485223; NO run unit is rerun (the 45 comparator records are read).
Every function of tgv_train_cmp_20261222/tc_job.py is reused unchanged (imported); only two things are added:
  tables  the 3 missing price tables (FIX_CASES) through tcp_table.py (= cmp20_table.py + the declared axpy-slope fallback,
          tcp_axpy.py), ALONE on the card, at the SAME dts tc_job.tables computes (every completed ARK3 / ARK4 rung + rk3:W);
          new pool ids 'tablefix_<case>' (the old 'table_<case>' markers are given up after 2 failures and stay as
          evidence); staged as inputs/tables/<case>__main.json as tc_job.tables does.  The 12 finished tables are
          sha256-checked against TABLES12_SHA256.txt BEFORE and AFTER (never retimed, never rewritten).
  price   tc_job.price unchanged, with cmp20_price.price_new guarded: a case without a complete V2 table -> that run's
          cost None + 'missing' (listed in PRICE_CHECK.json, STOP) instead of the KeyError 'summary' of job 34485223.
  report  tc_job.report unchanged.
    python -B tcp_job.py verify|tables|price|report|all|dry --out OUT
Exit: 0 ok; 2 refused (a finished table changed / a phase marker missing); 4 a table or the price check failed."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
TCD = os.path.join(S5, "tgv_train_cmp_20261222")
CMP20 = os.path.join(S5, "cmp20")
for _d in (TCD, CMP20, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import tc_job as TJ  # noqa: E402  (no jax at import)

TCP_TABLE = os.path.join(HERE, "tcp_table.py")
SHA12 = os.path.join(HERE, "TABLES12_SHA256.txt")
FIX_CASES = ("TG2k0p317_64", "TG2k3p4667em03r_64", "TG2k3p5000em05r_64")
PHASES = ("verify", "tables", "verify_after", "price", "report")


def say(m):
    print("[tcp_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha12_list():
    out = []
    for ln in open(SHA12):
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            h, rel = ln.split(None, 1)
            out.append((h, rel.strip().lstrip("*")))
    return out


def verify(a, tag="verify"):
    """the 12 finished tables (tables/ and inputs/tables/) byte-identical to job 34485223's"""
    res, bad = [], []
    for h, rel in sha12_list():
        p = os.path.join(a.out, rel)
        got = sha(p) if os.path.exists(p) else None
        res.append(dict(file=rel, want=h, got=got, ok=got == h))
        if got != h:
            bad.append(rel)
    TJ.wjson(os.path.join(TJ.P(a.out)["done"], "fix_%s.json" % tag),
             dict(ok=not bad, bad=bad, files=res, utc=time.strftime("%FT%TZ", time.gmtime()),
                  job=os.environ.get("SLURM_JOB_ID"), tree=os.environ.get("TCP_TREE")))
    say("%s: %d finished-table files, %s" % (tag, len(res), "all unchanged" if not bad else "CHANGED %s" % bad))
    return 0 if not bad else 2


def fix_tasks(out, plan):
    import cs
    p = TJ.P(out)
    T, info = [], {}
    for lab in FIX_CASES:
        dts = ["%s:%s" % (s, ",".join(str(n) for n in TJ.completed_ark(out, lab, s))) for s in ("ark3", "ark4")
               if TJ.completed_ark(out, lab, s)]
        dts.append("rk3:%d" % int(plan["cases"][lab]["W"]))     # tc_job.tables' rule, unchanged
        tj = os.path.join(p["tables"], "%s__cmp20.json" % lab)
        tid = "tablefix_%s" % lab
        cmd = TJ.chain_cmd(plan, lab, TCP_TABLE, "--plan", p["plan"], "--case", lab, "--", "table", "--case", lab,
                           "--out", out, "--work", p["work"], "--dts", *(dts + ["--tag", "cmp20"]))
        T.append(cs.Task(tid, cmd, TJ.case_env(out, plan, lab, tid), "table", (), 1.0,
                         done=lambda tj=tj: bool((TJ.rjson(tj, {}) or {}).get("complete"))))
        info[lab] = dict(dts=dts, table=tj, tid=tid)
    return T, info


def tables(a):
    TJ.need(a.out, "stage", "runs")
    TJ.clean_parent_env()
    os.environ["CS_MF_TABLE"] = os.environ.get("TC_TABLE_MF", "0.85")
    p, plan = TJ.P(a.out), TJ.plan_of(a.out)
    T, info = fix_tasks(a.out, plan)
    res = {}
    for t in T:                                                    # one at a time: ALONE on the card
        lab = t.id[len("tablefix_"):]
        rc = TJ.pool(a.out, [t], "price table of %s (fix 28 Dec, alone on the card)" % lab, 1)
        tj = info[lab]["table"]
        T_ = TJ.rjson(tj, {}) or {}
        ok = bool(T_.get("complete"))
        if ok:
            os.makedirs(p["inputs"], exist_ok=True)
            shutil.copyfile(tj, os.path.join(p["inputs"], "%s__main.json" % lab))
        res[lab] = dict(dts=info[lab]["dts"], rc=rc, ok=ok, sha256=sha(tj) if ok else None,
                        axpy_slope_fallback=(T_.get("axpy_slope_fallback") or {}).get("states"))
    ok = all(v["ok"] for v in res.values())
    allc = {lab: bool((TJ.rjson(os.path.join(p["tables"], "%s__cmp20.json" % lab), {}) or {}).get("complete"))
            for lab in plan["order"]}
    TJ.wjson(os.path.join(p["done"], "tables_fix.json"), dict(fixed=res, complete_all=allc,
                                                              n_complete=sum(allc.values()), n_cases=len(allc)))
    TJ.done_phase(a.out, "tables_fix", dict(ok=ok and all(allc.values()), cases=res))
    say("tables: fixed %s; %d / %d case tables complete" % ({k: v["ok"] for k, v in res.items()}, sum(allc.values()),
                                                             len(allc)))
    return 0 if ok and all(allc.values()) else 4


def guard_price_new(CP):
    """cmp20_price.price_new behind a guard: no complete V2 table of the case -> cost None + missing (never a KeyError)"""
    orig = CP.price_new
    if getattr(orig, "_tcp_guard", False):
        return orig

    def price_new(row, scheme, variant, N, d, T, group):
        main = (T or {}).get("main") or {}
        if not main.get("complete") or "summary" not in main:
            return dict(C_v2=None, missing="no complete V2 price table for this case (tables/<case>__cmp20.json)",
                        solve_pricing="", flags="no-table")
        return orig(row, scheme, variant, N, d, T, group)

    price_new._tcp_guard = True
    CP.price_new = price_new
    return price_new


def price(a):
    import cmp20_price as CP
    guard_price_new(CP)
    return TJ.price(a)


def report(a):
    return TJ.report(a)


def dry(a):
    plan = TJ.rjson(os.path.join(TCD, "plan.json"))
    p = TJ.P(a.out)
    for lab in FIX_CASES:
        dts = ["%s:%s" % (s, ",".join(str(n) for n in TJ.completed_ark(a.out, lab, s))) for s in ("ark3", "ark4")
               if TJ.completed_ark(a.out, lab, s)] + ["rk3:%d" % int(plan["cases"][lab]["W"])]
        print(" ".join(TJ.chain_cmd(plan, lab, TCP_TABLE, "--plan", p["plan"], "--case", lab, "--", "table", "--case",
                                    lab, "--out", a.out, "--work", p["work"], "--dts", *(dts + ["--tag", "cmp20"]))))
    print("12 finished-table files checked: %d" % len(sha12_list()))
    return 0


FN = dict(verify=verify, tables=tables, verify_after=lambda a: verify(a, "verify_after"), price=price, report=report)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=PHASES + ("all", "dry"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        return dry(a)
    if a.cmd != "all":
        return FN[a.cmd](a)
    rc_all = 0
    for ph in PHASES:
        rc = FN[ph](a)
        if rc == 2:
            say("phase %s REFUSED (rc 2): stop" % ph)
            return 2
        if rc != 0:
            say("phase %s rc %d: continuing (recorded) so the finished runs are priced and reported" % (ph, rc))
            rc_all = rc_all or rc
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
