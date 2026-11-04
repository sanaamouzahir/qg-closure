"""g10.py -- the g10 full-run comparison (spec experiments/S5_3d/spec/G10_LOCK_AND_FULLRUN_spec.md v1, 4 Nov; decisions
../LOG.md).  Thin driver: every number path is hfa.py's (arms = nnj.run_arm inside s5_run.cell with the rhem3 preset 'g10';
ARK3 = s5_run.run_ark3, the exact integer search hfa.search, cold and warm, both norms); every price is the night job's
(bn.price_row -> hfa_report.flat_run, L40S tables of job 27564772, start ramp excluded from the headline).  Adds:
  import    byte-identical copies (never overwritten, sha256 manifest) of (a) job 27818706's reference records, (b) job
            27728303's 116 stored ARK3 runs (window 2000, the search cache), (c) the night job 27859760's window-2000 cold
            ARK3 runs (its new ones; the ones it copied from (b) must be byte-identical to (b), else REFUSED)
  identity  ONE rung per case of arm (b) (net 14ac168d) rerun with the g10 preset MINUS switch 7 and MINUS the e_ref bug
            fix (hfa arm g10_id) and compared bit for bit with job 27818706's arm-4 row (nn2_halves_all__w14ac168d): every
            count equal, errors bit-equal (rel l2 at T and on the grid,
            scheme norm at T).  A counter key that did not exist in that tree (added
            since, e.g. n_est_bound) must be 0 here and is listed in the record; anything else differing -> FAIL (exit 3)
    python -B g10.py import   --out OUT --prev-out RUN_HFR --old-out RUN_HFA --bn-out RUN_BN                (no jax)
    <jax python> -B g10.py identity --out OUT --prev-out RUN_HFR --work WORK --case C --N n --net D --expect-sha S
Exit 0 ok; 1 failed; 2 refused; 3 identity mismatch."""
import argparse
import copy
import glob
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
for _d in (os.path.join(S5, "halves_fullT_vs_ark3", "code"), os.path.join(S5, "halves_fd_relstop", "code"),
           os.path.join(S5, "beat_ark3_night", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import hfa as H  # noqa: E402  (a3c -> c3d -> s5_run before any jax)
import hfr as HR  # noqa: E402  (compare_rows: the identity rule of jobs 27818706 / 27843588)
import bn as B  # noqa: E402  (byte-identical copy rule, row completeness)

C = H.C
CAMP = H.CAMPAIGN
CASES = ("KHr_64", "TGVL_64")
PREV_JOB = "27818706"
PREV_AID = "nn2_halves_all__w14ac168d"                       # job 27818706's arm 4 (retrained net, all changes)
NET_SHA_B = HR.NET_SHA_RETRAINED_A                           # 14ac168d...: arm (b), the identity net
ID_ARM = "g10_id"
EXPECT_ARK3_OLD = {"KHr_64": 66, "TGVL_64": 50}              # job 27728303's stored ARK3 runs (116)
ARMS = ("g10_net", "g10_plain")                              # the job's arms (the net is a job input: 3 nets + plain)


class Refused(Exception):
    pass


def say(msg):
    print("[g10 %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def jroot(out):
    return os.path.join(out, "json", CAMP)


# ------------------------------------------------------------------------------------------------ import
def ark3_list(root, case):
    """the complete window-2000 cold ARK3 runs of a run folder: ark3/<case>/N*.json (not __T400, not __warm)"""
    return sorted(p for p in glob.glob(os.path.join(jroot(root), "ark3", case, "N*.json"))
                  if os.path.basename(p)[1:-5].isdigit() and B._complete_json(p))


def do_import(a):
    for k in ("out", "prev_out", "old_out", "bn_out"):
        if not getattr(a, k):
            raise Refused("--%s is required" % k.replace("_", "-"))
    srcs = [os.path.realpath(x) for x in (a.prev_out, a.old_out, a.bn_out)]
    if os.path.realpath(a.out) in srcs:
        raise Refused("--out must differ from every source")
    man_p = os.path.join(jroot(a.out), "import", "IMPORT.json")
    man = C.load(man_p) if os.path.exists(man_p) else {"items": []}
    have = {x["rel"]: x for x in man["items"]}
    items = []
    for c in CASES:                                       # (a) job 27818706's reference records
        src = os.path.join(jroot(a.prev_out), "reference", "%s.json" % c)
        if not os.path.isfile(src) or not C.load(src).get("complete"):
            raise Refused("no complete reference record %s" % src)
        items.append(("reference/%s.json" % c, src, "job %s reference record" % PREV_JOB))
    for c in CASES:                                       # (b) job 27728303's stored ARK3 runs (window 2000)
        ps = ark3_list(a.old_out, c)
        if len(ps) != EXPECT_ARK3_OLD[c]:
            raise Refused("job 27728303: %d stored ARK3 runs for %s, expected %d" % (len(ps), c, EXPECT_ARK3_OLD[c]))
        old_names = {os.path.basename(p): p for p in ps}
        for p in ps:
            items.append(("ark3/%s/%s" % (c, os.path.basename(p)), p, "job 27728303 stored ARK3 run (window 2000, cold)"))
        nb = 0                                            # (c) the night job's window-2000 cold ARK3 runs
        for p in ark3_list(a.bn_out, c):
            b_ = os.path.basename(p)
            if b_ in old_names:                           # the night copied it from (b): must be the same bytes
                if B.sha(p) != B.sha(old_names[b_]):
                    raise Refused("%s differs from the stored 27728303 run %s" % (p, old_names[b_]))
                continue
            items.append(("ark3/%s/%s" % (c, b_), p, "job 27859760 ARK3 run (window 2000, cold)"))
            nb += 1
        say("import %s: %d stored ARK3 runs (27728303) + %d night runs (27859760)" % (c, len(ps), nb))
    ref_sha = {c: B.sha(os.path.join(jroot(a.prev_out), "reference", "%s.json" % c)) for c in CASES}
    for rel, src, what in items:                          # review 4 Nov: the ROW decides, not only its folder
        if not rel.startswith("ark3/"):
            continue
        r_ = C.load(src)
        c_ = rel.split("/")[1]
        if r_.get("window_h_rk3") is not None and int(r_["window_h_rk3"]) != 2000:
            raise Refused("%s: window_h_rk3 %s, not 2000" % (src, r_["window_h_rk3"]))
        if r_.get("ark3_variant") not in (None, "cold"):
            raise Refused("%s: ark3_variant %s, not cold" % (src, r_["ark3_variant"]))
        rs_ = (r_.get("reference") or {}).get("record_sha256")
        if rs_ is not None and rs_ != ref_sha[c_]:
            raise Refused("%s: reference record sha %s differs from the imported reference %s" % (src, rs_[:12],
                                                                                                   ref_sha[c_][:12]))
    items = [(rel, src, what if not rel.startswith("ark3/") else "%s (row job %s)" % (what, C.load(src).get("job")))
             for rel, src, what in items]
    n_new = 0
    for rel, src, what in items:
        dst = os.path.join(jroot(a.out), rel)
        new, hs = B._copy(src, dst)                       # Refused (bn.Refused) when dst exists with other bytes
        if rel in have and have[rel]["sha256"] != hs:
            raise Refused("import: %s changed at the source since the first import" % rel)
        if rel not in have:
            man["items"].append(dict(rel=rel, source=src, sha256=hs, what=what))
            have[rel] = man["items"][-1]
        n_new += int(new)
    man.update(rule="byte-identical copies, never overwritten; the night's copies of 27728303's runs must equal them",
               utc=C.utc(), code_commit=H.code_commit(), job=os.environ.get("SLURM_JOB_ID"),
               counts={c: sum(1 for x in man["items"] if x["rel"].startswith("ark3/%s/" % c)) for c in CASES})
    H.wjson(man_p, man)
    say("import: %d items in the manifest (%d new files this call)" % (len(man["items"]), n_new))
    return 0


# ------------------------------------------------------------------------------------------------ identity
def identity_path(out, case, N):
    return os.path.join(jroot(out), "identity", "%s__%s__N%04d.json" % (case, ID_ARM, int(N)))


def normalize_new_counters(old, new):
    """(new row with counter keys that do not exist in the old row dropped when they are 0, the list of dropped keys);
    a NON-zero new key is kept (it then fails the comparison).  Applies to the run's counters and to every step's"""
    new = copy.deepcopy(new)
    dropped = set()

    def fix(o_, n_):
        if not isinstance(o_, dict) or not isinstance(n_, dict):
            return n_
        for k in [k for k in n_ if k not in o_]:
            if n_[k] == 0:
                dropped.add(k)
                del n_[k]
        return n_
    new["counters"] = fix(old.get("counters"), new.get("counters"))
    so, sn = old.get("steps_detail") or [], new.get("steps_detail") or []
    for x, y in zip(so, sn):
        y["counters"] = fix(x.get("counters"), y.get("counters"))
    return new, sorted(dropped)


def judge(old, new):
    """(verdict, record) of the identity rule: hfr.compare_rows (every count exact, errors within HFR_IDENTITY_RTOL) on
    the rerun row with its NEW zero-valued counter keys dropped (listed), AND the errors bit-equal, AND the effective
    switches equal to the stored row's options (an option the stored tree did not have yet is taken at its rhem3
    default = that tree's rule, listed)"""
    from integrators.scheme import rhem3 as R3
    new_n, dropped = normalize_new_counters(old, new)
    ok, rec = HR.compare_rows(old, new_n)
    so_ = old.get("scheme_options") or {}
    keys_ = [k for k in sorted(H.expected_options(H.ARMS[ID_ARM])) if k not in ("preset", "preset_override")]
    absent = [k for k in keys_ if k not in so_]
    sw_old = {k: (so_[k] if k in so_ else R3.OPTIONS[k]) for k in keys_}
    sw_new = {k: (new.get("scheme_options") or {}).get(k) for k in keys_}
    opts_eq = sw_old == sw_new
    rec.update(new_zero_counter_keys_dropped=dropped,
               options_compared=dict(stored=sw_old, rerun=sw_new, equal=opts_eq,
                                     absent_in_stored_row_taken_at_default=absent))
    return ("PASS" if (ok and rec.get("errors_bit_equal") and opts_eq) else "FAIL"), rec


def identity(a):
    import nnj  # noqa: F401  FIRST: nnj asserts jax is not imported yet (the 27859760 stage-0 lesson)
    N = int(a.N)
    if a.expect_sha != NET_SHA_B:
        raise Refused("identity: arm (b)'s net is %s (got %r)" % (NET_SHA_B[:8], (a.expect_sha or "")[:8]))
    fp = identity_path(a.out, a.case, N)
    if os.path.exists(fp) and C.load(fp).get("verdict") in ("PASS", "FAIL"):
        r = C.load(fp)
        if r.get("code_commit") != H.code_commit():      # review 4 Nov: a verdict proves only the tree that made it
            raise Refused("identity %s N %d: the stored verdict is of commit %s, this tree is %s (new OUT needed)" % (
                a.case, N, r.get("code_commit"), H.code_commit()))
        say("identity %s N %d: done (%s)" % (a.case, N, r["verdict"]))
        return 0 if r["verdict"] == "PASS" else 3
    stored_p = H.run_path(a.prev_out, PREV_AID, a.case, N)
    if not os.path.exists(stored_p):
        raise Refused("identity: no stored row %s" % stored_p)
    oid = os.path.join(a.out, "identity_out")
    src, dst = H.ref_json(a.out, a.case), H.ref_json(oid, a.case)
    if not os.path.exists(src):
        raise Refused("identity: no imported reference record %s (run the import first)" % src)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp_ = dst + ".tmp.%d" % os.getpid()
        shutil.copyfile(src, tmp_)
        os.replace(tmp_, dst)
    if B.sha(dst) != B.sha(src):
        raise Refused("identity: %s differs from %s" % (dst, src))
    ns = argparse.Namespace(out=oid, work=a.work, case=a.case, arm=ID_ARM, net=a.net, expect_sha=a.expect_sha,
                            Ns=str(N), window=None, grid_every=None, toy_base=None, nmax=None)
    rc = H.arms(ns)
    newp = H.run_path(oid, H.arm_id(ID_ARM, a.expect_sha), a.case, N)
    if not os.path.exists(newp):
        H.wjson(fp, dict(case=a.case, arm=ID_ARM, N=N, verdict="ERROR", rc=rc, note="the rerun wrote no row"))
        return 1
    old, new = C.load(stored_p), C.load(newp)
    verdict, rec = judge(old, new)
    rec.update(case=a.case, arm=ID_ARM, arm_options=H.ARMS[ID_ARM]["opts"], N=N, stored=stored_p,
               stored_sha256=B.sha(stored_p), stored_job=PREV_JOB, stored_arm_id=PREV_AID, rerun=newp,
               rerun_sha256=B.sha(newp), rule_preset_record=new.get("rule_preset"), verdict=verdict,
               code_commit=H.code_commit(),
               job=os.environ.get("SLURM_JOB_ID"), utc=C.utc(),
               rule="g10 minus switch 7 and the e_ref bug fix, one rung, rerun with this tree vs job %s's arm-4 row: "
                    "every count exact (new counter keys allowed only at 0, listed), errors BIT-equal (rel l2 at T "
                    "and on the grid, scheme norm at T), the effective switches equal" % PREV_JOB)
    H.wjson(fp, rec)
    say("identity %s N %d: %s (errors bit-equal %s, worst rel diff %.3g; %d differing field(s); options equal %s; new "
        "zero counters %s)" % (a.case, N, verdict, rec["errors_bit_equal"], rec["worst_rel_error_diff"],
                                len(rec["diffs"]), rec["options_compared"]["equal"], rec["new_zero_counter_keys_dropped"]))
    return 0 if verdict == "PASS" else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("import", "identity"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--prev-out", default=None)
    ap.add_argument("--old-out", default=None)
    ap.add_argument("--bn-out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--N", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    a = ap.parse_args(argv)
    try:
        if not a.out:
            raise Refused("--out is required")
        if a.cmd == "identity" and not (a.prev_out and a.work and a.case and a.N and a.net):
            raise Refused("identity needs --prev-out --work --case --N --net --expect-sha")
        return {"import": do_import, "identity": identity}[a.cmd](a)
    except (Refused, B.Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
