"""hfr.py -- full runs again: finite-difference J.f + relative piece stop in the halves fallback (spec
experiments/S5_3d/spec/HALVES_FD_RELSTOP_spec.md v1; decisions in ../LOG.md).  Base: job 27728303 (hfa3d, commit d65444c6).

Thin driver over ../../halves_fullT_vs_ark3/code/hfa.py (every number path reused: hfa.arms = nnj.run_arm inside
s5_run.cell, rhem3 halves fallback; the new arm only adds the rhem3 options jf 'fd' / piece_stop 'relative').  Stages:
  reuse       copy (byte-identical) job 27728303's stored rows into OUT: the reference records, both arms' run / ladder /
              match rows, every stored ARK3 run; MANIFEST.json = source path + sha256 of each (nothing recomputed)
  identity    rerun ONE rung per case of a reused arm with THIS tree (same options) into OUT/identity_out/ and compare it
              with the stored row: every counter and ledger count equal, errors at T and on the grid equal (relative
              difference <= IDENTITY_RTOL; bit-equality recorded beside); exit 3 on a mismatch
  unreuse     (only after a failed identity check) move a reused arm's rows of a case aside (reuse_failed/), so hfa arms
              reruns that arm in full
  ark3stored  the new arm(s) against the STORED ARK3 runs only (no ARK3 run is ever started): the exact pair N*, N* - 1
              only when both are stored and bracket the error, else 'no stored ARK3 run brackets this error' + the
              nearest stored runs on each side (no interpolation)
    python -B hfr.py plan                                                                  (no jax)
    python -B hfr.py reuse      --old-out OLD --out OUT                                    (no jax)
    <jax python> -B hfr.py identity --out OUT --work WORK --case C --arm A [--net D --expect-sha S]
    python -B hfr.py unreuse    --out OUT --case C --arm-id AID                            (no jax)
    python -B hfr.py ark3stored --out OUT --case C                                         (no jax)
HALVES_FLOORFIX stages (the floor-fix job hff.slurm, 3 Nov; arms hfa.FF_OPTS, rows under a NEW out folder):
  refcopy     copy (byte-identical) the two reference records of job 27818706 (PREV) into OUT, sha256 manifest
  idprev      rerun ONE stored rung of arm 4 (nn2_halves_all, net 14ac168d) with THIS tree into OUT/identity_out and
              compare it with job 27818706's row (counts exact, errors within IDENTITY_RTOL): the new options' defaults
              are bit-identical (exit 3 on a mismatch; the job goes on, the verdict is recorded)
  ffreport    the order table of every floor-fix arm: per (arm, window, case) the rungs, errors (rel l2 + scheme norm),
              observed p between adjacent rungs, and the floor terms of each row (fallbacks, leaves, stop-error sums,
              start errors, halvings, effective floor knobs); md + json under OUT
    python -B hfr.py refcopy  --prev-out PREV --out OUT                                    (no jax)
    <jax python> -B hfr.py idprev --prev-out PREV --out OUT --work WORK --case C --N n --net D --expect-sha S
    python -B hfr.py ffreport --out OUT                                                    (no jax)
Exit 0 ok; 1 failed; 2 refused; 3 identity mismatch."""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
HFA_CODE = os.path.join(S5, "halves_fullT_vs_ark3", "code")
if HFA_CODE not in sys.path:
    sys.path.insert(0, HFA_CODE)
import hfa as H  # noqa: E402  (a3c -> c3d -> s5_run before any jax)

C = H.C
CAMP = H.CAMPAIGN
BASE_JOB = "27728303"
BASE_COMMIT = "d65444c64e4df18f2af81641d6e33cae1baa8840"
NET_SHA_CURRENT = H.NET_SHA                                  # 66884ca4... (arm 1 and arm 3)
if os.environ.get("HFR_TEST_NET_SHA"):                      # laptop tests only (the toy net); refused inside Slurm
    if os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("HFR_TEST_NET_SHA is a laptop-test switch")
    NET_SHA_CURRENT = os.environ["HFR_TEST_NET_SHA"]
NET_SHA_RETRAINED_A = "14ac168d6be7aff91846c895eb0cbf0223c36160b65604dadafc138cb11c3170"   # n2rt_A_newdata (arm 4)
REUSED = {"nn2_halves__w%s" % NET_SHA_CURRENT[:8]: "nn2_halves", "plain_halves": "plain_halves"}
SCHEDULED_ARM = "nn2_halves_all"                           # the only arm the job runs (with both nets): arms 3 and 4
NEW_ARMS = ("nn2_halves_all", "nn2_halves_fd", "nn2_halves_rel", "nn2_halves_q", "nn2_halves_inx", "nn2_halves_skip",
            "nn2_halves_warm")
IDENTITY_N = {"KHr_64": 65, "TGVL_64": 33}               # dt/h 30.77 (KH) and 60.61 (TGV): the cheapest rungs of both arms
IDENTITY_RTOL = float(os.environ.get("HFR_IDENTITY_RTOL", "1e-10"))  # Sanaa 3 Nov: errors within relative 1e-10 (the
#                                                            actual relative difference of every error recorded, bit-
#                                                            equality beside); settable by the job (hfr.slurm), recorded
#                                                            in every identity record; counts: ALWAYS exact
EXPECT_ARK3 = {"KHr_64": 66, "TGVL_64": 50}                 # job 27728303: 116 stored ARK3 runs (review D2)
CASES = list(H.LADDER_N)
if os.environ.get("HFR_TEST_CASES"):                        # laptop tests only (16^3 wiring case); refused inside Slurm
    if os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("HFR_TEST_CASES is a laptop-test switch")
    CASES = os.environ["HFR_TEST_CASES"].split(",")
    IDENTITY_N = {c: int(n) for c, n in (x.split(":") for x in os.environ["HFR_TEST_IDENTITY_N"].split(","))}


class Refused(Exception):
    pass


def say(msg):
    print("[hfr %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sha(p):
    return H.sha256_file(p)


def jroot(out):
    return os.path.join(out, "json", CAMP)


def manifest_path(out):
    return os.path.join(jroot(out), "reuse", "MANIFEST.json")


# ------------------------------------------------------------------------------------------------ reuse
def reuse_list(old):
    """(relative path under json/CAMP/, source path) of every stored row to reuse"""
    r = jroot(old)
    L = []
    for c in CASES:
        L.append("reference/%s.json" % c)
        L += ["ark3/%s/%s" % (c, os.path.basename(p)) for p in sorted(glob.glob(os.path.join(r, "ark3", c, "N*.json")))
              if os.path.basename(p)[1:-5].isdigit()]
    for aid in sorted(REUSED):
        for sub in ("runs", "match"):
            L += ["%s/%s/%s" % (sub, aid, os.path.basename(p)) for p in sorted(glob.glob(os.path.join(r, sub, aid, "*.json")))
                  if os.path.basename(p).split("_N")[-1][:-5].isdigit()]
        L += ["ladders/%s/%s.json" % (aid, c) for c in CASES]
    return [(rel, os.path.join(r, rel)) for rel in L]


def reuse(a):
    if not (a.old_out and a.out):
        raise Refused("--old-out and --out are required")
    if os.path.realpath(a.old_out) == os.path.realpath(a.out):
        raise Refused("--out must differ from --old-out (the stored rows are read-only)")
    mp = manifest_path(a.out)
    items, n_new, aside = [], 0, []
    for rel, src in reuse_list(a.old_out):
        if not os.path.isfile(src):
            raise Refused("stored row missing: %s" % src)
        dst = os.path.join(jroot(a.out), rel)
        sub = rel.split("/")
        if sub[0] in ("runs", "match", "ladders") and len(sub) == 3:     # set aside after a FAILED identity check: the
            cs_ = sub[2][:-5] if sub[0] == "ladders" else sub[2].rsplit("_N", 1)[0]   # arm is rerun; never copied back
            idp = identity_path(a.out, cs_, sub[1])
            if os.path.exists(idp) and C.load(idp).get("verdict") == "FAIL":
                aside.append(rel)
                continue
        hs = sha(src)
        if os.path.exists(dst):
            if sha(dst) != hs:
                raise Refused("%s exists with other bytes than %s" % (dst, src))
        else:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".tmp.%d" % os.getpid()
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            n_new += 1
        items.append(dict(rel=rel, source=src, sha256=hs))
    count = {}
    for it in items:
        k = it["rel"].split("/")[0] + ("/" + it["rel"].split("/")[1] if it["rel"].startswith(("runs", "match")) else "")
        count[k] = count.get(k, 0) + 1
    # every run the stored ladders list was run is reused (job 27728303: 15 per arm, KH 8 + TGV 7) and both references
    rels = {it["rel"] for it in items}
    for aid in REUSED:
        for c in CASES:
            if os.path.exists(identity_path(a.out, c, aid)) and C.load(identity_path(a.out, c, aid)).get("verdict") == "FAIL":
                continue
            lad = C.load(os.path.join(jroot(a.out), "ladders", aid, "%s.json" % c))
            miss = [N for N in lad["run"] if "runs/%s/%s_N%04d.json" % (aid, c, int(N)) not in rels]
            if miss or not lad.get("complete"):
                raise Refused("arm %s %s: ladder complete %s, stored runs missing for N %s" % (aid, c, lad.get("complete"),
                                                                                              miss))
        if not aside and not os.environ.get("HFR_TEST_CASES") and count.get("runs/" + aid, 0) != sum(
                len(v) for v in H.LADDER_N.values()):
            raise Refused("arm %s: %d stored runs, not %d" % (aid, count.get("runs/" + aid, 0),
                                                              sum(len(v) for v in H.LADDER_N.values())))
    for c in CASES:
        r = C.load(os.path.join(jroot(a.out), "reference", "%s.json" % c))
        if not r.get("complete"):
            raise Refused("reference record %s is not complete" % c)
        ark = [it for it in items if it["rel"].startswith("ark3/%s/" % c)]
        if not os.environ.get("HFR_TEST_CASES") and len(ark) != EXPECT_ARK3.get(c):
            raise Refused("%s: %d stored ARK3 runs, not %s (job %s)" % (c, len(ark), EXPECT_ARK3.get(c), BASE_JOB))
        for it in ark:                                   # a completed run has a finite error; a broken one is flagged
            r_ = C.load(it["source"])
            if r_.get("completed") and not H.fin(r_.get("err_T_rel_l2")):
                raise Refused("%s: a completed ARK3 run without a finite error" % it["source"])
            if not r_.get("completed") and not r_.get("broke_reason") and not str(r_.get("status", "")).startswith(
                    ("broke", "failed")):
                raise Refused("%s: an ARK3 run neither completed nor marked broken" % it["source"])
    if os.path.exists(mp):                               # requeue: the items of an earlier reuse stay listed
        old = {it["rel"]: it for it in C.load(mp).get("items") or []}
        for it in items:
            if it["rel"] in old and old[it["rel"]]["sha256"] != it["sha256"]:
                raise Refused("reuse: %s changed at the source since the first reuse" % it["rel"])
    H.wjson(mp, dict(base_job=BASE_JOB, base_commit=BASE_COMMIT, old_out=a.old_out, n_items=len(items), counts=count,
                     items=items, set_aside_after_failed_identity=aside, rule="byte-identical copies of the stored rows (spec 1.1/1.2 reuse; 1.4 ARK3 not rerun)",
                     code_commit=H.code_commit(), job=os.environ.get("SLURM_JOB_ID"), utc=C.utc()))
    say("reuse: %d stored rows (%d copied now) from %s: %s" % (len(items), n_new, a.old_out, count))
    return 0


def load_manifest(out):
    mp = manifest_path(out)
    if not os.path.exists(mp):
        raise Refused("no reuse manifest %s (run the reuse stage first)" % mp)
    return C.load(mp)


# ------------------------------------------------------------------------------------------------ identity
COUNT_KEYS = ("counters", "ledger", "ledger_by_comp")
SCALAR_EQ = ("Nt", "nsubfb", "n_three_step", "completed", "status", "halvings", "lands_on_T", "finite_end")
ERR_KEYS = ("err_T_rel_l2", "err_T_scheme_norm")


def identity_path(out, case, aid):
    return os.path.join(jroot(out), "identity", "%s__%s.json" % (case, aid))


def compare_rows(old, new):
    """(ok, record): every count equal; errors at T and on the grid within IDENTITY_RTOL (bit-equality recorded)"""
    diffs, bit = [], True
    for k in COUNT_KEYS:
        if (old.get(k) or {}) != (new.get(k) or {}):
            a_, b_ = old.get(k) or {}, new.get(k) or {}
            diffs.append(dict(field=k, differing_keys=sorted(x for x in set(a_) | set(b_) if a_.get(x) != b_.get(x))[:40]))
    for k in SCALAR_EQ:
        if old.get(k) != new.get(k):
            diffs.append(dict(field=k, stored=old.get(k), rerun=new.get(k)))
    so, sn = old.get("steps_detail") or [], new.get("steps_detail") or []
    if len(so) != len(sn):
        diffs.append(dict(field="steps_detail length", stored=len(so), rerun=len(sn)))
    else:
        for i, (x, y) in enumerate(zip(so, sn)):
            px = [(p.get("t0"), p.get("h"), p.get("ok"), p.get("npass")) for p in x.get("pieces") or []]
            py = [(p.get("t0"), p.get("h"), p.get("ok"), p.get("npass")) for p in y.get("pieces") or []]
            if x.get("counters") != y.get("counters") or x.get("fell_back") != y.get("fell_back") or px != py:
                diffs.append(dict(field="step %d (counters / fell_back / pieces)" % i))
                break
    errs, rdiff = {}, {}
    for k in ERR_KEYS:
        errs[k] = (old.get(k), new.get(k))
    for c in sorted(set(old.get("errors_rel_l2") or {}) | set(new.get("errors_rel_l2") or {})):
        errs["errors_rel_l2[%s]" % c] = ((old.get("errors_rel_l2") or {}).get(c), (new.get("errors_rel_l2") or {}).get(c))
    worst = 0.0
    for k, (x, y) in errs.items():
        if x is None or y is None or not (H.fin(x) and H.fin(y)):
            if x != y:
                diffs.append(dict(field=k, stored=x, rerun=y))
                bit = False
            continue
        if x != y:
            bit = False
        r = abs(float(y) - float(x)) / max(abs(float(x)), 1e-300)
        rdiff[k] = r
        worst = max(worst, r)
        if r > IDENTITY_RTOL:
            diffs.append(dict(field=k, stored=x, rerun=y, rel_diff=r))
    return not diffs, dict(diffs=diffs, errors=errs, rel_diff=rdiff, rel_diff_err_T_rel_l2=rdiff.get("err_T_rel_l2"),
                           worst_rel_error_diff=worst, errors_bit_equal=bit,
                           rtol=IDENTITY_RTOL, counts_rule="exact equality of counters, ledger, ledger_by_comp, "
                           "scalars %s, per-step counters / fell_back / pieces" % (SCALAR_EQ,))


def identity(a):
    if a.arm not in REUSED.values():
        raise Refused("identity: arm %s is not a reused arm (%s)" % (a.arm, sorted(set(REUSED.values()))))
    load_manifest(a.out)
    N = int(IDENTITY_N[a.case])
    sha_ = a.expect_sha or ""
    if H.ARMS[a.arm]["net"] and sha_ != NET_SHA_CURRENT:
        raise Refused("identity of %s needs the ruled weights %s (got %r)" % (a.arm, NET_SHA_CURRENT[:8], sha_[:8]))
    aid = H.arm_id(a.arm, sha_)
    fp = identity_path(a.out, a.case, aid)
    if os.path.exists(fp) and C.load(fp).get("verdict") in ("PASS", "FAIL"):
        r = C.load(fp)
        say("identity %s %s: done (%s)" % (a.case, aid, r["verdict"]))
        return 0 if r["verdict"] == "PASS" else 3
    stored_p = H.run_path(a.out, aid, a.case, N)
    if not os.path.exists(stored_p):
        raise Refused("identity: no stored row %s" % stored_p)
    oid = os.path.join(a.out, "identity_out")
    src = H.ref_json(a.out, a.case)
    dst = H.ref_json(oid, a.case)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp_ = dst + ".tmp.%d" % os.getpid()
        shutil.copyfile(src, tmp_)
        os.replace(tmp_, dst)
    if sha(dst) != sha(src):
        raise Refused("identity: %s differs from %s" % (dst, src))
    ns = argparse.Namespace(out=oid, work=a.work, case=a.case, arm=a.arm, net=a.net, expect_sha=a.expect_sha,
                            Ns=str(N), window=a.window, grid_every=a.grid_every, toy_base=None, nmax=None)
    rc = H.arms(ns)
    newp = H.run_path(oid, aid, a.case, N)
    if not os.path.exists(newp):
        H.wjson(fp, dict(case=a.case, arm_id=aid, N=N, verdict="ERROR", rc=rc, note="the rerun wrote no row"))
        return 1
    ok, rec = compare_rows(C.load(stored_p), C.load(newp))
    rec.update(case=a.case, arm_id=aid, N=N, stored=stored_p, stored_sha256=sha(stored_p), rerun=newp,
               rerun_sha256=sha(newp), verdict="PASS" if ok else "FAIL", code_commit=H.code_commit(),
               job=os.environ.get("SLURM_JOB_ID"), utc=C.utc(),
               rule="rerun of one rung with this tree vs the stored 27728303 row (spec 1.1/1.2)")
    H.wjson(fp, rec)
    say("identity %s %s N %d: %s (errors bit-equal %s, worst rel diff %.3g; %d differing field(s))" % (
        a.case, aid, N, rec["verdict"], rec["errors_bit_equal"], rec["worst_rel_error_diff"], len(rec["diffs"])))
    return 0 if ok else 3


def unreuse(a):
    """after a FAILED identity check only: move the reused rows of (case, arm) aside, so hfa arms reruns that arm"""
    fp = identity_path(a.out, a.case, a.arm_id)
    if not os.path.exists(fp) or C.load(fp).get("verdict") != "FAIL":
        raise Refused("unreuse %s %s: only after a FAILED identity check (%s)" % (a.case, a.arm_id, fp))
    flag = os.path.join(jroot(a.out), "reuse_failed", "%s__%s.done.json" % (a.case, a.arm_id))
    if os.path.exists(flag):                             # requeue: already set aside (the rerun rows are never touched)
        say("unreuse %s %s: already done (%s)" % (a.case, a.arm_id, flag))
        return 0
    man = {it["rel"]: it["sha256"] for it in load_manifest(a.out)["items"]}
    moved = []
    cands = [os.path.join(jroot(a.out), sub, a.arm_id, "%s_N*.json" % a.case) for sub in ("runs", "match")]
    paths = sorted(p for g_ in cands for p in glob.glob(g_)) + [H.ladder_path(a.out, a.arm_id, a.case)]
    for p in paths:
        if not os.path.exists(p):
            continue
        rel = os.path.relpath(p, jroot(a.out)).replace("\\", "/")
        if man.get(rel) != sha(p):                       # only the reused (stored) bytes are moved
            raise Refused("unreuse: %s is not a reused stored row" % p)
        d = os.path.join(jroot(a.out), "reuse_failed", rel)
        if os.path.exists(d):
            raise Refused("unreuse: %s exists (never overwritten)" % d)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        os.replace(p, d)
        moved.append(d)
    H.wjson(flag, dict(case=a.case, arm_id=a.arm_id, moved=moved, utc=C.utc()))
    say("unreuse %s %s: %d rows moved to reuse_failed/ (the arm is rerun in full)" % (a.case, a.arm_id, len(moved)))
    return 0


# ------------------------------------------------------------------------------------------------ ARK3: stored runs only
def stored_ark3(out, case):
    """the stored ARK3 runs of a case {N: (err rel l2 or None, completed, row)}, every file checked against the reuse
    manifest (refused when a file is not a reused stored run: no ARK3 run of this job exists)"""
    man = load_manifest(out)
    want = {it["rel"]: it["sha256"] for it in man["items"] if it["rel"].startswith("ark3/%s/" % case)}
    got = {}
    for p in sorted(glob.glob(os.path.join(jroot(out), "ark3", case, "*.json"))):
        rel = "ark3/%s/%s" % (case, os.path.basename(p))
        if rel not in want:
            raise Refused("%s is not a stored 27728303 ARK3 run (this job never runs ARK3)" % p)
        if sha(p) != want[rel]:
            raise Refused("%s changed since the reuse stage" % p)
        r = C.load(p)
        got[int(r["N"])] = (float(r["err_T_rel_l2"]) if r.get("completed") and H.fin(r.get("err_T_rel_l2")) else None,
                            bool(r.get("completed")), r)
    if set("ark3/%s/%s" % (case, os.path.basename(p)) for p in glob.glob(os.path.join(jroot(out), "ark3", case,
                                                                                         "*.json"))) != set(want):
        raise Refused("%s: stored ARK3 files missing" % case)
    return got


def match_stored(runs, e):
    """runs {N: (err, completed, row)}; e = the arm's error.  Exact pair only when N* meets (completed, err <= e) and
    N* - 1 is STORED and misses (err > e, or broke); N* = the smallest stored N with that property.  Else the nearest
    stored runs: the smallest-N stored run that meets and the largest-N stored run below it that misses."""
    def meets(N):
        v = runs[N]
        return v[1] and v[0] is not None and v[0] <= e
    Ns = sorted(runs)
    pair = [N for N in Ns if meets(N) and (N - 1) in runs and not meets(N - 1)]
    out = dict(e_target=e, n_stored=len(Ns), stored_N_range=[Ns[0], Ns[-1]] if Ns else None)
    meet_N = [N for N in Ns if meets(N)]
    nm = []
    if pair:
        Ns_ = pair[0]
        nm = [N for N in Ns if (N > Ns_ and not meets(N)) or (N < Ns_ - 1 and meets(N))]
        out.update(N_star=Ns_, err_N_star=runs[Ns_][0], N_star_minus_1=Ns_ - 1, err_N_star_minus_1=runs[Ns_ - 1][0],
                   broke_N_star_minus_1=not runs[Ns_ - 1][1], exact=True,
                   verdict="exact (stored runs): N* = %d meets (err %.4g <= %.4g), N* - 1 = %d %s" % (
                       Ns_, runs[Ns_][0], e, Ns_ - 1, ("breaks" if not runs[Ns_ - 1][1] else "misses (err %.4g)" %
                                                       runs[Ns_ - 1][0])))
    else:
        lo_meet = min(meet_N) if meet_N else None
        miss_below = [N for N in Ns if not meets(N) and (lo_meet is None or N < lo_meet)]
        hi_miss = max(miss_below) if miss_below else None
        out.update(N_star=None, exact=False,
                   nearest_meet=dict(N=lo_meet, err=runs[lo_meet][0]) if lo_meet else None,
                   nearest_miss=dict(N=hi_miss, err=runs[hi_miss][0], completed=runs[hi_miss][1]) if hi_miss else None,
                   verdict="no stored ARK3 run brackets this error")
        if lo_meet:
            nm = [N for N in Ns if N > lo_meet and not meets(N)]
    out["non_monotone"] = bool(nm)
    out["non_monotone_N"] = nm
    return out


def match_stored_path(out, aid, case, N):
    return os.path.join(jroot(out), "match_stored", aid, "%s_N%04d.json" % (case, int(N)))


def ark3stored(a):
    runs = stored_ark3(a.out, a.case)
    if not runs:
        raise Refused("%s: no stored ARK3 runs" % a.case)
    n = 0
    for p in sorted(glob.glob(os.path.join(jroot(a.out), "runs", "*", "%s_N*.json" % a.case))):
        if p.endswith((".error.json", ".attempts.json")):
            continue
        r = C.load(p)
        if not r.get("completed") or os.path.exists(H.match_path(a.out, r["arm_id"], a.case, r["N"])):
            continue                                     # a reused row keeps its stored exact match (match/)
        if not H.fin(r.get("err_T_rel_l2")):             # never a match on a non-finite error: flagged, skipped
            H.wjson(match_stored_path(a.out, r["arm_id"], a.case, r["N"]), dict(
                case=a.case, arm_id=r["arm_id"], N_arm=int(r["N"]), e_arm_rel_l2=r.get("err_T_rel_l2"), exact=False,
                verdict="no match: the arm's error at T is not finite", flag="nonfinite_error", utc=C.utc()))
            say("%s %s N %s: non-finite error at T -- flagged, no match" % (a.case, r["arm_id"], r["N"]))
            continue
        m = match_stored(runs, float(r["err_T_rel_l2"]))
        ae = runs.get(int(r["N"]))
        m.update(case=a.case, arm_id=r["arm_id"], N_arm=int(r["N"]), e_arm_rel_l2=r["err_T_rel_l2"],
                 e_arm_scheme_norm=r.get("err_T_scheme_norm"),
                 ark3_equal_dt=(dict(N=int(r["N"]), completed=ae[1], err=ae[0]) if ae else None),
                 rule="stored 27728303 ARK3 runs only, no interpolation, no new ARK3 run (spec 1.4)", utc=C.utc())
        H.wjson(match_stored_path(a.out, r["arm_id"], a.case, r["N"]), m)
        n += 1
        say("%s %s N %d (e %.4g): %s" % (a.case, r["arm_id"], r["N"], r["err_T_rel_l2"], m["verdict"]))
    say("ark3stored %s: %d new-arm rows matched against %d stored ARK3 runs" % (a.case, n, len(runs)))
    return 0


# ------------------------------------------------------------------------------------------------ HALVES_FLOORFIX
PREV_JOB = "27818706"
FF_ARMS = ("ff_B", "ff_C", "ff_A1", "ff_A2", "ff_A3", "ff_D")


def refcopy(a):
    if not (a.prev_out and a.out):
        raise Refused("--prev-out and --out are required")
    if os.path.realpath(a.prev_out) == os.path.realpath(a.out):
        raise Refused("--out must differ from --prev-out")
    items = []
    for c in CASES:
        rel = "reference/%s.json" % c
        src, dst = os.path.join(jroot(a.prev_out), rel), os.path.join(jroot(a.out), rel)
        if not os.path.isfile(src):
            raise Refused("no reference record %s" % src)
        if not C.load(src).get("complete"):
            raise Refused("reference record %s is not complete" % src)
        hs = sha(src)
        if os.path.exists(dst):
            if sha(dst) != hs:
                raise Refused("%s exists with other bytes than %s" % (dst, src))
        else:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".tmp.%d" % os.getpid()
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        items.append(dict(rel=rel, source=src, sha256=hs))
    H.wjson(os.path.join(jroot(a.out), "reuse", "REFCOPY.json"), dict(prev_job=PREV_JOB, prev_out=a.prev_out, items=items,
                                                                      rule="byte-identical copies of the reference records",
                                                                      code_commit=H.code_commit(), utc=C.utc()))
    say("refcopy: %d reference records from %s" % (len(items), a.prev_out))
    return 0


def idprev(a):
    """one stored arm-4 rung of job 27818706 rerun with this tree (all new options at their defaults)"""
    N = int(a.N)
    if a.expect_sha != NET_SHA_RETRAINED_A:
        raise Refused("idprev: arm 4's net is %s (got %r)" % (NET_SHA_RETRAINED_A[:8], (a.expect_sha or "")[:8]))
    aid = H.arm_id(SCHEDULED_ARM, a.expect_sha)
    fp = os.path.join(jroot(a.out), "identity", "%s__%s__N%04d.json" % (a.case, aid, N))
    if os.path.exists(fp) and C.load(fp).get("verdict") in ("PASS", "FAIL"):
        r = C.load(fp)
        say("idprev %s %s N %d: done (%s)" % (a.case, aid, N, r["verdict"]))
        return 0 if r["verdict"] == "PASS" else 3
    stored_p = H.run_path(a.prev_out, aid, a.case, N)
    if not os.path.exists(stored_p):
        raise Refused("idprev: no stored row %s" % stored_p)
    oid = os.path.join(a.out, "identity_out")
    src, dst = H.ref_json(a.out, a.case), H.ref_json(oid, a.case)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp_ = dst + ".tmp.%d" % os.getpid()
        shutil.copyfile(src, tmp_)
        os.replace(tmp_, dst)
    if sha(dst) != sha(src):
        raise Refused("idprev: %s differs from %s" % (dst, src))
    ns = argparse.Namespace(out=oid, work=a.work, case=a.case, arm=SCHEDULED_ARM, net=a.net, expect_sha=a.expect_sha,
                            Ns=str(N), window=None, grid_every=None, toy_base=None, nmax=None)
    rc = H.arms(ns)
    newp = H.run_path(oid, aid, a.case, N)
    if not os.path.exists(newp):
        H.wjson(fp, dict(case=a.case, arm_id=aid, N=N, verdict="ERROR", rc=rc, note="the rerun wrote no row"))
        return 1
    ok, rec = compare_rows(C.load(stored_p), C.load(newp))
    rec.update(case=a.case, arm_id=aid, N=N, stored=stored_p, stored_sha256=sha(stored_p), rerun=newp,
               rerun_sha256=sha(newp), verdict="PASS" if ok else "FAIL", code_commit=H.code_commit(),
               job=os.environ.get("SLURM_JOB_ID"), utc=C.utc(),
               rule="rerun of one arm-4 rung with this tree (every new option at its default) vs the stored %s row"
                    % PREV_JOB)
    H.wjson(fp, rec)
    say("idprev %s %s N %d: %s (errors bit-equal %s, worst rel diff %.3g; %d differing field(s))" % (
        a.case, aid, N, rec["verdict"], rec["errors_bit_equal"], rec["worst_rel_error_diff"], len(rec["diffs"])))
    return 0 if ok else 3


def _p(e1, e2, d1, d2):
    try:
        if e1 and e2 and e1 > 0 and e2 > 0 and d1 != d2:
            return math.log(e2 / e1) / math.log(d2 / d1)
    except (TypeError, ValueError):
        pass
    return None


def _g(x, f="%.3g"):
    return "-" if x is None else (f % x if isinstance(x, float) else str(x))


def ffreport(a):
    """the floor-fix order table: no jax, rows only"""
    root = os.path.join(jroot(a.out), "runs")
    groups = {}
    for d in sorted(glob.glob(os.path.join(root, "ff_*"))):
        aid = os.path.basename(d)
        for p in sorted(glob.glob(os.path.join(d, "*_N*.json"))):
            if p.endswith((".error.json", ".attempts.json")):
                continue
            r = C.load(p)
            groups.setdefault((aid, r.get("case")), []).append(r)
    out, md = [], ["# Floor-fix job: observed order and floor terms per arm (rows of %s)" % a.out, "",
                   "p = log(e_i / e_j) / log(dt_i / dt_j) between adjacent completed rungs (rel l2; scheme norm beside). "
                   "Floor terms per row: fallbacks / steps, accepted leaves (dt / h_RK3: count), sum h^5 of the leaves, "
                   "stop-error sums (start / pieces / formula, scheme norm), start-level errors (rel l2 at c = M, 2M, 3M "
                   "or the exact-history levels), start-ramp and fallback halvings, cap / e_ref counters, the effective "
                   "floor knobs.  Use rel l2 for KH verdicts (the KH scheme norm has its own ~2.5e-7 floor).", ""]
    for (aid, case), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: -int(r["N"]))              # smallest dt first
        md += ["## %s, %s (window %s h_RK3)" % (aid, case, rows[0].get("window_h_rk3") or rows[0].get("window")), "",
               "| N | dt/h | status | err rel l2 | p rel | err scheme | p scheme | fallbacks/steps | leaves | sum h^5 | "
               "stop sum start/pieces/formula | start err (rel l2) | halvings ramp/fb | cap blocked / e_ref capped |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        prev = None
        for r in rows:
            e, es, dt = r.get("err_T_rel_l2"), r.get("err_T_scheme_norm"), r.get("dt")
            ok = bool(r.get("completed"))
            pr = _p(prev["e"], e, prev["dt"], dt) if (prev and ok) else None
            ps = _p(prev["es"], es, prev["dt"], dt) if (prev and ok) else None
            ss = r.get("stop_error_sum") or {}
            se = r.get("start_errors") or {}
            sev = "/".join(_g(x.get("rel_l2")) for x in se.get("levels") or []) or "-"
            hc = r.get("halve_counts") or {}
            cc = r.get("piece_cap_counts") or {}
            lh = r.get("leaf_hist_dt_over_h") or {}
            md.append("| %s | %s | %s | %s | %s | %s | %s | %s/%s | %s | %s | %s/%s/%s | %s | %s/%s | %s/%s |" % (
                r["N"], _g(r.get("dt_over_h_rk3"), "%.4g"), "ok" if ok else ("BROKE: %s" % str(r.get("broke_reason"))[:60]),
                _g(e), _g(pr, "%.2f"), _g(es), _g(ps, "%.2f"), r.get("nsubfb"), r.get("Nt") or r.get("Nt_planned"),
                " ".join("%s:%s" % kv for kv in lh.items()) or "-", _g(r.get("leaf_sum_h5")),
                _g(ss.get("start")), _g(ss.get("pieces")), _g(ss.get("formula")), sev,
                hc.get("start_ramp", "-"), hc.get("fallback", "-"), cc.get("n_cap_blocked", "-"),
                cc.get("n_eref_capped", "-")))
            out.append(dict(arm_id=aid, case=case, N=r["N"], dt=dt, dt_over_h=r.get("dt_over_h_rk3"), completed=ok,
                            err_rel_l2=e, err_scheme=es, p_rel=pr, p_scheme=ps, nsubfb=r.get("nsubfb"),
                            leaves=lh, leaf_sum_h5=r.get("leaf_sum_h5"), stop_error_sum=ss, start_errors=se,
                            halve_counts=hc, cap_counts=cc, floor_knobs=r.get("floor_knobs"),
                            broke_reason=r.get("broke_reason")))
            if ok:
                prev = dict(e=e, es=es, dt=dt)
        fk = rows[0].get("floor_knobs") or {}
        md += ["", "floor knobs: %s" % ", ".join("%s %s" % kv for kv in sorted(fk.items())), ""]
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    with open(os.path.join(a.out, "md", "FLOORFIX_ORDER.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    H.wjson(os.path.join(jroot(a.out), "floorfix_order.json"), dict(rows=out, utc=C.utc(), code_commit=H.code_commit()))
    say("ffreport: %d rows in %d (arm, case) groups -> md/FLOORFIX_ORDER.md" % (len(out), len(groups)))
    return 0


def plan(_a=None):
    for c in CASES:
        Ns = H.LADDER_N.get(c, [])
        print("%s: ladder N %s (dt/h %s); identity rung N %d" % (c, Ns, [round(H.WINDOW / N, 2) for N in Ns],
                                                                  IDENTITY_N[c]))
    for nm, sha_ in (("arm 3", NET_SHA_CURRENT), ("arm 4", NET_SHA_RETRAINED_A)):
        print("SCHEDULED %s: %s, net %s, rhem3 options %s" % (nm, SCHEDULED_ARM, sha_[:8], H.ARMS[SCHEDULED_ARM]["opts"]))
    print("reused from job %s: %s" % (BASE_JOB, sorted(REUSED)))
    print("options only (NOT scheduled, Sanaa 3 Nov): %s" % [a for a in NEW_ARMS if a != SCHEDULED_ARM])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("plan", "reuse", "identity", "unreuse", "ark3stored", "refcopy", "idprev",
                                    "ffreport"))
    ap.add_argument("--prev-out", default=None)
    ap.add_argument("--N", default=None)
    ap.add_argument("--old-out", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--arm-id", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--window", default=None, help=argparse.SUPPRESS)        # tests only
    ap.add_argument("--grid-every", default=None, help=argparse.SUPPRESS)    # tests only
    a = ap.parse_args(argv)
    try:
        if (a.window or a.grid_every) and os.environ.get("SLURM_JOB_ID"):
            raise Refused("test-only switches --window / --grid-every inside Slurm")
        if a.cmd == "plan":
            return plan(a)
        if a.cmd == "reuse":
            return reuse(a)
        if a.cmd == "refcopy":
            return refcopy(a)
        if a.cmd == "ffreport":
            if not a.out:
                raise Refused("--out is required")
            return ffreport(a)
        if not (a.out and a.case):
            raise Refused("--out and --case are required")
        if a.case not in CASES:
            raise Refused("case %s is not in the scope %s" % (a.case, CASES))
        if a.cmd == "identity":
            if not a.work:
                raise Refused("--work is required")
            return identity(a)
        if a.cmd == "unreuse":
            return unreuse(a)
        if a.cmd == "idprev":
            if not (a.work and a.prev_out and a.N and a.net):
                raise Refused("idprev needs --work, --prev-out, --N, --net, --expect-sha")
            return idprev(a)
        return ark3stored(a)
    except (Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
