"""fs.py -- the faster-scheme campaign, first job (spec experiments/S5_3d/spec/FASTER_SCHEME_CAMPAIGN_spec.md v1, 5 Nov;
PLAN.md and LOG.md in ../).  Thin driver: every run, price and search is hfa.py's (arms = nnj.run_arm inside s5_run.cell
on the rhem3 preset 'g10'; ARK3 = hfa.ark3, the exact integer search, cold and warm, both norms).  Adds:
  arms      the candidate arms, each g10 + ONE rhem3 switch (plain Picard and net 14ac168d), registered into hfa.ARMS:
            fs_rq (skip_qhat 'max'), fs_rs (piece_size 'rate'), fs_rqrs (both: DECLARED bundle), fs_eta (inexact_eta
            0.3), fs_pth (piece_theta 0.3); fs_audit = g10 plain itself + the audit (below)
  audit     record only, NEVER priced and never read by the numerics: the TRUE local error of every attempted full step
            (its last iterate when rejected), of the macro step's end state, and of every kept fallback piece, against
            the exact flow from that object's own start state (RK3 = the reference's step, integrators/baseline/rk3, equal
            sub-steps <= AUDIT_FRAC h_RK3); the estimate / stop quantities beside it
  import    byte-identical copies (never overwritten) of job 27911326's reference records, ARK3 runs (cold + warm), its
            g10 plain and g10 net 14ac168d rows (the controls) and their match records
  identity  a fresh row of this tree vs the imported job-27911326 row of the same (arm, case, N): every count exact,
            errors BIT-equal, the effective switches equal (audit keys dropped first; they are record only)
  probes    lever 2 (order ~ 2): the one-step order audit from exact reference states, the smoothness probe of
            f(u_ref(t)) and the face-velocity sign-change (kink) census; record only
    python -B fs.py import   --out OUT --g10-out RUN_G10                                              (no jax)
    <jax python> -B fs.py arms     --out OUT --work WORK --case C --arm A [--net D --expect-sha S] --rungs N,N
    <jax python> -B fs.py identity --out OUT --work WORK --case C --N n --arm A [--net D --expect-sha S]
    <jax python> -B fs.py probes   --out OUT --work WORK --case C
Exit 0 ok; 1 failed; 2 refused; 3 identity mismatch."""
import argparse
import copy
import glob
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
for _d in (os.path.join(S5, "halves_fullT_vs_ark3", "code"), os.path.join(S5, "halves_fd_relstop", "code"),
           os.path.join(S5, "beat_ark3_night", "code"), os.path.join(S5, "g10_fullrun", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import hfa as H  # noqa: E402  (a3c -> c3d -> s5_run before any jax)
import hfr as HR  # noqa: E402  (compare_rows: the identity rule of jobs 27818706 / 27843588 / 27911326)
import bn as B  # noqa: E402  (byte-identical copy rule, row completeness)
import g10 as G10  # noqa: E402  (normalize_new_counters)

C = H.C
CAMP = H.CAMPAIGN
CASES = ("KHr_64", "TGVL_64")
G10_JOB = "27911326"
NET_SHA_B = HR.NET_SHA_RETRAINED_A                           # 14ac168d...: the net of every net arm of this job
G10_CONTROLS = ("g10_plain", "g10_net__w14ac168d")           # the imported control rows (job 27911326)
AUDIT_FRAC = 0.5                                             # audit sub-steps <= 0.5 h_RK3
AUDIT_CHECK_FRAC = 0.25                                      # the audit's own check: h_RK3/4 on the first objects
AUDIT_CHECK_N = 2                                            # objects per run that get the check
AUDIT_KEYS = ("audit", "fs")                                # record-only keys this driver adds (dropped for identity)
FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E")
_AUD = {"on": False}

# ------------------------------------------------------------------------------------------------ the arms
G10_OPTS = {"preset": "g10"}
SWITCH = {"rq": ({"skip_qhat": "max"}, "retry the full step only when the predicted rate from every piece's LARGEST pass "
                                       "rate is < 0.5 (lever 3, retry rule)"),
          "rs": ({"piece_size": "rate"}, "fallback pieces sized from the measured rate: 2^d equal pieces, target rate "
                                         "0.6 (lever 3, piece sizing)"),
          "rqrs": ({"skip_qhat": "max", "piece_size": "rate"}, "BOTH lever-3 switches (DECLARED bundle; attributed by "
                                                              "the two single-switch arms)"),
          "eta": ({"inexact_eta": 0.3}, "inexact-solve factor 0.1 -> 0.3 (lever 4, cheaper solves)"),
          "pth": ({"piece_theta": 0.3}, "piece stop theta 0.1 -> 0.3 (lever 4, less over-converging)")}
AUDIT_ARMS = ("fs_audit_plain", "fs_rqrs_plain")


def register():
    """add this job's arms to hfa.ARMS (idempotent).  Every arm = g10 (preset) + its switch; plain arms have no net"""
    if "fs_audit_plain" in H.ARMS:
        return
    H.ARMS["fs_audit_plain"] = dict(net=False, substep_net="off", opts=dict(G10_OPTS), floorfix=True, continue_on_break=True,
                                    audit=True, words="g10 (locked) plain Picard + the true-local-error audit (record "
                                                      "only, unpriced)")
    for k, (o, w) in SWITCH.items():
        for var in ("plain", "net"):
            name = "fs_%s_%s" % (k, var)
            H.ARMS[name] = dict(net=(var == "net"), substep_net="on" if var == "net" else "off",
                                opts=dict(G10_OPTS, **o), floorfix=True, continue_on_break=True, audit=name in AUDIT_ARMS,
                                words="g10 %s + %s" % ("plain Picard" if var == "plain" else "+ NN2", w))


register()


class Refused(Exception):
    pass


def say(msg):
    print("[fs %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def jroot(out):
    return os.path.join(out, "json", CAMP)


def fin(x):
    return H.fin(x)


# ------------------------------------------------------------------------------------------------ import
def _complete_row(p):
    return B._complete_json(p)


def import_items(g10_out):
    """(rel, src, what) of everything this job imports from job 27911326's output"""
    items = []
    jr = jroot(g10_out)
    for c in CASES:
        src = os.path.join(jr, "reference", "%s.json" % c)
        if not os.path.isfile(src) or not C.load(src).get("complete"):
            raise Refused("no complete reference record %s" % src)
        items.append(("reference/%s.json" % c, src, "job %s reference record" % G10_JOB))
        for sub in (c, c + "__warm"):
            ps = sorted(p for p in glob.glob(os.path.join(jr, "ark3", sub, "N*.json"))
                        if os.path.basename(p)[1:-5].isdigit() and _complete_row(p))
            if len(ps) < 20:
                raise Refused("job %s: only %d ARK3 runs in ark3/%s" % (G10_JOB, len(ps), sub))
            items += [("ark3/%s/%s" % (sub, os.path.basename(p)), p, "job %s ARK3 run (%s)" % (
                G10_JOB, "warm" if sub.endswith("__warm") else "cold, as stored")) for p in ps]
    for aid in G10_CONTROLS:
        ps = sorted(p for p in glob.glob(os.path.join(jr, "runs", aid, "*_N*.json")) if _complete_row(p))
        if len(ps) != 15:
            raise Refused("job %s: %d rows of %s, expected 15" % (G10_JOB, len(ps), aid))
        items += [("runs/%s/%s" % (aid, os.path.basename(p)), p, "job %s control row" % G10_JOB) for p in ps]
        for f in ("match", "match_scheme", "match__warm", "match_scheme__warm"):
            ms = sorted(glob.glob(os.path.join(jr, f, aid, "*_N*.json")))
            if len(ms) != 15:
                raise Refused("job %s: %d %s records of %s, expected 15" % (G10_JOB, len(ms), f, aid))
            items += [("%s/%s/%s" % (f, aid, os.path.basename(p)), p, "job %s match record" % G10_JOB) for p in ms]
    return items


def import_check(a):
    """the dry run's check (no copy, no jax): every item of the import exists and passes the row checks"""
    if not a.g10_out:
        raise Refused("importcheck needs --g10-out")
    items = import_items(a.g10_out)
    n = {k: sum(1 for x in items if x[0].startswith(k)) for k in ("reference/", "ark3/", "runs/", "match")}
    say("importcheck: %d items %s from %s" % (len(items), n, a.g10_out))
    return 0


def do_import(a):
    if not a.out or not a.g10_out:
        raise Refused("import needs --out and --g10-out")
    if os.path.realpath(a.out) == os.path.realpath(a.g10_out):
        raise Refused("--out must differ from --g10-out")
    man_p = os.path.join(jroot(a.out), "import", "IMPORT.json")
    man = C.load(man_p) if os.path.exists(man_p) else {"items": []}
    have = {x["rel"]: x for x in man["items"]}
    items = import_items(a.g10_out)
    ref_sha = {c: B.sha(os.path.join(jroot(a.g10_out), "reference", "%s.json" % c)) for c in CASES}
    for rel, src, _w in items:                           # the ROW decides (window, variant, reference), not its folder
        if not rel.startswith(("ark3/", "runs/")):
            continue
        r_ = C.load(src)
        c_ = r_.get("case") or rel.split("/")[1].split("__")[0]
        if int(r_.get("window_h_rk3") or 2000) != 2000:
            raise Refused("%s: window_h_rk3 %s, not 2000" % (src, r_.get("window_h_rk3")))
        if rel.startswith("ark3/"):
            want = "warm" if rel.split("/")[1].endswith("__warm") else "cold"
            if (r_.get("ark3_variant") or "cold") != want:
                raise Refused("%s: ark3_variant %s, folder says %s" % (src, r_.get("ark3_variant"), want))
        rs_ = (r_.get("reference") or {}).get("record_sha256")
        if rs_ is not None and c_ in ref_sha and rs_ != ref_sha[c_]:
            raise Refused("%s: reference record sha %s differs from the imported reference" % (src, rs_[:12]))
    n_new = 0
    for rel, src, what in items:
        dst = os.path.join(jroot(a.out), rel)
        new, hs = B._copy(src, dst)                       # Refused when dst exists with other bytes
        if rel in have and have[rel]["sha256"] != hs:
            raise Refused("import: %s changed at the source since the first import" % rel)
        if rel not in have:
            man["items"].append(dict(rel=rel, source=src, sha256=hs, what=what))
            have[rel] = man["items"][-1]
        n_new += int(new)
    man.update(rule="byte-identical copies of job %s's output, never overwritten" % G10_JOB, utc=C.utc(),
               code_commit=H.code_commit(), job=os.environ.get("SLURM_JOB_ID"),
               counts={k: sum(1 for x in man["items"] if x["rel"].startswith(k)) for k in ("reference/", "ark3/",
                                                                                          "runs/", "match")})
    H.wjson(man_p, man)
    say("import: %d items in the manifest (%d new files this call): %s" % (len(man["items"]), n_new, man["counts"]))
    return 0


# ------------------------------------------------------------------------------------------------ the audit
def _rk3_flow(step, u0, h, h_rk3, frac):
    """the exact flow over h from u0: RK3 (the reference's step) in n equal sub-steps of size h / n <= frac h_RK3"""
    n = max(1, int(math.ceil(float(h) / (frac * float(h_rk3)) - 1e-9)))
    u = u0
    for _ in range(n):
        u = step(u, float(h) / n)
    return u, n


def _xp(u):
    """numpy for numpy arrays (laptop toys), jax.numpy otherwise"""
    import numpy as np
    if isinstance(u, np.ndarray):
        return np
    import jax.numpy as jnp
    return jnp


def err_rec(u, ur, rf, own=None):
    """the error of u against ur: rel l2 over every entry, the reference-scaled scheme norm rf.Norm(ur) (each field by
    its max in ur), the scheme's OWN norm (`own`: the run's fixed u0 weights, the norm of e_est / e_piece / the stop
    bound; review 5 Nov item 2), per field rel l2 (|e_i| / |ur_i|; fields = the leading axis when it has 5 entries)"""
    if u is None:
        return None
    xp = _xp(ur)
    e = u - ur
    nr = float(xp.linalg.norm(ur.ravel()))
    out = dict(rel_l2=(float(xp.linalg.norm(e.ravel())) / nr) if nr > 0 else None, scheme=float(rf.Norm(ur)(e)),
               own=(float(own(e)) if own is not None else None))
    if getattr(ur, "ndim", 0) >= 2 and ur.shape[0] == len(FIELDS):
        for i, f_ in enumerate(FIELDS):
            ni = float(xp.linalg.norm(ur[i].ravel()))
            out["rel_" + f_] = (float(xp.linalg.norm(e[i].ravel())) / ni) if ni > 0 else None
    if not all(fin(v) for v in (out["rel_l2"], out["scheme"])):
        out["nonfinite"] = True
    return out


class Audit:
    """installs the record-only audit on one rhem3 scheme of an hfa arm run (after hfa's _install_log).  Every audit
    body is guarded: an exception inside the audit is recorded as a string and NEVER reaches the scheme (review item 4:
    inside _piece_rec it would otherwise fail the piece and change the run)"""

    def __init__(self, sch, case, rf, jit="jax"):
        from integrators.baseline import rk3 as RK
        if jit == "jax":
            import jax
            jit = jax.jit
        self.sch, self.case, self.rf = sch, case, rf
        self.step_rk3 = RK.make_rk3(case.prob._f, jit=jit)      # the case's own f, uncounted (not the scheme's calls)
        self.own = getattr(case.prob, "norm", None)             # the raw problem's norm (uncounted, fixed u0 weights)
        self.n_checked = 0
        self.wall = 0.0
        self.n_obj = 0
        self.n_err = 0
        self.hist_fb = []                                        # fell_back flags of the macro steps so far

    def err(self, u, ur):
        return err_rec(u, ur, self.rf, self.own)

    def flow(self, u0, h):
        u, n = _rk3_flow(self.step_rk3, u0, h, self.case.h, AUDIT_FRAC)
        chk = None
        if self.n_checked < AUDIT_CHECK_N:
            self.n_checked += 1
            ub, nb = _rk3_flow(self.step_rk3, u0, h, self.case.h, AUDIT_CHECK_FRAC)
            chk = dict(n_sub=n, n_sub_check=nb, flow_diff=self.err(u, ub))
        return u, n, chk

    def one(self, kind, u0, h, u_end, extra=None):
        t0 = time.perf_counter()
        ur, n, chk = self.flow(u0, h)
        rec = dict(kind=kind, h_over_h_rk3=float(h) / float(self.case.h), n_sub=n, err=self.err(u_end, ur))
        if chk is not None:
            chk["flow_diff_over_err"] = (chk["flow_diff"]["rel_l2"] / rec["err"]["rel_l2"]) if (
                rec["err"] and fin(rec["err"]["rel_l2"]) and rec["err"]["rel_l2"] > 0) else None
            rec["check"] = chk
        rec.update(extra or {})
        self.wall += time.perf_counter() - t0
        self.n_obj += 1
        return rec

    def install(self):
        sch = self.sch
        prec0 = sch._piece_rec

        def piece_rec(slog, ok, refreshed, reason, t0, h, u, l0, tw0):
            prec0(slog, ok, refreshed, reason, t0, h, u, l0, tw0)
            try:
                ent = sch.piece_log[-1]
                if ok and u is not None and ent.get("u_start") is not None:
                    sv = ent.get("stop_value") or []
                    bnd = float(sv[0]) if (ent.get("stop_rule") == "relative" and sv and fin(sv[0])) else None
                    ent["audit"] = self.one("piece", ent["u_start"], h, u, dict(
                        e_piece=ent.get("e_piece"), stop_kind=ent.get("stop_kind"), stop_bound_FqD=bnd,
                        stop_target=(float(sv[1]) if len(sv) > 1 and fin(sv[1]) else None), npass=ent.get("npass"),
                        rate_max=max(ent.get("rates") or [0.0]) if ent.get("rates") else None))
                else:
                    ent["audit"] = dict(kind="piece", failed=True, reason=reason)
            except Exception as ex:                             # noqa: BLE001  record only, never into the scheme
                self.n_err += 1
                try:
                    sch.piece_log[-1]["audit"] = dict(kind="piece", audit_error="%s: %s" % (type(ex).__name__,
                                                                                          str(ex)[:200]))
                except Exception:                               # noqa: BLE001
                    pass
        sch._piece_rec = piece_rec
        step0 = sch.step

        def step(S, dt, tight=False):
            S2, rec = step0(S, dt, tight=tight)
            try:
                self._step_audit(S, dt, S2, rec)
            except Exception as ex:                             # noqa: BLE001  record only, never into the run
                self.n_err += 1
                box = H._CUR.get("steps")
                if box:
                    box[-1]["audit"] = dict(audit_error="%s: %s" % (type(ex).__name__, str(ex)[:200]))
            return S2, rec
        sch.step = step
        sch._fs_audit = self
        return self

    def _step_audit(self, S, dt, S2, rec):
        sch = self.sch
        box = H._CUR.get("steps")
        if not box:
            return
        aud = {}
        lb = getattr(sch, "last_bad", None) or {}
        fell = bool(rec.get("substep_fallback"))
        # review item 5: the step's defect from phi_dt(u_n) carries the history's errors (u_(n-1), u_(n-2)); a step
        # is 'clean' when neither of the two previous macro steps fell back (member-piece history) and the start
        # ramp is >= 2 steps behind
        clean = len(self.hist_fb) >= 2 and not any(self.hist_fb[-2:])
        self.hist_fb.append(fell)
        uR, nR, chkR = self.flow(S["u"], dt)
        aud["macro"] = dict(kind="macro_step", fell_back=fell, history_clean=clean,
                            h_over_h_rk3=float(dt) / float(self.case.h), n_sub=nR, err=self.err(S2["u"], uR),
                            check=chkR, e_est=rec.get("e_est"), e_prev_next=S2.get("e_prev"),
                            defect_note="one-step defect from phi_dt(u_n): includes the history's errors")
        ub = lb.get("u_bad") if fell and abs(float(lb.get("t", -1e300)) - float(S["t"] + dt)) < 1e-12 else None
        if ub is not None:                               # only the LAST rejected attempt of the step (review 10)
            aud["attempt_last_iterate"] = dict(kind="rejected_attempt_last_iterate", err=self.err(ub, uR),
                                               reason=rec.get("attempt_reason"), rates=rec.get("attempt_rates"))
        try:
            import nnj as NJ
            aud["acoustic_cfl_start"] = NJ.acfl(self.case, S["u"], dt)
        except Exception as ex:                          # noqa: BLE001  a record only
            aud["acoustic_cfl_start"] = "unavailable: %s" % str(ex)[:80]
        box[-1]["audit"] = aud
        self.n_obj += 1


FS_REC_KEYS = ("q_full_pred", "piece_size_d", "piece_size_d_next")   # rhem3 fallback record keys of the new switches


def record_fs(sch):
    """record only: copy the new switches' fallback record keys (rhem3 rec) into hfa's per-step entry"""
    step0 = sch.step

    def step(S, dt, tight=False):
        S2, rec = step0(S, dt, tight=tight)
        box = H._CUR.get("steps")
        if box and any(k in rec for k in FS_REC_KEYS):
            box[-1]["fs"] = {k: rec.get(k) for k in FS_REC_KEYS}
        return S2, rec
    sch.step = step


def install_wrap():
    """wrap nnj.scheme once more (after hfa.wire_scheme): every scheme of an fs arm run gets the record of the new
    switches; when _AUD['on'] also the audit"""
    import nnj as NJ
    if getattr(NJ.scheme, "_fs_wrap", False):
        return
    H.wire_scheme()
    inner = NJ.scheme

    def scheme_fs(case, **kw):
        sch = inner(case, **kw)
        if H._CUR.get("steps") is not None:
            record_fs(sch)
            if _AUD["on"]:
                Audit(sch, H._CUR["case"], H._CUR["rf"]).install()
        return sch
    scheme_fs._fs_wrap = True
    NJ.scheme = scheme_fs


# ------------------------------------------------------------------------------------------------ arms
def arms(a):
    import nnj  # noqa: F401  FIRST: nnj asserts jax is not imported yet (job 27859760 stage-0 lesson)
    if a.arm not in H.ARMS or not a.arm.startswith("fs_"):
        raise Refused("unknown fs arm %s (offered: %s)" % (a.arm, sorted(k for k in H.ARMS if k.startswith("fs_"))))
    spec = H.ARMS[a.arm]
    if spec["net"] and a.expect_sha != NET_SHA_B:
        raise Refused("arm %s: the net of this job is %s (got %r)" % (a.arm, NET_SHA_B[:8], (a.expect_sha or "")[:8]))
    install_wrap()
    _AUD["on"] = bool(spec.get("audit"))
    if a.window_h not in (None, "2000", 2000):
        raise Refused("this job runs window 2000 h_RK3 only (got %r)" % a.window_h)
    Ns_ = [int(x) for x in str(a.rungs).split(",") if x.strip()]
    if not Ns_ or min(Ns_) < 3:
        raise Refused("--rungs %s: every step count must be >= 3" % a.rungs)
    ns = argparse.Namespace(out=a.out, work=a.work, case=a.case, arm=a.arm, net=a.net, expect_sha=a.expect_sha,
                            Ns=",".join(str(x) for x in Ns_), window=None, grid_every=None, toy_base=None, nmax=None)
    try:
        return H.arms(ns)
    finally:
        _AUD["on"] = False


# ------------------------------------------------------------------------------------------------ identity
def strip_audit(row):
    """the row without the audit's record-only keys (steps and pieces)"""
    r = copy.deepcopy(row)
    for s in r.get("steps_detail") or []:
        for k in AUDIT_KEYS:
            s.pop(k, None)
        for p in s.get("pieces") or []:
            for k in AUDIT_KEYS:
                p.pop(k, None)
    return r


def identity_path(out, case, aid, N):
    return os.path.join(jroot(out), "identity", "%s__%s__N%04d.json" % (case, aid, int(N)))


def judge(old, new, ctrl_arm):
    """(verdict, record): hfr.compare_rows on the rerun row (audit keys and NEW zero counter keys dropped, listed), AND
    the errors bit-equal, AND the effective switches of the control arm equal (an option the stored tree did not have
    is taken at its rhem3 default)"""
    from integrators.scheme import rhem3 as R3
    new_s = strip_audit(new)
    new_n, dropped = G10.normalize_new_counters(old, new_s)
    ok, rec = HR.compare_rows(old, new_n)
    so_, sn_ = old.get("scheme_options") or {}, new.get("scheme_options") or {}
    keys_ = sorted(set(H.expected_options(H.ARMS[ctrl_arm])) | {"skip_qhat", "piece_size"})
    keys_ = [k for k in keys_ if k not in ("preset_override",)]
    sw_old = {k: (so_[k] if k in so_ else R3.OPTIONS[k]) for k in keys_}
    sw_new = {k: sn_.get(k) for k in keys_}
    opts_eq = sw_old == sw_new
    rec.update(new_zero_counter_keys_dropped=dropped, audit_keys_dropped=list(AUDIT_KEYS),
               options_compared=dict(stored=sw_old, rerun=sw_new, equal=opts_eq,
                                     absent_in_stored_row_taken_at_default=[k for k in keys_ if k not in so_]))
    return ("PASS" if (ok and rec.get("errors_bit_equal") and opts_eq) else "FAIL"), rec


def control_of(arm, sha):
    """the imported job-27911326 arm id an fs arm is compared with bit for bit (only the audit arm and g10 itself)"""
    if arm == "fs_audit_plain":
        return "g10_plain", "g10_plain"
    if arm == "g10_net" and sha == NET_SHA_B:
        return "g10_net", "g10_net__w14ac168d"
    raise Refused("identity: arm %s has no bit-identical control (only fs_audit_plain and g10_net)" % arm)


def identity(a):
    import nnj  # noqa: F401  FIRST (jax-first lesson)
    N = int(a.N)
    ctrl_arm, ctrl_aid = control_of(a.arm, a.expect_sha)
    aid = H.arm_id(a.arm, a.expect_sha or "")
    fp = identity_path(a.out, a.case, aid, N)
    if os.path.exists(fp) and C.load(fp).get("verdict") in ("PASS", "FAIL"):
        r = C.load(fp)
        if r.get("code_commit") != H.code_commit():
            raise Refused("identity %s %s N %d: the stored verdict is of commit %s, this tree is %s" % (
                a.case, aid, N, r.get("code_commit"), H.code_commit()))
        say("identity %s %s N %d: done (%s)" % (a.case, aid, N, r["verdict"]))
        return 0 if r["verdict"] == "PASS" else 3
    stored_p = H.run_path(a.out, ctrl_aid, a.case, N)
    if not os.path.exists(stored_p):
        raise Refused("identity: no imported control row %s (run the import first)" % stored_p)
    if a.arm == "g10_net":                                # g10 itself: its own output folder (no collision with
        oid = os.path.join(a.out, "identity_out")         # the imported control row of the same arm id)
        src, dst = H.ref_json(a.out, a.case), H.ref_json(oid, a.case)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            B._copy(src, dst)
        if B.sha(dst) != B.sha(src):
            raise Refused("identity: %s differs from %s" % (dst, src))
        ns = argparse.Namespace(out=oid, work=a.work, case=a.case, arm=a.arm, net=a.net, expect_sha=a.expect_sha,
                                Ns=str(N), window=None, grid_every=None, toy_base=None, nmax=None)
        rc = H.arms(ns)
        newp = H.run_path(oid, aid, a.case, N)
    else:
        ns = argparse.Namespace(out=a.out, work=a.work, case=a.case, arm=a.arm, net=None, expect_sha=None, rungs=str(N),
                                window_h="2000")
        rc = arms(ns)
        newp = H.run_path(a.out, aid, a.case, N)
    if not os.path.exists(newp):
        H.wjson(fp, dict(case=a.case, arm=a.arm, N=N, verdict="ERROR", rc=rc, note="the rerun wrote no row",
                         code_commit=H.code_commit()))
        return 1
    old, new = C.load(stored_p), C.load(newp)
    verdict, rec = judge(old, new, ctrl_arm)
    rec.update(case=a.case, arm=a.arm, arm_id=aid, N=N, stored=stored_p, stored_sha256=B.sha(stored_p),
               stored_job=G10_JOB, stored_arm_id=ctrl_aid, rerun=newp, rerun_sha256=B.sha(newp), verdict=verdict,
               code_commit=H.code_commit(), job=os.environ.get("SLURM_JOB_ID"), utc=C.utc(),
               rule="this tree's row vs job %s's row of %s: every count exact (new counter keys only at 0, the audit's "
                    "record-only keys dropped), errors BIT-equal (rel l2 at T and on the grid, scheme norm at T), the "
                    "effective switches equal" % (G10_JOB, ctrl_aid))
    H.wjson(fp, rec)
    say("identity %s %s N %d: %s (errors bit-equal %s, worst rel diff %.3g; %d differing field(s); options equal %s)" % (
        a.case, aid, N, verdict, rec["errors_bit_equal"], rec["worst_rel_error_diff"], len(rec["diffs"]),
        rec["options_compared"]["equal"]))
    return 0 if verdict == "PASS" else 3


# ------------------------------------------------------------------------------------------------ probes (lever 2)
PROBE_C0 = (100, 200, 300)                                   # the start marks (h_RK3) of the order audit; every state
#   used must be a STORED integer reference state or on the h/4 lattice after one (c <= c_base: KH 400, TGV 600; review
#   item 1: past c_base only the 100-grid extension files exist), so c0 + 3 * 8 <= c_base
PROBE_DT = (1, 2, 4, 8)                                      # dt / h_RK3 (8: acoustic CFL ~0.4 KH; 12.5+ breaks the member)
SMOOTH_S = (1, 2, 4, 8, 16)                                  # third-difference spacings, in h_RK3 / 4 (span 3 x 16 / 4 = 12)
MASK_DILATE = 2
PROBE_NEED = 3 * max(PROBE_DT)                               # c0 + 24: the largest span (smoothness needs c0 + 12)


def probe_opts():
    """the order audit's numerics = hfa ff_A2 exactly (exact J.f, exact solves at S5_SOLVE_TOL 1e-12, every stop floor
    1e-12, theta 0.001; the proven setting of job 27859760's order arms; review item 11); formula = the g7 attempt,
    member = the one-step member alone (hfa ff_D)"""
    base = dict(H.FF_OPTS["ff_A2"])
    base.update(warm_start="off", fallback_schedule="halves", substep_net="off", inexact="off")
    member = dict(base, member_only="on", fallback_schedule="whole", piece_halve="off")
    return base, member


def face_flip_mask(states, dil=MASK_DILATE):
    """cells within `dil` cells of a face whose face-average normal velocity changes sign between consecutive states
    (states: an iterable of (5, N, N, N) conserved arrays); returns (mask, flips per state pair and direction)"""
    mask = None
    flips = []
    prev = None
    jnp = None
    for u in states:
        jnp = jnp or _xp(u)
        vf = []
        for d in range(3):
            v = u[1 + d] / u[0]
            vf.append(0.5 * (v + jnp.roll(v, -1, axis=d)))      # face i + 1/2 in direction d
        if prev is not None:
            fp = []
            for d in range(3):
                fl = (prev[d] * vf[d]) < 0.0
                fp.append(int(jnp.sum(fl)))
                cells = fl | jnp.roll(fl, 1, axis=d)
                mask = cells if mask is None else (mask | cells)
            flips.append(fp)
        prev = vf
    if mask is None:
        return None, flips
    for _ in range(int(dil)):
        m2 = mask
        for d in range(3):
            m2 = m2 | jnp.roll(mask, 1, axis=d) | jnp.roll(mask, -1, axis=d)
        mask = m2
    return mask, flips


def masked_err(e, ur, mask):
    """per-field-normalised squared error: total, inside the mask, outside; shares"""
    jnp = _xp(e)
    w = jnp.stack([e[i] / jnp.linalg.norm(ur[i]) for i in range(5)])
    tot = float(jnp.sum(w * w))
    if mask is None:
        return dict(err2_total=tot)
    inside = float(jnp.sum(jnp.where(mask[None], w * w, 0.0)))
    vol = float(jnp.mean(mask.astype(jnp.float64)))
    return dict(err2_total=tot, err2_in_mask=inside, err2_out_mask=tot - inside, mask_volume_share=vol,
                mask_error_share=(inside / tot) if tot > 0 else None,
                rel_out_mask=math.sqrt(max(tot - inside, 0.0) / 5.0), rel_all=math.sqrt(tot / 5.0))


def smooth_cells(d2, d8, mask):
    """per entry slope log(|D3_8| / |D3_2|) / log 4 on the entries with |D3_8| > 1e-3 max: the share with slope < 2
    (and their share of |D3_8|^2), over all entries, inside the kink mask and outside it (review item 3)"""
    jnp = _xp(d8)
    a2, a8 = jnp.abs(d2), jnp.abs(d8)
    big = a8 > 1e-3 * jnp.max(a8)
    cs = jnp.log(jnp.where(big, a8, 1.0) / jnp.where(big & (a2 > 0), a2, 1.0)) / math.log(4.0)
    low = big & (cs < 2.0)
    out = {}
    regions = {"all": None}
    if mask is not None:
        m5 = jnp.broadcast_to(mask[None], d8.shape)
        regions.update(in_mask=m5, out_mask=~m5)
    for nm, m in regions.items():
        b_ = big if m is None else (big & m)
        l_ = low if m is None else (low & m)
        nb = float(jnp.sum(b_))
        t8 = float(jnp.sum(jnp.where(b_, a8 * a8, 0.0)))
        out[nm] = dict(n_big=nb, share_slope_below_2=(float(jnp.sum(l_)) / nb) if nb > 0 else None,
                       share_d3sq_slope_below_2=(float(jnp.sum(jnp.where(l_, a8 * a8, 0.0))) / t8) if t8 > 0 else None)
    return out


def probes(a):
    import nnj as NJ
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    fp = os.path.join(jroot(a.out), "probes", "%s.json" % a.case)
    if os.path.exists(fp) and C.load(fp).get("complete"):
        say("probes %s: done" % a.case)
        return 0
    ns = argparse.Namespace(out=a.out, work=a.work, case=a.case, window=None)
    case, rf, rrec, rel = H.wire_case(ns, a.case)
    gen = H.make_refgen(case, rf)
    step4 = RK.make_rk3(case.prob._f, jit=jax.jit)              # the reference's own h/4 step (bit-exact continuation)
    f_ = jax.jit(case.prob._f)
    h = float(case.h)
    cb = int(rrec["c_base"])
    out = dict(case=a.case, h_rk3=h, t0=case.t0, c_base=cb, code_commit=H.code_commit(),
               job=os.environ.get("SLURM_JOB_ID"), utc=C.utc(), order_audit=[], smoothness=[], census=[], skipped=[],
               options=probe_opts()[0], rule=(
                   "record only. Order audit: one step from exact reference states (formula: exact history at c0, c0 + "
                   "dt, c0 + 2 dt; member: from c0 + 2 dt), local error vs the reference at c0 + 3 dt, whole domain and "
                   "outside ONE kink mask per c0 (cells within %d cells of a face whose face-average normal velocity "
                   "changes sign between consecutive h_RK3/4 reference states over c0 + 2 ... c0 + %d). Smoothness: "
                   "third time differences of f(u_ref) at spacings s h_RK3/4 from c0, per-entry slopes inside / outside "
                   "that mask. Census: the sign changes of that span." % (MASK_DILATE, PROBE_NEED)))
    base, member = probe_opts()
    for c0 in PROBE_C0:
        if c0 + PROBE_NEED > cb:
            out["skipped"].append(dict(c0=c0, reason="c0 + %d > c_base %d (no stored states there)" % (PROBE_NEED, cb)))
            continue
        u = gen(c0 + 2)                                  # the fixed kink mask of this c0: consecutive h/4 states
        if u is None:
            out["skipped"].append(dict(c0=c0, reason="no reference state at c %d" % (c0 + 2)))
            continue

        def span(u_=u):
            yield u_
            for _ in range(4 * (PROBE_NEED - 2)):
                u_ = step4(u_, h / 4)
                yield u_
        mask, flips = face_flip_mask(span())
        out["census"].append(dict(c0=c0, c_from=c0 + 2, c_to=c0 + PROBE_NEED, n_state_pairs=len(flips),
                                  flips_total_by_direction=[sum(x[d] for x in flips) for d in range(3)],
                                  pairs_with_any_flip=sum(1 for x in flips if sum(x) > 0),
                                  mask_volume_share=float(jnp.mean(mask.astype(jnp.float64))) if mask is not None
                                  else None, faces_per_direction=int(case.u0[0].size)))
        for m in PROBE_DT:
            us = [gen(c0 + k * m) for k in range(4)]
            if any(x is None for x in us):
                out["order_audit"].append(dict(c0=c0, dt_over_h=m, error="reference state off the lattice"))
                continue
            for kind, opts in (("formula", base), ("member", member)):
                rec = dict(c0=c0, dt_over_h=m, kind=kind)
                try:
                    sch = NJ.scheme(case, opts=dict(opts))
                    t0 = case.t0 + c0 * h
                    S, _r = sch.exact_history(us[0], us[1], us[2], t0, m * h)
                    case.prob.take()                      # the solves of this step only
                    # formula: the g7 attempt from the exact history; member (member_only, schedule 'whole'): ONE
                    # member solve of size dt from u(c0 + 2 dt)
                    S2, rr = sch.step(S, m * h)
                    sv = case.prob.take()
                    e = S2["u"] - us[3]
                    rec.update(fell_back=bool(rr.get("substep_fallback")) if kind == "formula" else None,
                               err=err_rec(S2["u"], us[3], rf, case.prob.norm), mask=masked_err(e, us[3], mask),
                               solves_rel_true_max=max([float(x["rel_true"]) for x in sv
                                                        if x.get("rel_true") is not None] or [0.0]),
                               npass=rr.get("npass"), stop=rr.get("stop"))
                except Exception as ex:                   # noqa: BLE001  a record only
                    rec["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
                out["order_audit"].append(rec)
                say("probes %s order audit c0 %d dt/h %d %s: %s" % (a.case, c0, m, kind, json.dumps(
                    {k: rec.get(k) for k in ("err", "error", "fell_back")}, default=str)[:220]))
        js = sorted({0} | {k * s_ for s_ in SMOOTH_S for k in (1, 2, 3)})          # smoothness of f along u_ref
        gs = {}
        for j_ in js:
            uj = gen(c0 + j_ / 4.0)
            if uj is None:
                break
            gs[j_] = f_(uj)
        if len(gs) != len(js):
            out["skipped"].append(dict(c0=c0, reason="smoothness: a reference state off the lattice"))
            continue
        d3, recs = {}, []
        for s_ in SMOOTH_S:
            d = gs[3 * s_] - 3.0 * gs[2 * s_] + 3.0 * gs[s_] - gs[0]
            d3[s_] = d
            recs.append(dict(s=s_, norm=float(jnp.linalg.norm(d)),
                             per_field=[float(jnp.linalg.norm(d[i])) for i in range(5)]))
        slopes = []
        for s1, s2 in zip(SMOOTH_S[:-1], SMOOTH_S[1:]):
            n1, n2 = float(jnp.linalg.norm(d3[s1])), float(jnp.linalg.norm(d3[s2]))
            pf = []
            for i in range(5):
                a1, a2_ = float(jnp.linalg.norm(d3[s1][i])), float(jnp.linalg.norm(d3[s2][i]))
                pf.append((math.log(a2_ / a1) / math.log(s2 / s1)) if a1 > 0 and a2_ > 0 else None)
            slopes.append(dict(s=(s1, s2), slope=(math.log(n2 / n1) / math.log(s2 / s1)) if n1 > 0 and n2 > 0 else None,
                               per_field=pf))
        out["smoothness"].append(dict(c0=c0, by_s=recs, slopes=slopes, cells=smooth_cells(d3[2], d3[8], mask),
                                      span_h=3 * max(SMOOTH_S) / 4.0,
                                      cell_slope_rule="per entry, log(|D3_8| / |D3_2|) / log 4, entries with |D3_8| > "
                                                      "1e-3 max only; inside / outside the c0 kink mask"))
        say("probes %s smoothness c0 %d: slopes %s" % (a.case, c0, [x["slope"] for x in slopes]))
    out["complete"] = True
    H.wjson(fp, out)
    return 0


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("import", "importcheck", "arms", "identity", "probes"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--g10-out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--rungs", default=None)
    ap.add_argument("--window-h", default=None)
    ap.add_argument("--N", default=None)
    a = ap.parse_args(argv)
    try:
        if not a.out and a.cmd != "importcheck":
            raise Refused("--out is required")
        if a.cmd not in ("import", "importcheck") and not (a.work and a.case in CASES):
            raise Refused("%s needs --work and --case (one of %s)" % (a.cmd, CASES))
        if a.cmd == "arms" and not (a.arm and a.rungs):
            raise Refused("arms needs --arm and --rungs")
        if a.cmd == "identity" and not (a.arm and a.N):
            raise Refused("identity needs --arm and --N")
        return {"import": do_import, "importcheck": import_check, "arms": arms, "identity": identity,
                "probes": probes}[a.cmd](a)
    except (Refused, B.Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
