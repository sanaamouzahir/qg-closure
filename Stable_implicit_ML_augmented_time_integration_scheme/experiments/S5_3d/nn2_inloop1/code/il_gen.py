"""il_gen.py -- in-loop round 1, STAGE 1 entry (Sanaa 12 Nov, SPEC inloop1): generation, net on, every locked change.
    <jax py> -B experiments/S5_3d/nn2_inloop1/code/il_gen.py run --case KHr_64 --N 80 --arm IL1 [--max-steps k] [--toy16]
    (any nof.py command line; arms IL1 / IL0 added here)
= the Lock 2 check-run path (job 28768402: nzm_nof.py -> nof.py -> hfa.one_run, the full window, continuous), run in this
process with NO existing file edited.  What this entry adds, all in-process:
  1. three arms registered in nof_core.DIAG_ARMS BEFORE nof is imported (nof builds its ARMS table at import):
       IL1  net on (stamped zero-mean net), projection, the per-member q_phi gate ON (rhem5 il_gate 'on': full steps
            0.2 < q_phi <= 2.5, pieces 0.2 < q_phi <= 1.1), stop reads D, plain-Phi pre-tests (g10p preset, as Lock 2),
            piece floor on a net pass reads d (rhem4 piece_floor_reads 'd', Sanaa 12 Nov night), no exit acting:
            THE GENERATION ARM;
       IL0  every new switch off (il_gate off, floor reads D) = the Lock 2 check run's scheme (start-up check (a));
       ILF  floor reads d, il_gate off = job 28774270's arm FA (start-up check (b)).
     Scheme class: nof's "rhem4" arms take rhem4.RHEM4; here rhem4.RHEM4 is rebound (this process only) to
     rhem5.RHEM5 (a subclass of the original RHEM4, which it binds at its own import), so nof's scheme_class check holds.
  2. the projection: lock 2's own path (nzm_nof entry: the stamped net loads as a ZeroMeanNet, rhem3.RHEM3's nzm
     subclass installs nzm.install at construction, as in the Lock 2 check run); here nzm.install gets C2's record hook
     (PassRecorder.note_zm: raw means removed + means after; record only).  The arms' zero_mean flag is False so nof
     does not add C2's own (second) projection.
  3. the round-1 recording (record only): il_rec.install(sch, rec, arm_dir, meta) right after nof_core.install (the
     nzm_nof_rec.py pattern); il_rec owns what is written (spec section 7).
Refusals (exit 2): a net arm whose N2D3_NET is not a stamped zero-mean dir (nzm_nof's rule)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "nn2_netonoff", "code"), os.path.join(S5, "nn2_lock2", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import nof_core as K  # noqa: E402  (no jax)
import nzm  # noqa: E402  (no jax, no rhem3)

IL_ARMS = ("IL1", "IL0", "ILF", "IL2")
GATE = {"il_gate": "on", "il_gate_full_max": 2.5, "il_gate_piece_max": 1.1}       # SPEC s3
FLOOR_D = {"piece_floor_reads": "d"}           # Sanaa 12 Nov night (binding): piece floor on a net pass reads d, ON
_EXPECT = {"o.newton_tol": K.G10P_FLOOR, "d2.g1_gate_max": None, "d2.g3_cap": "off", "d2.s1_tight": "off"}
K.DIAG_ARMS.update({
    "IL1": dict(net=True, cases=(K.KH, K.TGV), opts=dict(GATE, **FLOOR_D), zero_mean=False, scheme="rhem4",
                baseline="FA", expect=dict(_EXPECT, **{"f3.piece_floor_reads": "d"}), il=dict(GATE), floor="d",
                words="in-loop round 1 generation: lock 2 (net on + zero-mean projection, stop reads D, plain-Phi "
                      "pre-tests) + per-member q_phi gate (full 0.2-2.5, pieces 0.2-1.1) + piece floor reads d, rhem5; "
                      "round-1 recording"),
    "IL0": dict(net=True, cases=(K.KH, K.TGV), opts={"il_gate": "off"}, zero_mean=False, scheme="rhem4", baseline="C2",
                expect=dict(_EXPECT, **{"f3.piece_floor_reads": "D"}), il={"il_gate": "off"}, floor="D",
                words="start-up check (a): every new switch off (= the Lock 2 check run 28768402), rhem5"),
    "ILF": dict(net=True, cases=(K.KH, K.TGV), opts=dict({"il_gate": "off"}, **FLOOR_D), zero_mean=False,
                scheme="rhem4", baseline="FA", expect=dict(_EXPECT, **{"f3.piece_floor_reads": "d"}),
                il={"il_gate": "off"}, floor="d",
                words="start-up check (b): the generation settings without the gate caps (= job 28774270 arm FA), rhem5"),
})
def _extra_inputs(k, member, dt, h, shape, xp, dtype):
    """rhem5 il_inputs_fn of arm IL2: il_net's run-time builder (H1) with the loaded net's manifest spec"""
    import il_net
    spec = ST["sch"].pass_net.meta["extra_inputs"]
    return il_net.extra_fields(il_net.extra_raw(k, member, dt, h), spec, shape, xp=xp, dtype=dtype)


K.DIAG_ARMS["IL2"] = dict(net=True, cases=(K.KH, K.TGV), opts=dict(GATE, il_inputs_fn=_extra_inputs, **FLOOR_D),
                          zero_mean=False, scheme="rhem4", baseline="FA",
                          expect=dict(_EXPECT, **{"f3.piece_floor_reads": "d"}), il=dict(GATE), floor="d",
                          words="stage 5: the TRAINED net (cin 26, inputs ON, stamped zero-mean) on the generation "
                                "settings (gate caps + floor reads d), rhem5")
ST = dict(il=None, arm=None, installs=0, rec_objs=[])


def arm_of(argv):
    for i, a in enumerate(argv):
        if a == "--arm" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--arm="):
            return a.split("=", 1)[1]
    return None


def _rebind_scheme():
    """rhem4.RHEM4 -> rhem5.RHEM5 in this process (rhem5 binds the original RHEM4 at import).  Called from nzm's lazy
    scheme patch, i.e. at the first stamped-net load inside nof.run: AFTER the driver's wiring (rhem3 reads S5_SOLVE_TOL /
    S5_PIECE_FLOOR at import) and BEFORE nof picks the arm class (cls = rhem4.RHEM4 -> RHEM5, so nof's own scheme_class
    check holds).  rhem4/rhem5 are imported before nzm rebinds rhem3.RHEM3, so RHEM5's MRO holds the ORIGINAL RHEM3;
    RHEM4.__init__ calls rhem3.RHEM3.__init__ by module attribute = nzm's installing subclass, so the projection is
    installed at construction exactly as in the Lock 2 check run."""
    from integrators.scheme import rhem4 as R4
    from integrators.scheme import rhem5 as R5
    if R4.RHEM4 is not R5.RHEM5:
        assert R5._BASE is R4.RHEM4, "rhem5 must bind the original RHEM4"
        R4.RHEM4 = R5.RHEM5
    return R5


def _note(m, c2):
    """nzm.install's on_note (record only): arm C2's recorder hook PassRecorder.note_zm(raw means removed, means after)
    of the scheme's recorder, once nof_core.install has attached it (the projection is installed before the recorder)"""
    ctx = ST.get("note_ctx")
    if ctx is None:
        return
    rec, fops = ctx
    t1 = rec.clock()
    rec.note_zm([float(x) for x in fops.to_host(m)], fops.mean(c2))
    rec.rec_extra += rec.clock() - t1


def _arm_checks(sch):
    """the IL arm's switches took effect on the live scheme (recorded by il_rec; any False -> rc 5)"""
    want = K.DIAG_ARMS[ST["arm"]]["il"]
    il = getattr(sch, "il", None) or {}
    out = {k: dict(live=il.get(k), want=v, ok=il.get(k) == v) for k, v in want.items()}
    if ST["arm"] == "IL2":
        ex = (getattr(sch, "pass_net", None) and sch.pass_net.meta.get("extra_inputs")) is not None
        out["inputs_on"] = dict(live=bool(ex and sch.il.get("il_inputs_fn") is not None), want=True,
                                ok=bool(ex and sch.il.get("il_inputs_fn") is not None))
    out["class_rhem5"] = dict(live=type(sch).__name__, want="RHEM5", ok=type(sch).__name__ == "RHEM5")
    zm = bool(getattr(sch, "nzm_installed", False)) and isinstance(getattr(sch, "pass_net", None), nzm.ZeroMeanNet)
    out["projection_nzm"] = dict(live=zm, want=True, ok=zm)
    out["pass_gate"] = dict(live=float(sch.o["pass_gate"]), want=0.2, ok=float(sch.o["pass_gate"]) == 0.2)
    pt = (sch.o.get("v3_phi_pretest"), sch.o.get("v3_phi_pretest_piece"))
    out["phi_pretest"] = dict(live=list(pt), want=["on", "floor"], ok=pt == ("on", "floor"))
    out["stop_reads"] = dict(live=sch.o.get("v3_net_stop_reads"), want="D", ok=sch.o.get("v3_net_stop_reads") == "D")
    fw = K.DIAG_ARMS[ST["arm"]]["floor"]
    out["piece_floor_reads"] = dict(live=sch.f3.get("piece_floor_reads"), want=fw,
                                    ok=sch.f3.get("piece_floor_reads") == fw)
    return out


def make_shadow_of(sch):
    """a NET-FREE scheme for the record-only estimate (il_rec runs est_bound on it, never on the live scheme): the
    rhem3 class with the live scheme's resolved options (substep_net off, no pass net), the same raw problem and fields;
    its own counted problem, ledger, L and caches (rhem3 wraps the raw problem per instance)"""
    def make():
        from integrators.scheme import rhem3 as R3
        sh = R3.RHEM3(sch.prob_raw, fields=sch.fields, **dict(sch.o, substep_net="off"))
        assert sh is not sch and sh.pass_net is None and sh.p is not sch.p
        return sh
    return make


def meta_of(sch, rec):
    case = ST.get("case")
    m = dict(arm=ST["arm"], arm_checks=_arm_checks(sch), make_shadow=make_shadow_of(sch),
             flow=(rec.meta or {}).get("case"), N=(rec.meta or {}).get("N"))
    if getattr(case, "h", None) is not None:
        m["h_rk3"] = float(case.h)
    if getattr(case, "dx", None) is not None:
        m["dx"] = tuple(float(x) for x in case.dx)
    if getattr(case, "name", None) is not None:
        m["case_name"] = case.name
    fl = getattr(sch, "fields", None)
    if fl is not None and getattr(fl, "g", None) is not None:
        m["gamma"] = float(fl.g)
    return m


def _zm_record(sch, rec):
    """record only (= the Lock 2 check job's nzm_nof_rec.py check 2): an OUTERMOST wrapper of sch._nn2_corr keeping, per
    net call, each field's cell mean and rms of the correction RETURNED to the scheme (after the projection); device
    reductions, no ledger, read once after the run (write_zm)"""
    if getattr(sch, "pass_net", None) is None:
        return
    xp = sch.p.xp
    corr1 = sch._nn2_corr

    def _nn2_corr(*a, **k):
        c = corr1(*a, **k)
        try:
            r = nzm._rows(xp.real(c))
            ST.setdefault("zm", []).append((rec.step_i, len(rec.passes), xp.mean(r, axis=1),
                                            xp.sqrt(xp.mean(r * r, axis=1))))
        except Exception as ex:                           # noqa: BLE001  record only
            ST.setdefault("zm_err", []).append(str(ex)[:200])
        return c
    sch._nn2_corr = _nn2_corr


def write_zm():
    import numpy as np
    if not ST.get("arm_dir") or "zm" not in ST:
        return None
    rows = []
    for i, (step, prow, m, r) in enumerate(ST["zm"]):
        m, r = np.asarray(m, dtype=np.float64).ravel(), np.asarray(r, dtype=np.float64).ravel()
        row = dict(call=i, step=step, pass_row=prow)
        for j, f in enumerate(FIELDS[:len(m)]):
            row.update({"mean_%s" % f: float(m[j]), "rms_%s" % f: float(r[j]),
                        "mean_over_rms_%s" % f: (abs(float(m[j])) / float(r[j]) if r[j] else None)})
        rows.append(row)
    d = os.path.join(ST["arm_dir"], "zm")
    os.makedirs(d, exist_ok=True)
    K.write_csv(os.path.join(d, "zm_net_calls.csv"), rows, ["call", "step", "pass_row"] +
                ["%s_%s" % (k, f) for f in FIELDS for k in ("mean", "rms", "mean_over_rms")])
    return len(rows)


FIELDS = ("rho", "mx", "my", "mz", "E")


def install_hooks():
    patch0 = nzm._patch_scheme

    def _patch_scheme():
        _rebind_scheme()                                  # BEFORE nzm rebinds rhem3.RHEM3 (see _rebind_scheme)
        return patch0()
    nzm._patch_scheme = _patch_scheme
    inst0 = nzm.install

    def install(sch, xp=None, on_note=None):              # the projection, with C2's record hook (record only)
        assert on_note is None, "il_gen: nzm.install is called by the RHEM3 subclass without on_note"
        return inst0(sch, xp, on_note=_note)
    nzm.install = install
    bsc0 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3, *a, **kw):
        sch = bsc0(orig, cls, R3, *a, **kw)
        ST["case"] = a[0] if a else kw.get("case")
        if type(sch).__name__ != "RHEM5" or not getattr(sch, "nzm_installed", False):
            raise RuntimeError("il_gen: arm %s built %s (projection %s); wanted RHEM5 with the projection" % (
                ST["arm"], type(sch).__name__, getattr(sch, "nzm_installed", False)))
        return sch
    K.build_scheme_class = build_scheme_class
    kinstall0 = K.install

    def kinstall(sch, rec, *a, **k):
        sch = kinstall0(sch, rec, *a, **k)
        ST["installs"] += 1
        ST["note_ctx"] = (rec, rec.fops)
        ST["sch"] = sch
        _zm_record(sch, rec)
        if os.environ.get("IL_REC_OFF") == "1":          # start-up check only: the same run without the recording
            print("[il_gen] IL_REC_OFF=1: il_rec NOT installed (toy on/off identity check)", flush=True)
            return sch
        import il_rec
        ST["il"] = il_rec.install(sch, rec, ST.get("arm_dir"), meta_of(sch, rec))
        return sch
    K.install = kinstall


def alpha_post():
    """s10 alpha check (change of plan), AFTER the run, record only: the first full-step attempt of step 0 as il_rec saved
    it (<IL_DATA_ROOT>/<IL_JOB>/stage1/runs/<flow>_N<NNN>/solves/s00000_amain_p000.npz: S_u .. S_Jf, it_u[j] = u_k at
    pass j, _meta h / t1 / passes[j]['est']) -> il_checks.alpha_hand on the live RAW problem (an independent path) per
    pass -> <arm dir>/il/alpha_check.json (il_checks.py alpha compares)."""
    import json
    import numpy as np
    import il_checks as C
    sch = ST.get("sch")
    rm = getattr(ST.get("il"), "run_dir", None)
    if sch is None or rm is None or ST.get("arm_dir") is None:
        return None
    p = os.path.join(rm, "solves", "s00000_amain_p000.npz")
    if not os.path.isfile(p):
        return None
    xp = sch.p.xp
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["_meta"]))
        S = {k: xp.asarray(z["S_" + k]) for k in ("u", "um", "uq", "f", "fm", "fq", "Jf")}
        its = np.array(z["it_u"])
    # the estimate's J.f rule on the shadow (rhem3.jvp): FD when jf 'fd' and jf_est 'same' (f cached by its own f call)
    rule = "exact" if (sch.o.get("jf") != "fd" or sch.o.get("jf_est") == "exact") else "fd"
    out = []
    for j, ps in enumerate(meta.get("passes", [])):
        if ps.get("est") is None or j >= its.shape[0]:
            continue
        uk = xp.asarray(its[j])
        e = C.alpha_hand(sch.prob_raw, S, uk, float(meta["h"]), float(meta["t1"]), jf=rule)
        ex = C.alpha_hand(sch.prob_raw, S, uk, float(meta["h"]), float(meta["t1"]), jf="exact")
        out.append(dict(step=0, attempt="main", k=int(ps.get("k", j)), est_recorded=float(ps["est"]), est_hand=e,
                        est_hand_exactjf=ex, jf_rule=rule))
    d = os.path.join(ST["arm_dir"], "il")
    os.makedirs(d, exist_ok=True)
    C.wjson(os.path.join(d, "alpha_check.json"), out)
    return len(out)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ST["arm"] = arm_of(argv)
    if argv and argv[0] == "run" and ST["arm"] not in IL_ARMS:
        print("[il_gen] refused: --arm must be one of %s (plain / diag arms run through nof.py or nzm_nof.py)" % (IL_ARMS,),
              flush=True)
        return 2
    install_hooks()
    if ST["arm"] == "IL2":                                # a cin-26 net: il_net's split first layer (bit-identical start)
        import il_net
        il_net.activate()
    import nzm_nof                                        # lock 2 entry: stamped-net rule + nzm.activate()
    import nof
    if ST["arm"] in IL_ARMS:
        assert ST["arm"] in nof.ARMS, "nof's ARMS table was built without the IL arms"
    arm_dir0 = nof.arm_dir

    def arm_dir(*a, **k):
        d = arm_dir0(*a, **k)
        ST["arm_dir"] = d
        return d
    nof.arm_dir = arm_dir
    rc = 1
    try:
        rc = nzm_nof.main(argv)
    finally:
        try:
            print("[il_gen] per-net-call projection record: %s calls (errors %s)" % (write_zm(), ST.get("zm_err")),
                  flush=True)
        except Exception as ex:                           # noqa: BLE001  record only; il_checks projection then fails
            print("[il_gen] zm record write failed: %s: %s" % (type(ex).__name__, ex), flush=True)
        if ST.get("il") is not None:
            try:
                rc = max(int(rc or 0), int(ST["il"].finish(rc) or 0))
                print("[il_gen] alpha check: %s passes" % alpha_post(), flush=True)
            except Exception as ex:                       # noqa: BLE001  a recording failure is a stage failure
                print("[il_gen] il_rec.finish failed: %s: %s" % (type(ex).__name__, ex), flush=True)
                rc = max(int(rc or 0), 5)
    return rc


if __name__ == "__main__":
    sys.exit(main())
