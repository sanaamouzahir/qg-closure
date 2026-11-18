"""bn_run.py -- ONE HERMES-class run with the benign-set gate (spec v1 §3): arm BN on rhem5 + bn_gate.RHEM6.
No existing file is edited: il_gen's arm table, its scheme rebind and its build check are extended in-process
(il_gen.py's own pattern), then the run goes through cs_solver (sweep labels) or wp_solver (the parents) unchanged.
    <jax py> -B bn_run.py --bn-config CFG --bn-mode closed|net|fixed [--bn-record]  run --case C --N n --out O
                                                                       --no-save --no-eps [--max-steps k]
  closed   gate forced closed (C3: must equal HERM bit for bit; no manifest gate needed)
  net      the trained net, gate from ITS manifest (bn_gate block), evaluation / in-loop generation
  fixed    spec §15 control: on gate-open passes D = f d (f = config eval.fixed_factor), no net evaluation, no projection
--bn-record: in-loop generation (il_rec installed, the il_gen recording); default IL_REC_OFF semantics are the caller's.
Env: as wp_solver HERMES (N2D3_NET = a stamped zero-mean net dir, N2D3_NET_SHA256, N2D3_V3_NET_STOP_READS=D, IL_REC_OFF,
IL_DATA_ROOT) + for sweep labels cs_solver's (LTJ_CASE_ROOT, G10P_SRC_OUT / WORK, G10P_PRICE_ROOT).
Writes <arm dir>/bn_gate_record.json: the C1 settings record (G1..G6, live values, abort reason), the G6 closures
(count + per-pass values), q_d-reject counters.  C1 abort -> the run fails (rc != 0) before any step."""
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
for _d in (os.path.join(S5, "nn2_netonoff", "code"), os.path.join(INL, "code"), os.path.join(INL, "wp16"),
           os.path.join(INL, "cs16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

ARM = "BN"
BOX = dict(sch=None, rec=None, err=None, mode=None)


def pop_opt(argv, k, default=None, flag=False):
    if k not in argv:
        return default
    i = argv.index(k)
    if flag:
        del argv[i]
        return True
    v = argv[i + 1]
    del argv[i:i + 2]
    return v


def arm_words(mode, cfg):
    g = cfg["gate"]
    if mode == "closed":
        return "benign v1 C3: HERMES class, gate FORCED CLOSED (must equal HERM)"
    if mode == "fixed":
        return ("benign v1 §15 control: plain HERM with D = %g d on gate-open passes (gate from the manifest; no net)"
                % float(cfg["eval"]["fixed_factor"]))
    return "benign v1: trained net, gate from the net manifest (G3..G6), rate test after a net pass reads %s" % (
        g["rate_test_after_net_reads"])


def register(cfg, mode, labels):
    import il_gen as G
    K = G.K
    import bn_gate as BG
    g = cfg["gate"]
    opts = dict(il_gate="on", il_gate_full_max=1.0, il_gate_piece_max=1.0, il_inputs_fn=G._extra_inputs,
                bn_force_closed=(mode == "closed"), bn_rate_after_net=str(g["rate_test_after_net_reads"]),
                bn_fixed_factor=(float(cfg["eval"]["fixed_factor"]) if mode == "fixed" else None),
                bn_arm_words=arm_words(mode, cfg))
    K.DIAG_ARMS[ARM] = dict(net=True, cases=tuple(labels), opts=opts, zero_mean=False, scheme="rhem4", baseline="A",
                            expect=dict(G._EXPECT, **{"f3.piece_floor_reads": "D"}), il={"il_gate": "on"}, floor="D",
                            words=arm_words(mode, cfg))
    if ARM not in G.IL_ARMS:
        G.IL_ARMS = tuple(G.IL_ARMS) + (ARM,)
    import nof                                            # ARMS built now, with BN
    nof.ARMS[ARM]["substep_net"] = "off" if str(g["G5_level"]) == "full" else "on"
    BOX["substep_net"] = nof.ARMS[ARM]["substep_net"]

    rb0 = G._rebind_scheme

    def _rebind_scheme():
        from integrators.scheme import rhem4 as R4
        from integrators.scheme import rhem5 as R5
        if getattr(R4.RHEM4, "__name__", "") == "RHEM6":
            return R5
        R5m = rb0()
        if "RHEM6" not in BOX:
            BOX["RHEM6"] = BG.make_class(R5m)
        R4.RHEM4 = BOX["RHEM6"]
        return R5m
    G._rebind_scheme = _rebind_scheme

    ih0 = G.install_hooks

    def install_hooks():
        bsc_pre = K.build_scheme_class                   # below il_gen's own (its RHEM5 name check is replaced)
        ih0()

        def build_scheme_class(orig, cls, R3, *a, **kw):
            sch = bsc_pre(orig, cls, R3, *a, **kw)
            G.ST["case"] = a[0] if a else kw.get("case")
            if type(sch).__name__ != "RHEM6" or not getattr(sch, "nzm_installed", False):
                raise RuntimeError("bn_run: built %s (projection %s); wanted RHEM6 with the projection" % (
                    type(sch).__name__, getattr(sch, "nzm_installed", False)))
            try:
                BOX["c1"] = sch.bn_record(BOX["substep_net"])      # C1: raises C1Abort on a mismatch
            except BG.C1Abort as ex:
                BOX["err"] = "C1 ABORT: %s" % ex
                raise
            BOX["sch"] = sch
            print("[bn_run] C1 settings: %s" % json.dumps(BOX["c1"], default=str)[:2000], flush=True)
            return sch
        K.build_scheme_class = build_scheme_class
    G.install_hooks = install_hooks

    ac0 = G._arm_checks

    def _arm_checks(sch):
        if G.ST.get("arm") != ARM:
            return ac0(sch)
        out = {k: dict(live=sch.il.get(k), want=v, ok=sch.il.get(k) == v) for k, v in K.DIAG_ARMS[ARM]["il"].items()}
        out["class_rhem6"] = dict(live=type(sch).__name__, want="RHEM6", ok=type(sch).__name__ == "RHEM6")
        out["c1"] = dict(live=bool((BOX.get("c1") or {}).get("ok", BOX.get("mode") == "closed")), want=True,
                         ok=bool((BOX.get("c1") or {}).get("ok", BOX.get("mode") == "closed")))
        out["stop_reads"] = dict(live=sch.o.get("v3_net_stop_reads"), want="D", ok=sch.o.get("v3_net_stop_reads") == "D")
        return out
    G._arm_checks = _arm_checks
    return G


def write_record(rc):
    import il_gen as G
    d = G.ST.get("arm_dir")
    sch = BOX.get("sch")
    rec = dict(mode=BOX["mode"], rc=rc, err=BOX.get("err"), c1=BOX.get("c1"), substep_net=BOX.get("substep_net"),
               counters=(dict(sch.bncnt) if sch is not None else None),
               g6_closed_passes=(list(sch.bn_g6_log) if sch is not None else None),
               written=time.strftime("%F %T"))
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "bn_gate_record.json"), "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
    print("[bn_run] record: mode %s rc %s counters %s err %s" % (rec["mode"], rc, rec["counters"], rec["err"]),
          flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cfgp = pop_opt(argv, "--bn-config")
    mode = pop_opt(argv, "--bn-mode")
    record = pop_opt(argv, "--bn-record", flag=True)
    if cfgp is None or mode not in ("closed", "net", "fixed"):
        print("bn_run: --bn-config CFG --bn-mode closed|net|fixed required", flush=True)
        return 2
    cfg = json.load(open(cfgp))
    BOX["mode"] = mode
    if not record:
        os.environ["IL_REC_OFF"] = "1"
    case = pop_opt(list(argv), "--case")
    import cs_case as CC
    labels = sorted(set(CC.CASES) | set(v for fl in cfg["case_labels"].values() if isinstance(fl, dict)
                                        for v in fl.values()))
    register(cfg, mode, labels)
    import il_net
    il_net.activate()                                     # cin-26 nets (il_gen does this for IL2 only)
    argv = [x if x != "--arm" else x for x in argv]
    if "--arm" not in argv:
        argv += ["--arm", ARM]
    rc = 1
    try:
        if case in CC.CASES:
            import cs_solver
            rc = cs_solver.main(["HERMES"] + argv)
        else:
            import wp_solver
            rc = wp_solver.main(["HERMES"] + argv)
    finally:
        write_record(rc)
    if BOX.get("err"):
        return max(int(rc or 0), 7)
    return rc


if __name__ == "__main__":
    sys.exit(main())
