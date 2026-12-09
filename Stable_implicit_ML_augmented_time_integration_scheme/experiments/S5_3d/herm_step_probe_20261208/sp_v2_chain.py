"""sp_v2_chain.py -- the v2 Taylor-Green cases (TRAINING_DATA_SPEC_v2) wired into the SAME production build and march
chains as the present cases, in memory, in THIS process only (tg2_chain, lk_chain, cs_case, ljc: unchanged on disk).
The case set comes from a registry file (env SP_V2_REG: {label: {dim, N, law, coef}}) written by sp_v2_job; every
development of a case is its own label.
  2-D  tg2_chain.apply() + the registry's 2-D labels in tg2_chain.cases / lk_chain.cases (the same entry shape as
       tg2_chain.all_cases: flow TG2, kappa0 = chi = the coefficient, N, lk, tg2) + lk_phys.GRIDS_SWEEP += their N
       -> the build is lk_chain setup (u(0) -> RK3 spin-up to t0 1.2 via cs_case.spinup_adaptive -> h_RK3, W) and
       cs_ltj ref, exactly the tg2 path; the march is bn_lock_run through lk_chain.entry.
  3-D  cs_case.CASES += the registry's 3-D labels (flow TGV, kappa0 = the coefficient): cs_case.py setup (the TGVL_64
       parent verbatim except the conductivity, u(0) -> adaptive RK3 spin-up to t0 1.2) and cs_ltj ref, exactly the
       cs16 path that built TGVk0p2_64; the march is bn_lock_run (hl_job10.run_cs -> cs_solver).
  law  for the label named by this process's `--case` argument: kappa0 T^3 -> nothing (the case JSON's own CUSTOM
       law, coefficient = the label's); kappa0 rho / constant -> sp_tg_law.wire(law, coef, dim, relax_h=False) BEFORE
       any operator exists: the spin-up, the reference and every HERM run of the case see the same law.
Commands:
    sp_v2_chain.py entry SCRIPT ARGS...           2-D: lk_chain.entry; 3-D: run SCRIPT as __main__ (x64 env first)
    sp_v2_chain.py setup --case L --root R        2-D: lk_chain setup; 3-D: cs_case.py setup
    sp_v2_chain.py labels                         the registry as this process sees it"""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
TGD = os.path.join(S5, "big1_tgv2d_20261203")
LKD = os.path.join(S5, "lecoanet_kh2d")
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
STATE = {"applied": False, "law": None}


def registry():
    p = os.environ.get("SP_V2_REG")
    if not p:
        return {}
    with open(p) as fh:
        return json.load(fh)


def case_arg(argv):
    for i, x in enumerate(argv):
        if x == "--case" and i + 1 < len(argv):
            return argv[i + 1]
    return None


def apply(argv=None):
    if STATE["applied"]:
        return STATE
    reg = registry()
    if HERE not in sys.path:
        sys.path.insert(1, HERE)
    if os.path.join(S5, "code") not in sys.path:
        sys.path.insert(1, os.path.join(S5, "code"))
    two = {lab: r for lab, r in reg.items() if int(r["dim"]) == 2}
    three = {lab: r for lab, r in reg.items() if int(r["dim"]) == 3}
    if two:
        for _d in (LKD, TGD):
            if _d not in sys.path[1:]:
                sys.path.insert(1, _d)
        import tg2_chain as TCH
        import lk_chain as LKC
        import lk_phys as PH
        TCH.apply()
        c0 = TCH.cases
        extra = {lab: dict(flow="TG2", kappa0=float(r["coef"]), chi=float(r["coef"]), N=int(r["N"]), lk=True, tg2=True,
                           split="FIT", lk_phys_label="TG2_%d_%s" % (int(r["N"]), lab), sp_v2_law=r["law"])
                 for lab, r in two.items()}

        def cases():
            c = c0()
            c.update(extra)
            return c
        TCH.cases = cases
        LKC.cases = cases
        PH.GRIDS_SWEEP = tuple(sorted(set(PH.GRIDS_SWEEP) | {int(r["N"]) for r in two.values()}))
    if three:
        if CS16 not in sys.path:
            sys.path.insert(1, CS16)
        import cs_case as CC
        for lab, r in three.items():
            old = CC.CASES.get(lab)
            if old is not None and not old.get("sp_v2"):
                raise SystemExit("sp_v2_chain: %s already a cs_case label %s" % (lab, old))
            CC.CASES[lab] = dict(flow="TGV", kappa0=float(r["coef"]), sp_v2=True, sp_v2_law=r["law"])
    lab = case_arg(sys.argv if argv is None else argv)
    if lab in reg and reg[lab]["law"] != "t3":
        import sp_tg_law as LW
        LW.wire(reg[lab]["law"], float(reg[lab]["coef"]), int(reg[lab]["dim"]), relax_h=False)
        STATE["law"] = dict(label=lab, law=reg[lab]["law"], coef=float(reg[lab]["coef"]))
    STATE.update(applied=True, n2=len(two), n3=len(three), case=lab)
    return STATE


def dim_of(argv):
    lab = case_arg(argv)
    reg = registry()
    if lab in reg:
        return int(reg[lab]["dim"])
    return 2 if (lab or "").startswith("TG2") else 3


def entry3(argv):
    """3-D child: SCRIPT as __main__ (bn_khk.entry's pattern), float64 before jax"""
    os.environ["JAX_ENABLE_X64"] = "1"
    script = os.path.abspath(argv[0])
    sys.argv = [script] + list(argv[1:])
    sys.path[0] = os.path.dirname(script)
    rc = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as ex:
        rc = ex.code if isinstance(ex.code, int) else (0 if ex.code is None else 1)
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "labels":
        print(json.dumps(registry(), indent=1))
        return 0
    cmd, rest = argv[0], argv[1:]
    d = dim_of(rest)
    apply(rest)
    if d == 2:
        import lk_chain as LKC
        return LKC.main(argv)                       # entry / setup / spinsmoke, the tg2 path
    if cmd == "entry":
        return entry3(rest)
    if cmd == "setup":
        os.environ["JAX_ENABLE_X64"] = "1"
        import cs_case as CC
        return CC.main(["setup"] + rest)            # the cs16 build of TGVk0p2_64, unchanged
    raise SystemExit("sp_v2_chain: unknown command %r" % cmd)


if __name__ == "__main__":
    sys.exit(main())
