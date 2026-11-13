"""truth_run_gate_record.py -- truth_run.py (UNCHANGED) with sfc.install_smooth_flux's verify gate in RECORD-ONLY mode.

Sanaa 13 Nov 2026 (approved): the two TGC 256^3 tasks were refused at setup by sfc.Refused "smooth flux patch not active
(rel change of f 7.56e-10, J v 7.81e-11 ...)".  A FALSE refusal: the patch IS applied; the gate's relative change at the
smooth start state shrinks as h^5 (7.4e-7 at 64^3, 2.4e-8 at 128^3, 7.56e-10 at 256^3) and J v fell under the gate's fixed
1e-10 cutoff.  Every other campaign process installs the patch with verify=False.
What this wrapper does, in THIS process only (sfc.py, grid_study.py and truth_run.py are not edited):
  * sfc.install_smooth_flux is replaced by install_record_only, which calls the ORIGINAL (verify as asked by the caller,
    i.e. True from grid_study.build).  When the original passes, its record is returned unchanged + the fields below.
    When it raises Refused "smooth flux patch not active (...)" with finite True, the numbers of the message are recorded
    and the run continues.  Any other Refused, and a non-finite f, still refuse.
  * INDEPENDENT proof that the patch is installed (so a truly missing patch still fails): the instance's
    _solve_riemann_problem_xi_single_phase must be an instance attribute whose code object IS sfc.soft_flux's inner
    function (function identity of the code object), with .d == d, and riemann_solver._sfc_d == d.  Otherwise Refused.
  * grid_study.build's own check (rel change of the problem's f > 1e-10) stays active, untouched.
  * the record (gate numbers, outcome, identity proof) goes into the dict build() stores as run_info.json["flux"].
    python -B truth_run_gate_record.py run --case TGC --N 256 --out OUT [every truth_run.py option]
    python -B truth_run_gate_record.py selftest      (CPU: real modules, TGC 64^3 build; see selftest())
"""
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

GATE_NOTE = ("record-only (Sanaa 13 Nov 2026): sfc's fixed 1e-10 cutoff on the relative change of f and J v at the "
             "smooth start state; the change shrinks as h^5 (7.4e-7 at 64^3, 2.4e-8 at 128^3, 7.56e-10 at 256^3), so at "
             "256^3 J v falls under the cutoff although the patch is applied.  Installation is proven instead by function "
             "identity (patch_identity); grid_study.build's own f check stays active")
_MSG = re.compile(r"smooth flux patch not active \(rel change of f (\S+), J v (\S+), hvp (\S+), finite (\S+)\)")
_STATE = {}


def _num(s):
    return None if s == "None" else float(s)


def patch_identity(sfc, rsol, d):
    """the independent check: is sfc's smooth flux the instance's single-phase Riemann solve, with this d?"""
    lf_code = sfc.soft_flux(None, 1.4, 0.0, None).__code__          # the code object every soft_flux closure shares
    fn = vars(rsol).get("_solve_riemann_problem_xi_single_phase")
    fd = getattr(fn, "d", None)
    sd = getattr(rsol, "_sfc_d", None)
    rec = dict(instance_attribute=fn is not None,
               code_is_sfc_soft_flux=bool(fn is not None and getattr(fn, "__code__", None) is lf_code),
               code_name=getattr(getattr(fn, "__code__", None), "co_qualname",
                                 getattr(getattr(fn, "__code__", None), "co_name", None)),
               flux_d=fd, solver_sfc_d=sd, d_expected=float(d))
    rec["installed"] = bool(rec["instance_attribute"] and rec["code_is_sfc_soft_flux"] and fd is not None and sd is not None
                            and float(fd) == float(d) and float(sd) == float(d))
    return rec


def make_record_only(sfc):
    orig = sfc.install_smooth_flux

    def install_record_only(case, jax, jnp, d, u_at, verify=True):
        rsol = case.cx.ops.RC.ss.convective_flux_solver.riemann_solver
        msg = None
        try:
            info = orig(case, jax, jnp, d, u_at, verify=verify)
            outcome = "passed" if verify else "not run (verify False)"
        except sfc.Refused as ex:
            msg = str(ex)
            m = _MSG.search(msg)
            if m is None:                                   # any other refusal (e.g. already installed) still refuses
                raise
            if m.group(4) != "True":                        # a non-finite f still refuses
                raise
            info = dict(riemann_solver_class=type(rsol).__name__, d=float(d), d_repr=repr(float(d)),
                        gamma=float(case.cx.gas[0]), rel_change_of_f=_num(m.group(1)), rel_change_of_jv=_num(m.group(2)),
                        rel_change_of_hvp=_num(m.group(3)), finite=True, rule=getattr(sfc, "RULE_FLUX", None),
                        source="sfc.install_smooth_flux (unchanged), its Refused message parsed (3 significant digits)")
            outcome = "would refuse (cutoff 1e-10): RECORDED, run continues"
        pid = patch_identity(sfc, rsol, d)
        if not pid["installed"]:
            raise sfc.Refused("record-only wrapper: smooth flux NOT installed (identity check %r; gate message %r)" % (
                pid, msg))
        info = dict(info)
        info.update(verify_gate_mode="record-only", verify_gate_outcome=outcome, verify_gate_message=msg,
                    verify_gate_cutoff=1e-10, verify_gate_note=GATE_NOTE, patch_identity=pid,
                    wrapper=os.path.abspath(__file__))
        _STATE["last"] = info
        print("[gate_record] %s; f %s, J v %s; identity %s" % (outcome, info.get("rel_change_of_f"),
                                                              info.get("rel_change_of_jv"), pid["installed"]), flush=True)
        return info
    install_record_only.original = orig
    return install_record_only


def _solve_tol_from(argv):
    for i, x in enumerate(argv):
        if x == "--solve-tol" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--solve-tol="):
            return x.split("=", 1)[1]
    return None


def install():
    import sfc                                   # FIRST, before jax (as truth_run.main / grid_study.main)
    if not getattr(sfc.install_smooth_flux, "original", None):
        sfc.install_smooth_flux = make_record_only(sfc)
    return sfc


def selftest():
    """CPU, real modules: (1) TGC 64^3 build through the wrapper (gate passes; record in info['flux']); (2) the REFUSED
    path of the real sfc gate on a uniform state (f = 0 -> rel change nan -> Refused with finite True) -> recorded and the
    identity proof holds; (3) identity proof on an UNPATCHED fresh context -> not installed; (4) a non-finite state
    still refuses."""
    sfc = install()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import tempfile
    import grid_study as gs
    import ctx16
    work = tempfile.mkdtemp(prefix="gate_record_selftest_")
    bad = []
    cx, prob, info = gs.build("TGC", 64, work)
    fl = info["flux"]
    print("[selftest] (1) build TGC 64: outcome %s f %.3g jv %.3g identity %s" % (
        fl["verify_gate_outcome"], fl["rel_change_of_f"], fl["rel_change_of_jv"], fl["patch_identity"]["installed"]))
    if fl["verify_gate_outcome"] != "passed" or not fl["patch_identity"]["installed"]:
        bad.append("(1)")
    # (2) + (3): a fresh, UNPATCHED context (same registration grid_study.build made)
    cx2 = ctx16.make_ctx("GS_TGC", 64)
    rsol2 = cx2.ops.RC.ss.convective_flux_solver.riemann_solver
    pid0 = patch_identity(sfc, rsol2, gs.D_RECORD["TGC"])
    print("[selftest] (3) unpatched context: installed %s (%r)" % (pid0["installed"], pid0))
    if pid0["installed"]:
        bad.append("(3)")
    # (2) the wrapper's RECORD path on real modules: a stand-in for the original that installs the REAL patch (the
    #     unchanged sfc function, verify False) and then raises the REAL 28861220 refusal message (the real gate cannot
    #     be driven under its 1e-10 cutoff at 64^3: on a uniform state f = 0 and sfc divides by a python float 0).
    #     (2b) the same with finite False must still refuse.
    import types

    def stand_in(finite):
        def fake(case, jax_, jnp_, d, u_at, verify=True):
            sfc.install_smooth_flux.original(case, jax_, jnp_, d, u_at, verify=False)
            raise sfc.Refused("smooth flux patch not active (rel change of f 7.56e-10, J v 7.81e-11, hvp None, "
                              "finite %s)" % finite)
        return types.SimpleNamespace(install_smooth_flux=fake, Refused=sfc.Refused, soft_flux=sfc.soft_flux,
                                     RULE_FLUX=getattr(sfc, "RULE_FLUX", None))
    pr2 = gs._Prob(cx2, cx2.norm_weights)
    try:
        rec = make_record_only(stand_in(True))(gs._Shim(cx2, pr2), jax, jnp, gs.D_RECORD["TGC"], cx2.S.u, verify=True)
        print("[selftest] (2) real refusal message: outcome %s f %r jv %r identity %s" % (
            rec["verify_gate_outcome"], rec["rel_change_of_f"], rec["rel_change_of_jv"], rec["patch_identity"]))
        if (not rec["verify_gate_outcome"].startswith("would refuse") or not rec["patch_identity"]["installed"]
                or rec["rel_change_of_jv"] != 7.81e-11):
            bad.append("(2)")
    except Exception as ex:                                  # noqa: BLE001
        print("[selftest] (2) FAILED: %s: %s" % (type(ex).__name__, ex))
        bad.append("(2) raised")
    cx2b = ctx16.make_ctx("GS_TGC", 64)
    pr2b = gs._Prob(cx2b, cx2b.norm_weights)
    try:
        make_record_only(stand_in(False))(gs._Shim(cx2b, pr2b), jax, jnp, gs.D_RECORD["TGC"], cx2b.S.u, verify=True)
        print("[selftest] (2b) finite False: NOT refused")
        bad.append("(2b)")
    except sfc.Refused as ex:
        print("[selftest] (2b) finite False: refused as required: %s" % ex)
    # (2c) identity proof false -> Refused even when the gate message is the record-only one: a stand-in that installs
    #      NOTHING and raises the 256^3 message
    cx2c = ctx16.make_ctx("GS_TGC", 64)
    pr2c = gs._Prob(cx2c, cx2c.norm_weights)

    def fake_none(case, jax_, jnp_, d, u_at, verify=True):
        raise sfc.Refused("smooth flux patch not active (rel change of f 7.56e-10, J v 7.81e-11, hvp None, finite True)")
    ns = types.SimpleNamespace(install_smooth_flux=fake_none, Refused=sfc.Refused, soft_flux=sfc.soft_flux)
    try:
        make_record_only(ns)(gs._Shim(cx2c, pr2c), jax, jnp, gs.D_RECORD["TGC"], cx2c.S.u, verify=True)
        print("[selftest] (2c) missing patch: NOT refused")
        bad.append("(2c)")
    except sfc.Refused as ex:
        print("[selftest] (2c) missing patch: refused as required: %s" % str(ex)[:160])
    # (4) the real gate on a non-finite state (third fresh context) still stops
    cx3 = ctx16.make_ctx("GS_TGC", 64)
    pr3 = gs._Prob(cx3, cx3.norm_weights)
    nanu = jnp.asarray(cx3.S.u).at[0, 0, 0, 0].set(jnp.nan)
    try:
        sfc.install_smooth_flux(gs._Shim(cx3, pr3), jax, jnp, gs.D_RECORD["TGC"], nanu, verify=True)
        print("[selftest] (4) non-finite state: NOT refused")
        bad.append("(4)")
    except sfc.Refused as ex:
        print("[selftest] (4) non-finite state: refused as required: %s" % ex)
    except Exception as ex:                                  # noqa: BLE001  stops the run too (not via the gate)
        print("[selftest] (4) non-finite state: stopped by %s: %s (not the gate's Refused)" % (type(ex).__name__, ex))
    print("SELFTEST %s %s" % ("PASS" if not bad else "FAIL", bad))
    return 0 if not bad else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    tol = _solve_tol_from(argv)
    if tol is not None:
        os.environ["S5_SOLVE_TOL"] = repr(float(tol))   # as truth_run.main, before the solver chain is imported
    if argv and argv[0] == "selftest":
        return selftest()
    install()
    import truth_run
    return truth_run.main(argv)


if __name__ == "__main__":
    sys.exit(main())
