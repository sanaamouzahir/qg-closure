"""jx_entry.py -- run an EXISTING entry script of the lock stack with the J1 (HIT) labels registered first (jx_case.register:
cs_case.FLOWS / CASES in memory), so cs_wire.wire() / ltj job 'cs' wire them from their setup records.  The target runs
as __main__ with its own argv, unchanged (runpy); nothing else is patched, except, ONLY when JX_REF_SUBS is set (the
reference task), sfc's RK3 sub-steps (SUB_REF, SUB_FINE, SUB_COARSE) = the config's (8, 16, 4): the reference at h_RK3/8
with its h/16 and h/4 legs (jx_config.reference; read by ltj.build_reference_ckpt / cs_ref at call time).
    <py> -B jx_entry.py <script path> <script args ...>
Env: JX_CONFIG (default jfx_census/jx_config.json), JX_REF_SUBS 'a,b,c' (reference task only), JX_POSCOUNT_DIR /
JX_POSCOUNT_TAG (record only: jx_poscount's limiter activation counts of every right-hand side of the process)."""
import os
import runpy
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)


def ref_subs():
    v = os.environ.get("JX_REF_SUBS")
    if not v:
        return None
    a = [int(x) for x in v.split(",")]
    if len(a) != 3 or a[1] != 2 * a[0] or a[0] != 2 * a[2]:
        raise SystemExit("jx_entry: JX_REF_SUBS %r must be ref, 2 ref, ref/2" % v)
    return a


def install_ref_subs(subs):
    """sfc's sub-steps set in THIS process (after the stack is wired; cs_wire.wire is idempotent)"""
    import cs_wire
    L = cs_wire.wire()
    L.S.SUB_REF, L.S.SUB_FINE, L.S.SUB_COARSE = subs
    print("[jx_entry] reference sub-steps set: h/%d (ref), h/%d (fine), h/%d (coarse)" % tuple(subs), flush=True)


def main(argv):
    if not argv:
        raise SystemExit("usage: jx_entry.py <script> [args]")
    import jx_case
    jx_case.register()
    if os.environ.get("JX_POSCOUNT_DIR"):                # record only: positivity-limiter activation counts
        import jx_poscount
        jx_poscount.install()
    subs = ref_subs()
    if subs:
        install_ref_subs(subs)
    script = os.path.abspath(argv[0])
    d = os.path.dirname(script)
    if d not in sys.path:
        sys.path.insert(1, d)
    sys.argv = [script] + list(argv[1:])
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as ex:
        c = ex.code
        return c if isinstance(c, int) else (0 if c is None else 1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
