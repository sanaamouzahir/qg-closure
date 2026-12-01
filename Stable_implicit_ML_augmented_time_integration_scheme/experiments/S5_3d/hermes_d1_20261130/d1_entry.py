"""d1_entry.py -- child entry of job D1 for TGC_64 only (TO_LANE_032 rule g).  New file; no existing file is edited.

TGC_64 (conduction-dominated Taylor-Green, kappa(T) = 1.242 T^3: the parent case of hl_driver, hermlocked3d/run_1) is
run by hl_driver.run (CASES7['TGC_64'], new=True: ltj job 'hl' wired from LTJ_CASE_ROOT).  bn_lock_run.run sends a case
to hl_driver.run only when it is listed in bn_lock_run.WP_CASES ('TGVL_64', 'KHr_64'); every other label goes to
hl_job10.run_cs (cs_solver, the cs_case labels), which does not know TGC_64.  This entry adds 'TGC_64' to
bn_lock_run.WP_CASES IN MEMORY, in the child process, right after bn_lock_run's own body ran -- the mechanism of
bn_khk.py's cs_case hook (a meta-path finder; sys.path order and import order stay those of `python SCRIPT`).
bn_lock_run.py on disk is unchanged; no solver file is touched.

    <jax py> -B d1_entry.py SCRIPT [ARGS...]      SCRIPT run as __main__ with the routing installed
        SCRIPT = bn_lock_run.py   : the module is imported, routed, and its main(ARGS) called (run as __main__ its
                                    WP_CASES would live in the __main__ namespace, out of the hook's reach)
        any other script          : the hook is installed, then runpy.run_path(SCRIPT, run_name='__main__')
                                    (v2_stageb.py gen and t2_prep.py case import bn_lock_run inside their functions)
An interrupted run folder (env BN_KHK_FRESH_DIR, set by d1_job for the census runs) is moved aside, kept, before the
rerun: bn_khk.fresh_dir, imported, unchanged."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
TGC = "TGC_64"


def route(BL):
    """bn_lock_run.WP_CASES += ('TGC_64',) in memory (idempotent)"""
    if TGC not in tuple(BL.WP_CASES):
        BL.WP_CASES = tuple(BL.WP_CASES) + (TGC,)
    os.environ["D1_TGC_ROUTED"] = "1"
    return BL.WP_CASES


class _LockRunHook(object):
    """meta-path finder: when bn_lock_run is first imported it is loaded by the normal finders and routed right after
    its body ran (bn_khk._CsCaseHook's mechanism, for another module)"""

    def find_spec(self, name, path=None, target=None):
        if name != "bn_lock_run":
            return None
        import importlib.util
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        ex0 = spec.loader.exec_module

        def exec_module(mod):
            ex0(mod)
            route(mod)
        spec.loader.exec_module = exec_module
        return spec


def install_hook():
    if "bn_lock_run" in sys.modules:
        route(sys.modules["bn_lock_run"])
    else:
        sys.meta_path.insert(0, _LockRunHook())


def _bn_khk():
    if BNV not in sys.path:
        sys.path.append(BNV)                                 # appended: the script's own path logic stays first
    import bn_khk as BK                                      # stdlib imports only at module level
    return BK


def entry(argv):
    import runpy
    script = os.path.abspath(argv[0])
    sys.argv = [script] + list(argv[1:])
    sys.path[0] = os.path.dirname(script)                    # as `python SCRIPT` sets it
    BK = _bn_khk()
    BK.fresh_dir()
    rc = 0
    try:
        if os.path.basename(script) == "bn_lock_run.py":
            import bn_lock_run as BL
            route(BL)
            rc = BL.main(list(argv[1:]))
        else:
            install_hook()
            runpy.run_path(script, run_name="__main__")
    except SystemExit as ex:
        rc = ex.code if isinstance(ex.code, int) else (0 if ex.code is None else 1)
    BK.final_mark(rc, os.path.basename(script))
    return 0 if rc is None else rc


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: d1_entry.py SCRIPT [ARGS...]")
    sys.exit(entry(sys.argv[1:]))
