"""E35 (spec/E35_spec.md v1) laptop bootstrap: the E31 Stage-0 runner (E31_lock_scheme/code/e31_run.py, imported READ-ONLY,
never modified) on the laptop CPU, float64, with every output path redirected into experiments/E35_robustness_cost_arms.

Pattern of X1 code/x1_run.bootstrap and L1 code/l1_common.bootstrap (both validated against GPU cells):
  * CPU JAX, x64 asserted, synchronous dispatch (peak memory), below-normal priority, a configurable core set;
  * JAX-Fluids = the stock commit on PYTHONPATH (C:/Users/mouza/u1reg/stock/src, 819edcd, as L1; ORCD runs stock): asserted
    unless E35_ALLOW_ANY_JF=1, because the WENO5-Z arm and the limiter arms (R10) use the stock limiter / WENO code;
  * every e31_run / e26_gpu output path -> E35 data/ or results/ (nothing is written into E31, L1 or X1);
  * the state registry searches E35 data/exp first, then the read-only copies already on the laptop (L1, X1 data/exp);
  * the references (short marches only) are searched in E35 data/ref first, then X1 data/ref (same f: linear upwind-5);
  * the two L40S-only timing assertions -> CPU record (timing only; the step does not read them).
base_install() then installs the Stage-0 scheme in the order of e31_run.run_entry (setup_process, make_ctx31,
O._capture, forbid_rk3, stall2g_install, install_ramp_predictor, O.install_set, OG.heat_form_install), with two hook
points for the arms: pre_ctx (before the context is built: R10's limiter mode) and post_base (classes / wrappers that
must be in place before step_setup builds the step class).
"""
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E35 = os.path.dirname(HERE)
EXP = os.path.dirname(E35)
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
E31RES = os.path.join(EXP, "E31_lock_scheme", "results")
L1C = os.path.join(EXP, "L1_continuous_limiter", "code")
E33C = os.path.join(EXP, "E33_additional_elements", "code")
DATA = os.path.join(E35, "data")
RESULTS = os.path.join(E35, "results")
STEPDIR = os.path.join(DATA, "steps")              # saved steps (inputs of the failing / control steps)
STATE_ROOTS = [os.path.join(DATA, "exp"),
               os.path.join(EXP, "L1_continuous_limiter", "data", "exp"),
               os.path.join(EXP, "X1_autonomous_improvements", "data", "exp")]
REF_ROOTS = [os.path.join(DATA, "ref"), os.path.join(EXP, "X1_autonomous_improvements", "data", "ref")]
HOT_ROOTS = [os.path.join(DATA, "exp", "trackD_states")]
STOCK_JF = os.path.normcase(os.path.join("u1reg", "stock", "src"))

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("E31_LANE", "S")             # e31_run asserts a lane name at import; every path is redirected
for _k in ("E15_GUARD_S", "E12_GUARD_S"):
    os.environ.setdefault(_k, "1e9")
for _k in ("E15_JOB_T0", "E12_JOB_T0"):
    os.environ.setdefault(_k, str(time.time()))

LOGF = {"path": None}
REFKEY = {"TGVL_64": "TGV64", "TGVm_64": "TGVm_64", "TGVL_128": "TGV128", "KHm_64": "KHm_64", "KHr_64": "KHr_64",
          "SLABprm_64": "SLABprm_64", "BLOBcm_64": "BLOBcm_64_lin", "B2_64": "B2_64_lin", "H1_128": "H1_128",
          "Q1a_128": "Q1a_128", "HOT_64": "HOT_64"}


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    print(line, flush=True)
    if LOGF["path"]:
        os.makedirs(os.path.dirname(LOGF["path"]), exist_ok=True)
        with open(LOGF["path"], "a") as fh:
            fh.write(line + "\n")


def set_cpu_policy():
    """Below-normal priority; cores 0 .. n-1-E35_SPARE (default spare 2).  E35 runs only when no L-A / X1 cell runs."""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        n = psutil.cpu_count()
        spare = int(os.environ.get("E35_SPARE", "2"))
        cores = list(range(max(1, n - spare)))
        p.cpu_affinity(cores)
        return {"priority": "below_normal", "cores": cores}
    except Exception as ex:                      # noqa: BLE001
        return {"error": repr(ex)}


def peak_rss_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2 ** 30
    except Exception:                             # noqa: BLE001
        return None


def free_ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except Exception:                             # noqa: BLE001
        return None


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def code_shas():
    out = {}
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            out[f] = sha_file(os.path.join(HERE, f))
    out["e31_run.py"] = sha_file(os.path.join(E31C, "e31_run.py"))
    return out


def jsonable(o):
    import numpy as np
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if hasattr(o, "shape") and getattr(o, "shape", None) == ():
        o = float(o)
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", newline="\n") as fh:
        json.dump(jsonable(obj), fh, indent=1)
    os.replace(tmp, path)


def find_state_dir(state, grid, source=None):
    for root in STATE_ROOTS:
        for sub in ("cost_step_count_run_stats", "E4_followups"):
            d = os.path.join(root, sub, "states", "%s_%d" % (state, grid))
            if os.path.isdir(d):
                return d
    return None


def find_ref(key, c):
    for root in REF_ROOTS:
        p = os.path.join(root, key, "h4_%06d.npy" % int(round(c)))
        if os.path.exists(p):
            return p
    return None


def bootstrap(tag, hot=False):
    """Imports + redirects + CPU patches.  Returns the e31_run module (R31)."""
    LOGF["path"] = os.path.join(E35, "logs", tag + ".log")
    cpu = set_cpu_policy()
    if E31C not in sys.path:
        sys.path.insert(0, E31C)
    import e31_run as R31                        # sets the deterministic flag before jax; imports o1_gate (no jax yet)
    Z, F, GB, O, OG = R31.Z, R31.F, R31.GB, R31.O, R31.OG
    red31 = {"RES": os.path.join(DATA, "e31"), "LRES": os.path.join(DATA, "e31"),
             "ENT": os.path.join(DATA, "e31", "entries"), "STEPS": os.path.join(DATA, "e31", "steps"),
             "LOGS": os.path.join(E35, "logs"), "POOL": os.path.join(DATA, "pool"),
             "STATES": os.path.join(DATA, "e31", "states")}
    for k, v in red31.items():
        setattr(R31, k, v)
    R31.log = log
    redz = {"RES": os.path.join(DATA, "z"), "ENT": os.path.join(DATA, "z", "entries"),
            "STEPS": os.path.join(DATA, "z", "steps"), "SLICES": os.path.join(DATA, "z", "slices"),
            "LOGS": os.path.join(E35, "logs"), "POOL": os.path.join(DATA, "pool"),
            "REFDIR": os.path.join(DATA, "unused_refdir"), "CKPT": os.path.join(DATA, "z", "ckpt")}
    for k, v in redz.items():
        setattr(Z, k, v)
    Z.bind()
    for m in (Z, OG, O, R31.A4):
        m.log = log
    Z._imports(bool(hot))
    for k, v in redz.items():
        setattr(Z, k, v)
    Z.bind()
    Z.log = log
    OG.log = O.log = log
    import jax
    assert jax.devices()[0].platform == "cpu"
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    assert jax.config.read("jax_enable_x64")
    import jaxfluids
    jf = os.path.normcase(os.path.abspath(jaxfluids.__file__))
    if os.environ.get("E35_ALLOW_ANY_JF") != "1":
        assert STOCK_JF in jf, ("E35: set PYTHONPATH=C:\\Users\\mouza\\u1reg\\stock\\src (stock JAX-Fluids 819edcd)", jf)
    # state registry: search the E35 copies first, then L1 / X1 copies (all read-only data)
    import e6_state as ST
    ST.STATES.setdefault("SLABprm", {"source": "e4", "limiters": "on", "heater": False})
    orig_sd = ST.state_dir

    def state_dir(state, grid):
        d = find_state_dir(state, grid)
        return d if d is not None else orig_sd(state, grid)
    ST.state_dir = state_dir
    if hot:
        for r in HOT_ROOTS:
            if os.path.isdir(os.path.join(r, "HOTCOND_64")):
                Z.G.HOT_STATES = r
    for modname in ("e2_common", "kb_common"):
        mod = sys.modules.get(modname)
        if mod is not None and hasattr(mod, "assert_l40s"):
            mod.assert_l40s = lambda: "cpu (E35 laptop)"

    def ref_path(case, c):
        if c is None or abs(c - round(c)) > 1e-9 or R31.RUN["recon"] != "UPWIND5":
            return None                                   # never an error against another f
        return find_ref(REFKEY.get(case, case), c)
    R31.ref_path = ref_path

    def refs():
        return {c: {"dir": "E35 search %s" % REF_ROOTS, "key": k, "recon": "UPWIND5",
                    "src": "E31 RK3 h/4 reference, local copy"} for c, k in REFKEY.items()}
    R31.refs = refs
    R31.REFMODE["legacy"] = False
    R31._e35_cpu = cpu
    R31._e35_jf = jf
    return R31


def base_install(R31, case, recon="linear", setname=None, pre_ctx=None, post_base=None, forbid=True, cx_override=None):
    """Stage-0 scheme as e31_run.run_entry installs it (no GPU check).  Returns (cx, info dict)."""
    Z, F, GB, O, OG = R31.Z, R31.F, R31.GB, R31.O, R31.OG
    fam = R31.CASES31[case]["fam"]
    cs = Z.CASES[case]
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, cs["fam"], band=False)
    assert GB.BAND["on"] is False, GB.BAND
    assert GB.GUARD["c"] == R31.GUARD_C[fam] and GB.GUARD["theta_clause"] is False, GB.GUARD
    if cs.get("hot"):
        Z.X.CONF["heater"] = dict(Z.X.CONF["heater"], items=R31.GD.e1_items("heater"), e10_variant="V135")
    R31.RUN["recon"] = R31.RECON_ARMS[recon]
    if pre_ctx is not None:
        pre_ctx()
    if cx_override is None:
        cx = R31.make_ctx31(case)
    else:                                               # unit tests only: the 8^3 E8b toy context
        cx = cx_override
        R31.Z.X.CX = cx
    O._capture()
    if forbid:                                          # off only for the R10 one-step RK3 reference job
        R31.forbid_rk3(cx)
    R31.stall2g_install()
    R31.install_ramp_predictor()
    setname = setname or R31.SET
    info = O.install_set(setname)
    hf = OG.heat_form_install()
    assert hf == "T", hf
    out = {"set": setname, "heat_form": hf, "set_info": info, "recon": R31.RUN["recon"], "family": fam}
    if post_base is not None:
        out["arms"] = post_base(cx)
    return cx, out


def gpu_entry(eid):
    """The recorded GPU entry of an E31 Stage-0 cell (local synced copy), searched in lanes R, S, K."""
    fn = eid.replace("|", "__") + ".json"
    for lane in ("R", "S", "K"):
        p = os.path.join(E31RES, lane, "entries", fn)
        if os.path.exists(p):
            return json.load(open(p)), lane
    return None, None
