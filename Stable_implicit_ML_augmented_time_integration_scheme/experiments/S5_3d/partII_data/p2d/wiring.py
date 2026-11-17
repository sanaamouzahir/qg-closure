"""p2d.wiring -- the production code paths this package wraps, located through the config (code.tree_root +
code.module_dirs), never by a path written here.  Nothing is re-implemented: the scheme (rhem3 / rhem4 / rhem5), the
stop rules, the features (ml3d.g7), the pricing (wp_report / rcs tables), the runners (nof / il_gen_nocap / wp_solver /
wp_cmp), the retrain recipe (il_train2) and the selection (il2_select) are imported and called.

    setup_paths(cfg)            sys.path = [tree_root] + module_dirs (wp_solver's order: the stamped tree first)
    mod(cfg, role)              the module of a role (code.modules[role] = module name), imported once
    CONTRACT                    {role: [attributes this package calls]}: wiring_check() verifies them statically (CPU,
                                no jax, no GPU) on the real modules -- the 'import and wiring checks' of the tests
"""
import importlib
import inspect
import os
import sys

# the interface of each production module that the package calls (checked by wiring_check; a missing name refuses)
CONTRACT = {
    "rhem3": ["RHEM3", "PASS_CAP", "G7_QCAP", "fac_g7", "g7_q_in", "_is_g7_net", "_is_v21_net",
              "RHEM3._step_body", "RHEM3._step_1d", "RHEM3._passes_v3", "RHEM3._v3_decide", "RHEM3._v3_net",
              "RHEM3._nn2_corr", "RHEM3._onestep_1d", "RHEM3.fixed_point_full_nk", "RHEM3.pass_map_full",
              "RHEM3._V", "RHEM3.step", "RHEM3._audit_snap"],
    "rhem4": ["RHEM4", "RHEM4._v3_net"],
    "rhem5": ["RHEM5", "RHEM5._v3_net", "RHEM5._nn2_corr", "IL_OPTIONS"],
    "ledger": ["Ledger", "vkey", "net_key"],
    "features": ["FIELDS", "N2_CHANNELS", "pass_channels"],
    "models": ["load_net", "forward", "Net"],
    "nof_core": ["build_scheme_class", "install", "PassRecorder", "FieldOps", "DIAG_ARMS", "diag_arm_opts",
                 "write_csv", "PASS_COLS", "SOLVE_COLS", "STEP_COLS"],
    "nof": ["main", "ARMS"],
    "il_gen": ["main", "K", "_extra_inputs", "install_hooks"],
    "il_gen_nocap": ["NOCAP"],
    "il_net": ["activate", "extra_raw", "extra_fields", "x_of", "standardise", "CIN0", "NEXTRA"],
    "nzm": ["ZeroMeanNet", "install", "load_net", "remove_mean", "is_stamped"],
    "wp_solver": ["main", "hook"],
    "wp_solvek": ["install", "reset", "rows", "read", "check"],
    "wp_report": ["price_keys", "fam_fits", "price_run", "price_other", "sub_ledger", "interp"],
    "wp_report6": ["front", "envelope"],
    "wp_cmp": ["main"],
    "il_train": ["gather", "list_dir_records"],
    "il_train2": ["main", "train", "parent_warm"],
    "il_train3": ["I2"],
    "g10p": ["wire", "make_scheme"],
    "n2v2_train": ["x_of", "solver_weights"],
    "il2_select": ["main", "summ"],
    "trace_pool": ["resolve"],
}


def setup_paths(cfg):
    tree = cfg.get("code.tree_root")
    if not os.path.isdir(tree):
        from .config import Refused
        raise Refused("code.tree_root %s is not a directory" % tree)
    dirs = [os.path.join(tree, d) for d in cfg.get_list("code.module_dirs")]
    for d in dirs:
        if not os.path.isdir(d):
            from .config import Refused
            raise Refused("code.module_dirs entry %s does not exist under the tree" % d)
    for d in reversed(dirs):
        if d not in sys.path:
            sys.path.insert(1, d)
    while tree in sys.path:
        sys.path.remove(tree)
    sys.path.insert(0, tree)
    return tree, dirs


def mod(cfg, role):
    name = cfg.get("code.modules.%s" % role)
    return importlib.import_module(name)


def _resolve_attr(m, dotted):
    obj = m
    for p in dotted.split("."):
        obj = getattr(obj, p)
    return obj


def wiring_check(cfg, roles=None, import_ok=None):
    """{role: (ok, problems)} for every CONTRACT role named in code.modules (or `roles`): the module imports (no jax
    needed at import for every listed module: checked on the laptop) and has every attribute this package calls"""
    setup_paths(cfg)
    out = {}
    for role in roles or sorted(CONTRACT):
        if not cfg.has("code.modules.%s" % role):
            out[role] = (False, ["code.modules.%s not configured" % role])
            continue
        probs = []
        try:
            m = mod(cfg, role)
        except Exception as ex:                          # noqa: BLE001
            out[role] = (False, ["import %s failed: %s: %s" % (cfg.get("code.modules.%s" % role), type(ex).__name__,
                                                                  str(ex)[:200])])
            continue
        for a in CONTRACT[role]:
            try:
                _resolve_attr(m, a)
            except AttributeError:
                probs.append("missing %s" % a)
        out[role] = (not probs, probs)
    return out


def signature_of(cfg, role, attr):
    return str(inspect.signature(_resolve_attr(mod(cfg, role), attr)))


def import_obj(spec):
    """'package.module:Name' -> the object"""
    if ":" not in spec:
        from .config import Refused
        raise Refused("class spec %r: module:Name" % spec)
    m, n = spec.split(":", 1)
    return _resolve_attr(importlib.import_module(m), n)
