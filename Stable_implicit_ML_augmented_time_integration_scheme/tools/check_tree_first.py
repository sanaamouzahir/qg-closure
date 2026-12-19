"""check_tree_first.py -- static machine check for the stale-import shadow (lesson L034; audit
docs/AUDIT_stale_import_shadow_20261218.md sections 3-5 in qg-closure).

The ORCD lab venv carries `jax_fvm_parent.pth` -> a stale, non-git home copy of the lab tree (commit 10ace2fa content:
`integrators`, `ml3d`, `jax_fvm`, `tools`).  A package binds once per process: the first `import integrators` decides
which copy every later `integrators.*` comes from.  A process that imports a lab package before it has put the deployed
tree root FIRST on sys.path binds to the stale copy.  Tree-only modules (hermlocked, ark4, ...) then fail loudly
(jobs 28233542, 29901776, 30414884, 33650012); the 11 differing files (rhem3, jaxfluids_heat, ledger3d, cost3d,
ml3d.g7.*, ...) run OLD code silently.

What it flags (stdlib only, AST, no import of the scanned code):
  bind      a root module (has `if __name__ == "__main__"` or is imported by no scanned module) whose module top binds a
            lab package before any tree-first event -- directly, or by importing a local module that does (chain shown).
  lazy      an import of a lab package inside a function, with no tree-first event before it in that function, in a
            module that neither puts the tree first at its top nor is imported only from tree-first points (the
            rk3.py:48 class of hole).
  bypath    a lab-package file loaded BY FILE PATH (importlib spec_from_file_location / SourceFileLoader / runpy.run_path
            / exec(open(..))) from a point that is not tree-first, when that file imports a lab package anywhere (its
            lazy imports bind through sys.path, not through the by-path load; kh_ref3d -> rk3.count_step).
  append    `sys.path.append(<tree root>)` (or `sys.path += [...]`) before any tree-first event in the scope: the tree
            lands AFTER the .pth copy (jobs 30414884, 28233542).
Tree-first events:
  sys.path.insert(0, X) / sys.path[:0] = [X, ..] / sys.path[0] = X where X evaluates statically to the tree root (the
  nearest ancestor holding integrators/ and ml3d/), or X is not statically resolvable (env / parameter: herm_hermes'
  _lab_paths(root), S5_CODE_ROOT); a loop `for d in (A, B): sys.path.insert(0, d)` counts when one element is the tree;
  a call of a function that contains such an event (module-local, `from M import f`, or `M.f` with M a scanned module:
  lk_chain.tree_first, _lab_paths, lab_context, ...); an import of a scanned module whose top is tree-first (pa_ctx,
  lk_ctx, bn_lock_run, ltj, cs_case, wp_cmp, ...).
Severity: LOUD when the binding import names a tree-only module (absent at --old-ref, default none -> SILENT) --
  then a wrong binding raises ImportError; SILENT otherwise (old code would run).
Waivers: an inline `# tree-first-ok: <reason>` on the flagged line, or an allowlist file (--allow FILE, repeatable):
  one entry per line   RELPATH_GLOB  KIND|*  REASON...   (reason mandatory; `#` starts a comment line)
  RELPATH is the path as printed (relative to the current directory when under it; forward slashes).
Limits (declared): sys.path set by PYTHONPATH / cwd / the shell is not seen; a conditional branch counts as taken;
  functions are assumed to run after their module's top; subprocess children are separate roots (scan them too).
Usage:
  python -I tools/check_tree_first.py ROOT [ROOT ...] [--tree-root DIR] [--pkgs integrators,ml3d,jax_fvm,tools]
         [--old-ref 10ace2fa] [--allow FILE] [--json OUT] [-q]
Exit: 0 no unwaived finding; 1 findings; 2 usage / parse setup error."""
import argparse
import ast
import fnmatch
import json
import os
import subprocess
import sys

DEFAULT_PKGS = ("integrators", "ml3d", "jax_fvm", "tools")
SKIP_DIRS = {".git", "__pycache__", "env", ".venv", "venv", "site-packages", "node_modules", "JAXFLUIDS", ".claude"}
WAIVER = "tree-first-ok:"
UNK = "<?>"
KINDS = ("bind", "lazy", "bypath", "append")


def norm(p):
    return os.path.normpath(p).replace("\\", "/")


def read_text(f):
    try:
        return open(f, encoding="utf-8", errors="replace").read()
    except OSError:
        if os.name == "nt" and not f.startswith("\\\\?\\"):      # Windows paths past MAX_PATH
            return open("\\\\?\\" + os.path.abspath(f), encoding="utf-8", errors="replace").read()
        raise


def find_tree_root(path):
    d = os.path.dirname(os.path.abspath(path))
    while True:
        if os.path.isdir(os.path.join(d, "integrators")) and os.path.isdir(os.path.join(d, "ml3d")):
            return norm(d)
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up


# ----------------------------------------------------------------------------------------------- static path values
class Val:
    """a statically known path (str, normalised), an unknown-prefix path (UNK + '/suffix'), or None (unknown);
    `elems` holds the element values of a tuple / list literal"""

    def __init__(self, s=None, elems=None):
        self.s, self.elems = s, elems


def ev(node, env, fpath):
    """evaluate the path value of an expression (os.path / pathlib / env fallbacks); None when unknown"""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        if node.id == "__file__":
            return norm(fpath)
        v = env.get(node.id)
        return v.s if isinstance(v, Val) else None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):      # os.environ.get("K") or FALLBACK
        return ev(node.values[-1], env, fpath)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):     # pathlib a / "b"
        a, b = ev(node.left, env, fpath), ev(node.right, env, fpath)
        return _join([a, b])
    if isinstance(node, ast.Subscript):                                   # Path(..).parents[n]
        base = node.value
        if isinstance(base, ast.Attribute) and base.attr == "parents":
            v = ev(base.value, env, fpath)
            idx = node.slice.value if isinstance(node.slice, ast.Constant) else None
            if v is not None and isinstance(idx, int) and not v.startswith(UNK):
                for _ in range(idx + 1):
                    v = norm(os.path.dirname(v))
                return v
        return None
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        v = ev(node.value, env, fpath)
        return norm(os.path.dirname(v)) if v and not v.startswith(UNK) else None
    if isinstance(node, ast.Call):
        fn = dotted(node.func)
        args = node.args
        if fn in ("os.path.abspath", "os.path.realpath", "os.path.normpath", "str", "Path", "pathlib.Path",
                  "os.fspath", "os.path.expanduser") and args:
            v = ev(args[0], env, fpath)
            return norm(v) if v and not v.startswith(UNK) else v
        if fn == "os.path.dirname" and args:
            v = ev(args[0], env, fpath)
            return norm(os.path.dirname(v)) if v and not v.startswith(UNK) else None
        if fn == "os.path.join" and args:
            return _join([ev(a, env, fpath) for a in args])
        if fn in ("os.environ.get", "os.getenv") and len(args) >= 2:
            return ev(args[1], env, fpath)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("resolve", "absolute", "expanduser"):
            return ev(node.func.value, env, fpath)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "joinpath":
            return _join([ev(node.func.value, env, fpath)] + [ev(a, env, fpath) for a in args])
    return None


def _join(parts):
    if not parts:
        return None
    out = parts[0] if parts[0] is not None else UNK
    for p in parts[1:]:
        if p is None:
            return None
        out = out + "/" + p
    return out if out.startswith(UNK) else norm(out)


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        d = dotted(node.value)
        return d + "." + node.attr if d else None
    return None


# ----------------------------------------------------------------------------------------------- per-module model
def is_notin_syspath(test):
    return (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.NotIn)
            and dotted(test.comparators[0]) == "sys.path")


def is_main_guard(n):
    return isinstance(n, ast.If) and "__name__" in ast.dump(n.test) and "__main__" in ast.dump(n.test)


class Mod:
    def __init__(self, path, rel, tree, tree_root, src):
        self.path, self.rel, self.tree, self.tree_root = path, rel, tree, tree_root
        self.lines = src.splitlines()
        self.funcs = {}                 # name -> FunctionDef (module level, incl. methods by bare name)
        self.has_main = False
        self.aliases = {}               # local name -> dotted module name (import X as Y / from P import X)
        self.from_names = {}            # local name -> (dotted module, attr)
        self.importer_sites = []        # [(Mod, line, scope_fn or None)]
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.funcs.setdefault(n.name, n)
        self.has_main = any(is_main_guard(n) for n in tree.body)

    def waived(self, line):
        return 0 < line <= len(self.lines) and WAIVER in self.lines[line - 1]


class Checker:
    def __init__(self, roots, pkgs, tree_root=None, old_files=None):
        self.pkgs = tuple(pkgs)
        self.mods = {}                  # norm path -> Mod
        self.by_dotted = {}             # dotted suffix -> [Mod]
        self.tree_root_override = norm(os.path.abspath(tree_root)) if tree_root else None
        self.old_files = old_files      # set of 'integrators/x/y.py' at the old ref, or None
        self.findings = []
        self.parse_errors = []
        for root in roots:
            self._collect(root)
        self._memo_top = {}
        self._memo_setter = {}
        self._memo_cov = {}
        self.recording = False          # importer / call sites are recorded in pass 1 only
        self.call_sites = {}            # (path, fname) -> [(tf at call, enclosing (path, fname) or None, rel, line)]
        self._cur_fn = None
        trs = [x.tree_root for x in self.mods.values() if x.tree_root]
        self.lab_root = self.tree_root_override or (trs[0] if trs else None)

    # -- collection
    def _collect(self, root):
        root_abs = os.path.abspath(root)
        files = [root_abs] if os.path.isfile(root_abs) else []
        if not files:
            for d, dirs, fs in os.walk(root_abs):
                dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("wt_"))
                files += [os.path.join(d, f) for f in sorted(fs) if f.endswith(".py")]
        base = root_abs if os.path.isdir(root_abs) else os.path.dirname(root_abs)
        for f in files:
            p = norm(f)
            if p in self.mods:
                continue
            try:
                src = read_text(f)
                tree = ast.parse(src, filename=f)
            except (SyntaxError, ValueError, OSError) as ex:
                self.parse_errors.append((f, str(ex)))
                continue
            tr = self.tree_root_override or find_tree_root(f)
            try:
                rel = os.path.relpath(f, os.getcwd())
            except ValueError:
                rel = f
            if rel.startswith(".."):
                rel = f
            m = Mod(p, rel.replace("\\", "/"), tree, tr, src)
            self.mods[p] = m
            parts = p[:-3].split("/")
            if parts[-1] == "__init__":
                parts = parts[:-1]
            for k in range(1, len(parts) + 1):
                self.by_dotted.setdefault(".".join(parts[-k:]), []).append(m)

    def in_lab_pkg(self, m):
        if not m.tree_root or not m.path.startswith(m.tree_root + "/"):
            return False
        return m.path[len(m.tree_root) + 1:].split("/")[0] in self.pkgs

    def is_lab(self, modname):
        return bool(modname) and modname.split(".")[0] in self.pkgs

    def resolve(self, m, modname, extra_dirs=()):
        """the scanned module a dotted import name refers to (same dir first, then dirs the module puts on sys.path,
        then a unique candidate); None when unresolved or ambiguous"""
        if not modname or self.is_lab(modname):
            return None
        cands = self.by_dotted.get(modname, [])
        if not cands:
            return None
        here = os.path.dirname(m.path)
        depth = modname.count(".")
        for c in cands:
            cdir = c.path[:-3].rsplit("/", 1)[0]
            if c.path.endswith("/__init__.py"):
                cdir = cdir.rsplit("/", 1)[0]
            for _ in range(depth):
                cdir = cdir.rsplit("/", 1)[0]
            if cdir == here or cdir in extra_dirs:
                return c
        return cands[0] if len(cands) == 1 else None

    def tree_only(self, m, modname):
        if self.old_files is None or not self.is_lab(modname):
            return False
        rel = modname.replace(".", "/")
        root = m.tree_root or self.lab_root
        if not root:
            return False
        for cand in (rel + ".py", rel + "/__init__.py"):
            if os.path.exists(os.path.join(root, cand)) and cand not in self.old_files:
                return True
        return False

    # -- the ordered walk
    def walk(self, m, stmts, env, state, sink, fn=None, depth=0):
        """walk statements in execution order; state: dict(tf=bool, first_bind=None|(line, desc, chain)); `sink`
        receives (kind, line, info) events.  Returns state."""
        for st in stmts:
            self.stmt(m, st, env, state, sink, fn, depth)
        return state

    def stmt(self, m, st, env, state, sink, fn, depth):
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in st.decorator_list:
                self.exprs(m, d, env, state, sink, fn, depth)
            return
        if isinstance(st, ast.ClassDef):
            self.walk(m, st.body, env, state, sink, fn, depth)
            return
        if isinstance(st, ast.Import):
            for a in st.names:
                self.import_event(m, a.name, st.lineno, env, state, sink, fn, depth, alias=a.asname or a.name)
            return
        if isinstance(st, ast.ImportFrom):
            if st.level:
                return
            base = st.module or ""
            if self.is_lab(base):
                names = [base + "." + a.name for a in st.names]
                tgt = next((n for n in names if self.tree_only(m, n)), None) or base
                self.import_event(m, tgt, st.lineno, env, state, sink, fn, depth, alias=None)
            else:
                self.import_event(m, base, st.lineno, env, state, sink, fn, depth, alias=None)
                for a in st.names:      # `from pkg import mod` where mod is itself a scanned module
                    sub = self.resolve(m, base + "." + a.name) if base else None
                    if sub is not None:
                        self.import_event(m, base + "." + a.name, st.lineno, env, state, sink, fn, depth, alias=None)
                    m.from_names[a.asname or a.name] = (base, a.name)
            return
        if isinstance(st, ast.Assign):
            self.exprs(m, st.value, env, state, sink, fn, depth)
            self.path_assign(m, st, env, state, sink, fn)
            v = ev(st.value, env, m.path)
            elems = None
            if isinstance(st.value, (ast.Tuple, ast.List)):
                elems = [ev(e, env, m.path) for e in st.value.elts]
            for t in st.targets:
                if isinstance(t, ast.Name):
                    env[t.id] = Val(v, elems)
            return
        if isinstance(st, ast.AugAssign):
            self.exprs(m, st.value, env, state, sink, fn, depth)
            if dotted(st.target) == "sys.path" and isinstance(st.op, ast.Add):
                vals = [ev(e, env, m.path) for e in getattr(st.value, "elts", [])]
                if any(self.is_tree(m, v) for v in vals) and not state["tf"]:
                    state["appended"] = True
                    sink("append", st.lineno, "sys.path += [tree root] before any tree-first event")
            return
        if isinstance(st, ast.For):
            self.exprs(m, st.iter, env, state, sink, fn, depth)
            loopvals = None
            it = st.iter
            if isinstance(it, (ast.Tuple, ast.List)):
                loopvals = [ev(e, env, m.path) for e in it.elts]
            elif isinstance(it, ast.Name) and isinstance(env.get(it.id), Val) and env[it.id].elems is not None:
                loopvals = env[it.id].elems
            if isinstance(st.target, ast.Name) and loopvals is not None:
                env = dict(env)
                env[st.target.id] = Val(self._pick_loop(m, loopvals))
            self.walk(m, st.body, env, state, sink, fn, depth)
            self.walk(m, st.orelse, env, state, sink, fn, depth)
            return
        if isinstance(st, (ast.If, ast.While)):
            self.exprs(m, st.test, env, state, sink, fn, depth)
            guard = isinstance(st, ast.If) and is_notin_syspath(st.test)
            state["guard"] = state.get("guard", 0) + guard
            self.walk(m, st.body, env, state, sink, fn, depth)
            state["guard"] -= guard
            self.walk(m, st.orelse, env, state, sink, fn, depth)
            return
        if isinstance(st, (ast.With, ast.AsyncWith)):
            for it in st.items:
                self.exprs(m, it.context_expr, env, state, sink, fn, depth)
            self.walk(m, st.body, env, state, sink, fn, depth)
            return
        if isinstance(st, ast.Try) or type(st).__name__ == "TryStar":
            self.walk(m, st.body, env, state, sink, fn, depth)
            for h in st.handlers:
                self.walk(m, h.body, env, state, sink, fn, depth)
            self.walk(m, st.orelse, env, state, sink, fn, depth)
            self.walk(m, st.finalbody, env, state, sink, fn, depth)
            return
        for child in ast.iter_child_nodes(st):
            if isinstance(child, ast.expr):
                self.exprs(m, child, env, state, sink, fn, depth)

    def _pick_loop(self, m, vals):
        """loop variable over path literals: the tree root if one element is the tree; unknown if one is unknown;
        else a resolved non-tree path"""
        if any(self.is_tree(m, v) for v in vals):
            return m.tree_root
        if any(v is None or v.startswith(UNK) for v in vals):
            return None
        return vals[0] if vals else None

    def is_tree(self, m, v):
        return v is not None and m.tree_root is not None and not v.startswith(UNK) and norm(v) == m.tree_root

    def tf_target(self, m, v):
        """does inserting path value v at index 0 count as putting the tree first?"""
        if v is None or v.startswith(UNK):
            return True                 # env / parameter (S5_CODE_ROOT, LAB_ROOT, _lab_paths(root)): assumed tree
        return self.is_tree(m, v)

    def path_assign(self, m, st, env, state, sink, fn):
        for t in st.targets:
            if isinstance(t, ast.Subscript) and dotted(t.value) == "sys.path":
                sl = t.slice
                vals = [ev(e, env, m.path) for e in getattr(st.value, "elts", [])] or [ev(st.value, env, m.path)]
                front = (isinstance(sl, ast.Slice) and sl.lower is None and isinstance(sl.upper, ast.Constant)
                         and sl.upper.value == 0) or (isinstance(sl, ast.Constant) and sl.value == 0)
                if front and any(self.is_tree(m, v) or (v is None and isinstance(sl, ast.Slice)) for v in vals):
                    self.tf(state, st.lineno, "sys.path[:0] / sys.path[0] = tree root")

    def tf(self, state, line=None, why="", weak=False):
        """a tree-first event.  weak = guarded by `if X not in sys.path:` (or reached through a module whose only
        tree-first is guarded): it is SKIPPED when the tree was already appended in this process (job 28233542)"""
        weak = weak or bool(state.get("guard"))
        if weak and state.get("appended"):
            return
        if not state["tf"]:
            state["tf_src"] = (line, why + (" [guarded: `not in sys.path`]" if weak else ""))
            state["tf_weak"] = weak
        elif not weak:
            state["tf_weak"] = False
        state["tf"] = True

    def exprs(self, m, node, env, state, sink, fn, depth):
        for n in ast.walk(node):
            if not isinstance(n, ast.Call):
                continue
            name = dotted(n.func)
            if name == "sys.path.insert" and len(n.args) == 2:
                idx = n.args[0]
                v = ev(n.args[1], env, m.path)
                if isinstance(idx, ast.Constant) and idx.value == 0 and self.tf_target(m, v):
                    self.tf(state, n.lineno, "sys.path.insert(0, %s)%s" % (
                        dotted(n.args[1]) or "...", "" if self.is_tree(m, v) else " [unresolved: assumed the tree]"))
            elif name == "sys.path.append" and n.args:
                v = ev(n.args[0], env, m.path)
                nm = dotted(n.args[0]) or ""
                tree_like = self.is_tree(m, v) or (v is None and any(k in nm.upper() for k in ("ROOT", "TREE"))) \
                    or (v is None and nm in ("SI", "SROOT"))
                if tree_like and not state["tf"]:
                    state["appended"] = True
                    sink("append", n.lineno, "sys.path.append(%s) puts the tree AFTER the venv .pth copy, and every "
                         "later `if X not in sys.path: insert(0, X)` is skipped (jobs 30414884 / 28233542 cause)"
                         % (nm or "tree root"))
            elif name == "sys.path.extend" and n.args:
                vals = [ev(e, env, m.path) for e in getattr(n.args[0], "elts", [])]
                if any(self.is_tree(m, v) for v in vals) and not state["tf"]:
                    state["appended"] = True
                    sink("append", n.lineno, "sys.path.extend([tree root]) before any tree-first event")
            elif name in ("importlib.import_module", "import_module", "__import__") and n.args \
                    and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                self.import_event(m, n.args[0].value, n.lineno, env, state, sink, fn, depth, alias=None)
            elif name and (name.endswith("spec_from_file_location") or name.endswith("SourceFileLoader")
                           or name.endswith("run_path")):
                arg = n.args[1] if name.endswith(("spec_from_file_location", "SourceFileLoader")) and len(n.args) > 1 \
                    else (n.args[0] if n.args else None)
                self.bypath_event(m, ev(arg, env, m.path), n.lineno, state, sink)
            elif name == "exec" and n.args:
                inner = [dotted(c.func) for c in ast.walk(n.args[0]) if isinstance(c, ast.Call)]
                if "open" in inner:
                    op = next(c for c in ast.walk(n.args[0]) if isinstance(c, ast.Call) and dotted(c.func) == "open")
                    if op.args:
                        self.bypath_event(m, ev(op.args[0], env, m.path), n.lineno, state, sink)
            elif name:
                if self.recording:
                    tgt = self.call_target(m, name)
                    if tgt is not None:
                        self.call_sites.setdefault(tgt, []).append((bool(state["tf"]), self._cur_fn, m.rel,
                                                                    n.lineno))
                if self.is_setter_call(m, name, depth):
                    self.tf(state, n.lineno, "call %s() (puts the tree first)" % name)

    # -- events
    def import_event(self, m, modname, line, env, state, sink, fn, depth, alias):
        if not modname:
            return
        if self.is_lab(modname):
            if not state["tf"] and state.get("first_bind") is None:
                state["first_bind"] = (line, modname, [])
                sink("labimport", line, modname)
            elif state["tf"] and state.get("after_bind") is None:
                state["after_bind"] = (line, modname, [])
            return
        if alias:
            m.aliases[alias] = modname
        tgt = self.resolve(m, modname, self._extra_dirs(m, env))
        if tgt is None or tgt is m:
            return
        if self.recording and (m, line) not in [(s[0], s[1]) for s in tgt.importer_sites]:
            tgt.importer_sites.append((m, line, fn, bool(state["tf"])))
        if state.get("first_bind") is not None:
            return
        top = self.top(tgt)
        if state["tf"]:
            if state.get("after_bind") is None:
                b = top["bind"] or top.get("after_bind")
                if b is not None:
                    state["after_bind"] = (line, b[1], [(tgt.rel, b[0])] + b[2])
            return
        if top["bind"] is not None:
            bl, bdesc, chain = top["bind"]
            state["first_bind"] = (line, bdesc, [(tgt.rel, bl)] + chain)
            sink("labimport", line, bdesc)
            return
        if top["tf"]:
            self.tf(state, line, "import %s (tree-first at its top: %s:%s)" % (
                modname, tgt.rel, (top.get("tf_src") or ("?",))[0]), weak=top.get("tf_weak", False))
        if not state["tf"] and top["tf"] and top.get("after_bind"):     # weak tree-first skipped after an append
            bl, bdesc, chain = top["after_bind"]
            state["first_bind"] = (line, bdesc, [(tgt.rel, bl)] + chain)
            sink("labimport", line, bdesc + " [its guarded tree-first is skipped: tree appended earlier]")

    def bypath_event(self, m, v, line, state, sink):
        if v is None or state["tf"]:
            return
        tgt = self.by_path(m, v)
        if tgt is None:
            return
        if self.in_lab_pkg(tgt):
            hits = [(n.lineno, x) for n, x in self.lab_imports_any(tgt)]
            if hits:
                sink("bypath", line, "loads %s by file path outside tree-first; its lab imports bind through "
                     "sys.path: %s" % (tgt.rel, ", ".join("%d:%s" % h for h in hits[:4])))
        else:
            top = self.top(tgt)
            if top["bind"] is not None:
                sink("bypath", line, "runs %s by file path outside tree-first; it binds %s at line %d" % (
                    tgt.rel, top["bind"][1], top["bind"][0]))

    def by_path(self, m, v):
        if v.startswith(UNK):
            suf = norm(v[len(UNK):].lstrip("/"))
            hits = [x for x in self.mods.values() if x.path.endswith("/" + suf)]
            return hits[0] if len(hits) == 1 else (next((h for h in hits if self.in_lab_pkg(h)), None))
        return self.mods.get(norm(v))

    def lab_imports_any(self, m):
        out = []
        for n in ast.walk(m.tree):
            if isinstance(n, ast.Import):
                out += [(n, a.name) for a in n.names if self.is_lab(a.name)]
            elif isinstance(n, ast.ImportFrom) and not n.level and self.is_lab(n.module or ""):
                out.append((n, n.module))
            elif isinstance(n, ast.Call) and dotted(n.func) in ("importlib.import_module", "import_module") \
                    and n.args and isinstance(n.args[0], ast.Constant) and self.is_lab(str(n.args[0].value)):
                out.append((n, n.args[0].value))
        return sorted(out, key=lambda t: t[0].lineno)

    def call_target(self, m, name):
        parts = name.split(".")
        if len(parts) == 1:
            if name in m.funcs:
                return (m.path, name)
            if name in m.from_names:
                tgt = self.resolve(m, m.from_names[name][0])
                if tgt is not None and m.from_names[name][1] in tgt.funcs:
                    return (tgt.path, m.from_names[name][1])
            return None
        if len(parts) == 2 and parts[0] in m.aliases:
            tgt = self.resolve(m, m.aliases[parts[0]])
            if tgt is not None and parts[1] in tgt.funcs:
                return (tgt.path, parts[1])
        if len(parts) == 2 and parts[0] in ("self", "cls"):
            return (m.path, parts[1]) if parts[1] in m.funcs else None
        return None

    def _extra_dirs(self, m, env):
        return {v.s for v in env.values() if isinstance(v, Val) and v.s and not v.s.startswith(UNK)}

    # -- module-level summaries
    def top(self, m):
        """the module top's outcome: bind = (line, what, chain) of a lab binding before any tree-first event, tf =
        a tree-first event happened at the top (after which the process is tree-first)"""
        if m.path in self._memo_top:
            return self._memo_top[m.path] or dict(bind=None, tf=False)
        self._memo_top[m.path] = None                       # cycle guard
        if True:                                            # as IMPORTED by a plain name: the __main__ block does not run
            state = dict(tf=False, first_bind=None)
            rec, cur, self.recording = self.recording, self._cur_fn, False
            self.walk(m, [s for s in m.tree.body if not is_main_guard(s)], {}, state, lambda *a: None)
            self.recording, self._cur_fn = rec, cur
            res = dict(bind=state["first_bind"], tf=state["tf"], tf_src=state.get("tf_src"),
                       tf_weak=state.get("tf_weak", False), after_bind=state.get("after_bind"))
        self._memo_top[m.path] = res
        return res

    def is_setter_call(self, m, name, depth):
        if depth > 6:
            return False
        parts = name.split(".")
        if len(parts) == 1:
            if name in m.funcs:
                return self.setter(m, m.funcs[name], depth)
            if name in m.from_names:
                base, attr = m.from_names[name]
                tgt = self.resolve(m, base)
                if tgt is not None and attr in tgt.funcs:
                    return self.setter(tgt, tgt.funcs[attr], depth)
            return False
        if len(parts) == 2 and parts[0] in m.aliases:
            tgt = self.resolve(m, m.aliases[parts[0]])
            if tgt is not None and parts[1] in tgt.funcs:
                return self.setter(tgt, tgt.funcs[parts[1]], depth)
        return False

    def setter(self, m, fnode, depth):
        key = (m.path, fnode.name, fnode.lineno)
        if key in self._memo_setter:
            return bool(self._memo_setter[key])
        self._memo_setter[key] = False
        state = dict(tf=False, first_bind=None)
        rec, cur, self.recording = self.recording, self._cur_fn, False      # a probe walk records no sites
        self.walk(m, fnode.body, self._module_env(m), state, lambda *a: None, fn=fnode, depth=depth + 1)
        self.recording, self._cur_fn = rec, cur
        self._memo_setter[key] = state["tf"]
        return state["tf"]

    def _module_env(self, m):
        if not hasattr(m, "_env"):
            env = {}
            m._env = env
            state = dict(tf=False, first_bind=None)
            rec, self.recording = self.recording, False
            self.walk(m, [s for s in m.tree.body if isinstance(s, (ast.Assign, ast.Import, ast.ImportFrom))], env,
                      state, lambda *a: None)
            self.recording = rec
        return dict(m._env)

    def is_root(self, m):
        return m.has_main or not m.importer_sites

    def covered(self, m, seen=None):
        """every scanned import of m happens at a tree-first point (so m's lazy imports run in a tree-first process)"""
        if m.path in self._memo_cov:
            return self._memo_cov[m.path]
        seen = seen or set()
        if m.path in seen or self.is_root(m):
            return False
        seen.add(m.path)
        ok = True
        for imp, line, fn, tf_at in m.importer_sites:
            if tf_at:
                continue
            if self.covered(imp, seen):
                continue
            ok = False
            break
        self._memo_cov[m.path] = ok
        return ok

    # -- the checks
    def run(self):
        mods = sorted(self.mods.values(), key=lambda x: x.rel)
        for m in mods:                                      # summaries first (no recording)
            self.top(m)
            self._module_env(m)
        self.recording = True                               # pass 1: every import site and its tree-first state
        for m in mods:
            if self.in_lab_pkg(m):
                continue
            state = dict(tf=False, first_bind=None)
            self.walk(m, m.tree.body, {}, state, lambda *a: None)
            t0 = self.top(m)["tf"] and self.top(m)["bind"] is None     # the top WITHOUT the __main__ block
            env0 = self._module_env(m)
            for fnode in [n for n in ast.walk(m.tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
                self._cur_fn = (m.path, fnode.name)
                self.walk(m, fnode.body, dict(env0), dict(tf=t0, first_bind=None), lambda *a: None, fn=fnode)
                self._cur_fn = None
        self.recording = False
        self.fcov = {}                                      # function covered: every scanned call is tree-first
        for _ in range(20):
            new = {}
            for key, sites in self.call_sites.items():
                new[key] = all(tf or (enc is not None and enc != key and self.fcov.get(enc, False))
                               for tf, enc, _r, _l in sites)
            if new == self.fcov:
                break
            self.fcov = new
        for m in mods:
            self.check_module(m)
        self.findings.sort(key=lambda f: (f["file"], f["line"], f["kind"]))
        return self.findings

    def add(self, m, kind, line, reason, what=None):
        sev = "LOUD" if (what and self.tree_only(m, what)) else "SILENT"
        if kind == "append":
            sev = "SILENT"
        self.findings.append(dict(file=m.rel, path=m.path, line=line, kind=kind, severity=sev, reason=reason,
                                  root=self.is_root(m), waived=m.waived(line)))

    def check_module(self, m):
        if self.in_lab_pkg(m):
            return
        root = self.is_root(m)
        top_sink = []
        state = dict(tf=False, first_bind=None)
        self.walk(m, m.tree.body, {}, state, lambda k, l, i: top_sink.append((k, l, i)))
        for k, l, i in top_sink:
            if k in ("append", "bypath"):
                self.add(m, k, l, i)
        if root and state["first_bind"] is not None:
            line, what, chain = state["first_bind"]
            via = "" if not chain else " via " + " -> ".join("%s:%d" % c for c in chain)
            self.add(m, "bind", line, "binds `%s` before any tree-first event%s (%s)" % (
                what, via, "entry point" if m.has_main else "imported by no scanned module"), what=what)
        top_tf = self.top(m)["tf"] and self.top(m)["bind"] is None      # functions run after the top; the __main__
        cov = top_tf or self.covered(m)                                 # block's own calls are call sites (fcov)
        env0 = self._module_env(m)
        for fnode in [n for n in ast.walk(m.tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            fs = dict(tf=cov, first_bind=None)
            ev_ = []
            self.walk(m, fnode.body, dict(env0), fs, lambda k, l, i: ev_.append((k, l, i)), fn=fnode)
            fc = self.fcov.get((m.path, fnode.name), False)
            for k, l, i in ev_:
                if k == "labimport" and not cov and not fc:
                    if self.is_lab(i):
                        self.add(m, "lazy", l, "lazy import of `%s` in %s() with no tree-first event before it; "
                                 "module %s" % (i, fnode.name, self._why_uncovered(m)), what=i)
                    else:
                        self.add(m, "lazy", l, "lazy import in %s() reaches a lab binding (%s) with no tree-first "
                                 "event before it; module %s" % (fnode.name, i, self._why_uncovered(m)), what=i)
                elif k in ("append", "bypath"):
                    self.add(m, k, l, i)

    def _why_uncovered(self, m):
        if m.has_main:
            return "is an entry point and does not put the tree first at its top"
        if not m.importer_sites:
            return "is imported by no scanned module and does not put the tree first at its top"
        bad = [(i.rel, l) for i, l, fn, tf in m.importer_sites if not tf][:3]
        return "is imported outside tree-first at %s" % ", ".join("%s:%d" % b for b in bad) if bad else \
            "is not tree-first at its top"


# ----------------------------------------------------------------------------------------------- allowlist / main
def read_allow(paths):
    out = []
    for p in paths or ():
        for k, raw in enumerate(open(p, encoding="utf-8").read().splitlines(), 1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            bits = s.split(None, 2)
            if len(bits) < 3 or bits[1] not in KINDS + ("*",):
                raise ValueError("allowlist %s:%d: need `RELPATH_GLOB KIND|* REASON` (kinds %s): %r" % (
                    p, k, KINDS, raw))
            out.append(dict(glob=bits[0], kind=bits[1], reason=bits[2], src="%s:%d" % (p, k)))
    return out


def old_file_set(ref, tree_root, pkgs):
    """lab-package .py files at the old ref (the stale copy's content), relative to the tree root"""
    top = subprocess.run(["git", "-C", tree_root, "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode:
        raise SystemExit("--old-ref: %s is not in a git repo" % tree_root)
    toplevel = norm(top.stdout.strip())
    pre = os.path.relpath(tree_root, toplevel).replace("\\", "/")
    pre = "" if pre == "." else pre + "/"
    r = subprocess.run(["git", "-C", toplevel, "ls-tree", "-r", "--name-only", ref, "--"] +
                       [pre + p for p in pkgs], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("--old-ref %s: git ls-tree failed: %s" % (ref, r.stderr.strip()))
    return {x[len(pre):] for x in r.stdout.splitlines() if x.endswith(".py")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--tree-root", default=None, help="lab tree root (default: nearest ancestor with integrators/ "
                    "and ml3d/, per file)")
    ap.add_argument("--pkgs", default=",".join(DEFAULT_PKGS))
    ap.add_argument("--old-ref", default=None, help="git ref of the stale copy's content (10ace2fa) -> LOUD/SILENT")
    ap.add_argument("--allow", action="append", default=[])
    ap.add_argument("--json", default=None)
    ap.add_argument("--all", action="store_true", help="also print waived / allowlisted findings")
    ap.add_argument("--explain", default=None, help="print the module-top outcome of one scanned file and exit 0")
    ap.add_argument("-q", action="store_true")
    a = ap.parse_args(argv)
    pkgs = [p for p in a.pkgs.split(",") if p]
    for r in a.roots:
        if not os.path.exists(r):
            print("check_tree_first: no such path %s" % r, file=sys.stderr)
            return 2
    try:
        allow = read_allow(a.allow)
    except (ValueError, OSError) as ex:
        print("check_tree_first: %s" % ex, file=sys.stderr)
        return 2
    old = None
    if a.old_ref:
        tr = a.tree_root or next((find_tree_root(os.path.join(os.path.abspath(r), "x.py")) for r in a.roots
                                  if find_tree_root(os.path.join(os.path.abspath(r), "x.py"))), None)
        if not tr:
            print("check_tree_first: --old-ref needs a lab tree root", file=sys.stderr)
            return 2
        old = old_file_set(a.old_ref, tr, pkgs)
    ck = Checker(a.roots, pkgs, a.tree_root, old)
    fs = ck.run()
    if a.explain:
        m = ck.mods.get(norm(os.path.abspath(a.explain)))
        if m is None:
            print("check_tree_first: %s not scanned" % a.explain, file=sys.stderr)
            return 2
        t = ck.top(m)
        print(json.dumps(dict(file=m.rel, tree_root=m.tree_root, lab_pkg=ck.in_lab_pkg(m), root=ck.is_root(m),
                              has_main=m.has_main, top_bind=t["bind"], top_tf=t["tf"], tf_src=t.get("tf_src"),
                              covered=ck.covered(m), importers=[(i.rel, l, tf) for i, l, _f, tf in m.importer_sites]),
                         indent=1))
        return 0
    for f in fs:
        hit = next((x for x in allow if fnmatch.fnmatch(f["file"], x["glob"]) and x["kind"] in ("*", f["kind"])), None)
        f["allowed"] = hit["src"] + " " + hit["reason"] if hit else None
    live = [f for f in fs if not f["waived"] and not f["allowed"]]
    for f in (fs if a.all else live):
        tag = " [waived]" if f["waived"] else (" [allow %s]" % f["allowed"] if f["allowed"] else "")
        print("%s:%d: %s %s %s%s" % (f["file"], f["line"], f["kind"], f["severity"], f["reason"], tag))
    for p, e in ck.parse_errors:
        print("PARSE-SKIP %s: %s" % (p, e), file=sys.stderr)
    if not a.q:
        print("check_tree_first: %d module(s), %d finding(s), %d waived/allowlisted, %d parse-skipped" % (
            len(ck.mods), len(live), len(fs) - len(live), len(ck.parse_errors)))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(findings=fs, modules=len(ck.mods), parse_errors=ck.parse_errors), fh, indent=1)
    return 1 if live else 0


if __name__ == "__main__":
    sys.exit(main())
