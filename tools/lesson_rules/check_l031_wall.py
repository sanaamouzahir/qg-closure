#!/usr/bin/env python
"""L031 static check (lessons registry L031-requeue-cost-is-segment-sum) -- AST, zero-dependency.  A separate file
beside check_lessons.py (that file is not changed); same output format, same waivers.

    python tools/lesson_rules/check_l031_wall.py [paths...]       (default: the S5_3d experiments tree)

Why (2026-12-16, docs/HERM_WALL_AUDIT_20261216.md): pa_run.child_herm / hm_c0_run.child / the ht_* arms open a new
seg_XX per process start (requeue).  seg_XX/end.json wall_s and n_steps cover that segment only and the run-level
end.json is a COPY OF THE LAST SEGMENT's end: on 26 requeued HERM runs it understated the wall by x1.11-x25.3.
A requeued run's cost is the sum over segments, read only through pa_wall.run_wall.

Flagged (L031):
  (a) a read of "wall_s" / "n_steps" / "wall_segment_s" (x["k"], x.get("k")) from a JSON loaded from an end.json path
      -- the object is a call whose source names "end.json", or a name bound (in the same function) from one, directly
      or through `x or {}` / a loader call on a carrying name (a loop variable over an end.json glob counts) --
      that is NOT inside a for-loop / comprehension over segments (iter or target source mentions "seg");
  (b) any read of the flattened keys "end.wall_s" / "end.n_steps" / "end.wall_segment_s" (herm_full_tables layout).
Accepted: pa_wall.py itself and functions named run_wall / wall_from_records / read_segment; a per-segment loop.
Waiver on the line: `# lesson-ok: L031 <reason>` or `# convention-ok: <reason>` (a bare tag is still reported).
Limit: a read from a dict that came out of end.json through a container (e.g. raw["top_end"]) is not traced."""
import argparse
import ast
import re
import sys
from pathlib import Path

DEFAULT_PATHS = ("Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d",)
KEYS = {"wall_s", "n_steps", "wall_segment_s"}
FLAT_KEYS = {"end.wall_s", "end.n_steps", "end.wall_segment_s"}
EXEMPT_FILES = {"pa_wall.py", "check_l031_wall.py"}
EXEMPT_FUNCS = {"run_wall", "wall_from_records", "read_segment"}
SEG = re.compile(r"seg", re.I)
OPTOUT = re.compile(r"#\s*lesson-ok\s*:\s*([^#]*)")
WAIVER = re.compile(r"#\s*convention-ok\s*:?\s*(.*)$")
MSG_A = ('"{k}" read from an end.json outside a per-segment loop -- a requeued run writes one seg_XX per process and '
         'the run end.json is the LAST segment only (x1.11-x25.3 on 26 HERM runs, 2026-12-16); use '
         'pa_wall.run_wall(task_dir) (L031)')
MSG_B = ('flattened run end.json key "{k}" read -- last segment only; use wall_s_all_segments / n_steps_all_segments '
         '(pa_wall.run_wall, herm_full_tables_v2) (L031)')


def _src(n):
    try:
        return ast.unparse(n)
    except Exception:
        return ""


def _names(n):
    return {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}


def _key_read(node):
    """(base_expr, key) when node reads a constant string key: X["k"] or X.get("k", ...)"""
    if isinstance(node, ast.Subscript):
        s = node.slice
        if isinstance(s, ast.Constant) and isinstance(s.value, str):
            return node.value, s.value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and len(node.args) > 0 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
        return node.func.value, node.args[0].value
    return None


def _scope_nodes(scope):
    """nodes of one scope, not descending into nested function / class definitions"""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(n))


def _bindings(scope):
    """[(target names, value expr)] of one scope: assignments, for / comprehension / with targets"""
    out = []
    for n in _scope_nodes(scope):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, (ast.Tuple, ast.List)) and isinstance(n.value, (ast.Tuple, ast.List)) \
                        and len(t.elts) == len(n.value.elts):
                    out += [(_names(a), b) for a, b in zip(t.elts, n.value.elts)]
                else:
                    out.append((_names(t), n.value))
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and n.value is not None:
            out.append((_names(n.target), n.value))
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            out.append((_names(n.target), n.iter))
        elif isinstance(n, ast.comprehension):
            out.append((_names(n.target), n.iter))
        elif isinstance(n, (ast.With, ast.AsyncWith)):
            for it in n.items:
                if it.optional_vars is not None:
                    out.append((_names(it.optional_vars), it.context_expr))
    return out


LOADER = re.compile(r"load|rj|json|open|read|glob|sorted|list|Path", re.I)


def _carries(val, t):
    """does this value carry an end.json object / path: the name itself, `x or {}`, or a loader call on it
    (rjson(e), json.load(open(e)), sorted(glob(...))); a key read or any other call does not (it yields a new value)"""
    if isinstance(val, ast.Name):
        return val.id in t
    if isinstance(val, ast.BoolOp):
        return any(_carries(v, t) for v in val.values)
    if isinstance(val, ast.IfExp):
        return _carries(val.body, t) or _carries(val.orelse, t)
    if isinstance(val, ast.Call) and LOADER.search(_src(val.func)):
        return any(_carries(x, t) or (isinstance(x, ast.Call) and _carries(x, t))
                   or (isinstance(x, ast.Call) and any(_carries(y, t) for y in x.args)) for x in val.args)
    return False


def _tainted(scope, inherited):
    t = set(inherited)
    b = _bindings(scope)
    changed = True
    while changed:
        changed = False
        for names, val in b:
            if names <= t:
                continue
            if "end.json" in _src(val) or _carries(val, t):
                t |= names
                changed = True
    return t


def _in_seg_loop(node, parents, scope):
    p = parents.get(node)
    while p is not None and p is not scope:
        if isinstance(p, (ast.For, ast.AsyncFor)) and SEG.search(_src(p.iter) + " " + _src(p.target)):
            return True
        if isinstance(p, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            if any(SEG.search(_src(g.iter) + " " + _src(g.target)) for g in p.generators):
                return True
        p = parents.get(p)
    return False


def scan_l031(src, filename=""):
    """[(lineno, message)] for rule L031; [] on unparsable source or an exempt file"""
    if Path(filename).name in EXEMPT_FILES:
        return []
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    parents = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            parents[c] = n
    hits = []
    for n in ast.walk(tree):                                              # (b) flattened keys, anywhere
        kr = _key_read(n)
        if kr is not None and kr[1] in FLAT_KEYS:
            hits.append((n.lineno, MSG_B.format(k=kr[1])))

    def visit(scope, inherited):
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) and scope.name in EXEMPT_FUNCS:
            return
        t = _tainted(scope, inherited)
        for n in _scope_nodes(scope):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                visit(n, t)
                continue
            kr = _key_read(n)
            if kr is None or kr[1] not in KEYS:
                continue
            base = kr[0]
            if not ("end.json" in _src(base) or _carries(base, t)):
                continue
            if _in_seg_loop(n, parents, scope):
                continue
            hits.append((n.lineno, MSG_A.format(k=kr[1])))

    visit(tree, set())
    lines = src.splitlines()
    out = []
    for i, msg in sorted(set(hits)):
        ln = lines[i - 1] if 0 < i <= len(lines) else ""
        m = OPTOUT.search(ln)
        if m is not None and "L031" in m.group(1):
            continue
        w = WAIVER.search(ln)
        if w is not None and w.group(1).strip() != "":
            continue
        out.append((i, msg))
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="*", default=None)
    a = ap.parse_args(argv)
    files = []
    for p in (a.paths or DEFAULT_PATHS):
        pp = Path(p)
        files += sorted(pp.rglob("*.py")) if pp.is_dir() else [pp]
    n = 0
    for f in files:
        try:
            src = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for i, msg in scan_l031(src, str(f)):
            print(f"L031 {f}:{i}: {msg}")
            n += 1
    print(f"[check_l031_wall] {n} finding(s) over {len(files)} file(s)")
    return 1 if n else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
