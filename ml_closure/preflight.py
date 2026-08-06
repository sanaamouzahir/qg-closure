"""Pre-flight gate: catch use-before-definition BEFORE submitting a job.

Three consecutive job failures came from patching at an anchor without
checking what was bound there:
  1. allocation placed before `nk` existed          UnboundLocalError
  2. reshape before broadcast (shape, not scoping)  RuntimeError
  3. self-test placed before `_shell_eps` defined   UnboundLocalError
`ast.parse` catches NONE of these -- it only checks syntax. This catches
1 and 3 statically, in under a second.

HOW. Walk each function's statements IN ORDER, tracking bound locals, and
flag a name read before its first binding when that name is bound later in
the same function.

Three deliberate refinements, each learned from a false positive in v1:
  * COMPOUND STATEMENTS ARE RECURSED, not treated atomically. v1 flagged
    `ClosureForcing` imported and used inside the same `if` block, because
    it only credited bindings after the whole statement finished.
  * IF BRANCHES are alternatives, so each is walked from a copy of the
    incoming state.
  * LOOP BODIES are seeded with everything the body binds, since on any
    iteration after the first those names exist. Costs first-iteration
    detection; avoids a flood of false positives on accumulator patterns.
  * NESTED FUNCTION BODIES ARE SKIPPED: a closure may call a helper
    defined further down, because the name resolves when the closure RUNS.
    Flagging those would be wrong and would train us to ignore the tool.

Usage:  python preflight.py <file.py> ...     exit 0 clean, 1 findings.
Run it before sbatch, never after.
"""
import ast
import sys

_COMPOUND = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With,
             ast.AsyncWith, ast.Try)


_COMPREH = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def binds(node):
    """Names this node binds IN THE ENCLOSING FUNCTION SCOPE.

    Comprehension targets are excluded: in Python 3 a comprehension has
    its own scope, so `for f in xs` inside a genexp does NOT create a
    function local. v2 collected them and then flagged every later read
    of `f`, `p`, `k`, `tag` on perfectly correct code -- 5 false
    positives on the live scripts, all of this one kind.
    """
    out = set()
    skip = set()
    for t in ast.walk(node):
        if isinstance(t, _COMPREH):
            for sub in ast.walk(t):
                if sub is not t:
                    skip.add(id(sub))
    for t in ast.walk(node):
        if id(t) in skip:
            continue
        if isinstance(t, (ast.FunctionDef, ast.AsyncFunctionDef,
                          ast.ClassDef)):
            out.add(t.name)
        elif isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
            out.add(t.id)
        elif isinstance(t, ast.alias):
            out.add((t.asname or t.name).split('.')[0])
        elif isinstance(t, ast.ExceptHandler) and t.name:
            out.add(t.name)
    return out


def loads_shallow(node):
    """Names read by this node, excluding SEPARATE SCOPES.

    Nested functions, lambdas AND comprehensions are all skipped, because
    all three resolve names in their own scope: a closure resolves at call
    time, and a comprehension's target is not a function local at all.
    Descending into them produced every remaining false positive in v3 --
    a genexp's own `f` was flagged whenever some unrelated `f` existed as
    a real local later in the function.
    """
    skip = set()
    for t in ast.walk(node):
        if isinstance(t, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                      + _COMPREH):
            for sub in ast.walk(t):
                if sub is not t:
                    skip.add(id(sub))
    return [(t.id, t.lineno) for t in ast.walk(node)
            if id(t) not in skip and isinstance(t, ast.Name)
            and isinstance(t.ctx, ast.Load)]


def walk(stmts, seen, later, out):
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef,
                           ast.ClassDef)):
            seen.add(st.name)                    # body resolved at call time
            continue
        if isinstance(st, _COMPOUND):
            head = []
            for f in ('test', 'iter'):
                if getattr(st, f, None) is not None:
                    head += loads_shallow(getattr(st, f))
            for item in getattr(st, 'items', []):
                head += loads_shallow(item.context_expr)
            for name, line in head:
                if name in later and name not in seen:
                    out.append((line, name))
            if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                body_seen = set(seen) | binds(st)
                walk(st.body, body_seen, later, out)
                walk(st.orelse, body_seen, later, out)
            else:
                # `with X as z:` binds z FOR THE BODY, and `except E as e`
                # binds e for the handler. Not crediting those flagged
                # every use of a with-target as unbound.
                body_seen = set(seen)
                for item in getattr(st, 'items', []):
                    if item.optional_vars is not None:
                        body_seen |= binds(item.optional_vars)
                for branch in ('body', 'orelse', 'finalbody'):
                    walk(getattr(st, branch, []), set(body_seen), later, out)
                for h in getattr(st, 'handlers', []):
                    h_seen = set(body_seen)
                    if getattr(h, 'name', None):
                        h_seen.add(h.name)
                    walk(h.body, h_seen, later, out)
            seen |= binds(st)
            continue
        for name, line in loads_shallow(st):
            if name in later and name not in seen:
                out.append((line, name))
        seen |= binds(st)


def check(fn):
    later = set()
    for st in fn.body:
        later |= binds(st)
    seen = {a.arg for a in list(fn.args.args) + list(fn.args.kwonlyargs)
            + list(getattr(fn.args, 'posonlyargs', []))}
    if fn.args.vararg:
        seen.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        seen.add(fn.args.kwarg.arg)
    out = []
    walk(fn.body, seen, later, out)
    return out


def main():
    bad = 0
    for path in sys.argv[1:]:
        try:
            tree = ast.parse(open(path).read())
        except SyntaxError as e:
            print(f'SYNTAX {path}:{e.lineno}: {e.msg}')
            bad += 1
            continue
        found = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found += [(ln, nm, node.name) for ln, nm in check(node)]
        if found:
            bad += 1
            print(f'FAIL {path}')
            for ln, nm, fn in sorted(set(found))[:20]:
                print(f'  line {ln}: {nm!r} read before binding in {fn}()')
        else:
            print(f'OK   {path}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
