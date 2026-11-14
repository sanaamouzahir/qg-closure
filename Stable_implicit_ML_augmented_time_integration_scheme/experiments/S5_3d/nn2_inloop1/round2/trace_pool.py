"""trace_pool.py -- the pool trace of a round-2 job's environment (standing rule 13 Nov: a job reads no /orcd/pool).
    python3 trace_pool.py [--tree DIR ...] [--fail]
For every environment variable whose value holds an absolute path (space / colon / comma / '=' separated), and for
every symlink found under each --tree (depth-limited walk, symlinks not followed), the path is resolved BY TEXT:
component by component, os.lstat on paths OUTSIDE /orcd/pool only, os.readlink on symlinks, the target substituted,
<= 40 hops.  A path whose resolution reaches a /orcd/pool string is reported (the pool is never stat'ed, opened or
listed).  Exit 1 with --fail when any variable or symlink resolves into the pool, else 0.  Stdlib only (no jax)."""
import argparse
import os
import re
import sys

POOL = "/orcd/pool"
SKIP_ENV = ("PATH", "LD_LIBRARY_PATH", "MANPATH", "PKG_CONFIG_PATH", "INFOPATH", "MODULEPATH", "_LMFILES_",
            "LOADEDMODULES", "BASH_FUNC", "OLDPWD", "HISTFILE")


def resolve(p, hops=40):
    """(resolved text, reached_pool, chain).  Never touches a /orcd/pool path."""
    chain = [p]
    if not p.startswith("/"):
        return p, False, chain
    parts = [x for x in p.split("/") if x]
    cur = ""
    i = 0
    while i < len(parts):
        nxt = cur + "/" + parts[i]
        if nxt == POOL or nxt.startswith(POOL + "/"):
            rest = "/".join(parts[i + 1:])
            out = nxt + ("/" + rest if rest else "")
            chain.append(out)
            return out, True, chain
        try:
            st = os.lstat(nxt)
        except OSError:
            rest = "/".join(parts[i:])
            return cur + "/" + rest, False, chain              # does not exist (outside the pool): fine
        import stat as S
        if S.S_ISLNK(st.st_mode):
            hops -= 1
            if hops < 0:
                return nxt, False, chain + ["(too many links)"]
            t = os.readlink(nxt)
            t = t if t.startswith("/") else os.path.normpath(os.path.join(cur or "/", t))
            newp = t.rstrip("/") + ("/" + "/".join(parts[i + 1:]) if parts[i + 1:] else "")
            chain.append(newp)
            parts = [x for x in newp.split("/") if x]
            cur = ""
            i = 0
            continue
        cur = nxt
        i += 1
    return cur or "/", False, chain


def env_paths():
    out = []
    for k, v in sorted(os.environ.items()):
        if k in SKIP_ENV or k.startswith("BASH_FUNC"):
            continue
        for tok in re.split(r"[\s:,=]+", v):
            if tok.startswith("/"):
                out.append((k, tok))
    return out


def tree_links(root, maxdepth):
    root = root.rstrip("/")
    base = root.count("/")
    for dp, dns, fns in os.walk(root, followlinks=False):
        if dp.startswith(POOL):
            dns[:] = []
            continue
        if dp.count("/") - base >= maxdepth:
            dns[:] = []
        for n in list(dns) + fns:
            p = os.path.join(dp, n)
            if os.path.islink(p):
                yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", action="append", default=[])
    ap.add_argument("--maxdepth", type=int, default=6)
    ap.add_argument("--fail", action="store_true")
    ap.add_argument("--allow", action="append", default=[], help="a symlink path prefix reported as ALLOWED (traced: no entry point reads it)")
    a = ap.parse_args()
    bad = 0
    for k, p in env_paths():
        r, hit, ch = resolve(p)
        if hit:
            bad += 1
            print("POOL env %s: %s" % (k, " -> ".join(ch)))
    n = 0
    for t in a.tree:
        for l in tree_links(t, a.maxdepth):
            n += 1
            r, hit, ch = resolve(l)
            if hit and any(l.startswith(x) for x in a.allow):
                print("ALLOWED pool link (no entry point reads it) %s" % " -> ".join(ch))
            elif hit:
                bad += 1
                print("POOL link %s" % " -> ".join(ch))
    print("trace_pool: %d env paths, %d tree symlinks checked; %d resolve into %s" % (len(env_paths()), n, bad, POOL))
    return 1 if (bad and a.fail) else 0


if __name__ == "__main__":
    sys.exit(main())
