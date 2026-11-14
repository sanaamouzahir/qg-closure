"""pool guard (helper D, 13 Nov; standing rule: a job reads no /orcd/pool): with IL_POOL_GUARD=1 every open / listdir /
scandir of a path string under /orcd/pool raises at once (logged with the path) instead of blocking on a stalled pool
mount.  Paths are checked as given (no realpath, which could itself stat the pool)."""
import os
import sys

if os.environ.get("IL_POOL_GUARD") == "1":
    _P = "/orcd/pool/"

    def _hook(ev, args):
        if ev in ("open", "os.listdir", "os.scandir") and args:
            p = args[0]
            if isinstance(p, bytes):
                p = p.decode("utf-8", "replace")
            if isinstance(p, str) and p.startswith(_P):
                sys.stderr.write("[pool_guard] BLOCKED %s %s\n" % (ev, p))
                sys.stderr.flush()
                raise PermissionError("pool_guard: %s of %s (the job reads no /orcd/pool)" % (ev, p))
    sys.addaudithook(_hook)

# stall locator (13 Nov): with IL_FAULT_LOG set, every thread's Python stack is dumped to that file every 600 s
# (faulthandler, no ptrace), so a stalled process shows the exact file and line.
if os.environ.get("IL_FAULT_LOG"):
    import faulthandler
    _fl = open("%s.%d" % (os.environ["IL_FAULT_LOG"], os.getpid()), "a")
    faulthandler.dump_traceback_later(int(os.environ.get("IL_FAULT_EVERY", "600")), repeat=True, file=_fl)

# dead-pool short-circuit (14 Nov): pool folders DELETED from /orcd/pool (a stat on them hung 4 h 53 min, job 29018482).
# With IL_POOL_GUARD=1, os.stat / os.lstat (and so os.path.exists / isfile / isdir / lexists, pathlib) answer at once
# for any path under these prefixes: FileNotFoundError -- the truthful answer, they do not exist.  Path strings as given
# (os.fspath, no realpath).  Live pool folders (E4 restored 13 Nov, E5..E25, KB, S5_3d ...) are untouched.
if os.environ.get("IL_POOL_GUARD") == "1":
    DEAD_POOL = tuple("/orcd/pool/005/sanaamz/%s" % d for d in
                      ("E3", "E8b", "E12", "E16", "E17", "E26", "E27", "E29", "E30", "E31", "STV"))

    def _dead(p):
        try:
            s = os.fspath(p)
        except TypeError:
            return False
        if isinstance(s, bytes):
            s = s.decode("utf-8", "replace")
        return isinstance(s, str) and any(s == d or s.startswith(d + "/") for d in DEAD_POOL)

    def _wrap(fn, name):
        def w(path, *a, **k):
            if _dead(path):
                raise FileNotFoundError(2, "pool_guard: %s of a deleted pool folder" % name, os.fspath(path))
            return fn(path, *a, **k)
        w.__name__ = getattr(fn, "__name__", name)
        w._pool_guard = True
        return w
    if not getattr(os.stat, "_pool_guard", False):
        os.stat = _wrap(os.stat, "stat")
        os.lstat = _wrap(os.lstat, "lstat")
