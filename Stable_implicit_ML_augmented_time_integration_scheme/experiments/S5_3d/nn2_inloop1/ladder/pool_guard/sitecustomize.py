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
