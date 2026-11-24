"""test_lk_nonet.py -- machine check of Sanaa's order (24 Nov): phase V makes NO network call (the reference is hardcoded).
  closure    the import closure of lk_valid.py over this folder's modules (AST, transitive) imports no network module
             (urllib, http, requests, ftplib, ssl, smtplib, lk_ref -- the old downloader) and none of its sources contains
             a curl / wget call; lk_valid imports socket ONLY inside install_no_network (the guard itself)
  slurm      lk_v.slurm calls no curl / wget / http(s) URL and sets no LK_REF
  guard      lk_valid.install_no_network(): a connect to zenodo.org:443, urllib.request.urlopen and getaddrinfo of a
             remote host all raise and are counted; a local AF_UNIX socketpair and 127.0.0.1 lookups still work
  refdata    lk_refdata pins the md5 of the four Zenodo files (32-hex each); the reduction (lk_refreduce, lk_fsample) is
             in lk_valid's closure, i.e. checked above to be network-free
    python -B test_lk_nonet.py"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FORBIDDEN = ("urllib", "http", "requests", "ftplib", "ssl", "smtplib", "lk_ref")
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-8s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def imports_of(path):
    """(module names imported anywhere in the file, names imported inside install_no_network)"""
    tree = ast.parse(open(path).read())
    allm, guard = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            allm.update(n.split(".")[0] for n in names)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "install_no_network":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Import):
                    guard.update(a.name.split(".")[0] for a in sub.names)
    return allm, guard


def closure(root="lk_valid"):
    local = {f[:-3] for f in os.listdir(HERE) if f.endswith(".py")}
    seen, todo, edges = set(), [root], {}
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        allm, guard = imports_of(os.path.join(HERE, m + ".py"))
        edges[m] = (allm, guard)
        todo.extend(x for x in allm if x in local)
    return seen, edges


def main():
    mods, edges = closure()
    bad = {}
    for m, (allm, guard) in edges.items():
        hit = sorted(x for x in allm if x in FORBIDDEN)
        sock = "socket" in allm and not (m == "lk_valid" and "socket" in guard)
        src = open(os.path.join(HERE, m + ".py")).read()
        calls = re.findall(r"[\"'](curl|wget)[\"']", src)
        if hit or sock or calls:
            bad[m] = dict(imports=hit, socket_outside_guard=sock, calls=calls)
    check("closure", not bad and "lk_ref" not in mods, modules=sorted(mods), bad=bad)
    sl = open(os.path.join(HERE, "lk_v.slurm")).read()
    code = "\n".join(ln for ln in sl.splitlines() if not ln.lstrip().startswith("#"))
    hits = re.findall(r"\b(curl|wget)\b|https?://|LK_REF=", code)
    check("slurm", not hits, hits=hits)
    import socket
    import urllib.request
    import lk_valid as V
    V.install_no_network()
    n0 = V.NET["blocked"]
    blocked = []
    for what, fn in (("connect", lambda: socket.create_connection(("zenodo.org", 443), timeout=5)),
                     ("urlopen", lambda: urllib.request.urlopen("https://zenodo.org/api/records/5803759", timeout=5)),
                     ("getaddrinfo", lambda: socket.getaddrinfo("zenodo.org", 443))):
        try:
            fn()
            blocked.append((what, False))
        except Exception as ex:  # noqa: BLE001
            blocked.append((what, "network access refused" in str(ex) or "network access refused" in repr(ex)))
    local_ok = True
    try:
        a, b = socket.socketpair()
        a.close()
        b.close()
        socket.getaddrinfo("127.0.0.1", 80)
    except Exception:  # noqa: BLE001
        local_ok = False
    check("guard", all(x for _w, x in blocked) and V.NET["blocked"] - n0 >= 3 and local_ok, blocked=blocked,
          counted=V.NET["blocked"] - n0, local_ok=local_ok)
    import lk_refdata as RD
    pins_ok = sorted(RD.REF_MD5) == ["5_2048_1_%d.h5" % t for t in (2, 4, 6, 8)] and         all(re.fullmatch(r"[0-9a-f]{32}", v) for v in RD.REF_MD5.values())
    check("refdata", pins_ok and {"lk_refreduce", "lk_fsample", "lk_refdata"} <= mods, md5=RD.REF_MD5)
    badn = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_nonet: %d checks, failed %s" % (len(RES), badn))
    return 0 if not badn else 1


if __name__ == "__main__":
    sys.exit(main())
