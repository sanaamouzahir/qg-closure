"""Machine check of deploy.sh's REMOTE half (the 22 Oct failure: the dry run never ran it).

    python -B experiments/S5_3d/code/test_deploy.py        (laptop; needs WSL with bash, base64, tar, sha256sum)

For each manifest format (GNU text "<hash>  <file>" and binary "<hash> *<file>", the one Git Bash's sha256sum writes):
deploy.sh --sim-home <WSL temp dir> builds the payload of experiments/S5_3d at HEAD and runs the SAME remote script it
would send to ORCD, locally under WSL, with HOME replaced by the temp dir.  Asserted:
  * the script prints 'DEPLOY OK <n> files' and exits 0;
  * in the simulated home, `sha256sum -c` of the kept DEPLOY_MANIFEST.sha256 passes for every file, run in the tree;
  * no file whose name starts with '*' was created (the bug), and the number of deployed files equals the manifest's.
The test is started from the current directory, which may be the subst drive V: (deploy.sh must cd to a C: directory
before wsl.exe).  The temp dirs are removed at the end.

test_cr_check_binary_allowlist (27 Oct: the two init .npz files were refused as "CR bytes"): on a throwaway git repo,
CR bytes inside .npz / .npy / .pkl / .pt files are NOT refused and those files are in the manifest with their exact
sha256 (and, when WSL is there, survive the simulated remote sha checks); a CR in a text file (.py, and a '.npz.txt'
name, so the allowlist is suffix-exact) is still refused with exit 2.
"""
import hashlib
import re
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
DEPLOY = os.path.join(S5, "deploy.sh")
SI = "Stable_implicit_ML_augmented_time_integration_scheme"


def wsl(cmd):
    r = subprocess.run(["wsl.exe", "-e", "bash", "-c", cmd], capture_output=True, text=True, cwd=os.environ.get(
        "USERPROFILE", "C:\\"))
    return r.returncode, r.stdout, r.stderr


def bash():
    for b in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
        if os.path.exists(b):
            return b
    return "bash"


def one(mode, dest=None):
    """one deploy into a fresh simulated home; dest = None (the default tree) or a --dest path (a separate tree)"""
    rc, out, err = wsl("mktemp -d /tmp/s5deploy_test.XXXXXX")
    assert rc == 0, err
    home = out.strip()
    base = home if dest is None else "%s/%s" % (home, dest)
    try:
        args = [bash(), DEPLOY, "--paths", "experiments/S5_3d", "--sim-home", home, "--manifest-mode", mode]
        if dest is not None:
            args += ["--dest", dest]
        r = subprocess.run(args, capture_output=True, text=True)
        tail = (r.stdout + r.stderr)[-1500:]
        assert r.returncode == 0 and "DEPLOY OK" in r.stdout, (mode, dest, r.returncode, tail)
        ok_line = [ln for ln in r.stdout.splitlines() if ln.startswith("DEPLOY OK")][0]
        rc, out, err = wsl("cd %s/%s && sha256sum -c --quiet DEPLOY_MANIFEST.sha256 && wc -l < DEPLOY_MANIFEST.sha256 && "
                           "find . -type f ! -name DEPLOY_MANIFEST.sha256 | wc -l && find %s -name '[*]*' | wc -l"
                           % (base, SI, home))
        assert rc == 0, ("in-place sha256sum -c failed", mode, dest, out, err)
        n_man, n_files, n_star = [int(x) for x in out.split()]
        assert n_star == 0, ("files named with a leading '*'", mode, dest, n_star)
        assert n_files == n_man, ("deployed files != manifest lines", mode, dest, n_files, n_man)
        rc, man, _ = wsl("head -2 %s/%s/DEPLOY_MANIFEST.sha256" % (base, SI))
        assert (" *" in man) == (mode == "binary"), (mode, dest, man)
        extra = ""
        if dest is not None:
            # the DEFAULT tree ($HOME/<SI>) and the default staging dir ($HOME/.s5_deploy) must be untouched
            rc, out, _ = wsl("test -e %s/%s && echo MAIN_TOUCHED; test -e %s/.s5_deploy && echo STAGE_IN_HOME; "
                             "ls -A %s" % (home, SI, home, home))
            assert "MAIN_TOUCHED" not in out and "STAGE_IN_HOME" not in out, ("default tree written", dest, out)
            assert out.split() == [dest.split("/")[0]], ("unexpected entries in the home", dest, out)
            extra = "; default tree untouched (home holds only %s/)" % dest.split("/")[0]
        print("== %s manifest%s: %s; in-place sha256sum -c OK for %d files; no '*' names%s"
              % (mode, "" if dest is None else " --dest " + dest, ok_line, n_man, extra))
    finally:
        wsl("rm -rf -- '%s'" % home)


def bad_dest(dest):
    """an absolute / '..' / odd --dest is refused before anything is built or sent"""
    r = subprocess.run([bash(), DEPLOY, "--dry-run", "--paths", "experiments/S5_3d", "--dest", dest],
                       capture_output=True, text=True)
    assert r.returncode == 64 and "--dest" in r.stderr, (dest, r.returncode, r.stdout[-300:], r.stderr[-300:])
    print("== --dest %r refused (exit 64)" % dest)


def test_deploy_remote_half():
    rc, _, _ = wsl("command -v sha256sum base64 tar >/dev/null")
    if rc != 0:
        print("SKIP: WSL bash with sha256sum / base64 / tar not available")
        return
    for mode in ("text", "binary"):
        one(mode)
    for mode in ("text", "binary"):
        one(mode, dest="s5_trees/test")
    for d in ("/abs/path", "s5_trees/../x", "~/x", "a b"):
        bad_dest(d)


def _git(repo, *a):
    r = subprocess.run(["git", "-C", repo, "-c", "core.autocrlf=false", "-c", "user.name=t", "-c", "user.email=t@t"] +
                       list(a), capture_output=True, text=True)
    assert r.returncode == 0, (a, r.stderr)
    return r.stdout


def test_cr_check_binary_allowlist():
    repo = tempfile.mkdtemp(prefix="s5deploy_cr_")
    try:
        d = os.path.join(repo, SI, "experiments", "S5_3d")
        os.makedirs(d)
        blobs = {"init.npz": b"PK\x03\x04\r\n\x00\r\x1a\xff", "a.npy": b"\x93NUMPY\r\n", "w.pkl": b"\x80\x04\r\n.",
                 "m.pt": b"PK\r\r\n", "ok.py": b"print(1)\n"}
        for n, b in blobs.items():
            with open(os.path.join(d, n), "wb") as fh:
                fh.write(b)
        _git(repo, "init", "-q")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "binary files with CR bytes")
        r = subprocess.run([bash(), DEPLOY, "--dry-run", "--wt", repo, "--paths", "experiments/S5_3d"],
                           capture_output=True, text=True)
        assert r.returncode == 0 and "DRY RUN" in r.stdout, (r.returncode, r.stdout[-800:], r.stderr[-800:])
        assert "REFUSE" not in r.stderr, r.stderr
        for n, b in blobs.items():                     # every file in the manifest with its exact sha256
            line = "%s  experiments/S5_3d/%s" % (hashlib.sha256(b).hexdigest(), n)
            assert line in r.stdout, (n, line)
        print("== binary allowlist: .npz .npy .pkl .pt with CR bytes accepted, all %d files in the manifest with their "
              "sha256" % len(blobs))
        rc, _, _ = wsl("command -v sha256sum base64 tar >/dev/null")
        if rc == 0:                                    # the remote half's sha checks on the same binary payload
            rc, out, err = wsl("mktemp -d /tmp/s5deploy_cr.XXXXXX")
            home = out.strip()
            try:
                r2 = subprocess.run([bash(), DEPLOY, "--wt", repo, "--paths", "experiments/S5_3d", "--sim-home", home],
                                    capture_output=True, text=True)
                assert r2.returncode == 0 and "DEPLOY OK" in r2.stdout, (r2.returncode, (r2.stdout + r2.stderr)[-800:])
                print("== binary payload through the simulated remote half: %s" %
                      [ln for ln in r2.stdout.splitlines() if ln.startswith("DEPLOY OK")][0])
            finally:
                wsl("rm -rf -- '%s'" % home)
        else:
            print("== (WSL not available: remote half of the binary payload not run)")
        for n, b in (("bad.py", b"a = 1\r\nb = 2\n"), ("x.npz.txt", b"note\r\n")):
            with open(os.path.join(d, n), "wb") as fh:
                fh.write(b)
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "text with CR: " + n)
            r = subprocess.run([bash(), DEPLOY, "--dry-run", "--wt", repo, "--paths", "experiments/S5_3d"],
                               capture_output=True, text=True)
            assert r.returncode == 2 and ("REFUSE CR bytes in experiments/S5_3d/%s" % n) in r.stderr, (
                n, r.returncode, r.stderr[-600:])
            assert "init.npz" not in r.stderr, r.stderr
            os.remove(os.path.join(d, n))
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", "remove " + n)
            print("== text file with CR (%s) still refused, exit 2" % n)
    finally:
        shutil.rmtree(repo, ignore_errors=True)


GATE_RE = re.compile(r"^[ \t]*chk \$D/(\S+) [0-9a-f]{64}", re.M)


def _deploy_rules():
    """deploy.sh's own default paths and extras-list path, parsed from the script (one source of truth)"""
    with open(DEPLOY, encoding="utf-8") as fh:
        s = fh.read()
    paths = re.search(r'^PATHS_DEFAULT="([^"]+)"', s, re.M).group(1).split()
    extra = re.search(r"^EXTRA_REL=(\S+)", s, re.M).group(1)
    return paths, extra


def _extras(si_root, extra_rel):
    p = os.path.join(si_root, extra_rel)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        return [ln.split("#", 1)[0].strip() for ln in fh if ln.split("#", 1)[0].strip()]


def test_gates_shipped():
    """27 Oct (GPU smokes 27081039/40 stopped at the sha gate of p3_cases.py: gated, imported, never shipped).
    (A) THIS tree: every `chk $D/<path> <sha>` gate of every shipped .slurm / .sh names a file in the default payload
        (tracked files under deploy.sh's default paths + deploy_extra.txt); every g7_stamp GATED file is shipped.
    (B) the REAL deploy.sh on a throwaway repo: a gate naming an unshipped file is refused (exit 2); listing it in
        deploy_extra.txt ships it with its exact sha256; an extras entry that is not a tracked file is refused (exit 2);
        a --paths partial deploy only NOTEs the unshipped gate.
    (C) when HEAD already carries deploy_extra.txt: deploy.sh --dry-run of THIS worktree at HEAD exits 0 and its manifest
        holds every g7 gated file with the gated sha256 (run after the commit, before the deploy)."""
    si_root = os.path.dirname(os.path.dirname(S5))
    paths, extra_rel = _deploy_rules()
    r = subprocess.run(["git", "-C", si_root, "ls-files", "-z", "--"] + paths, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    payload = set(f for f in r.stdout.split("\0") if f)
    payload.add(extra_rel)                                   # the list itself (new files: tracked once committed)
    r = subprocess.run(["git", "-C", si_root, "ls-files", "-z"], capture_output=True, text=True)
    tracked = set(f for f in r.stdout.split("\0") if f)
    extras = _extras(si_root, extra_rel)
    untracked = [x for x in extras if x not in tracked]
    assert not untracked, ("deploy_extra.txt entries that are not tracked files (deploy.sh would refuse)", untracked)
    payload |= set(extras)
    missing, n_gates = {}, 0
    for f in sorted(payload):
        if not f.endswith((".slurm", ".sh")) or not os.path.exists(os.path.join(si_root, f)):
            continue
        with open(os.path.join(si_root, f), encoding="utf-8", errors="replace") as fh:
            for g in GATE_RE.findall(fh.read()):
                n_gates += 1
                if g not in payload:
                    missing.setdefault(g, []).append(f)
    assert not missing, ("gated files outside the deploy payload: add them to %s" % extra_rel, missing)
    sys.path.insert(0, os.path.join(S5, "g7port", "job"))
    import g7_stamp
    notshipped = [g for g in g7_stamp.GATED if g not in payload]
    assert not notshipped, ("g7_stamp GATED files not shipped", notshipped)
    assert "experiments/P3_physics_variety/shared_code/p3_cases.py" in payload
    print("== (A) this tree: %d gates in the shipped job scripts, all name shipped files (%d extras; %d g7 gated files)"
          % (n_gates, len(extras), len(g7_stamp.GATED)))

    repo = tempfile.mkdtemp(prefix="s5deploy_gates_")
    try:
        d = os.path.join(repo, SI, "experiments", "S5_3d")
        p3 = os.path.join(repo, SI, "experiments", "P3x")
        os.makedirs(d)
        os.makedirs(p3)
        xb = b"print('p3')\n"
        xs = hashlib.sha256(xb).hexdigest()
        with open(os.path.join(p3, "x.py"), "wb") as fh:
            fh.write(xb)
        with open(os.path.join(d, "in.py"), "wb") as fh:
            fh.write(b"pass\n")
        with open(os.path.join(d, "j.slurm"), "wb") as fh:
            fh.write(("#!/bin/bash\nchk $D/experiments/S5_3d/in.py %s\nchk $D/experiments/P3x/x.py %s\n"
                      % (hashlib.sha256(b"pass\n").hexdigest(), xs)).encode())
        _git(repo, "init", "-q")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "a gate on a file outside the payload")

        def dry(*extra):
            return subprocess.run([bash(), DEPLOY, "--dry-run", "--wt", repo] + list(extra), capture_output=True,
                                  text=True)
        r = dry()
        assert r.returncode == 2 and "REFUSE gated but not shipped: experiments/P3x/x.py" in r.stderr, (
            r.returncode, r.stdout[-600:], r.stderr[-600:])
        assert "in.py" not in r.stderr, r.stderr
        print("== (B) gate on an unshipped file: refused, exit 2")
        r = dry("--paths", "experiments/S5_3d")
        assert r.returncode == 0 and "NOTE --paths payload: 1 gated file(s) not shipped" in r.stdout, (
            r.returncode, r.stdout[-600:], r.stderr[-600:])
        print("== (B) the same with --paths: NOTE, exit 0")
        with open(os.path.join(d, "deploy_extra.txt"), "wb") as fh:
            fh.write(b"# test\nexperiments/P3x/x.py   # the gated file\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "ship it via deploy_extra.txt")
        r = dry()
        assert r.returncode == 0 and ("%s  experiments/P3x/x.py" % xs) in r.stdout and "(+ 1 from" in r.stdout, (
            r.returncode, r.stdout[-800:], r.stderr[-600:])
        print("== (B) listed in deploy_extra.txt: shipped with its sha256, exit 0")
        with open(os.path.join(d, "deploy_extra.txt"), "ab") as fh:
            fh.write(b"experiments/P3x/nope.py\nexperiments/P3x\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "bad extras")
        r = dry()
        assert r.returncode == 2 and "lists experiments/P3x/nope.py: not a tracked file" in r.stderr and \
            "lists experiments/P3x: not a tracked file" in r.stderr, (r.returncode, r.stderr[-600:])
        print("== (B) extras entry that is not a tracked file (missing / a directory): refused, exit 2")
    finally:
        shutil.rmtree(repo, ignore_errors=True)

    wt = subprocess.run(["git", "-C", si_root, "rev-parse", "--show-toplevel"], capture_output=True,
                        text=True).stdout.strip()
    has = subprocess.run(["git", "-C", wt, "cat-file", "-e", "HEAD:%s/%s" % (SI, extra_rel)], capture_output=True)
    if has.returncode != 0:
        print("== (C) SKIP: HEAD has no %s yet (run again after the commit, before the deploy)" % extra_rel)
        return
    r = subprocess.run([bash(), DEPLOY, "--dry-run", "--wt", wt], capture_output=True, text=True)
    assert r.returncode == 0 and "DRY RUN" in r.stdout, (r.returncode, r.stdout[-600:], r.stderr[-1500:])
    head = subprocess.run(["git", "-C", wt, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    bad = []
    for g in g7_stamp.GATED:
        b = subprocess.run(["git", "-C", wt, "show", "HEAD:%s/%s" % (SI, g)], capture_output=True).stdout
        if ("%s  %s" % (hashlib.sha256(b).hexdigest(), g)) not in r.stdout:
            bad.append(g)
    assert not bad, ("g7 gated files missing from the HEAD manifest", bad)
    with open(os.path.join(S5, "g7port", "job", "g7port_smoke_gpu.slurm"), encoding="utf-8") as fh:
        want = dict((g, h) for g, h in re.findall(r"^chk \$D/(\S+) ([0-9a-f]{64})", fh.read(), re.M))
    stale = [g for g in want if ("%s  %s" % (want[g], g)) not in r.stdout]
    assert not stale, ("HEAD manifest sha differs from the smoke's gate (restamp + commit)", stale)
    print("== (C) deploy.sh --dry-run at HEAD %s: exit 0; all %d g7 gated files shipped with the gated sha256"
          % (head[:8], len(g7_stamp.GATED)))


if __name__ == "__main__":
    test_gates_shipped()
    test_cr_check_binary_allowlist()
    test_deploy_remote_half()
    print("ALL PASS")
