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


if __name__ == "__main__":
    test_cr_check_binary_allowlist()
    test_deploy_remote_half()
    print("ALL PASS")
