"""Build the VERSIONED runner E31/code/e31_run_x4n.py (+ its chain script e31_job_x4n.slurm) from the COMMITTED
e31_run_x3.py / e31_job_x3.slurm (git HEAD blobs): the header paragraph, the X4N tokens in the allowed option set, and
six gated insertions (x4s_newton.py imported only when an X4N token is present):
  P  parse + macro expansion right after the X3 split;  U  E_deg3 estimator unlock before X4S.refuse;
  S  the Newton step subclass (outermost) in step_setup;  R  the e1r / onecorr rule after the conv install;
  Q  the per-step record in post_step;  W  the row key 'x4n'.
Without an X4N token the runner executes the same statements as e31_run_x3.py plus 'X4N_ON = False'-type assignments.
Own file names: the live chains on e31_run_x3.py / e31_run.py are never touched.
    python build_runner_x4n.py      -> prints source commit, sha256 in / out, changed-line count
"""
import difflib
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
TOKS = ', "xhess", "xnohess", "e1r", "onecorr", "adaptcorr"'
TOK_OLD = '"hpred", "psbdf2", "edeg3", "p9pc", "p9pc20"} | set(SLOPE_ARMS) | set(FWR_ARMS), opts'
TOK_NEW = '"hpred", "psbdf2", "edeg3", "p9pc", "p9pc20"' + TOKS + '} | set(SLOPE_ARMS) | set(FWR_ARMS), opts'
P_OLD = '    REFMODE["legacy"] = kind in ("SMOKE", "IDCHK", "XDUMP", "XREPLAY")\n'
P_NEW = (
    '    X4N_ON = any(o in opts for o in ("xhess", "xnohess", "e1r", "onecorr", "adaptcorr"))   # X4N, OFF by default\n'
    '    X4NS.update(on=False, mod=None, tan=None)\n'
    '    x4n_deg3 = None\n'
    '    if X4N_ON:                                        # X4N Newton corrector (x4s_newton.py): macros expanded here\n'
    '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
    '        import x4s_newton as X4NM\n'
    '        opts = X4NM.parse(opts, kind, others=wins)      # WINS arms (+e1f*) are split off above\n'
    '        X4NS.update(on=X4NM.X4N["tan"] is not None, mod=X4NM, tan=X4NM.X4N["tan"])\n'
    + P_OLD)
U_OLD = '        X4S.refuse(opts, kind, starter, setname)\n'
U_NEW = ('        if X4N_ON:                                    # X4N: E_deg3 EW_om (numerics v2) for +embest/+embnd\n'
         '            x4n_deg3 = X4NM.unlock_deg3_estimator(X4S, opts)\n' + U_OLD)
S_OLD = '    return dict(fam=fam, arm=arm, conf=conf, cls=cls, cap=cap, cfg=cfg, vcfg=vcfg, table1=chk)\n'
S_NEW = ('    if X4NS["on"]:                                    # X4N +xhess/+xnohess: Newton tangent (outermost subclass)\n'
         '        cls = X4NS["mod"].newton_cls(cls, cx, F.R, Z.jax, X4NS["tan"], cap, HEMS["mod"])\n'
         '        chk["x4n"] = {"tangent": X4NS["tan"], "items": list(conf["items"]), "cls": cls.__name__}\n'
         + S_OLD)
D_OLD = '# ---------------------------------------------------------------- references, norms, states\n'
D_NEW = 'X4NS = {"on": False, "mod": None, "tan": None}      # X4N Newton corrector (x4s_newton.py), OFF by default\n\n\n' + D_OLD
R_OLD = '    if "conv" in opts:\n        install_conv()\n'
R_NEW = R_OLD + ('    if X4N_ON and X4NM.X4N["e1r"]:                   # X4N +e1r / +onecorr: over guard + stall2g (+ conv refused)\n'
                 '        X4NM.install_rule(F, Z.X, X4NM.X4N["onecorr"])\n')
Q_OLD = '    rec["deferred_passes"] = deferred_of(rec)\n    return rec\n'
Q_NEW = ('    if X4NS["on"]:                                    # X4N: per-step record + this tangent\'s f-law (additive key)\n'
         '        X4NS["mod"].post(rec, st)\n' + Q_OLD)
W_OLD = '    if x3_info is not None:\n        row["x3"] = x3_info\n'
W_NEW = W_OLD + ('    if X4N_ON:\n'
                 '        row["x4n"] = X4NM.summary(dict(X4NM.X4N, mod=None, deg3_estimator=x4n_deg3))\n')
HEAD0 = '"""VERSIONED COPY e31_run_x3.py (X3 lane'


def blob(name):
    return subprocess.run(["git", "show", "HEAD:./" + name], cwd=E31C, capture_output=True, check=True).stdout


def build():
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "e31_run_x3.py"], cwd=E31C, capture_output=True,
                            text=True, check=True).stdout.strip()
    src = blob("e31_run_x3.py")
    s = src.decode("utf-8")
    pairs = ((TOK_OLD, TOK_NEW), (P_OLD, P_NEW), (U_OLD, U_NEW), (S_OLD, S_NEW), (D_OLD, D_NEW), (R_OLD, R_NEW),
             (Q_OLD, Q_NEW), (W_OLD, W_NEW))
    for a, _ in pairs + ((HEAD0, None),):
        assert "\r" not in s and s.count(a) == 1, ("e31_run_x3.py layout changed: update the builder", a[:50])
    hdr = ('"""VERSIONED COPY e31_run_x4n.py (X4 Newton corrector, built by X4_hem_novelty/scheme/code/build_runner_x4n.py):\n'
           'e31_run_x3.py at commit %s (sha256 %s...) + the tokens +xhess / +xnohess / +e1r / +onecorr / +adaptcorr\n'
           '(x4s_newton.py, imported only when present).  Own name and own chain script (e31_job_x4n.slurm): the chains on\n'
           'e31_run_x3.py never see it.\n\n' % (commit, hashlib.sha256(src).hexdigest()[:8]))
    out = s
    for a, b in pairs:
        out = out.replace(a, b)
    out = out.replace(HEAD0, hdr + HEAD0[3:])
    job = blob("e31_job_x3.slurm").decode("utf-8")
    assert "\r" not in job and "# X3 VERSIONED CHAIN (2026-10-15):" in job
    job2 = job.replace("e31_run_x3.py", "e31_run_x4n.py").replace("e31_job_x3.slurm", "e31_job_x4n.slurm").replace(
        "# X3 VERSIONED CHAIN (2026-10-15):",
        "# X4N VERSIONED CHAIN (2026-10-15, copy of e31_job_x3.slurm by build_runner_x4n.py):")
    return commit, src, s, out, job2


def main():
    commit, src, s, out, job2 = build()
    p = os.path.join(E31C, "e31_run_x4n.py")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    pj = os.path.join(E31C, "e31_job_x4n.slurm")
    with open(pj, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(job2)
    nd = sum(1 for ln in difflib.unified_diff(s.splitlines(), out.splitlines(), lineterm="", n=0)
             if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    print("e31_run_x3.py@%s %s -> e31_run_x4n.py %s (%d changed lines); e31_job_x4n.slurm %s" % (
        commit, hashlib.sha256(src).hexdigest(), hashlib.sha256(out.encode()).hexdigest(), nd,
        hashlib.sha256(job2.encode()).hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
