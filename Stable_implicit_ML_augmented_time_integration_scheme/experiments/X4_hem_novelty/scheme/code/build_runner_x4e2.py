"""Build the W-form record v2 files (Opus judge 2026-10-16, E31 report/ESTIMATOR_P9_WFORM_20261016.md section 3):
    X4_hem_novelty/scheme/code/x4s_eform_v2.py  = x4s_eform.py@3de260d5 + token +wfacc
    E31_lock_scheme/code/e31_run_x4e2.py        = e31_run_x4e.py@c1885da9 importing x4s_eform_v2, knowing +wfacc
Both sources are the files DEPLOYED on ORCD (shas asserted).  They are never edited in place: the +lpred chain
(job 26016355) imports them (L017).

Why (job 26016354, e31_X4wf, TIMEOUT at 6 h): +wform measures the true W-form residual at EVERY counted residual
evaluation (G0 and every Newton pass, ramp steps included), each with 3 tight shifted solves (GMRES to a true
residual 1e-11, frozen-kappa factor preconditioner at tau 1e-8).  At 128^3 that is about 220-270 s per evaluation:
the SMOKE (35 ramp + ~15 march evaluations) took 3 h 11 min and the 2600x cell was still in its first march step
after 2 h 45 min.  The audit question needs ONE number per march step: G_W at the accepted iterate.

+wfacc (record only, like +wform; the trajectory is untouched): the residual hook keeps only a REFERENCE to the
latest counted evaluation (self, u, F, (G, Gd)); post_step of a MARCH step measures it once (the last counted
residual of the Newton loop is the returned iterate: e10_reuse StepR.run evaluates an extra true G when it is not);
ramp steps measure nothing.  Same _measure, same solve tolerances (1e-11 true, tau_pc 1e-8), same record fields,
plus G_E_equals_stop_rule_last (the measured |G_E| equals the stop rule's last |G|, exact float compare),
s_hat_final, e_raw_final, t_wform_s.  The measurement runs after run_step has timed the step, so walls are clean.
+wform keeps its v1 meaning; +wform with +wfacc is refused.
    python build_runner_x4e2.py     -> writes both files (LF), prints sha256 and changed-line counts
"""
import difflib
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
MSRC, MSRC_SHA = os.path.join(HERE, "x4s_eform.py"), "3de260d5297d906229df766c3c20602c9653eaae0d56a25920b05b1f0f842462"
RSRC, RSRC_SHA = os.path.join(E31C, "e31_run_x4e.py"), "c1885da9f2c01ee83f282806e495a839b36fb15a85ded17437d572ba16398bdd"
MOUT, ROUT = os.path.join(HERE, "x4s_eform_v2.py"), os.path.join(E31C, "e31_run_x4e2.py")

MHEAD = '''"""VERSIONED COPY x4s_eform_v2.py (built by X4_hem_novelty/scheme/code/build_runner_x4e2.py, 2026-10-16):
x4s_eform.py@3de260d5 + the token +wfacc = the +wform record at the ACCEPTED iterate of each MARCH step only (one
measurement per step instead of one per counted residual, none on ramp steps).  Imported only by e31_run_x4e2.py.
Differs from x4s_eform.py@3de260d5 ONLY in the places marked "[v2]".
"""
'''
MEDITS = [
    ('TOKENS = ("wform", "lpred")\n',
     'TOKENS = ("wform", "wfacc", "lpred")                   # [v2] +wfacc\n'),
    ('    if "wform" in opts:\n        info["wform"] = _install_wform(R31)\n',
     '    assert not ("wform" in opts and "wfacc" in opts), ("+wform and +wfacc are exclusive", opts)   # [v2]\n'
     '    if "wform" in opts or "wfacc" in opts:\n'
     '        info["wform"] = _install_wform(R31, accepted_only=("wfacc" in opts))           # [v2]\n'),
    ('def _install_wform(R31):\n',
     'def _install_wform(R31, accepted_only=False):            # [v2] accepted_only = +wfacc\n'),
    ('    WF.update(on=True, set=O.CUR["set"],',
     '    WF.update(on=True, acc=bool(accepted_only), last=None, set=O.CUR["set"],   # [v2] acc, last\n             '),
    ('        out = base_geval(self, u, Fv)\n        if WF["on"]:\n',
     '        out = base_geval(self, u, Fv)\n'
     '        if WF["on"] and WF.get("acc"):                 # [v2] +wfacc: keep a reference only (measured in post_step)\n'
     '            WF["last"] = (self, u, Fv, out)\n'
     '        elif WF["on"]:\n'),
    ('        WF["evals"] = []\n        WF["cap"] = S.get("cap")\n',
     '        WF["evals"] = []\n        WF["last"] = None                                  # [v2]\n'
     '        WF["cap"] = S.get("cap")\n'),
    ('        out = orig_post(S, st, rec, fam, ramp)\n        ev = list(WF["evals"])\n',
     '        out = orig_post(S, st, rec, fam, ramp)\n'
     '        if WF.get("acc"):                              # [v2] +wfacc: march steps only, the last counted residual\n'
     '            last, WF["last"] = WF["last"], None\n'
     '            if ramp:\n'
     '                return out\n'
     '            t1 = time.perf_counter()\n'
     '            if last is None:\n'
     '                ev = {"k": 0, "unavailable": "no counted residual evaluation in this step"}\n'
     '            else:\n'
     '                try:\n'
     '                    ev = _measure(R31, last[0], last[1], last[2], last[3])\n'
     '                except Exception as ex:                   # noqa: BLE001  fail-soft: never fail a production cell\n'
     '                    ev = {"k": 0, "unavailable": "%s: %s" % (type(ex).__name__, str(ex)[:300])}\n'
     '            gl = (rec.get("G_norms_true") or [None])[-1]\n'
     '            rec["wform"] = {"mode": "wfacc: accepted (last counted) iterate of each march step", "evals": [ev],\n'
     '                            "at_last_eval": {k: ev.get(k) for k in ("G_E", "G_W", "G_W_over_u", "identity_rel",\n'
     '                                                                    "solve_rel_max")},\n'
     '                            "stop_fired": rec.get("stop_fired"),\n'
     '                            "G_E_equals_stop_rule_last": (ev.get("G_E") == gl) if gl is not None else None,\n'
     '                            "s_hat_final": rec.get("s_hat_final"), "e_raw_final": rec.get("e_raw_final"),\n'
     '                            "t_wform_s": time.perf_counter() - t1}\n'
     '            return out\n'
     '        ev = list(WF["evals"])\n'),
    ('    if "wform" not in R31.KEEP_RAMP:\n',
     '    if not accepted_only and "wform" not in R31.KEEP_RAMP:   # [v2] +wfacc records nothing on ramp steps\n'),
    ('    return {"set": WF["set"], "poles":',
     '    return {"mode": ("wfacc (accepted iterate, march steps)" if accepted_only else "wform (every true residual)"),  # [v2]\n'
     '            "set": WF["set"], "poles":'),
]

RHEAD = '''"""VERSIONED COPY e31_run_x4e2.py (E31 lane R, built by X4_hem_novelty/scheme/code/build_runner_x4e2.py, 2026-10-16):
e31_run_x4e.py as deployed on ORCD (sha256 c1885da9...) importing the E-form audit module under the versioned name
x4s_eform_v2.py (token +wfacc: W-form residual at the accepted iterate of each march step only) and recording its
name and sha in row["x4e"].  Run through e31_job_x4e2.slurm (one job, no successor, preflight on the deployed bytes).
Differs from e31_run_x4e.py@c1885da9 ONLY in the places marked "[x4e2]".
"""
'''
REDITS = [
    ('"p9pc", "p9pc20", "wform", "lpred"} | set(SLOPE_ARMS) | set(FWR_ARMS), opts\n',
     '"p9pc", "p9pc20", "wform", "wfacc", "lpred"} | set(SLOPE_ARMS) | set(FWR_ARMS), opts   # [x4e2] +wfacc\n'),
    ('    if "wform" in opts or "lpred" in opts:            # X4 E-form audit switches (x4s_eform.py), OFF by default\n',
     '    if "wform" in opts or "wfacc" in opts or "lpred" in opts:   # [x4e2] X4 E-form audit switches, OFF by default\n'),
    ('        import x4s_eform as X4E\n',
     '        import x4s_eform_v2 as X4E                    # [x4e2] versioned module (adds +wfacc)\n'),
    ('        row["x4e"] = x4e_info\n',
     '        row["x4e"] = dict(x4e_info, x4e_module=os.path.basename(X4E.__file__),   # [x4e2] provenance\n'
     '                          x4e_module_sha256=sha_file(X4E.__file__))\n'),
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def apply(src_path, want, head, edits, out_path):
    b = open(src_path, "rb").read()
    assert sha(b) == want, ("source is not the deployed file", src_path, sha(b))
    assert b"\r" not in b
    t = b.decode("utf-8")
    for old, new in edits:
        assert t.count(old) == 1, ("edit anchor not unique / missing", old[:80], t.count(old))
        t = t.replace(old, new)
    assert t.startswith('"""')
    out = head + t
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    nd = sum(1 for ln in difflib.unified_diff(b.decode("utf-8").splitlines(), out.splitlines(), lineterm="", n=0)
             if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    print("wrote %s sha256 %s (%d changed lines vs %s@%s)" % (out_path, sha(out.encode("utf-8")), nd,
                                                             os.path.basename(src_path), want[:8]))
    return out


def main():
    apply(MSRC, MSRC_SHA, MHEAD, MEDITS, MOUT)
    r = apply(RSRC, RSRC_SHA, RHEAD, REDITS, ROUT)
    # X4E must be bound in the same function as the row assembly (run_entry)
    i_imp, i_row = r.index("import x4s_eform_v2 as X4E"), r.index("x4e_module_sha256=sha_file(X4E.__file__)")
    i_def = r.rfind("\ndef run_entry(", 0, i_imp)
    assert i_def > 0 and r.find("\ndef ", i_imp, i_row) < 0, "X4E not bound in the same function as the row assembly"
    # the row key is reached only when x4e_info is not None, i.e. only when the import ran
    assert r.index("if x4e_info is not None:") < i_row
    return 0


if __name__ == "__main__":
    sys.exit(main())
