"""training records keep ACCEPTED steps only (Sanaa ruling 18 Oct: records of rejected steps are a bug, fixed in
rhem2.py step()). Steep Burgers kappa0 = 0.1, a = 0.95, Nt = 8: all 5 constant steps are corrected to an inadmissible
state (u <= 0) and redone by substeps; before the fix they left 5 records (one per rejection = ninadm), now 0."""
from HighOrderIntegration.equations import FAMILIES
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational

def _run(fam, kw, Nt):
    eq = FAMILIES[fam](**kw); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec)
    u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp'); return eq, rec, s.c, u

def test_rejected_step_records_are_dropped():
    eq, rec, c, u = _run('F3', dict(case='steep', kappa0=0.1, amp=0.95), 8)
    assert u is not None and c.ninadm == 5                      # 5 rejections: 5 bad records before the fix
    assert all(eq.admissible(r['u1']) for r in rec)             # no inadmissible record left
    assert len(rec) == c.nsteps - c.nsubfb == 0                 # one record per accepted constant step

def test_accepted_run_record_count_unchanged():
    eq, rec, c, u = _run('F1', dict(M=128), 16)
    assert c.nsubfb == 0 and len(rec) == c.nsteps == 13         # expects Nt - 3 (current ramp start); the 18 Oct exact start gave Nt - 2 (DECISIONS 19 Oct)
