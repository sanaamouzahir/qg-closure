"""The two-contexts-in-one-process machine check (ml3d/ctxguard.py).  Laptop JAX + JAX-Fluids (the 16^3 contexts of
experiments/S5_3d/code/ctx16.py); slow (~10 min on the laptop CPU); skipped when jax or ctx16.py is absent.

  alone       TGV16k025 (kappa0 0.025), the three-step scheme, 4 intervals at M = 2, in a process of its own: the reference
  guarded     TGV16 (kappa0 0.05) first in the same process, then the same TGV16k025 run: must equal the reference
              (same pass counts, final state to 1e-12 relative)
  ml3d_only   the same sequence with only ml3d/ctxguard on (the S5 kcache guard disabled): must equal the reference
  unguarded   the same sequence with both guards off (ML3D_CTX_GUARD=off and ctx16's own kcache.new_context disabled):
              must DIFFER from the reference (shows the guards are what fix it)

  python -B ml3d/tests/test_ctxguard.py"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402

CTX16 = os.path.join(_t3d.SI, 'experiments', 'S5_3d', 'code', 'ctx16.py')


def _run_case(split):
    from ml3d import splits3d, laptop
    from integrators.scheme import rhem3, march3
    s = splits3d.settings(split)[0]
    prob, fields, u0, t0, dt, t_end, rule, info = laptop.ctx16_factory(s, 2, 4)
    sch = rhem3.RHEM3(prob, fields=fields, start=rule)
    res = march3.march(sch, u0, t0, dt, t_end, start=rule)
    three = [r.get('npass') for r in res['records'] if r.get('kind') == 'three_step']
    return res, three, prob


def child(mode):
    import jax
    jax.config.update('jax_enable_x64', True)
    if mode in ("unguarded", "ml3d_only"):              # disable the S5 kcache guard (ml3d_only keeps ml3d/ctxguard;
        sys.path.insert(0, os.path.dirname(CTX16))       # kcache.new_context called inside ctx16.make_ctx (Agent A)
        try:
            import kcache
            kcache.new_context = lambda ops: []
        except ImportError:
            pass
    if mode in ('guarded', 'unguarded', 'ml3d_only'):    # TGV16 first, through the data lane (tight loops, L at every
        from ml3d import splits3d, laptop                # iterate): the sequence that showed the cross-context error
        from ml3d.v3 import data as D
        s0 = splits3d.settings('laptop16_train')[0]
        D.generate_run(s0, 2, 'laptop16_train', os.environ['ML3D_CTXG_OUT'] + '_data_' + mode, max_steps=4, crop=4,
                       ncrop=1, problem=laptop.ctx16_factory, pass_first=10, pass_every=1, field_every=1)
    res, three, prob = _run_case('laptop16_val')
    from ml3d import ctxguard
    u = np.asarray(res['u'])
    out = dict(mode=mode, status=res['status'], passes=three, norm=float(prob.norm(res['u'])), clears=ctxguard.clears())
    np.save(os.environ['ML3D_CTXG_OUT'] + '_%s.npy' % mode, u)
    print('CTXG ' + json.dumps(out), flush=True)


def _spawn(mode, out):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', ML3D_CTXG_OUT=out)
    if mode == 'unguarded':
        env['ML3D_CTX_GUARD'] = 'off'
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), 'child', mode], cwd=_t3d.SI, env=env,
                       capture_output=True, text=True, timeout=3600)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith('CTXG ')]
    assert p.returncode == 0 and lines, (mode, p.returncode, p.stderr[-2000:])
    return json.loads(lines[-1][5:]), np.load(out + '_%s.npy' % mode)


def test_two_contexts_one_process_jax():
    _t3d.need_jax()
    if not os.path.exists(CTX16):
        _t3d.skip('experiments/S5_3d/code/ctx16.py absent')
    out = os.path.join(_t3d.tmpdir(), 'ctxg')
    ref, ua = _spawn('alone', out)
    gd, ug = _spawn('guarded', out)
    mo, um = _spawn('ml3d_only', out)
    ung, uu = _spawn('unguarded', out)
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))         # noqa: E731
    print('alone %s | guarded %s rel %.2e | ml3d guard only %s rel %.2e | unguarded %s rel %.2e' % (
        ref['passes'], gd['passes'], rel(ug, ua), mo['passes'], rel(um, ua), ung['passes'], rel(uu, ua)))
    assert gd['clears'] >= 1 and ung['clears'] == 0
    assert gd['passes'] == ref['passes'] and rel(ug, ua) <= 1e-12, (gd, ref)
    assert mo['clears'] >= 1 and mo['passes'] == ref['passes'] and rel(um, ua) <= 1e-12, (mo, ref, rel(um, ua))
    assert rel(uu, ua) > 1e-9 or ung['passes'] != ref['passes'], 'the unguarded run did not differ: the test is vacuous'


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'child':
        child(sys.argv[2])
        sys.exit(0)
    sys.exit(_t3d.run(sys.modules[__name__]))
