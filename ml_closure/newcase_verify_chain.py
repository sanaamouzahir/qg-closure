"""newcase_verify_chain.py -- prove the specg chain I will run on the two NEW
members is the SAME chain that produced the EXISTING members' shipped
DNS_LES_s8_specg_jac32_dl15.npz.  Read-only: it writes nothing but its report.

WHY IT IS NOT JUST A HASH.  The fleet script stamps its own sha256 into every
product it writes (`_script_sha256`), so comparing that against the deployed
file is free and proves the TOP-LEVEL script is byte-identical.  It proves
nothing about the six modules the numerics actually live in
(refilter_specg.SpecGaussFilter, jacobian32.Jacobian32,
refilter_specg_dual.f64_override_derivative, make_dataset_manifest
.compute_uv_from_omega, compute_pi_ff_gaussian_rebuild, and the qg package
itself), none of which are hashed into the product.  Closing that gap needs a
recompute.

So there are two tiers and both are reported:

  TIER 1  stamp   sha256(refilter_specg_fleet.py) == product['_script_sha256']
  TIER 2  chain   recompute omega_bar and pi_ff on a few frames of an EXISTING
                  member, straight from its DNS_FR.npz, through the fleet's
                  exact code path, and compare against the STORED arrays.

TIER 2 is an L008 cross-boundary check by construction: one side is loaded
from the shipped artifact on disk, the other is recomputed here from the raw
FR record.  They are two independently produced objects, not f(x) vs f(x).

TOLERANCE.  pi_ff and omega_bar are stored as f32 while the pipeline computes
in f64, so the storage floor -- not the algebra -- sets the bar.  brelax_pilot
.py measured that floor at ~6e-8 relative on this exact comparison and asserts
1e-6; the same 1e-6 is used here, and the measured value is printed so a
degradation is visible rather than merely passing.

NOTE ON WHY THIS IS NOT `refilter_specg_fleet.py --out ...`:
that script has NO output override -- `out = mdir / OUT_NAME` -- so pointing
it at a real member dir OVERWRITES that member's shipped product.  A
verification must never be able to destroy the thing it verifies.

Usage (cluster, qg-env, from ml_closure/):
    python newcase_verify_chain.py FPC-const FPCape-const FPSub-sail_3900 \
        --root <SGS_closure_ensemble_noreflection> --frames 3 --out V.json
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qg._output.filter import LESFilter                          # noqa: E402
from qg.solver.opt.basis import to_physical, to_spectral         # noqa: E402

from refilter_specg import SpecGaussFilter                       # noqa: E402
from jacobian32 import Jacobian32                                # noqa: E402
from compute_pi_ff_gaussian_rebuild import load_cpf              # noqa: E402

FLEET = 'refilter_specg_fleet.py'
PRODUCT = 'DNS_LES_s8_specg_jac32_dl15.npz'
SCALE, ALPHA, DL = 8, 1.5, 1.5      # the fleet's positional literals
REL_TOL = 1.0e-6                    # brelax_pilot.py's accepted bar


def sha256_of(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_member(mdir, n_frames, fleet_sha):
    mdir = Path(mdir)
    member = mdir.name
    rec = dict(member=member, run_dir=str(mdir))

    prod_p = mdir / PRODUCT
    if not prod_p.exists():
        rec['status'] = 'NO_PRODUCT'
        return rec
    z = np.load(prod_p, allow_pickle=True)

    # ---- TIER 1: provenance stamp -----------------------------------------
    stored_sha = str(z['_script_sha256'])
    rec['tier1_stored_script_sha256'] = stored_sha
    rec['tier1_deployed_script_sha256'] = fleet_sha
    rec['tier1_match'] = bool(stored_sha == fleet_sha)
    rec['stored_commit'] = str(z['_commit'])
    for k in ('_scale', '_alpha', '_delta_les', '_restriction', '_cutoff',
              '_pi_convention', '_jacobian_dealias'):
        if k in z.files:
            rec[f'stored{k}'] = str(z[k])

    # ---- TIER 2: recompute through the fleet's own path -------------------
    params = yaml.safe_load((mdir / 'DNS_FR_params.yaml').read_text())
    gp = dict(params['grid'])
    L = float(gp['Lx'])
    Ny, Nx = int(gp['Ny']), int(gp['Nx'])
    Nyc, Nxc = Ny // SCALE, Nx // SCALE
    dt = float(params['time']['dt'])

    cpf = load_cpf()
    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    gpc = dict(gp); gpc['Ny'], gpc['Nx'] = Nyc, Nxc
    _grid_LES, deriv_LES = cpf._build_grid_and_derivative(gpc, device='cpu')
    filt = SpecGaussFilter(LESFilter, grid_FR, deriv_FR, SCALE, ALPHA, DL,
                           to_physical, to_spectral)
    j32 = Jacobian32(Nyc, 'cpu', torch.float64, deriv_LES.inv_laplacian, L, L)

    zf = np.load(mdir / 'DNS_FR.npz', mmap_mode='r')
    om_all = zf['omega_FR']
    times = np.asarray(z['times'], dtype=np.float64)
    ob_stored = np.asarray(z['omega_bar'])[0]
    pi_stored = np.asarray(z['pi_ff'])[0]

    T = int(min(ob_stored.shape[0], om_all.shape[1]))
    # spread the probe frames across the record, not all at one end
    idx = sorted({int(round(f * (T - 1))) for f in
                  np.linspace(0.1, 0.9, max(int(n_frames), 1))})
    rows = []
    for fr in idx:
        om_f = torch.tensor(np.ascontiguousarray(om_all[0, fr]),
                            dtype=torch.float64)
        # omega_bar leg: G[omega_fine]
        ob = np.asarray(filt.from_physical(om_f[None]).numpy()).squeeze()
        d_ob = float(np.abs(ob - ob_stored[fr].astype(np.float64)).max())
        n_ob = float(np.abs(ob_stored[fr]).max())
        # pi_ff leg: G[dealias(sources(omega_fine))] - j32(G[omega]) --
        # the fleet's exact expression, fine leg dealiased ON THE FINE GRID
        # and the filtered result never re-dealiased (L007).
        src = deriv_FR.dealias(
            cpf._sources_on_grid(om_f, deriv_FR, dt, 0.0, None, None, 0.0))
        leg1 = filt.from_spectral(src, output='spectral')
        qh_c = to_spectral(torch.tensor(np.ascontiguousarray(ob)[None],
                                        dtype=torch.float64))
        pi = to_physical(leg1 - j32(qh_c))[0].numpy()
        d_pi = float(np.abs(pi - pi_stored[fr].astype(np.float64)).max())
        n_pi = float(np.abs(pi_stored[fr]).max())
        rows.append(dict(frame=fr, t=float(times[fr]),
                         rel_omega_bar=d_ob / n_ob if n_ob else float('nan'),
                         rel_pi_ff=d_pi / n_pi if n_pi else float('nan'),
                         abs_den_omega_bar=n_ob, abs_den_pi_ff=n_pi))
        print(f'  [{member}] frame {fr:4d} t={times[fr]:8.3f}  '
              f'rel(omega_bar)={rows[-1]["rel_omega_bar"]:.3e}  '
              f'rel(pi_ff)={rows[-1]["rel_pi_ff"]:.3e}')

    worst = max(max(r['rel_omega_bar'], r['rel_pi_ff']) for r in rows)
    rec['tier2_frames'] = rows
    rec['tier2_worst_rel'] = worst
    rec['tier2_tol'] = REL_TOL
    rec['tier2_match'] = bool(np.isfinite(worst) and worst < REL_TOL)
    rec['status'] = ('PASS' if (rec['tier1_match'] and rec['tier2_match'])
                     else 'FAIL')
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('members', nargs='+')
    ap.add_argument('--root', required=True)
    ap.add_argument('--frames', type=int, default=3)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    fleet_sha = sha256_of(Path(__file__).resolve().parent / FLEET)
    print(f'[verify] deployed {FLEET} sha256 = {fleet_sha}')

    out = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               fleet_sha256=fleet_sha, rel_tol=REL_TOL, members=[])
    for m in args.members:
        print(f'[verify] {m}')
        try:
            out['members'].append(verify_member(Path(args.root) / m,
                                                args.frames, fleet_sha))
        except Exception as e:                       # report, never swallow
            out['members'].append(dict(member=m, status='ERROR', error=repr(e)))
            print(f'  [{m}] ERROR {e!r}')

    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print('\n[verify] summary')
    for r in out['members']:
        print(f'  {r["member"]:20s} {r["status"]:10s} '
              f'tier1={r.get("tier1_match")} tier2={r.get("tier2_match")} '
              f'worst_rel={r.get("tier2_worst_rel")}')
    print(f'[verify] wrote {args.out}')
    bad = [r['member'] for r in out['members'] if r['status'] != 'PASS']
    if bad:
        print(f'[verify] NOT PASSING: {bad}')
        sys.exit(3)


if __name__ == '__main__':
    main()
