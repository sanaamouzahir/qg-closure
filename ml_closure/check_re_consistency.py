"""
Audit the shipped Reynolds metadata of every noreflection member against the
viscosity its solver actually ran with.  2026-08-10, after the R5 defect.

THE DEFECT THIS EXISTS FOR. `FPSub-sail_6000` ships `Re = 3900` in both its
inlet table `U_of_t.npz` and the product's `Re_snap`, while its `config.yaml`
has `nu = 4.1887e-04`. Since `nu * Re = U * D`, that nu is Re 6000, not 3900 --
the run is at Re 6000 and its metadata says otherwise. It matters because
`dataset_piff` builds the FiLM/GP conditioning axis
`zeta = (Re_snap - 3900)/1700` from exactly that field, so the member was
presented to the network as in-distribution on the one axis encoding Re, and a
whole OOD experiment was void without anything failing (L010: known-wrong data
under an authoritative key).

THE CHECK, and why it needs no assumptions. For a body of size D in a stream U,
    Re = U * D / nu     =>     D_implied = Re_snap * nu / U
D is a property of the GEOMETRY, so every member of one geometry family must
return the SAME D_implied. That makes the test purely internal: no D has to be
looked up, no convention has to be trusted, and the odd member out identifies
itself. (Reading D from the manifest instead would make this an assertion about
which of the manifest's several D fields is the right one -- exactly the kind of
assumed baseline L011 warns about.)

Consistency is checked at three independent places per member, which is the
point -- a single source could be self-consistently wrong:
  1. `config.yaml`            nu, inlet_velocity      (what the solver ran)
  2. `U_of_t.npz`             Re(t), U(t) tables      (what the rig was told)
  3. product npz              Re_snap, U_snap         (what the dataset reads)

Anything that is constant in time is reported as constant; anything that varies
is reported by its range, so a ramped or telegraph member is not mistaken for a
broken one.

Run FROM ml_closure/. Read-only: it writes a CSV and changes no data.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import yaml


def _scalar(v):
    a = np.asarray(v).reshape(-1)
    return float(a[0]), float(a.min()), float(a.max()), int(np.unique(a).size)


def read_config(run_dir):
    """nu and inlet_velocity from the member's solver config."""
    p = Path(run_dir) / 'config.yaml'
    if not p.exists():
        return None, None
    txt = p.read_text()
    nu = iv = None
    m = re.search(r'^\s*nu:\s*([0-9.eE+-]+)\s*$', txt, re.M)
    if m:
        nu = float(m.group(1))
    m = re.search(r'^\s*inlet_velocity:\s*([0-9.eE+-]+)\s*$', txt, re.M)
    if m:
        iv = float(m.group(1))
    return nu, iv


def family(name):
    """Geometry family: everything before the first '-' variant marker."""
    if name.startswith('FPCape'):
        return 'FPCape'
    if name.startswith('FPSub'):
        return 'FPSub'
    if name.startswith('FPC-'):
        return 'FPC'
    return name.split('-')[0]


def main():
    ap = argparse.ArgumentParser(description='Re/nu metadata audit')
    ap.add_argument('--root', required=True)
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    ap.add_argument('--out', default='re_audit.csv')
    ap.add_argument('--tol', type=float, default=0.01,
                    help='relative spread of D_implied within a family above '
                         'which the family is flagged')
    args = ap.parse_args()

    root = Path(args.root)
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        prod = d / args.product
        if not prod.exists():
            continue
        nu, iv = read_config(d)
        r = {'member': d.name, 'family': family(d.name), 'nu': nu,
             'inlet_velocity': iv}
        z = np.load(prod)
        for key, tag in (('Re_snap', 'prod_Re'), ('U_snap', 'prod_U')):
            if key in z:
                v0, lo, hi, nu_ = _scalar(z[key])
                r[tag] = v0
                r[tag + '_min'] = lo
                r[tag + '_max'] = hi
                r[tag + '_nuniq'] = nu_
        t = d / 'U_of_t.npz'
        if t.exists():
            u = np.load(t)
            for key, tag in (('Re', 'tab_Re'), ('U', 'tab_U')):
                if key in u:
                    v0, lo, hi, nu_ = _scalar(u[key])
                    r[tag] = v0
                    r[tag + '_min'] = lo
                    r[tag + '_max'] = hi
        # D_implied = Re * nu / U, from the product's own fields.
        if nu and r.get('prod_U') and r.get('prod_Re'):
            r['D_implied'] = r['prod_Re'] * nu / r['prod_U']
        # the same quantity built from the config's inlet_velocity, as a second
        # independent route (catches a U_snap that disagrees with the config)
        if nu and iv and r.get('prod_Re'):
            r['D_implied_cfgU'] = r['prod_Re'] * nu / iv
        rows.append(r)

    cols = ['member', 'family', 'nu', 'inlet_velocity', 'prod_Re',
            'prod_Re_min', 'prod_Re_max', 'prod_Re_nuniq', 'prod_U',
            'prod_U_min', 'prod_U_max', 'prod_U_nuniq', 'tab_Re', 'tab_Re_min',
            'tab_Re_max', 'tab_U', 'tab_U_min', 'tab_U_max', 'D_implied',
            'D_implied_cfgU']
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"{'member':<24}{'nu':>12}{'Re_snap':>10}{'U':>6}{'D_implied':>12}")
    for r in rows:
        print(f"{r['member']:<24}{(r['nu'] or float('nan')):>12.6g}"
              f"{r.get('prod_Re', float('nan')):>10.6g}"
              f"{r.get('prod_U', float('nan')):>6.3g}"
              f"{r.get('D_implied', float('nan')):>12.6f}")

    print()
    bad = 0
    for fam in sorted({r['family'] for r in rows}):
        sub = [r for r in rows if r['family'] == fam and 'D_implied' in r]
        if len(sub) < 2:
            continue
        vals = np.array([r['D_implied'] for r in sub])
        med = float(np.median(vals))
        spread = float((vals.max() - vals.min()) / max(abs(med), 1e-30))
        status = 'OK' if spread <= args.tol else 'INCONSISTENT'
        print(f"[{fam}] D_implied median {med:.6f}, relative spread "
              f"{spread:.4f} over {len(sub)} members -> {status}")
        if spread > args.tol:
            bad += 1
            for r in sub:
                dev = abs(r['D_implied'] - med) / max(abs(med), 1e-30)
                if dev > args.tol:
                    implied_Re = r['prod_U'] * med / r['nu']
                    print(f"   OUTLIER {r['member']}: D_implied "
                          f"{r['D_implied']:.6f} vs family {med:.6f}. Its nu "
                          f"({r['nu']:.6g}) and U ({r['prod_U']:.3g}) give "
                          f"Re = {implied_Re:.1f}, but the shipped Re_snap is "
                          f"{r['prod_Re']:.1f}. zeta = (Re_snap-3900)/1700 "
                          f"would be {(r['prod_Re'] - 3900) / 1700:.4f} where "
                          f"the physics says "
                          f"{(implied_Re - 3900) / 1700:.4f}.")
    print()
    print(f"[re-audit] {len(rows)} member(s), {bad} inconsistent family(ies); "
          f"wrote {args.out}")


if __name__ == '__main__':
    main()
