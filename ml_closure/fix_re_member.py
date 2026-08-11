"""fix_re_member.py -- rebuild a member's Re metadata from its OWN nu.

THE DEFECT (check_re_consistency.py, UQ_PLAN_OOD_2026-08-10.md R5/R9): the
FPSub inlet tables were generated with the const signal of the inlet-table
generator `training/modulation.py`, whose Re input defaulted to the charter
RE_MID = 3900 -- so every FPSub member ships Re = 3900 in `U_of_t.npz` and in
the product's `Re_snap`, regardless of the viscosity its solver ran with.
FPSub-sail ran nu = 5.0e-3 (Re 502.65); FPSub-sail_6000 ran nu = 4.18867e-4
(Re 6000.2). Only FPSub-sail_3900 / FPSub_3900 are labeled correctly.

THE FIX, and why it is the generator's own code path and not a new formula
(units-are-contract): `modulation.py` DEFINES the label contract as
    NU = U_MID * D / RE_MID        (its line 64)   <=>   Re = U * D / nu
with the charter D = 2 * MASK_R = 1.2566370614359172 imported HERE from that
module -- the same D the audit's D_implied converged to (1.256638) on every
clean member of all three geometry families. The FPSub members vary Re through
nu at fixed U (the generator's const path varies it through U at fixed NU), so
the rebuild inverts the generator's own defining relation with the member's own
config nu: Re(t) := U(t) * D / nu. t and U are carried through BYTE-IDENTICAL;
only the Re label changes.

WHAT IT TOUCHES (member dir ONLY, nothing outside it):
  * U_of_t.npz            'Re' rebuilt; 't', 'U' byte-identical; 'meta' json
                          gets a `re_fix` record (original preserved inside it)
  * every product *.npz in the member dir that carries 'Re_snap' -- rebuilt as
    U_snap * D / nu; ALL other arrays byte-identical
  * DATASET_MANIFEST.md is NOT touched here -- if the member has one, re-run
    `nr_make_manifest.py <member> --force` afterwards (its Re_range and file
    sha256 records go stale by construction when the payload changes).

SAFETY:
  * every file it rewrites is first copied next to itself as
    `<name>.pre_re_fix` (refuses to run if a backup already exists, so it can
    never overwrite the true original on a re-run; --resume-verify re-checks).
  * VERIFICATION is built in and the script FAILS loudly if it does not close:
    after the rewrite, D_implied = Re * nu / U is recomputed from the
    REWRITTEN files and must be constant in t and equal to the charter D to
    1e-9 relative; t/U (and every non-Re_snap product key) must hash equal to
    the backup.
  * zip compression of each npz is preserved (savez vs savez_compressed
    detected from the original archive).

Usage (from ml_closure/, venv python):
    python fix_re_member.py <member_dir> [--dry-run] [--verify-only]
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# the generator lives in training/ -- repo-relative first, then the cluster's
# canonical training dir ($QG_DIR/training, where the tables were generated)
for _cand in (HERE.parent / 'training',
              Path('/gdata/projects/ml_scope/Closure_modeling/QG-closure/'
                   'qg-simple-package-stable/src/qg/training')):
    if (_cand / 'modulation.py').exists():
        sys.path.insert(0, str(_cand))
        break

from check_re_consistency import read_config          # nu, inlet_velocity
from modulation import D as CHARTER_D                 # 1.2566370614359172

RTOL = 1e-9


def _sha(a):
    b = np.ascontiguousarray(a)
    return hashlib.sha256(b.tobytes()).hexdigest()


def _compressed(path):
    with zipfile.ZipFile(path) as z:
        return any(i.compress_type != zipfile.ZIP_STORED for i in z.infolist())


def _save_like(path, arrays, compressed):
    tmp = path.with_name(path.name + '.tmp.npz')
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    tmp.replace(path)


def _backup(path, dry):
    bak = path.with_name(path.name + '.pre_re_fix')
    if bak.exists():
        raise SystemExit(f'REFUSING: backup already exists ({bak}) -- this '
                         f'member was already fixed or a fix was interrupted; '
                         f'inspect by hand (--verify-only re-checks).')
    if not dry:
        shutil.copy2(path, bak)
    return bak


def fix_table(member, nu, dry):
    p = member / 'U_of_t.npz'
    z = np.load(p, allow_pickle=False)
    t = np.asarray(z['t'], np.float64)
    U = np.asarray(z['U'], np.float64)
    re_old = np.asarray(z['Re'], np.float64)
    re_new = U * CHARTER_D / nu
    d_old = re_old * nu / U
    d_new = re_new * nu / U
    print(f'[table] Re {re_old.min():.6g}..{re_old.max():.6g} -> '
          f'{re_new.min():.6f}..{re_new.max():.6f} over {len(t)} entries | '
          f'D_implied {d_old.min():.6f}..{d_old.max():.6f} -> '
          f'{d_new.min():.9f}..{d_new.max():.9f} (charter {CHARTER_D:.9f})')
    assert np.allclose(d_new, CHARTER_D, rtol=RTOL, atol=0.0)
    if dry:
        z.close()
        return
    out = {k: z[k] for k in z.files}          # materialize before close
    try:
        meta = json.loads(str(z['meta']))
    except Exception:
        meta = {'original_meta_unparseable': True}
    comp = _compressed(p)
    z.close()
    _backup(p, dry)
    out['Re'] = re_new
    meta['re_fix'] = {
        'what': 'Re rebuilt as U(t)*D/nu from the member OWN config nu; '
                't and U byte-identical to U_of_t.npz.pre_re_fix',
        'nu': float(nu), 'D_charter': float(CHARTER_D),
        'Re_old_const': float(re_old[0]) if np.unique(re_old).size == 1
        else None,
        'generator_defect': 'training/modulation.py const signal left at '
                            'RE_MID=3900 while the run varied Re via nu',
        'fixed_by': 'ml_closure/fix_re_member.py',
    }
    out['meta'] = np.array(json.dumps(meta))
    _save_like(p, out, comp)


def verify_table(member, nu):
    p = member / 'U_of_t.npz'
    b = p.with_name(p.name + '.pre_re_fix')
    z = np.load(p, allow_pickle=False)
    zb = np.load(b, allow_pickle=False)
    for k in ('t', 'U'):
        assert _sha(z[k]) == _sha(zb[k]), f'{k} changed -- FIX IS WRONG'
    re = np.asarray(z['Re'], np.float64)
    U = np.asarray(z['U'], np.float64)
    d = re * nu / U
    assert np.allclose(d, CHARTER_D, rtol=RTOL, atol=0.0), \
        f'table D_implied {d.min()}..{d.max()} != {CHARTER_D}'
    re_b = np.asarray(zb['Re'], np.float64)
    print(f'[verify table] t,U byte-identical to backup; '
          f'Re {re_b[0]:.6g} -> {re[0]:.6f} (n={len(re)}, '
          f'{"const" if np.unique(re).size == 1 else "varying"}); '
          f'D_implied before {float((re_b*nu/U)[0]):.6f} '
          f'after {d[0]:.9f}..{d.max():.9f} == charter {CHARTER_D:.9f} OK')


def fix_products(member, nu, dry):
    fixed = []
    for p in sorted(member.glob('*.npz')):
        if p.name.startswith('U_of_t') or p.name.endswith('.pre_re_fix') \
                or p.name.endswith('.tmp.npz'):
            continue
        try:
            z = np.load(p, allow_pickle=False)
            keys = z.files
        except Exception as e:              # pickled/legacy payloads: report
            print(f'[product] SKIP {p.name}: unreadable without pickle ({e})')
            continue
        if 'Re_snap' not in keys:
            z.close()
            continue
        re_old = np.asarray(z['Re_snap'], np.float64)
        U = np.asarray(z['U_snap'], np.float64)
        re_new = np.asarray(U * CHARTER_D / nu)
        d_new = re_new * nu / U
        print(f'[product] {p.name}: Re_snap {re_old.min():.6g}..'
              f'{re_old.max():.6g} -> {re_new.min():.6f}..{re_new.max():.6f} '
              f'({re_old.size} frames) | D_implied -> {d_new.min():.9f}..'
              f'{d_new.max():.9f}')
        assert np.allclose(d_new, CHARTER_D, rtol=RTOL, atol=0.0)
        if not dry:
            _backup(p, dry)
            out = {k: z[k] for k in keys}
            out['Re_snap'] = re_new.astype(np.asarray(z['Re_snap']).dtype)
            comp = _compressed(p)
            z.close()
            _save_like(p, out, comp)
        fixed.append(p.name)
    return fixed


def verify_products(member, nu, names):
    for name in names:
        p = member / name
        b = p.with_name(p.name + '.pre_re_fix')
        z = np.load(p, allow_pickle=False)
        zb = np.load(b, allow_pickle=False)
        assert set(z.files) == set(zb.files), f'{name}: key set changed'
        for k in z.files:
            if k == 'Re_snap':
                continue
            assert _sha(z[k]) == _sha(zb[k]), \
                f'{name}:{k} changed -- FIX IS WRONG'
        re = np.asarray(z['Re_snap'], np.float64)
        U = np.asarray(z['U_snap'], np.float64)
        re_b = np.asarray(zb['Re_snap'], np.float64)
        d = re * nu / U
        d_b = re_b * nu / U
        assert np.allclose(d, CHARTER_D, rtol=1e-6, atol=0.0), \
            f'{name}: D_implied {d.min()}..{d.max()} != {CHARTER_D}'
        print(f'[verify product] {name}: every non-Re_snap key byte-identical '
              f'to backup; Re_snap {re_b[0]:.6g} -> {re[0]:.6f}; D_implied '
              f'before {d_b[0]:.6f} after {d.min():.9f}..{d.max():.9f} '
              f'== charter {CHARTER_D:.9f} OK')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('member_dir')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--verify-only', action='store_true',
                    help='re-run the post-fix verification against existing '
                         '.pre_re_fix backups; writes nothing')
    a = ap.parse_args()
    member = Path(a.member_dir).resolve()
    assert member.is_dir(), member

    nu, iv = read_config(member)
    assert nu is not None, f'no nu in {member}/config.yaml'
    print(f'[fix-re] {member.name}: config nu = {nu:.6g}, inlet_velocity = '
          f'{iv}; charter D = {CHARTER_D:.13f}; target Re(U) = U*D/nu '
          f'(= {2.0 * CHARTER_D / nu:.4f} at U=2)')

    if a.verify_only:
        names = [p.name[:-len('.pre_re_fix')]
                 for p in sorted(member.glob('*.npz.pre_re_fix'))
                 if not p.name.startswith('U_of_t')]
        verify_table(member, nu)
        verify_products(member, nu, names)
        print('[fix-re] VERIFY-ONLY PASS')
        return

    fix_table(member, nu, a.dry_run)
    fixed = fix_products(member, nu, a.dry_run)
    if a.dry_run:
        print(f'[fix-re] DRY RUN complete; would fix U_of_t.npz + {fixed}')
        return
    verify_table(member, nu)
    verify_products(member, nu, fixed)
    print(f'[fix-re] {member.name} DONE: U_of_t.npz + {len(fixed)} product(s) '
          f'rebuilt from nu={nu:.6g}; originals kept as *.pre_re_fix')


if __name__ == '__main__':
    main()
