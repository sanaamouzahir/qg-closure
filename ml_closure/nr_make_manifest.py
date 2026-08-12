"""
Step-0 DATASET_MANIFEST.md generator for the NOREFLECTION (v4-NR) products.

Why this exists instead of make_dataset_manifest.py: that script canonicalizes
a RAW piff product (`piff/DNS_s<scale>_LES.npz`) into `DNS_LES_s<scale>.npz` --
it computes ubar/vbar, fixes the times off-by-one, and copies the inlet table.
The noreflection refilter products are ALREADY canonical: each
`DNS_LES_s8_specg_jac32_dl15.npz` ships omega_bar, pi_ff, ubar, vbar, times,
U_snap, Re_snap, chi_obs_bar, chi_sponge_bar with `times` already frame-aligned
(verified: len(times) == n_frames for every member), and `U_of_t.npz` is already
in the run dir. There is no `piff/` source on disk and no inlet table at the
config's (mseas-absolute) path, so the original script cannot run at all here.

This writes ONLY the manifest -- the fenced yaml machine block that
dataset_piff.RunData parses -- against the SAME schema/keys as
make_dataset_manifest.py, reading every value from the shipped product and the
run config. No field is recomputed and no array is rewritten.

GEOMETRY IS CERTIFIED, NOT ASSUMED (L008/L011/L014). The config-implied
(D, x_c, y_c) is checked against the obstacle measured from the STORED
chi_obs_bar -- two independently-produced operands -- and the build FAILS if
they disagree beyond tolerance. This is how the inherited claim "mask.circular
ignores config x_center/y_center" gets verified on THIS ensemble rather than
carried as a comment; the measured centroid (12.609) sits at the domain center
(12.566), not at x_center*Lx (6.283).

`files.dataset` is recorded as `DNS_LES_s<scale>.npz` because RunData asserts
that canonical NAME before swapping in the data.variant payload; the base file
itself is never opened (the variant file is), which is the existing
variant contract, not a new one.

Usage:
    python nr_make_manifest.py <run_dir> --scale 8 --variant specg_jac32_dl15 [--force]
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

MANIFEST_NAME = 'DATASET_MANIFEST.md'
MACHINE_BLOCK_BEGIN = '<!-- machine-block -->'

# certification tolerances, in coarse-grid cells
TOL_CELLS_CENTROID = 1.5
TOL_CELLS_EXTENT = 3.0


def _fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def measure_obstacle(chi, xs, ys, dx, dy):
    """Geometry of the obstacle as it EXISTS in the stored filtered mask."""
    w = np.clip(chi.astype(np.float64), 0.0, 1.0)
    if w.sum() <= 0:
        raise ValueError('chi_obs_bar is empty')
    inside = chi > 0.5
    if not inside.any():
        raise ValueError('chi_obs_bar has no pixel above 0.5')
    iy, ix = np.nonzero(inside)
    return {
        'x_centroid': float((w * xs[None, :]).sum() / w.sum()),
        'y_centroid': float((w * ys[:, None]).sum() / w.sum()),
        'x_lo': float(xs[ix.min()]), 'x_hi': float(xs[ix.max()]),
        'y_lo': float(ys[iy.min()]), 'y_hi': float(ys[iy.max()]),
        'len_x': float(xs[ix.max()] - xs[ix.min()] + dx),
        'len_y': float(ys[iy.max()] - ys[iy.min()] + dy),
        'area': float(w.sum() * dx * dy),
        'D_equivalent': float(np.sqrt(4.0 * w.sum() * dx * dy / np.pi)),
        'n_px_gt_half': int(inside.sum()),
    }


def geometry(mask_cfg, Lx, Ly, meas, dx, dy, chi=None, xs=None, ys=None):
    """(D, x_c, y_c, provenance, certification) per mask function.

    Each branch states WHERE the number comes from and is checked against the
    measurement; a disagreement is a hard failure, never a warning.
    `chi`, `xs`, `ys` (the stored filtered mask and its axes) are needed only
    by multi-body branches for per-body presence checks.
    """
    fn = mask_cfg['function']
    checks = []

    def _chi_at(x, y):
        """chi_obs_bar sampled at the nearest pixel to (x, y) — spatial
        nearest-pixel lookup (L024 governs TIME selection, not space)."""
        return float(chi[int(np.argmin(np.abs(ys - y))),
                         int(np.argmin(np.abs(xs - x)))])

    if fn == 'circular':
        D = 2.0 * float(mask_cfg['r'])
        x_c, y_c = Lx / 2.0, Ly / 2.0
        prov = ('cylinder: D = 2*mask.r; centre = DOMAIN CENTRE because '
                'mask.circular ignores config x_center/y_center (verified '
                'here against the stored chi_obs_bar centroid, which sits at '
                'the domain centre and NOT at x_center*Lx)')
        checks += [('x_c vs centroid', x_c, meas['x_centroid'], TOL_CELLS_CENTROID * dx),
                   ('y_c vs centroid', y_c, meas['y_centroid'], TOL_CELLS_CENTROID * dy),
                   ('D vs equivalent diameter', D, meas['D_equivalent'],
                    TOL_CELLS_EXTENT * dx)]
        # the discriminating check: the ignored-config alternative must be WRONG
        x_alt = float(mask_cfg['x_center']) * Lx
        if abs(meas['x_centroid'] - x_alt) < abs(meas['x_centroid'] - x_c):
            _fail(f"cylinder centre ambiguous: measured centroid "
                  f"{meas['x_centroid']:.4f} is closer to x_center*Lx="
                  f"{x_alt:.4f} than to the domain centre {x_c:.4f} — the "
                  f"'circular ignores x_center' rule does NOT hold here")
    elif fn == 'cape':
        D = float(mask_cfg['x_scale'])
        x_c = float(mask_cfg['x_center']) * Lx
        y_c = float(mask_cfg['y_scale'])
        prov = ('cape: D = L_cape = mask.x_scale (charter length scale, '
                'matches qg.diag.length=1.0); x_c = mask.x_center*Lx; '
                'y_c = tip height mask.y_scale (bottom-attached wake — the '
                'approved lee-probe row, NOT the mask centroid)')
        checks += [('x_c vs centroid', x_c, meas['x_centroid'],
                    TOL_CELLS_CENTROID * dx),
                   ('y_c vs measured tip height', y_c, meas['y_hi'],
                    TOL_CELLS_EXTENT * dy)]
    elif fn == 'suboff2d_sail':
        # No prior conf exists for this geometry. Both length scales come from
        # the member itself: the cross-stream scale from the config
        # (hull_height, the SUBOFF diameter) and the streamwise placement from
        # the MEASURED hull, because a long hull's reference point is its own
        # extent, not a nose fraction.
        D = float(mask_cfg['hull_height'])
        y_c = float(mask_cfg['y_center']) * Ly
        x_c = 0.5 * (meas['x_lo'] + meas['x_hi'])
        prov = ('suboff2d_sail: D = mask.hull_height (the SUBOFF hull '
                'diameter = the cross-stream scale, and numerically the same '
                'as the FPC cylinder D, so zeta stays the shared modulation '
                'coordinate); y_c = mask.y_center*Ly (verified against the '
                'measured hull centroid); x_c = MEASURED hull bounding-box '
                'centre from chi_obs_bar — an elongated body has no '
                'config-stated streamwise centre, and mask.x_nose is the NOSE')
        checks += [('y_c vs centroid', y_c, meas['y_centroid'],
                    TOL_CELLS_CENTROID * dy),
                   ('nose vs mask.x_nose*Lx', float(mask_cfg['x_nose']) * Lx,
                    meas['x_lo'], TOL_CELLS_EXTENT * dx)]
    elif fn == 'square_prism':
        # FPSq: axis-aligned square prism, side = charter D (the cylinder D),
        # centred at the DOMAIN CENTRE (deployed square_prism follows the
        # production FPC convention -- verified pre-launch on the fine chi:
        # centroid (12.56637, 12.56637) = centre to 2e-15, PREFLIGHT.md sec 2).
        D = float(mask_cfg['side'])
        x_c, y_c = Lx / 2.0, Ly / 2.0
        prov = ('square prism: D = mask.side (the charter cylinder D, so zeta '
                'stays the shared modulation coordinate); centre = DOMAIN '
                'CENTRE (square_prism ignores config x_center/y_center, same '
                'as mask.circular -- verified here against the stored '
                'chi_obs_bar centroid)')
        side_area = float(np.sqrt(meas['area']))
        checks += [('x_c vs centroid', x_c, meas['x_centroid'],
                    TOL_CELLS_CENTROID * dx),
                   ('y_c vs centroid', y_c, meas['y_centroid'],
                    TOL_CELLS_CENTROID * dy),
                   ('side vs sqrt(filtered area)', D, side_area,
                    TOL_CELLS_EXTENT * dx),
                   ('side vs measured x extent', D, meas['len_x'],
                    TOL_CELLS_EXTENT * dx),
                   ('side vs measured y extent', D, meas['len_y'],
                    TOL_CELLS_EXTENT * dy)]
        # the discriminating check (as for circular): the ignored-config
        # alternative centre must be WRONG
        x_alt = float(mask_cfg['x_center']) * Lx
        if abs(meas['x_centroid'] - x_alt) < abs(meas['x_centroid'] - x_c):
            _fail(f"square centre ambiguous: measured centroid "
                  f"{meas['x_centroid']:.4f} is closer to x_center*Lx="
                  f"{x_alt:.4f} than to the domain centre {x_c:.4f} — the "
                  f"'square_prism ignores x_center' rule does NOT hold here")
    elif fn == 'three_cylinder':
        # FPC3: three discs, each D = 2*mask.r = the charter cylinder D.
        # Middle disc = the EXACT production FPC cylinder (same r, domain
        # center); top/bottom pair at x + dx_gap, y +- y_off. (D, x_c, y_c)
        # are the MIDDLE cylinder's -- the primary body, so zeta stays the
        # shared modulation coordinate and the lee probe row matches FPC.
        D = 2.0 * float(mask_cfg['r'])
        x_c, y_c = Lx / 2.0, Ly / 2.0
        dx_gap = float(mask_cfg['dx_gap'])
        y_off = float(mask_cfg['y_off'])
        prov = ('three_cylinder: D = 2*mask.r (charter cylinder D); '
                '(x_c, y_c) = MIDDLE cylinder = DOMAIN CENTRE (the exact '
                'production FPC body; three_cylinder places it at Lx/2, Ly/2 '
                'by construction, verified here against the stored '
                'chi_obs_bar); pair at x_c + mask.dx_gap, y_c +- mask.y_off. '
                'Union-level centroid/area/extent checks plus per-body '
                'presence checks at all three configured centres')
        checks += [('x centroid vs 3-body mean x_c + 2/3*dx_gap',
                    x_c + 2.0 * dx_gap / 3.0, meas['x_centroid'],
                    TOL_CELLS_CENTROID * dx),
                   ('y centroid vs symmetry y_c', y_c, meas['y_centroid'],
                    TOL_CELLS_CENTROID * dy),
                   ('D_equivalent vs sqrt(3)*D', np.sqrt(3.0) * D,
                    meas['D_equivalent'], TOL_CELLS_EXTENT * dx),
                   ('x extent vs dx_gap + D', dx_gap + D, meas['len_x'],
                    TOL_CELLS_EXTENT * dx),
                   ('y extent vs 2*y_off + D', 2.0 * y_off + D, meas['len_y'],
                    TOL_CELLS_EXTENT * dy)]
        # per-body presence: the filtered mask must be ~1 at each configured
        # centre and ~0 at the mid/top gap midpoint (the open corridor the
        # middle wake uses) — this is what union bbox/area cannot distinguish
        # from e.g. two bodies plus an offset blob.
        checks += [('chi at middle centre ~ 1', 1.0, _chi_at(x_c, y_c), 0.45),
                   ('chi at top centre ~ 1', 1.0,
                    _chi_at(x_c + dx_gap, y_c + y_off), 0.45),
                   ('chi at bottom centre ~ 1', 1.0,
                    _chi_at(x_c + dx_gap, y_c - y_off), 0.45),
                   ('chi at mid/top gap midpoint ~ 0', 0.0,
                    _chi_at(x_c + dx_gap / 2.0, y_c + y_off / 2.0), 0.05)]
    else:
        _fail(f"unsupported mask.function {fn!r} — refusing to invent geometry "
              f"(circular | cape | suboff2d_sail | square_prism | "
              f"three_cylinder are certified here)")

    cert = []
    for label, want, got, tol in checks:
        ok = abs(want - got) <= tol
        cert.append({'check': label, 'config_or_rule': float(want),
                     'measured': float(got), 'diff': float(want - got),
                     'tol': float(tol), 'pass': bool(ok)})
        if not ok:
            _fail(f"geometry certification FAILED [{label}]: rule={want:.6f} "
                  f"measured={got:.6f} |diff|={abs(want - got):.6f} > tol={tol:.6f}")
    return D, x_c, y_c, prov, cert


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('run_dir')
    ap.add_argument('--scale', type=int, default=8)
    ap.add_argument('--variant', default='specg_jac32_dl15')
    ap.add_argument('--t-usable-lo', type=float, default=30.0,
                    help='spin-up cutoff recorded in window.t_usable_lo')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    s = args.scale
    if not run_dir.is_dir():
        _fail(f"run dir not found: {run_dir}")
    out_manifest = run_dir / MANIFEST_NAME
    if out_manifest.exists() and not args.force:
        _fail(f"{out_manifest} exists — rerun with --force")

    cfg_path = run_dir / 'config.yaml'
    if not cfg_path.exists():
        _fail(f"missing {cfg_path}")
    cfg = yaml.safe_load(open(cfg_path))['qg']

    npz_path = run_dir / f'DNS_LES_s{s}_{args.variant}.npz'
    if not npz_path.exists():
        _fail(f"product not found: {npz_path}")
    table = run_dir / 'U_of_t.npz'
    if not table.exists():
        _fail(f"inlet table copy not found: {table}")

    z = np.load(npz_path, allow_pickle=True)
    need = ('omega_bar', 'pi_ff', 'ubar', 'vbar', 'times', 'U_snap',
            'Re_snap', 'chi_obs_bar', 'chi_sponge_bar')
    missing = [k for k in need if k not in z.files]
    if missing:
        _fail(f"{npz_path.name} missing keys: {missing}")

    omega_bar = z['omega_bar']
    pi_ff = z['pi_ff']
    ubar, vbar = z['ubar'], z['vbar']
    times = np.asarray(z['times'], dtype=np.float64)
    U_snap = np.asarray(z['U_snap'], dtype=np.float64)
    Re_snap = np.asarray(z['Re_snap'], dtype=np.float64)
    chi_obs = z['chi_obs_bar']
    chi_spg = z['chi_sponge_bar']
    scale_npz = int(np.asarray(z['_scale']).ravel()[0])
    if scale_npz != s:
        _fail(f"npz _scale={scale_npz} != --scale {s}")
    alpha = float(np.asarray(z['_alpha']).ravel()[0])
    delta_les = float(np.asarray(z['_delta_les']).ravel()[0]) \
        if '_delta_les' in z.files else None

    B, T, Ny, Nx = omega_bar.shape
    if B != 1:
        _fail(f"expected single-member product, got B={B}")
    # the products are already frame-aligned; refuse to guess an off-by-one
    if len(times) != T:
        _fail(f"frames ({T}) != times ({len(times)}) — the NR products are "
              f"built frame-aligned; do NOT paper over a mismatch here")
    for k, a in (('pi_ff', pi_ff), ('ubar', ubar), ('vbar', vbar)):
        if a.shape != omega_bar.shape:
            _fail(f"{k} shape {a.shape} != omega_bar {omega_bar.shape}")

    # NaN gate (L018): these members were truncated AT their NaN onset; the
    # retained frames must be clean or nothing downstream is interpretable.
    nan_counts = {k: int(np.isnan(np.asarray(a)).sum()) for k, a in
                  (('omega_bar', omega_bar), ('pi_ff', pi_ff),
                   ('ubar', ubar), ('vbar', vbar))}
    if any(nan_counts.values()):
        _fail(f"NaN present in retained frames: {nan_counts}")

    g = cfg['grid']
    Lx, Ly = float(g['Lx']), float(g['Ly'])
    dx, dy = Lx / Nx, Ly / Ny
    xs = (np.arange(Nx) + 0.5) * dx
    ys = (np.arange(Ny) + 0.5) * dy
    dt = float(cfg['time']['dt'])
    save_rate = int(cfg['time']['save_rate'])
    dt_save = dt * save_rate
    nu = float(cfg['pde']['nu'])
    penalty = float(cfg['pde']['penalty'])
    sponge_factor = float(cfg['bc']['sponge'])
    width = float(cfg['bc']['width'])

    meas = measure_obstacle(chi_obs[0], xs, ys, dx, dy)
    D, x_c, y_c, geom_prov, cert = geometry(cfg['mask'], Lx, Ly, meas, dx, dy,
                                            chi=np.asarray(chi_obs[0],
                                                           dtype=np.float64),
                                            xs=xs, ys=ys)

    # U(t) cross-check: the table the loader will re-read must reproduce U_snap
    tab = np.load(table)
    t_tab = np.asarray(tab['t'], dtype=np.float64)
    dt_tab = float(t_tab[1] - t_tab[0])
    steps = np.rint((times - t_tab[0]) / dt_tab).astype(np.int64)
    if steps.max() >= len(tab['U']):
        _fail('snapshot beyond inlet-table end')
    dU = float(np.max(np.abs(np.asarray(tab['U'], dtype=np.float64)[steps] - U_snap)))
    if dU > 1e-9:
        _fail(f"U_of_t.npz disagrees with stored U_snap by {dU:.3e} at step index")

    sponge_x_frac = [1.0 - width, 1.0]
    sponge_y_frac = [1.0 - 2.0 * width, 1.0]
    sp = np.asarray(chi_spg[0], dtype=np.float64)
    thresh = 0.05
    iy_top = max(int(Ny * sponge_y_frac[0]) - 4, 1)
    ix_out = max(int(Nx * sponge_x_frac[0]) - 4, 1)
    px = np.where(sp[:iy_top, :].max(axis=0) > thresh)[0]
    py = np.where(sp[:, :ix_out].max(axis=1) > thresh)[0]
    x_meas = [int(px.min()), int(px.max())] if px.size else None
    y_meas = [int(py.min()), int(py.max())] if py.size else None

    tab_meta = json.loads(str(tab['meta'])) if 'meta' in tab.files else {}
    machine = {
        'run': run_dir.name,
        'run_dir': str(run_dir),
        'files': {
            # RunData asserts this canonical NAME, then swaps in the variant
            # payload (data.variant). The base file is never opened.
            'dataset': f'DNS_LES_s{s}.npz',
            'u_table': table.name,
            'variant_payload': npz_path.name,
            'source_product': str(npz_path),
        },
        'shapes': {
            'omega_bar': list(omega_bar.shape), 'pi_ff': list(pi_ff.shape),
            'ubar': list(ubar.shape), 'vbar': list(vbar.shape),
            'times': [T], 'chi_obs_bar': list(chi_obs.shape),
            'chi_sponge_bar': list(chi_spg.shape),
        },
        'dtypes': {'fields': 'float32', 'times': 'float64'},
        'grid': {
            'N_FR': [Ny * s, Nx * s], 'N_LES': [Ny, Nx],
            'Lx': Lx, 'Ly': Ly, 'dx_LES': dx, 'dy_LES': dy,
        },
        'time': {
            'dt': dt, 'save_rate': save_rate, 'dt_save': dt_save,
            'n_frames': T, 't_first': float(times[0]), 't_last': float(times[-1]),
            'uniform_t': bool(np.allclose(np.diff(times), dt_save, atol=1e-9)),
        },
        'table': {'dt': dt_tab, 'len': int(len(tab['U'])), 'meta': tab_meta},
        'physics': {
            'nu': nu, 'D': D, 'r': (float(cfg['mask']['r'])
                                    if cfg['mask']['function'] in
                                    ('circular', 'three_cylinder')
                                    else None),
            'x_c': x_c, 'y_c': y_c,
            'penalty_factor': penalty, 'sponge_factor': sponge_factor,
            'eta_penalty_phys': penalty * dt, 'eta_sponge_phys': sponge_factor * dt,
            'U_range': [float(U_snap.min()), float(U_snap.max())],
            'Re_range': [float(Re_snap.min()), float(Re_snap.max())],
        },
        'filter': {
            'scale': s, 'alpha': alpha, 'delta_les': delta_les,
            'variant': args.variant,
            'restriction': str(z['_restriction']) if '_restriction' in z.files else None,
            'cutoff': str(z['_cutoff']) if '_cutoff' in z.files else None,
            'pi_convention': str(z['_pi_convention']) if '_pi_convention' in z.files else None,
            'jacobian_dealias': str(z['_jacobian_dealias']) if '_jacobian_dealias' in z.files else None,
            'build_commit': str(z['_commit']) if '_commit' in z.files else None,
            'build_script_sha256': str(z['_script_sha256']) if '_script_sha256' in z.files else None,
        },
        'sponge': {
            'bc_function': cfg['bc']['function'], 'width_frac': width,
            'x_strip_frac': sponge_x_frac, 'y_strip_frac': sponge_y_frac,
            'measured_x_cols': x_meas, 'measured_y_rows': y_meas,
            'measured_thresh': thresh,
        },
        'mask': dict(cfg['mask']),
        'obstacle_measured': meas,
        'geometry_provenance': geom_prov,
        'geometry_certification': cert,
        'window': {'t_usable_lo': float(args.t_usable_lo),
                   't_usable_hi': float(times[-1])},
        'seeds': {'run_seed': cfg.get('seed'),
                  'ic_seed': (cfg.get('ic') or {}).get('seed'),
                  'table_seed': tab_meta.get('seed')},
        'nan_check': {'pass': True, 'counts': nan_counts},
        'u_table_crosscheck': {'max_abs_diff': dU, 'pass': True},
        'sha256': {'variant_payload': _sha256(npz_path),
                   'u_table': _sha256(table)},
        'generator': 'ml_closure/nr_make_manifest.py',
        'created': datetime.now(timezone.utc).isoformat(),
    }

    cert_lines = '\n'.join(
        f"  - {c['check']}: rule {c['config_or_rule']:.6f} vs measured "
        f"{c['measured']:.6f} (|diff| {abs(c['diff']):.6f} <= tol "
        f"{c['tol']:.6f}) -> PASS" for c in cert)

    md = f"""# DATASET_MANIFEST — {run_dir.name} (scale {s}, variant {args.variant})

Generated {machine['created']} by ml_closure/nr_make_manifest.py for the
NOREFLECTION (v4-NR) products. The fenced yaml block below is the
machine-readable source of truth for dataset_piff.py — edit NOTHING by hand.

## Files
- `{npz_path.name}` — the canonical training payload actually loaded
  ({T} frames, {Ny}x{Nx}, f32 fields). `files.dataset` records the canonical
  NAME `DNS_LES_s{s}.npz` that RunData asserts before swapping in this
  `data.variant` payload; the base file is never opened.
- `{table.name}` — inlet table (t, Re, U at solver dt={dt}); stored U_snap
  reproduced from it to {dU:.2e}.

## Geometry (certified against the stored mask, not assumed)
{geom_prov}

Measured from `chi_obs_bar`: centroid ({meas['x_centroid']:.4f}, {meas['y_centroid']:.4f}),
bbox x [{meas['x_lo']:.4f}, {meas['x_hi']:.4f}] y [{meas['y_lo']:.4f}, {meas['y_hi']:.4f}],
len_x {meas['len_x']:.4f}, len_y {meas['len_y']:.4f}, area {meas['area']:.5f},
equivalent diameter {meas['D_equivalent']:.5f}.

Certification (config/rule vs measurement — independently produced operands):
{cert_lines}

Adopted: D = {D:.6f}, x_c = {x_c:.6f}, y_c = {y_c:.6f}.

## Conventions
- Pi_FF, omega_bar, ubar, vbar, U_snap, Re_snap are taken AS SHIPPED by the
  refilter build (`{args.variant}`); nothing is recomputed here.
- times[i] is the time of frame i; len(times) == n_frames (checked).
- U(t_n) for normalization comes from `{table.name}` at the table's own step
  index — never from per-snapshot field statistics.
- Sponge (bc `{cfg['bc']['function']}`, width {width}): outlet x-strip
  x/Lx in [{sponge_x_frac[0]}, 1] and top y-strip y/Ly in [{sponge_y_frac[0]}, 1];
  measured filtered support (thresh {thresh}): x cols {x_meas}, y rows {y_meas} of {Nx}.
- Record spans t = [{times[0]:.3f}, {times[-1]:.3f}]; usable window starts
  t >= {args.t_usable_lo}. Members truncated at a NaN onset end early BY
  CONSTRUCTION (L018) — the retained frames are NaN-free (checked).

{MACHINE_BLOCK_BEGIN}
```yaml
{yaml.safe_dump(machine, sort_keys=False, default_flow_style=False)}```
"""
    out_manifest.write_text(md)
    print(f"[nr-manifest] {run_dir.name}: wrote {out_manifest.name} | "
          f"{T} frames t[{times[0]:.2f},{times[-1]:.2f}] | D={D:.5f} "
          f"x_c={x_c:.4f} y_c={y_c:.4f} | geometry checks "
          f"{sum(c['pass'] for c in cert)}/{len(cert)} PASS")


if __name__ == '__main__':
    main()
