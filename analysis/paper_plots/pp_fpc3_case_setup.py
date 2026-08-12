#!/usr/bin/env python
"""FPC3-const pre-launch case-setup figure + preflight numbers (2026-08-12).

New DNS geometry: flow past THREE cylinders (member FPC3-const), Re = 3900
const. Middle cylinder = the EXACT production FPC body (r = pi/5 at the domain
centre — read from the FPC-const DATASET_MANIFEST, not guessed); top/bottom
pair same D at x + dx_gap = 4D, y +- y_off = Ly/4.

The chi field is built by EXEC-ING THE DEPLOYED APPEND CODE
(solver_patches_sub/three_cylinder_mask_append.py) on a mock grid — never a
re-implementation of the rasterizer (L017/L008: the sanity numbers certify the
code that will run, and the same build is cross-checked post-launch against
the solver-stored chi_obs).

Dealias placement: N/A — pure geometry, no spectral operation (L007 docstring
rule; population = the full 2048^2 grid, no validity mask exists pre-run).

Outputs (reports/newcase_FPC3-const/):
  case_setup_FPC3-const.png   black-on-white mask, aspect-preserving, sponge
                              bands, all three centres annotated, wake cone
  mask_sanity.json            measured mask numbers + stability metric
A copy of the PNG goes to C:/Users/mouza/Downloads/ for Sanaa's review.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports' / 'newcase_FPC3-const'
OUT.mkdir(parents=True, exist_ok=True)
DOWNLOADS = Path('C:/Users/mouza/Downloads')

# --- charter constants (FPC-const manifest, read 2026-08-12; L002) -----------
D = 1.2566370614359172          # = 2*pi/5, charter cylinder D
R = D / 2.0                     # 0.6283185307179586 = manifest mask.r
L = 8.0 * np.pi                 # Lx = Ly = 25.132741
NG = 2048
NU = 6.4443e-4                  # Re_mid 3900 at U_mid 2 (modulation.py NU)
U_MID = 2.0                     # U(3900), U_PER_RE*3900 exactly
PENALTY = 1.25
DX_GAP = 4.0 * D                # 5.026548245743669 = 1.6*pi (streamwise gap)
Y_OFF = L / 4.0                 # 6.283185307179586 = 2*pi (lateral offset)
X_MID, Y_MIDC = L / 2.0, L / 2.0
X_DS = X_MID + DX_GAP           # 17.592919 = 0.7*Lx
CENTERS = [(X_MID, Y_MIDC), (X_DS, Y_MIDC + Y_OFF), (X_DS, Y_MIDC - Y_OFF)]
# lrs sponge (FPC-family noreflection convention, launch chain values)
X_LEFT_FRAC, SEAM_FRAC, WIDTH_FRAC = 0.05, 0.025, 0.025
CD_RE3900 = 1.0                 # circular-cylinder C_d at Re 3900 (~0.98-1.0)
BCOEF = 0.30                    # turbulent wake half-width b = 0.3 sqrt(Cd D x)

# --- 1. build chi with the EXACT deployed append code ------------------------
append_path = ROOT / 'solver_patches_sub' / 'three_cylinder_mask_append.py'
code = append_path.read_text()


class _MockGrid:
    Lx, Ly, Nx, Ny = L, L, NG, NG
    device = 'cpu'


ns = {'torch': torch, 'mask_library': {}}
exec(compile(code, str(append_path), 'exec'), ns)
chi = ns['mask_library']['three_cylinder'](_MockGrid(), None)[0].numpy()

# --- 2. mask sanity numbers --------------------------------------------------
dxg = L / NG
xs = np.linspace(0.0, L, NG)            # the append's torch.linspace convention
ys = np.linspace(0.0, L, NG)
w = np.clip(chi, 0.0, 1.0)
area = w.sum() * dxg * dxg              # linspace endpoint spacing = L/(N-1);
dxl = xs[1] - xs[0]                     # use the true sample spacing
area = w.sum() * dxl * dxl
cx = (w * xs[None, :]).sum() / w.sum()
cy = (w * ys[:, None]).sum() / w.sum()
vals = sorted(set(np.unique(chi).tolist()))
n_half = int((chi == 0.5).sum())
# per-disc areas via nearest-centre partition
XX, YY = np.meshgrid(xs, ys)
d2 = [np.hypot(XX - xc, YY - yc) for (xc, yc) in CENTERS]
owner = np.argmin(np.stack(d2), axis=0)
per_disc = []
for i, (xc, yc) in enumerate(CENTERS):
    wi = w * (owner == i)
    ai = wi.sum() * dxl * dxl
    per_disc.append({
        'center_config': [xc, yc],
        'centroid_measured': [float((wi * xs[None, :]).sum() / wi.sum()),
                              float((wi * ys[:, None]).sum() / wi.sum())],
        'area': float(ai),
        'D_from_area': float(2.0 * np.sqrt(ai / np.pi)),
    })
min_cc = min(np.hypot(a[0] - b[0], a[1] - b[1])
             for i, a in enumerate(CENTERS) for b in CENTERS[i + 1:])

# --- 3. stability metric (the FPSq/newcase gate, same formula) ---------------
K_CUT = (NG // 2) * (2.0 * np.pi / L) * (2.0 / 3.0) * np.sqrt(2.0)  # 241.359
U_WAKE_FPC = 6.014              # survey-inverted FPC-const |U|_max (S=0.77 @2.5e-4)
BLOCKAGE = 1.0 / (1.0 - 2.0 * D / L)    # pair station: 2 discs across Ly
U_WAKE = U_WAKE_FPC * BLOCKAGE


def S_metric(U, dt):
    return (5.0 / 12.0) * (K_CUT * U * dt) ** 4 / (NU * K_CUT ** 2 * dt)


stab = {
    'k_cut_phys': K_CUT,
    'U_inlet': U_MID,
    'U_wake_projected': U_WAKE,
    'blockage_speedup_pair_station': BLOCKAGE,
    'S_at_dt2p5em4': S_metric(U_WAKE, 2.5e-4),
    'S_at_dt1p25em4': S_metric(U_WAKE, 1.25e-4),
    'S_gate': 0.8,
    'S_margin_1p5x_gap_jet_at_1p25em4': S_metric(U_WAKE * 1.5, 1.25e-4),
    'CFL_inlet_1p25em4': U_MID * 1.25e-4 / (L / NG),
    'CFL_wake_1p25em4': U_WAKE * 1.25e-4 / (L / NG),
    'decision': 'dt = 1.25e-4 (2.5e-4 FAILS the 0.8 gate at the projected '
                'wake speed); save_rate 3600, sigma_max 6400',
}

# --- 4. wake-separation numbers ----------------------------------------------
def b_half(dx_from_body):
    return BCOEF * np.sqrt(CD_RE3900 * D * dx_from_body)


sep = {
    'dx_gap': DX_GAP, 'dx_gap_over_D': DX_GAP / D,
    'y_off': Y_OFF, 'y_off_over_D': Y_OFF / D,
    'b_half_at_pair_x': float(b_half(DX_GAP)),
    'lateral_clearance_centerline_to_pair_inner_edge': Y_OFF - R,
    'clearance_over_b': float((Y_OFF - R) / b_half(DX_GAP)),
    'required_margin': 2.0,
    'b_half_at_outlet_sponge': float(b_half(0.975 * L - X_MID)),
    'pair_wrap_spacing': L - 2.0 * Y_OFF,
    'pair_direct_spacing': 2.0 * Y_OFF,
    'left_sponge_gap_over_D': (X_MID - R - 0.988) / D,
    'right_sponge_gap_over_D': (0.975 * L - (X_DS + R)) / D,
}

sanity = {
    'member': 'FPC3-const',
    'append_sha256': hashlib.sha256(code.encode()).hexdigest(),
    'grid': [NG, NG], 'L': L,
    'values': vals, 'n_boundary_half_cells': n_half,
    'centroid_union': [float(cx), float(cy)],
    'centroid_union_expected': [X_MID + 2.0 * DX_GAP / 3.0, Y_MIDC],
    'area_union': float(area), 'area_expected_3_pi_r2': 3.0 * np.pi * R * R,
    'per_disc': per_disc,
    'min_center_separation': float(min_cc),
    'stability': stab, 'separation': sep,
}
(OUT / 'mask_sanity.json').write_text(json.dumps(sanity, indent=1))

# --- 5. case-setup figure (black-on-white, aspect-preserving) ----------------
fig, ax = plt.subplots(figsize=(9.6, 9.6))
ax.set_facecolor('white')
# sponge bands (lrs: left inflow-recycling band + right outlet band)
x_seam = (X_LEFT_FRAC + SEAM_FRAC) * L
ax.add_patch(Rectangle((0, 0), X_LEFT_FRAC * L, L, facecolor='0.88',
                       edgecolor='none', zorder=0))
ax.add_patch(Rectangle((X_LEFT_FRAC * L, 0), SEAM_FRAC * L, L,
                       facecolor='0.94', edgecolor='none', zorder=0))
ax.add_patch(Rectangle(((1.0 - WIDTH_FRAC) * L, 0), WIDTH_FRAC * L, L,
                       facecolor='0.88', edgecolor='none', zorder=0))
ax.text(0.5 * X_LEFT_FRAC * L, 0.985 * L, 'sponge\n(left)', ha='center',
        va='top', fontsize=8, color='0.35')
ax.text((1.0 - 0.5 * WIDTH_FRAC) * L, 0.985 * L, 'sponge\n(right)',
        ha='center', va='top', fontsize=8, color='0.35', rotation=0)
# mask: black on white, contoured boundary
ax.contourf(xs, ys, chi, levels=[0.25, 1.5], colors=['black'], zorder=3)
ax.contour(xs, ys, chi, levels=[0.5], colors='k', linewidths=0.8, zorder=4)
# middle-cylinder wake cone b(x) = 0.3 sqrt(Cd D (x - x0))
xw = np.linspace(X_MID + R, 0.975 * L, 200)
bw = b_half(xw - X_MID)
ax.plot(xw, Y_MIDC + bw, 'k--', lw=0.9, zorder=2)
ax.plot(xw, Y_MIDC - bw, 'k--', lw=0.9, zorder=2)
ax.fill_between(xw, Y_MIDC - bw, Y_MIDC + bw, color='0.75', alpha=0.5,
                zorder=1)
ax.text(0.93 * L, Y_MIDC - b_half(0.93 * L - X_MID) - 0.85,
        r'$b(x)=0.3\sqrt{C_d D\,(x-x_{mid})}$', fontsize=9, ha='right',
        va='top')
# annotations
labels = ['1 (middle)', '2 (top)', '3 (bottom)']
for (xc, yc), lab in zip(CENTERS, labels):
    ax.plot(xc, yc, 'w+', ms=6, zorder=5)
    ax.annotate(f'{lab}\n({xc:.4f}, {yc:.4f})\nD = {D:.4f}',
                xy=(xc, yc), xytext=(xc - 4.4, yc + 1.6), fontsize=9,
                arrowprops=dict(arrowstyle='-', lw=0.7))
ax.annotate('', xy=(X_DS, 2.0), xytext=(X_MID, 2.0),
            arrowprops=dict(arrowstyle='<->', lw=0.9))
ax.text(0.5 * (X_MID + X_DS), 2.35, rf'$\Delta x = 4D = {DX_GAP:.4f}$',
        ha='center', fontsize=9)
ax.annotate('', xy=(X_DS + 2.2, Y_MIDC + Y_OFF), xytext=(X_DS + 2.2, Y_MIDC),
            arrowprops=dict(arrowstyle='<->', lw=0.9))
ax.text(X_DS + 2.5, Y_MIDC + 0.5 * Y_OFF,
        rf'$y_{{off}} = L_y/4 = {Y_OFF:.4f}$', fontsize=9, rotation=90,
        va='center')
ax.annotate(rf'$U_\infty = {U_MID:.1f}$ (Re 3900 const)', xy=(0.35, Y_MIDC),
            xytext=(1.9, Y_MIDC + 2.6), fontsize=10,
            arrowprops=dict(arrowstyle='->', lw=1.0))
ax.set_xlim(0, L)
ax.set_ylim(0, L)
ax.set_aspect('equal')                  # never stretch
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('FPC3-const case setup — three cylinders, Re = 3900 const, '
             f'{NG}$^2$, $L = 8\\pi$, dt = 1.25e-4\n'
             'middle = production FPC body; pair clears the middle wake by '
             f'{sep["clearance_over_b"]:.1f} half-widths (required $\\geq$ 2)',
             fontsize=10)
fig.tight_layout()
png = OUT / 'case_setup_FPC3-const.png'
fig.savefig(png, dpi=180, facecolor='white')
plt.close(fig)
shutil.copy2(png, DOWNLOADS / 'FPC3-const_case_setup.png')
print(json.dumps({k: sanity[k] for k in
                  ('centroid_union', 'centroid_union_expected', 'area_union',
                   'area_expected_3_pi_r2', 'min_center_separation',
                   'values', 'n_boundary_half_cells')}, indent=1))
print(json.dumps(stab, indent=1))
print(json.dumps(sep, indent=1))
print(f'wrote {png}')
