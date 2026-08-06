"""
brelax_render_local.py — LOCAL renderer for the Brinkman-relaxation A/B
deliverable (Sanaa order: filtering on mseas, plots rendered locally, PNGs
into her Downloads review folder).

Reads brelax_AB_data.npz (scp'd from the member dir) and writes into
C:/Users/mouza/Downloads/rollout_diags/refilter_pilot_FPC-const/brelax_AB/:
  fields_f{t}.png          2x2 side-by-side (omega_bar, pi_ff) x (no-relax,
                           relaxed), per-field SHARED clims, seismic,
                           gaussian interp, valid-mask overlay
  spectrum_omega_bar_AB.png / spectrum_pi_ff_AB.png    shell spectra overlaid
  transfer_T_Z_AB.png / transfer_T_E_AB.png            transfer overlaid
  penetration_table.png + README.md                    the metrics table +
                           tau/penalty/wall-band-exterior + conventions
Colors: no-relax = black (current certified truth), relaxed = blue
(candidate); entity-stable across all panels.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else 'brelax_AB_data.npz')
OUT = Path(r'C:/Users/mouza/Downloads/rollout_diags/refilter_pilot_FPC-const/brelax_AB')
OUT.mkdir(parents=True, exist_ok=True)
C_OLD, C_NEW = 'black', '#1f77b4'

z = np.load(SRC, allow_pickle=False)
times = z['times']; validf = z['validf']
kidx = z['k_idx']; tau = float(z['tau'][0]); penalty = float(z['penalty'][0])
pen = json.loads(str(z['penetration']))
wall = json.loads(str(z['wall']))
frames = sorted({int(k.split('_')[0][1:]) for k in z.files
                 if k.startswith('f') and k[1:2].isdigit()})
# L009: the population/windowing statement has ONE source -- brelax_pilot.py
# writes it into the npz; it is never re-typed here.
pop = str(z['population']) + '; k_phys = k_idx*2*pi/L_dom'
L_dom = float(z['L_dom'][0]) if 'L_dom' in z.files else 8 * np.pi
kscale = 2 * np.pi / L_dom
member = str(z['member']) if 'member' in z.files else 'FPC-const'
stamp = (f"commit {str(z['commit'])[:10]} payload {str(z['script_sha256'])[:10]}"
         if 'commit' in z.files else 'unstamped')
win = f"window [{times[0]:.2f}, {times[-1]:.2f}], mean over {len(times)} frames"

for fr in frames:
    om_o = z[f'f{fr}_om_old']; om_n = z[f'f{fr}_om_new']
    pi_o = z[f'f{fr}_pi_old']; pi_n = z[f'f{fr}_pi_new']
    vmax_om = float(max(np.percentile(np.abs(om_o[validf > 0.5]), 99.5),
                        np.percentile(np.abs(om_n[validf > 0.5]), 99.5)))
    vmax_pi = float(max(np.percentile(np.abs(pi_o[validf > 0.5]), 99.5),
                        np.percentile(np.abs(pi_n[validf > 0.5]), 99.5)))
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 12.4))
    for ax, arr, lab, vm in (
            (axs[0, 0], om_o, 'omega_bar NO-RELAX', vmax_om),
            (axs[0, 1], om_n, f'omega_bar RELAXED (tau={tau:.3f})', vmax_om),
            (axs[1, 0], pi_o, 'pi_ff NO-RELAX', vmax_pi),
            (axs[1, 1], pi_n, f'pi_ff RELAXED (tau={tau:.3f})', vmax_pi)):
        ax.imshow(arr, cmap='seismic', vmin=-vm, vmax=vm,
                  interpolation='gaussian', origin='lower', aspect='equal')
        ax.contour(validf, levels=[0.5], colors='k', linewidths=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{lab}   clim ±{vm:.3g}", fontsize=10)
    fig.suptitle(f"FPC-const  brelax A/B  t={times[fr]:.2f} (frame {fr})  "
                 f"[jac32_full dl=1.5; SHARED per-field clims]", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / f'fields_f{fr:04d}.png', dpi=130)
    plt.close(fig)

for key, nm in (('om', 'omega_bar'), ('pi', 'pi_ff')):
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.plot(kidx[:129], z[f'sh_{key}_old'][:129], '-', color=C_OLD, lw=1.3,
            label=f'{nm} no-relax (current product)')
    ax.plot(kidx[:129], z[f'sh_{key}_new'][:129], '-', color=C_NEW, lw=1.3,
            label=f'{nm} relaxed (tau={tau:.3f})')
    ax.set_yscale('log'); ax.set_xlim(0, 128)
    ax.set_xlabel(f'ring index k_idx (physical k = k_idx*{kscale:.4g})')
    ax.set_ylabel(f'shell |{nm}_hat|^2 (forward norm)')
    ax.set_title(f"FPC-const {nm} shell A/B -- brelax\n{win}; {pop}", fontsize=8.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout(); fig.savefig(OUT / f'spectrum_{nm}_AB.png', dpi=130)
    plt.close(fig)

kphys = kidx * kscale
te_old = np.zeros_like(z['tz_old']); te_old[1:] = z['tz_old'][1:] / kphys[1:] ** 2
te_new = np.zeros_like(z['tz_new']); te_new[1:] = z['tz_new'][1:] / kphys[1:] ** 2
for nm, a_old, a_new in (('T_Z', z['tz_old'], z['tz_new']),
                         ('T_E', te_old, te_new)):
    lint = 1e-3 * float(max(np.abs(a_old[:129]).max(), np.abs(a_new[:129]).max()))
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.plot(kidx[:129], a_old[:129], '-', color=C_OLD, lw=1.3, label=f'{nm} no-relax')
    ax.plot(kidx[:129], a_new[:129], '-', color=C_NEW, lw=1.3,
            label=f'{nm} relaxed (own truth pair)')
    ax.axhline(0, color='0.6', lw=0.6)
    ax.set_yscale('symlog', linthresh=lint)
    ax.set_xlim(0, 128)
    ax.set_xlabel('ring index k_idx, LINEAR')
    ax.set_ylabel(nm)
    ax.set_title(f"FPC-const {nm} A/B -- brelax\n{win}; {pop}; "
                 f"linthresh={lint:.2e}", fontsize=8.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout(); fig.savefig(OUT / f'transfer_{nm}_AB.png', dpi=130)
    plt.close(fig)

ach = pen.get('target_achieved', True)
rows = [
    ('fine DNS truth (reference)', f"{pen['fine_reference_speed_pct']:.2f}", '--'),
    ('no-relax product (current shipped truth)',
     f"{pen['norelax_speed_pct']:.2f}", f"{pen['norelax_xcomp_pct']:.2f}"),
    (f'RELAXED (tau={tau:.3f})  <-- candidate',
     f"{pen['relaxed_speed_pct']:.2f}", f"{pen['relaxed_xcomp_pct']:.2f}"),
    ('rollout equilibrium (cert. battery)',
     f"{pen['rollout_equilibrium_speed_pct']:.2f}", '--'),
    (f"target (<= {pen['target_pct']:.1f})"
     + ('' if ach else '   *** NOT REACHABLE ***'),
     f"{pen['target_pct']:.1f}", '--'),
]
if 'projection_floor_speed_pct' in pen:
    rows.append(('incompressible-projection floor (tau -> inf)',
                 f"{pen['projection_floor_speed_pct']:.2f}", '--'))
    rows.append(('[pre-projection damped field, NOT shipped]',
                 f"{pen['preprojection_relaxed_speed_pct']:.3f}",
                 f"{pen['preprojection_relaxed_xcomp_pct']:.3f}"))
fig, ax = plt.subplots(figsize=(8.6, 3.2))
ax.axis('off')
tbl = ax.table(cellText=[[r[0], r[1], r[2]] for r in rows],
               colLabels=['population: chi>0.5 interior, all frames',
                          'mean speed %U', 'mean |x-comp| %U'],
               loc='center', cellLoc='left')
tbl.auto_set_font_size(False); tbl.set_fontsize(9)
tbl.scale(1, 1.4)
ax.set_title(f"{member} interior penetration (|u_rot+U| on the SHIPPED state) "
             f"--  penalty={penalty}, tau={tau:.4f}\nwall-band exterior effect "
             f"(chi in (1e-3,0.5]): omega rel-rms change "
             f"{wall['d_om_mean']*100:.2f}%, speed change "
             f"{wall['d_sp_mean_pctU']:.3f}%U; far-field max |d omega| "
             f"{wall['far_max']:.2e}\n{stamp}", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'penetration_table.png', dpi=140)
plt.close(fig)

floor_line = (f"| incompressible-projection floor (tau->inf) | "
              f"{pen['projection_floor_speed_pct']:.2f} | -- |\n"
              f"| [pre-projection damped field, NOT shipped] | "
              f"{pen['preprojection_relaxed_speed_pct']:.3f} | "
              f"{pen['preprojection_relaxed_xcomp_pct']:.3f} |\n"
              if 'projection_floor_speed_pct' in pen else '')
verdict = ('target MET' if ach else
           f"*** target {pen['target_pct']:.1f}%U NOT REACHABLE *** -- the "
           f"incompressible projection floors interior speed at "
           f"{pen.get('projection_floor_speed_pct', float('nan')):.2f}%U; tau "
           f"was set at the knee ({pen.get('target_effective_pct', 0):.2f}%U)")
(OUT / 'README.md').write_text(f"""# {member} Brinkman-relaxation A/B (brelax pilot)
Convention: filter_convention = allgauss_dl1p5_spectral_brelax
R: total velocity (u_rot+U(t), v) damped by exp(-penalty*chi*tau), omega = curl;
J legs get the LINEAR part of R; chain G_relax = R o restrict o G2 o G1.
penalty = {penalty}, tau = {tau:.4f}.  VERDICT: {verdict}.
Provenance: {stamp}.

Metric = |u_rot + U(t)| over chi>0.5, evaluated on the SHIPPED relaxed state,
i.e. AFTER the curl/inverse-laplacian round trip. That matters: damp*(u_rot+U)
is not divergence-free, so the state's velocity is its solenoidal projection,
which puts flow back into the interior. Tuning on the damped field instead
(the first version of this pilot did) overstates the damping achieved.

| case | interior mean speed %U | interior mean |x-comp| %U |
|---|---|---|
| fine DNS truth (reference) | {pen['fine_reference_speed_pct']:.2f} | -- |
| no-relax product (current shipped truth) | {pen['norelax_speed_pct']:.2f} | {pen['norelax_xcomp_pct']:.2f} |
| RELAXED (tau={tau:.3f}) | {pen['relaxed_speed_pct']:.2f} | {pen['relaxed_xcomp_pct']:.2f} |
| rollout equilibrium | {pen['rollout_equilibrium_speed_pct']:.2f} | -- |
{floor_line}
Wall-band EXTERIOR effect (chi in (1e-3, 0.5], nothing hidden): omega rel-rms
change {wall['d_om_mean']*100:.2f}%; mean speed change {wall['d_sp_mean_pctU']:.3f}%U;
far-field (chi<=1e-6) max |d omega| = {wall['far_max']:.2e}.

Population/windowing (single-sourced from the build, L009): {pop}
Fields: frames {frames}, shared per-field clims, cmap seismic, aspect-equal.
Product: DNS_LES_s8_specg_jac32_dl15_brelax.npz (mseas member dir).
Decision pending Sanaa: approve -> fleet re-pass with relaxed convention;
reject -> no fleet action (interior is valid-mask-excluded), record kept.
""")
print(f"[render-local] {len(list(OUT.glob('*.png')))} PNGs + README.md -> {OUT}")
