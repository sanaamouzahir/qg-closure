"""pp_overview_stage.py -- stage + render the three case-setup overview
figures ON MSEAS, and slice the one fine-DNS frame the smearing figure
needs.

WHY THIS EXISTS (2026-08-11).  The three approved overview PNGs
(`qg_dns_overview_2026-08-10`: overview_FPC / overview_cape /
overview_submarine, from `pp_overview_geometry.py`) were delivered to a
Downloads folder that no longer exists, and no copy survives locally, in
the repo, or on mseas (searched bounded, 2026-08-10 and again today).
This is therefore a REGENERATION, following the approved spec verbatim:
the renderer is the repo's own `pp_overview_geometry.py`, unchanged --
baseline row + OOD row, the IND/OOD row titles verbatim, T_shed-rounded
time stamps, FPC rows +-1.5, cape/sub +-15, cape top sponge zone blanked
(y >= 20.715), frames at t > 30 only, raw 2048^2 DNS.  Only the DATA
STAGING is rebuilt here, to that module's own documented contract:

  per member npz with keys
    omega   (2, H, W)  raw DNS vorticity (DNS.npy channel 0), f32
    chi_obs (H, W)     the member's OWN stored fine chi (DNS_FR.npz)
    t_panel, phase, U_panel (2,)
    u_t, u_U           the member's own inlet table (Re(t) panel)

FRAME ADDRESSING (the renderer's documented provenance): DNS frame j is
t = j*frame_dt, VERIFIED here against the `times` array inside the
member's DNS_FR.npz rather than assumed; the measured max deviation is
recorded in the sidecar.  Frame SELECTION goes through
metrics.nearest_frame (L024, tolerance = half the frame spacing):

  short   t_floor + 3 T_shed, advanced to the first stored frame past
          t = 30 where that lands at t <= 30 (cape_short: phase 3.13)
  long    requested 20 T_shed, fallen back PER FIGURE to the longest
          horizon BOTH of its rows actually hold (CONVENTIONS s8), so
          the two rows stay comparable.

SMEARING-FIGURE SLICE (independent second job of this script): the
FPC-const fine frame nearest t = 54.007 -- the fDNS frame already drawn
in figs/dns_fdns_smearing.png -- written as a small single-frame npz
(omega f32, fine chi_obs, t_actual, U, provenance) for scp to the paper
tree.

Runs ON MSEAS as a queued CPU job (numpy + matplotlib; memmap reads of
2-3 frames per member, never a full record).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = '/gdata/projects/ml_scope/Closure_modeling/QG-closure'
ENS = os.path.join(ROOT, 'qg-simple-package-stable', 'src', 'qg', 'outputs',
                   'SGS_closure_ensemble_noreflection')
OUT = os.path.join(ROOT, 'nn_rollout_pull', 'overview_stage_20260811')

from metrics import nearest_frame                              # noqa: E402
import pp_overview_geometry as OV                              # noqa: E402

T_MIN = OV.T_MIN                     # 30.0 -- no frame at t <= 30
LONG_REQUEST = 20.0                  # requested long horizon, T_shed units

SMEAR_MEMBER = 'FPC-const'
SMEAR_T = 54.007                     # the fDNS frame dns_fdns_smearing drew


def _member_paths(m):
    d = os.path.join(ENS, m)
    return (os.path.join(d, 'DNS.npy'), os.path.join(d, 'DNS_FR.npz'),
            os.path.join(d, 'U_of_t.npz'))


def _times_and_chi(fr_npz):
    z = np.load(fr_npz, allow_pickle=True)
    t = np.asarray(z['times'], np.float64).ravel()
    chi = np.squeeze(np.asarray(z['chi_obs'], np.float64))
    return t, chi


def _inlet(u_npz):
    z = np.load(u_npz, allow_pickle=True)
    # L022: read only the numeric keys; some members carry JSON meta strings
    return (np.asarray(z['t'], np.float64).ravel(),
            np.asarray(z['U'], np.float64).ravel())


def _U_at(t_tab, U_tab, tq):
    i = np.clip(np.searchsorted(t_tab, float(tq)), 0, t_tab.size - 1)
    j = np.clip(i - 1, 0, t_tab.size - 1)
    return float(U_tab[i if abs(t_tab[i] - tq) <= abs(t_tab[j] - tq) else j])


def _frame(dns, j):
    """DNS.npy is (B, T, C, H, W), B = 1, channel 0 = omega (the layout
    every consumer in ml_closure asserts).  Memmap read of ONE frame."""
    assert dns.ndim == 5 and dns.shape[0] == 1, dns.shape
    return np.asarray(dns[0, j, 0], np.float32)


def stage_member(m, t_short_want, t_long_want, sidecar):
    p_dns, p_fr, p_u = _member_paths(m)
    times, chi = _times_and_chi(p_fr)
    dns = np.load(p_dns, mmap_mode='r')
    nuse = min(int(dns.shape[1]), times.size)
    fdt = float(np.median(np.diff(times)))
    # the renderer's documented mapping t = j*frame_dt, VERIFIED not assumed
    dev = float(np.abs(times[:nuse] - np.arange(nuse) * fdt).max())
    tol = 0.5 * fdt * (1 + 1e-9)
    tav = times[:nuse]

    picks, phases, Us, oms = [], [], [], []
    t_tab, U_tab = _inlet(p_u)
    spec = OV.MEMBERS[m]
    for tw in (t_short_want, t_long_want):
        j, t_act, d = nearest_frame(tav, tw, tol=tol,
                                    where='overview %s' % m)
        om = _frame(dns, j)
        assert np.isfinite(om).all(), (
            '%s: non-finite DNS frame %d (t=%.4f) -- L018, refusing'
            % (m, j, t_act))
        oms.append(om)
        picks.append(t_act)
        phases.append((t_act - spec['t_floor']) / spec['T_shed'])
        Us.append(_U_at(t_tab, U_tab, t_act))
    sidecar[m] = dict(frames_t=picks, phase=phases, U=Us,
                      frame_dt=fdt, times_vs_jdt_max_dev=dev,
                      n_frames=int(nuse))
    np.savez(os.path.join(OUT, m + '.npz'),
             omega=np.stack(oms), chi_obs=chi.astype(np.float32),
             t_panel=np.array(picks), phase=np.array(phases),
             U_panel=np.array(Us), u_t=t_tab, u_U=U_tab)
    print('%-22s short t=%.4f (%.3f T)  long t=%.4f (%.3f T)  '
          'dev=%.2e' % (m, picks[0], phases[0], picks[1], phases[1], dev),
          flush=True)


def _horizons(rows):
    """(t_short_want, t_long_want) per member of one figure.

    short: t_floor + 3 T_shed, advanced past T_MIN where needed.
    long:  min over BOTH rows of min(LONG_REQUEST, available horizon)."""
    want = {}
    avail = []
    for m in rows:
        p_dns, p_fr, _ = _member_paths(m)
        times, _chi = None, None
        z = np.load(p_fr, allow_pickle=True)
        times = np.asarray(z['times'], np.float64).ravel()
        spec = OV.MEMBERS[m]
        avail.append(min(LONG_REQUEST,
                         (float(times.max()) - spec['t_floor'])
                         / spec['T_shed']))
        want[m] = [None, None]
    H = min(avail)
    for m in rows:
        spec = OV.MEMBERS[m]
        ts = spec['t_floor'] + 3.0 * spec['T_shed']
        if ts <= T_MIN:
            # first stored frame past t = 30 (recorded honestly in phase)
            z = np.load(_member_paths(m)[1], allow_pickle=True)
            times = np.asarray(z['times'], np.float64).ravel()
            ts = float(times[times > T_MIN].min())
        want[m] = [ts, spec['t_floor'] + H * spec['T_shed']]
    return want, H


def slice_smear_frame():
    p_dns, p_fr, p_u = _member_paths(SMEAR_MEMBER)
    times, chi = _times_and_chi(p_fr)
    dns = np.load(p_dns, mmap_mode='r')
    nuse = min(int(dns.shape[1]), times.size)
    fdt = float(np.median(np.diff(times)))
    j, t_act, d = nearest_frame(times[:nuse], SMEAR_T,
                                tol=0.5 * fdt * (1 + 1e-9),
                                where='smearing slice %s' % SMEAR_MEMBER)
    om = _frame(dns, j)
    assert np.isfinite(om).all(), 'non-finite smearing frame -- L018'
    t_tab, U_tab = _inlet(p_u)
    out = os.path.join(OUT, 'dns_frame_FPC-const_t54p007.npz')
    np.savez_compressed(
        out, omega=om, chi_obs=chi.astype(np.float32),
        t_actual=t_act, t_wanted=SMEAR_T, frame_index=j,
        pairing_delta=d, frame_dt=fdt,
        U=_U_at(t_tab, U_tab, t_act),
        provenance='raw 2048^2 DNS (DNS.npy channel 0) of %s; frame '
                   'selected by metrics.nearest_frame tol=half frame '
                   'spacing (L024); chi_obs = the stored fine mask from '
                   'DNS_FR.npz' % SMEAR_MEMBER)
    print('smear slice: frame %d t=%.6f (want %.6f, delta %.2e) -> %s'
          % (j, t_act, SMEAR_T, d, out), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    sidecar = {'regeneration_note': (
        'REGENERATED 2026-08-11: the approved 2026-08-10 delivery folder '
        'was deleted and no copy survives; renderer pp_overview_geometry.py '
        'unchanged from the approved spec (row titles verbatim, rounded '
        'T_shed stamps, FPC +-1.5 / cape+sub +-15, cape top zeroed, '
        't > 30 frames, raw DNS).')}
    for key, cfg in OV.FIGURES.items():
        want, H = _horizons(cfg['rows'])
        sidecar['%s_long_horizon_Tshed' % key] = H
        for m in cfg['rows']:
            stage_member(m, want[m][0], want[m][1], sidecar)
    with open(os.path.join(OUT, 'staging_sidecar.json'), 'w') as fh:
        json.dump(sidecar, fh, indent=1)
    # render with the approved renderer, unchanged
    import subprocess
    r = subprocess.run([sys.executable,
                        os.path.join(HERE, 'pp_overview_geometry.py'),
                        OUT, OUT])
    assert r.returncode == 0, 'renderer failed'
    slice_smear_frame()


if __name__ == '__main__':
    main()
