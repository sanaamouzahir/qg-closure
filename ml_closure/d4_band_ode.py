"""d4_band_ode.py -- D4: decisive band bug-or-real test (2026-08-04).

Per-shell driven-damped reconstruction of the coarse band from the
RECORDED per-step injection, compared against the measured zb_ratio(t).

Recorded drive: pi_timeseries.npz spec_every10 = shell-summed |fft2(Pi)|^2
of the UNMASKED on-the-fly Pi every 10 steps (rint(|k|) shells, coarse
grid, unnormalized fft2). The arm injects where(valid, Pi, 0); the sharp
valid window adds broadband leakage on top, measured here directly from
stored Pi frames (D2 machinery).

Scheme response (D1, live-verified CN2+AB2):
  g(k) = (1 - dt nu k^2/2)/(1 + dt nu k^2/2),
  a_{n+1} = g a_n + dt P_n/(1 + dt nu k^2/2),  equilibrium a = P/(nu k^2).
Coherent (amplitude-only) shell integration gives an UPPER bound on the
response energy; if even that sits far below the measured band, no
recorded drive explains the band -> mechanical bug (R-arm hunts it).

Populations: recorded spec = full coarse field (as dumped); leakage and
truth-band denominators = rd.valid window (the zb metric convention).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report-dir', default='reports/tandem_c1_fpc_const_raw')
    ap.add_argument('--member-dir', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    rp = Path(args.report_dir)
    md = Path(args.member_dir)

    import yaml
    cfg = yaml.safe_load(open(md / 'config.yaml'))
    nu = float(cfg['qg']['pde']['nu'])
    dt = float(cfg['qg']['time']['dt'])
    # L019 ENFORCEMENT CLAUSE: this script computes a dissipation rate, so
    # it reads L from the solver grid and the k that meets nu is PHYSICAL.
    L_dom = float(cfg['qg']['grid']['Lx'])

    z = np.load(rp / 'pi_timeseries.npz')
    spec = np.asarray(z['spec_every10'], dtype=np.float64)  # (T10, 512)
    scal = np.asarray(z['scal'], dtype=np.float64)
    tvec10 = scal[::10, 0][:spec.shape[0]]
    S = json.loads((rp / 'summary.json').read_text())
    n = int(S['coarse_n'])
    k_cut = float(S['band_convention']['k_dealias'])

    import csv as _csv
    rows = list(_csv.DictReader(open(rp / 'progress.csv')))
    t_meas = np.array([float(r['t']) for r in rows])
    zb_meas = np.array([float(r['zb_ratio']) for r in rows])

    # SHELL SELECTION in index (the dealias cut is index-defined, which
    # CONVENTIONS section 1 permits); the k that MEETS nu is physical.
    shells = np.arange(spec.shape[1], dtype=np.float64)
    shells_phys = 2.0 * np.pi * shells / L_dom
    band_sh = shells > k_cut

    # ---- 1. recorded UNMASKED Pi band amplitude --------------------------
    P2_rec = spec[:, band_sh].sum(axis=1)
    print(f'[D4] recorded UNMASKED Pi band power sqrt(sum|Pi_h|^2), '
          f'shells>{k_cut:.0f}: median {np.sqrt(np.median(P2_rec)):.3e}  '
          f'range [{np.sqrt(P2_rec.min()):.3e}, {np.sqrt(P2_rec.max()):.3e}]'
          f'  (population: full coarse field, as dumped)')

    # ---- 2. leakage drive + truth-band denominator (valid window) --------
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    ck['conf'].setdefault('data', {})['dealias_correct_pi'] = True
    ck['conf'].setdefault('model', {})['use_region_input'] = True
    from dataset_piff import RunData
    rd = RunData(str(md), ck['conf'])
    valid = np.asarray(rd.valid, dtype=np.float64)
    zc = np.load(sorted(md.glob('DNS_LES*gaussian*.npz'))[0],
                 allow_pickle=True)
    om, pi = zc['omega_bar'], zc['pi_ff']
    if om.ndim == 4:
        om, pi = om[0], pi[0]
    tv = np.asarray(zc['times']).reshape(-1)
    ky = np.fft.fftfreq(n) * n
    km = np.sqrt(ky[:, None] ** 2 + ky[None, :] ** 2)
    band = km > k_cut
    fsel = np.flatnonzero((tv >= t_meas[0]) & (tv <= t_meas[-1]))
    if fsel.size == 0:
        # L024: no stored frame inside the measurement window -- take the
        # nearest one ONLY if it is within one frame spacing of the window
        # edge; further than that is a different time and must raise, not
        # silently substitute.
        import metrics as M
        dtv = float(np.median(np.diff(tv))) if tv.size > 1 else np.inf
        j, _, _ = M.nearest_frame(tv, t_meas[0], tol=dtv,
                                  where='d4_band_ode leakage frames')
        fsel = np.array([j])
    fsel = fsel[:: max(1, fsel.size // 6)][:6]
    P2_leak, W2_valid = [], []
    for fi in fsel:
        Ph = np.fft.fft2(np.asarray(pi[fi], np.float64) * valid)
        Wh = np.fft.fft2(np.asarray(om[fi], np.float64) * valid)
        P2_leak.append(float((np.abs(Ph[band]) ** 2).sum()))
        W2_valid.append(float((np.abs(Wh[band]) ** 2).sum()))
    P2_leak_med = float(np.median(P2_leak))
    bb2 = float(np.median(W2_valid))
    print(f'[D4] valid-masked (injected) Pi band power: '
          f'{np.sqrt(P2_leak_med):.3e} (leakage-dominated); '
          f'truth band denominator bb2 (valid window): {bb2:.3e}')

    # ---- 3. per-shell coherent ODE from the stronger of the two drives ---
    # L019 DEFECT FIXED 2026-08-07 (convention sweep). This was
    #     nk2 = nu * shells[band_sh] ** 2
    # i.e. physical nu against the squared MODE INDEX, 16x too large at
    # L = 8*pi. The steady response a ~ P/(nu k^2) is then 16x too small
    # and zb_pred (a^2) 256x too small, so `ratio = zb_meas/zb_pred` came
    # out 256x too LARGE and the test was biased hard toward its `BUG`
    # branch. d1_band_equilibrium.py carried the identical defect biased
    # toward `MISMATCH`. EVERY D4 NUMBER FROM BEFORE THIS FIX IS VOID, and
    # the 2026-08-04 band-convention conclusion must not be cited on D1/D4
    # until both are re-run.
    nk2 = nu * shells_phys[band_sh] ** 2
    g = (1 - dt * nk2 / 2) / (1 + dt * nk2 / 2)
    # distribute the leakage power across band shells like the recorded
    # spectrum's shape (fallback: flat) -- coherent upper bound either way
    shape = spec[:, band_sh] / np.maximum(
        spec[:, band_sh].sum(axis=1, keepdims=True), 1e-300)
    a = np.zeros(band_sh.sum())
    zb_pred, t_pred = [], []
    for i in range(spec.shape[0]):
        # per-10-step drive amplitude per shell (coherent): use the LARGER
        # of recorded unmasked power and measured injected-leakage power,
        # shaped per the recorded spectrum
        P2_i = max(P2_rec[i], P2_leak_med)
        P_sh = np.sqrt(P2_i * shape[i])
        for _ in range(10):
            a = g * a + dt * P_sh / (1 + dt * nk2 / 2)
        zb_pred.append(float((a ** 2).sum() / bb2))
        t_pred.append(tvec10[i] if i < len(tvec10) else np.nan)
    zb_pred = np.array(zb_pred)
    print(f'[D4] ODE-predicted zb (coherent UPPER bound, recorded+leakage '
          f'drive): final {zb_pred[-1]:.3e}, max {zb_pred.max():.3e}')
    print(f'[D4] MEASURED zb: final {zb_meas[-1]:.3e}, '
          f'max {zb_meas.max():.3e}')
    ratio = zb_meas.max() / max(zb_pred.max(), 1e-300)
    if ratio > 10:
        verdict = ('BUG: the simulated band exceeds the coherent response '
                   'to EVERY recorded drive by '
                   f'{ratio:.1e}x -- the stepping/injection path is adding '
                   'band content no forcing accounts for. R-arm (D5) '
                   'localizes.')
    elif ratio < 0.1:
        verdict = ('OVER-PREDICTED by '
                   f'{1/ratio:.1e}x -- drive model too strong; check '
                   'recorded-spec normalization.')
    else:
        verdict = ('REAL: measured band is within the driven-damped '
                   'response envelope of the recorded drive '
                   f'(ratio {ratio:.2f}) -- characterize, not fix.')
    print(f'[D4] VERDICT: {verdict}')

    out = Path(args.out) if args.out else rp
    np.savez(out / 'd4_band_ode.npz', t_pred=np.array(t_pred),
             zb_pred=zb_pred, t_meas=t_meas, zb_meas=zb_meas,
             P2_rec_band=P2_rec, P2_leak_med=P2_leak_med, bb2=bb2,
             k_cut=k_cut, nu=nu, dt=dt)
    (out / 'd4_verdict.json').write_text(json.dumps(dict(
        zb_pred_final=float(zb_pred[-1]), zb_pred_max=float(zb_pred.max()),
        zb_meas_final=float(zb_meas[-1]), zb_meas_max=float(zb_meas.max()),
        ratio_meas_over_pred=float(ratio), verdict=verdict,
        populations='recorded spec full-field; leakage/denominator valid '
                    'window (zb metric convention)'), indent=1))
    print(f'[D4] -> {out}/d4_band_ode.npz, d4_verdict.json')


if __name__ == '__main__':
    main()
