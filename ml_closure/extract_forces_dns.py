"""extract_forces_dns.py -- the force record ON THE UNFILTERED FINE DNS.

Sanaa order 2026-08-07: the force integrals are to be formed on the DNS
itself -- the 2048^2 unfiltered field in `<MEMBER>/DNS.npy` -- and NOT on
the filtered product.  The filtered-product record
(`extract_forces_probes.py`, token `fDNS`) is kept beside it; this file
produces the other leg, token `DNS`.

WHY A SECOND LEG AND NOT A REPLACEMENT
--------------------------------------
The penalization force is a BODY-SURFACE quantity and the filter does not
commute with the product:

    INT chi_bar u_bar dA   !=   INT G[chi u] dA  =  INT chi u dA

so the coarse-chi body integral of the filtered product overstates the
fine one by 128x / 15.6x / 697x (FPC / cape / sub), measured.  Both objects
are real; they are different objects.  Each leg is labelled with the FIELD
it came from and neither is served under the other's name (L010).

WHAT IS COMPUTED
----------------
Per stored fine frame:

    I_u(t) = SUM chi_fine * u_total * dA_fine        dA_fine = (L/2048)^2
    I_v(t) = SUM chi_fine * v       * dA_fine

    F      = force_extraction.force_series(t, I_u, I_v, eta_fine)
             = (rho/eta) * I  +  rho * dI/dt      [Kolomenskiy & Schneider
               2009; term 2 COMPUTED, never assumed small]
    C_D,C_L= force_extraction.coefficients(F, U_of_t, D)
             = 2 F / (rho U(t)^2 D)                [2D: D, not D^2]

L009 -- ONE IMPLEMENTATION.  `force_series`, `coefficients`,
`body_integrals` and `spectrum_peak` are IMPORTED from
`force_extraction.py`, exactly as `extract_forces_probes.py` imports them.
Nothing here re-derives a force.  This file only reads stored fields and
hands the integrals over.

L011 -- every physical parameter comes from the artifact that produced the
data, none is written into this script:
  * chi_fine  = `DNS_FR.npz['chi_obs']`, the FINE (2048^2) obstacle weight
                the DNS run itself stored -- the SMOOTHED chi as applied,
                which is what the solver's own force recorder integrates
                ("Fx = sum(chi*u)*dx*dy/eta on the SMOOTHED chi as
                applied", scalars.npz meta).  The coarse chi_obs_bar is
                NOT usable here and is not read for the integral.
  * eta_fine  = qg.pde.penalty * qg.time.dt from the member's own
                config.yaml, ASSERTED equal to the `eta` the fine run
                recorded in scalars.npz meta (two producers, L008).
  * L, Nf     = member config.yaml grid / the stored array shape.
  * U(t)      = the member's own inlet table (`U_of_t.npz`), linear in t,
                the same convention as Pi* and as the fDNS leg.
  * D         = the CONVENTIONS 3 half-height diameter from the member's
                COARSE chi_obs (`nr_common.valid_mask_from_chi`).  The
                fine-chi diameter is MEASURED and reported beside it, but
                the ruled coarse D is what normalises, so the DNS and fDNS
                legs share one denominator and are directly comparable.
                `scalars.npz`'s own `Cd_inst`/`Cl_inst` are NEVER read:
                they normalise by a stored `length` (1.0 on cape,
                1.2566 on the submarine) that is not those bodies' D, so
                the stored coefficient is 2.65x / 3.12x too large (L002).
                Only the DIMENSIONAL Fx/Fy are ever compared against.

POPULATION (CONVENTIONS 2, stated because it is neither named mask).  A
force is an integral OVER THE BODY; `m_rig` and `m_train` both exclude the
body by construction, so neither can be the population of a body integral.
The population is the FULL FINE FRAME with the `chi_fine` weight -- every
cell where the penalization acts -- and it is recorded on the output.
(The integral is evaluated over the bounding box of `chi_fine > 0` only,
after ASSERTING chi_fine is exactly zero outside it, so the restriction is
an arithmetic identity and not a population choice.)

VALIDATION (the number this leg has to earn, L008/L003).  The fine solver
wrote its OWN in-loop force record in `<MEMBER>/scalars.npz` at
dt*scalar_rate -- a genuinely independent producer, from the live state
rather than the stored fields.  This script recomputes F from `DNS.npy`
and reports correlation, mean ratio and median ratio against that record,
after MEASURING the frame registration (offsets -1/0/+1) rather than
assuming it: `DNS.npy` carries one more frame than the times array, so
"frame i is time t_i" is a claim.  The probe extraction validated at
corr 0.994-0.998 this way and this leg is held to the same standard.

L018 -- the raw `DNS.npy` of the FAILED members holds NaN frames past the
last clean one.  Every frame's integral is finiteness-checked and the last
clean frame is recorded; a non-finite frame truncates the series and is
reported, never silently ingested.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# L009: the force metric has ONE implementation and this is it.
from force_extraction import (body_integrals, force_series,          # noqa: E402
                              coefficients, spectrum_peak)
from nr_common import valid_mask_from_chi, load_inlet_table          # noqa: E402


def _meta(scalars_npz):
    z = np.load(scalars_npz, allow_pickle=True)
    return z, json.loads(str(z['meta']))


def _num(z, k):
    """L022: npz values may be metadata strings; never cast blindly."""
    a = z[k]
    if a.dtype.kind in ('U', 'S', 'O'):
        return None
    return np.asarray(a, np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ref-D', type=float, default=None,
                    help='coefficient reference-length override (square '
                         'prism: the manifest side). Default keeps the '
                         'chi-derived equivalent D byte-identically.')
    ap.add_argument('--ref-D-source', default='',
                    help='provenance of --ref-D, recorded in the json')
    ap.add_argument('--t-shed', type=float, default=None,
                    help='the ruled T_shed of this member. DEFAULT is '
                         'D/(0.21 U(t_0)), which is only the ruled value on '
                         'a CONSTANT-inflow member: on a modulated one the '
                         'campaign defines T_shed as the MEAN of '
                         'D/(0.21 U(t)) over [t_start, record end] '
                         '(nr_common.mean_shed_period), e.g. 2.8154355 on '
                         'FPC-telS-A against 2.9724019 from U(0) = 2. Pass '
                         'it so this output shares a time base with every '
                         'other figure of the member (L009).')
    a = ap.parse_args()

    member = Path(a.member)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {
        'member': member.name,
        'leg': 'DNS -- the UNFILTERED fine 2048^2 field (DNS.npy)',
        'field_source': str(member / 'DNS.npy'),
        'chi_source': str(member / 'DNS_FR.npz') + "['chi_obs'] (FINE)",
        'population': ('FULL FINE FRAME with the chi_fine weight. A body '
                       'integral has no other population: m_rig and '
                       'm_train both exclude the body by construction. '
                       'Evaluated over the bbox of chi_fine>0 after '
                       'asserting chi_fine == 0 outside it (identity).'),
        'definition': ('I = SUM chi_fine * u_total * dA_fine; '
                       'F = I/eta_fine + dI/dt; C = 2F/(rho U(t)^2 D); '
                       'rho = 1; eta_fine = penalty*dt (fine run); '
                       'D = CONVENTIONS 3 half-height diameter from the '
                       'COARSE chi_obs (shared with the fDNS leg)'),
        'code': 'force_extraction.force_series/coefficients (imported, L009)',
    }

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(member / 'config.yaml')
    L = float(cfg.qg.grid.Lx)
    pen = float(cfg.qg.pde.penalty)
    dt_f = float(cfg.qg.time.dt)
    eta_cfg = pen * dt_f

    # ---- the fine chi, from the DNS run's own record ---------------------
    zfr = np.load(member / 'DNS_FR.npz')
    chi_f = np.squeeze(np.asarray(zfr['chi_obs'], np.float64))
    times = np.asarray(zfr['times'], np.float64)
    assert chi_f.ndim == 2 and chi_f.shape[0] == chi_f.shape[1], chi_f.shape
    Nf = chi_f.shape[0]
    dA_f = (L / Nf) ** 2
    assert np.isfinite(chi_f).all() and chi_f.min() >= 0.0

    # bbox of the support; the restriction is an identity, so assert it
    nz = np.argwhere(chi_f > 0.0)
    y0, x0 = nz.min(0)
    y1, x1 = nz.max(0) + 1
    pad = 2
    y0, x0 = max(0, int(y0) - pad), max(0, int(x0) - pad)
    y1, x1 = min(Nf, int(y1) + pad), min(Nf, int(x1) + pad)
    box = np.zeros_like(chi_f, bool)
    box[y0:y1, x0:x1] = True
    assert float(np.abs(chi_f[~box]).max()) == 0.0, \
        'chi_fine is non-zero outside its bounding box -- restriction invalid'
    chi_b = np.ascontiguousarray(chi_f[y0:y1, x0:x1])
    chi_int = float(chi_f.sum() * dA_f)
    D_fine = 2.0 * np.sqrt(float((chi_f > 0.5).sum()) * dA_f / np.pi)

    # ---- the ruled D, from the COARSE chi (shared with the fDNS leg) -----
    zp = np.load(member / a.product)
    chi_c = np.squeeze(np.asarray(zp['chi_obs_bar'], np.float64))
    chi_sp = np.squeeze(np.asarray(zp['chi_sponge_bar'], np.float64))
    valid, xc, D_chi = valid_mask_from_chi(chi_c, chi_sp, L)
    # coefficient reference length: chi circle-equivalent by default; a
    # non-circular body passes its manifest-certified frontal length
    # (square prism: mask.side) -- SAME override on every extractor (L009).
    D = float(a.ref_D) if a.ref_D else D_chi
    t_prod = np.asarray(zp['times'], np.float64)

    t_tab, U_tab = load_inlet_table(member)
    U_of = (lambda tt: float(np.interp(float(tt), t_tab, U_tab)))  # noqa: E731
    T_shed = (float(a.t_shed) if a.t_shed else
              D / (0.21 * U_of(t_tab[0] if t_tab.size else 0.0)))

    # ---- eta: config against the fine run's own recorded value (L008) ----
    zs, ms = _meta(member / 'scalars.npz')
    eta_rec = float(ms['eta'])
    assert abs(eta_cfg - eta_rec) <= 1e-12 * max(eta_rec, 1e-30), \
        f'eta mismatch: config {eta_cfg!r} vs scalars.npz meta {eta_rec!r}'
    eta = eta_cfg

    rec['geometry'] = dict(L=L, Nf=int(Nf), dA_fine=dA_f,
                           D_ruled_coarse_chi=D_chi, D_reference=D,
                           ref_D_override=(None if not a.ref_D
                                           else float(a.ref_D)),
                           ref_D_source=(a.ref_D_source or None),
                           D_fine_chi=D_fine,
                           D_fine_over_D_ruled=D_fine / D_chi, xc=xc,
                           T_shed=T_shed,
                           chi_fine_body_px=int((chi_f > 0.5).sum()),
                           chi_fine_support_px=int((chi_f > 0.0).sum()),
                           chi_fine_integral=chi_int,
                           bbox=[int(y0), int(y1), int(x0), int(x1)])
    rec['eta'] = eta
    rec['eta_provenance'] = {'penalty': pen, 'dt': dt_f,
                             'source': 'member config.yaml',
                             'asserted_equal_to': 'scalars.npz meta eta',
                             'scalars_meta_eta': eta_rec}
    rec['solver_force_formula'] = ms.get('force')
    rec['stored_length_not_used'] = {
        'scalars_meta_length': float(ms.get('length', np.nan)),
        'ruled_D': D,
        'stored_over_ruled': float(ms.get('length', np.nan)) / D,
        'why': ('scalars.npz Cd_inst/Cl_inst normalise by `length`, which '
                'is not this body D on cape (1.0) or the submarine '
                '(1.2566); only the DIMENSIONAL Fx/Fy are read (L002)')}
    print(f"[geom] D_ruled={D:.6f} D_fine={D_fine:.6f} "
          f"(ratio {D_fine / D:.5f}) T_shed={T_shed:.5f}", flush=True)
    print(f"[eta] {eta:.6e} = {pen} * {dt_f}  (== scalars meta)", flush=True)

    # ---- the field ------------------------------------------------------
    m = np.load(member / 'DNS.npy', mmap_mode='r')
    assert m.ndim == 5 and m.shape[0] == 1, m.shape
    nF, nC = int(m.shape[1]), int(m.shape[2])
    assert m.shape[-1] == Nf and m.shape[-2] == Nf, m.shape
    rec['dns_npy'] = dict(shape=list(m.shape), dtype=str(m.dtype),
                          n_frames=nF, n_channels=nC,
                          n_times_in_DNS_FR=int(times.size))

    # channel identity, MEASURED on one frame (never assumed): channel 2
    # must be the u that inverts channel 0, and it must be ROTATIONAL.
    fi0 = min(nF - 1, int(times.size) // 2)
    # SAME convention as analysis/paper_plots/dns_fdns_staging/accum_fine.py,
    # which measured 1.78e-15 / 3.55e-15 / 1.78e-15 on these three members
    # (channels are (omega, psi, u, v); L019: k is PHYSICAL, 2*pi*n/L).
    om = np.asarray(m[0, fi0, 0], np.float64)
    uu = np.asarray(m[0, fi0, 2], np.float64)
    vv = np.asarray(m[0, fi0, 3], np.float64)
    k1 = 2.0 * np.pi * np.fft.fftfreq(Nf, d=L / Nf)
    KX, KY = np.meshgrid(k1, k1, indexing='xy')
    K2 = KX ** 2 + KY ** 2
    K2i = np.where(K2 == 0, 1.0, K2)
    ph = -np.fft.fft2(om) / K2i
    ph[0, 0] = 0.0
    u_from_om = np.real(np.fft.ifft2(-1j * KY * ph))
    v_from_om = np.real(np.fft.ifft2(1j * KX * ph))
    ch = dict(frame=int(fi0),
              u_resid_vs_curl_psi=float(np.abs(uu - u_from_om).max()),
              v_resid_vs_curl_psi=float(np.abs(vv - v_from_om).max()),
              u_domain_mean=float(uu.mean()), v_domain_mean=float(vv.mean()),
              U_at_frame=U_of(times[min(fi0, times.size - 1)]))
    ch['u_is_rotational'] = bool(abs(ch['u_domain_mean'])
                                 < 1e-6 * max(ch['U_at_frame'], 1e-30))
    rec['channel_identity'] = ch
    print(f"[chan] |u - curl psi|_max = {ch['u_resid_vs_curl_psi']:.3e}, "
          f"<u> = {ch['u_domain_mean']:.3e} -> rotational="
          f"{ch['u_is_rotational']}", flush=True)
    assert ch['u_is_rotational'], \
        'DNS.npy u is not rotational; the +U(t) conversion would be wrong'
    assert max(ch['u_resid_vs_curl_psi'], ch['v_resid_vs_curl_psi']) < 1e-8, \
        'DNS.npy channels 2,3 are not the velocity of channel 0'

    # ---- the integrals --------------------------------------------------
    nuse = min(nF, int(times.size))
    Iu = np.empty(nuse); Iv = np.empty(nuse)
    last_clean = -1
    for i in range(nuse):
        U = U_of(times[i])
        ub = np.asarray(m[0, i, 2, y0:y1, x0:x1], np.float64) + U
        vb = np.asarray(m[0, i, 3, y0:y1, x0:x1], np.float64)
        if not (np.isfinite(ub).all() and np.isfinite(vb).all()):
            print(f"[L018] frame {i} (t={times[i]:.3f}) non-finite -- "
                  f"series truncated here", flush=True)
            break
        Iu[i], Iv[i] = body_integrals(ub, vb, chi_b, dA_f)
        last_clean = i
        if i % 50 == 0:
            print(f"  frame {i}/{nuse} t={times[i]:.2f} "
                  f"Iu={Iu[i]:.6e}", flush=True)
    n = last_clean + 1
    assert n > 8, f'only {n} clean frames'
    t = times[:n]; Iu = Iu[:n]; Iv = Iv[:n]
    rec['frames_used'] = dict(n_clean=int(n), n_available=int(nuse),
                              t0=float(t[0]), t1=float(t[-1]),
                              truncated_by_nonfinite=bool(n < nuse))

    F = force_series(t, Iu, Iv, eta)
    C = coefficients(F, U_of, D)
    t2 = float(np.median(np.hypot(F['term2_x'], F['term2_y']))
               / max(np.median(np.hypot(F['term1_x'], F['term1_y'])), 1e-300))
    rec['term2_over_term1'] = t2
    rec['samples_per_T_shed'] = float(T_shed / np.median(np.diff(t)))
    print(f"[F] {n} frames, term2/term1 = {t2:.3e}, "
          f"{rec['samples_per_T_shed']:.2f} samples/T_shed", flush=True)

    # ---- VALIDATION against the fine solver's own in-loop record --------
    ts = _num(zs, 't').ravel()
    Fx_s = _num(zs, 'Fx').ravel()
    Fy_s = _num(zs, 'Fy').ravel()
    t_dev = max(45.0, float(t[0]))
    md = (t >= t_dev) & (t <= ts[-1])
    v = {'record': str(member / 'scalars.npz'),
         'producer': ('the fine run itself, in-loop, from the live state '
                      '(independent of DNS.npy -- L008)'),
         'window': [float(t[md][0]), float(t[md][-1])],
         'n_compared': int(md.sum()),
         'scalars_samples_per_T_shed': float(T_shed
                                             / np.median(np.diff(ts)))}
    # registration is MEASURED, not assumed: DNS.npy carries one more frame
    # than `times`, so "frame i is time t_i" is a claim.
    off = {}
    for o in (-1, 0, 1):
        tt = t[md] + o * float(np.median(np.diff(t)))
        gx = np.interp(tt, ts, Fx_s); gy = np.interp(tt, ts, Fy_s)
        cx = float(np.corrcoef(F['Fx'][md], gx)[0, 1])
        cy = float(np.corrcoef(F['Fy'][md], gy)[0, 1])
        off[str(o)] = dict(corr_Fx=cx, corr_Fy=cy, corr_mean=0.5 * (cx + cy))
    best = max(off, key=lambda k: off[k]['corr_mean'])
    v['registration_offsets'] = off
    v['registration_best_offset_frames'] = int(best)
    gx = np.interp(t[md], ts, Fx_s); gy = np.interp(t[md], ts, Fy_s)
    v['corr_Fx'] = off['0']['corr_Fx']
    v['corr_Fy'] = off['0']['corr_Fy']
    v['mean_ratio_Fx'] = float(F['Fx'][md].mean() / gx.mean())
    v['median_ratio_Fx'] = float(np.median(F['Fx'][md] / gx))
    v['rms_fluct_ratio_Fy'] = float(np.std(F['Fy'][md]) / np.std(gy))
    v['rel_l2_Fx'] = float(np.linalg.norm(F['Fx'][md] - gx)
                           / max(np.linalg.norm(gx), 1e-300))
    v['rel_l2_Fy'] = float(np.linalg.norm(F['Fy'][md] - gy)
                           / max(np.linalg.norm(gy), 1e-300))
    v['note'] = ('the two records differ in TIME SAMPLING (this leg at the '
                 'field-save cadence, the in-loop record at dt*scalar_rate) '
                 'and the in-loop record carries no dI/dt term, so exact '
                 'equality is not expected; correlation and the mean ratio '
                 'are the check')
    rec['V_vs_solver_inloop_record'] = v
    print(f"[V] corr(Fx) {v['corr_Fx']:.4f} corr(Fy) {v['corr_Fy']:.4f} "
          f"mean ratio Fx {v['mean_ratio_Fx']:.4f} "
          f"best offset {v['registration_best_offset_frames']}", flush=True)

    # coefficients of BOTH, on the ruled D, over the same window -- through
    # the ONE shared normalisation path (L009), never an inline copy
    _co_s = coefficients({'t': ts, 'Fx': Fx_s, 'Fy': Fy_s}, U_of, D)
    Cd_s, Cl_s = _co_s['Cd'], _co_s['Cl']
    msc = ts >= t_dev
    clf = C['Cl'][md] - C['Cl'][md].mean()
    rec['stats'] = dict(
        window=[float(t[md][0]), float(t[md][-1])],
        Cd_mean=float(C['Cd'][md].mean()),
        Cd_rms_fluct=float(np.std(C['Cd'][md])),
        Cl_mean=float(C['Cl'][md].mean()),
        Cl_rms_fluct=float(np.sqrt((clf ** 2).mean())),
        inloop_Cd_mean=float(Cd_s[msc].mean()),
        inloop_Cd_rms_fluct=float(np.std(Cd_s[msc])),
        inloop_Cl_mean=float(Cl_s[msc].mean()),
        inloop_Cl_rms_fluct=float(np.std(Cl_s[msc])))
    print(f"[stats] <C_D> field {rec['stats']['Cd_mean']:.4f} vs in-loop "
          f"{rec['stats']['inloop_Cd_mean']:.4f}", flush=True)

    data = dict(DNSfield_t=t, DNSfield_Iu=Iu, DNSfield_Iv=Iv,
                DNSfield_Fx=F['Fx'], DNSfield_Fy=F['Fy'],
                DNSfield_term2x=F['term2_x'], DNSfield_term2y=F['term2_y'],
                DNSfield_Cd=C['Cd'], DNSfield_Cl=C['Cl'], DNSfield_U=C['U'],
                inloop_t=ts, inloop_Fx=Fx_s, inloop_Fy=Fy_s,
                inloop_Cd=Cd_s, inloop_Cl=Cl_s,
                chi_fine_bbox=np.array([y0, y1, x0, x1]))
    bad = [k for k, val in data.items()
           if np.asarray(val).dtype.kind == 'f'
           and not np.isfinite(np.asarray(val)).all()]      # L016
    rec['nonfinite_arrays'] = bad
    if bad:
        print(f"[WARN] non-finite entries in {bad}", flush=True)

    np.savez_compressed(out / f'forces_dns_{member.name}.npz', **data)
    (out / f'forces_dns_{member.name}.json').write_text(
        json.dumps(rec, indent=1, default=float))
    print(f"[done] wrote {out}/forces_dns_{member.name}.npz + .json",
          flush=True)


if __name__ == '__main__':
    main()
