"""extract_pi_cospectra.py -- B8: the TRUTH-side realised SGS transfer
budget and Pi co-spectra, FROM THE STORED PRODUCT.

B8 was a gap card because the realised closure terms `<omega Pi>` and
`<-psi Pi>` "exist solely in the lockstep stats.npz, where they are
twin-paired".  They do not: the stored product carries `pi_ff` beside
`omega_bar`, so the TRUTH side is one data pass over files that already
exist -- no rerun, no twin.  This is that pass.

WHAT IS COMPUTED, per stored product frame, on a NAMED population:

    psi_bar   = Laplacian^-1 omega_bar          (spectral, PHYSICAL k, L019)
    omega*    = omega_bar * D / U(t)            (CONVENTIONS 3)
    psi*      = psi_bar / (U(t) * D)
    Pi*       = pi_ff * D^2 / U(t)^2

    [<Pi*^2>]^{1/2} ,  <omega* Pi*> ,  -<psi* Pi*>      (means over the mask)

    T_Z(k) = SUM_{|k|} Re conj(F{m omega}) F{m Pi}      (DIMENSIONAL, the
    T_E(k) = SUM_{|k|} Re conj(F{m (-psi)}) F{m Pi}      same convention as
                                                         fr_sets.transfer)

`F` is `rfft2(., norm='forward')` with the Hermitian shell weights of
`fr_core._shell_index`, reimplemented here ONLY because fr_core is a local
module and this runs on the cluster; the shell convention is asserted
against the product's own `k_index` length by the consumer.

POPULATION (CONVENTIONS 2).  These are MODEL-vs-TRUTH quantities -- they
score a closure -- so the ruled population is `m_train`.  It is computed
BEFORE the transform (valid-zeroing, same windowing on both legs, L013) and
`m_rig` is computed alongside and stored under its own name so that a
consumer can never take one for the other.  The masks are READ from the
campaign's own `mask_populations_<MEMBER>.npz` (the same arrays
`fr_core.configure` loads) and the `m_rig` leg is ASSERTED against
`nr_common.valid_mask_from_chi` recomputed from the product's own chi
fields -- two independent producers, so the check can fail (L008).

FULL-FRAME TRANSFORMS ARE BANNED here (CONVENTIONS 2): the truth Pi is
large inside the obstacle where every model's is zero by construction, and
the sharp edge dumps that mismatch into the high-k shells.

NON-DIMENSIONALISATION IS APPLIED ONCE (L002).  `pi_ff` as stored is
DIMENSIONAL; the product records its own convention in `_pi_convention` and
that string is carried into the output.  Both the dimensional and the
starred scalars are stored, each under its own name, so no consumer can
scale a second time.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from nr_common import valid_mask_from_chi, load_inlet_table        # noqa: E402


def shell_machinery(N):
    """Ring index + Hermitian weights for rfft2(norm='forward') on N x N.
    Same construction as analysis/final_rollout/fr_core._shell_index."""
    kx = np.fft.rfftfreq(N) * N
    ky = np.fft.fftfreq(N) * N
    idx = np.rint(np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)).astype(int)
    w = np.full(kx.shape, 2.0)
    w[0] = 1.0
    if N % 2 == 0:
        w[-1] = 1.0
    w = np.broadcast_to(w, idx.shape)
    return idx, w, int(idx.max()) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    ap.add_argument('--masks', default=None,
                    help='mask_populations_<MEMBER>.npz (m_train/m_rig). '
                         'Required: m_train cannot be rebuilt from the '
                         'product alone (it needs the dataset SDF).')
    ap.add_argument('--out', required=True)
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
    masks = Path(a.masks) if a.masks else (HERE / 'fp_stage' /
                                           f'mask_populations_{member.name}.npz')
    assert masks.exists(), f'masks not found: {masks}'

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(member / 'config.yaml')
    L = float(cfg.qg.grid.Lx)

    z = np.load(member / a.product, allow_pickle=True)
    chi = np.squeeze(np.asarray(z['chi_obs_bar'], np.float64))
    chi_sp = np.squeeze(np.asarray(z['chi_sponge_bar'], np.float64))
    t = np.asarray(z['times'], np.float64)
    om = np.asarray(z['omega_bar'], np.float64)
    pi = np.asarray(z['pi_ff'], np.float64)
    if om.ndim == 4:
        assert om.shape[0] == 1, om.shape
        om, pi = om[0], pi[0]
    assert om.shape == pi.shape and om.shape[0] == t.size, \
        (om.shape, pi.shape, t.shape)
    N = om.shape[-1]

    valid, xc, D = valid_mask_from_chi(chi, chi_sp, L)
    t_tab, U_tab = load_inlet_table(member)
    U_of = (lambda x: float(np.interp(float(x), t_tab, U_tab)))    # noqa: E731
    T_shed = (float(a.t_shed) if a.t_shed else
              D / (0.21 * U_of(t_tab[0] if t_tab.size else 0.0)))

    zm = np.load(masks, allow_pickle=True)
    m_train = np.asarray(zm['m_train'], bool)
    m_rig = np.asarray(zm['m_rig'], bool)
    # L008: the shipped m_rig against the one recomputed from the product's
    # own chi fields -- genuinely different producers.
    assert m_rig.shape == valid.shape, (m_rig.shape, valid.shape)
    n_dis = int((m_rig ^ valid).sum())
    assert n_dis == 0, f'shipped m_rig differs from product-derived on {n_dis} px'
    assert not (m_train & ~m_rig).any(), 'm_train must be a subset of m_rig'

    rec = {
        'member': member.name, 'product': a.product,
        'figure': 'B8 -- realised SGS transfer budget, TRUTH side',
        'leg': 'fDNS (the stored filtered-DNS product)',
        'population_primary': 'm_train (MODEL vs TRUTH, CONVENTIONS 2)',
        'm_train_px': int(m_train.sum()), 'm_rig_px': int(m_rig.sum()),
        'masks_source': str(masks),
        'windowing': ('valid-zeroed BEFORE the transform, the same window '
                      'on both legs (CONVENTIONS 2, L013); full-frame '
                      'transforms are banned in model-vs-truth diagnostics'),
        'pi_convention_from_product': str(z['_pi_convention'])
        if '_pi_convention' in z.files else None,
        'geometry': dict(D=D, xc=xc, L=L, N=int(N), T_shed=T_shed),
        'nondim': ('omega* = omega D/U(t); psi* = psi/(U(t) D); '
                   'Pi* = Pi D^2/U(t)^2 -- applied ONCE (L002); the '
                   'dimensional co-spectra are stored separately'),
        'cospectra_convention': ("rfft2(norm='forward'), Hermitian shell "
                                 "weights, ring index k (CONVENTIONS 1a); "
                                 "T_Z and T_E are DIMENSIONAL, the same "
                                 "convention as fr_sets.transfer"),
    }

    IDX, W2, NSH = shell_machinery(N)
    k1 = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)                  # L019
    KX, KY = np.meshgrid(k1, k1, indexing='xy')
    K2 = KX ** 2 + KY ** 2
    K2i = np.where(K2 == 0, 1.0, K2)

    def shellsum(x):
        return np.bincount(IDX.ravel(), (x * W2).ravel(),
                           minlength=NSH)[:NSH]

    nT = int(t.size)
    o = dict(t=t, U=np.array([U_of(x) for x in t]))
    for nm in ('rmsPi_star', 'omPi_star', 'negpsiPi_star',
               'rmsPi_dim', 'omPi_dim', 'negpsiPi_dim'):
        o[nm] = np.full(nT, np.nan)
    o['rmsPi_star_mrig'] = np.full(nT, np.nan)
    TZ = np.zeros((nT, NSH)); TE = np.zeros((nT, NSH))
    mt = m_train.astype(np.float64)
    mr = m_rig.astype(np.float64)
    npx = float(m_train.sum())

    for i in range(nT):
        w = om[i]
        p = pi[i]
        if not (np.isfinite(w).all() and np.isfinite(p).all()):
            print(f'[L018] frame {i} (t={t[i]:.3f}) non-finite -- stopping',
                  flush=True)
            nT = i
            break
        ph = -np.fft.fft2(w) / K2i
        ph[0, 0] = 0.0
        ps = np.real(np.fft.ifft2(ph))
        U = o['U'][i]
        ws = w * (D / U); ps_s = ps / (U * D); p_s = p * (D * D / (U * U))
        o['rmsPi_star'][i] = np.sqrt(float((mt * p_s ** 2).sum()) / npx)
        o['omPi_star'][i] = float((mt * ws * p_s).sum()) / npx
        o['negpsiPi_star'][i] = -float((mt * ps_s * p_s).sum()) / npx
        o['rmsPi_dim'][i] = np.sqrt(float((mt * p ** 2).sum()) / npx)
        o['omPi_dim'][i] = float((mt * w * p).sum()) / npx
        o['negpsiPi_dim'][i] = -float((mt * ps * p).sum()) / npx
        o['rmsPi_star_mrig'][i] = np.sqrt(float((mr * p_s ** 2).sum())
                                          / float(m_rig.sum()))
        Fp = np.fft.rfft2(p * mt, norm='forward')
        TZ[i] = shellsum((np.conj(np.fft.rfft2(w * mt,
                                               norm='forward')) * Fp).real)
        TE[i] = shellsum((np.conj(np.fft.rfft2(-ps * mt,
                                               norm='forward')) * Fp).real)
        if i % 50 == 0:
            print(f'  frame {i}/{t.size} t={t[i]:.2f} '
                  f"<omPi*>={o['omPi_star'][i]:.4e}", flush=True)

    for k in list(o):
        o[k] = o[k][:nT]
    TZ = TZ[:nT]; TE = TE[:nT]
    rec['n_frames_clean'] = int(nT)
    rec['n_frames_available'] = int(t.size)
    rec['truncated_by_nonfinite'] = bool(nT < t.size)

    data = dict(k_index=np.arange(NSH, dtype=np.float64),
                k_phys=2.0 * np.pi * np.arange(NSH) / L,
                truth_TZ=TZ, truth_TE=TE,
                m_train_px=np.array([float(m_train.sum())]),
                m_rig_px=np.array([float(m_rig.sum())]))
    for k, v in o.items():
        data['truth_' + k] = v

    # a CONSISTENCY CHECK with an external scale (L003): the k-sum of the
    # dimensional T_Z must equal the valid-zeroed spatial mean <m om, m Pi>
    # over N^2 by Parseval, independently of the shell binning.
    i0 = min(nT - 1, nT // 2)
    ph = -np.fft.fft2(om[i0]) / K2i; ph[0, 0] = 0.0
    ps = np.real(np.fft.ifft2(ph))
    lhs = float(TZ[i0].sum())
    rhs = float((mt * om[i0] * mt * pi[i0]).sum()) / (N * N)
    rec['parseval_TZ'] = dict(frame=int(i0), k_sum=lhs, spatial=rhs,
                              rel=abs(lhs - rhs) / max(abs(rhs), 1e-300))
    lhs_e = float(TE[i0].sum())
    rhs_e = float((mt * (-ps) * mt * pi[i0]).sum()) / (N * N)
    rec['parseval_TE'] = dict(k_sum=lhs_e, spatial=rhs_e,
                              rel=abs(lhs_e - rhs_e) / max(abs(rhs_e), 1e-300))
    print(f"[parseval] T_Z {rec['parseval_TZ']['rel']:.2e}  "
          f"T_E {rec['parseval_TE']['rel']:.2e}", flush=True)

    bad = [k for k, v in data.items()
           if np.asarray(v).dtype.kind == 'f'
           and not np.isfinite(np.asarray(v)).all()]                # L016
    rec['nonfinite_arrays'] = bad
    if bad:
        print(f'[WARN] non-finite entries in {bad}', flush=True)

    np.savez_compressed(out / f'pi_cospectra_{member.name}.npz', **data)
    (out / f'pi_cospectra_{member.name}.json').write_text(
        json.dumps(rec, indent=1, default=float))
    print(f'[done] wrote {out}/pi_cospectra_{member.name}.npz + .json',
          flush=True)


if __name__ == '__main__':
    main()
