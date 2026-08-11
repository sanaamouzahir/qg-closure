"""Export BOTH population masks for every geometry in the fDNS set.

CONVENTIONS section 2 names two populations and they are not
interchangeable:

    m_rig   = chi_obs <= 0.5 & chi_sponge <= 1e-2     (the rollout rig's)
    m_train = dataset_piff.RunData.valid              (the model's)

m_train is taken from the PRODUCTION loader (ClosureForcing -- the same
object the NN rollout arm used), never re-derived: a re-implementation
would test the re-implementation (L011).  m_rig is built from the stored
product's own chi fields.

Geometry (xc, yc, D) is derived from the coarse chi_obs by the rig's own
formula and ASSERTED against the ruled value.  FPCape's
DATASET_MANIFEST.md carries D = 1.0 / 1.256637; the correct value is
2.6471, and a manifest read is a 7.01x / 4.44x error on any Pi*.  The
manifest is never consulted for D.
"""
import json
import os
import sys

import numpy as np

CODE = '/home/sanaamz/qg-closure/ml_closure'
DATA = '/home/sanaamz/qg-data/SGS_closure_ensemble_noreflection'
OUT = '/home/sanaamz/pull_fdns'
PRODUCT = 'DNS_LES_s8_specg_jac32_dl15.npz'
L_DOM = 25.132741228718345
sys.path.insert(0, CODE)

# member -> (ckpt run name, ruled D)
# FPC-telS-A takes the FPC family checkpoint nr_fpc_v4, which is the
# checkpoint whose conf lists it (conf_piff_nr_fpc_v4.yaml data.runs
# contains FPC-{const,sine,ramp,ou,telS-A}).  m_train is therefore that
# model's own training population on this member, which is what
# CONVENTIONS 2 row 1 asks for.
MEMBERS = [
    ('FPC-const', 'nr_fpc_v4', 1.24840877940353),
    ('FPCape-const', 'nr_cape_v4', 2.6471),
    ('FPSub-sail_3900', 'nr_sub_v4', 3.9197),
    ('FPC-telS-A', 'nr_fpc_v4', 1.24840877940353),
    # OOD members (2026-08-11): each takes its FAMILY checkpoint, exactly
    # as FPC-telS-A takes nr_fpc_v4 -- m_train is that model's own
    # population on the member (CONVENTIONS 2 row 1).  D: cape_short from
    # its own preflight chi (metrics.D_FROM_CHI); sail_6000 = same body
    # as sail_3900.
    ('FPCape-const_short', 'nr_cape_v4', 2.6609876581600522),
    ('FPSub-sail_6000', 'nr_sub_v4', 3.9197387121417395),
]


def geometry(chi_obs, L):
    n = chi_obs.shape[-1]
    yy, xx = np.mgrid[0:chi_obs.shape[0], 0:n]
    ob = chi_obs > 0.5
    dxg = float(L) / n
    return (float(xx[ob].mean()) * dxg, float(yy[ob].mean()) * dxg,
            2.0 * np.sqrt(ob.sum() * dxg * dxg / np.pi))


def main():
    import torch
    from closure_forcing import ClosureForcing
    os.makedirs(OUT, exist_ok=True)
    for member, run, D_exp in MEMBERS:
        mdir = os.path.join(DATA, member)
        ppath = os.path.join(mdir, PRODUCT)
        if not os.path.exists(ppath):
            print('SKIP %-20s product absent' % member, flush=True)
            continue
        P = np.load(ppath, allow_pickle=True)
        co = np.asarray(P['chi_obs_bar'], float)[0]
        cs = np.asarray(P['chi_sponge_bar'], float)[0]
        rig = (co <= 0.5) & (cs <= 1e-2)
        xc, yc, D = geometry(co, L_DOM)
        assert abs(D - D_exp) < 1e-3, \
            '%s: D from chi_obs %.6f != ruled %.6f' % (member, D, D_exp)

        ck = os.path.join(CODE, 'runs_piff', run, 'best.pt')
        v = None
        why = ''
        if os.path.exists(ck):
            try:
                cf = ClosureForcing('nn_closure', mdir, ckpt_path=ck,
                                    device=torch.device('cpu'), chain='none',
                                    gp=False, to_physical=None,
                                    to_spectral=None)
                v = np.asarray(cf.valid_t.cpu().numpy(), bool)
                if v.ndim > 2:
                    v = v.reshape(-1, v.shape[-2], v.shape[-1])[0]
                assert v.shape == rig.shape, (v.shape, rig.shape)
                assert (v & ~rig).sum() == 0, 'm_train not a subset of m_rig'
            except Exception as e:                            # noqa: BLE001
                v, why = None, '%s: %s' % (type(e).__name__, e)
        else:
            why = 'checkpoint absent: ' + ck

        N = co.shape[-1]
        xd = (np.arange(N) * L_DOM / N - xc) / D
        yd = (np.arange(N) * L_DOM / N - yc) / D
        info = dict(member=member, ckpt=ck, D=D, D_expected=D_exp,
                    xc=xc, yc=yc, n_rig=int(rig.sum()))
        kw = dict(m_rig=rig, xD=xd, yD=yd)
        if v is None:
            info['m_train'] = None
            info['m_train_why_absent'] = why
        else:
            info.update(n_train=int(v.sum()),
                        difference=int(rig.sum() - v.sum()),
                        upstream_diff=int((rig & ~v)[:, xd < -1.5].sum()),
                        train_xD_min=float(xd[np.where(v.any(0))[0].min()]),
                        train_xD_max=float(xd[np.where(v.any(0))[0].max()]))
            kw['m_train'] = v
        np.savez_compressed(
            os.path.join(OUT, 'mask_populations_%s.npz' % member),
            info=json.dumps(info), **kw)
        print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
