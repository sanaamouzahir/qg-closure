"""Export the TRAINING population mask for FPC-const.

CONVENTIONS section 2 names two populations and they are not
interchangeable:

    m_rig   = chi_obs <= 0.5 & chi_sponge <= 1e-2     (the rollout rig's)
    m_train = dataset_piff.RunData.valid              (the model's)

m_train is a strict subset. Model-vs-truth quantities belong on m_train;
arm-state quantities may use m_rig but must NAME it. This probe takes
m_train from the production loader rather than re-deriving it (L011: a
re-implementation would test the re-implementation), and writes it beside
the reduced case files so every figure can state both counts.
"""
import json
import os
import sys

import numpy as np

CODE = '/home/sanaamz/qg-closure/ml_closure'
OUT = '/home/sanaamz/pull_final7'
MEMBER = '/home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/FPC-const'
sys.path.insert(0, CODE)


def main():
    # Built through ClosureForcing, the same object the NN rollout arm
    # used, so the mask exported here IS the mask the model was scored on
    # (L011: import the production mask, never re-derive it). This is the
    # borrow that nr_perfect_run's 'sgsonly_chain' mode does for the same
    # reason.
    import torch
    from closure_forcing import ClosureForcing
    cf = ClosureForcing('nn_closure', MEMBER,
                        ckpt_path='/home/sanaamz/qg-closure/ml_closure/'
                                  'runs_piff/nr_fpc_v4/best.pt',
                        device=torch.device('cpu'), chain='none', gp=False,
                        to_physical=None, to_spectral=None)
    v = np.asarray(cf.valid_t.cpu().numpy(), bool)
    if v.ndim > 2:
        v = v.reshape(-1, v.shape[-2], v.shape[-1])[0]
    prod = np.load(os.path.join(MEMBER, 'DNS_LES_s8_specg_jac32_dl15.npz'),
                   allow_pickle=True)
    rig = ((np.asarray(prod['chi_obs_bar'], float)[0] <= 0.5)
           & (np.asarray(prod['chi_sponge_bar'], float)[0] <= 1e-2))
    assert v.shape == rig.shape, (v.shape, rig.shape)
    assert (v & ~rig).sum() == 0, 'm_train is not a subset of m_rig'

    N, Ldom, xc, D = 256, 25.132741228718345, 12.550136990903122, 1.24840877940353
    xd = (np.arange(N) * Ldom / N - xc) / D
    cols = np.where(v.any(axis=0))[0]
    info = dict(n_train=int(v.sum()), n_rig=int(rig.sum()),
                difference=int(rig.sum() - v.sum()),
                upstream_diff=int((rig & ~v)[:, xd < -1.5].sum()),
                train_xD_min=float(xd[cols.min()]),
                train_xD_max=float(xd[cols.max()]))
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'mask_populations.npz'),
                        m_train=v, m_rig=rig, xD=xd, info=json.dumps(info))
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
