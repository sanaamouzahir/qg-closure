"""nr_force_acc.py -- dense-cadence Brinkman body-integral accumulator for
the COARSE reference/closure arms (nr_ref_run.py).

WHY THIS EXISTS.  Until now a coarse arm's force could only be reconstructed
post hoc from its stored FIELD dumps, so the force cadence was pinned to the
field cadence (`--save-every`, 5000 steps = 1.25 t.u. on FPC-const).  That is
2.38 samples per shedding period -- an aliased C_D, not a coarse one.  Making
the fields denser is the wrong lever: the force needs TWO SCALARS per sample
and the fields cost 1.25 MB each, so a 40-samples-per-period force record via
field dumps is ~40x the storage and ~40x the host transfer for no extra
information.  The lockstep rig already carries a per-step force accumulator
(its `forces.csv`); the coarse driver simply lacked one.  This is it.

WHAT IS ACCUMULATED, and it is the SAME definition as every other leg (L009):

    I_u(t) = SUM chi_obs_bar * (u_rot + U_inf) * dA
    I_v(t) = SUM chi_obs_bar *  v_rot         * dA

`chi_obs_bar` is the arm's OWN coarse obstacle weight -- the very field its
own Brinkman penalisation acts against -- and `dA` is the arm's own cell
area.  `u_rot`, `v_rot` are ROTATIONAL (puv from psi), exactly the
`fieldrec.FieldRecorder` convention, so the total streamwise velocity is
`u_rot + U_inf` and that conversion is done HERE rather than left to a
reader.  A reduction over the frame, twice, on the GPU: no FFT, no host
transfer of a field, nothing added to the RHS.

RULING (Sanaa, 2026-08-10): EACH ARM USES ITS OWN BRINKMAN.  The coarse arm's
body integral against the coarse chi with the coarse eta IS that arm's drag,
for that arm's discretisation.  It is never to be ratioed against the
FILTERED TRUTH's body integral -- filtering across a penalised body is the
comparison she has already ruled out.  Reference legs are the DNS (fine grid,
fine chi, fine eta) and the coarse Hou-Li arm.

eta IS RECORDED AT SOURCE, NOT RE-DERIVED (L002/L011).  The force is
`F = I/eta + dI/dt` and eta = penalty*dt of the run that PRODUCED the
integral.  `nr_common.CoarseRollout` may rescale `qg.pde.penalty` by
`dt_divisor` while dividing dt (the physical rate 1/(penalty*dt) is what is
held fixed), so a reader who multiplies the MEMBER config's penalty by the
arm's dt gets the wrong eta whenever dt_divisor != 1.  The accumulator writes
the effective penalty, the effective dt and their product into the CSV header
so no consumer ever has to reconstruct it.

BIT-IDENTITY.  The accumulator is OFF unless `--force-every N` is passed with
N >= 1.  It reads the state and writes a file; it never touches `qh`, the
source, or the step count, so an arm run with it ON follows the same
trajectory as one run with it OFF.  That is asserted downstream by comparing
a dense re-run against its original on the field-dump steps they share.
"""
import csv
import json

import numpy as np
import torch


class ForceAccumulator:
    """Dense-cadence coarse Brinkman body integral, written to forces.csv."""

    COLUMNS = ('step', 't', 'U_inf', 'I_u', 'I_v')

    def __init__(self, out, chi_obs, dA, eta, penalty, dt, every,
                 flush_every=500):
        self.path = out / 'forces.csv'
        self.every = int(every)
        assert self.every >= 1
        self.dA = float(dA)
        self.eta = float(eta)
        self.n = 0
        self._since_flush = 0
        self.meta = dict(
            definition=('I_u = SUM chi_obs_bar*(u_rot+U_inf)*dA, '
                        'I_v = SUM chi_obs_bar*v_rot*dA; '
                        'F = I/eta + dI/dt; C = 2F/(rho U(t)^2 D), rho = 1'),
            chi='the arm OWN coarse chi_obs_bar (its own Brinkman weight)',
            eta=self.eta, penalty_effective=float(penalty),
            dt_effective=float(dt), dA=self.dA,
            force_every_steps=self.every,
            velocity_convention=('u,v ROTATIONAL (puv from psi); total '
                                 'streamwise u = u_rot + U_inf, applied here'),
            population=('full frame with the chi_obs_bar weight -- a body '
                        'integral has no other population; the rig valid '
                        'mask EXCLUDES the body by construction'),
            code='ml_closure/nr_force_acc.py')
        self._fh = open(self.path, 'w', newline='')
        self._fh.write('# ' + json.dumps(self.meta) + '\n')
        self._w = csv.writer(self._fh)
        self._w.writerow(self.COLUMNS)
        # chi lives on the device once; the reduction never leaves the GPU
        self.chi = (chi_obs if torch.is_tensor(chi_obs)
                    else torch.from_numpy(np.asarray(chi_obs, np.float64)))

    def to(self, device):
        self.chi = self.chi.to(device)
        return self

    def due(self, it):
        return it % self.every == 0

    def sample(self, it, t, qh, derivative, to_physical, puv, U_inf):
        """One dense sample. Reads the state; never modifies it."""
        _ph, uh, vh = puv(qh, derivative)
        u = to_physical(uh)[0] + float(U_inf)
        v = to_physical(vh)[0]
        Iu = float((self.chi * u).sum()) * self.dA
        Iv = float((self.chi * v).sum()) * self.dA
        self._w.writerow([int(it), float(t), float(U_inf), Iu, Iv])
        self.n += 1
        self._since_flush += 1
        if self._since_flush >= 500:
            self._fh.flush()
            self._since_flush = 0

    def close(self):
        self._fh.flush()
        self._fh.close()


def read_forces_csv(path):
    """Read a forces.csv written by ForceAccumulator: (meta, dict of arrays).

    The meta line carries eta -- consumers MUST use it rather than rebuild
    penalty*dt from a config (the dt_divisor rescale would make that wrong).
    """
    with open(path) as fh:
        first = fh.readline()
        assert first.startswith('# '), f'{path}: no accumulator meta header'
        meta = json.loads(first[2:])
        rows = list(csv.DictReader(fh))
    cols = {k: np.array([float(r[k]) for r in rows], np.float64)
            for k in ForceAccumulator.COLUMNS}
    return meta, cols
