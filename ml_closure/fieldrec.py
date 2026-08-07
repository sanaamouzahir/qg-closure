"""fieldrec.py -- THE fixed-step-cadence coarse field recorder.

ONE implementation, shared by nr_ref_run.py (no-closure / Smagorinsky
reference arms) and nr_nn_run.py (NN arm), so every coarse run on this rig
writes the SAME fields.npz schema and any later plot or comparison reads
one format (L004/L009: one definition, imported, never re-implemented).

Schema written to <out>/fields.npz:
    omega, u, v, psi        (n_dump, N, N) float32  -- COARSE state fields.
                            u, v, psi are ROTATIONAL (derived from psi via
                            puv); total streamwise velocity is u + U_inf.
    Pi                      (n_dump, N, N) float32, ONLY when the arm
                            injects a closure (has_Pi True).
    t, step, U_inf          (n_dump,)  time, solver step index, inlet speed
    Z_valid, E_valid        (n_dump,)  valid-mask mean(omega^2) and
                            mean(u^2+v^2) -- the L001 population is the rig
                            valid mask, stated here and stored alongside.
    valid, chi_obs, chi_sponge   (N, N) the masks themselves
    save_every, dt, N, L, arm, has_Pi, C_s, velocity_convention

Writes are ATOMIC (temp file ending in .npz -- np.savez appends '.npz' to
anything that does not -- then os.replace), so a killed or NaN-aborted run
still leaves a readable file with every dump taken so far.
"""
import os

import numpy as np


class FieldRecorder:
    KEYS = ('omega', 'u', 'v', 'psi')

    def __init__(self, out, N, n_dump, save_every, dt, L, valid,
                 chi_obs, chi_sponge, arm, has_Pi=False, C_s=None):
        self.out = out
        self.N = int(N)
        self.n_dump = int(n_dump)
        self.keys = list(self.KEYS) + (['Pi'] if has_Pi else [])
        self.F = {k: np.zeros((self.n_dump, N, N), np.float32)
                  for k in self.keys}
        self.t = np.zeros(self.n_dump)
        self.step = np.zeros(self.n_dump, np.int64)
        self.U = np.zeros(self.n_dump)
        self.Zv = np.zeros(self.n_dump)
        self.Ev = np.zeros(self.n_dump)
        self.n = 0
        self.static = dict(
            valid=valid, chi_obs=chi_obs, chi_sponge=chi_sponge,
            save_every=save_every, dt=dt, N=N, L=L, arm=arm,
            has_Pi=bool(has_Pi),
            C_s=(np.nan if C_s is None else float(C_s)),
            velocity_convention=('u, v, psi ROTATIONAL (puv from psi); '
                                 'total streamwise u = u + U_inf'),
            population=('Z_valid/E_valid on the rig valid mask '
                        '(chi_obs_bar<=0.5 & chi_sponge_bar<=1e-2)'))

    def due(self, it, save_every):
        return it % save_every == 0 and self.n < self.n_dump

    def dump(self, it, t, qh, derivative, to_physical, puv, valid_t,
             U_inf, pi_phys=None):
        """Record one frame. Caller owns nothing: the index is internal but
        never read before it is written (preflight-safe: no nonlocal)."""
        i = self.n
        if i >= self.n_dump:
            return
        ph_, uh_, vh_ = puv(qh, derivative)
        om_ = to_physical(qh)[0]
        u_ = to_physical(uh_)[0]
        v_ = to_physical(vh_)[0]
        self.F['omega'][i] = om_.cpu().numpy().astype(np.float32)
        self.F['u'][i] = u_.cpu().numpy().astype(np.float32)
        self.F['v'][i] = v_.cpu().numpy().astype(np.float32)
        self.F['psi'][i] = to_physical(ph_)[0].cpu().numpy().astype(np.float32)
        if 'Pi' in self.F:
            assert pi_phys is not None, 'has_Pi arm dumped without a Pi'
            self.F['Pi'][i] = pi_phys.cpu().numpy().astype(np.float32)
        self.t[i] = t
        self.step[i] = it
        self.U[i] = U_inf
        self.Zv[i] = float(om_[valid_t].pow(2).mean())
        self.Ev[i] = float((u_[valid_t].pow(2) + v_[valid_t].pow(2)).mean())
        self.n = i + 1

    def write(self):
        n = self.n
        tmp = self.out / '_fields_partial.npz'
        np.savez(tmp, t=self.t[:n], step=self.step[:n], U_inf=self.U[:n],
                 Z_valid=self.Zv[:n], E_valid=self.Ev[:n],
                 **self.static,
                 **{k: v[:n] for k, v in self.F.items()})
        os.replace(tmp, self.out / 'fields.npz')
        return n
