"""
SWAG (SWA-Gaussian) collector for the Pi_FF CNN track (UQ replacement
METHOD 2, the budget fallback to the anchored ensemble; Sanaa program
2026-08-11). Maddox, Izmailov, Garipov, Vetrov & Wilson (NeurIPS 2019),
"A Simple Baseline for Bayesian Uncertainty in Deep Learning".

Collected over the last ~25% of epochs of ONE training run (train_cnn
--swag; one snapshot per epoch, the paper's cadence for cyclic/cosine lr):
    theta_SWA   running mean of the flattened parameter vector
    sq_mean     running second moment (diagonal)
    D           deviation buffer, last `rank` columns of (theta_i - mean_i)
                (deviation from the RUNNING mean at collection i -- the
                paper's low-rank recipe)

Sampler (Maddox et al. eq. 1, scale 1):
    theta = theta_SWA + (1/sqrt(2)) * Sigma_diag^{1/2} z1
                      + D z2 / sqrt(2 (K-1)),   z1~N(0,I_P), z2~N(0,I_K)

Precision: statistics in float64 on CPU (the running-moment cancellation
sq_mean - mean^2 is the classic catastrophic-cancellation site; f32 there
can go negative far beyond eps). Parameters are cast back to the model's
own dtype on load -- the model itself stays in the spatial track's f32.

Only PARAMETERS are collected/sampled. Buffers (sig_rms, zdot_sd,
lap_scale...) are frozen recorded constants and ride with the model
state_dict unchanged. The CNN has no BatchNorm (FiLMCNN = convs + SiLU +
FiLM), so no batch-statistics re-estimation pass is needed after sampling
-- stated because the SWAG paper requires one when BN exists.
"""

import math

import torch


class SwagCollector:
    def __init__(self, model, rank=20):
        self.rank = int(rank)
        if self.rank < 2:
            raise ValueError("swag: rank must be >= 2 (D-term needs K-1 > 0)")
        self.names = [k for k, _ in model.named_parameters()]
        self.numels = [int(p.numel()) for _, p in model.named_parameters()]
        self.n_collected = 0
        self.mean = None
        self.sq_mean = None
        self.devs = []                       # list of 1-D f64 cpu tensors

    # ---- collection ---------------------------------------------------- #
    def _flat(self, model):
        ns = [k for k, _ in model.named_parameters()]
        if ns != self.names:
            raise ValueError("swag: parameter name/order changed since init")
        return torch.cat([p.detach().reshape(-1).double().cpu()
                          for _, p in model.named_parameters()])

    @torch.no_grad()
    def collect(self, model):
        w = self._flat(model)
        self.n_collected += 1
        n = self.n_collected
        if self.mean is None:
            self.mean = w.clone()
            self.sq_mean = w * w
        else:
            self.mean += (w - self.mean) / n
            self.sq_mean += (w * w - self.sq_mean) / n
        self.devs.append(w - self.mean)      # deviation from RUNNING mean
        if len(self.devs) > self.rank:
            self.devs.pop(0)

    # ---- sampling ------------------------------------------------------ #
    @torch.no_grad()
    def sample(self, generator=None, scale=1.0):
        """One flat f64 weight draw. scale=1.0 is the paper's default."""
        if self.n_collected < 2:
            raise RuntimeError(
                f"swag: only {self.n_collected} collected epochs -- need >= 2")
        var = torch.clamp(self.sq_mean - self.mean ** 2, min=0.0)
        z1 = torch.randn(self.mean.numel(), generator=generator,
                         dtype=torch.float64)
        w = self.mean + (scale / math.sqrt(2.0)) * var.sqrt() * z1
        K = len(self.devs)
        if K > 1:
            D = torch.stack(self.devs, dim=1)            # (P, K)
            z2 = torch.randn(K, generator=generator, dtype=torch.float64)
            w = w + (scale / math.sqrt(2.0 * (K - 1))) * (D @ z2)
        return w

    @torch.no_grad()
    def load_into(self, model, flat):
        """Write a flat weight vector into the model's parameters (buffers
        untouched). Guarded by name/numel order recorded at init."""
        ns = [k for k, _ in model.named_parameters()]
        if ns != self.names:
            raise ValueError("swag: model parameter order != collector's")
        i = 0
        for (_, p), n in zip(model.named_parameters(), self.numels):
            p.data.copy_(flat[i:i + n].reshape(p.shape)
                         .to(p.dtype).to(p.device))
            i += n
        if i != flat.numel():
            raise ValueError(f"swag: consumed {i} of {flat.numel()} entries")

    def load_mean_into(self, model):
        self.load_into(model, self.mean)

    # ---- (de)serialization --------------------------------------------- #
    def state_dict(self):
        return {'rank': self.rank, 'names': list(self.names),
                'numels': list(self.numels),
                'n_collected': self.n_collected,
                'mean': self.mean, 'sq_mean': self.sq_mean,
                'devs': (torch.stack(self.devs, dim=1)
                         if self.devs else torch.zeros(0, 0)),
                'convention': ('Maddox et al. 2019; devs = theta_i - '
                               'running_mean_i, last `rank` columns; '
                               'sampler theta = mean + diag^{1/2} z1/sqrt(2)'
                               ' + D z2/sqrt(2(K-1))')}

    def load_state_dict(self, st):
        if list(st['names']) != self.names:
            raise ValueError("swag resume: parameter names differ from ckpt")
        self.rank = int(st['rank'])
        self.numels = [int(v) for v in st['numels']]
        self.n_collected = int(st['n_collected'])
        self.mean = st['mean']
        self.sq_mean = st['sq_mean']
        D = st['devs']
        self.devs = ([D[:, j].clone() for j in range(D.shape[1])]
                     if D.numel() else [])
