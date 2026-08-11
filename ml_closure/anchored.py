"""
Anchored (randomized-prior) ensemble regularizer for the Pi_FF CNN track
(UQ replacement METHOD 1, Sanaa program 2026-08-11; replaces the residual-GP
epistemic head ruled an empirical null in docs/UQ_PLAN_OOD_2026-08-10.md --
its signal routed through frozen member-invariant CNN features).

References: Pearce, Leibfried & Brintrup (2020, AISTATS) "Uncertainty in
neural networks: approximately Bayesian ensembling"; Osband, Aslanides &
Cassirer (2018) randomized prior functions.

Contract (one ensemble member k):
    L_total = L_data + strength/(2 N) * sum_l ||theta_l - theta0_{k,l}||^2 / sigma_{p,l}^2

* theta0_k is the member's OWN fresh random init (a different torch seed per
  k), captured at construction and saved in every checkpoint -- the anchor is
  part of the model artifact, never recomputed from a seed at load.
* sigma_{p,l}^2 is the PER-TENSOR init variance. Prior variance == init
  variance is what makes the ensemble approximately sample the posterior
  (Pearce et al. Sec. 3): each member is a MAP estimate under an independent
  N(theta0_k, Sigma_p) prior draw.
* 1/N (N = total valid TRAIN pixels, count_masked_pixels -- the ELBO
  num_data contract of this track): the MAP objective is a SUM over data
  points; train_cnn's L_data is a per-pixel MEAN in standardized units
  (sigma_n^2 = 1 by construction of the sigma_loc standardization), so the
  prior term is divided by the same N to sit on the per-datum scale. This is
  the mean-loss form of Pearce et al. eq. (9), stated here because the
  program spec wrote the sum form.
* strength (default 1.0) is an explicit knob so the prior weight is on the
  record, not buried in a constant.
* Adam weight_decay MUST be 0 under anchoring: L2-to-zero is exactly the
  regularizer this one replaces (L2-to-anchor); train_cnn enforces it.

Prior-variance rule (deterministic, no sampling noise):
  every parameter of this model belongs to an nn.Conv2d or nn.Linear, whose
  PyTorch default init (kaiming_uniform_(a=sqrt(5)) weights, uniform bias)
  has variance 1/(3 fan_in) for BOTH weight and bias -- verified analytically:
  bound = gain*sqrt(3/fan_in), gain = sqrt(2/(1+5)) => bound = 1/sqrt(fan_in),
  var = bound^2/3. The analytic value is used for every tensor.
  DOCUMENTED DEVIATION: model_piff.FiLMCNN zero-inits film_mlp[-1]
  (function-preserving FiLM start), so its true init variance is 0 -- a delta
  prior would freeze FiLM at identity forever. Those tensors get the SAME
  analytic default-init variance as prior. Verified against the live model:
  every non-zero-init tensor's empirical init variance matches the analytic
  value within sampling scatter (see validate() below, run in the smoke test).
"""

import torch
import torch.nn as nn


def _fan_in_table(model):
    """name -> fan_in for every Conv2d/Linear parameter (weight AND bias)."""
    fan = {}
    for mname, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            f_in = mod.weight[0].numel()      # in_ch*kh*kw / in_features
            prefix = (mname + '.') if mname else ''
            fan[prefix + 'weight'] = f_in
            if mod.bias is not None:
                fan[prefix + 'bias'] = f_in
    return fan


def init_prior_variances(model):
    """Per-parameter prior variance = default-init variance 1/(3 fan_in).
    Refuses parameters that are not Conv2d/Linear tensors -- a new layer
    type must state its own prior, never inherit one silently."""
    fan = _fan_in_table(model)
    out = {}
    for name, p in model.named_parameters():
        if name not in fan:
            raise ValueError(
                f"anchored: parameter {name!r} is not a Conv2d/Linear "
                f"weight/bias -- add its init-variance rule explicitly")
        out[name] = 1.0 / (3.0 * fan[name])
    return out


def validate_prior(model, tol_ratio=3.0):
    """Empirical-vs-analytic check on the live init (L008: two independent
    sides -- the analytic formula vs the tensors torch actually drew).
    Returns a report dict; raises if a non-zero-init tensor with >=100
    elements is off by more than tol_ratio (a custom init the rule missed)."""
    var = init_prior_variances(model)
    rep = {}
    for name, p in model.named_parameters():
        emp = float(p.detach().float().var(correction=0).item())
        rep[name] = {'analytic': var[name], 'empirical': emp,
                     'zero_init': bool(emp == 0.0)}
        if p.numel() >= 100 and emp > 0.0:
            r = emp / var[name]
            if not (1.0 / tol_ratio <= r <= tol_ratio):
                raise ValueError(
                    f"anchored: {name} empirical init var {emp:.3e} is "
                    f"{r:.2f}x the analytic default-init value "
                    f"{var[name]:.3e} -- custom init not covered by the "
                    f"prior rule")
    return rep


class AnchorPenalty:
    """Captures theta0 = the CURRENT parameters (call right after fresh
    init, before any training step) and evaluates the anchored term."""

    def __init__(self, model, n_data, strength=1.0, state=None):
        self.n = int(n_data)
        if self.n <= 0:
            raise ValueError(f"anchored: n_data={n_data} must be positive")
        if state is None:
            self.strength = float(strength)
            self.var = init_prior_variances(model)
            self.theta0 = {k: p.detach().clone()
                           for k, p in model.named_parameters()}
        else:
            # resume path: the ckpt's anchor is authoritative (the anchor is
            # part of the artifact; never re-derive it from a seed)
            self.strength = float(state['strength'])
            self.var = {k: float(v) for k, v in state['prior_var'].items()}
            dev = next(model.parameters()).device
            self.theta0 = {k: v.to(dev) for k, v in state['theta0'].items()}
        names = {k for k, _ in model.named_parameters()}
        if set(self.theta0) != names:
            raise ValueError(
                f"anchored: anchor/param name mismatch "
                f"(missing {names - set(self.theta0)}, "
                f"extra {set(self.theta0) - names})")

    def term(self, model):
        """strength/(2N) * sum_l ||theta_l - theta0_l||^2 / var_l  (scalar
        tensor on the model device, grads flow to the parameters only)."""
        t = None
        for k, p in model.named_parameters():
            c = ((p - self.theta0[k]) ** 2).sum() / (2.0 * self.var[k])
            t = c if t is None else t + c
        return t * (self.strength / self.n)

    def state(self):
        return {'theta0': {k: v.detach().cpu() for k, v in self.theta0.items()},
                'prior_var': dict(self.var),
                'strength': self.strength, 'n_data': self.n,
                'form': ('L_data + strength/(2N) * '
                         'sum_l ||theta_l - theta0_l||^2 / sigma_pl^2; '
                         'sigma_pl^2 = 1/(3 fan_in) default-init variance '
                         '(zero-init FiLM output tensors deliberately use '
                         'the same value -- see anchored.py docstring)')}
