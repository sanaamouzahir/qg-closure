"""ml/nn2 — the correction network (NN2) training package: three record-generation variants on one feature/target/loss
contract (specs/NN2_TRAINING_VARIANTS.md).

  stepmap.py   the step's Picard map G_hat(u) = r_n(L(u)) + Phi_{L(u)}(u) and its exact fixed point u* (the training ground truth)
  features.py  input channels for design A (fixed map) and design B (quasi-Newton secant), scale, target, loss weights, q bands
  sample.py    variants 2/3: trajectory-independent records (sampled error fields) — no in-loop rounds
  inloop.py    variant 1: records from the scheme running with a net inside, under the global rule set (pass hook contract)
  train.py     training (epsilon-loss, per-resolution batching, early stopping on validation epsilon per q band)
  evaluate.py  epsilon by q band and family, A vs B comparison
Pure numpy (CPU): no torch / JAX path. Scheme side: rhem3 loads a kind-nn2 manifest (pass_net) and calls the recorder hook
(opts["nn2_recorder"]); both opt-in.
"""
