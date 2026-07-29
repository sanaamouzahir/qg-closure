# training/ — sub-agent brief
Temporal-closure (δR) pipeline. **v2 derivative-loss, MULTIGRID (S=7, dt-sweep) — CURRENT ACTIVE** (per root CLAUDE.md lineage: per-sample dx,dy rescale, per-shape dealias, order-clip, by-window splits).
Root CLAUDE.md is authoritative; local rules:
- FLAT module layout is load-bearing: scripts do sibling imports (concat_dataset,
  build_training_data_fixD_v2) plus the installed `qg` package. Run everything FROM
  this directory. Never introduce subpackages or relative-import refactors.
- float64 everywhere in data building and training. rel_l2 per-sample/per-channel loss.
- N̈ (Nddot) val rel-L2 = the rollout error floor. It is THE metric.
- TimeFD self.weight is inert by design (frozen-exact W_unit/dt^k path) — not a bug.
- Multigrid rules are load-bearing (root CLAUDE.md rule 6): per-sample dx,dy
  rescale (NEVER per-batch — equal shape does not imply equal dx), keep the
  anisotropy guard and the sampler's set_epoch call.
- Canonical model: model_deriv_closure.py (cheap_deriv, factored dx-independent).
  model.py / model_fixD.py are earlier baselines, kept deliberately.
