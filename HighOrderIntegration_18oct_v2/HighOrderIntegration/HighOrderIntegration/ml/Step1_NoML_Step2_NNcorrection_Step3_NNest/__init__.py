"""Step1_NoML_Step2_NNcorrection_Step3_NNest — the ML generation of 21 Oct 2026: rHEM3 with the rational predictor (step 1, no net),
the correction net N_2 inside the pass loop (step 2) and the estimator net N_3 (step 3). Four modules, one job each:
  data.py       one generating run writes every artefact (pass records, step records, pass trace, metadata); base or net-in-the-loop
  features.py   the inputs of N_2 (A-N.2) and N_3 (E-9), used identically in training and in the scheme
  models.py     the nets (PyTorch), build / save / load, run-time `infer`
  train.py      training of N_2 (with/without the in-loop records, rate-weighted loss) and N_3; band table in the manifest
  evaluate.py   ladders and adaptive runs of the arms against rHEM3-base; equal-error, pass-limited, stability and adaptive tables; figures
The scheme (integrators/sanaa/rhem3.py) imports features and models from here when the model's manifest names this framework."""
VERSION = 'v3.0 (2026-10-21)'
