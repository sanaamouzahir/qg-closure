# E17 provenance

Laptop sha256 of the deployed E17 files (deploy_e17.sh re-checks every file on ORCD after transfer; any later redeploy is appended below).
```
c6b4d3594b307bf6c9f9812d6c01083b9aa82c46f6f263d68933078d885e6ccc *code/e17_gpu.py
e1451bdf2c3a296dc789944ea59b819faa7881fa45dbcfd9b6a6f47d7eafab85 *code/e17_tables.py
a2e3bb31eb54957f2e8c347e15af3a5f6b91969477f4c065b431dc3555f57a6f *code/e17_plots.py
f07dadb09c2ef086e8881b9ed20ce110ccb28f7b12b2f9643501e8e2432171d5 *code/e17_chain.slurm
63fddb3f1303dbb639cce6eaaefb5382d7c34190085c24f0f884d39666fe9580 *code/e17_smoke.slurm
c17857ebcb61ff4499de92176685dfa964f3f09787bce5399e9d006505ec6b56 *code/e17_final.slurm
5402bfd8d7a45b98477de449fae2e3293340d83a0e2aee46de59c4283d725887 *code/deploy_e17.sh
8539fb084bdf29f32e8fa3b3867f382ce8de68153c2ec78039975ca7ecf00df1 *code/test_chain_rules.sh
2a537cdbccb183503b81365920043182e73403bd8ecb0fc7bf6c39d908935b67 *spec/SPEC.md
```

## Imported read-only (sha256; laptop = ORCD install, checked 2026-10-08 18:45 on login007)
```
62dcf6af50116203fae5d8c639e491e7a3b1a34fffe2247875ed3727090e640e *E15_final_config_validation/code/e15_gpu.py
f7c4cfa1bf90ae958af1a909c8a9a164a6bcf2e688967703c87c617fb74f3d65 *E12_cheap_variant_decisive/code/e12_gpu.py
a4a8f4699635bd22468bc187c95419f62e5bc8cccf1a3922dd366a9ac5102671 *cost_step_count_run_stats/code/e2_wrapper.py
bfb9e0183bcd3c1511c4c0bfcea52e4628e6aa366ccea870e5369b429183662d *E10_step_reuse/code/e10_gpu.py
eef2943b4dcc7fa160b933270332d61e0b515a37625f92760f1005d90b78da55 *E10_step_reuse/code/e10_reuse.py
985eac55391b9662faf29350826af84cf981e689cee6de6ac12284fbd8f5cb73 *E10_step_reuse/code/e10_prec.py
386346e5b4d75b04d7e137549cbf0ccb5b933ac29c834c0aeea8c123b572950d *E8_implicit_slope_first_march/code/e6_state.py
8081fda1908d0ec43a942a38a64ec2957c50a806a1867152dee7c4679633e64e *E8_implicit_slope_first_march/code/e8_worker.py
b9bb831e4b3d2d615a26b246bf275e5a60288475a4b7392e79bc5962d0e3dc3f *E8_implicit_slope_first_march/code/e8_step.py
```

## Copied verbatim
- make_upwind5, register_upwind5 from E11_overnight_autonomy/code/trackS/e11s_gpu.py (sha256 ae8cc83e3208f82380dd8996edc9b30331a893e54f21ad5c749bd03d8d3686e0).
- make_counted from E11_overnight_autonomy/code/trackS/e11s2b_gpu.py (sha256 7d8b1b86a94a284b69d38e2d902ce874a1a7a42ca1c30c50a94bab54c077bfbb); its body = e2_wrapper.E2Residual.f (819edcd stage sequence) + the counter output.
- cond / dt_ac of the split: from E15 e15_gpu.split_tools (E8 run_SPLIT blocks).

## JAX-Fluids on ORCD
- ~/Stable_implicit_ML_augmented_time_integration_scheme/JAXFLUIDS, commit 819edcd (2026-08-28). File sha256 of the wrapped modules: see the deploy entry below.

## Deploy 2026-10-08 ~19:40 EDT
- deploy_e17.sh: 10 files, sha256 equal both sides (laptop list above). test_chain_rules.sh on ORCD: TEST PASS.
- ORCD JAX-Fluids file sha256 (the modules E17 wraps or reads counters from):
```
a34ef5d8724a5c018b0abe44d92b5c1440f61f2a232010cc3c5f9feba32ff261  jaxfluids/stencils/reconstruction/shock_capturing/weno5_base.py
c5fc3df32cd172f592a1428bd66ac81dbe303944dc602e636f2df7acd69198f8  jaxfluids/stencils/reconstruction/shock_capturing/weno/weno5_z.py
185097b42f3f724bd1a0d60b343c1b12bd536d5f60f290bdd2caa1ee9f6fe1dd  jaxfluids/solvers/space_solver.py
b5b94166af1666f32e6a902fc4977481f5e8cb0e525736813a12beea01f33eb0  jaxfluids/data_types/information.py
66cb09990a4549013fee56c58178cf53790b6ccd8794268284c38a64153c284a  jaxfluids/solvers/positivity/limiter_flux.py
9d1b08623262c09c96fdc04370405aa0bb20fa84cc14cb0e9ef1809d7699e7ad  jaxfluids/solvers/positivity/limiter_interpolation.py
6242c1dc5c9056873a6c4109cd6396fbec63a1a4b26ad504a6f2d1148b95da4e  jaxfluids/stencils/__init__.py
```
- Imported E15/E12/E10/E8/e2_wrapper sha256 on ORCD equal to the list above (checked in the same batch).
- Jobs: smoke 25333623; chain 25333624 (afterok smoke + SMOKE_PASS marker), both --nice=300.
