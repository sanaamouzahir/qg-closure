# E12 provenance (UNCOMMITTED; laptop git HEAD 8e1cbba97d588e8ec5a6155ffd5a1108a662b62b)

Created 2026-10-07 by the E12 coordinator. E8 and E10 code is imported READ-ONLY. The ORCD copies of every E8/E10 file
listed below were sha-compared with the laptop copies at the probe of 2026-10-07 15:25 EDT: all equal. Each job log
prints the ORCD sha256 of the same files at job start; each result JSON carries code_sha256 of every file it imported.

## Step-C configuration source (E10)
- results/rerun_best2/CONFIG.json (ORCD, decided 2026-10-07T15:50Z): per_case TGVr = B2 = "V1"; prec "l6c";
  tau_in TGVr = B2 = 0.003; product_mode null.
- e10_reuse.py (StepR, GCRO item 1), e10_prec.py (install l6c), e10_lev6.py (make_mheat, arm 6c), e10_gpu.py
  (_jax_imports, VARIANTS["V1"] = items (1,)).

## E12 files (laptop sha256; deployed LF-only)
```
2a5db6a2b33789e0711e44d0316d941325306a8560e4979acceee4ddedfcab5e *code/e12_gpu.py
16098d0cb1e9c597da345a73ba823777d64db4cd8d937925e986fd6499277747 *code/e12_chain.slurm
305338b607e06ceeba664839987ea27e6767898fc66007f5da3f45325458f852 *code/e12_smoke.slurm
79a9b6af34d12e2e56103b4d7b52bcd235d6a2b45146a3f4b253fb4048547c55 *code/deploy_e12.sh
0a7451026f7a48d37ff9556c41486ca8917c689e2f633124abc63cdb63027ec7 *spec/SPEC.md
```

## Imported read-only (laptop sha256 = ORCD sha256 at the probe)
```
eef2943b4dcc7fa160b933270332d61e0b515a37625f92760f1005d90b78da55 *E10_step_reuse/code/e10_reuse.py
985eac55391b9662faf29350826af84cf981e689cee6de6ac12284fbd8f5cb73 *E10_step_reuse/code/e10_prec.py
dbd3d05d4f665ead41700ec9d394843f47e51c9e94dda98842b5d2351034c73e *E10_step_reuse/code/e10_lev6.py
bfb9e0183bcd3c1511c4c0bfcea52e4628e6aa366ccea870e5369b429183662d *E10_step_reuse/code/e10_gpu.py
a8e2cd1b119061d96c8e3a87e38d672bd2c2f989bb77a0f9f9a126778b86ef7b *E10_step_reuse/code/e10_ab.py
620616affbc49893f5b7be729437c4e6d05999068f999752e4ce58dcc8dab1f9 *E10_step_reuse/code/e10_rerun2.py
a513d784f4784c60f644c7680c5acc04d44e0ddbd4d0db8fb612dd2e0208eb0e *E10_step_reuse/code/e10_confirm.py
12055aac1f0c1ab643dd7360765a1641bd5278a88f0468ce91a78fee508e242f *E8_implicit_slope_first_march/code/e6_core.py
a9f20ad93ca3050c276af2c66fbc7df62546a661a91322c18e1ba0c9391cbfc9 *E8_implicit_slope_first_march/code/e6_m7.py
386346e5b4d75b04d7e137549cbf0ccb5b933ac29c834c0aeea8c123b572950d *E8_implicit_slope_first_march/code/e6_state.py
da5c2d393389a9f38f6076c5119a022a923068b8aa06e53ef2e354925fcc87c6 *E8_implicit_slope_first_march/code/e6_weights.py
37821775f635db602595d7aad2bd76a32ce47be850d1c19dacaeacd04d42ff7f *E8_implicit_slope_first_march/code/e8_compare.py
6c80965760dd6b0ddaeea3098d13a838637a7890b5a79e5e44bb1a4d67c9ea4c *E8_implicit_slope_first_march/code/e8_driver.py
5e4517fb92055df6cca07269e3a04c7973fd592760882f3bc41efa2abc760da2 *E8_implicit_slope_first_march/code/e8_formulas.py
23913cdb043ed8264db20ac71d0fc351f76c33ce815b555375b6b1110c16cdae *E8_implicit_slope_first_march/code/e8_gate.py
02ce026a41c41edce62dbc38c4913865f2981603f390aed436ba0aaf5ff7dd58 *E8_implicit_slope_first_march/code/e8_localcheck.py
8a55923035670452378dd893925ec9b60d90f9a1f1f4b26291e697164e988af8 *E8_implicit_slope_first_march/code/e8_paths.py
1e4e55a3c3c829dbaaaabcbf5faf826a8a9775469380444e97329fc9a25d38fe *E8_implicit_slope_first_march/code/e8_report.py
2c0c5678c4b1bd21b7dcf84242f045c4d3c23ad885334e2e1f4537960076385c *E8_implicit_slope_first_march/code/e8_scheme.py
b9bb831e4b3d2d615a26b246bf275e5a60288475a4b7392e79bc5962d0e3dc3f *E8_implicit_slope_first_march/code/e8_step.py
f5d7a35c5bf7520f8740271c1970496612f3fdf01f542010bb6ffff7a0e4b3fa *E8_implicit_slope_first_march/code/e8_weights.py
8081fda1908d0ec43a942a38a64ec2957c50a806a1867152dee7c4679633e64e *E8_implicit_slope_first_march/code/e8_worker.py
631524c3a7179194a2cfe7242e4c47baab632e0d1d08d300cd95ef81d0d32734 *E8_implicit_slope_first_march/code/e6_weights.json
90f79a75c97a45e982d2e022afc98ff686b7426c084fed05d081db2f61be78dc *E8_implicit_slope_first_march/code/e7b_joint_weights.json
```

## v2 (user rulings of 2026-10-07 ~15:45 EDT laptop clock): E12 files after the rewrite (laptop sha256; deployed LF-only)
```
1eb9776f683633913dd84a6c763bfda137749ca80c3f1f829b9bc64c1f0d31c1 *code/e12_gpu.py
d9f4bb587f41747a22acb72aee7a75705966ccbf75c712fef232eb20a074be41 *code/e12_chain.slurm
8614d83548406b8263c9394b0773f234eeec73bc09d9639d1c12136482d0add4 *code/e12_smoke.slurm
79a9b6af34d12e2e56103b4d7b52bcd235d6a2b45146a3f4b253fb4048547c55 *code/deploy_e12.sh
723c6e8f0aff6b584102b3a112f9768e0dcb2d3059c6f5c2fb30263a2c1b49bb *code/e12_tables.py
772e19f3f2a8c0fc843603b9ab0d149cadf5cf4ac816447744bb108e750d137a *code/e12_plots.py
17b000d88e3b6039a480e5bc0caeb396344e92ef4b86e51373331ee06b860973 *spec/SPEC.md
```
v1 files (smoke 25189169 only) are kept in the scratchpad (e12_gpu_v1.py); their sha256 are listed above.

## v2 FINAL (not yet deployed: the socket went stale; supersedes the v2 block above)
```
7e93fd11c0bf2b1e141f2f5e51cdb5b57568cb356b64a3a75f7a452d9d02e7c0 *code/e12_gpu.py
d9f4bb587f41747a22acb72aee7a75705966ccbf75c712fef232eb20a074be41 *code/e12_chain.slurm
8614d83548406b8263c9394b0773f234eeec73bc09d9639d1c12136482d0add4 *code/e12_smoke.slurm
79a9b6af34d12e2e56103b4d7b52bcd235d6a2b45146a3f4b253fb4048547c55 *code/deploy_e12.sh
848326f8d2af8943661a7fd560f0625bbb5a2b0be969ded7dcd6d565495b64a2 *code/e12_tables.py
772e19f3f2a8c0fc843603b9ab0d149cadf5cf4ac816447744bb108e750d137a *code/e12_plots.py
c5d8fac8b7310ad151b9b66a20c4a1e5d070eadbc4c4ef40fa83507d8327427b *code/submit_v2.sh
17b000d88e3b6039a480e5bc0caeb396344e92ef4b86e51373331ee06b860973 *spec/SPEC.md
```

## v2.1 (repaired-S2 heater arm added, ~18:50 EDT; deployed while the weak-heater chain ran: entries recorded before this carry the v2 e12_gpu.py sha 7e93fd11...)
```
2a235136c7a95166abc941dbcfc5c89289026dc2a1e7e981dd5ab17f7a6d6b71 *code/e12_gpu.py
d9f4bb587f41747a22acb72aee7a75705966ccbf75c712fef232eb20a074be41 *code/e12_chain.slurm
8614d83548406b8263c9394b0773f234eeec73bc09d9639d1c12136482d0add4 *code/e12_smoke.slurm
47d1478167779f7224e814c7c0ab7d62c971d7f039579850e84942774400eee6 *code/e12_smoke3.slurm
842cbb9cfcae5d809e732dd9d880832906198b794687da073f54b75c4bf0a148 *code/deploy_e12.sh
07367c66e4d83847f5a92e9bf5e74aec1dc65c0a25a6aae132af1ba421300306 *code/e12_tables.py
772e19f3f2a8c0fc843603b9ab0d149cadf5cf4ac816447744bb108e750d137a *code/e12_plots.py
c5d8fac8b7310ad151b9b66a20c4a1e5d070eadbc4c4ef40fa83507d8327427b *code/submit_v2.sh
87cd1cb731895af1e12bd0ae2dd3abd400f6769c56461294a40ad23ed5b80e73 *spec/SPEC.md
```

## v2.2 (measured costs, ~19:10 EDT)
```
480c5ff96b516d2ca3762bc7743589431edb0c86008911e99b38eb96aad20df0 *code/e12_gpu.py
d9f4bb587f41747a22acb72aee7a75705966ccbf75c712fef232eb20a074be41 *code/e12_chain.slurm
47d1478167779f7224e814c7c0ab7d62c971d7f039579850e84942774400eee6 *code/e12_smoke3.slurm
c11db267abd734e1bfd393f35ee5da90f7dc950467b3fbe3a82c66676fe1fd64 *code/e12_tables.py
9f19993e7a0573f53ea3db30a106fe19b204232b8b28033e2c692584fdf48c93 *code/e12_plots.py
842cbb9cfcae5d809e732dd9d880832906198b794687da073f54b75c4bf0a148 *code/deploy_e12.sh
6c7bbee9b7e947954500e97ab46889d8a376aca50f6c1e1cd750bcccd22937b8 *spec/SPEC.md
```

## v2.3 (laptop-free completion: chain same-name guard, smoke3 warning, tables/plots rebuilt by every chain end; ~19:40 EDT)
```
f7c4cfa1bf90ae958af1a909c8a9a164a6bcf2e688967703c87c617fb74f3d65 *code/e12_gpu.py
81d44d7a46afc0da19caec91c2c7adf9f8841e615cc52ceb502a83fcb49ccaf3 *code/e12_chain.slurm
d33a02f234b68b16448a299ebf7ca57dcf92e8930b8ea63b1aba53d0995107c6 *code/e12_tables.py
9f19993e7a0573f53ea3db30a106fe19b204232b8b28033e2c692584fdf48c93 *code/e12_plots.py
```
