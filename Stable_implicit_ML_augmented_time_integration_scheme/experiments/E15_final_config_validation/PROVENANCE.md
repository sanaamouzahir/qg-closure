# E15 provenance (UNCOMMITTED; laptop git HEAD 8e1cbba97d588e8ec5a6155ffd5a1108a662b62b)

Written 2026-10-08 16:57 EDT by the E15 coordinator. E8/E10/E12/E14/E9-partH code is imported READ-ONLY. ORCD sha256 of
the imported files was compared with the laptop at the 16:5x EDT check (all compared files equal); every chain log prints
them again; every result JSON carries code_sha256 of every file it imported.

## E15 files (laptop sha256; deployed LF-only, sha-checked)
```
62dcf6af50116203fae5d8c639e491e7a3b1a34fffe2247875ed3727090e640e *code/e15_gpu.py
2e79ff676777d2b04a56829a93bf48ad464412c75135599459f9edbc5e2a039c *code/e15_tables.py
ac93492f69cf152cc3beb794fb38b8058b544e7575522d80fbe843ca3a38f5fa *code/e15_plots.py
3ed6c0e61e9fbfc58955988ac13470f204109249ebd85db23cb6f8983d3efaca *code/e15_chain.slurm
c1b940426a0650414c2360fc27af659995b317de987bfe39cedf5c40923d9bc9 *code/e15_smoke.slurm
a4c41d4ee3d189f9d2ce675f81b9282670cd7e6f1d2477f149dd5d30f9675f67 *code/e15_final.slurm
68668024087695eb719066bda11301bbf7da992eb7737e280c06ee18936399a8 *code/deploy_e15.sh
d64f593b63458bcf5e6e9cae54137c73dfc305130693f92268762ca8adc70602 *code/test_chain_rules.sh
5a1b384e40f39ba052c4e3b589636cd25481bb822f78365d65a5bf5f24dc800e *spec/SPEC.md
```

## Imported read-only (laptop sha256)
```
f7c4cfa1bf90ae958af1a909c8a9a164a6bcf2e688967703c87c617fb74f3d65 *E12_cheap_variant_decisive/code/e12_gpu.py
fb7f7e435ae10b35be430619d9cc0c0a2059d507b2875be89672e971a73f2f7c *E14_solve_limit/code/e14_gpu.py
de598042ac8c11dcaa8d914c437ebce99b34c7357f2a0723adf800504d5f7b6b *E9_sound_in_L/code/partH/e9_frozen_primal_v2.py
bfb9e0183bcd3c1511c4c0bfcea52e4628e6aa366ccea870e5369b429183662d *E10_step_reuse/code/e10_gpu.py
eef2943b4dcc7fa160b933270332d61e0b515a37625f92760f1005d90b78da55 *E10_step_reuse/code/e10_reuse.py
985eac55391b9662faf29350826af84cf981e689cee6de6ac12284fbd8f5cb73 *E10_step_reuse/code/e10_prec.py
dbd3d05d4f665ead41700ec9d394843f47e51c9e94dda98842b5d2351034c73e *E10_step_reuse/code/e10_lev6.py
a8e2cd1b119061d96c8e3a87e38d672bd2c2f989bb77a0f9f9a126778b86ef7b *E10_step_reuse/code/e10_ab.py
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

## Laptop tests before deploy
- code/test_chain_rules.sh: TEST PASS (no scancel in any E15 script; --remaining > 0 for every case with nothing recorded;
  plan after a fake probe lists the M_run march; REFCHK mismatch adds own references).
- E1Rule replayed on all 90 E14 Track-B steps with recorded e_est and d (scratchpad test_e1rule.py): stop pass and clause
  identical to E14's offline E1 replay (e14_tables.replay) on 90/90 steps.
- e15_tables.py / e15_plots.py run on a fake E15 result set built from E12 weak-heater entries: no crash.

## Reference files re-used
E12 RK3 h/4 and h/2 references in /orcd/pool/005/sanaamz/E12/ref/<case>/ (counts at the check: weak heater 81+81, strong
heater 104+104, blast 128³ 82+82, blast 64³ 74+74, Taylor–Green 128³ 82+82; smoke2 6+6 each). The sha256 manifest of every
file read is recorded in the REFCHK entry of each case (results/entries/REFCHK__<case>.json).
- 17:30 redeploy (user order Part C): e15_gpu.py and spec/SPEC.md sha256 updated above; earlier e15_gpu.py 114a1a22… ran the smoke and the first heater entries (heater behaviour identical in both versions).
- 17:40 redeploy (user order Part D): e15_gpu.py, e15_tables.py, spec/SPEC.md sha256 updated above (previous e15_gpu.py eeef0269…).
- 18:30 redeploy (SPEC Part E, arm c): e15_gpu.py, e15_tables.py, e15_plots.py, spec/SPEC.md sha256 updated above.
