# E16 provenance (UNCOMMITTED; laptop git HEAD 8e1cbba97d588e8ec5a6155ffd5a1108a662b62b)

Written 2026-10-08 ~18:35 EDT by the E16 coordinator. E15, E12, E10, E8 and E9 Part A code is imported READ-ONLY (no
file of theirs is edited or written); every chain log prints the ORCD sha256 of the imported files; every result JSON
carries code_sha256 of every file in the imported folders.

## E16 files (laptop sha256 at the first deploy; deployed LF-only, sha-checked by deploy_e16.sh)
See the deploy log lines in LOG.md for later redeploys.
```
9c8e0ce6d5d964e503e0d31dfd7ce03c0746dc3974fda040f3bcb8de6215e831 *code/e16_gpu.py
f8ef050c095df12f3709cbfd77b6ab77078f79a5981399214823420a69920329 *code/e16_tables.py
0d94ad3b1085ba24913ce3a3dcd05375284d33243aa4116855c930c1cfc31bdc *code/e16_plots.py
5cc764850cfbfa2e1adc3a3f0327b808862aa15ed18ef12dc61fc58570b57017 *code/e16_chain.slurm
b55739a2a1b55944c2ad6e1567fb20bb860f89849ccaa5c9951193ba647f32f6 *code/e16_smoke.slurm
d4cce868f58fd918b7a20b2e7d43887dd7f6edb0d306a1514b71b3c7d07d2c2d *code/e16_final.slurm
f1cfefa9aaaeb8299828c33026cfe8e1dd9bbd3ff4ee76dea3a5499597d69df7 *code/deploy_e16.sh
773bcab9c9f197cbf212e17baf1255d91d3f224a41599b5741bcb3e17d65c567 *code/test_chain_rules.sh
36c2084088f99f25b52f2b95a1dd7811e907e46762a29f4dc1138ed31f473fae *spec/SPEC.md
```

## Imported read-only (laptop sha256 = ORCD sha256 at the 18:04 EDT check)
```
37b8af8f44357c716ad784148cac8d830c394696668b5f57cf9c852f13165651 *E15_final_config_validation/code/e15_gpu.py
f7c4cfa1bf90ae958af1a909c8a9a164a6bcf2e688967703c87c617fb74f3d65 *E12_cheap_variant_decisive/code/e12_gpu.py
eef2943b4dcc7fa160b933270332d61e0b515a37625f92760f1005d90b78da55 *E10_step_reuse/code/e10_reuse.py
bfb9e0183bcd3c1511c4c0bfcea52e4628e6aa366ccea870e5369b429183662d *E10_step_reuse/code/e10_gpu.py
4781f6dda05cce37e0da762c1722e7f1be4042acbfbe88e25e5d2c8e1f22bd01 *E9_sound_in_L/code/partA/e9a_gpu.py
ed6dc796b6f56dcd60ed9f7edf2d6849793e59b1671865a4394199828828b404 *E9_sound_in_L/code/partA/e9aD_gpu.py
```
E8 / E10 remaining files: as listed in E15 PROVENANCE.md (unchanged since).

## Inputs read
- Hot conduction bump 64³ built state: E11/results/trackD/states/HOTCOND_64 (built 2026-10-07 by e8b_gpu2.build_hotcond;
  state.npy sha256 66e4703acc4da46fe187d1f5f6728a949d99870a15470639d3a01ef3b9550ab6 = E8b's build; checked at every
  context creation).
- Strong heater 128³ stored state H1_128 (E2 states folder, t = 1.1000020, h_RK3 = 2.802058165838502e-6; the state
  loader checks the state.npy sha256 against its state.json).
- Old 1000 Δt_RK3 run (row 157c): E11/results/trackD/d6c/entries/D__D2__H1_128__M1000__n20__pc-l6c.json (laptop copy in
  results/trackD/d6c_final_20261008/entries).

## Laptop tests before deploy
- code/test_chain_rules.sh: TEST PASS (no scancel; successor sbatch carries --nice=200; --remaining > 0 with nothing
  recorded; case-B gate adds 1750 / 1250 / nothing by the rule and keeps --remaining > 0 while open).
- e16_tables.py and e16_plots.py on a fake result set (scratchpad fake.py, all cells and the old run): no crash.
- No JAX-Fluids on the laptop: the GPU smoke runs first and gates the chains.
