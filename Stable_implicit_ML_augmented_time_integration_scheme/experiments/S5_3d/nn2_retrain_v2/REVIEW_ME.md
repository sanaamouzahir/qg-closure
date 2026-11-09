# Files for the fresh-context review (NN2 training v2)

Read first: experiments/S5_3d/spec/NN2_RETRAIN_V2p1_spec.md (v0.4, on top of NN2_RETRAIN_V2_spec.md v0.3) and LOG.md
(this folder; D5 = the v2.1 training list).

Code (new):
- code/n2v2_names.py      every number (PROVISIONAL ones marked)
- code/n2v2_data.py       recorder (draw, strata, gate, drop rule), allocate, targets (piece_root, root_fd, d_tight,
                          root_exact), TargetCache, features_of, write_run, iter_records
- code/n2v2_train.py      memmaps, constants, train_stage / train_out / train_in, ev_tables (C7)
- code/n2v2.py            driver: gen hooks (on v1's n2sf.py), unroll probe, train / evalnets / report, task config
- code/n2v2_body.sh, n2v2.slurm (GPU job, NOT submitted), n2v2_dry.slurm (CPU dry run)
- code/test_n2v2.py       laptop tests

Changed (shared modules, additive): ml3d/g7/models.py -- one ARCHS entry ('dil2t_w8'); ml3d/g7/features.py --
pass_channels(target_norm=None) + target_scale; integrators/scheme/rhem3.py -- v2.1 branch in _nn2_corr and the
same-L run-time rule (_is_v21_net), 29 inserted lines, none removed.

Points worth a hard look:
1. V2Recorder.sub_row: L index bookkeeping (Lfresh row = L re-formed at that iterate) vs rhem3._onestep_1d_solve.
2. piece_root: start state, stall / acceptance rule, that tight solves really apply (no _itol outside rhem3._G_at).
3. write_run: the acceptance gate and `usable`; the cross-restart target cache keyed by the solve's array sha.
4. select / allocate: quotas, the 10 % attempt cap, shortfalls.
5. n2v2.install_gen_hooks: step_t set before every macro step; marker / stale-row logic on a rerun.
6. train_stage: train.fit on np.memmap (fancy indexing, _digest over memmaps), weight normalisation.
7. Old entry points: models.py change only additive; v1's test_n2sf.py still 69/69.
8. (D2) floorprobe (n2v2.floorprobe, n2v2_data.floor_probe) and the thresholds derived from it; select's cross-window
   redistribution and the 10 % attempt cap; write_run's refill loop and yield WARN; the X23 memmap wrapper and
   digest_v2 (train.fit's resume cfg); the free-space check (the only hard stop added).
