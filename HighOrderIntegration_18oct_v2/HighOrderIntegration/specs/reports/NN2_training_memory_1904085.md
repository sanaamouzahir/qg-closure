# NN2 training job 1904085: train A and train B SIGKILLed (memory diagnosis, 26 Oct, in progress)

## Facts (read-only on mseas)
- Stage 1 OK (train 3990/3990, val 180/180, 0 errors). Train A started 20:35Z and train B at 21:58Z. Each was "Killed" after about 80 min, with no python output at all: the loader never finished.
- qacct: exit 1, maxvmem 1.933 TB on ibamd-compute-0-3, which has 2.0 TB RAM. That is the whole node, so the kernel OOM killer fired.

## Cause: read_records keeps one full copy of every array per record
`io/records.read_records` builds `[{k: z[k][i] for k in z.keys()} for i in range(n)]`. Each `z[k]` on an NpzFile decompresses the
whole (n, M) array again, and `z[k][i]` is a view that keeps that entire copy alive. A setting with n records therefore holds n full
copies of each field key: memory grows as n^2 and load time as n^2.

Laptop check (real io.records module, M = 2048, 8 field keys):

| n records | held | data itself | ratio | read time |
|---|---|---|---|---|
| 50 | 328 MB | 6.6 MB | 50 | 2.0 s |
| 100 | 1311 MB | 13.1 MB | 100 | 8.1 s |
| 200 | 5244 MB | 26.2 MB | 200 | 42 s |

The ratio equals n exactly.

## Size of the training set (from the stage-1 logs)

| split | family | records | cells (records x M) |
|---|---|---|---|
| train | F1 | 349,057 | 4.34e8 |
| train | F2 | 212,628 | 2.63e8 |
| train | F3 | 375,325 | 4.47e8 |
| train | F4 | 79,123 | 9.34e7 |
| train | F6 | 115,795 | 1.38e8 |
| val | F3 / F4 / F6 | 25,292 / 5,975 / 6,416 | 4.5e7 total |

Train totals: 1.13 M records and 1.376e9 cells. M is split about one third each between 512, 1024 and 2048. There are 7,112
settings, with at most 744 records per setting. The data is 26 GB compressed on disk.

| what is held | train | val |
|---|---|---|
| 8 field keys in float64, loaded once | 88 GB | 3 GB |
| as read_records holds them now (sum over settings of n^2 M x 8 keys x 8 B) | 31 TB | 1.4 TB |

So this was certainly an OOM.

Even with the reader fixed, the in-memory train.py pipeline is heavy at this size:
- records: 88 GB;
- feature lists X: 7 channels + target (A) or 10 + target (B), giving 88 GB (A) or 121 GB (B);
- group_by_n then copies X into new arrays, the same again.

Estimated peak: about 260 GB for A and about 330 GB for B.

## Proposed fix (awaiting approval; nothing changed yet)
1. **io/records.read_records:** load each key once (`A = {k: z[k] for k in z.files}`) and take records as views of it. Values are bit-identical. This removes the n^2 retention.
2. **train.py:** build the features one setting at a time into per-n preallocated float32 arrays. Store float32, compute float64 in the net if needed. Drop the record dicts after each setting, and free the X lists before or during grouping.
3. **Local patches (optional, larger change):** the net is local. Its kernels are 3 / 3 / 3 with dilations 1 / 4 / 8, a receptive field of 1 + 2(1 + 4 + 8) = 27 cells. Training on random windows of 27 + margin cells would cut memory and compute by about M / 64. But the channels use the global per-record scale s = max|d| and the global constants, which must be computed on the full field before cutting. Deferred: it changes the batch structure.
4. **Cap the F1/F2 records** (Sanaa: already oversampled). For example, a per-family record cap or random subsample at load. F1 + F2 are 50% of train records.
5. **Memory guard:** before building, estimate bytes (records x M x channels x 4 or 8). Refuse with a clear message if the estimate exceeds a limit (e.g. 50% of MemTotal, or `--max-gb`) rather than being SIGKILLed.

## Still to do
- Time per epoch and in total for A and B after the fix (numpy Conv1dP; measure on a laptop subset and extrapolate).
- The basin skips: 623 train steps in 1904085 vs about 4 earlier. Find which families and settings, and whether Banded vs KrylovRational changes the basin test. The F6 lines in the 1904080 log already show basin 7 / 19 per setting on A2 nu0.2 / nu1 cells. The earlier ~4 figure came only from the F1/F2 settings of 1903876, so this may be a family effect, not a back-end effect. Unverified.
