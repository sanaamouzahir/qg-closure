# Figure marking: it follows DATA PROVENANCE, not the invocation flag

## The incident (2026-08-05)

26 figures rendered from a **synthetic schema fixture** were written with
no banner, no watermark, no filename prefix, and PNG metadata reading
`real data; conventions per docs/paper_evaluation_protocol.md`. Sanaa
nearly began a per-plot convention review believing them to be results.

**Root cause.** `pp_style.save(..., mock=False)` decided marking from a
single boolean, and every figure passed `case.mock`. That flag records
*which loader ran* (`make_mock_case` sets it True; every other loader
sets it False). A synthetic fixture fed through the real loader was
therefore, by construction, indistinguishable from a result. The marking
system could not see data at all -- only the code path.

This is the mock-leak failure mode: the safety marking was attached to
the wrong thing.

## The rule now

**UNMARKED REQUIRES POSITIVE PROOF.**

`Case.mark` returns one of `real` / `mock` / `fixture` / `unverified`.
It is `real` only when the loader explicitly recorded
`provenance['kind'] == 'real'` *after inspecting the data*. A Case that
says nothing is `unverified` and is banner-marked. `pp_style.mark_kind`
maps a bare `False`, a `None`, a missing argument, or any unrecognised
object to `unverified` -- the old "False means clean" behaviour is gone.

Consequence, which is the point: the failure mode of a new or careless
loader is an **over-marked** figure, never an under-marked one.

## What counts as proof

| loader | proof required for `real` |
|---|---|
| `pp_data.load_case` (tandem) | at least one arm directory actually contains a `stats.npz` |
| `pp_rarm.load_rarm` (R-arm) | run does **not** self-describe as fixture/synthetic/mock, **and** meta carries an L017 provenance stamp (`code_sha`/`git_sha`/`file_hashes`) **or** a `member` path that resolves on this machine |
| `pp_data.make_mock_case` | never real; declares `kind='mock'` itself |

Each loader prints a `PROVENANCE:` line to stdout whenever the result is
not `real`, so a marked run is visible in the job log as well as on the
figures.

## What a marked figure carries

Four independent signals, so no single one has to be trusted:

1. red/orange **banner** above the canvas,
2. large diagonal **watermark**,
3. **filename prefix** (`MOCK_`, `FIXTURE_`, `UNVERIFIED_`),
4. PNG metadata: a `DataProvenance` key plus a `Comment` that spells out
   the kind and the reason (`why`) the loader recorded.

## If you add a loader

Set `case.provenance = {'kind': ..., 'why': ...}` from something you
checked about the data. If you cannot prove the data is real, do not
write `'real'` -- leaving it unset is the safe default and marks the
figures.
