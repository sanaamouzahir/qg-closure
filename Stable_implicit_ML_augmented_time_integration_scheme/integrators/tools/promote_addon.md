# Merging an add-on into the scheme (integrator spec §6)

An add-on is merged **only when Sanaa agrees**. Agents never merge on their own judgment, even when an improvement looks clear. They prepare the merge and ask.

## 0. Before asking

- The add-on exists as a switch in a run folder: `<run>/code/addon_<name>.py` registers it with `addons.register(..., status="candidate")`, and it runs on that run's snapshot of the package.
- With the switch OFF, the run is bit-identical to the scheme version it snapshotted. Record this in the study LOG: the add-on test pattern of `tests/test_addons.py`, applied to the run.
- The evidence is the **full per-case table, cost, stability and accuracy together** (tri-objective law):
  - every case of the study;
  - f count and plain measured wall (ruling 2026-10-15 ~18:00);
  - failures and halvings, with the failed attempts' cost;
  - errors at common units against the same reference.
- No pooled numbers.

## 1. The question to Sanaa

One message, plain English, containing:
- what the add-on changes, as ONE change, with its formula;
- the table, or a link to it, and the study that produced it;
- what it costs and what it gains, per case;
- the cases where it is worse;
- the exact merge proposed: (a) default-on, or (b) it replaces the old path.

Wait for her words. Record them verbatim in the study's rulings or LOG file, with the date.

## 2. The merge (Opus code agent, after the agreement)

1. Move the add-on code into `scheme/`: either as a default-on switch (registry status "merged", ON in `build()` by default), or by replacing the old code path. Delete nothing that a past run's snapshot needs; past runs keep their own snapshot anyway.
2. Bump `VERSION`: minor for a merged add-on, major if a default number changes for every case.
3. Add a `CHANGELOG.md` entry covering what, why, evidence (study + table), date, and Sanaa's agreement (quoted, with where it is recorded).
4. Update the identity test: **new version with default settings == old version with the add-on switch ON**, bit for bit, on the laptop 1-D cases and, when the add-on touches the 3-D path, in the GPU job. The old version for that comparison is the previous version's snapshot made with `tools/new_run.py`, never the live package (L008).
5. Update `scheme/SCHEME.md`: the element's row, its source (the ruling / agreement), and close the OPEN item if it was one.
6. Log every check in `LOG.md` and write `HANDOFF.md` for the Sonnet agent.

## 3. Commit and deploy (Sonnet agent)

- Commit only `integrators/` paths, with no Claude co-author trailer, then push.
- Deploy to ORCD under the same path with a sha stamp.
- Submit the GPU identity check if `HANDOFF.md` lists one, and fetch its result into `LOG.md`.
