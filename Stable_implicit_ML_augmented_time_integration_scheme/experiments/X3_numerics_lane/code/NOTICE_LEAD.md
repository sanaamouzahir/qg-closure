# Lead notice (2026-10-15, after spec v1.2)
- Laptop JAX WORKS now: /c/Users/mouza/u1venv/Scripts/python.exe imports jax 0.11.2 (CPU). Per spec §8.1, before DONE:
  run your JAX path vs your numpy twin locally on CPU (small sizes, < 2 GB, check free RAM first) and record it.
  Builder A: x3_heatpc JAX M(r) and MG-PCG vs numpy (32³ and, if RAM allows, 64³). Builder B: any JAX code in item 2a /
  item 5 / x3r_switch path.
- The runner-level CPU identity (E36 e36_lap.py idS harness, TGVm_64 10x ramp + 1 step, bitwise vs E35 fingerprints)
  is run ONCE by the lead after all runner edits land. Do not run it yourselves (RAM).
- Item 4 APPROVED (LOG.md).
- Identity-id registry: n31 item1, n32 item4, n33 item23, n34 item2a, n35 item5 (fresh ids; never reuse another queue's).
- 2026-10-15 16:xx: a pre-commit lane guard is installed (.git/hooks/pre-commit). Stage ONLY your explicit paths (git add <path>...; never -A/./-u/commit -a); check 'git diff --cached --stat'; commits that delete files need GIT_LANE_PATHS=<your item folder>.
- 2026-10-15 LANE RULE (coordinator): before any WSL/laptop check, MemAvailable >= expected peak + 1.5 GB, else wait or shrink; cap memory; script/command names start with 'x3_'. See LOG.md [RULE].
