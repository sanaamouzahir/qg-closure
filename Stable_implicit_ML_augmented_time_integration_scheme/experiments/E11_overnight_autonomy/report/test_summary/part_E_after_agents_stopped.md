# Part E — tests whose results landed after the lane agents stopped (Sat 10 Oct 2026, from 16:00 EDT)

The lane agents stopped at about 16:30 EDT on Sat 10 Oct (API weekly limit). Their chained cluster jobs kept running until 02:32 EDT on Sun 11 Oct.
This part covers every result file written on ORCD after 16:00 EDT on 10 Oct for lanes A1 (E29), C1 and O2 (E27 `results/C1*`, `results/O2`) and R1 (E30).
On 12 Oct those files were synced into the local `results/` folders (sync procedure in E.0.2).

Every number below comes from the synced entry JSONs, the job logs, the lane LOG.md files or the code, as cited.
Orders and ratios were recomputed from the tabled errors and costs.
Times are EDT. The entries' `finished_utc` stamps are UTC, which is EDT + 4 h.

---

## E.0 Job states, sync record, common definitions

### E.0.1 Job states (ORCD `squeue` / `sacct -X` since 2026-10-10T16:00, read 2026-10-12 11:07 EDT)

`squeue -u sanaamz` was **empty**: no job is running or pending. Every lane chain has ended.

| job | name | partition | state | start → end | exit | what it ran (from its log / the entries' job_id) |
|---|---|---|---|---|---|---|
| 25508545 | e29_A1 | mit_normal_gpu | COMPLETED | 10-10 15:01 → 19:17 | 0:0 | E29 Taylor–Green 128³ K=1200: 120×/200× acoustic arms + lever arms, corrected split 10/20/40×, floor-free 10×/20× (E.1–E.3) |
| 25515116 | e29_A1 | mit_normal_gpu | COMPLETED | 19:18 → 19:18 | 0:0 | successor; "remaining 0": the chain ends |
| 25510245 | e29_A1L | mit_preemptable | COMPLETED | 14:02 → 17:26 | 0:0 | E29 long window K=2400, 200–600× (E.4) |
| 25510304 | e29_A1L | mit_preemptable | COMPLETED | 19:13 → 19:14 | 0:0 | successor; "remaining 0": the chain ends |
| 25509943 | e30_B | mit_preemptable | COMPLETED | 13:49 → 16:12 | 0:0 | slab comparators + slab diagnostic arms at 5× (E.20) |
| 25516555 | e30_C1 | mit_normal_gpu | COMPLETED | 17:09 → 17:12 | 0:0 | KH (largest Mach) 2× (E.18) |
| 25524378, 25529697, 25529739 | e30_C1 | mit_normal_gpu | FAILED | 18:33–18:35, 3–4 s each | 3:0 | GPU guard: `cuInit(0) failed: CUDA_ERROR_UNKNOWN` on node3006 ("NO GPU visible to JAX: refusing to run"); nothing ran |
| 25529844 / 25529878 / 25530003 / 25531955 / 25532387 | e30_C1 | mit_normal_gpu | COMPLETED | 18:36 → 19:25 | 0:0 | KH 5× / 10× / 20× / 50× / 100× |
| 25532730 | e30_C1 | mit_normal_gpu | COMPLETED | 19:33 → 19:35 | 0:0 | RK3 at h_RK3 on KH |
| 25533108 | e30_C1 | mit_normal_gpu | COMPLETED | 19:36 → 19:38 | 0:0 | split 1× on KH |
| 25533346 | e30_C1 | mit_normal_gpu | COMPLETED | 19:57 → 19:59 | 0:0 | reference (RK3 h/4) for the late shocked cloud (E.19) |
| 25535216 | e30_C1 | mit_normal_gpu | COMPLETED | 20:00 → 20:00 | 0:0 | "remaining: 0": the chain ends |
| 25517352 | e30_C2 | mit_normal_gpu | COMPLETED | 18:32 → 18:32 | 0:0 | "remaining 0" for KH (lowest stiffness): no work |
| 25519602 | e30_P | mit_preemptable | COMPLETED | 19:40 → 19:57 | 0:0 | KH split ladder / own maximum / RK3 h/2; the cloud's entries written as `not_run:prerequisite_REF_None`; slab u_n start 50×/100× |
| 25534007 | e30_P | mit_preemptable | COMPLETED | 19:57 → 19:58 | 0:0 | "remaining after: 1" (presumably the cloud reference, which 25533346 was running at that moment and recorded at 19:59); no successor |
| 25518542 | e27_C1k | mit_normal_gpu | COMPLETED | 15:53 → 16:13 | 0:0 | adopted heater base + heat-CG 1e-4 on it (E.8) |
| 25519378 | e27_C1h | mit_normal_gpu | COMPLETED | 16:36 → 16:44 | 0:0 | one-pass stop-rule diagnostic on the heaters (E.7) |
| 25519608 | e27_C1m | mit_preemptable | COMPLETED | 15:58 → 16:20 | 0:0 | accept-tolerance arms on Taylor–Green P3 64³ (E.6) |
| 25519609 | e27_C1n | mit_normal_gpu | COMPLETED | 16:45 → 17:09 | 0:0 | accept-tolerance arms on Taylor–Green 128³ (E.5) |
| 25520711 | e27_C1p | mit_preemptable | COMPLETED | 16:12 → 16:13 | 0:0 | FFT-preconditioned heat CG, hot bump 500 (E.9); "C1_hot_fft remaining 0" |
| 25516999–25517011 (13 jobs) | o2_fz20/fz10/fzB2/ceil×9/TR | mit_normal_gpu | CANCELLED by 243283 | pending → 16:10 | 0:0 | the lane's own pending nice-500 jobs, cancelled by the coordinator decision of 16:10 (E27 LOG). They were resubmitted as the rows below |
| 25520735 / 25520736 / 25520737 | o2_fz20 / o2_fz10 / o2_fzB2 | mit_normal_gpu | COMPLETED | 16:14 → 16:34 | 0:0 | limiter-freeze full march, weak heater 20× / 10× (E.13); freeze on the blast 1× (E.14) |
| 25520738 … 25520746 | o2_ceil | mit_normal_gpu | COMPLETED | 17:13 → 18:01 | 0:0 | provisional-base ceiling cells (E.10): strong heater 1000 / 1500 / 2250 h; weak heater 400 / 540 / 675 / 900 h; hot bump 1000 / 3000 |
| 25520747 | o2_TR | mit_normal_gpu | COMPLETED | 18:02 → 18:13 | 0:0 | long Taylor–Green reference (E.12) |
| 25520748 / 25520749 / 25520750 | o2_TL | mit_normal_gpu | FAILED | 18:13–18:21, 3 s each | 3:0 | GPU guard on node3006 (`CUDA_ERROR_UNKNOWN`), "nothing run" |
| 25520751 | o2_TL | mit_normal_gpu | COMPLETED | 18:23 → 18:32 | 0:0 | long Taylor–Green 800× (E.12) |
| 25508753 | o2_P2 | mit_preemptable | COMPLETED | 19:14 → 20:11 | 0:0 | O2 chain B: identity cells and replicas on the provisional base (E.10); heat-CG 1e-5 cells (E.11) |
| 25508752 | o2_STALL | mit_preemptable | COMPLETED | 19:40 → 19:58 | 0:0 | O2 chain A: stall2g-alone full marches 10×/20×, freeze replays (E.13) |
| 25535318 | o2_S64 | mit_preemptable | COMPLETED | 19:59 → 20:13 | 0:0 | Taylor–Green 64³ cells (E.17) |
| 25536217 | o2_S2 | mit_preemptable | COMPLETED | 20:54 → 20:57 | 0:0 | oracle L placement 10× (E.16) |
| 25536146 | o2_CG | mit_preemptable | COMPLETED | 20:55 → 21:22 | 0:0 | long Taylor–Green 300/400/600× (E.12) |
| 25538580 | o2_S7 | mit_preemptable | COMPLETED | 10-11 02:04 → 02:32 | 0:0 | θ = 0.7 quartic blend, 5/10/20× (E.15); last job of the weekend |

Chains still running or pending: **none**.
Work queued but never run:
- the FFT heat-CG arms on the heaters and on Taylor–Green 128³ (`results/C1_hb_fft`, `results/C1_tgv_fft`): each has a `config.json` but no entry;
- the late shocked cloud: every cell except the reference is blocked (E.19);
- the O2 one-change comparator for the blast (`O2V|B2_64|x1|stall2g`) has no entry.

### E.0.2 Sync record

Files were pulled only through `E27 code/orcd_call.sh`.
- **What:** `find -L <lane results> -newermt '2026-10-10 16:00'`, restricted to `*.json, *.md, *.csv, *.log, *.txt, JOBS` under 5 MB.
- **Excluded:**
  - per-step `steps/` JSONs (the local convention keeps them untracked);
  - `attempts/*.n` counters;
  - `slices/*.npz`.
- **Results placed:** 124 new result files.
- **Identical to local:** 27 files, because the lanes had synced them before stopping.
- **Name clashes:** 2, both job ledgers, saved without overwriting as:
  - `E27 results/C1_ts1/JOBS.orcd_20261010`
  - `E30 results/JOBS.orcd_20261010`
- **Job logs:** 54 logs after 16:00 copied into the lanes' local `logs/` folders, which are git-ignored and not committed.

### E.0.3 Common definitions (used by every subsection; read from the code)

**Step (S)** — the implicit-slope multistep step. Source: the `c1_gate.py` docstring and the E30 spec. It is identical for every "our scheme" cell:
$$E\,u_{n+1}-\Delta t\,EW_{n+1}\,N(u_{n+1})-\Delta t^2\,EW_d\,\dot N(u_{n+1}) = P\,u_n+\Delta t\,EW_n\,N_n+\Delta t\,EW_{n-1}\,N_{n-1},$$
where:
- $N=f-Lu$ and $\dot N=Jf-Lf$;
- $L$ is the exact heat Jacobian at $u_n$ ($\kappa'$ included);
- $x=\Delta t\,L$, and the weights are polynomials in $x$ (production Horner form).

Weight sets (files `E27 results/O1/sets/*.json`). Coefficient lists are in increasing powers of $x$:
- **pe_pfloor** (provisional base; Taylor–Green, hot bump, E29, E30, O2 P2/PC/TL):
  - $E=[1,-0.70061,0.23240,-0.047439,0.0063571,-0.00047864]$ $=\prod_{j=1}^5(1-x/p_j)$;
  - poles $p=1.11276\pm5.13927i,\ 3.44953\pm2.50540i,\ 4.15702$;
  - $P=[1,0.29939,0.031793,0.0013247,1.7327\text{e-}5]$;
  - $W_{n+1}=[29/48,-0.21063,0.045786,-0.0063571,0.00047864]$;
  - $W_n=[5/12,0.0078768,0.0032220,1.7327\text{e-}5]$;
  - $W_{n-1}=[-1/48,0.0021468,-0.00024365]$;
  - $W_d=[-1/8,0.029141,-0.0049299,0.00047864]$.
  
  The file's design note: "polynomial-exact ($E\,D_J\equiv0$, $J=0..3$) … minimises $\sup|P/E-e^x|$ on $[-2000,0]$ … P-floor 1.47e-4".
- **pe_run** (heater family since 14:32 on 10 Oct; the O2 Taylor–Green "pe" cells):
  - $E=(1-\gamma x)^5$ with $1/\gamma=3.59643$, i.e. $\gamma=0.27805$;
  - $E=[1,-1.39027,0.77314,-0.21497,0.029887,-0.0016621]$;
  - same $x\to0$ values (29/48, 5/12, −1/48, −1/8).
- **running** (option-B rational production weights, E26 arm "gt"/"g"; the O2 weak-heater marches and the O2 "rat" cells).

**Newton–Krylov solve:**
- chord frozen at $u_n$ ("gt"/"g") or rebuilt at every pass (blast arm "b");
- FD slope with $\varepsilon=10^{-7}(1+\|u\|)/\|f\|$;
- exact-L SBDF2 predictor with $\tau_P=10^{-3}$;
- GCRO(10):
  - Taylor–Green family: reuse item 1, $\tau_{in}=3\cdot10^{-3}$;
  - heaters and hot bump: items 1+3+5, $\tau_{in}=3\cdot10^{-2}$;
- caps: 10 passes, 100 inner iterations per pass.

**Heat preconditioner (6c, temperature form):**
- It approximates $E(x)^{-1}$ factor by factor: one real 6c solve per real pole, and one complex 6c solve per complex pair (partial fractions, Route 2).
- Each factor is a frozen-$\kappa$ Jacobi-CG at $\tau_{cg}=10^{-3}$ plus the 6c Richardson correction.
- Temperature form (E30 spec): $\delta E=M^{-1}(r_E-e_T)+e_T$, with $e_T=u\cdot\delta m-\tfrac12|u|^2\delta\rho+c_vT\,\delta\rho$ at $u_n$.

**Stop rule (R-gate):** E15 `E1Rule` + E25 guard + band. At each true-residual evaluation $\|G_k\|$:
- Accept by **E1** if $\hat s=\frac{\rho}{1-\rho}\|d_k\|\le0.1\,e_{est}$.
  - $\rho=\|d_k\|/\|d_{k-1}\|<0.9$, where $d_k$ is the Newton update.
  - $e_{est}=\tfrac{7}{1440}\Delta t\cdot\|\Delta t^4N^{(4)}\|$, with the confluent divided difference $\Delta t^4N^{(4)}=4\Delta t\dot N_{n+1}-\tfrac{22}{3}N_{n+1}+12N_n-6N_{n-1}+\tfrac43N_{n-2}$ (`e8_formulas.eest2_vec`).
- Else accept by **S0** if $\|G_k\|\le10^{-6}\|G^0\|$.
- Else the **floor**:
  - The first pass with $\|G_k\|\ge0.9\|G_{k-1}\|$ registers floor $=\min\|G\|$.
  - If floor $\le10^{-3}\|G^0\|$, accept at $\|G\|\le10\cdot$floor.
  - Otherwise the step **fails**.
- **Guard:** no acceptance while $\|G_k\|>c\|G^0\|$, with $c=10^{-3}$ for Taylor–Green, heaters and hot bump, and $10^{-2}$ for blast and cloud.
- **Band:** one rescue pass at $\tau_{in}/10$ when $10^{-3}<$ floor $\le2\cdot10^{-3}\|G^0\|$. It counts toward the pass cap.

**stall2g** (adopted 13:43 on 10 Oct; `o2_cg.make_stall2(guard=True)`):
- The floor is registered only after **two consecutive** passes without a 10 % decrease of the true $\|G\|$.
- Fail at once if $\|G_k\|>10\|G^0\|$ or the residual is non-finite.

**Starts:**
- RK3 start: RK3 at $h_{RK3}$ over the first interval, $M$ substeps (3 f each) plus 3 f of history. Then $K/M-1$ scheme steps.
- **ts1** (heaters): $u_{-1}=u_0-\Delta t f_0$, $f_{-1}=f_0-\Delta t\,Jf_0$, so $N_{-1}=N_0-\Delta t\dot N_0$. Costs 2 f. Then $K/M$ scheme steps from $t_0$.
- **tsr** (hot bump): a geometric ramp of the scheme's own steps over the first interval, $h_r,h_r,2h_r,\dots,\Delta t/2$, with $h_r\le8\,\Delta t_{cond}$.

**Error norm (all cells):** `e26_gpu.nrm_err` → `e8_scheme.Norm(u_ref)`:
$$e=\sqrt{\frac{1}{5N_{cell}}\sum_{i=1}^{5}\sum_{\rm cells}\Big(\frac{u_i-u_{ref,i}}{\max|u_{ref,i}|}\Big)^2},$$
i.e. each field's RMS divided by its own max $|u_{ref,i}|$, then the RMS over the 5 fields (ρ, 3 momenta, E). Population: all cells.
- Reference: RK3 at $h_{RK3}/4$ with the same counted linear-weight $f$, positivity limiters on.
- Errors are read at checkpoints $t_0+c\,h_{RK3}$.
- "Error at K" means the window end $t_0+K h_{RK3}$.

**Failed cells (see Discrepancy D1):** the cell code also records an error for the end time of the *failed* step, which is the rejected final iterate. Below, every failed cell quotes instead the last checkpoint at or before the last accepted step ("last valid error").

**f** in every cell is JAX-Fluids HLLC with linear upwind-5 reconstruction ($d=1/10,6/10,3/10$), positivity limiters on, viscous and heat terms on.

**Cost** is the raw f calls and wall seconds, split into start + scheme steps. The GPU is NVIDIA L40S where the entry records it (E30 entries record it). Otherwise the node is given and the GPU model is "not recorded in the entry".

**Cost at equal error** uses `E27 code/o1_cost_equal.py` (log-log interpolation of our cost in error, no extrapolation). I ran its functions read-only (results to stdout, no file written). Ratio = ours ÷ comparator. "(a)" = start included; "(b)" = scheme steps only.

---

## E.1 Taylor–Green 128³, acoustic factor in the preconditioner, fixed window K = 1200 h_RK3 — 120× and 200× arms (lane A1, E29)

**Goal.** Does adding the acoustic part to the heat-only preconditioner reduce inner iterations, cost, or the step ceiling on 128³ Taylor–Green at acoustic CFL 2.1–3.6? Which one change (heat-CG tolerance in P, acoustic-solve tolerance, GMRES depth k) helps?

**What it does.** Marches $t_0\to t_0+1200h_{RK3}$ with the provisional base. The arms change only the preconditioner class `F.R.MHeat` (E29 `ARMS`):
- `base` = heat-only 6c (T form);
- `ac` = acoustic factor, k = 2, $\tau_{ac}=10^{-6}$, face-based $L_{lin}$;
- `ack1` = k = 1 (the product only);
- `ac_tcg1` = ac with heat-CG $\tau_{cg}=10^{-1}$ inside P;
- `ac_tau1` = ac with $\tau_{ac}=10^{-1}$;
- `ac_k3` = ac with k = 3.

**Equations.** Step (S), pe_pfloor, R-gate stop rule (no stall2g), RK3 start. Acoustic factor (E29 spec §1 and the `e29_gpu.py` docstring):
- $M^{-1}r$ = k GMRES iterations on $A_{lin}$ from zero, right-preconditioned by $\mu(B_P)^{-1}M_{heat}^{-1}$.
- $A_{lin}=E(x)-EW_{n+1}(x)B-EW_d(x)B(x+B)$, with $B=\Delta tL_{lin}$ (the frozen face-based $L_{conv}$; viscous part off, μ = 1e-6).
- $\mu(B_P)=I-\tfrac{29}{48}B_P+\tfrac18B_P^2=\tfrac18(B_P-a)(B_P-\bar a)$ with $a=2.416667+1.469599i$.
- $\mu(B_P)^{-1}r=\frac{8}{{\rm Im}\,a}{\rm Im}[(B_P-a)^{-1}r]$: one complex solve (π-elimination + COCG with an FFT conditioner, to $\tau_{ac}$).
- $B_P=\Delta tL_{ac}$ is the heat-consistent acoustic operator at rest.

**Case and grid.**
- Taylor–Green 128³ (state "TGVr", the stored developed linear-weight state of E17 at $t_0=1.2000250$, $\kappa=0.05T^3$ per the reference entry).
- Unit periodic box, $\Delta x=1/128=0.0078125$.
- Initial-condition formula of the original run: not recorded in the lane files read here.

**Time steps.**
- $h_{RK3}=1.01999\text{e-}4$.
- Acoustic CFL of $h_{RK3}$ = 0.017803 (E29 PREP entry).
- Heat $|x|_{max}$: not recorded in the entries.

| M | Δt | acoustic CFL |
|---|---|---|
| 120 | 1.2240e-2 | 2.14 |
| 200 | 2.0400e-2 | 3.56 |

**Simulation time.**
- $t_0=1.2000250\to T=1.3224241$ (1200 h_RK3).
- 120×: 1 RK3 start interval (120 substeps, 363 f) + 9 scheme steps.
- 200×: 1 RK3 start interval (200 substeps, 603 f) + 5 scheme steps.

**Error (reference / period / norm).**
- Reference: the case's own RK3 $h_{RK3}/4$ reference (E29 `REF|E29_TGV128`).
- RK3 at $h_{RK3}$ on the same window: 3.339e-12, with its recorded reference-error estimate 5.3e-14, so the reference is converged for these errors.
- Error read at T (1200 h); norm as in E.0.3, all cells.
- Production order (solver error included).

**Cost.** mit_normal_gpu, node4205 (GPU model not recorded in the entry). Raw f and wall per cell below.

**Results.**

| M | arm | status | steps | error at 1200 h (failed: last valid) | f start + steps | wall s start + steps | passes / inner / inner-cap hits / guard refusals |
|---|---|---|---|---|---|---|---|
| 120 | base (landed before 16:00, for reference) | ok | 9/9 | 6.00e-7 | 363 + 2136 | 19.3 + 429.1 | 20 / 1039 / 0 / 0 |
| 120 | ac (already local) | ok | 9/9 | 5.991e-7 | 363 + 3156 | 19.3 + 1160.7 | 18 / 1551 / 6 / 0 |
| 120 | ack1 | ok | 9/9 | 5.990e-7 | 363 + 4866 | 19.3 + 947.7 | 24 / 2400 / 24 / 6 |
| 120 | ac_k3 | ok | 9/9 | 5.991e-7 | 363 + 2368 | 19.3 + 1193.9 | 18 / 1157 / 0 / 0 |
| 120 | ac_tau1 | ok | 9/9 | 5.991e-7 | 363 + 3134 | 19.3 + 1131.1 | 18 / 1540 / 4 / 0 |
| 120 | ac_tcg1 | FAILED first scheme step (floor 0.418‖G0‖ > 1e-3) | 0 accepted | 3.31e-12 (start, 120 h) | 363 + 406 | 19.3 + 95.9 | 2 / 200 / 2 / 1 |
| 200 | base | ok | 5/5 | 1.287e-6 | 603 + 8090 | 32.0 + 1674.4 | 40 / 4000 / 40 / 0 (every pass hit the 100-inner cap) |
| 200 | ac | FAILED first scheme step (pass cap 10, final ‖G‖/‖G0‖ 0.135) | 0 | 3.83e-12 (start, 200 h) | 603 + 2022 | 32.0 + 779.7 | 10 / 1000 / 10 / 0 |
| 200 | ack1 | FAILED first step (floor 0.517) | 0 | 3.83e-12 | 603 + 406 | 32.0 + 84.6 | 2 / 200 / 2 / 1 |
| 200 | ac_k3 | FAILED first step (floor 0.0551) | 0 | 3.83e-12 | 603 + 1618 | 32.0 + 873.4 | 8 / 800 / 8 / 1 |
| 200 | ac_tau1 | FAILED first step (floor 0.503) | 0 | 3.83e-12 | 603 + 406 | 32.0 + 152.3 | 2 / 200 / 2 / 1 |
| 200 | ac_tcg1 | FAILED first step (floor 0.431) | 0 | 3.83e-12 | 603 + 406 | 32.0 + 95.9 | 2 / 200 / 2 / 1 |

Recomputed ratios at 120× (scheme steps), each arm against ac:
- ac_k3: f −25 % (2368 vs 3156), inner −25 % (1157 vs 1551), wall +2.9 %.
- ac_tau1: f −0.7 %, wall −2.6 %.
- ack1: f +54 %, wall −18 %.

Against base, every acoustic arm costs 1.1–2.3× the f and 2.2–2.8× the wall. Base is the cheapest in wall: 429 s vs 948–1194 s.

Production order of base, 120× → 200×: $\ln(1.287\text{e-}6/6.00\text{e-}7)/\ln(200/120)=1.49$. For ac, 80× → 120× (80× entry landed before 16:00, 2.036e-7): 2.66.

**Verdict and later corrections.**
- At 128³ the acoustic factor does not lower the inner-iteration count at 120×. All three one-change levers fail to rescue 200×: every acoustic arm fails the first scheme step, while heat-only base completes 200× on this window (5 steps, all passes capped).
- The lane LOG at 16:14 had already drawn the 120× conclusion: "the acoustic factor does NOT reduce the inner iterations at 128³".
- No lane verdict was written after 16:30.
- No correction applies.

---

## E.2 Floor-free diagnostic ("base_tight"), Taylor–Green 128³, 10× and 20× (lane A1, E29)

**Goal.** The base errors at 10× and 20× (1.08e-9, 1.13e-9, order 0.07) were flagged at 16:03 as sitting on a ~1e-9 solve floor. This arm asks: what is the floor-free scheme error?

**What it does.** The same base cell with a diagnostic stop rule. Source: `e29_gpu.run_cell`, `Z.make_tight_rule`:
- accept only at $\|G\|\le10^{-10}\|G^0\|$, with no E1 clause and no floor clause;
- pass cap raised to 30.

**Equations.** Step (S), pe_pfloor, tight acceptance as above, RK3 start.

**Case and grid.** As in E.1. 128³, Δx = 1/128.

**Time steps.**
- 10×: Δt = 1.0200e-3, acoustic CFL 0.18.
- 20×: Δt = 2.0400e-3, acoustic CFL 0.36.

**Simulation time.** Planned $t_0\to t_0+1200h$ (119 / 59 scheme steps after the RK3 interval). Both cells stopped at the first scheme step.

**Error (reference / period / norm).** As E.1. Only the start interval's error is valid: 1.33e-11 at 10 h and 1.48e-12 at 20 h.

**Cost.** node4205, mit_normal_gpu.
- 10×: 33 + 194 f, 1.8 + 27.2 s.
- 20×: 63 + 252 f, 3.4 + 37.6 s.

**Results.**

| M | status | passes / inner | final ‖G‖/‖G0‖ (stalled) |
|---|---|---|---|
| 10 | FAILED first scheme step: 30 passes without reaching 1e-10 | 30 / 66 | 8.66e-10 |
| 20 | FAILED first scheme step | 30 / 95 | 4.32e-10 |

**Verdict.**
- The floor-free error could not be measured with this rule. The true residual of the first step stalls at 4–9e-10‖G0‖, above the 1e-10 target.
- The ~1e-9 floor of the 10×/20× errors therefore stays labelled "solve floor". It is neither confirmed nor removed.
- No lane verdict was written.

---

## E.3 Corrected split on the E29 window, 10/20/40×, and cost at equal error (lane A1, E29)

**Goal.** The comparator on the same window as E.1: error and cost of the corrected Strang split.

**What it does.** E26 `run_split`, recorded as `SPLIT|E29_TGV128|x<M>`. Per step:
- conduction for Δt/2 by L-stable SDIRK2 ($\gamma=1-1/\sqrt2$, energy row only; κ and the Jacobi diagonal re-evaluated at every stage; ≤ 3 fixed-point updates to $\|dy\|/\|y\|\le10^{-10}$; Jacobi-CG $\tau=10^{-10}$);
- RK3 on $f-f_{heat}$ in acoustic-CFL-0.9 substeps;
- conduction for Δt/2 again.

**Equations.** As stated (entry `method` string).

**Case and grid.** As E.1.

**Time steps.**
- 10×: 1.0200e-3, CFL 0.18.
- 20×: 2.0400e-3, CFL 0.36.
- 40×: 4.0800e-3, CFL 0.71.

**Simulation time.** $t_0\to T=1.3224241$: 120 / 60 / 30 steps, 1 RK3 substep each, no separate start.

**Error.** Reference, period and norm as E.1. Error at 1200 h.

**Cost.** node4205. The raw f counts include separate $f_{heat}$ calls: equal in number to f, recorded as `fheat_calls`.

**Results.**

| M | error at 1200 h | f (+ f_heat) | wall s |
|---|---|---|---|
| 10 | 2.830e-7 | 360 (+360) | 27.2 |
| 20 | 1.096e-6 | 180 (+180) | 14.3 |
| 40 | 4.194e-6 | 90 (+90) | 7.8 |

Split orders: 10→20 = 1.95, 20→40 = 1.94.

Ours (base, E29 K=1200 ladder) at equal error:
- At the split 10× error, ours interpolated between 80× (2.025e-7) and 120× (6.00e-7):
  - base: 1870 f / 321 s, ratio **5.19× f / 11.8× wall** start included; 4.43× / 11.3× scheme steps only;
  - ac: 4.90× / 19.3× (a).
- At the split 20× error: base 37.1× / 90.2× (a).
- The split 40× error lies outside our curve.
- RK3 at $h_{RK3}$ (3.339e-12, 3600 f, 190.9 s) is more accurate than every cell of ours, so there is no equal-error point.

**Verdict.**
- On this window the corrected split is far cheaper at equal error than our base at 80–200×.
- No lane verdict was written after 16:30.

---

## E.4 Taylor–Green 128³ long window K = 2400 h_RK3, 200–600× (lane A1, E29)

**Goal.** The step ceiling of base, ac and ack1 beyond 200× (acoustic CFL 3.6–10.7).

**What it does.** As E.1 on the window $t_0\to t_0+2400h$, with the case's own RK3 h/4 reference (`REF|E29_TGV128L`). The arms are base / ac / ack1.

**Equations.** As E.1.

**Case and grid.** As E.1.

**Time steps.**

| M | Δt | acoustic CFL | planned scheme steps after the RK3 interval |
|---|---|---|---|
| 200 | 2.0400e-2 | 3.56 | 11 |
| 300 | 3.0600e-2 | 5.34 | 7 |
| 400 | 4.0800e-2 | 7.12 | 5 |
| 600 | 6.1200e-2 | 10.7 | 3 |

**Simulation time.** $t_0=1.2000250\to T=1.4448233$. RK3 start interval of M substeps (3M + 3 f).

**Error.**
- RK3 at $h_{RK3}$ on this window: 3.066e-12.
- Every cell below failed at its first scheme step, so the only valid error is the start interval's (≈ 4e-12).
- The rejected iterate's error is recorded in the entry but is not quoted (D1).

**Cost.** mit_preemptable, node4503 (GPU model not recorded in the entry).

**Results.** Every cell **FAILED its first scheme step** (j = 2). The 200× base, landed before 16:00, failed at step 10 after 8 accepted steps; its last valid error is 1.034e-6 at 1800 h.

| M | arm | fail reason | passes (all inner-capped) | floor ‖G‖/‖G0‖ | guard refusals | f start + steps | wall s start + steps |
|---|---|---|---|---|---|---|---|
| 200 | ac (already local) | pass cap 10 | 10 | (final 0.135) | 0 | 603 + 2022 | 32.1 + 783.1 |
| 200 | ack1 | floor | 2 | 0.517 | 1 | 603 + 406 | 32.1 + 85.1 |
| 300 | base | floor | 5 | 0.111 | 0 | 903 + 1012 | 48.0 + 218.6 |
| 300 | ac | floor | 2 | 0.466 | 1 | 903 + 406 | 48.0 + 162.6 |
| 300 | ack1 | floor | 2 | 0.470 | 1 | 903 + 406 | 48.0 + 88.7 |
| 400 | base | floor | 3 | 0.344 | 0 | 1203 + 608 | 64.0 + 133.6 |
| 400 | ac | floor | 3 | 0.501 | 1 | 1203 + 608 | 64.0 + 239.9 |
| 400 | ack1 | floor | 3 | 0.516 | 0 | 1203 + 608 | 64.0 + 136.2 |
| 600 | base | floor | 2 | 0.618 | 1 | 1803 + 406 | 95.8 + 95.3 |
| 600 | ac | floor | 3 | 0.568 | 1 | 1803 + 608 | 95.9 + 254.0 |
| 600 | ack1 | floor | 3 | 0.556 | 2 | 1803 + 608 | 95.9 + 139.9 |

Consistency checks:
- The 200× ac and ack1 cells here have the same first step as the K = 1200 cells of E.1. Their recorded rejected-iterate errors agree to all digits (1.217e-5 and 8.285e-5), as deterministic reductions require.

**Verdict.**
- Neither heat-only nor acoustic preconditioning sustains Taylor–Green 128³ at ≥ 300×. The first scheme step fails on the Newton floor with every pass inner-capped.
- The sustained ceiling on this base is below 200× (base fails at step 10 on this window).
- No lane verdict was written after 16:30.

---

## E.5 Accept-tolerance arms, Taylor–Green 128³, 5/10/20× (lane C1)

**Goal.** R1's lever, raised because smooth cases at small M are solve-limited. Does tightening one acceptance clause lower the error at small M?

**What it does.** One change each against `results/GATE_TP` (pe_pfloor + T form, RK3 start, R-gate rule). The code patches the original E15 rule (`c1_gate.accept_install`):
- `C1_tgv_s07`: S0 clause $10^{-6}\to10^{-7}\|G^0\|$;
- `C1_tgv_e1f03`: E1 test factor $0.1\to0.03$.

**Equations.** Step (S), pe_pfloor, R-gate with the one change above.

**Case and grid.** Taylor–Green 128³ ($t_0=1.2000250$), Δx = 1/128.

**Time steps.** 5×: 5.1000e-4. 10×: 1.0200e-3. 20×: 2.0400e-3. Acoustic CFL 0.089 / 0.18 / 0.36.

**Simulation time.** $t_0\to t_0+400h=1.2408247$. RK3 start interval + 79 / 39 / 19 scheme steps.

**Error.**
- Reference: E17's certified linear-weight RK3 h/4 (re-used via E26).
- Error at 400 h; norm E.0.3. Production order.

**Cost.** node3402, mit_normal_gpu.

**Results.**

| M | arm | error at 400 h | f start + steps | wall s | clauses | GATE_TP baseline (error, f, wall) |
|---|---|---|---|---|---|---|
| 5 | s07 | 3.190e-11 | 18 + 1636 | 180.8 | E1 2, S0 77 | no 5× GATE_TP cell (not recorded) |
| 5 | e1f03 | 3.190e-11 | 18 + 1636 | 181.2 | E1 2, S0 77 | — |
| 10 | s07 | 1.296e-10 | 33 + 1004 | 122.1 | E1 23, S0 16 | 1.296e-10, 1037, 123.5 |
| 10 | e1f03 | 1.296e-10 | 33 + 1004 | 122.8 | E1 1, S0 38 | 1.296e-10, 1037, 123.5 |
| 20 | s07 | 1.590e-9 | 63 + 702 | 96.4 | E1 19 | 1.598e-9, 665, 83.3 |
| 20 | e1f03 | 1.598e-9 | 63 + 602 | 82.9 | E1 2, S0 17 | 1.598e-9, 665, 83.3 |

Recomputed:
- s07 at 20×: f +15 % (765 vs 665), wall +16 %, error −0.5 %.
- Every other cell has the same f and error as its baseline.
- Orders (both arms): 5→10 = 2.02, 10→20 = 3.62 (s07) and 3.62 (e1f03).

**Verdict.**
- Neither clause changes the 128³ Taylor–Green error at 5–20×. These errors are not set by the acceptance tolerance.
- s07 only adds cost at 20×.
- No lane verdict was written (LOG ends 16:11).

---

## E.6 Accept-tolerance arms, Taylor–Green P3 64³ (largest-Mach state), 1/2/5/10× (lane C1)

**Goal.** The same question on E30's Taylor–Green P3 case. That case's 2→5 pair order was anomalous (0.08).

**What it does.** As E.5, against E30 `results/OURS` (the provisional base on this case). `C1_tgvm_s07` and `C1_tgvm_e1f03`. Case definition copied from E30, references from E30's pool.

**Equations.** As E.5.

**Case and grid.**
- Taylor–Green P3 64³ at its largest-Mach state, $t_0=0.3001465$.
- Unit periodic box, Δx = 1/64 = 0.015625.
- IC formula: not recorded in the files read here.

**Time steps.**
- $h_{RK3}=2.73056\text{e-}4$.
- 1×: 2.7306e-4. 2×: 5.4611e-4. 5×: 1.3653e-3. 10×: 2.7306e-3.
- Acoustic CFL and heat |x|max: not recorded.

**Simulation time.** $t_0\to t_0+400h=0.4093691$. RK3 start interval + 399 / 199 / 79 / 39 steps.

**Error.**
- Reference: E30's RK3 h/4 reference, with corrected RK3 order 3.00 and reference error ≈ 4.4e-12 (E30 LOG 15:56).
- Error at 400 h; norm E.0.3.

**Cost.** node3600, mit_preemptable (job 25519608). The baseline ran on node4505.

**Results.**

| M | baseline (E30 OURS): error, f, wall | s07: error, f, wall | e1f03: error, f, wall |
|---|---|---|---|
| 1 | 2.034e-11, 5592, 98.9 | 2.034e-11, 5592, 103.5 | 2.034e-11, 5592, 103.8 |
| 2 | 1.984e-10, 2795, 50.5 | 1.984e-10, 2795, 51.7 | 1.984e-10, 2795, 52.4 |
| 5 | 2.127e-10, 1658, 32.1 | 2.125e-10, 1834, 36.4 | 2.129e-10, 1682, 34.3 |
| 10 | 3.430e-9, 1113, 22.9 | 3.430e-9, 1113, 24.2 | 3.426e-9, 1119, 24.4 |

Recomputed:
- s07 at 5×: f +10.6 %, wall +13 %.
- Pair orders (s07): 1→2 = 3.29, 2→5 = 0.075, 5→10 = 4.01.
- The 1→2 pair is reference-limited per E30.
- Equal-f cells differ in wall by 2–5 %, which is node timing (different nodes).

**Verdict.**
- The 2→5 anomaly is not solve error. Neither tighter S0 nor tighter E1 moves the 2× or 5× error.
- No lane verdict was written.

---

## E.7 One-pass stop-rule diagnostic on the heaters (lane C1)

**Goal.** Decision support for Sanaa, explicitly "not adoptable by C1". If a step may accept after one pass when $\|G_1\|\le10^{-2}\|G^0\|$, what happens to error and cost? Can the strong heater get near 1× the split at equal error?

**What it does.** One change vs `results/C1_ts1` (heater-family default: pe_run + ts1 starter + T form, R-gate rule, no stall2g). `c1_gate.onepass_install`: after pass 1, accept if the true $\|G_1\|\le c_1\|G^0\|$ (finite) with $c_1=10^{-2}$. Every other clause is unchanged.

**Equations.** Step (S) with pe_run; ts1 start; R-gate + the one-pass clause.

**Case and grid.**
- Strong heater 128³ (state H1, $t_0=1.1000020$, $h_{RK3}=2.80206\text{e-}6$).
- Weak heater 128³ (state Q1a, $t_0=0.6000004$, $h_{RK3}=2.30968\text{e-}5$).
- Δx = 1/128.
- IC formulas: not recorded in the files read here.

**Time steps.**
- Strong heater: 90× = 2.5219e-4, 450× = 1.2609e-3, 1000× = 2.8021e-3.
- Weak heater: 90× = 2.0787e-3, 300× = 6.9290e-3.

**Simulation time.**
- Strong heater: $1.1000020\to1.1252205$ (9000 h); 100 / 20 / 9 scheme steps from $t_0$.
- Weak heater: $0.6000004\to0.6623616$ (2700 h); 30 / 9 steps.
- ts1 start = 2 f, included in the counts.

**Error.**
- Reference: E26's own RK3 h/4 references.
- Error at the window end; norm E.0.3.
- Production order.
- Reference error estimates for these cases: not recorded in the files read here.

**Cost.** node3205 (job 25519378, mit_normal_gpu).

**Results.**

| case, M | one-pass: error, f (start + steps), wall s, clauses | C1_ts1 baseline: error, f, wall | Δf, Δwall, Δerror |
|---|---|---|---|
| strong 90× | 1.451e-5, 2 + 401, 57.5, one-pass 100 | 1.418e-5, 718, 93.6 | −44 %, −39 %, +2.3 % |
| strong 450× | 7.120e-5, 2 + 81, 13.5, one-pass 20 | 7.20e-5, 228, 38.1 | −64 %, −65 %, −1.1 % |
| strong 1000× | 1.510e-4, 2 + 77, 15.1, E1 3 / one-pass 5 / floor 1 | 1.514e-4, 164, 33.8 | −52 %, −55 %, −0.3 % |
| weak 90× | 1.006e-4, 2 + 153, 22.1, E1 5 / one-pass 25 | 1.013e-4, 269, 36.6 | −42 %, −40 %, −0.7 % |
| weak 300× | 3.451e-4, 2 + 179, 31.1, E1 8 / floor 1 (no one-pass acceptance) | 3.451e-4, 181, 30.8 | 0 %, +1 %, 0 % |

Production orders, strong heater one-pass: 90→450 = 0.99; 450→1000 = 0.94. That is order ≈ 1, as for every method on the heaters.

Cost at equal error vs the corrected split (o1_cost_equal; split curve = E26 ladder + own maximum):

| cell | split at our error: f / wall | one-pass ratio (a) f / wall | (b) f / wall | C1_ts1 ratio (a) |
|---|---|---|---|---|
| strong 90× | 236 / 21.5 | 1.71 / 2.68 | 1.70 / 2.67 | 3.00 / 4.32 |
| strong 450× | 93 / 11.7 | **0.89 / 1.15** | 0.87 / 1.13 | 2.47 / 3.26 |
| strong 1000× | 60 / 8.8 | 1.32 / 1.71 | 1.29 / 1.68 | 2.75 / 3.84 |
| weak 90× | 56 / 6.3 | 2.75 / 3.54 | 2.72 / 3.49 | 4.80 / 5.86 |
| weak 300× | 23 / 3.5 | 7.79 / 8.87 | 7.70 / 8.80 | 7.79 / 8.80 |

The C1_ts1 column reproduces the lane's 14:31 figures (2.47 / 3.26 at 450×; 4.80 / 5.86 weak 90×): consistency check passed.

**Verdict.**
- One-pass acceptance halves to a third of the strong-heater cost at unchanged end error. It is the first configuration at ≈ 1× the split at equal error (strong heater 450×: 0.89× f, 1.15× wall).
- It is a stop-rule change: it skips updates that the step log puts at ~1–7× the step error estimate (folder `why`). It needs Sanaa's ruling.
- No lane verdict was written.

---

## E.8 Adopted heater base measured whole, and heat-CG 1e-4 on it (lane C1; landed 16:01–16:13, already local)

**Goal.** Cost at equal error and ceilings of the adopted heater base: pe_run + ts1 + T-form 6c + stall2g + band. Then one change: heat-CG $\tau_{cg}=10^{-4}$.

**What it does.**
- `results/C1_hb` = the adopted heater base.
- `results/C1_hb_cg4` = the same with `cfg.tau_cg = 1e-4`.

**Equations.** Step (S) with pe_run; ts1; R-gate with stall2g; heat CG $10^{-3}$ (C1_hb) or $10^{-4}$ (cg4).

**Case and grid.** As E.7.

**Time steps.**
- Strong heater 90 / 450 / 1000 / 1500× = 2.5219e-4 / 1.2609e-3 / 2.8021e-3 / 4.2031e-3.
- Weak heater 90 / 300 / 540× = 2.0787e-3 / 6.9290e-3 / 1.2472e-2.

**Simulation time.** As E.7 (9000 h / 2700 h), ts1 start of 2 f.

**Error.** As E.7.

**Cost.** node3205 (job 25518542).

**Results** (cells written after 16:00 are marked †; the rest landed 15:54–16:00):

| case, M | C1_hb: error, f, wall | C1_hb_cg4: error, f, wall |
|---|---|---|
| strong 90× † | 1.418e-5, 718, 95.3 | — |
| strong 450× | 7.20e-5, 228, 38.5 | 7.202e-5, 203, 34.9 † |
| strong 1000× | 1.514e-4, 164, 34.2 | 1.517e-4, 133, 27.5 † |
| strong 1500× | 2.352e-4, 136, 33.9 | 2.360e-4, 110, 28.0 † |
| weak 90× † | 1.012e-4, 274, 38.0 | — |
| weak 300× † | 3.455e-4, 184, 31.5 | 3.456e-4, 181, 32.8 † |
| weak 540× † | 5.999e-4, 182, 36.9 | 5.992e-4, 200, 42.9 † |

Recomputed equal-error ratios vs the split for C1_hb, start included: strong 450× 2.47 / 3.29, 1000× 2.75 / 3.87, 1500× 2.96 / 4.48, 90× 3.00 / 4.40, weak 90× 4.89 / 6.08, weak 300× 7.92 / 8.99. These agree with the lane LOG at 16:11 for the strong heater.

cg4 vs C1_hb:
- strong heater 450 / 1000 / 1500×: f −11 / −19 / −19 %, wall −9 / −20 / −17 %;
- weak heater 300 / 540×: f −2 / +10 %, wall +4 / +16 %.

**Verdict.**
- Lane, 16:11: the adopted base is bit-identical to C1_ts1 where there is no stall. It lifts the ceilings to strong 1500 h and weak 540 h.
- The cg4-on-base results were never assessed by the lane. My reading: mixed (cheaper on the strong heater, dearer on the weak heater), so the default stays 1e-3.

---

## E.9 FFT-preconditioned heat CG, hot bump 500 Δt_cond (lane C1; landed 16:13, already local)

**Goal.** Wall lever: does a diagonally scaled FFT preconditioner for the frozen-κ heat CG beat Jacobi?

**What it does.** One change vs `results/C1_pf_tsr`: `heat_pc = "fft"`. COCG with $M^{-1}=W_h^{-1}A^{-1}W_h^{-1}$:
- $A$ is the constant-coefficient operator at mean face κ / mean D (its Fourier symbol);
- $W_h=\sqrt{{\rm diag}\,S/{\rm diag}\,A}$;
- tolerance 1e-3; factors and Richardson unchanged (`c1_gate.py` docstring and LOG 16:11).

**Equations.** Step (S) with pe_pfloor; tsr start ($h_r=8\Delta t_{cond}$); R-gate (arm ii5g, start from $u_n$).

**Case and grid.**
- Hot conduction bump 64³ (state HOTCOND, $t_0=0$), Δx = 1/64.
- IC formula: not recorded here.

**Time steps.** $\Delta t=500\,\Delta t_{cond}=1.6152\text{e-}5$ ($\Delta t_{cond}=3.23048\text{e-}8$).

**Simulation time.** $0\to31\cdot500\,\Delta t_{cond}=5.007\text{e-}4$. Ramp start over the first interval, then 30 scheme steps.

**Error.**
- Reference: E26 hot-bump RK3 h/4 reference.
- Error at $15500\,\Delta t_{cond}$; norm E.0.3.

**Cost.** node4505 (job 25520711).

**Results.**

| arm | error | f start + steps | wall s |
|---|---|---|---|
| FFT-PC | 3.592e-5 | 115 + 328 = 443 | 3.8 + 9.6 = 13.4 |
| Jacobi (C1_pf_tsr) | 3.594e-5 | 117 + 338 = 455 | 3.5 + 9.4 = 12.9 |

Recomputed: f −2.6 %, wall +3.9 %.

**Verdict.**
- No gain on this mild case.
- The heater and Taylor–Green FFT arms (`C1_hb_fft`, `C1_tgv_fft`) never ran.

---

## E.10 Provisional base + stall2g: identity, replica and ceiling cells (lane O2, entries "P2")

**Goal.**
- Confirm that stall2g changes nothing on the provisional base where there is no stall.
- Find each case's step ceiling on that base.

**What it does.** `o2_cg.py` entries `P2|<case>|x<M>|stall2g`:
- `GATE_TP` configuration (pe_pfloor, T-form 6c, RK3 start, deterministic reductions, band);
- one change: the stop rule becomes stall2g;
- `stall2gr2` = an identical replica in a second process.

**Equations.** Step (S) with pe_pfloor; RK3 start; R-gate with stall2g.

**Case and grid.**
- Strong heater 128³ and weak heater 128³ (Δx = 1/128; as in E.7).
- Hot bump 64³ (Δx = 1/64; as in E.9; arm ii5g, $u^0=u_n$).
- Taylor–Green 128³ (as in E.5).

**Time steps.** See the table (Δt = M h_RK3).

**Simulation time.**
- Window ends: strong heater 9000 h; weak heater 2700 h (2400 h at 400×); hot bump $31M\,\Delta t_{cond}$; Taylor–Green 300 h at 150× and 400 h at 200×.
- RK3 start interval included (3M + 3 f).

**Error.** E26 references (Taylor–Green: E17); norm E.0.3. Error at the window end; failed cells give the last valid error.

**Cost.** mit_normal_gpu (ceiling jobs 25520738–46, nodes 3207 / 3402 / 3500 / 3510) or mit_preemptable (chain B 25508753, node4506).

**Results.**

| case, M, Δt | status | steps | error (end, or last valid) | f start + steps | wall s start + steps | GATE_TP (no stall2g) |
|---|---|---|---|---|---|---|
| strong 1000×, 2.8021e-3 | ok | 8/8 | 1.434e-4 | 3003 + 222 | 160.0 + 85.2 | FAILED step 1 (floor) |
| strong 1500×, 4.2031e-3 | ok | 5/5 | 2.164e-4 | 4503 + 115 | 239.9 + 46.3 | — |
| strong 1500× replica | ok | 5/5 | 2.164e-4 | 4503 + 115 | 240.0 + 46.3 | (bit-identical to the first: same error, f, passes) |
| strong 2250×, 6.3046e-3 | FAILED step 3 (floor 1.33e-3‖G0‖, band rescue failed) | 2 accepted | 2.317e-4 at 6750 h | 6753 + 211 | 359.8 + 122.9 | — |
| weak 300×, 6.9290e-3 | ok | 8/8 | 3.372e-4 | 903 + 170 | 48.2 + 39.4 | ok 3.369e-4, 903 + 146 |
| weak 400×, 9.2387e-3 | ok | 5/5 | 4.193e-4 (2400 h) | 1203 + 113 | 64.1 + 28.8 | FAILED step 1 (floor) |
| weak 540×, 1.2472e-2 | ok | 4/4 | 5.659e-4 | 1623 + 170 | 86.5 + 49.2 | — |
| weak 540× replica | ok | 4/4 | 5.659e-4 | 1623 + 170 | 86.5 + 49.1 | (identical) |
| weak 675×, 1.5590e-2 | FAILED step 1 (pass cap 10) | 0 | none valid (no checkpoint at 675 h) | 2028 + 56 | 108.1 + 15.8 | — |
| weak 900×, 2.0787e-2 | FAILED step 1 (pass cap 10) | 0 | 3.49e-7 (start, 900 h) | 2703 + 72 | 144.0 + 24.7 | — |
| hot bump 200×, 6.4610e-6 | ok | 30/30 | 1.473e-5 | 603 + 312 | 3.8 + 7.9 | ok 1.473e-5, 603 + 312 (identical) |
| hot bump 1000×, 3.2305e-5 | ok | 30/30 | 4.526e-5 | 3003 + 365 | 18.8 + 11.6 | ok 4.526e-5, 3003 + 365 (identical) |
| hot bump 3000×, 9.6914e-5 | FAILED step 2 (pass cap 10) | 1 accepted | 8.63e-4 at 6000 Δt_cond | 9003 + 139 | 56.4 + 9.4 | FAILED step 2 (identical record) |
| Taylor–Green 150×, 1.5300e-2 | ok | 1/1 | 8.774e-7 (300 h) | 453 + 600 | 24.1 + 117.7 | identical |
| Taylor–Green 200×, 2.0400e-2 | ok | 1/1 | 1.479e-6 (400 h) | 603 + 1416 | 32.1 + 279.5 | identical |

Consistency checks:
- Every cell without a stall reproduces GATE_TP exactly.
- Weak heater 300× differs (146 → 170 step f; floor clauses 2 → 1) because GATE_TP had floor acceptances, i.e. stalls, which stall2g defers by definition. Error +0.1 %.
- Replicas are bit-identical.
- The Taylor–Green 150×/200× cells have only one scheme step. Per the E26 rule they are excluded from order fits.

**Verdict.** Ceilings on the provisional base with stall2g and the RK3 start:
- strong heater [1500 h, 2250 h);
- weak heater [540 h, 675 h);
- hot bump [1000, 3000) Δt_cond (unchanged by stall2g).

These are the RK3-start numbers. With the cheap starters see E.8 (C1_hb). The lane wrote no verdict for these cells after 16:30.

---

## E.11 Heat-CG tolerance 1e-5 on the provisional base (lane O2, entries "PC")

**Goal.** Is a tighter heat-CG tolerance inside the 6c factors a cost or stability lever on the provisional base?

**What it does.** One change vs `GATE_TP` (R-gate rule, no stall2g): `F.P.NEW.tau_cg` = 1e-5 instead of 1e-3. The predictor CG is unchanged.

**Equations.** Step (S), pe_pfloor; RK3 start; R-gate.

**Case and grid.** Strong and weak heater 128³, Δx = 1/128.

**Time steps.**
- Weak heater 50 / 90 / 300 / 400× = 1.1548e-3 / 2.0787e-3 / 6.9290e-3 / 9.2387e-3.
- Strong heater 90 / 450 / 1000× = 2.5219e-4 / 1.2609e-3 / 2.8021e-3.

**Simulation time.** As E.10.

**Error.** As E.10.

**Cost.** node4506, mit_preemptable (chain B 25508753).

**Results.**

| case, M | PC 1e-5: status, error, f steps, wall steps | GATE_TP (1e-3): status, error, f steps, wall steps |
|---|---|---|
| weak 50× | ok, 5.747e-5, 426, 75.5 | ok, 5.747e-5, 422, 65.6 |
| weak 90× | ok, 1.005e-4, 252, 48.8 | ok, 1.005e-4, 251, 42.4 |
| weak 300× | ok, 3.365e-4, 139, 40.3 | ok, 3.369e-4, 146, 33.8 |
| weak 400× | FAILED step 1 (floor), last valid 2.23e-7 (start) | FAILED step 1 (floor) |
| strong 90× | ok, 1.418e-5, 706, 124.2 | ok, 1.418e-5, 704, 110.0 |
| strong 450× | **FAILED step 6, non-finite**; last valid 3.455e-5 at 2700 h | ok, 7.052e-5, 209, 49.9 |
| strong 1000× | ok, 1.434e-4, 118, 43.3 | FAILED step 1 (floor) |

Recomputed:
- Wall per scheme steps is +13 % to +19 % where both complete.
- Strong 1000× completes with the same error as P2 stall2g (1.434e-4) and fewer step f (118 vs 222).

**Verdict.**
- Mixed and not adoptable. It rescues strong 1000× but breaks strong 450× (non-finite at step 6).
- It costs more wall everywhere it completes.
- This agrees with C1's 1e-4 / 1e-5 findings (E27 LOG 15:41, 16:11).
- No lane verdict was written.

---

## E.12 Long Taylor–Green window: reference and 300–800× ladder on the provisional base + stall2g (lane O2, "TR" / "TL")

**Goal.** Taylor–Green step ceiling beyond 200× on the provisional base with stall2g, on a window long enough for several steps.

**What it does.**
- `TR|TGVL_128L|ref|h4`: RK3 at $h_{RK3}/4$ from $u_0$ over 1600 h, states saved at every 100 h. Self-check: the 400 h state must equal E17's certified h/4 file.
- `TL|TGVL_128L|x<M>|stall2g`: the P2 configuration on that window.

**Equations.** Reference: SSP-RK3. Cells: step (S), pe_pfloor, RK3 start, R-gate + stall2g.

**Case and grid.** Taylor–Green 128³, Δx = 1/128.

**Time steps.**
- Reference Δt = 2.5500e-5 (h/4), 6400 steps.
- Cells: 300 / 400 / 600 / 800× = 3.0600e-2 / 4.0800e-2 / 6.1200e-2 / 8.1599e-2.
- Acoustic CFL 5.34 / 7.12 / 10.7 / 14.2 (0.017803 per h_RK3).

**Simulation time.**
- Reference: $1.2000250\to1.3632238$.
- Cell window ends $T_M=\lfloor1600/M\rfloor M$: 1500 / 1600 / 1200 / 1600 h. Planned 4 / 3 / 1 / 1 scheme steps after the RK3 interval.

**Error.**
- Against TR (own reference). Self-check max relative difference vs E17 at 400 h = **0.0** (bitwise).
- Norm E.0.3.

**Cost.**
- TR: 544.1 s on node3408 (job 25520747).
- TL 300/400/600: node4507 (job 25536146). TL 800: node4104 (job 25520751).

**Results.** Every cell **FAILED its first scheme step** on the floor, with every pass inner-capped:

| M | passes | floor ‖G‖/‖G0‖ | f start + steps | wall s start + steps | last valid error (start) |
|---|---|---|---|---|---|
| 300 | 6 | 0.103 | 903 + 1214 | 47.9 + 259.8 | 4.0e-12 |
| 400 | 4 | 0.330 | 1203 + 810 | 63.9 + 175.2 | 4.1e-12 |
| 600 | 3 | 0.613 | 1803 + 608 | 95.7 + 138.0 | 3.9e-12 |
| 800 | 3 | 0.748 | 2403 + 608 | 127.4 + 145.6 | 3.7e-12 |

Consistency check: E29's base cells at 300/400/600× (E.4) are the same first step without stall2g and also fail on the floor. stall2g adds one pass at 300× (5 → 6) and leaves the outcome unchanged.

**Verdict.**
- Taylor–Green 128³ does not run at ≥ 300× on the provisional base, with or without stall2g.
- With E.4, the sustained ceiling is < 200×.
- No lane verdict was written.

---

## E.13 Limiter-freeze candidate (s2gfz) on the weak heater: full marches 10×/20× and replays (lane O2, "MARCH" / "REP")

**Goal.** Does freezing the positivity-limiter mask after a stalled pass break the limiter 2-cycle that ends the weak-heater marches at step 122 (20×) and step 198 (10×)?

**What it does.**
- Full marches with the arm installed in every step: `s2gfz` vs its one-change comparator `stall2g` alone.
- Replays of single saved steps.
- `s2gfz` (`o2_stall.install_arm`): stall2g, plus the following. When a pass stalls ($\|G_k\|\ge0.9\|G_{k-1}\|$) and its iterate changed the limiter mask, ONE mask (the union of the previous and current decisions) is applied to every later f call of that step. The accepted state is then re-evaluated with the true f ("unfrozen check", logged).

**Equations.** Step (S) with the **running** weights (no swap); RK3 start; gate configuration (arm g: items 1+3+5, $\tau_{in}$ 3e-2, guard 1e-3, band); stall2g ± freeze. The replay x20pe uses pe_run.

**Case and grid.** Weak heater 128³, Δx = 1/128.

**Time steps.** 10×: 2.3097e-4. 20×: 4.6194e-4.

**Simulation time.** Planned $t_0\to t_0+2700h$: 269 scheme steps (10×) or 134 (20×) after the RK3 interval.

**Error.** E26 weak-heater reference; norm E.0.3. Last valid checkpoint before the failed step.

**Cost.**
- s2gfz marches: node3402, mit_normal_gpu (jobs 25520735 / 25520736).
- stall2g marches: node4503, mit_preemptable (job 25508752).

**Results.**

| march | outcome | accepted steps | last valid error | f start + steps | wall s steps | freeze events |
|---|---|---|---|---|---|---|
| 20× stall2g | FAILED step 122 (floor) | 120 | 2.155e-5 at 2400 h | 63 + 971 | 118.5 | — |
| 20× s2gfz | step 122 **accepted** (freeze at pass 1, 9 frozen calls, E1; unfrozen check 0.57 %), then FAILED step 123 (floor) | 121 | 2.155e-5 at 2400 h | 63 + 984 | 118.9 | 1 |
| 10× stall2g | FAILED step 198 (floor) | 196 | 1.017e-5 at 1900 h | 33 + 1382 | 155.6 | — |
| 10× s2gfz | FAILED step 198 (freeze armed at pass 1, 3 frozen calls; floor remains) | 196 | 1.017e-5 at 1900 h | 33 + 1382 | 154.2 | 1 |

Replays (single step from the saved history):
- **10× step 198, s2gfz:** FAIL (floor). $\|G\|$: 2.00e-6 → 8.71e-7 → 8.69e-7 → 8.69e-7, i.e. floor 0.434‖G0‖. Pass 1 released 48 limited faces; there were no further mask changes.
- **20× step 19 with pe_run, s2gfz:** FAIL by the divergence guard at pass 1 ($\|G_1\|$ = 138‖G0‖). The freeze never armed.

**Verdict.**
- The freeze breaks the 20× step-122 cycle, but the march fails one step later.
- It does nothing at 10× step 198. That floor is not a mask 2-cycle: the mask is stable after pass 1.
- It cannot act on the pe_run step-19 divergence.
- The candidate does not extend the weak-heater marches.
- No lane verdict was written.

---

## E.14 Limiter-freeze candidate on R1's blast 64³ at 1× (lane O2, "O2V")

**Goal.** R1's blast at 1× fails at step 12: 48 faces newly limited, then a 2-cycle at 0.30‖G0‖. Does the freeze let the march complete?

**What it does.**
- `o2_e30.py` is a read-only wrapper of E30's driver.
- Blast-family configuration: pe_pfloor, T-form 6c, chord rebuilt every pass (arm b), E1 + guard $c=10^{-2}$, band.
- The freeze (s2gfz) is armed in every step.
- R1's own RK3 h/4 reference.

**Equations.** Step (S), pe_pfloor; RK3 start; R-gate with $c=10^{-2}$ + stall2g + freeze.

**Case and grid.**
- Shocked blast 64³ (state B2, $t_0=0.5020681$, $h_{RK3}=4.33369\text{e-}3$, heat-limited; Mach 1.2 maximum per the E30 spec).
- Δx = 1/64.

**Time steps.** 1× = 4.3337e-3.

**Simulation time.** $t_0\to t_0+400h=2.2355432$. 1 RK3 step + 399 scheme steps.

**Error.**
- R1's reference: **not converged.** The corrected RK3 order is 0.17 and the reference error is ≈ 4e-4 (E30 LOG 15:56). Every blast error is withdrawn.
- The recorded end error (1.662e-4) is below the reference error and is **not** a result.

**Cost.** node3402, mit_normal_gpu (job 25520737). 6 + 5896 = 5902 f; 0.05 + 102.1 = 102.2 s.

**Results.**
- **Completed 399/399 steps**: every step accepted by E1, 0 guard refusals, max accepted ‖G‖/‖G0‖ 8.1e-3, 831 passes, 1718 inner iterations.
- Freeze events at steps 12, 74, 144, 252, each accepted by E1. Unfrozen-check relative differences: 1.96 %, 1.61 %, 1.36 %, 0.92 %.
- The comparator `O2V|B2_64|x1|stall2g` did not run, so the freeze's effect is not isolated from stall2g's. R1's base cell (no stall2g) fails at step 12.

**Verdict.**
- Robustness: with the freeze the 1× blast march completes.
- Caveat (as recorded at item 14 of PartBprime_findings): an accepted frozen step solves the step with faces limited that the true limiter would not limit there; the true-f residual differs by up to 2 %.
- No accuracy statement is possible (reference not converged).
- No lane verdict was written.

---

## E.15 Stable quartic-data blend θ = 0.7, 3D check, Taylor–Green 128³ 5/10/20× (lane O2, group S7)

**Goal.** In the scalar model and in 1D, the blend $W=0.7\,W_{quartic}+0.3\,W_{cubic}$ is stable and 3.6–10× more accurate than the cubic. Does that hold in 3D?

**What it does.**
- The quartic data use $\dot N_n$: exact φ-weights by Krylov (`o2_krylov5.py`, unmultiplied form).
- Developed start: the march begins at the reference state at $t_0+100h$ (c100).
- Converged solve `dconv`: accept at $\|d_k\|\le10^{-12}$, or stalled $\|d_k\|\le10^{-9}$ with $\|d_k\|\ge0.5\|d_{k-1}\|$; pass cap 15.
- Krylov tolerance $10^{-12}$ (`kt12`).
- Diagnostic only.

**Equations.**
$$u-\Delta t\,W_1(X)N(u)-\Delta t^2W_d(X)\dot N(u)=e^Xu_n+\Delta t\,W_n(X)N_n+\Delta t\,W_m(X)N_{n-1}+\Delta t^2W_{dn}(X)\dot N_n,$$
- $W=\sum_{k=0}^4c_k\,k!\,\varphi_{k+1}(X)$ for the quartic basis on nodes $(N_{n-1},N_n,\dot N_n,N_{n+1},\dot N_{n+1})$, blended θ = 0.7 with the cubic Hermite weights;
- $\dot N_n=J(u_n)f_n-Lf_n$ by a central FD product (2 f per step, declared).

**Case and grid.** Taylor–Green 128³, Δx = 1/128.

**Time steps.** 5×: 5.1000e-4. 10×: 1.0200e-3. 20×: 2.0400e-3.

**Simulation time.** $t_0+100h\to t_0+400h$ ($1.2102249\to1.2408247$). RK3 start interval + 59 / 29 / 14 steps.

**Error.**
- Reference: E17 certified h/4. Error at 400 h; norm E.0.3.
- Scheme order (converged solve).
- Comparators (PartBprime_findings item 13): exact cubic weights in the same setting, 9.022e-11 / 1.209e-9 at 10 / 20×; full quartic θ = 1 (unstable in the scalar model), 7.19e-12 / 3.63e-11 / 1.75e-10 at 5 / 10 / 20×.

**Cost.** node4504, mit_preemptable (job 25538580), wall 487 / 420 / 495 s of steps. f steps 1740 / 1044 / 762 (+18 / 33 / 63 start). Krylov weights: this is not a production cost.

**Results.**

| M | θ = 0.7 error | exact cubic | ratio cubic / blend | θ = 1 |
|---|---|---|---|---|
| 5 | 7.401e-12 | not recorded | — | 7.19e-12 |
| 10 | 3.989e-11 | 9.022e-11 | 2.26 | 3.63e-11 |
| 20 | 3.870e-10 | 1.209e-9 | 3.12 | 1.75e-10 |

Scheme orders of the blend: 5→10 = 2.43, 10→20 = 3.28.

**Verdict.**
- The blend is 2.3–3.1× more accurate than the cubic in 3D at 10–20×, less than the 1D gain (3.5–10×).
- Its 5× error equals the θ = 1 value (7.2–7.4e-12), so the 5→10 order (2.43) is probably floor-affected. The source of that floor is not established.
- No lane verdict was written.

---

## E.16 Oracle placement of L (Lref1), Taylor–Green 128³ 10× (lane O2, group S2)

**Goal.** Does the point at which L is frozen limit the order? $L$ is otherwise at $u_n$. The oracle puts it at the reference $u_{ref}(t_{n+1})$.

**What it does.** dconv (as E.15) + $L$ rebuilt at $u_{ref}(t_{n+1})$ for the history, right side, residual, slope and chord. The preconditioner stays at $u_n$. Weights pe_run ("pe").

**Equations.** Step (S) with pe_run and $L=L(u_{ref}(t_{n+1}))$.

**Case and grid.** Taylor–Green 128³, Δx = 1/128.

**Time steps.** 10× = 1.0200e-3.

**Simulation time.** $t_0+100h\to t_0+400h$; RK3 start interval + 29 steps.

**Error.** E17 reference; error at 400 h; scheme norm.

**Cost.** node4506, mit_preemptable (job 25536217): 33 + 1138 f, 107.2 s of steps.

**Results.** 9.031e-11. Earlier comparators (O2_tables): $L(u_n)$ 9.031e-11; $L$ at the midpoint 9.031e-11; $L$ at the predictor 9.030e-11.

**Verdict.**
- L placement has no effect, even at the oracle location.
- This closes the L-placement hypothesis of Part B′.
- No lane verdict was written.

---

## E.17 Resolution check: Taylor–Green 64³, pe vs rat, from t0 and from the developed start (lane O2, group S64)

**Goal.** Does the order loss at 128³ depend on resolution or on the start?

**What it does.** E26 cells with the production stop rule ("base"):
- `pe` (pe_run weights) vs `rat` (running rational weights) from $u_0$ (c0);
- `pe` from the reference state at $t_0+40h$ (c40).

**Equations.** Step (S); R-gate (production, Taylor–Green arm gt); RK3 start.

**Case and grid.**
- Taylor–Green 64³ ($t_0=1.2000025$, $h_{RK3}=4.08015\text{e-}4$), Δx = 1/64.
- E26's own reference.

**Time steps.** 5×: 2.0401e-3. 10×: 4.0802e-3. 20×: 8.1603e-3.

**Simulation time.** To $t_0+200h=1.2816055$. From $t_0$ (c0) or from $t_0+40h$ (c40); RK3 start interval included.

**Error.**
- E26 TGVL_64 reference (reference error estimate: not recorded in these files).
- Error at 200 h; norm E.0.3. Production order.

**Cost.** node4503, mit_preemptable (job 25535318).

**Results.**

| start, weights | 5× | 10× | 20× | order 5→10 | order 10→20 | f steps 5/10/20× | wall s steps |
|---|---|---|---|---|---|---|---|
| c0, pe | 2.083e-9 | 8.210e-9 | 1.111e-7 | 1.98 | 3.76 | 870 / 608 / 342 | 14.5 / 11.0 / 6.7 |
| c0, rat | 9.572e-9 | 6.417e-8 | 2.795e-7 | 2.75 | 2.12 | 854 / 606 / 336 | 14.1 / 10.8 / 6.6 |
| c40, pe | 2.109e-9 | 7.546e-9 | 9.041e-8 | 1.84 | 3.58 | 670 / 480 / 250 | 11.2 / 8.5 / 4.9 |

At equal Δt (2.04e-3), 64³ at 5× gives 2.08e-9, the same magnitude as 128³ at 20× with the pe converged solve (1.593e-9, O2_tables).

**Verdict.**
- pe beats rat by 2.5–7.8× at 64³.
- The pattern is the same as at 128³ (low 5→10 order, ≈ 3.6–3.8 at 10→20) and does not depend on the start.
- These are production-rule cells, so the 5× values may include solve error.
- No lane verdict was written.

---

## E.18 Kelvin–Helmholtz 64³ (largest-Mach state): ladder and comparators (lane R1, E30)

**Goal.** E30 breadth: does the provisional base run on KH at its largest Mach? What are its ceiling and order, and what does it cost at equal error vs RK3 and the corrected split?

**What it does.** E30 entries (E26 cell code via `o1_gate.run_new_gate`, E30 adds only the case):
- NEW (ours, arm gt) at M ∈ {1, 2, 5, 10, 20, 50, 100};
- REF (RK3 h/4; landed before 16:00);
- RK3 at h; RK3 at h/2;
- SPL (split) ladder; SPLF (the split at its own largest stable step).

**Equations.**
- Ours: step (S), pe_pfloor, T-form 6c, R-gate (stall2g not in this configuration, config note "stall2 not adopted at 13:45"), RK3 start.
- Split: as E.3.

**Case and grid.**
- KH (P3 KH, ΔU = 1, κ0 = 3e-3 per the E30 spec), state "KHm" at $t_0=0.3000022$.
- 64³, Δx = 1/64.
- Family Taylor–Green configuration, guard 1e-3.

**Time steps.** $h_{RK3}=1.12668\text{e-}4$. 1 / 2 / 5 / 10 / 20 / 50 / 100× = 1.1267e-4 / 2.2534e-4 / 5.6334e-4 / 1.1267e-3 / 2.2534e-3 / 5.6334e-3 / 1.1267e-2. Acoustic CFL and heat |x|max: not recorded.

**Simulation time.** $t_0\to t_0+400h=0.3450695$. RK3 start interval (3M + 3 f) + 399 / 199 / 79 / 39 / 19 / 7 / 3 scheme steps.

**Error.**
- Own RK3 h/4 reference.
- Reference check, recomputed: $R=e_{RK3}(h)/e_{RK3}(h/2)=4.317\text{e-}9/8.759\text{e-}10=4.93$. Corrected RK3 order $p=\log_2(R-1)=1.97$. Reference error $\approx e(h/2)/(2^p-1)=2.99\text{e-}10$.
- All our errors are ≥ 36× above it, so they are measurable by E30's 10× criterion.
- Error at 400 h; norm E.0.3. Production order.

**Cost.** mit_normal_gpu, NVIDIA L40S (nodes 4108 / 3503 / 3509 / 3406 / 3510).

**Results (ours).**

| M | status | error at 400 h | f start + steps | wall s total | clauses / guard refusals | pair order to next |
|---|---|---|---|---|---|---|
| 1 (landed 15:29) | ok | 1.083e-8 | 6 + 5586 | 99.4 | E1 110, S0 289 / 0 | 2.04 |
| 2 | ok | 4.449e-8 | 9 + 2786 | 50.6 | E1 1, S0 198 / 0 | 1.62 |
| 5 | ok | 1.963e-7 | 18 + 1370 | 25.8 | E1 79 / 0 | 1.64 |
| 10 | ok | 6.125e-7 | 33 + 750 | 15.5 | E1 39 / 0 | 1.33 |
| 20 | ok | 1.537e-6 | 63 + 418 | 9.7 | E1 19 / 0 | 3.22 |
| 50 | ok | 2.931e-5 | 153 + 322 | 9.5 | E1 7 / 6 | 3.58 |
| 100 | ok | 3.505e-4 | 303 + 432 | 18.7 | E1 3 / 1 | — |

**Comparators.**

| method | error at 400 h | f | wall s |
|---|---|---|---|
| RK3 at h | 4.317e-9 | 1200 | 7.6 |
| RK3 at h/2 | 8.759e-10 | 2400 | — |
| split 1× / 2× / 5× / 10× / 20× / 50× | 8.943e-7 / 3.577e-6 / 2.249e-5 / 9.020e-5 / 3.555e-4 / 1.980e-3 | 1200 / 600 / 240 / 120 / 60 / 24 | 17.5 / 9.3 / 4.0 / 2.1 / 1.2 / 0.6 |
| split own maximum (57.7 h_RK3, 7 steps) | 2.478e-3 | 21 | 0.4 |
| split 100× | `not_run:ladder_step_exceeds_split_max` | — | — |

Split orders: 2.00 / 2.01 / 2.00 / 1.98 / 1.88.

**Cost at equal error** (o1_cost_equal, ours ÷ split):

| split cell | ours (a) f / wall, ratio | (b) ratio |
|---|---|---|
| 1× (8.94e-7) | 641 / 12.8 s → **0.53 / 0.73** | 0.49 / 0.71 |
| 2× (3.58e-6) | 479 / 9.6 → 0.80 / 1.03 | 0.65 / 0.97 |
| 5× (2.25e-5) | 476 / 9.5 → 1.98 / 2.37 | 1.37 / 2.14 |
| 10× (9.02e-5) | 579 / 12.9 → 4.82 / 6.00 | 3.07 / 5.38 |

Reverse direction: the split at our 20× error costs 915 f / 13.7 s, so ours is 0.53 / 0.71 (a).

RK3 at h (4.3e-9) is more accurate than our whole curve, so there is no equal-error point.

**Verdict.**
- KH at its largest Mach runs to 100× on this ladder, the largest rung (100× = start + 3 steps).
- Production order is 1.3–1.6 for 2–20× and 3.2–3.6 for 20–100×.
- Ours beats the split at equal error at the split's 1× error (0.53× f, 0.73× wall) and near break-even at 2×. It loses at larger steps.
- Our 1× error is 2.5× RK3-at-h's error (same magnitude, the E30 spec check). RK3's corrected order here is 1.97, not 3 (see D4).
- No lane verdict was written for this case.

---

## E.19 Shocked cloud 64³ (late, lowest-stiffness state): reference only (lane R1, E30)

**Goal.** E30 breadth on the late cloud state.

**What it does.** Only `REF|BLOBcr_64` ran: RK3 at $h_{RK3}/4$ over 400 h, 1600 steps, 30.2 s wall, NVIDIA L40S node4106 (job 25533346), status ok.

**Equations.** SSP-RK3, counted linear-weight f, limiters on.

**Case and grid.**
- Mach-2 shock through cold dense blobs (P3 BLOBS_SHOCK cold, per the E30 spec), state "BLOBcr" at $t_0=0.9001001$.
- $h_{RK3}=2.00489\text{e-}4$; 64³, Δx = 1/64.
- Blast family (arm b, guard 1e-2).

**Time steps.** Reference Δt = 5.0122e-5.

**Simulation time.** $0.9001001\to0.9802958$.

**Error.** None computed.

**Cost.** As above.

**Results.**
- The other 7 NEW cells, RK3, RK3 h/2, the 7 SPL cells and SPLF were all recorded as `not_run:prerequisite_REF_None` by chain e30_P (job 25519602) at 19:57:30–19:57:40. The REF entry was recorded at 19:59 by e30_C1 (job 25533346).
- These `not_run` records count as "done", so neither chain re-ran them. e30_C1 reported "remaining 0" at 20:00.

**Verdict.** No result beyond the reference. The cloud's cells need those `not_run` records cleared before any rerun (D3).

---

## E.20 Slab with pressure 64³: u_n start at 50× and 100× (lane R1, E30 VAR)

**Goal.** The slab's 50× and 100× cells failed non-finite at the predictor. Does starting the Newton iteration from $u_n$ (instead of the SBDF2 predictor) rescue them?

**What it does.** `VAR|SLABprm_64|x50|unstart` and `x100|unstart`: one change vs the NEW cell, $u^0=u_n$. The 5× diagnostic arms (armg / frozenlim / limlog / unstart) landed 16:03–16:12, were already local, and were reported by R1 at 16:18.

**Equations.** Step (S), pe_pfloor; RK3 start; R-gate (Taylor–Green family, guard 1e-3).

**Case and grid.**
- Slab with pressure 64³ (state SLABprm, $t_0=0.7204286$, $h_{RK3}=1.22958\text{e-}3$), Δx = 1/64.
- IC formula: not recorded here.

**Time steps.** 50× = 6.1479e-2; 100× = 1.2296e-1.

**Simulation time.** Planned $t_0\to t_0+400h=1.2122603$: RK3 start interval + 7 / 3 steps.

**Error.**
- Reference **not converged** (corrected RK3 order −0.2, E30 LOG 16:18). Robustness only.

**Cost.** NVIDIA L40S node4503 (job 25519602).
- 50×: 153 + 59 f, 1.0 + 1.7 s.
- 100×: 303 + 73 f, 1.9 + 2.2 s.

**Results.**
- 50×: FAILED the first scheme step, non-finite at pass 2. $\|G\|$ 0.179 → 0.0834 → NaN.
- 100×: FAILED the first scheme step, non-finite at pass 1. $\|G\|$ 0.341 → NaN.

**Verdict.**
- The $u_n$ start moves the failure from the predictor into the Newton iteration but does not rescue either step.
- The slab ceiling stays [2×, 5×) (R1, 16:18).

---

## Discrepancies

- **D1 (code, reporting).** The cell code (E15 march via E26/E27/E29/E30) stores an error for the end time of a *failed* step, computed on the rejected final iterate. Examples:
  - P2 strong heater 2250× records 3.02e-4 at 9000 h;
  - long Taylor–Green 600× records 2.43e-3 at 1200 h;
  - weak heater 10× march records 1.053e-5 at 1980 h.
  
  The `errs` dictionaries therefore end one checkpoint past the last accepted state. This part quotes the last valid checkpoint instead. Any table generator that takes the last `errs` key of a failed cell reports a rejected iterate.
- **D2 (labels).** E29 `base_tight` cells record `fail_reason: "pass cap (10) without acceptance"`, but ran with a pass cap of 30 (30 passes logged). The label string is fixed in the cell code.
- **D3 (orchestration).** Chain e30_P wrote `not_run:prerequisite_REF_None` for 17 shocked-cloud (BLOBcr) entries two minutes before the reference was recorded by the other chain. Both chains treat these records as done. The cloud case therefore never ran beyond its reference.
- **D4 (reference quality, observation).** On KH at its largest Mach, RK3's corrected order from $h$ vs $h/2$ is 1.97 (R = 4.93), not ≈ 3 as on the other E30 cases (cloud 3.00, KH lowest-stiffness 2.90, Taylor–Green P3 3.00). The reference error estimate (3.0e-10) still leaves our errors ≥ 36× above it. The low RK3 order itself is unexplained.
- **D5 (step-count convention).** `n_steps_done` in the cell entries counts the failed step. For example, E29 long-window 200× base has `n_steps_done` 9 with the failure at step 10, i.e. 8 accepted steps. The E29 LOG (16:14: "FAILED at step 10 … 9 steps 16781 f, 3401 s") uses the same count; its f (603 + 16178) and wall (32.1 + 3368.7 s) agree with the entry. Readers of "9 steps" should know that only 8 were accepted. Every table in this part gives accepted steps.
- **D6 (no contradiction found).** All recomputed ratios reproduce the lane figures where both exist:
  - C1_ts1 and C1_hb equal-error ratios;
  - P2 identity cells vs GATE_TP;
  - replica bit-identity;
  - the E29 200× first step on K = 1200 vs K = 2400.
