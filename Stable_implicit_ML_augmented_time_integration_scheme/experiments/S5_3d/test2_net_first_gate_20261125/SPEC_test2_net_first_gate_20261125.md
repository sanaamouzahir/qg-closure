# Test 2: the present network trained at the first gate-open iteration (25 Nov 2026)
# DRAFT for Sanaa's approval. Not ruled on. Prepared by the 3-D lane; no job submitted.

One GPU job. It trains the present network on the arm-A records at the first gate-open iteration only and scores it on held-out steps against Test 1's bars. **No solver run, no new data, no change to the present network's code.**

## 1. Purpose

Test 1 (24 Nov) read, in band 0.6–1 at the first gate-open iteration (all cases, medians): r_AA = 0.198 and r_lin = 0.050 on held-out steps. Its section 6 then says:

| Test 1 result | Test 1 reading | What Test 2 does |
|---|---|---|
| r_AA ≤ 0.3 | a network must beat the first Anderson step on the same records | r_AA is the bar |
| r_lin ≤ 0.3 (held-out) | a state-independent filter of the secant pair is enough; the 26 inputs carry the information | train the present network at the first gate-open iteration only |
| a ≤ 1, cos(d_k, d_{k−1}) < 0 | slow mode alternates | the target is not rescaled |

Test 2 answers one question: **does the present network, trained with its own recipe on these records, reach the bar r_AA on held-out steps, and how close does it get to the linear ceiling r_lin?**

## 2. Input

| Item | Value | Source |
|---|---|---|
| Records | the 2,757 first gate-open records of arm A (7 cases); pick "first" in `sel/selected_passes_netoff.csv` | Test 1, section 2 (the same join) |
| Split | fit = steps with index n not divisible by 5 (2,215 records); held-out = n divisible by 5 (542 records) | Test 1, Q8 |
| Records not used | the 1,794 later-iteration records | this spec, section 1 |
| Test 1 columns | r_1, r_10, r_AA, r_AA5, r_lin, r_lin_band, joined by case, N, step and k | `test1_records.csv` of Test 1's run |
| Network | the present network: round-5 champion b8x64_ep20 (unmarked weights sha 01cd5f9e…, zero-mean copy 6ae0b75c…) | `inloop1/round2/stage/champ_r5_b8x64` |

Held-out records per band: 0.4–0.6: 227; 0.6–0.8: 236; 0.8–0.95: 69; 0.95–1: 10 (0.6–1: 315).

- Check before anything else, on 10 records: Test 1's identity check, run with Test 1's own code unchanged (‖u* − u^(k) − d_k‖_S recomputed from the raw states equals ‖s_k ⊙ y_k‖_S to 1e-6 relative). **STOP if it fails.**

## 3. Network inputs and target (unchanged)

| Item | Value | Source |
|---|---|---|
| Architecture | 26 → 8 → 8 → 5, dilations 1, 4, 8, separable 3-D, tanh, tanh, identity; 2,829 parameters | present network |
| Inputs | the 26 channels of the run time, built by the trainer's own `v2_unroll.pass_inputs` from u_k, d_k, d_{k−1}, u_n, the case's κ field, γ, dx, h, dt, k and q_in | v2 trainer |
| q_in | the plain secant ‖d_k‖_S / ‖D_{k−1}‖_S (the run time's `g7_q_in` at a plain history) | rhem3 |
| κ field | from the case's live scheme (one 1-step build per case, as the v2 trainer's workers do) | v2 trainer |
| Target | y_k = e_k / s_k, e_k = u* − u^(k) − d_k, s_k = σ_f max\|d_k\|_f | Part II (3.7), (4.3) |
| Correction | c_k = s_k (ŷ − mean_f ŷ): the run time's zero-mean projection | run time |

- Per record, the code checks that the rebuilt log10 h, log10 σΔt (reads max κ) and log10 C equal the stored ch19–ch21 to 1e-9, that k and log2(dt/h) equal the stored ch23 and ch25, and that the live problem's weights w equal the step file's. **STOP on any failure.**

## 4. Training

| Item | Value | Source |
|---|---|---|
| Loss | L_E = (w_q / w̄) ‖e − c‖²_S / ‖d_k‖²_S, w_q = min(1, max(q_k, 0.01)), w̄ = fit mean of w_q; band term λ = 64 on P_K (e − c), K = 8 | Part II, 4.4; round 5 |
| Training loss projected? | no (plain), as round 5 | round 5 |
| Optimiser | Adam, torch semantics, weight decay 1e-6 | `n2v2_train.fit_overlap` (the present network's trainer, imported unchanged) |
| Batch | 32 | same |
| Learning rate | 2e-4, StepLR every max(E/3, 1) epochs, factor 0.3 | round 5 |
| Epochs E | 20 | round 5 |
| Initialisation | warm from the present network; its normalisation (4 constants, 3 extra inputs, σ) kept | round 5 was warm from round 4 |
| Network kept | the last epoch's weights | round 5's own rule for the champion (il2_last) |
| Seeds | 0, 1, 2 (batch order) | v3 S2: three seeds |

- The held-out loss is computed after every epoch and **logged only**. It never chooses an epoch and never stops the fit (patience is set above E).
- Each seed is trained, scored and reported on its own. **No pooling of seeds.**
- Every setting is written to `provenance.json` per seed.

Second arm, prepared but off by default (Defaults, D2): **F** = the same network from scratch (`v2_net.fresh(seed)`), normalisation fitted on the fit records, learning rate 2e-3 (the present chain's from-scratch rate, round 0), 60 epochs, same loss and band term.

## 5. Quantities per record

All norms are S norms. Every column is computed for each network separately: P (the present network as it is, untrained on these records), W_s0, W_s1, W_s2 (and F_s0–F_s2 if the arm is on).

| # | Quantity | Formula | Reason |
|---|---|---|---|
| T1 | residual of the network | r_net = ‖e − c_net‖ / ‖e‖, c_net with the zero-mean projection | Test 1's residual, same norm, same records |
| T2 | the same without the projection | r_net,unproj | shows what the projection costs |
| T3 | zero-mean floor | ‖mean_f e‖ / ‖e‖ | the part of e no projected correction can remove |
| T4 | error factor | ρ_net = r_net q̂ | Test 1, section 4 |
| T5 | iterations saved by one fire | S_net = ln(1/r_net) / ln(1/q̂) | Test 1, section 4 |
| T6 | Test 1's columns on the same record | r_AA, r_AA5, r_lin, r_lin_band, r_1, r_10 | joined by case, N, step, k |

- Consistency check (STOP if it fails): Test 2's ‖e‖_S and q̂ equal Test 1's on every record to 1e-8 relative. Two codes, one quantity.

## 6. Tables to deliver

`t2_records.csv`: one row per record (fit and held-out): case, N, step, k, split, band, q_k, q̂, the zero-mean floor, Test 1's r_1, r_10, r_AA, r_AA5, r_lin, r_lin_band, and per network r_net, r_net,unproj, ρ_net, S_net.

`t2_by_band.csv`: per network, per split (held-out, fit), per Test 1 band (0.2–0.4, 0.4–0.6, 0.6–0.8, 0.8–0.95, 0.95–1, 1 and above, 0.6–1, all), per case and all cases: record count; first quartile, median and third quartile of r_net, ρ_net, S_net, r_net,unproj; medians of r_AA, r_AA5, r_lin, r_lin_band, r_1, r_10, q̂, the zero-mean floor on the same records; the fraction of records with r_net < r_AA and with r_net < r_lin.

`t2_reading.csv` and one page `TEST2_REPORT.md`: per network, the held-out table by band (all cases), the held-out table by case (band 0.6–1), the fit table by band (the train side of the gap), the training-loss curve ends, and the reading of section 7. No interpretation beyond section 7.

## 7. Reading, fixed in advance

Band = rate 0.6 to 1, first gate-open iteration, held-out records, all cases, medians over the same records. Each network on its own.

| Result | Reading | Next |
|---|---|---|
| median r_net ≤ median r_AA | the network beats the first Anderson step: passes the bar | report against r_lin (next row) |
| median r_net > median r_AA | the network does not beat the bar | look at the gap and at the zero-mean floor |
| median r_net ≤ median r_lin | the network reaches the linear ceiling of its inputs | — |
| r_lin < median r_net ≤ r_AA | passes the bar; the inputs carry more than the network takes | — |
| gap = median r_net (held-out) / median r_net (fit) > 1.25 | the network overfits the fit steps | — |
| zero-mean floor ≥ r_AA | the run time's projection alone stops the network from reaching the bar | — |

- The arm passes when all three seeds pass. Two of three is reported as "seed-dependent".
- The fraction of held-out records with r_net < r_AA is reported beside every median.

## 8. Rules

- Nothing on ORCD is deleted or overwritten. The job writes only its new run folder.
- No solver run, no pool reads, no afterok chain. One job, three L40S cards, mit_normal_gpu, the 14-node exclude list.
- x64 on in every process. An out-of-memory error is a failure. A failed task fails its stage and the job, never rc 0.
- Report the code commit, the runtime and the per-seed settings.
- Every number in the report comes from the three csv files and the training histories.

## 9. Defaults Sanaa has not ruled on

| # | Default | Alternative | Why this default |
|---|---|---|---|
| D1 | warm start from the present network, round-5 settings (lr 2e-4, 20 epochs, band (8, 64)) | from scratch | "present round-5 recipe" read literally: round 5 itself was a warm 20-epoch round |
| D2 | the from-scratch arm F is prepared but off (lr 2e-3, 60 epochs) | run both arms | F needs 4–8 h on three cards (one requeue); W alone fits one segment |
| D3 | the network kept = last epoch; the held-out loss only logged | best epoch on a held-in selection set | round 5 kept its last epoch; held-out steps must not choose anything |
| D4 | the run-time zero-mean projection applied when scoring (r_net); unprojected r also reported | score without projection | the solver applies the projection |
| D5 | normalisation of W = the present network's own; of F = fitted on the fit records | refit for W | warm rounds never refit (round 5 kept round 4's) |
| D6 | records: first gate-open only (2,215 fit); the later-iteration records unused | add them | the brief: "at the first gate-open iteration only" |
| D7 | weight w_q from the stored plain rate q_k (min(1, max(q, 0.01))), no other multiplier | flat weight | the present loss; the arm-A records are all net-off |
| D8 | pass needs all three seeds | median over seeds | no pooling of seeds |
| D9 | gap flag at held-out / fit > 1.25 | another threshold | none given |
| D10 | q_in = ‖d_k‖_S / ‖D_{k−1}‖_S with the tight d_k (the trainer's unroll) | the stored q_phi (deployed d) | the v2 trainer's forward; the two differ at the solve tolerance |
| D11 | the present network P, untrained on these records, scored as a free baseline | not scored | costs one forward per record |

## 10. Cost (estimate, not measured)

| Stage | Estimate | Basis |
|---|---|---|
| Unit tests + identity check | 3 min | Test 1: identity 1 s per record |
| Per-case prep (7 cases in parallel) | 15–30 min | one 1-step scheme build per case + about 400 records per case |
| Training W, 3 seeds in parallel (one card each) | 1.3–2.6 h | 1,400 updates per seed; round 5 measured 6.7 s per update with two fits on one card |
| Scoring and report | 10–20 min | 2,757 records × 4 networks, one forward each |
| Total, arm W | 2–3.5 h of a 6 h limit | — |
| Arm F if on | + 4–8 h (one or two requeues; the fits resume from their per-epoch states) | 4,200 updates per seed |

Memory: about 84 GB of new memmaps on scratch (inputs float32 55 GB, targets float64 29 GB), read through the page cache; job memory 200 GB; GPU about 20 GB per training card.
