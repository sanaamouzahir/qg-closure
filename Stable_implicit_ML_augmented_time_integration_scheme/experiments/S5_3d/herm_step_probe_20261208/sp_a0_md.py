"""Write RESULTS_A0.md from A0_existing_records.json (sp_a0.py). usage: python sp_a0_md.py <out_dir>"""
import json, os, sys
import sp_md

INTRO = """# Part A, step A0: passes per step of the present training ladders, from EXISTING records (8 Dec 2026)

No new run. Every number is read from the per-step records the production writers wrote (fetched read-only from ORCD into `fetch_A0/`). Full columns: `A0_existing_records.csv`.

**Sources (all locked HERM, exit rule ON, B = 19, no network):**
- 1-D: rec1d census, job 31545391 (`big1/rec1d_2/job/census_runs`). Lock flags in every row.json: exit_rule true, budget 19, piece_tol false (the ptol1e-7_B19 series the training records used).
- 2-D: tg2 census, `big1/tg2_A_train/census_joined/<case>/N*/plain` (64 × 64 × 5 slab, window 0.816 from the developed state).
- 3-D: stage A′ census, job 30083312 (`inloop1/benign_v1/aprime_1/runs/herm_lock6`, lock6 quintic; bn_lock.json: exit_installed true, budget 19). 64³, window 0.816.

**How to read a row.**
- Pass k counts from 0; a solve that stops on pass k used k + 1 passes. The 3 start steps are not counted.
- "steps (stats / all)": statistics skip the first 10 counted steps (spec §4). The second number is all counted steps.
- "full-step passes": passes of the accepted full-step attempt, steps accepted as full steps only.
- "share of all passes in ≥k": passes spent in full steps with ≥ k passes ÷ all passes of the counted steps (attempts and pieces).
- Rejects: "exit" = the exit rule (pass_budget), "rate>1" = rate rule. "update at reject ÷ τ": the update norm on the rejecting pass ÷ the absolute stop threshold τ = floor·ν (3e-10·ν, the solver's own; equal to hl_records tau_nu to 2e-16 in 3-D).
- 1-D: the census does not record pieces' own passes; their total is derived as (ledger 'pass' f) − (passes of the full attempts), all steps, and labelled "derived".
- f: f evaluations of the counted steps (2-D / 3-D: per-step n_f; 1-D: run total without the start steps).
- **Not in these records (filled by the probe job):** CFL and D = Δt·ρ(L_cond) at the start state (computed with the solver's operator in job 1); error vs HERM at Δt/4 (no end states saved). 3-D only: error vs the stored RK3 reference at the window end, shown in the error column.

**Identity checks (all rows pass, 255 / 255):** attempts = accepted + rejected; passes of a step = Σ npass of its solves (2-D/3-D); passes = attempt passes + piece passes; f per step = passes + solves (2-D/3-D); 1-D f counter = Σ ledger f.
"""


def main(outd):
    R = json.load(open(os.path.join(outd, 'A0_existing_records.json')))
    for r in R:
        if r.get('err_vs_stored_RK3_ref_rel_l2') is not None:
            r['err_text'] = 'vs stored RK3 ref: rel L2 %.2e' % r['err_vs_stored_RK3_ref_rel_l2']
    lines = [INTRO]
    for d in (1, 2, 3):
        lines.append('\n## %d-D\n' % d)
        keys = []
        for r in R:
            if r['dim'] == d and (r['case'], r['grid']) not in keys:
                keys.append((r['case'], r['grid']))
        for case, grid in keys:
            rr = sorted([r for r in R if r['case'] == case and r['grid'] == grid], key=lambda r: r['dt'], reverse=True)
            r0 = rr[0]
            lines.append('### %s; %s, κ0 = %s; grid %s; span %s; exit rule ON\n' % (
                r0['case_name'], r0['law'], r0['kappa0'], grid, r0['span']))
            lines.append(sp_md.table(rr))
            # provisional window from existing rows (spec §4 rule 4)
            win = [r for r in rr if r.get('fullpass_mean') is not None and r['fullpass_mean'] >= 5
                   and (r.get('share_fallback') or 0) <= 0.5]
            if win:
                lines.append('\nWindow from these records alone (mean ≥ 5, fall back ≤ ½): N %s (Δt %.4g … %.4g). '
                             'Provisional: the probe adds the ×1.1 steps and the errors.\n' % (
                                 ', '.join(str(r['N']) for r in sorted(win, key=lambda r: r['N'])),
                                 min(r['dt'] for r in win), max(r['dt'] for r in win)))
            else:
                lines.append('\nNo rung of these records meets mean ≥ 5 with fall back ≤ ½.\n')
    open(os.path.join(outd, 'RESULTS_A0.md'), 'w', encoding='utf-8').write('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
