"""Markdown tables (per dimension, per case x grid x dt) from sp_stats rows. Plain text, no pooling."""


def _g(v, fmt='%.3g'):
    if v is None or v == '':
        return '—'
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, (int,)):
        return str(v)
    try:
        return fmt % float(v)
    except (TypeError, ValueError):
        return str(v)


def _pc(v):
    return '—' if v is None else '%d %%' % round(100 * float(v))


HEAD = ('| N | Δt | CFL | D | steps (stats / all) | full | fall back | full-step passes mean / median / p90 / max '
        '| share ≥4 / ≥5 / ≥6 | share of all passes in ≥4 / ≥5 / ≥6 | rejects rate>1 / exit / other '
        '| update at reject ÷ τ (median) | pieces by depth | passes per piece mean / max | rate median / p90 (k ≥ 1) '
        '| first update ÷ τ (median) | f | error | flag |')


def table(rows, extra_err=None):
    cols = HEAD.count('|') - 1
    out = [HEAD, '|' + '---|' * cols]
    for r in rows:
        pcs = r.get('pieces_by_depth') or r.get('pieces_per_fallback_step_hist')
        if r.get('schema') == 'c1d':
            pcs = '%s pieces; per fallback step %s' % (r.get('pieces'), r.get('pieces_per_fallback_step_hist'))
            pp = '%s (derived, all steps) / not recorded' % _g(r.get('all_piece_passes_per_piece_derived'))
            sh_all = 'not recorded'
        else:
            pp = '%s / %s' % (_g(r.get('piece_passes_mean')), _g(r.get('piece_passes_max')))
            sh_all = '%s / %s / %s' % (_pc(r.get('share_allpasses_in_full_ge4')), _pc(r.get('share_allpasses_in_full_ge5')),
                                       _pc(r.get('share_allpasses_in_full_ge6')))
        err = r.get('err_text') or '—'
        flag = []
        if r.get('present_ladder'):
            flag.append('present ladder')
        if r.get('n_steps', 0) == 0:
            flag.append('no step after the 10-step skip; all-steps: mean %s, fall back %s' % (
                _g(r.get('all_fullpass_mean')), _pc(r.get('all_share_fallback'))))
        if r.get('status') not in (None, 'ok'):
            flag.append('status %s' % r.get('status'))
        out.append('| %s | %s | %s | %s | %s / %s | %s | %s (%s) | %s / %s / %s / %s | %s / %s / %s | %s | %s / %s / %s '
                   '| %s | %s | %s | %s / %s | %s | %s | %s | %s |' % (
                       r['N'], _g(r['dt'], '%.4g'), r.get('CFL_text', r.get('CFL', '—')), r.get('D_text', '—'),
                       r.get('n_steps'), r.get('n_counted_all'), r.get('n_full'), r.get('n_fallback'),
                       _pc(r.get('share_fallback')),
                       _g(r.get('fullpass_mean')), _g(r.get('fullpass_median')), _g(r.get('fullpass_p90')),
                       _g(r.get('fullpass_max')),
                       _pc(r.get('share_full_ge4')), _pc(r.get('share_full_ge5')), _pc(r.get('share_full_ge6')),
                       sh_all, r.get('rej_rate_gt1'), r.get('rej_exit_rule'), r.get('rej_other'),
                       _g(r.get('rej_update_over_tau_median')), pcs, pp,
                       _g(r.get('rate_full_median')), _g(r.get('rate_full_p90')),
                       _g(r.get('first_update_over_tau_median')), r.get('n_f', r.get('n_f_excl_start')), err,
                       '; '.join(flag) or '—'))
    return '\n'.join(out)
