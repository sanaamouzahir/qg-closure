"""benchmark/gm_style.py -- the ONE shared style of the group-meeting plot set (spec experiments/spec/GROUP_MEETING_PLOTS_FIX_spec.md,
version 1, 5 Nov 2026). Pure matplotlib + stdlib: no import of the package, so the plotting codes outside benchmark/ (the
iteration-convergence and break-even folders, which run on a pinned tree) load THIS file by its path (load_by_path).

Imported by benchmark/arm_plots.py, high_q_plots.py, high_q_vs_q.py, high_q_cost_error.py, high_q_curves.py,
high_q_throughout_curves.py, generalisation.py (extra_kinds), ml/nn2_1d_iteration_convergence_plots/itconv_plots.py and
ml/nn2_1d_cost_breakeven/breakeven_plots.py. What it fixes, once for all of them:
  names     HERM = the plain fixed-point (Picard) iteration, no network; HERMES = HERM + the NN2 increment correction;
            Newton-Krylov = the full-Jacobian Newton-Krylov solver (single-step plots only); HERM_FORCED = the deliberately
            extended HERM trace (forced to 60 iterations, no stop rule)
  styles    HERM blue circles, HERMES green diamonds, Newton-Krylov charcoal squares; comparators keep the colours of
            herm_plots_v2 (no red / blue / green), never a cross-shaped marker
  status    filled = completed by the primary solver; half-filled (lower half) = completed with the dt/2-type fallback on some
            steps; cross = rejected (fallback-dominated regime, kept off curves and fits); hollow = completed at the largest
            time step tested (largest-step plots only: a lower bound). Hollow markers and crosses mean run status, nothing else.
  labels    eps_T (final-time relative error), e_k (single-step iterate error), work in RHS evaluation equivalents, mean
            iterations / network evaluations per time step, fraction of time steps requiring fallback, q_HERM
  headers   header(): a short diagnostic title, then the case name and its governing equation (LaTeX), then a compact line with
            the parameters and resolution read from the run's setting (the run configuration), D_n[v] defined on that line
  captions  caption(png, text): one captions.txt per folder; implementation settings (gate, stop rule, selection) go there,
            never on the canvas"""
import math
import os

DASH = '–'
HERM, HERMES, NK = 'HERM', 'HERMES', 'Newton' + DASH + 'Krylov'
HERM_FORCED = 'HERM (forced to 60 iterations)'
ARM_NAME = {'base': HERM, 'N2loop_Drate_gate20': HERMES}          # arm keys of the tables -> the names on every canvas
METHOD_WORDS = {HERM: 'HERM (plain fixed-point iteration of the linearly implicit exponential scheme, no network)',
                HERMES: 'HERMES (HERM + the NN2 increment correction)',
                NK: 'Newton' + DASH + 'Krylov (full-Jacobian Newton, GMRES on forward-difference Jacobian-vector products)',
                HERM_FORCED: 'HERM forced to 60 iterations (u_{k+1} = G(u_k), no stop rule: the deliberately extended trace)'}
BLUE, GREEN, CHARCOAL = '#002db3', '#1a9641', '#36454f'
STYLE_OF = {
    HERM:        dict(color=BLUE, marker='o', ls='-', lw=1.5, ms=4.6),
    HERMES:      dict(color=GREEN, marker='D', ls='-', lw=1.8, ms=4.4),
    NK:          dict(color=CHARCOAL, marker='s', ls='-', lw=1.3, ms=4.2),
    HERM_FORCED: dict(color=BLUE, marker='none', ls='--', lw=1.1, ms=0.0),
}
# comparators: the herm_plots_v2 colours; markers never a cross shape (crosses are run status): ETDRK4 'P' -> 'p', EXPRB43 'X' -> 'h'
COMPARATOR_STYLE = {
    'ARK3':    dict(color='#000000', marker='s', ls='--', lw=0.9, ms=3.2),
    'ARK3-NI': dict(color='#8c8c8c', marker='d', ls='--', lw=0.9, ms=3.4),
    'SDIRK3':  dict(color='#8c564b', marker='v', ls='-.', lw=0.9, ms=3.4),
    'SSPRK3':  dict(color='#bcbd22', marker='^', ls=':', lw=1.1, ms=3.4),
    'ETDRK4':  dict(color='#9467bd', marker='p', ls='--', lw=0.9, ms=3.8),
    'EXPRB43': dict(color='#ff7f0e', marker='h', ls='-.', lw=0.9, ms=3.8),
    'ROS3P':   dict(color='#e377c2', marker='<', ls=':', lw=1.1, ms=3.4),
    'BDF4':    dict(color='#17becf', marker='>', ls='--', lw=0.9, ms=3.4),
}
COMPARATOR_WORDS = {
    'ARK3': 'third-order additive implicit-explicit Runge' + DASH + 'Kutta', 'ARK3-NI': 'ARK3 without iteration of its implicit stages',
    'SDIRK3': 'third-order singly diagonally implicit Runge' + DASH + 'Kutta', 'SSPRK3': 'third-order explicit strong-stability-preserving Runge' + DASH + 'Kutta',
    'ETDRK4': 'fourth-order exponential time-differencing Runge' + DASH + 'Kutta', 'EXPRB43': 'fourth-order exponential Rosenbrock',
    'ROS3P': 'third-order Rosenbrock', 'BDF4': 'fourth-order backward differentiation formula'}
GREY = '0.35'


def name_of(key, fallback=None):
    """the canvas name of an arm key / method name (HERM, HERMES, a comparator name kept as it is)"""
    if key in ARM_NAME: return ARM_NAME[key]
    if key in STYLE_OF or key in COMPARATOR_STYLE: return key
    return fallback if fallback is not None else str(key)


def style(name):
    """line + marker style dict of a canvas name (copy)"""
    n = name_of(name)
    if n in STYLE_OF: return dict(STYLE_OF[n])
    if n in COMPARATOR_STYLE: return dict(COMPARATOR_STYLE[n])
    return dict(color=GREY, marker='.', ls='-', lw=1.0, ms=3.0)


def color(name): return style(name)['color']


# ------------------------------------------------------------------------------------------------ run status markers
STATUS_PRIMARY, STATUS_FALLBACK, STATUS_REJECTED, STATUS_BOUND = 'primary', 'fallback', 'rejected', 'bound'
STATUS_WORDS = {STATUS_PRIMARY: 'filled: completed by the primary solver',
                STATUS_FALLBACK: 'half-filled: completed with the fallback on some steps',
                STATUS_REJECTED: 'cross: rejected (fallback-dominated), not fitted',
                STATUS_BOUND: 'hollow: completed at the largest step tested'}


def status_marker(name, status, ms=None):
    """marker keyword arguments (no line) for one point of method `name` in run status `status`"""
    s = style(name); c = s['color']; m = s['marker'] if s['marker'] not in ('none', None) else 'o'
    size = ms if ms is not None else max(s.get('ms', 4.0), 4.0)
    if status == STATUS_REJECTED: return dict(ls='none', marker='x', ms=size + 1.5, mew=1.5, color=c)
    if status == STATUS_FALLBACK: return dict(ls='none', marker=m, ms=size + 0.8, mew=1.1, color=c, mec=c, mfc=c, fillstyle='bottom', mfcalt='white')
    if status == STATUS_BOUND: return dict(ls='none', marker=m, ms=size + 0.8, mew=1.3, color=c, mec=c, mfc='white')
    return dict(ls='none', marker=m, ms=size, mew=0.6, color=c, mec=c, mfc=c)


def status_proxies(statuses):
    """grey legend proxies of the run-status markers present (one entry per status, after the method entries)"""
    from matplotlib.lines import Line2D
    out = []
    for st in (STATUS_PRIMARY, STATUS_FALLBACK, STATUS_REJECTED, STATUS_BOUND):
        if st not in statuses: continue
        kw = status_marker(HERM, st); kw.update(color=GREY, mec=GREY, mfc=(GREY if st != STATUS_BOUND else 'white'))
        if st == STATUS_REJECTED: kw.pop('mec'); kw.pop('mfc')
        out.append(Line2D([0], [0], label=STATUS_WORDS[st], **kw))
    return out


# ------------------------------------------------------------------------------------------------ axis labels (one source)
ERR_T = r'$\varepsilon_T$'
ERR_T_DEF = r'$\varepsilon_T=\|u_{\Delta t}(T)-u_{\mathrm{ref}}(T)\|_2\,/\,\|u_{\mathrm{ref}}(T)\|_2$'
ERR_T_WORDS = ('eps_T = ||u_dt(T) - u_ref(T)||_2 / ||u_ref(T)||_2 over all M grid points (unweighted l2), u_dt(T) the method after '
               'N_t steps of dt = T / N_t, u_ref(T) the reference solution of the same semi-discrete system')
E_K = r'$e_k=\|u^{(k)}-u^\ast\|_2$'
E_K1 = r'$e_{k+1}=\|u^{(k+1)}-u^\ast\|_2$'
E_K_WORDS = ('e_k = ||u^(k) - u*||_2 in raw units (unweighted l2 over the M grid points), u^(k) the k-th iterate of the implicit '
             'step, u* one root of that step map shared by every series (full-Jacobian Newton' + DASH + 'Krylov to 1e-12)')
WORK = 'Computational work (RHS evaluation equivalents)'
WORK_SHORT = 'Work (RHS evaluation equivalents)'
WALL = 'Measured wall time (s)'
ITERS = 'Mean iterations per time step'
NETS = 'Mean network evaluations per time step'
FALLBACK_FRAC = 'Fraction of time steps requiring fallback'
DT = r'$\Delta t$'
Q_HERM = r'$q_{\mathrm{HERM}}$'
Q_HERM_WORDS = ('q_HERM = the measured contraction rate of HERM at that time step size: median over the main-step attempts of the '
                'median over iterations k >= 1 of ||d_k|| / ||d_(k-1)|| (d_k the fixed-point increment), one value per run (Delta t)')
DN = r'D_n[v]=\partial_x(\kappa_0\,v^{n}v_x)'
WORK_WORDS = ('Work = sum_k n_k p_k / p_f in right-hand-side evaluation equivalents: n_k the exact count of operation k over the run '
              '(every attempt, rejected ones included, every fallback sub-step, the error estimates and the start phase), p_k its unit '
              'price measured on the same node for this equation and grid, p_f the price of one right-hand-side evaluation. Feature '
              'builds and bookkeeping (norms, stop tests) are not counted; the network forward pass is counted at its arithmetic price.')


def ratio_label(num, den, at=r'(\varepsilon_T)'):
    """C_num(eps_T) / C_den(eps_T): the cost ratio at a common error, numerator and denominator named"""
    return r'$C_{\mathrm{%s}}%s\,/\,C_{\mathrm{%s}}%s$' % (num, at, den, at)


# ------------------------------------------------------------------------------------------------ cases: name + equation
CASE_EQ = {   # governing equation of each family, the spec's table (checked against equations/*.py, 5 Nov 2026)
    'F1': r'u_t=D_n[u]+S\,g(x)\,(1-e^{-t/\tau})',
    'F2': r'u_t=D_n[u],\ u_0=1+A\,g(x)',
    'F3': r'u_t+\partial_x(u^2/2)=D_n[u]',
    'F4': r'u_t+\partial_x(u^2/2)=D_n[u]+r\,(u-1)(u-a)(2-u)',
    'F5': r'T_t+u\,T_x=\frac{T}{p_0c_p}\,[D_n[T]+Q+\dot p_0]',
    'F6': r'\theta_t+\partial_x(a(x,t)\,\theta)=D_n[\theta]',
    'F7': r'u_t=D_n[u]+r\,u(1-u)',
    'F8': r'u_t+\partial_x f(u)=D_n[u],\ f(u)=\frac{u^2}{u^2+a(1-u)^2}',
    'F9': r'u_t=D_n[u]+r\,u^2(1-u)',
    'F10': r'u_t+\partial_x(v(x)\,u(1-u))=D_n[u]',
    'F11': r'u_t+\partial_x(u^3/3)=D_n[u]',
}
CASE_EQ_SHORT = dict(CASE_EQ, F8=r'u_t+\partial_x f(u)=D_n[u]')     # pooled keys: f(u) defined in the caption
CASE_NAME = {'F1': 'Heated rod', 'F2': 'Hot spot', 'F3': 'Viscous Burgers', 'F4': 'Bistable Burgers', 'F5': 'Low-Mach heated gas',
             'F6': 'Advection with nonlinear diffusion', 'F7': 'Fisher' + DASH + 'KPP', 'F8': 'Buckley' + DASH + 'Leverett',
             'F9': 'Zeldovich combustion', 'F10': 'Traffic flow', 'F11': 'Cubic flux transport'}
BURGERS_CASE = {'sindecay': 'sine decay', 'steep': 'steep shock', 'smooth': 'smooth sine'}
# family parameters shown on the parameter line (key in eq.params, LaTeX symbol); kappa0, n, T and M are added for every family
SHOW = {'F1': (('S', 'S'), ('tau', r'\tau'), ('w', 'w')), 'F2': (('A', 'A'), ('w', 'w')), 'F3': (('m', 'm'), ('a', 'a'), ('s', 's')),
        'F4': (('r', 'r'), ('a', 'a'), ('eps', r'\epsilon')), 'F5': (('S', 'S'), ('tau', r'\tau'), ('g', r'\gamma')),
        'F6': (('A', 'A'), ('nu', r'\nu'), ('b', 'b')), 'F7': (('r', 'r'), ('A', 'A'), ('b', 'b'), ('w', 'w')), 'F8': (('a', 'a'),),
        'F9': (('r', 'r'), ('A', 'A'), ('w', 'w')), 'F10': (('V', 'V'), ('eps', r'\epsilon')), 'F11': (('m', 'm'), ('a', 'a'))}


def num(v):
    v = float(v)
    return str(int(v)) if v == int(v) and abs(v) < 1e4 else f'{v:.3g}'


def case_name(family, params=None):
    s = CASE_NAME.get(family, 'Equation')
    if family == 'F3' and params and params.get('case') in BURGERS_CASE: s += ', ' + BURGERS_CASE[params['case']]
    return s


def case_line(family, params=None, short=False):
    """'Case name: $equation$' (the second header line)"""
    eq = (CASE_EQ_SHORT if short else CASE_EQ).get(family)
    return f'{case_name(family, params)}: ${eq}$' if eq else case_name(family, params)


def param_line(family, params, M=None, extra=None, dn=True):
    """the compact parameter + resolution line: $D_n[v]=...$; family parameters, kappa0, n, T, M (+ extra LaTeX items)"""
    params = params or {}; ps = []
    for key, sym in SHOW.get(family, ()):
        if key in params and params[key] is not None:
            try: ps.append(f'{sym}={num(params[key])}')
            except (TypeError, ValueError): pass
    k = params.get('kappa')
    if k is not None:
        try: ps += [rf'\kappa_0={num(k[0])}', f'n={num(k[1])}']
        except (TypeError, ValueError, IndexError): pass
    if params.get('T') is not None: ps.append(f'T={num(params["T"])}')
    if M is not None: ps.append(f'M={int(M)}')
    var = [v for v in (params.get('diff'), params.get('conv'), params.get('kmode')) if v not in (None, 'diff2', 'upw5', 'arith')]
    ps += [rf'\mathrm{{{v}}}' for v in var] + list(extra or [])
    body = r',\ '.join(ps)
    if dn: return f'${DN}$;  ${body}$' if body else f'${DN}$'
    return f'${body}$' if body else ''


def header(title, family=None, params=None, M=None, extra=None):
    """the three-line figure header: short diagnostic title / case name: equation / parameters and resolution"""
    if family is None: return title
    return '\n'.join(t for t in (title, case_line(family, params), param_line(family, params, M, extra)) if t)


def case_tag(family, params, M=None, keys=None):
    """a compact case identifier for pooled keys: 'Buckley-Leverett ($a=1, \\kappa_0=0.05, T=0.5, M=1024$)'"""
    line = param_line(family, params, M, dn=False)
    return f'{case_name(family, params)} ({line})' if line else case_name(family, params)


POOL_MARKERS = ('o', 's', '^', 'v', '<', '>', 'p', 'h', 'H', '8', 'd', '*', 'D')


# ------------------------------------------------------------------------------------------------ text checks + captions
FORBIDDEN_WORDS = ('SANAA', 'Picard', 'Piccard', 'plain Picard', 'no net', 'NN2', 'ML increment', 'In-loop net', 'gate $q', 'base q',
                   'passes per step', 'net calls')


def canvas_texts(fig):
    out = []
    for t in fig.findobj(lambda o: hasattr(o, 'get_text')):
        try: s = t.get_text()
        except Exception: continue
        if s: out.append(s)
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg: out += [t.get_text() for t in lg.get_texts()]
    for lg in getattr(fig, 'legends', []): out += [t.get_text() for t in lg.get_texts()]
    return out


def check_canvas(fig, path=''):
    """refuse a canvas that still carries an old name (SANAA, Picard, no net, NN2, the repeated arm header, 'passes', 'net calls')"""
    bad = sorted({w for s in canvas_texts(fig) for w in FORBIDDEN_WORDS if w.lower() in s.lower()})
    if bad: raise ValueError(f'gm_style: forbidden name(s) {bad} on the canvas {path}')


def caption(png, text):
    """append 'file.png' + its caption to captions.txt in the PNG's folder (one per folder)"""
    pre = '\\\\?\\'
    raw = png[len(pre):] if png.startswith(pre) else png
    d = os.path.dirname(os.path.abspath(raw)); p = os.path.join(d, 'captions.txt')
    if os.name == 'nt' and len(p) >= 240: d, p = pre + d, pre + p
    os.makedirs(d, exist_ok=True)
    with open(p, 'a', encoding='utf-8', newline='\n') as fh:
        fh.write(os.path.basename(png) + '\n' + text.strip() + '\n\n')
    return p


RC = {'mathtext.fontset': 'cm', 'font.size': 8.5, 'axes.titlesize': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 7.2,
      'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.linewidth': 0.7, 'image.interpolation': 'gaussian'}


def apply_rc():
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC)


def finalize(fig, title=None, handles=None, ncol=1, fontsize=7.2, h_pad=3.0):
    """the ONE layout of every canvas: tight layout of the panels, then the header placed just above the panels and ONE shared
    legend just below them (measured from the drawn panels, so square panels leave no gap and nothing overlaps); save with
    savefig(..., **SAVE_KW) to crop the margins. Returns the legend (or None)."""
    fig.tight_layout(h_pad=h_pad, w_pad=1.2)
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    bbs = [inv.transform_bbox(ax.get_tightbbox(r)) for ax in fig.axes if ax.get_visible()]
    lo = min(b.y0 for b in bbs) if bbs else 0.0; hi = max(b.y1 for b in bbs) if bbs else 1.0
    leg = None
    if handles:
        leg = fig.legend(handles=handles, loc='upper center', ncol=ncol, frameon=False, fontsize=fontsize, bbox_to_anchor=(0.5, lo - 0.008))
    if title:
        fig.suptitle(title, fontsize=8.5, y=hi + 0.008, va='bottom')
    return leg


SAVE_KW = dict(bbox_inches='tight', pad_inches=0.08)


def unity(ax, axis='y', label='_unity'):
    """the unity guide of a ratio axis"""
    (ax.axhline if axis == 'y' else ax.axvline)(1.0, color='0.25', lw=0.8, ls='--', zorder=1, label=label)


def load_by_path(here):
    """import this module from a plotting folder that runs on another package tree: the file benchmark/gm_style.py two levels up
    (laptop: HighOrderIntegration/ml/<folder> -> HighOrderIntegration/benchmark; mseas: the main bundle's package)"""
    import importlib.util, sys
    if 'gm_style' in sys.modules: return sys.modules['gm_style']
    for p in (os.path.join(here, 'gm_style.py'), os.path.join(here, '..', '..', 'benchmark', 'gm_style.py')):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location('gm_style', p); m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m); sys.modules['gm_style'] = m; return m
    raise ImportError(f'gm_style.py not found next to {here} nor in ../../benchmark')
