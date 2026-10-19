"""io/naming.py — the run-label convention (mirrors the group's 3-D convention: physics first, then __N{M}_Nt{steps}_t{T}):

    F1_heater_S50_tau0.05_w0.4_kappa1T3_diff2_arith_Lexact__N128_Nt64_t0.3
    F3_burgers_sindecay_m2_a1_kappa1e-2T0_diff2_arith_Lexact_upw5__N256_Nt128_t1
    F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa5e-2T0.7_upw5_diff2_arith_Lexact__N512_Nt256_t0.5

kappa<kappa0>T<n> encodes the transport law kappa = kappa0 u^n; Nt is the number of constant steps (dt = T / Nt); an
adaptive run writes tol<...> instead of Nt. Result rows append the integrator: <label>__<integrator>.csv."""
import re

def fmt(v):
    """compact, exact-enough number formatting: ints as ints, floats with up to 4 significant digits, scientific below 1e-2"""
    if isinstance(v, bool): return str(int(v))
    if isinstance(v, int): return str(v)
    if isinstance(v, float):
        if v == 0: return '0'
        if v == int(v) and abs(v) < 1e4: return str(int(v))
        if abs(v) < 1e-2 or abs(v) >= 1e4:
            s = f'{v:.3e}'; m, e = s.split('e'); m = m.rstrip('0').rstrip('.'); return f"{m}e{int(e)}"
        return f'{v:.4g}'
    return str(v)

def physics_label(eq):
    """<family>_<name>_<params...> from eq.params (an ordered dict); the transport law is written kappa<k0>T<n>"""
    parts = [eq.family, eq.name]
    for k, v in eq.params.items():
        if k == 'kappa': parts.append(f'kappa{fmt(float(v[0]))}T{fmt(float(v[1]))}')
        elif k in ('diff', 'kmode', 'conv', 'case'): parts.append(str(v))
        elif k == 'L': parts.append(f'L{v}')
        else: parts.append(f'{k}{fmt(v)}')
    return '_'.join(parts)

def run_label(eq, N=None, Nt=None, tol=None):
    M = getattr(eq, 'M', eq.n) if N is None else N
    tail = f'__N{M}'
    if Nt is not None: tail += f'_Nt{int(Nt)}'
    if tol is not None: tail += f'_tol{fmt(float(tol))}'
    return physics_label(eq) + tail + f'_t{fmt(float(eq.T))}'

def parse_label(label):
    """inverse of run_label for the fields a loader needs: family, name, M, Nt or tol, T"""
    phys, _, tail = label.partition('__')
    d = {'family': phys.split('_')[0], 'name': phys.split('_')[1], 'physics': phys}
    for tok in tail.split('_'):
        for key in ('Nt', 'N', 'tol', 't'):
            if tok.startswith(key) and re.fullmatch(key + r'[-0-9.e]+', tok): d[key] = float(tok[len(key):]) if key in ('tol', 't') else int(tok[len(key):]); break
    return d
