"""X4A/X4N reconciliation: HEM_3 (nodes -2,-1,0,1 + derivative at 1), strict accuracy on t^0..t^4 for all x
+ exactness on t^5 at x = 0 (order 5), E unknown (linear).  Compare degree patterns by exact rank.
Pattern order: (P, W1, W0, W-1, W-2, Wd).  Usage: python -I x4a_hem3_patterns.py"""
import sympy as sp
x, s = sp.symbols('x s')
NODES = [1, 0, -1, -2]


def test(d, degs):
    Es = [sp.Integer(1)] + [sp.Symbol(f'E{i}') for i in range(1, d + 1)]
    E = sum(c * x ** i for i, c in enumerate(Es))
    names = ['P'] + [f'W{nd}' for nd in NODES] + ['Wd']
    unk = {q: [sp.Symbol(f'{q}_{i}'.replace('-', 'm')) for i in range(dg + 1)] for q, dg in zip(names, degs) if dg >= 0}
    poly = {q: (sum(c * x ** i for i, c in enumerate(unk[q])) if q in unk else 0) for q in names}

    def resid(u):
        N = sp.diff(u, s) - x * u
        Nd = sp.diff(u, s, 2) - x * sp.diff(u, s)
        r = E * u.subs(s, 1) - poly['P'] * u.subs(s, 0) - poly['Wd'] * Nd.subs(s, 1)
        for nd in NODES:
            r -= poly[f'W{nd}'] * N.subs(s, nd)
        return sp.expand(r)
    eqs = []
    for j in range(5):
        eqs += sp.Poly(resid(s ** j), x).all_coeffs()
    eqs.append(resid(s ** 5).subs(x, 0))
    vars_ = Es[1:] + sum(unk.values(), [])
    A, b = sp.linear_eq_to_matrix(eqs, vars_)
    rA, rAb = A.rank(), A.row_join(b).rank()
    out = f"d={d} pattern {tuple(degs)}: unknowns {len(vars_)}, rank A={rA}, rank[A|b]={rAb} -> " + \
          ("INFEASIBLE" if rAb > rA else f"feasible (solution set dim {len(vars_) - rA})")
    sol = None
    if rAb == rA and len(vars_) == rA:
        sol = sp.solve(eqs, vars_, dict=True)[0]
        degs_real = {q: sp.Poly(sp.expand(poly[q].subs(sol)), x).degree() for q in names}
        out += f"; actual degrees {degs_real}"
    print(out, flush=True)
    return sol


if __name__ == '__main__':
    for d in (3, 4):
        test(d, [d - 1, d - 1, d - 3, d - 3, d - 3, d - 2])   # X4N pattern A
        test(d, [d - 1, d - 1, d - 2, d - 2, d - 2, d - 2])   # SOSA-necessary: c1(W_j)=0 (j != n+1), c1(Wd)=0
        test(d, [d - 1] * 6)                                  # X4A permissive: stiff decay of every weight only
