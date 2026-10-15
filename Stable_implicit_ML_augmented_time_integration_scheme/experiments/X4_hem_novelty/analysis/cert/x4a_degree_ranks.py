"""X4A section 18: exact-rank feasibility of strict accuracy (order 4 for every x) + order 4 at x = 0,
with the denominator E ALSO unknown.  E enters linearly, so feasibility over all E of degree d is one linear system.
Two-step Hermite member (k = 2): nodes -1, 0, 1 (values) + derivative at 1.
Usage: python -I x4a_degree_ranks.py"""
import sympy as sp

x, s = sp.symbols('x s')


def system(d, degs):
    Es = [sp.Integer(1)] + [sp.Symbol(f'E{i}') for i in range(1, d + 1)]
    E = sum(c * x ** i for i, c in enumerate(Es))
    unk = {q: [sp.Symbol(f'{q}_{i}') for i in range(dg + 1)] for q, dg in degs.items() if dg >= 0}
    poly = {q: (sum(c * x ** i for i, c in enumerate(unk[q])) if q in unk else 0) for q in degs}

    def resid(u):
        N = sp.diff(u, s) - x * u
        Nd = sp.diff(u, s, 2) - x * sp.diff(u, s)
        return sp.expand(E * u.subs(s, 1) - poly['P'] * u.subs(s, 0) - poly['W1'] * N.subs(s, 1)
                         - poly['W0'] * N.subs(s, 0) - poly['Wm'] * N.subs(s, -1) - poly['Wd'] * Nd.subs(s, 1))
    eqs = []
    for j in range(4):
        eqs += sp.Poly(resid(s ** j), x).all_coeffs()
    eqs.append(resid(s ** 4).subs(x, 0))
    vars_ = Es[1:] + sum(unk.values(), [])
    A, b = sp.linear_eq_to_matrix(eqs, vars_)
    return A, b, d, len(vars_)


def report(d, degs, label):
    A, b, nE, n = system(d, degs)
    rA, rAb, rN = A.rank(), A.row_join(b).rank(), A[:, nE:].rank()
    if rAb > rA:
        verdict = "INFEASIBLE for every E of this degree"
    else:
        verdict = (f"feasible; constraints on E = {nE - (n - rA - (n - nE - rN))}; "
                   f"numerator family dim given admissible E = {n - nE - rN}")
    print(f"d={d} {label}: unknowns {n} (E {nE}); rank A={rA}, rank[A|b]={rAb}, rank numerator cols={rN} -> {verdict}")


if __name__ == '__main__':
    report(2, dict(P=1, W1=1, W0=1, Wm=1, Wd=1), "most permissive stiff-decay pattern (all deg <= 1)")
    report(2, dict(P=2, W1=2, W0=2, Wm=2, Wd=2), "no stiff decay (all deg <= 2)")
    for d in (3, 4, 5, 6):
        report(d, dict(P=d - 1, W1=d - 1, W0=d - 2, Wm=d - 3, Wd=d - 2), "SOSA pattern (d-1,d-1,d-2,d-3,d-2)")
