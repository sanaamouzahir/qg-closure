"""K3: verify p0-p1, p2-p1 against the CURRENT upstream WENO5Base._cr / polynomials() (parsed from source)."""
import ast, json, re, sympy as sp
src = open('code/jaxfluids_upstream/src/jaxfluids/stencils/reconstruction/shock_capturing/weno5_base.py').read()
cr_txt = re.search(r"self\._cr = (\(\(.*?\)\))", src, re.S).group(1)
# parse rationals exactly from the literal text
rows = re.findall(r"\(([^()]*)\)", cr_txt)
cr = [[sp.Rational(*map(int, t.strip().split('/'))) for t in r.split(',')] for r in rows]
u0, u1, u2, u3, u4 = sp.symbols('u_imm u_im u_i u_ip u_ipp')
# polynomials() as written upstream
p0 = cr[0][0]*u0 + cr[0][1]*u1 + cr[0][2]*u2
p1 = cr[1][0]*u1 + cr[1][1]*u2 + cr[1][2]*u3
p2 = cr[2][0]*u2 + cr[2][1]*u3 + cr[2][2]*u4
assert "p_0 = self._cr[0][0] * u_imm + self._cr[0][1] * u_im + self._cr[0][2] * u_i" in src
assert "p_2 = self._cr[2][0] * u_i   + self._cr[2][1] * u_ip + self._cr[2][2] * u_ipp" in src
spec0 = (u0 - 3*u1 + 3*u2 - u3)/3; spec2 = (u1 - 3*u2 + 3*u3 - u4)/6
code0 = (u0 - u3)/3 - (u1 - u2); code2 = (u1 - u4)/6 - (u2 - u3)/2
res = {"cr": [[str(x) for x in r] for r in cr],
       "p0-p1 == spec": sp.simplify(p0 - p1 - spec0) == 0, "p2-p1 == spec": sp.simplify(p2 - p1 - spec2) == 0,
       "p0-p1 == code form": sp.simplify(p0 - p1 - code0) == 0, "p2-p1 == code form": sp.simplify(p2 - p1 - code2) == 0,
       "row sums": [str(sum(r)) for r in cr],
       "stencil slices": re.findall(r"self\.(?:array|stencil)_slices\(.*\)", src),
       "note": "j=0 uses offsets -3..1 (u_imm..u_ipp left-biased); j=1 uses the mirrored offsets 2..-2; reconstruct_xi binds u_imm..u_ipp from s_[j][axis] so the local formulas are the same for both faces."}
print(json.dumps(res, indent=1)); json.dump(res, open('results/k3_sympy.json', 'w'), indent=1)
