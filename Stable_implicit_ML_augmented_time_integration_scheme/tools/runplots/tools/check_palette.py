"""Recompute the lane palette's colour-distance figures quoted in runplots/conventions.py and the README.

    python tools/runplots/tools/check_palette.py     (from the project root; numpy only, matplotlib not needed)

Minimum pairwise CIELAB dE76 (sRGB -> linear -> XYZ D65 -> L*a*b*) over (a) all LANE_COLORS slots and (b) the P2
colours in use = the distinct slots of LANE_SLOT without the P1 lanes (k0, 10k0) and the P3 lanes (reported as (c)), in normal vision and under
Machado-2009 (severity 1.0) deutan and protan simulation (matrices applied to linear RGB, clipped to [0, 1], re-encoded
to sRGB and rounded to 8 bits -- the displayable simulated colour -- before the Lab conversion).
'CVD' = the smaller of the deutan and protan minima -- the number quoted as 'deutan/protan'.
"""
import ast, itertools, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONV = os.path.join(HERE, "..", "conventions.py")                   # tools/runplots/conventions.py (restructure 2026-09-25)
P1_LANES = ("k0", "10k0")

MACHADO = {                                                       # Machado, Oliveira & Fernandes (2009), severity 1.0
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
}
M_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
WHITE = M_XYZ @ np.ones(3)


def read_palette():
    """LANE_COLORS, LANE_SLOT and P3_LANE_PREFIXES literals parsed from conventions.py (no matplotlib import; the P3
    prefixes are read from the one definition, so a new P3 lane family cannot drift out of the P3 set)"""
    tree = ast.parse(open(CONV, encoding="utf-8").read()); out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("LANE_COLORS", "LANE_SLOT", "P3_LANE_PREFIXES"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out["LANE_COLORS"], out["LANE_SLOT"], out["P3_LANE_PREFIXES"]


def lin(hexes):
    c = np.array([[int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)] for h in hexes])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(rgb_lin):
    xyz = rgb_lin @ M_XYZ.T / WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def min_de(hexes, sim=None):
    rgb = lin(hexes)
    if sim is not None:                                           # simulate, re-encode and quantize to a displayable 8-bit colour
        c = np.clip(rgb @ MACHADO[sim].T, 0.0, 1.0)
        c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
        rgb = lin(["#" + "".join(f"{int(round(v * 255)):02X}" for v in row) for row in c])
    L = lab(rgb)
    d, pair = min((float(np.linalg.norm(L[i] - L[j])), (i, j)) for i, j in itertools.combinations(range(len(hexes)), 2))
    return d, (hexes[pair[0]], hexes[pair[1]])


def report(title, hexes):
    n, pn = min_de(hexes); d, pd_ = min_de(hexes, "deutan"); p, pp = min_de(hexes, "protan")
    print(f"{title}: {len(hexes)} colours")
    print(f"    normal  min dE76 = {n:.1f}   pair {pn}")
    print(f"    deutan  min dE76 = {d:.1f}   pair {pd_}")
    print(f"    protan  min dE76 = {p:.1f}   pair {pp}")
    print(f"    quoted: {n:.1f} (normal) / {min(d, p):.1f} (deutan/protan)")
    return n, min(d, p)


if __name__ == "__main__":
    colors, slots, P3_PREFIXES = read_palette()
    p2 = sorted({s for lane, s in slots.items() if lane not in P1_LANES and not lane.startswith(P3_PREFIXES)})
    p3 = sorted({s for lane, s in slots.items() if lane.startswith(P3_PREFIXES)})
    a = report("all LANE_COLORS slots", colors)
    b = report("P2 colours in use (LANE_SLOT without k0/10k0 and the P3 lanes)", [colors[s] for s in p2])
    report(f"P3 colours in use (LANE_SLOT lanes {'/'.join(P3_PREFIXES)})", [colors[s] for s in p3])
    expect = [float(x) for x in sys.argv[1:5]]                    # optional: expected numbers -> exit 1 on mismatch
    if expect and [round(v, 1) for v in (*a, *b)] != expect:
        print(f"MISMATCH: computed {[round(v, 1) for v in (*a, *b)]} vs expected {expect}"); sys.exit(1)
