"""Compare two preflight.json files key by key (P3 pre-flight equivalence, refreshed vs archived code).
Ignored keys (and only these): build_s (wall time), devices (host device list), case_json (path of the scratch copy).
Every other leaf is compared exactly; each differing key is printed with both values and, for numbers, the relative
difference.  Exit 0 iff no differing key.
Usage: python preflight_equiv_cmp.py ARCHIVED.json NEW.json
"""
import json, sys

IGNORE = {"build_s", "devices", "case_json"}


def leaves(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            if k in IGNORE:
                continue
            yield from leaves(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, d


def main():
    a = dict(leaves(json.load(open(sys.argv[1]))))
    b = dict(leaves(json.load(open(sys.argv[2]))))
    diff = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, "<missing>"), b.get(k, "<missing>")
        if va != vb:
            rel = ""
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
                rel = f" rel={abs(va - vb) / max(abs(va), 1e-300):.3e}"
            diff.append(f"  DIFF {k}: archived={va!r} new={vb!r}{rel}")
    print(f"preflight equivalence {sys.argv[1]} vs {sys.argv[2]}: {len(a)} / {len(b)} leaves compared, "
          f"{len(diff)} differing (ignored: {sorted(IGNORE)})")
    print("\n".join(diff) if diff else "  IDENTICAL")
    sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
