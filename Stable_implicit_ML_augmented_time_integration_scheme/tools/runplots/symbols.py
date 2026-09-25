"""Math-symbol extraction from matplotlib mathtext strings (user order 2026-09-25, B: every symbol shown on a figure is
defined in its definitions block).  No matplotlib import: used at draw time by conventions.finalize and, as the same
measuring instrument, by tools/check_plots.py on the texts recorded in the sidecars.

    symbols(text) -> set of symbol tokens in the $...$ segments of `text` (text outside $...$ is not math: ignored)

Token = base [+ "_" + flattened subscript]:
    base      a Latin letter (x, T, p ...), a Greek command (\\rho -> "\\rho"), a bold letter/Greek (\\mathbf{v} -> "v",
              \\boldsymbol{\\tau} -> "\\tau"), or \\Delta + the next symbol (\\Delta x -> "\\Delta x")
    subscript flattened literally: T_0 -> "T_0", \\lambda_{\\mathrm{diff}} -> "\\lambda_diff", \\alpha_{\\max} -> "\\alpha_max",
              \\mathbf{x}_k -> "x_k"
Superscripts of a symbol are parsed for symbols of their own (T^{b} -> T, b; t^{2} -> t).  Operators (\\max \\exp \\sum
\\partial \\nabla \\frac \\sqrt ...) are not symbols; their sub/superscripts and arguments are parsed (\\partial_t -> t,
\\max_r -> r).  \\mathrm{...} / \\mathdefault{...} / \\text{...} content is not math (d in \\mathrm{d}V; tick labels).
Digits and punctuation are not symbols.
"""
import re

GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta", "iota", "kappa",
         "lambda", "mu", "nu", "xi", "pi", "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon", "phi", "varphi",
         "chi", "psi", "omega", "Gamma", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega"}
BOLD = {"mathbf", "boldsymbol", "bm", "mathit", "mathbfit"}
TEXTLIKE = {"mathrm", "mathdefault", "text", "operatorname", "mathsf", "mathtt"}
# everything else that is a command is an operator / spacing / relation: ignored, its arguments are parsed as math


def _group(s, i):
    """argument starting at s[i] (after optional spaces): '{...}' (balanced), a \\command, or one character;
    returns (content, next index)"""
    while i < len(s) and s[i] == " ": i += 1
    if i >= len(s): return "", i
    if s[i] == "{":
        depth, j = 0, i
        while j < len(s):
            if s[j] == "{": depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0: return s[i + 1:j], j + 1
            j += 1
        return s[i + 1:], len(s)
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def _flat(sub):
    """subscript text -> flat label: \\mathrm{diff} -> diff, \\max -> max, {s} -> s"""
    sub = re.sub(r"\\(?:mathrm|text|mathdefault|operatorname|mathbf|boldsymbol)\s*", "", sub)
    sub = re.sub(r"\\[,;:! ]", "", sub)
    return re.sub(r"[{}\\\s]", "", sub)


def _math_tokens(s):
    toks = set()
    i, n = 0, len(s)
    pending_delta = False

    def attach(base, i):
        """base symbol at s[i:]: absorb _sub (into the token) and ^sup (parsed for its own symbols)"""
        name = base
        while i < n:
            j = i
            while j < n and s[j] == " ": j += 1
            if j < n and s[j] == "_":
                sub, i = _group(s, j + 1); name = f"{name}_{_flat(sub)}"
            elif j < n and s[j] == "^":
                sup, i = _group(s, j + 1); toks.update(_math_tokens(sup))
            elif j < n and s[j] == "'":
                i = j + 1
            else:
                break
        return name, i

    while i < n:
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:]); cmd = m.group(1); i += len(m.group(0))
            if cmd in BOLD:
                arg, i = _group(s, i)
                inner = _math_tokens(arg)
                base = next(iter(inner)) if len(inner) == 1 else None
                if base is None:
                    toks.update(inner); continue
                tok, i = attach(base, i)
            elif cmd in TEXTLIKE:
                _, i = _group(s, i); continue
            elif cmd in GREEK:
                tok, i = attach("\\" + cmd, i)
            elif cmd == "Delta":
                pending_delta = True; continue
            else:
                continue                                          # operator / spacing / relation
            if pending_delta:
                tok = "\\Delta " + tok; pending_delta = False
            toks.add(tok)
        elif c.isalpha():
            tok, i = attach(c, i + 1)
            if pending_delta:
                tok = "\\Delta " + tok; pending_delta = False
            toks.add(tok)
        elif c in "_^":
            arg, i = _group(s, i + 1); toks.update(_math_tokens(arg))
        else:
            if c not in " {}": pending_delta = False if c not in " " else pending_delta
            i += 1
    return toks


def math_segments(text):
    """the $...$ segments of a matplotlib text (\\$ is a literal dollar)"""
    parts = re.split(r"(?<!\\)\$", text or "")
    return parts[1::2]


def symbols(text):
    out = set()
    for seg in math_segments(text):
        out |= _math_tokens(seg)
    return out


def symbols_of(texts):
    out = set()
    for t in texts:
        out |= symbols(t)
    return out
