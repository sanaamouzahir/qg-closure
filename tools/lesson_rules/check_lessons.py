#!/usr/bin/env python
"""L3a static checks for the lessons registry and for CONVENTIONS.md --
grep-level, portable, zero-dependency (semgrep rules are the aspirational
form; this runs anywhere python does).

    python tools/lesson_rules/check_lessons.py [paths...]
    python tools/lesson_rules/check_lessons.py --list

Default paths: ml_closure, analysis/paper_plots.

WAIVERS.  Every rule accepts an inline waiver on the offending line:

    E = np.abs(np.fft.fft2(om))**2      # convention-ok: unmasked by design,
                                        # this is the filter response, not a
                                        # model-vs-truth diagnostic

The tag is `# convention-ok:` followed by a REASON.  A bare tag with no
reason is itself reported: a waiver without a stated reason is the L014
defect (a justification comment that says nothing is not a justification).

Rules (ids from ~/.claude/lessons.yaml and CONVENTIONS.md sections):

  L001  fft2/rfft2 on an argument that mentions no mask/valid population.
  L002  a predict-like output multiplied by a D/U conversion outside the
        one audited site.
  L019  k built as fftfreq(n)*n and then squared -- the bare mode index
        meeting a physical constant (factor (L/2pi)^2 = 16 at L = 8*pi).
  L021  numpy aliases removed in numpy >= 2 (np.trapz, np.float_, ...).
  S1a   the legacy RING-INDEX band scheme 0-10/10-25/25-50/50-85/85-128
        copied into new code (CONVENTIONS section 1 forbids it).
  S1b   band edges parsed out of a band NAME (int() on a key) instead of
        read from the run's own dealias cut.
  S3    the nominal D = L/20 = 1.256637 used where the coarse-chi D
        (FPC 1.2484) is meant (CONVENTIONS section 3).
  S11   a signed quantity (Pi / T_Z / T_E / eps) wrapped in abs() on a
        plotting line, or a log axis set in a function that plots one
        (CONVENTIONS section 11).
  S12   a ratio formed with no denominator floor or guard in sight
        (CONVENTIONS section 12).
  S13a  an rms taken as sqrt(<x^2>) with no <x>^2 subtracted
        (CONVENTIONS section 13).
  S13b  a cross accumulator (s_uv / s_*_uv) used with no <x><y> subtracted.
"""
import argparse
import re
import sys
from pathlib import Path

DEFAULT_PATHS = ('ml_closure', 'analysis/paper_plots')

# files that legitimately define/document the banned forms
EXEMPT_FILES = {
    'check_lessons.py',      # this file quotes every pattern it forbids
    'metrics.py',            # the single source: it DEFINES the right forms
    'labguard.py',
}
AUDITED_L002 = {'closure_forcing.py'}

WAIVER = re.compile(r'#\s*convention-ok\s*:?\s*(.*)$')

FFT = re.compile(r'(np|torch)\.fft\.r?fft2?\(([^)]*)\)')
CONV = re.compile(r'predict\w*\([^)]*\)[^\n]*[*][^\n]*'
                  r'(D \* D|U \* U|D\*\*2|U\*\*2)')
KIDX = re.compile(r'fftfreq\([^)]*\)\s*\*\s*\w+')
KSQ = re.compile(r'\*\*\s*2|\bsquare\(|\*\s*k[mx2]?\b')
NP2 = re.compile(r'\bnp\.(trapz|float_|alltrue|in1d|product|cumproduct|'
                 r'sometrue|round_)\b')
# the version-agnostic alias idiom is the FIX, not the defect
NP2_OK = re.compile(r'getattr\(\s*np\s*,\s*[\'"](?:trapezoid|float64|all|'
                    r'isin|prod|cumprod|any|round)[\'"]')
# the LEGACY ring-index scheme is identified by its own distinctive top
# edges (85 -> 128); a generic (25, 50) is the metrics BAND_SPECS scheme
# and is legitimate index binning.
LEGACY_BANDS = re.compile(r'85\s*[,.)]\s*1?2?8|\b0\s*,\s*10\b[^\n]*'
                          r'\b10\s*,\s*25\b')
# a band edge written as a LITERAL that is really the dealias cut
HARDCODED_DEALIAS = re.compile(r'[,(\[]\s*(2[34]\d|0\.9\d\s*\*)\s*[,)\]]')
NAME_EDGE = re.compile(r'int\(\s*\w*(?:key|col|band|name)\w*\s*\[|'
                       r'(?:key|col|band|name)\w*\.(?:split|lstrip|strip|'
                       r'replace)\([^)]*\)[^\n]*int\(|'
                       r're\.\w+\(\s*r?[\'"][^\'"]*k\(\\d')
D_NOMINAL = re.compile(r'1\.2566\d*|\bL\s*/\s*20(?:\.0)?\b|'
                       r'\bLx\s*/\s*20(?:\.0)?\b')
SIGNED = r'(?:T_Z|T_E|TZ|TE|Pi|pi_|eps(?:Z)?|transfer|backscatter)'
ABS_SIGNED = re.compile(r'(?:np\.)?abs\(\s*[^)]*' + SIGNED)
LOGAX = re.compile(r"set_[xy]scale\(\s*['\"]log['\"]|loglog\(|semilog[xy]\(")
RATIO = re.compile(r'\b\w*(?:ratio|rel_|frac|_over_|amp)\w*\s*=\s*'
                   r'[^=\n]*[^\s/]\s*/\s*[^/\n]')
RATIO_GUARD = re.compile(r'safe_ratio|floor|clamp|clip|maximum|minimum|'
                         r'np\.where|errstate|masked|1e-\d+|guard')
SQRT_UNCENTRED = re.compile(r'(?:np\.|torch\.)?sqrt\(\s*([^()]*)\)')
# only ACCUMULATOR-shaped second-moment names, so a strain-rate
# sqrt(S11**2 + S12**2) is not mistaken for an rms.
SQRT_TOKEN = re.compile(r'\b(?:\w+_)?s_(?:om|u|v|w|Pi|pi|E|Z|q)\w*2\b|'
                        r'\bmean_\w*(?:sq|2)\b|\b\w+_ms\b')
CROSS = re.compile(r'\b(\w*s_uv)\b')
# an accumulator being BUILT (zeroed, incremented, declared) is not a use
CROSS_DECL = re.compile(r'zeros|zeros_like|\+=|empty|full|dtype=|'
                        r'^\s*[\'"]|def |import |savez|\bkeys?\b|'
                        r'for key in|in \(|in \[')


def _waived(line):
    m = WAIVER.search(line)
    if not m:
        return None
    return m.group(1).strip()


def _ctx(lines, i, back=3, fwd=1):
    return ' '.join(lines[max(0, i - 1 - back):min(len(lines), i + fwd)])


def scan_file(f):
    """[(rule, lineno, message)] for one file."""
    out = []
    try:
        lines = f.read_text(encoding='utf-8', errors='ignore').splitlines()
    except OSError:
        return out
    if f.name in EXEMPT_FILES:
        return out
    src = '\n'.join(lines)
    plots = bool(re.search(r'matplotlib|plt\.', src))

    for i, ln in enumerate(lines, 1):
        code = ln.split('#')[0]
        w = _waived(ln)
        if w is not None and not w:
            out.append(('L014', i, 'bare "# convention-ok" with no reason -- '
                                   'a waiver without a stated reason is not '
                                   'a justification'))
            continue
        if w:
            continue

        # ---- L001: unmasked transform ---------------------------------
        m = FFT.search(code)
        if m and 'population:' not in ln:
            arg = m.group(2)
            if not re.search(r'mask|valid|vm\b|_vm|\bmf\b|\* m\b|_zeroed',
                             arg):
                if not re.search(r'mask|valid|_vm|\bmf\b|_zeroed',
                                 _ctx(lines, i)):
                    out.append(('L001', i, f'unmasked transform argument '
                                           f'({arg[:44]}) -- state the '
                                           f'population or mask it'))

        # ---- L002: units ------------------------------------------------
        if f.name not in AUDITED_L002 and CONV.search(code):
            out.append(('L002', i, 'predict output multiplied by a D/U '
                                   'conversion -- read the fitted-constant '
                                   'units first'))

        # ---- L019: index k meeting a physical constant --------------------
        if KIDX.search(code) and KSQ.search(code) and '2 * np.pi' not in code \
                and '2*np.pi' not in code and '2.0 * np.pi' not in code:
            out.append(('L019', i, 'k built from fftfreq(n)*n and squared -- '
                                   'use k_phys = 2*pi*index/L (factor 16 at '
                                   'L = 8*pi)'))

        # ---- L021: numpy 2 removals ---------------------------------------
        m = NP2.search(code)
        if m and not NP2_OK.search(code):
            out.append(('L021', i, f'np.{m.group(1)} was removed in numpy 2 '
                                   f'-- resolve an alias at import instead'))

        # ---- S1: band edges -----------------------------------------------
        if LEGACY_BANDS.search(code) and re.search(r'band|edge|shell|k_?lo|'
                                                   r'k_?hi', code, re.I):
            out.append(('S1a', i, 'the legacy RING-INDEX band scheme '
                                  '(0-10/10-25/25-50/50-85/85-128) copied '
                                  'into new code -- CONVENTIONS section 1'))
        if NAME_EDGE.search(code) and re.search(r'band|k\d', code):
            out.append(('S1b', i, 'band edges parsed out of a NAME -- read '
                                  'them from the run\'s own dealias cut '
                                  '(metrics.band_edges_index)'))
        if HARDCODED_DEALIAS.search(code) and re.search(r'band|edge', code,
                                                        re.I):
            if 'k_dealias' not in _ctx(lines, i, 8, 4):
                out.append(('S1b', i, 'a band edge near the dealias cut '
                                      'written as a LITERAL -- take it from '
                                      "the run's own k_dealias "
                                      '(metrics.band_edges_index)'))

        # ---- S3: nominal D --------------------------------------------------
        if D_NOMINAL.search(code) and re.search(r'\bD\b|diam|nondim|omega_?s|'
                                                r'\bPi\b', code):
            out.append(('S3', i, 'the nominal L/20 = 1.256637 where the '
                                 'coarse-chi D is meant (FPC 1.2484) -- '
                                 'CONVENTIONS section 3'))

        # ---- S11: signed on a log axis / inside abs() ------------------------
        if plots and ABS_SIGNED.search(code):
            out.append(('S11', i, 'abs() of a signed transfer -- the sign IS '
                                  'the physics (L005); use linear or symlog'))
        if plots and LOGAX.search(code) and re.search(SIGNED, _ctx(lines, i, 6, 3)):
            out.append(('S11', i, 'log axis in a block that plots a signed '
                                  'quantity -- CONVENTIONS section 11 '
                                  '(linear, or symlog with a stated '
                                  'linthresh)'))

        # ---- S12: unguarded ratio -------------------------------------------
        if RATIO.search(code) and not RATIO_GUARD.search(_ctx(lines, i, 2, 2)):
            out.append(('S12', i, 'ratio formed with no denominator floor in '
                                  'sight -- CONVENTIONS section 12 '
                                  '(metrics.safe_ratio)'))

        # ---- S13: uncentred moments ------------------------------------------
        m = SQRT_UNCENTRED.search(code)
        if m and SQRT_TOKEN.search(m.group(1)) and '-' not in m.group(1):
            if not re.search(r'\bvar|central|_c\b|centred|centered',
                             _ctx(lines, i, 2, 1)):
                out.append(('S13a', i, f'sqrt({m.group(1).strip()[:40]}) -- '
                                       f'rms is sqrt(<x^2> - <x>^2), never '
                                       f'sqrt(<x^2>) (CONVENTIONS s13)'))
        m = CROSS.search(code)
        if m and '-' not in code.split(m.group(1))[-1] and '=' in code \
                and not CROSS_DECL.search(code):
            if not re.search(r'-\s*\w*(?:mu|mean|m_u|s_u)\b',
                             _ctx(lines, i, 1, 2)):
                out.append(('S13b', i, f'{m.group(1)} used with no <u><v> '
                                       f'subtracted -- <u\'v\'> = <uv> - '
                                       f'<u><v> (CONVENTIONS s13); this '
                                       f'omission FLIPPED THE SIGN once'))
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('paths', nargs='*', default=None)
    ap.add_argument('--list', action='store_true',
                    help='print the rule ids and exit')
    ap.add_argument('--rule', action='append', default=None,
                    help='restrict to these rule ids')
    a = ap.parse_args(argv)
    if a.list:
        for ln in __doc__.split('Rules (')[1].splitlines()[1:]:
            if ln.strip():
                print(ln)
        return 0
    files = []
    for p in (a.paths or DEFAULT_PATHS):
        pp = Path(p)
        files += sorted(pp.rglob('*.py')) if pp.is_dir() else [pp]
    n = 0
    by_rule = {}
    for f in files:
        for rule, i, msg in scan_file(f):
            if a.rule and rule not in a.rule:
                continue
            print(f'{rule} {f}:{i}: {msg}')
            by_rule[rule] = by_rule.get(rule, 0) + 1
            n += 1
    if by_rule:
        print('[check_lessons] by rule: '
              + ', '.join(f'{k}={v}' for k, v in sorted(by_rule.items())))
    print(f'[check_lessons] {n} finding(s) over {len(files)} file(s)')
    return 1 if n else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
