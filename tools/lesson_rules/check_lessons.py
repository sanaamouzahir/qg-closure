#!/usr/bin/env python
"""L3a static checks for the lessons registry -- grep-level, portable,
zero-dependency (semgrep rules are the aspirational form; this runs
anywhere python does). Run from repo root or pre-commit:

    python tools/lesson_rules/check_lessons.py [paths...]

Rules (ids from ~/.claude/lessons.yaml):
  L001: np.fft.fft2(X) / torch.fft.fft2(X) where X does not mention
        mask/valid/vm/_vm and the line lacks a '# population:' waiver tag.
  L002: '<something>predict<something> * ' followed by D/U conversion
        factors on the same line, outside audited files.
"""
import re
import sys
from pathlib import Path

AUDITED_L002 = {'closure_forcing.py'}
FFT = re.compile(r'(np|torch)\.fft\.r?fft2?\(([^)]*)\)')
CONV = re.compile(r'predict\w*\([^)]*\)[^\n]*[*][^\n]*(D \* D|U \* U|D\*\*2|U\*\*2)')

def main(paths):
    fails = 0
    files = []
    for p in paths or ['ml_closure']:
        pp = Path(p)
        files += list(pp.rglob('*.py')) if pp.is_dir() else [pp]
    for f in files:
        try:
            lines = f.read_text(errors='ignore').splitlines()
        except OSError:
            continue
        for i, ln in enumerate(lines, 1):
            m = FFT.search(ln)
            if m and 'population:' not in ln:
                arg = m.group(2)
                if not re.search(r'mask|valid|vm\b|_vm|\bmf\b|\* m\b', arg):
                    # look one line up for a masked temp assignment
                    ctx = lines[max(0, i - 3):i]
                    if not any(re.search(r'mask|valid|_vm|\bmf\b', c) for c in ctx):
                        print(f'L001 {f}:{i}: unmasked FFT arg ({arg[:40]}) '
                              f'-- state the population or mask it')
                        fails += 1
            if f.name not in AUDITED_L002 and CONV.search(ln):
                print(f'L002 {f}:{i}: predict output multiplied by a D/U '
                      f'conversion -- check the fitted-constant units')
                fails += 1
    print(f'[check_lessons] {fails} finding(s)')
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
