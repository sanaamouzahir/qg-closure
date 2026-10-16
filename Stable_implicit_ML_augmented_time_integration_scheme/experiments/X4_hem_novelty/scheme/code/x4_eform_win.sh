#!/bin/bash
# X4 E-form audit, small numpy-only check on Windows (coordinator 19:2x: < 500 MB allowed while E35 runs; no WSL job).
# Factor solves of the emulated preconditioner by MG-GMRES to 1e-3 (Jacobi COCG stalled: >15 min per pass).
# 64^3 restriction of H1_128, dt x 4 (keeps the 128^3 x-range), 8 passes.  Peak ~0.2 GB.
cd "$(dirname "$0")"
X4_GRID=64 X4_DTSCALE=4 X4_PASSES=8 X4_PCKIND=tight python -u x4_eform_state.py 2600 1000 450
