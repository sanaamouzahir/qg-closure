#!/bin/bash
# X4 E-form audit, small numpy-only check (Windows, < 100 MB): 32^3 restriction, dt x 16 (128^3 x-range), the PRODUCTION
# factor solver (Jacobi (CO)CG to 1e-3) inside the emulated E-form solve, 10 passes: does |u - u*| stagnate while |G_E|
# and |d| fall?  (The 128^3 Jacobi run was stopped after pass 2 to free WSL RAM for E35.)
cd "$(dirname "$0")"
X4_GRID=32 X4_DTSCALE=16 X4_PASSES=10 X4_PCKIND=prod python -u x4_eform_state.py 2600 1000 450
