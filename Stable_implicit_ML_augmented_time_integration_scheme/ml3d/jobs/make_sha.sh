#!/bin/bash
# Write ml3d/jobs/SHA256.txt: the sha256 of every .py / .json / .slurm file of ml3d/ and integrators/ (run from the SI root
# after the last edit, laptop or ORCD; the lane job refuses to run on any difference).
set -eu
find ml3d integrators -type f \( -name '*.py' -o -name '*.json' -o -name '*.slurm' -o -name '*.sh' \) \
     -not -path '*/__pycache__/*' -not -path 'ml3d/jobs/results/*' -not -name 'SHA256.txt' | sort | xargs sha256sum > ml3d/jobs/SHA256.txt
wc -l ml3d/jobs/SHA256.txt
