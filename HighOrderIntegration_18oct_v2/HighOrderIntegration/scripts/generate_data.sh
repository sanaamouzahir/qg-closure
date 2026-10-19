#!/bin/bash
# cluster template: generate the records of one split, W workers (resumable; one folder per run)
# usage: scripts/generate_data.sh train 32
cd "$(dirname "$0")/.." && python3 -m HighOrderIntegration.ml.training.datasets generate "$1" --workers "${2:-8}"
