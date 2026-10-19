#!/bin/bash
cd "$(dirname "$0")/.." && for g in "$@"; do python3 -m HighOrderIntegration.benchmark.compare "$g" SANAA5-ML ARK3; done
