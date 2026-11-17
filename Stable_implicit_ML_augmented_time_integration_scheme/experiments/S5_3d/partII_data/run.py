"""run.py -- the Part II data package entry (one subcommand per protocol / converter; see README.md).
    python -B run.py <subcommand> --config CONFIG.yaml [--set dotted.key=value ...] [--dry-run]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2d import cli  # noqa: E402

if __name__ == "__main__":
    sys.exit(cli.main())
