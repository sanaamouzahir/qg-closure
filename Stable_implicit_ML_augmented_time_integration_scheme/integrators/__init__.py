"""integrators: baseline integrators, our scheme (merged latest agreed version) and the RHS adapters.  See README.md."""
import os as _os

VERSION = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "VERSION"), encoding="utf-8").read().strip()
