#!/usr/bin/env python3

"""
Import this into every file that wants to use laplace
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "output"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def output_path(name):
    path = OUTPUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path