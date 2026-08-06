#!/usr/bin/env python3
"""Repository entry point for the hash-bound paper-cell evaluator."""

from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attackweaver.paper_cell_evaluator import main


if __name__ == "__main__":
    raise SystemExit(main())
