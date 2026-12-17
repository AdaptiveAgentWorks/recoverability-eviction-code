#!/usr/bin/env python3
"""Generate the current main table and shared values from versioned evidence."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/build_revision_artifacts.py"), run_name="__main__")
