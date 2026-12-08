"""Locations inside a checkout of the repository."""

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
"""The checkout that holds the package, when it is installed in editable mode."""

SUITES_DIR = REPOSITORY_ROOT / "suites"
"""The folder with the benchmark suites that ship with the repository."""

TASKS_DIR = REPOSITORY_ROOT / "tasks"
"""The folder with the SkyPilot task files."""
