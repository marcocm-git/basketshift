"""Shared pytest setup for the BasketShift test suite.

Sets MPLCONFIGDIR before anything (transitively) imports matplotlib so test
collection never trips over the read-only default cache in this environment,
and exposes one session-scoped BasketShift built against the real CSV + model.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Must happen before any import that may pull in matplotlib.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from app.recommender import BasketShift  # noqa: E402


@pytest.fixture(scope="session")
def bs() -> BasketShift:
    """Build the real Spain source + global target engine once (cached swap index)."""
    return BasketShift()
