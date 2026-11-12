"""Shared pytest fixtures for the whole test suite."""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def fixtures_root() -> Path:
    return Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def tiny_dir(fixtures_root: Path) -> Path:
    """Full valid scenario used across Stage 2+ tests."""
    return fixtures_root / "tiny"