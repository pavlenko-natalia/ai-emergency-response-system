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


@pytest.fixture(scope="session")
def a2_tiny_dir(fixtures_root: Path) -> Path:
    """Small A2 scenario with shifts and multi-skill incidents."""
    return fixtures_root / "a2_tiny"