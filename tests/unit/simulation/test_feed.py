"""A2 incident feed tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.domain.entities import Incident, Priority
from src.simulation.feed import (
    GeneratorIncidentFeed,
    IncidentFeed,
    StaticIncidentFeed,
)


def _incident(iid: str, ts: float) -> Incident:
    return Incident(
        incident_id=iid,
        location="N1",
        priority=Priority.HIGH,
        deadline=10_000.0,
        required_capability="First aid",
        timestamp=ts,
        time_required=10.0,
    )


def test_static_feed_releases_at_exact_timestamps_once() -> None:
    feed = StaticIncidentFeed(
        [_incident("I3", 60.0), _incident("I1", 0.0), _incident("I2", 50.0)]
    )
    assert isinstance(feed, IncidentFeed)
    assert feed.next_release_time(0.0) == 0.0
    assert [i.incident_id for i in feed.poll(0.0)] == ["I1"]
    assert feed.poll(49.999) == []
    assert feed.next_release_time(49.999) == 50.0
    assert [i.incident_id for i in feed.poll(50.0)] == ["I2"]
    assert [i.incident_id for i in feed.poll(100.0)] == ["I3"]
    assert feed.poll(100.0) == []
    assert feed.next_release_time(100.0) is None


def test_empty_static_feed_is_exhausted() -> None:
    feed = StaticIncidentFeed([])
    assert feed.poll(0.0) == []
    assert feed.next_release_time(0.0) is None


class _FakeGenerator:
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = rows
        self.index = 0
        self.calls: list[float] = []

    def release_until(self, now: float) -> list[dict[str, str]]:
        self.calls.append(now)
        released = []
        while self.index < len(self.rows):
            row = self.rows[self.index]
            if float(row["timestamp"]) > now:
                break
            released.append(row.copy())
            self.index += 1
        return released


def _row(iid: str, ts: float) -> dict[str, str]:
    return {
        "incident_id": iid,
        "location": "N1",
        "priority": "High",
        "deadline": "1000",
        "required_capability": "First aid;Rescue",
        "timestamp": str(ts),
        "time_required": "10",
    }


def test_generator_feed_polls_on_grid_and_converts_rows() -> None:
    fake = _FakeGenerator([_row("I1", 0), _row("I2", 30), _row("I3", 90)])
    feed = GeneratorIncidentFeed(
        generator=fake, poll_interval=60.0, horizon=180.0
    )
    assert feed.next_release_time(0.0) == 60.0
    released = feed.poll(60.0)
    assert [i.incident_id for i in released] == ["I1", "I2"]
    assert released[0].required_capabilities == frozenset(
        {"First aid", "Rescue"}
    )
    assert feed.poll(60.0) == []
    assert [i.incident_id for i in feed.poll(120.0)] == ["I3"]
    assert feed.next_release_time(120.0) == 180.0
    assert feed.next_release_time(180.0) is None
    assert fake.calls == [60.0, 60.0, 120.0]


def test_generator_feed_rejects_time_going_backwards() -> None:
    feed = GeneratorIncidentFeed(
        generator=_FakeGenerator([]), poll_interval=60.0, horizon=180.0
    )
    feed.poll(60.0)
    with pytest.raises(ValueError, match="nondecreasing"):
        feed.poll(30.0)


def test_real_generator_matches_generated_csv_prefix() -> None:
    root = Path(__file__).resolve().parents[3]
    generator_dir = root / "Assignment_2_Emergency_Response"
    if not (generator_dir / "incident_generator.py").is_file():
        pytest.skip("A2 starter pack not available")

    import importlib
    import sys

    sys.path.insert(0, str(generator_dir))
    try:
        module = importlib.import_module("incident_generator")
    finally:
        sys.path.remove(str(generator_dir))

    full = module.generate_incidents(seed=42, day=0, split="training")
    expected = [
        row for row in full if float(row["timestamp"]) <= 600.0
    ]
    feed = GeneratorIncidentFeed(
        seed=42,
        day=0,
        split="training",
        horizon=600.0,
        generator_dir=generator_dir,
    )
    released = feed.poll(600.0)
    assert [i.incident_id for i in released] == [
        row["incident_id"] for row in expected
    ]
    assert [i.timestamp for i in released] == [
        float(row["timestamp"]) for row in expected
    ]
