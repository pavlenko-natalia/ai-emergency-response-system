"""Unit tests for src.domain.entities (Stage 1)."""
from __future__ import annotations

import dataclasses
import json

import pytest

from src.domain.entities import (
    Availability,
    Incident,
    Node,
    Priority,
    ReportSource,
    Responder,
    Road,
    RoadReport,
    RoadStatus,
    TrafficState,
    Weather,
)


# ---------------------------------------------------------------------------
# Enum round-trips and JSON serialisation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "enum_cls,value",
    [
        (Availability, "Available"),
        (Availability, "Busy"),
        (Priority, "Critical"),
        (Priority, "High"),
        (Priority, "Medium"),
        (Priority, "Low"),
        (RoadStatus, "Open"),
        (RoadStatus, "Congested"),
        (RoadStatus, "Blocked"),
        (TrafficState, "Low"),
        (TrafficState, "Medium"),
        (TrafficState, "High"),
        (Weather, "Clear"),
        (Weather, "Rain"),
        (Weather, "Storm"),
        (ReportSource, "Citizen"),
        (ReportSource, "Police"),
        (ReportSource, "Sensor"),
    ],
)
def test_enum_from_string_roundtrip(enum_cls, value):
    assert enum_cls(value).value == value


def test_enum_identity_from_string():
    assert Priority("Critical") is Priority.CRITICAL


def test_enum_is_str_subclass():
    assert isinstance(Priority.CRITICAL, str)


def test_enum_str_returns_value():
    # Requires the _StrEnum override; plain (str, Enum) on 3.10 would give
    # "Priority.CRITICAL" here.
    assert str(Priority.CRITICAL) == "Critical"


def test_enum_json_serialises_to_value():
    assert json.dumps(Priority.CRITICAL) == '"Critical"'


def test_enum_json_roundtrip_in_dict():
    payload = {"priority": Priority.CRITICAL, "state": TrafficState.HIGH}
    encoded = json.dumps(payload)
    assert encoded == '{"priority": "Critical", "state": "High"}'
    assert json.loads(encoded) == {"priority": "Critical", "state": "High"}


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def test_node_constructs():
    n = Node(id="N1", name="Node 1", x=0.0, y=0.0, type="normal")
    assert n.id == "N1"
    assert n.type == "normal"


def test_node_rejects_empty_id():
    with pytest.raises(ValueError, match="Node.id"):
        Node(id="", name="x", x=0.0, y=0.0, type="normal")


# ---------------------------------------------------------------------------
# Road
# ---------------------------------------------------------------------------

def _make_road(**overrides) -> Road:
    base = dict(src="N5", dst="N16", distance=100.0, speed=10.0, road_type="main")
    base.update(overrides)
    return Road(**base)


def test_road_constructs():
    r = _make_road()
    assert r.src == "N5"
    assert r.dst == "N16"
    assert r.distance == 100.0
    assert r.speed == 10.0


@pytest.mark.parametrize("bad_distance", [0.0, -1.0, -0.001])
def test_road_rejects_nonpositive_distance(bad_distance):
    with pytest.raises(ValueError, match="Road.distance"):
        _make_road(distance=bad_distance)


@pytest.mark.parametrize("bad_speed", [0.0, -5.0, -0.001])
def test_road_rejects_nonpositive_speed(bad_speed):
    with pytest.raises(ValueError, match="Road.speed"):
        _make_road(speed=bad_speed)


# ---------------------------------------------------------------------------
# Responder
# ---------------------------------------------------------------------------

def _make_responder(**overrides) -> Responder:
    base = dict(
        responder_id="R1",
        type="Ambulance",
        start_location="H1",
        capabilities=frozenset({"CPR"}),
        availability=Availability.AVAILABLE,
        time_until_available=0.0,
    )
    base.update(overrides)
    return Responder(**base)


def test_responder_capabilities_cast_from_list():
    r = _make_responder(capabilities=["CPR", "First aid"])
    assert isinstance(r.capabilities, frozenset)
    assert "CPR" in r.capabilities
    assert "First aid" in r.capabilities


def test_responder_capabilities_cast_from_tuple():
    r = _make_responder(capabilities=("CPR",))
    assert r.capabilities == frozenset({"CPR"})


def test_responder_capabilities_cast_from_set():
    r = _make_responder(capabilities={"CPR", "First aid"})
    assert r.capabilities == frozenset({"CPR", "First aid"})


def test_responder_capabilities_idempotent_from_frozenset():
    original = frozenset({"CPR"})
    r = _make_responder(capabilities=original)
    assert r.capabilities == original


def test_responder_empty_capabilities_allowed():
    # The loader will warn about empty capabilities; the entity accepts them.
    r = _make_responder(capabilities=frozenset())
    assert r.capabilities == frozenset()


def test_responder_accepts_availability_string():
    r = _make_responder(availability="Available")  # type: ignore[arg-type]
    assert r.availability is Availability.AVAILABLE


def test_responder_rejects_unknown_availability_string():
    with pytest.raises(ValueError):
        _make_responder(availability="Sleeping")  # type: ignore[arg-type]


def test_responder_rejects_negative_time_until_available():
    with pytest.raises(ValueError, match="time_until_available"):
        _make_responder(time_until_available=-1.0)


def test_responder_allows_zero_time_until_available():
    r = _make_responder(time_until_available=0.0)
    assert r.time_until_available == 0.0


# ---------------------------------------------------------------------------
# Incident
# ---------------------------------------------------------------------------

def _make_incident(**overrides) -> Incident:
    base = dict(
        incident_id="I1",
        location="N1",
        priority=Priority.CRITICAL,
        deadline=800.0,
        required_capability="Medical emergency",
        timestamp=0.0,
        time_required=15.0,
    )
    base.update(overrides)
    return Incident(**base)


def test_incident_constructs():
    i = _make_incident()
    assert i.priority is Priority.CRITICAL
    assert i.incident_id == "I1"


def test_incident_accepts_priority_string():
    i = _make_incident(priority="High")  # type: ignore[arg-type]
    assert i.priority is Priority.HIGH


def test_incident_rejects_unknown_priority_string():
    with pytest.raises(ValueError):
        _make_incident(priority="Urgent")  # type: ignore[arg-type]


def test_incident_rejects_negative_timestamp():
    with pytest.raises(ValueError, match="timestamp"):
        _make_incident(timestamp=-0.1)


@pytest.mark.parametrize("bad_required", [0.0, -1.0, -0.001])
def test_incident_rejects_nonpositive_time_required(bad_required):
    with pytest.raises(ValueError, match="time_required"):
        _make_incident(time_required=bad_required)


def test_incident_allows_deadline_before_timestamp():
    # An "already overdue" incident is still representable; the allocator
    # will simply record a deadline miss.
    i = _make_incident(timestamp=100.0, deadline=50.0)
    assert i.deadline < i.timestamp


# ---------------------------------------------------------------------------
# RoadReport
# ---------------------------------------------------------------------------

def test_road_report_constructs():
    rr = RoadReport(
        src="N5",
        dst="N16",
        weather=Weather.RAIN,
        source=ReportSource.CITIZEN,
        reported_status=RoadStatus.BLOCKED,
    )
    assert rr.reported_status is RoadStatus.BLOCKED


def test_road_report_accepts_raw_strings():
    rr = RoadReport(
        src="N5",
        dst="N16",
        weather="Rain",             # type: ignore[arg-type]
        source="Police",            # type: ignore[arg-type]
        reported_status="Congested",  # type: ignore[arg-type]
    )
    assert rr.weather is Weather.RAIN
    assert rr.source is ReportSource.POLICE
    assert rr.reported_status is RoadStatus.CONGESTED


def test_road_report_rejects_unknown_status():
    with pytest.raises(ValueError):
        RoadReport(
            src="N5",
            dst="N16",
            weather=Weather.RAIN,
            source=ReportSource.CITIZEN,
            reported_status="Flooded",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Immutability + hashability across all entities
# ---------------------------------------------------------------------------

_ALL_ENTITIES = [
    Node(id="N1", name="n", x=0.0, y=0.0, type="normal"),
    Road(src="A", dst="B", distance=1.0, speed=1.0, road_type="main"),
    Responder(
        responder_id="R1",
        type="Ambulance",
        start_location="H1",
        capabilities=frozenset({"CPR"}),
        availability=Availability.AVAILABLE,
        time_until_available=0.0,
    ),
    Incident(
        incident_id="I1",
        location="N1",
        priority=Priority.HIGH,
        deadline=100.0,
        required_capability="First aid",
        timestamp=0.0,
        time_required=5.0,
    ),
    RoadReport(
        src="A",
        dst="B",
        weather=Weather.CLEAR,
        source=ReportSource.SENSOR,
        reported_status=RoadStatus.OPEN,
    ),
]


@pytest.mark.parametrize(
    "entity", _ALL_ENTITIES, ids=lambda e: type(e).__name__
)
def test_entity_is_frozen(entity):
    first_field = next(iter(dataclasses.fields(entity))).name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(entity, first_field, "mutated")


@pytest.mark.parametrize(
    "entity", _ALL_ENTITIES, ids=lambda e: type(e).__name__
)
def test_entity_is_hashable(entity):
    # Frozen + hashable → usable as dict key / set member.
    assert {entity} == {entity}
    assert hash(entity) == hash(entity)


@pytest.mark.parametrize(
    "entity", _ALL_ENTITIES, ids=lambda e: type(e).__name__
)
def test_entity_equality_is_value_based(entity):
    copy = dataclasses.replace(entity)
    assert copy == entity
    assert copy is not entity