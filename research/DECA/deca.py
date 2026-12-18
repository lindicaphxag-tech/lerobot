"""DECA: deterministic execution-contract auditing reference implementation.

Pure Python / standard library only. This is a research prototype, not a robot
safety certification tool.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Callable, Iterable

KNOWN = {"KNOWN", "UNKNOWN", "CONFLICT"}

@dataclass(frozen=True)
class Contract:
    frame: str | None
    position_unit: str | None
    angle_unit: str | None
    joint_names: tuple[str, ...]
    joint_signs: tuple[int, ...]
    joint_offsets: tuple[float, ...]
    control_hz: float | None
    interpolation: str | None
    gripper_convention: str | None
    provenance: dict[str, str] = field(default_factory=dict)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if len(set(self.joint_names)) != len(self.joint_names): errors.append("duplicate_joint_names")
        if len(self.joint_signs) != len(self.joint_names): errors.append("joint_sign_length")
        if len(self.joint_offsets) != len(self.joint_names): errors.append("joint_offset_length")
        if any(s not in (-1, 1) for s in self.joint_signs): errors.append("joint_sign_invalid")
        if any(not isfinite(x) for x in self.joint_offsets): errors.append("joint_offset_nonfinite")
        if self.control_hz is not None and (not isfinite(self.control_hz) or self.control_hz <= 0): errors.append("control_hz_invalid")
        for key, value in self.provenance.items():
            if value not in KNOWN: errors.append(f"provenance_invalid:{key}")
        return errors

    def compatibility(self, other: "Contract") -> tuple[str, list[str]]:
        reasons = self.validate() + other.validate()
        fields = ("frame", "position_unit", "angle_unit", "control_hz", "interpolation", "gripper_convention")
        for name in fields:
            a, b = getattr(self, name), getattr(other, name)
            if a is None or b is None: reasons.append(f"unknown:{name}")
            elif a != b: reasons.append(f"mismatch:{name}:{a}!={b}")
        if set(self.joint_names) != set(other.joint_names): reasons.append("joint_set_mismatch")
        for name in set(self.provenance) | set(other.provenance):
            a, b = self.provenance.get(name, "UNKNOWN"), other.provenance.get(name, "UNKNOWN")
            if a == "CONFLICT" or b == "CONFLICT": reasons.append(f"conflict:{name}")
            elif a == "UNKNOWN" or b == "UNKNOWN": reasons.append(f"unknown_provenance:{name}")
        if any(x.startswith("mismatch:") or x == "joint_set_mismatch" or x.startswith("conflict:") for x in reasons):
            return "INCOMPATIBLE", reasons
        if reasons: return "UNKNOWN", reasons
        return "COMPATIBLE", []

    def remap_joint_vector(self, values: Iterable[float], target: "Contract") -> tuple[float, ...]:
        status, reasons = self.compatibility(target)
        if status != "COMPATIBLE": raise ValueError(f"contracts not safely comparable: {status}: {reasons}")
        values = tuple(float(v) for v in values)
        if len(values) != len(self.joint_names): raise ValueError("source vector length mismatch")
        source = {n: values[i] * self.joint_signs[i] + self.joint_offsets[i] for i, n in enumerate(self.joint_names)}
        return tuple((source[n] - target.joint_offsets[i]) * target.joint_signs[i] for i, n in enumerate(target.joint_names))

@dataclass(frozen=True)
class Event:
    t: float
    kind: str
    value: Any = None

@dataclass(frozen=True)
class Trace:
    times: tuple[float, ...]
    states: tuple[tuple[float, ...], ...]
    actions: tuple[tuple[float, ...], ...]
    events: tuple[Event, ...] = ()

    def validate(self) -> list[str]:
        e = []
        if len(self.times) != len(self.states) or len(self.times) != len(self.actions): e.append("length_mismatch")
        if any(not isfinite(t) for t in self.times): e.append("nonfinite_time")
        if any(b <= a for a, b in zip(self.times, self.times[1:])): e.append("non_monotonic_time")
        if any(not all(isfinite(v) for v in row) for row in self.states + self.actions): e.append("nonfinite_value")
        if any(not isfinite(x.t) for x in self.events): e.append("nonfinite_event_time")
        if any(b.t < a.t for a, b in zip(self.events, self.events[1:])): e.append("non_monotonic_events")
        return e

def _max_abs_delta(a: tuple[tuple[float, ...], ...], b: tuple[tuple[float, ...], ...]) -> float | None:
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)): return None
    return max((abs(u-v) for x, y in zip(a, b) for u, v in zip(x, y)), default=0.0)

def compare_traces(a: Trace, b: Trace, *, time_tolerance: float = 1e-6, value_tolerance: float = 1e-6) -> dict[str, Any]:
    """Compare same-index timestamps with bounded tolerance; never warp time."""
    errors = a.validate() + b.validate()
    if errors: return {"status": "INVALID", "errors": sorted(set(errors))}
    if len(a.times) != len(b.times): return {"status": "DIFFERENT", "reason": "sample_count", "a_samples": len(a.times), "b_samples": len(b.times)}
    dt = max((abs(x-y) for x, y in zip(a.times, b.times)), default=0.0)
    state_delta, action_delta = _max_abs_delta(a.states, b.states), _max_abs_delta(a.actions, b.actions)
    if state_delta is None or action_delta is None: return {"status": "DIFFERENT", "reason": "shape_mismatch"}
    event_equal = a.events == b.events
    same = dt <= time_tolerance and state_delta <= value_tolerance and action_delta <= value_tolerance and event_equal
    return {"status": "EQUIVALENT" if same else "DIFFERENT", "max_time_delta": dt, "max_state_delta": state_delta, "max_action_delta": action_delta, "events_equal": event_equal}

def ddmin(items: list[Any], fails: Callable[[list[Any]], bool]) -> list[Any]:
    """Classic deterministic delta debugging; predicate must be reproducible."""
    current = list(items)
    if not fails(current): raise ValueError("input does not reproduce the failure")
    n = 2
    while len(current) >= 2:
        chunk_size = (len(current) + n - 1) // n
        reduced = False
        for start in range(0, len(current), chunk_size):
            complement = current[:start] + current[start + chunk_size:]
            if complement and fails(complement):
                current, n, reduced = complement, max(n - 1, 2), True
                break
        if reduced: continue
        if n >= len(current): break
        n = min(len(current), n * 2)
    return current

def dependency_aware_reduce(items: list[Any], depends_on: dict[Any, set[Any]], fails: Callable[[list[Any]], bool]) -> list[Any]:
    """Greedy deletion; preserve prerequisites of every retained item."""
    current = list(items)
    if not fails(current): raise ValueError("input does not reproduce the failure")
    changed = True
    while changed:
        changed = False
        for item in list(current):
            retained = set(current) - {item}
            if any(item in depends_on.get(node, set()) for node in retained): continue
            candidate = [x for x in current if x != item]
            if candidate and fails(candidate): current, changed = candidate, True
    return current
