from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from typing import Protocol

from pysimbay.metrics import input_events_total
from pysimbay.tracing import trace_methods


Control = dict[str, Any]
Observation = dict[str, Any]
ControlMerger = Callable[[Mapping[str, Any], Mapping[str, Any]], Control]


@dataclass(frozen=True)
class ObservationEvent:
    """One paired control/observation tick sent to the remote Controller."""

    control: Control
    observation: Observation
    sequence: int | None = None
    timestamp: float | None = None


class ObservationSource(Protocol):
    """Transport-agnostic source of paired filter events."""

    def next_event(self) -> ObservationEvent | None:
        """Return the next event if available, otherwise ``None``."""


def additive_control_merge(
    current: Mapping[str, Any],
    incoming: Mapping[str, Any],
) -> Control:
    """Merge additive controls by key, keeping new keys from the incoming event."""
    merged: Control = dict(current)
    for key, value in incoming.items():
        if key in merged:
            try:
                merged[key] = merged[key] + value
            except TypeError as exc:
                raise TypeError(
                    f"Control field {key!r} does not support additive merge"
                ) from exc
        else:
            merged[key] = value
    return merged


@trace_methods
class LatestEventMailbox:
    """Size-1 mailbox: merge pending controls, keep newest observation."""

    def __init__(self, control_merger: ControlMerger = additive_control_merge) -> None:
        self._control_merger = control_merger
        self._event: ObservationEvent | None = None

    def put(self, event: ObservationEvent) -> None:
        if input_events_total is not None:
            input_events_total.inc()
        if self._event is None:
            self._event = event
            return

        self._event = ObservationEvent(
            control=self._control_merger(self._event.control, event.control),
            observation=dict(event.observation),
            sequence=event.sequence,
            timestamp=event.timestamp,
        )

    def pop(self) -> ObservationEvent | None:
        event = self._event
        self._event = None
        return event

    def peek(self) -> ObservationEvent | None:
        return self._event

    def clear(self) -> None:
        self._event = None
