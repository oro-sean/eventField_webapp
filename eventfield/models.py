"""Data classes shared by detection, the GUI and export."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

LatLon = tuple[float, float]

EVENT_TYPES = ("Top", "Bottom", "Finish")


@dataclass
class Start:
    number: int  # 1-based, in order of the gun
    index: int  # row of the log at the gun
    time: pd.Timestamp
    pin: LatLon  # port end of the line
    boat: LatLon  # starboard end of the line
    first_mark: LatLon
    kind: str = "Race"  # "Race" or "Recall"

    @property
    def line_middle(self) -> LatLon:
        return ((self.pin[0] + self.boat[0]) / 2, (self.pin[1] + self.boat[1]) / 2)


@dataclass
class Event:
    kind: str  # "Top" (bear away), "Bottom" (round up) or "Finish"
    index: int  # row of the log
    time: pd.Timestamp


@dataclass
class Race:
    start: Start
    end_index: int  # end of the search window (exclusive)
    events: list[Event] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def number(self) -> int:
        return self.start.number

    @property
    def detected(self) -> bool:
        return any(e.kind == "Finish" for e in self.events)
