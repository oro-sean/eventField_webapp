"""Build an RRP daysail event file."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import pandas as pd

from .models import Event, Race

MANUAL_ENTRY_BEFORE_GUN = pd.Timedelta(minutes=8)
SAILS_UP_BEFORE_GUN = pd.Timedelta(minutes=6)


@dataclass
class RaceSetup:
    """What the crew chose for one race."""

    main: str = ""
    jib: str = ""
    staysail: str = ""
    spinnaker: str = ""
    manual: dict[str, object] = field(default_factory=dict)

    def upwind(self) -> str:
        return ";".join([self.main, self.jib, "", ""])

    def downwind(self) -> str:
        return ";".join([self.main, "", self.staysail, self.spinnaker])

    def main_only(self) -> str:
        return ";".join([self.main, "", "", ""])

    def manual_entry(self) -> str:
        return ";".join(f"{k}={_fmt(v)}" for k, v in self.manual.items())


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return str(value)


@dataclass
class DayEvent:
    time: pd.Timestamp
    type: str
    attribute: str = ""


def race_day_events(race: Race, number: int, setup: RaceSetup, events: list[Event]) -> list[DayEvent]:
    """Events for one race, numbered ``number`` in the event file."""
    gun = race.start.time
    out: list[DayEvent] = []
    if setup.manual:
        out.append(DayEvent(gun - MANUAL_ENTRY_BEFORE_GUN, "ManualEntry", setup.manual_entry()))
    out.append(DayEvent(gun - SAILS_UP_BEFORE_GUN, "SailsUp", setup.upwind()))
    out.append(DayEvent(gun, "RaceStartGun", str(number)))

    mark = 1
    for ev in sorted(events, key=lambda e: e.time):
        if ev.kind == "Top":
            out.append(DayEvent(ev.time, "RaceMark", str(mark)))
            out.append(DayEvent(ev.time, "SailsUp", setup.downwind()))
            mark += 1
        elif ev.kind == "Bottom":
            out.append(DayEvent(ev.time, "RaceMark", str(mark)))
            out.append(DayEvent(ev.time, "SailsUp", setup.upwind()))
            mark += 1
        elif ev.kind == "Finish":
            out.append(DayEvent(ev.time, "RaceFinish", str(number)))
            out.append(DayEvent(ev.time, "SailsUp", setup.main_only()))
            break
    return out


def build_day_events(
    log: pd.DataFrame,
    races: list[Race],
    setups: dict[int, RaceSetup],
    events: dict[int, list[Event]] | None = None,
) -> list[DayEvent]:
    """All events for the day, in time order.

    ``races`` are the races to export, in order; they are numbered 1, 2, ...
    in the file. ``setups`` and ``events`` are keyed by start number;
    ``events`` overrides the detected events (e.g. after manual edits).
    """
    day: list[DayEvent] = [
        DayEvent(log["TimeStamp"].iat[0], "DayStart"),
        DayEvent(log["TimeStamp"].iat[-1], "DayStop"),
    ]
    for number, race in enumerate(races, start=1):
        race_events = events.get(race.number, race.events) if events else race.events
        day += race_day_events(race, number, setups.get(race.number, RaceSetup()), race_events)
    # Stable sort keeps a mark before the sail change at the same second.
    return sorted(day, key=lambda e: e.time)


def write_daysail_xml(day: list[DayEvent], boat_name: str) -> bytes:
    root = ET.Element("daysail")
    ET.SubElement(root, "boat", val=boat_name)
    first = day[0].time if day else pd.Timestamp.now()
    ET.SubElement(root, "date", val=str(first.date()))
    events = ET.SubElement(root, "events")
    for ev in day:
        ET.SubElement(
            events,
            "event",
            date=str(ev.time.date()),
            time=ev.time.strftime("%H:%M:%S"),
            type=ev.type,
            attribute=ev.attribute,
            comments="",
            labelalign="Top",
        )
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)
