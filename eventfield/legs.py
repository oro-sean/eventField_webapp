"""Find mark roundings and finishes within each race.

Two methods are offered:

* ``distance``: the original eventField method. Marks are the peaks and
  troughs of the boat's distance from the middle of the start line.
* ``twa``: legs come from the true wind angle. A switch from upwind to
  downwind is a top mark (bear away), downwind to upwind is a bottom mark
  (round up). The race ends when the boat stops racing, which is a sustained
  reach or a sustained low boat speed, or after a set number of legs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import signal

from .models import Event, Race, Start

METRES_PER_DEG_LAT = 1852 * 60


@dataclass
class DetectionSettings:
    method: str = "twa"  # "twa" or "distance"
    max_race_s: int = 7200  # longest search window after a gun
    legs: int = 0  # expected legs per race, 0 = work it out
    # distance method
    min_leg_s: int = 300
    confirm_fraction: float = 0.9
    # twa method
    smoothing_s: int = 30
    upwind_max_twa: float = 75.0
    downwind_min_twa: float = 105.0
    min_twa_leg_s: int = 120
    stop_speed_kn: float = 3.0
    check_course: bool = True  # legs must run to and from the start line
    min_leg_fraction: float = 0.5  # of the first beat's length


def distance_from(log: pd.DataFrame, point: tuple[float, float]) -> np.ndarray:
    """Distance in metres from ``point`` to each row of the log."""
    lat0, lon0 = point
    dy = (log["Lat"].to_numpy() - lat0) * METRES_PER_DEG_LAT
    dx = (log["Lon"].to_numpy() - lon0) * METRES_PER_DEG_LAT * np.cos(np.radians(lat0))
    return np.hypot(dx, dy)


def race_windows(log: pd.DataFrame, starts: list[Start], max_race_s: int) -> list[Race]:
    """Cut the log into one search window per start."""
    races = []
    for i, start in enumerate(starts):
        end = start.index + max_race_s
        if i + 1 < len(starts):
            end = min(end, starts[i + 1].index)
        races.append(Race(start=start, end_index=min(end, len(log))))
    return races


def _event(log: pd.DataFrame, kind: str, row: int) -> Event:
    return Event(kind=kind, index=int(row), time=log["TimeStamp"].iat[int(row)])


def _finish_last(events: list[Event], log: pd.DataFrame) -> list[Event]:
    """Make sure the race ends in a finish: the last rounding becomes it."""
    if events and events[-1].kind != "Finish":
        events[-1] = _event(log, "Finish", events[-1].index)
    return events


def _cap_legs(events: list[Event], log: pd.DataFrame, legs: int) -> list[Event]:
    """With ``legs`` set, the end of that leg is the finish."""
    if legs and len(events) >= legs:
        events = events[:legs]
        events[-1] = _event(log, "Finish", events[-1].index)
    return events


# --------------------------------------------------------------------------
# Distance method
# --------------------------------------------------------------------------


def detect_distance(log: pd.DataFrame, race: Race, s: DetectionSettings) -> tuple[list[Event], list[str]]:
    start = race.start
    frame = log.iloc[start.index : race.end_index]
    dist = distance_from(frame, start.line_middle)
    if len(dist) < 3 * s.min_leg_s:
        return [], ["Race window is too short to search."]

    grad = np.gradient(pd.Series(dist).rolling(10, min_periods=1).mean().to_numpy())
    need = int(s.min_leg_s * s.confirm_fraction)

    features: dict[int, str] = {}
    for kind, series in (("Top", dist), ("Bottom", -dist)):
        peaks, _ = signal.find_peaks(series, distance=s.min_leg_s, width=60)
        for p in peaks:
            before = grad[max(p - s.min_leg_s, 0) : p]
            after = grad[p : p + s.min_leg_s]
            if kind == "Top":
                ok = (before > 0).sum() >= need and (after < 0).sum() >= need
            else:
                ok = (before < 0).sum() >= need and (after > 0).sum() >= need
            features[int(p)] = kind if ok else "Finish"

    events: list[Event] = []
    for p in sorted(features):
        events.append(_event(log, features[p], start.index + p))
        if features[p] == "Finish":
            break

    events = _cap_legs(events, log, s.legs)
    events = _finish_last(events, log)
    notes = [] if events else ["No marks found."]
    return events, notes


# --------------------------------------------------------------------------
# TWA method
# --------------------------------------------------------------------------


def classify_twa(frame: pd.DataFrame, s: DetectionSettings) -> np.ndarray:
    """Label each second U (upwind), D (downwind), R (reaching) or S (stopped)."""
    twa = frame["Twa"].abs().rolling(s.smoothing_s, center=True, min_periods=1).median()
    bsp = frame["Bsp"].rolling(s.smoothing_s, center=True, min_periods=1).median()
    state = np.full(len(frame), "R", dtype="<U1")
    state[(twa < s.upwind_max_twa).to_numpy()] = "U"
    state[(twa > s.downwind_min_twa).to_numpy()] = "D"
    state[(bsp < s.stop_speed_kn).to_numpy()] = "S"
    return state


def _runs(state: np.ndarray) -> list[list]:
    """Run-length encode as [label, first_row, length]."""
    if len(state) == 0:
        return []
    change = np.flatnonzero(state[1:] != state[:-1]) + 1
    bounds = np.concatenate(([0], change, [len(state)]))
    return [[state[a], int(a), int(b - a)] for a, b in zip(bounds[:-1], bounds[1:])]


def merge_short_runs(state: np.ndarray, min_len: int) -> list[list]:
    """Absorb runs shorter than ``min_len`` into their neighbours."""
    runs = _runs(state)
    while len(runs) > 1:
        shortest = min(range(len(runs)), key=lambda i: runs[i][2])
        if runs[shortest][2] >= min_len:
            break
        i = shortest
        # Join the longer neighbour so a brief wobble doesn't split a leg.
        if i == 0:
            j = 1
        elif i == len(runs) - 1:
            j = i - 1
        else:
            j = i - 1 if runs[i - 1][2] >= runs[i + 1][2] else i + 1
        runs[j][2] += runs[i][2]
        runs[j][1] = min(runs[j][1], runs[i][1])
        del runs[i]
        # Neighbours with the same label become one run.
        merged = [runs[0]]
        for r in runs[1:]:
            if r[0] == merged[-1][0]:
                merged[-1][2] += r[2]
            else:
                merged.append(r)
        runs = merged
    return runs


def _rounding_row(abs_twa: np.ndarray, boundary: int, bear_away: bool, search: int) -> int:
    """Refine a leg boundary to where |TWA| passes 90 degrees."""
    lo = max(boundary - search, 0)
    hi = min(boundary + search, len(abs_twa))
    window = abs_twa[lo:hi]
    hits = np.flatnonzero(window >= 90) if bear_away else np.flatnonzero(window <= 90)
    return lo + int(hits[0]) if len(hits) else boundary


def detect_twa(log: pd.DataFrame, race: Race, s: DetectionSettings) -> tuple[list[Event], list[str]]:
    start = race.start
    frame = log.iloc[start.index : race.end_index]
    if frame["Twa"].isna().all():
        return [], ["The log has no TWA, so legs can't be found from it."]
    if len(frame) < 2 * s.min_twa_leg_s:
        return [], ["Race window is too short to search."]

    runs = merge_short_runs(classify_twa(frame, s), s.min_twa_leg_s)
    abs_twa = frame["Twa"].abs().rolling(5, center=True, min_periods=1).median().to_numpy()
    dist = distance_from(frame, start.line_middle)

    if not runs or runs[0][0] not in "UD":
        return [], ["The boat wasn't sailing upwind or downwind after the gun."]

    def progress(run: list) -> float:
        label, a, n = run
        return dist[a + n - 1] - dist[a]

    first_leg = abs(progress(runs[0]))

    def is_racing_leg(run: list) -> bool:
        if run[0] not in "UD":
            return False
        if not s.check_course or first_leg == 0:
            return True
        p = progress(run)
        # Upwind legs head away from the line, downwind legs back to it,
        # and each covers a fair share of the course.
        heading_right_way = p > 0 if run[0] == "U" else p < 0
        return heading_right_way and abs(p) >= s.min_leg_fraction * first_leg

    racing = [runs[0]]
    for run in runs[1:]:
        if not is_racing_leg(run):
            break
        racing.append(run)

    events: list[Event] = []
    notes: list[str] = []
    for prev, cur in zip(racing, racing[1:]):
        bear_away = cur[0] == "D"
        row = _rounding_row(abs_twa, cur[1], bear_away, s.smoothing_s)
        events.append(_event(log, "Top" if bear_away else "Bottom", start.index + row))

    if len(racing) < len(runs):
        # The finish is where the last leg got closest to (downwind) or
        # furthest from (upwind) the start line.
        label, a, n = racing[-1]
        leg = dist[a : a + n]
        row = a + int(np.argmin(leg) if label == "D" else np.argmax(leg))
        events.append(_event(log, "Finish", start.index + row))
    else:
        notes.append("Still racing at the end of the window; the last rounding is used as the finish.")

    events = _cap_legs(events, log, s.legs)
    events = _finish_last(events, log)
    return events, notes


def detect(log: pd.DataFrame, starts: list[Start], settings: DetectionSettings) -> list[Race]:
    """Find events for every race. Recalls are left without events."""
    races = race_windows(log, starts, settings.max_race_s)
    for race in races:
        if race.start.kind == "Recall":
            race.notes.append("Recall: another gun followed within the recall threshold.")
            continue
        fn = detect_twa if settings.method == "twa" else detect_distance
        race.events, race.notes = fn(log, race, settings)
    return races
