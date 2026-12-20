"""Start detection on small made-up logs."""

import numpy as np
import pandas as pd

from eventfield.starts import find_starts


def synthetic_log(countdown) -> pd.DataFrame:
    """A 1 Hz log with the given start timer readings (seconds to the gun)."""
    n = len(countdown)
    return pd.DataFrame(
        {
            "TimeStamp": pd.date_range("2024-01-06 10:00:00", periods=n, freq="1s"),
            "Tm2Gn": np.asarray(countdown, dtype=float),
            "PtLat": -33.85,
            "PtLon": 151.25,
            "StbLat": -33.85,
            "StbLon": 151.252,
            "MkLat": -33.84,
            "MkLon": 151.251,
        }
    )


def test_gun_is_where_the_timer_passes_zero():
    starts = find_starts(synthetic_log(np.arange(90.4, -60, -1)))
    assert [s.index for s in starts] == [90]
    assert starts[0].time == pd.Timestamp("2024-01-06 10:01:30")
    assert starts[0].kind == "Race"


def test_no_timer_means_no_starts():
    assert find_starts(synthetic_log(np.full(300, np.nan))) == []


def test_resync_and_second_sequence():
    # A countdown that is re-synced on the way down, runs through the gun,
    # and is followed by a second sequence six minutes later.
    first = np.r_[np.arange(130, 100, -1), np.arange(120, -60, -1)]
    second = np.arange(300, -30, -1)
    starts = find_starts(synthetic_log(np.r_[first, second]))
    assert [s.index for s in starts] == [150, len(first) + 300]
    assert [s.kind for s in starts] == ["Recall", "Race"]


def test_gun_time_survives_a_gap_in_the_log():
    # The timer read 10 s, logging stopped for 30 s (the loader fills the gap
    # with the last reading), then it read -20 s.
    countdown = np.r_[np.arange(60, 9, -1), np.full(29, 10), np.arange(-20, -40, -1)]
    starts = find_starts(synthetic_log(countdown))
    assert [s.index for s in starts] == [60]


def test_gun_before_the_log_begins_is_clamped():
    starts = find_starts(synthetic_log(np.r_[5, np.arange(-30, -60, -1)]))
    assert [s.index for s in starts] == [0]


def test_gun_in_the_last_row():
    starts = find_starts(synthetic_log(np.r_[np.arange(30, 0, -1), 0]))
    assert [s.index for s in starts] == [30]
