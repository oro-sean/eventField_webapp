"""Find start guns from Expedition's countdown timer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import Start

# A countdown that jumps from more than this to zero or below was reset by
# hand, not run down to the gun.
MAX_STEP_TO_GUN_S = 15
# Crossings closer together than this are the same gun.
SAME_GUN_S = 5


def find_starts(log: pd.DataFrame, recall_threshold_s: int = 1800) -> list[Start]:
    """Return every start gun in the log.

    A gun is where the countdown (``Tm2Gn``, seconds) goes from a small
    positive value to zero or below. A start followed by another within
    ``recall_threshold_s`` is labelled a recall.
    """
    tm = log["Tm2Gn"].to_numpy()
    prev = np.roll(tm, 1)
    prev[0] = np.nan
    crossing = (prev > 0) & (prev <= MAX_STEP_TO_GUN_S) & (tm <= 0)
    # The gun is the last positive reading plus the time it still showed.
    gun_rows = np.flatnonzero(crossing) - 1
    gun_rows = gun_rows + np.round(tm[gun_rows]).astype(int)

    guns: list[int] = []
    for row in gun_rows:
        if not guns or row - guns[-1] > SAME_GUN_S:
            guns.append(int(row))

    starts: list[Start] = []
    last_row = len(log) - 1
    for n, row in enumerate(guns, start=1):
        at = log.iloc[row]
        after = log.iloc[min(row + 5, last_row)]
        starts.append(
            Start(
                number=n,
                index=row,
                time=at["TimeStamp"],
                pin=(float(at["PtLat"]), float(at["PtLon"])),
                boat=(float(at["StbLat"]), float(at["StbLon"])),
                first_mark=(float(after["MkLat"]), float(after["MkLon"])),
            )
        )

    for this, nxt in zip(starts, starts[1:]):
        if (nxt.time - this.time).total_seconds() < recall_threshold_s:
            this.kind = "Recall"

    return starts
