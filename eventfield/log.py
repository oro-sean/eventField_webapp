"""Load an Expedition CSV log into a clean, 1 Hz pandas DataFrame."""

from __future__ import annotations

from typing import BinaryIO

import numpy as np
import pandas as pd

# Standard column names used throughout eventField, with the Expedition
# column names (upper case) that map onto each one.
COLUMN_SYNONYMS: dict[str, list[str]] = {
    "TimeStamp": ["UTC", "BST", "AEST", "AEDT", "LOCAL"],
    "Bsp": ["BSP"],
    "Hdg": ["HDG"],
    "Heel": ["HEEL"],
    "Trim": ["TRIM"],
    "Cog": ["COG"],
    "Sog": ["SOG"],
    "Lat": ["LAT", "LATITUDE", "LATTITUDE"],
    "Lon": ["LON", "LONGITUDE"],
    "Awa": ["AWA"],
    "Aws": ["AWS"],
    "Twa": ["TWA"],
    "Tws": ["TWS"],
    "Twd": ["TWD"],
    "MkLat": ["MK LAT"],
    "MkLon": ["MK LON"],
    "PtLat": ["PORT LAT"],
    "PtLon": ["PORT LON"],
    "StbLat": ["STBD LAT"],
    "StbLon": ["STBD LON"],
    "Tm2Gn": ["TMTOGUN"],
}

REQUIRED_COLUMNS = ["TimeStamp", "Lat", "Lon", "Tm2Gn", "PtLat", "PtLon", "StbLat", "StbLon"]

# Expedition stores times as days since this date (the Excel epoch).
EXPEDITION_EPOCH = "1899-12-30"


class LogError(ValueError):
    """Raised when a log can't be used."""


def _rename_columns(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rename: dict[str, str] = {}
    upper = {c: str(c).strip().upper() for c in raw.columns}
    for std, synonyms in COLUMN_SYNONYMS.items():
        for syn in synonyms:
            match = next((c for c, u in upper.items() if u == syn and c not in rename), None)
            if match is not None:
                rename[match] = std
                break
    missing = [std for std in COLUMN_SYNONYMS if std not in rename.values()]
    return raw.rename(columns=rename), missing


def load_log(source: str | BinaryIO) -> tuple[pd.DataFrame, list[str]]:
    """Read an Expedition CSV log.

    Returns the log resampled onto a regular 1 second grid (so that row
    offsets equal seconds) and the list of standard columns that weren't
    found in the file.
    """
    raw = pd.read_csv(source, low_memory=False)
    log, missing = _rename_columns(raw)

    absent = [c for c in REQUIRED_COLUMNS if c in missing]
    if absent:
        raise LogError("The log is missing required columns: " + ", ".join(absent))

    log = log[[c for c in COLUMN_SYNONYMS if c in log.columns]]
    log = log.apply(pd.to_numeric, errors="coerce").astype("float64")

    log["TimeStamp"] = pd.to_datetime(
        log["TimeStamp"], unit="D", origin=EXPEDITION_EPOCH, errors="coerce"
    ).dt.round("1s")
    log = log.dropna(subset=["TimeStamp"])
    if log.empty:
        raise LogError("The log has no valid timestamps.")

    # Expedition stores the countdown in days; convert to seconds.
    log["Tm2Gn"] = log["Tm2Gn"] * 86400

    # Put the log on a 1 Hz grid so row offsets are seconds.
    log = log.drop_duplicates(subset="TimeStamp", keep="last").set_index("TimeStamp").sort_index()
    grid = pd.date_range(log.index[0], log.index[-1], freq="1s")
    log = log.reindex(grid).ffill()
    log.index.name = "TimeStamp"
    log = log.reset_index()

    for col in [c for c in COLUMN_SYNONYMS if c not in log.columns]:
        log[col] = np.nan

    return log, missing
