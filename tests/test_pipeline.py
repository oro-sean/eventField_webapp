import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from eventfield import (
    DetectionSettings,
    RaceSetup,
    build_day_events,
    detect,
    find_starts,
    load_log,
    parse_rrp_config,
    write_daysail_xml,
)
from eventfield.legs import merge_short_runs
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "sample_data"
LOG = DATA / "2022May20.csv"
CONFIG = DATA / "jubilee_V1.4_220918.xml"


@pytest.fixture(scope="module")
def log():
    frame, missing = load_log(LOG)
    assert missing == []
    return frame


@pytest.fixture(scope="module")
def starts(log):
    return find_starts(log)


def hms(events):
    return [(e.kind, e.time.strftime("%H:%M:%S")) for e in events]


def test_log_is_one_hertz(log):
    steps = log["TimeStamp"].diff().dropna().dt.total_seconds()
    assert (steps == 1).all()


def test_finds_three_starts(starts):
    assert [s.time.strftime("%H:%M:%S") for s in starts] == ["12:25:01", "13:46:00", "15:00:00"]
    assert [s.kind for s in starts] == ["Race", "Race", "Race"]


def test_each_race_uses_its_own_start_line(starts):
    # The old code measured every race from the last race's line.
    assert starts[0].pin != starts[1].pin


def test_close_guns_are_recalls(log, starts):
    labelled = find_starts(log, recall_threshold_s=5000)
    assert [s.kind for s in labelled] == ["Recall", "Recall", "Race"]


def test_distance_method_matches_original(log, starts):
    races = detect(log, starts, DetectionSettings(method="distance"))
    assert hms(races[0].events) == [
        ("Top", "12:38:34"), ("Bottom", "12:49:41"), ("Top", "13:02:42"), ("Finish", "13:11:08")
    ]
    assert hms(races[1].events) == [
        ("Top", "14:02:18"), ("Bottom", "14:12:15"), ("Top", "14:27:38"), ("Finish", "14:36:25")
    ]


def test_twa_method(log, starts):
    races = detect(log, starts, DetectionSettings(method="twa"))
    assert hms(races[0].events) == [
        ("Top", "12:38:32"), ("Bottom", "12:49:40"), ("Top", "13:02:38"), ("Finish", "13:11:08")
    ]
    assert hms(races[1].events) == [
        ("Top", "14:02:16"), ("Bottom", "14:11:58"), ("Top", "14:27:39"), ("Finish", "14:36:25")
    ]
    # Race 3 finished at the top mark after three beats; the distance
    # method misses this.
    assert hms(races[2].events) == [
        ("Top", "15:14:05"), ("Bottom", "15:23:40"), ("Top", "15:37:44"),
        ("Bottom", "15:49:34"), ("Finish", "16:04:59"),
    ]


def test_leg_count_caps_race(log, starts):
    races = detect(log, starts, DetectionSettings(method="twa", legs=3))
    assert [e.kind for e in races[2].events] == ["Top", "Bottom", "Finish"]


def test_merge_short_runs():
    state = np.array(list("UUUUUDUUUUDDDDDD"))
    runs = merge_short_runs(state, 3)
    assert [(r[0], r[1], r[2]) for r in runs] == [("U", 0, 10), ("D", 10, 6)]


def test_rrp_config():
    cfg = parse_rrp_config(CONFIG)
    assert cfg.mains == ["MN-1", "MN-2"]
    assert "A2-1" in cfg.spinnakers
    assert cfg.staysails[0] == ""
    kinds = {m.name: m.kind for m in cfg.manual}
    assert kinds["Forestay"] == "int"
    assert kinds["Chocks"] == "float"
    assert kinds["Main_batten"] == "list"


def test_export_uses_each_races_own_setup(log, starts):
    races = detect(log, starts, DetectionSettings())
    setups = {
        r.number: RaceSetup("MN-1", "J1.5-1", "", "A2-1", {"Forestay": r.number}) for r in races
    }
    xml = write_daysail_xml(build_day_events(log, races, setups), "Jubilee")
    root = ET.fromstring(xml)
    events = root.findall("./events/event")
    manual = [e.get("attribute") for e in events if e.get("type") == "ManualEntry"]
    assert manual == ["Forestay=1", "Forestay=2", "Forestay=3"]

    types = [e.get("type") for e in events]
    assert types.count("RaceStartGun") == 3
    assert types.count("RaceFinish") == 3
    assert types[0] == "DayStart" and types[-1] == "DayStop"

    times = [pd.Timestamp(f"{e.get('date')} {e.get('time')}") for e in events]
    assert times == sorted(times)
    assert root.find("boat").get("val") == "Jubilee"


def test_export_renumbers_and_honours_edits(log, starts):
    races = detect(log, starts, DetectionSettings())
    finish = races[2].events[-1]
    edited = {3: [finish]}
    day = build_day_events(log, [races[2]], {}, edited)
    kinds = [(d.type, d.attribute) for d in day]
    assert ("RaceStartGun", "1") in kinds
    assert ("RaceFinish", "1") in kinds
    assert not any(t == "RaceMark" for t, _ in kinds)
