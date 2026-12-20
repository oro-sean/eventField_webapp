"""End-to-end tests of the Streamlit GUI, run headlessly with AppTest."""

import io
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "sample_data" / "2022May20.csv"
CONFIG = ROOT / "sample_data" / "jubilee_V1.4_220918.xml"

RACE_TABS = ["Race 1", "Race 2", "Race 3", "📤 Export"]


def new_app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def by_label(elements, label: str):
    return next(e for e in elements if e.label.startswith(label))


def with_sample_day() -> AppTest:
    at = new_app()
    by_label(at.toggle, "Use the sample day").set_value(True).run()
    return at


def exported(at: AppTest) -> list[tuple[str, str, str]]:
    """(time, type, attribute) of every event in the XML shown on the Export tab."""
    root = ET.fromstring(at.code[0].value)
    return [(e.get("time"), e.get("type"), e.get("attribute")) for e in root.findall("./events/event")]


def test_opens_without_a_log():
    at = new_app()
    assert not at.exception
    assert len(at.info) == 1
    assert len(at.tabs) == 0


def test_sample_day_exports_three_races():
    at = with_sample_day()
    assert not at.exception
    assert [t.label for t in at.tabs] == RACE_TABS
    events = exported(at)
    assert [t for _, t, _ in events].count("RaceStartGun") == 3
    assert ("16:04:59", "RaceFinish", "3") in events
    assert len(at.download_button) == 1


def test_uploaded_log_and_config():
    at = new_app()
    by_label(at.file_uploader, "Expedition log").upload("2022May20.csv", LOG.read_bytes(), "text/csv")
    by_label(at.file_uploader, "RRP config").upload("jubilee.xml", CONFIG.read_bytes(), "text/xml")
    at.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == RACE_TABS
    # Sails and manual entries come from the uploaded config.
    assert at.selectbox(key="main-1").options == ["MN-1", "MN-2"]
    manual = [a for _, t, a in exported(at) if t == "ManualEntry"]
    assert len(manual) == 3 and manual[0].startswith("Forestay=0;V1=0;")


def test_log_without_config_uses_default_sails():
    at = new_app()
    by_label(at.file_uploader, "Expedition log").upload("2022May20.csv", LOG.read_bytes(), "text/csv")
    at.run()
    assert not at.exception
    events = exported(at)
    assert ("12:19:01", "SailsUp", "Mainsail;Jib;;") in events
    assert not any(t == "ManualEntry" for _, t, _ in events)


def test_each_race_exports_its_own_setup():
    at = with_sample_day()
    at.toggle(key="same-2").set_value(False).run()
    at.number_input(key="man-2-Forestay").set_value(3).run()
    at.selectbox(key="spin-2").set_value("A4-1").run()
    assert not at.exception
    events = exported(at)
    forestay = [a.split(";")[0] for _, t, a in events if t == "ManualEntry"]
    # Race 3 is still "same as previous", so it follows race 2.
    assert forestay == ["Forestay=0", "Forestay=3", "Forestay=3"]
    assert ("12:38:32", "SailsUp", "MN-1;;;A1.5-1") in events
    assert ("14:02:16", "SailsUp", "MN-1;;;A4-1") in events


def test_excluded_race_is_left_out_and_the_rest_renumbered():
    at = with_sample_day()
    by_label(at.tabs[0].toggle, "Include in export").set_value(False).run()
    assert not at.exception
    events = exported(at)
    guns = [(time, a) for time, t, a in events if t == "RaceStartGun"]
    assert guns == [("13:46:00", "1"), ("15:00:00", "2")]


def test_distance_method_and_leg_count():
    at = with_sample_day()
    at.segmented_control[0].set_value("Distance from line").run()
    assert not at.exception
    assert ("16:50:14", "RaceFinish", "3") in exported(at)

    by_label(at.number_input, "Legs per race").set_value(2).run()
    assert not at.exception
    events = exported(at)
    assert [t for _, t, _ in events].count("RaceMark") == 3  # one rounding per race
    assert ("12:49:41", "RaceFinish", "1") in events


def test_log_with_no_start_timer_explains_itself():
    frame = pd.read_csv(LOG, low_memory=False)
    frame["TmToGun"] = float("nan")
    buffer = io.BytesIO()
    frame.iloc[:3000].to_csv(buffer, index=False)

    at = new_app()
    by_label(at.file_uploader, "Expedition log").upload("no_timer.csv", buffer.getvalue(), "text/csv")
    at.run()
    assert not at.exception
    assert any("No start guns" in w.value for w in at.warning)


def test_log_missing_columns_shows_an_error():
    at = new_app()
    by_label(at.file_uploader, "Expedition log").upload("bad.csv", b"a,b,c\n1,2,3\n", "text/csv")
    at.run()
    assert not at.exception
    assert any("missing required columns" in e.value for e in at.error)
