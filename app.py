"""eventField: Streamlit GUI.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from eventfield import (
    DEFAULT_CONFIG,
    DetectionSettings,
    Event,
    LogError,
    RaceSetup,
    RrpConfig,
    build_day_events,
    detect,
    find_starts,
    load_log,
    parse_rrp_config,
    write_daysail_xml,
)
from eventfield.models import EVENT_TYPES
from eventfield.plots import day_overview, race_map, race_timeline

SAMPLE_DIR = Path(__file__).parent / "sample_data"
SAMPLE_LOG = SAMPLE_DIR / "2022May20.csv"
SAMPLE_CONFIG = SAMPLE_DIR / "jubilee_V1.4_220918.xml"

st.set_page_config(page_title="eventField", page_icon="⛵", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem;}
      [data-testid="stMetricValue"] {font-size: 1.6rem;}
      .ef-sub {color: #6B7280; margin-top: -0.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached work
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Reading log…", max_entries=4)
def read_log(data: bytes):
    return load_log(io.BytesIO(data))


@st.cache_data(max_entries=8)
def read_config(data: bytes | None) -> RrpConfig:
    return parse_rrp_config(data) if data else DEFAULT_CONFIG


@st.cache_data(show_spinner="Finding starts, marks and finishes…", max_entries=16)
def analyse(data: bytes, recall_threshold_s: int, settings: dict):
    log, _ = read_log(data)
    starts = find_starts(log, recall_threshold_s=recall_threshold_s)
    return detect(log, starts, DetectionSettings(**settings))


def digest(*parts: object) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else repr(p).encode())
    return h.hexdigest()[:10]


# ---------------------------------------------------------------------------
# Sidebar: inputs and settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⛵ eventField")
    log_file = st.file_uploader("Expedition log", type=["csv", "txt"])
    config_file = st.file_uploader("RRP config (optional)", type=["xml"],
                                   help="Sails and manual-entry variables are read from it.")
    use_sample = False
    if log_file is None:
        use_sample = st.toggle("Use the sample day (20 May 2022)", value=False)

    boat_name = st.text_input("Boat name", value="Jubilee" if use_sample else "")

    st.subheader("Detection")
    method_label = st.segmented_control(
        "Leg detection",
        ["True wind angle", "Distance from line"],
        default="True wind angle",
        help=(
            "True wind angle: a switch from upwind to downwind is a top mark, and back is a "
            "bottom mark. Distance from line: marks are the furthest and closest points to the "
            "start line (the original eventField method)."
        ),
    ) or "True wind angle"
    method = "twa" if method_label == "True wind angle" else "distance"
    legs = st.number_input("Legs per race", min_value=0, max_value=20, value=0,
                           help="0 works it out from the log. Set it if every race had the same course.")

    defaults = DetectionSettings()
    with st.expander("Advanced settings"):
        recall_min = st.number_input("Recall if the next gun is within (min)", 1, 120, 30)
        max_race_min = st.number_input("Longest race (min)", 10, 480, defaults.max_race_s // 60)
        if method == "twa":
            upwind_max, downwind_min = st.slider(
                "Reaching band, |TWA| °", 30, 150,
                (int(defaults.upwind_max_twa), int(defaults.downwind_min_twa)),
                help="Below the band is upwind, above it is downwind.",
            )
            min_twa_leg = st.number_input("Shortest leg (s)", 30, 1200, defaults.min_twa_leg_s)
            smoothing = st.number_input("TWA smoothing (s)", 5, 300, defaults.smoothing_s)
            stop_speed = st.number_input("Stopped below BSP (kn)", 0.0, 10.0, defaults.stop_speed_kn, 0.5)
            check_course = st.toggle(
                "Legs run to and from the start line", value=defaults.check_course,
                help="Ends the race at the first leg that doesn't head away from (upwind) or back to "
                     "(downwind) the start line. Turn off for courses that don't start at the bottom.",
            )
            settings = DetectionSettings(
                method="twa", max_race_s=int(max_race_min * 60), legs=int(legs),
                upwind_max_twa=float(upwind_max), downwind_min_twa=float(downwind_min),
                min_twa_leg_s=int(min_twa_leg), smoothing_s=int(smoothing),
                stop_speed_kn=float(stop_speed), check_course=check_course,
            )
        else:
            min_leg = st.number_input("Shortest leg (s)", 60, 1800, defaults.min_leg_s)
            settings = DetectionSettings(method="distance", max_race_s=int(max_race_min * 60),
                                         legs=int(legs), min_leg_s=int(min_leg))

    tiles = st.toggle("Map background", value=True, help="Needs an internet connection for the map tiles.")
    st.caption("Review each race, fix anything that looks wrong, then download the event file.")


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

st.title("eventField")
st.markdown('<p class="ef-sub">Expedition log → RRP daysail event file</p>', unsafe_allow_html=True)

if log_file is not None:
    log_bytes = log_file.getvalue()
elif use_sample:
    log_bytes = SAMPLE_LOG.read_bytes()
else:
    st.info("Upload an Expedition CSV log in the sidebar to get started, or switch on the sample day.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Upload**  \nAn Expedition log with the start timer, line ends and GPS, "
                "plus your RRP config for sail and setup lists.")
    c2.markdown("**2. Review**  \nCheck each race on the map and timeline. Edit, add or delete "
                "mark roundings and finishes in the table.")
    c3.markdown("**3. Export**  \nPick sails and manual entries for each race, then download "
                "the daysail XML for RRP.")
    st.stop()

config_bytes = config_file.getvalue() if config_file is not None else (
    SAMPLE_CONFIG.read_bytes() if use_sample else None)

try:
    log, missing = read_log(log_bytes)
except LogError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # pandas parse errors etc.
    st.error(f"Couldn't read the log: {exc}")
    st.stop()

try:
    config = read_config(config_bytes)
except Exception as exc:
    st.warning(f"Couldn't read the RRP config, so default sails are used: {exc}")
    config = DEFAULT_CONFIG

if missing:
    st.caption("Not in this log: " + ", ".join(missing))

races = analyse(log_bytes, int(recall_min * 60), asdict(settings))
run_key = digest(log_bytes, recall_min, asdict(settings))

if not races:
    st.warning("No start guns were found. The log needs Expedition's start timer (TmToGun) running "
               "down to zero.")
    st.stop()

# ---------------------------------------------------------------------------
# Per-race review
# ---------------------------------------------------------------------------

day = log["TimeStamp"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Date", f"{day.iat[0]:%d %b %Y}")
m2.metric("Log", f"{day.iat[0]:%H:%M} – {day.iat[-1]:%H:%M}")
m3.metric("Starts", len(races))
m4.metric("Races", sum(r.start.kind == "Race" for r in races))

overview_slot = st.empty()

tabs = st.tabs([f"{'Race' if r.start.kind == 'Race' else 'Recall'} {r.number}" for r in races] + ["📤 Export"])

edited_events: dict[int, list[Event]] = {}
setups: dict[int, RaceSetup] = {}
included: dict[int, bool] = {}


def events_from_table(table: pd.DataFrame) -> list[Event]:
    out = []
    times = log["TimeStamp"]
    for _, row in table.dropna(subset=["Event", "Time"]).iterrows():
        t = pd.Timestamp(row["Time"])
        idx = int(min(times.searchsorted(t), len(times) - 1))
        out.append(Event(kind=str(row["Event"]), index=idx, time=times.iat[idx]))
    return sorted(out, key=lambda e: e.time)


def pick(label: str, options: list[str], key: str, previous: str | None) -> str:
    if not options:
        return ""
    index = options.index(previous) if previous in options else 0
    return st.selectbox(label, options, index=index, key=key)


def manual_input(var, key: str, previous):
    label = var.name + (f" ({var.units})" if var.units else "")
    help_text = var.comment.lstrip("# ") or None
    if var.kind == "list":
        options = var.options or [""]
        value = previous if previous in options else (var.default if var.default in options else options[0])
        return st.selectbox(label, options, index=options.index(value), key=key, help=help_text)
    if var.kind == "int":
        value = previous if previous is not None else (var.default or 0)
        return int(st.number_input(label, value=int(value), step=1, key=key, help=help_text))
    value = previous if previous is not None else (var.default or 0.0)
    return float(st.number_input(label, value=float(value), step=0.1, format="%.1f", key=key, help=help_text))


previous_setup: RaceSetup | None = None
for race, tab in zip(races, tabs):
    n = race.number
    k = f"{run_key}-{n}"
    with tab:
        head, toggle_col = st.columns([4, 1])
        with head:
            gun = f"Gun {race.start.time:%H:%M:%S}"
            if race.start.kind == "Recall":
                st.subheader(f"Recall {n} · {gun}")
            else:
                finish = next((e for e in race.events if e.kind == "Finish"), None)
                length = f" · {(finish.time - race.start.time).total_seconds() / 60:.0f} min" if finish else ""
                st.subheader(f"Race {n} · {gun}{length}")
        with toggle_col:
            included[n] = st.toggle("Include in export", value=race.start.kind == "Race" and bool(race.events),
                                    key=f"inc-{k}")
        for note in race.notes:
            st.caption("ℹ️ " + note)

        left, right = st.columns([3, 2], gap="large")
        with right:
            st.markdown("**Events**")
            table = pd.DataFrame({
                "Event": pd.Categorical([e.kind for e in race.events], categories=EVENT_TYPES),
                "Time": [e.time.to_pydatetime() for e in race.events],
            })
            edited = st.data_editor(
                table,
                key=f"ev-{k}",
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                column_config={
                    "Event": st.column_config.SelectboxColumn(options=list(EVENT_TYPES), required=True),
                    "Time": st.column_config.DatetimeColumn(format="HH:mm:ss", step=1, required=True),
                },
            )
            events = events_from_table(edited)
            edited_events[n] = events
            if events and events[-1].kind != "Finish":
                st.warning("The last event isn't a finish, so this race won't have one in the export.")

        with left:
            st.plotly_chart(race_map(log, race, events, tiles=tiles), width="stretch", key=f"map-{k}")
        st.plotly_chart(race_timeline(log, race, events), width="stretch", key=f"tl-{k}")

        st.markdown("**Sails and setup**")
        same = False
        if previous_setup is not None:
            same = st.toggle("Same as previous race", value=True, key=f"same-{n}")
        if same:
            setup = previous_setup
            st.caption(f"Upwind {setup.upwind()} · Downwind {setup.downwind()}")
        else:
            p = previous_setup or RaceSetup()
            c = st.columns(4)
            with c[0]:
                main = pick("Main", config.mains, f"main-{n}", p.main)
            with c[1]:
                jib = pick("Jib", config.jibs, f"jib-{n}", p.jib)
            with c[2]:
                stay = pick("Staysail", config.staysails, f"stay-{n}", p.staysail)
            with c[3]:
                spin = pick("Spinnaker", config.spinnakers, f"spin-{n}", p.spinnaker)
            manual = {}
            if config.manual:
                cols = st.columns(4)
                for i, var in enumerate(config.manual):
                    with cols[i % 4]:
                        manual[var.name] = manual_input(var, f"man-{n}-{var.name}", p.manual.get(var.name))
            setup = RaceSetup(main, jib, stay, spin, manual)
        setups[n] = setup
        previous_setup = setup

with overview_slot.container():
    st.plotly_chart(day_overview(log, races, included), width="stretch", key=f"ov-{run_key}")

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

with tabs[-1]:
    chosen = [r for r in races if included.get(r.number)]
    if not chosen:
        st.warning("No races are included. Switch on “Include in export” on a race tab.")
    else:
        day_events = build_day_events(log, chosen, setups, edited_events)
        xml = write_daysail_xml(day_events, boat_name or "Boat")
        file_name = f"eventField_{day.iat[0]:%Y-%m-%d}.xml"

        c1, c2 = st.columns([3, 1])
        c1.markdown(f"**{len(chosen)} race{'s' if len(chosen) != 1 else ''}**, {len(day_events)} events. "
                    "Races are numbered in the file in the order shown.")
        c2.download_button("Download event file", xml, file_name=file_name, mime="application/xml",
                           type="primary", width="stretch")
        if not boat_name:
            st.caption("Tip: set the boat name in the sidebar; it's written into the file.")

        preview = pd.DataFrame(
            {"Time": [e.time.strftime("%H:%M:%S") for e in day_events],
             "Type": [e.type for e in day_events],
             "Attribute": [e.attribute for e in day_events]}
        )
        st.dataframe(preview, hide_index=True, width="stretch", height=480)
        with st.expander("XML"):
            st.code(xml.decode(), language="xml")
