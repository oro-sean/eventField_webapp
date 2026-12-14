"""Plotly figures for the GUI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .models import Event, Race

PRESTART_S = 360
AFTER_FINISH_S = 120
LEG_COLOURS = ["#0B6E99", "#E07A1F", "#2A9D8F", "#C2410C", "#6D28D9", "#0E7490", "#B45309", "#4D7C0F"]
EVENT_SYMBOLS = {"Top": "triangle", "Bottom": "triangle", "Finish": "star"}
EVENT_COLOURS = {"Top": "#E07A1F", "Bottom": "#0B6E99", "Finish": "#111827", "Start": "#16A34A"}


def race_slice(log: pd.DataFrame, race: Race, events: list[Event]) -> tuple[int, int]:
    first = max(race.start.index - PRESTART_S, 0)
    finish = next((e.index for e in events if e.kind == "Finish"), None)
    last = min((finish + AFTER_FINISH_S) if finish is not None else race.end_index, len(log))
    return first, last


def leg_labels(n: int, offset: int, race: Race, events: list[Event]) -> np.ndarray:
    """Label rows first..first+n as Pre-start, Leg 1, Leg 2, ..., After finish."""
    rows = np.arange(offset, offset + n)
    labels = np.full(n, "Pre-start", dtype=object)
    bounds = [race.start.index] + [e.index for e in sorted(events, key=lambda e: e.index)]
    for i, (a, b) in enumerate(zip(bounds, bounds[1:] + [None]), start=1):
        mask = rows >= a if b is None else (rows >= a) & (rows < b)
        labels[mask] = f"Leg {i}"
    if events and events[-1].kind == "Finish":
        labels[rows >= events[-1].index] = "After finish"
    return labels


def _zoom(lat: pd.Series, lon: pd.Series) -> float:
    span = max(lat.max() - lat.min(), (lon.max() - lon.min()) * np.cos(np.radians(lat.mean())), 1e-4)
    return float(np.clip(np.log2(360 / span) - 1.2, 3, 17))


def race_map(log: pd.DataFrame, race: Race, events: list[Event], height: int = 520, tiles: bool = True) -> go.Figure:
    """Track coloured by leg. ``tiles`` adds a web map underneath (needs internet)."""
    Trace = go.Scattermap if tiles else go.Scatter
    first, last = race_slice(log, race, events)
    frame = log.iloc[first:last:3]
    labels = leg_labels(len(log.iloc[first:last]), first, race, events)[::3]

    fig = go.Figure()
    order = ["Pre-start"] + sorted({l for l in labels if l.startswith("Leg")}, key=lambda s: int(s.split()[1])) + ["After finish"]
    for i, label in enumerate(order):
        mask = labels == label
        if not mask.any():
            continue
        colour = "#9CA3AF" if label in ("Pre-start", "After finish") else LEG_COLOURS[(i - 1) % len(LEG_COLOURS)]
        part = frame[mask]
        fig.add_trace(
            Trace(
                **_xy(part["Lat"], part["Lon"], tiles), mode="markers", name=label,
                marker=dict(size=4, color=colour),
                customdata=np.stack([part["TimeStamp"].dt.strftime("%H:%M:%S"), part["Bsp"], part["Twa"]], axis=-1),
                hovertemplate="%{customdata[0]}<br>BSP %{customdata[1]:.1f} kn<br>TWA %{customdata[2]:.0f}°<extra>" + label + "</extra>",
            )
        )

    s = race.start
    fig.add_trace(
        Trace(
            **_xy([s.pin[0], s.boat[0]], [s.pin[1], s.boat[1]], tiles), mode="lines+markers",
            name="Start line", line=dict(width=4, color=EVENT_COLOURS["Start"]),
            marker=dict(size=9, color=EVENT_COLOURS["Start"]), hoverinfo="name",
        )
    )

    for kind in ("Top", "Bottom", "Finish"):
        evs = [e for e in events if e.kind == kind]
        if not evs:
            continue
        rows = log.iloc[[e.index for e in evs]]
        fig.add_trace(
            Trace(
                **_xy(rows["Lat"], rows["Lon"], tiles), mode="markers", name=kind,
                marker=dict(size=14, color=EVENT_COLOURS[kind]),
                text=[f"{kind} {e.time:%H:%M:%S}" for e in evs], hoverinfo="text",
            )
        )

    lat, lon = frame["Lat"], frame["Lon"]
    legend = dict(orientation="h", yanchor="bottom", y=0.01, x=0.01, bgcolor="rgba(255,255,255,0.8)")
    if tiles:
        fig.update_layout(
            map=dict(style="carto-positron", center=dict(lat=float(lat.mean()), lon=float(lon.mean())),
                     zoom=_zoom(lat, lon)),
            margin=dict(l=0, r=0, t=0, b=0), height=height, legend=legend,
        )
    else:
        # Equal distances on both axes: one degree of longitude is shorter.
        aspect = 1 / np.cos(np.radians(float(lat.mean())))
        fig.update_layout(
            margin=dict(l=0, r=0, t=0, b=0), height=height, legend=legend, plot_bgcolor="#F1F5F9",
            xaxis=dict(title=None, showticklabels=False, showgrid=False, zeroline=False),
            yaxis=dict(title=None, showticklabels=False, showgrid=False, zeroline=False,
                       scaleanchor="x", scaleratio=aspect),
        )
    return fig


def _xy(lat, lon, tiles: bool) -> dict:
    return dict(lat=lat, lon=lon) if tiles else dict(x=lon, y=lat)


def race_timeline(log: pd.DataFrame, race: Race, events: list[Event], height: int = 300) -> go.Figure:
    first, last = race_slice(log, race, events)
    frame = log.iloc[first:last]
    twa = frame["Twa"].abs().rolling(10, center=True, min_periods=1).median()
    bsp = frame["Bsp"].rolling(10, center=True, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame["TimeStamp"], y=twa, name="|TWA| °", line=dict(color="#0B6E99", width=1.5)))
    fig.add_trace(go.Scatter(x=frame["TimeStamp"], y=bsp, name="BSP kn", yaxis="y2", line=dict(color="#E07A1F", width=1.5)))
    fig.add_hline(y=90, line=dict(color="#9CA3AF", dash="dot", width=1))

    marks = [("Start", race.start.time)] + [(e.kind, e.time) for e in events]
    for kind, t in marks:
        fig.add_vline(x=t, line=dict(color=EVENT_COLOURS[kind], width=1.5, dash="dash"))
        fig.add_annotation(x=t, y=1.02, yref="paper", text=kind, showarrow=False,
                           font=dict(size=11, color=EVENT_COLOURS[kind]))

    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis=dict(title="|TWA| °", range=[0, 180], tickvals=[0, 45, 90, 135, 180]),
        yaxis2=dict(title="BSP kn", overlaying="y", side="right", rangemode="tozero", showgrid=False),
        legend=dict(orientation="h", y=-0.2),
        hovermode="x unified",
    )
    return fig


def day_overview(log: pd.DataFrame, races: list[Race], included: dict[int, bool], height: int = 220) -> go.Figure:
    frame = log.iloc[::10]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame["TimeStamp"], y=frame["Bsp"].rolling(6, min_periods=1).mean(),
                             name="BSP kn", line=dict(color="#0B6E99", width=1)))
    for race in races:
        finish = next((e for e in race.events if e.kind == "Finish"), None)
        end = finish.time if finish else log["TimeStamp"].iat[race.end_index - 1]
        on = included.get(race.number, False)
        fig.add_vrect(x0=race.start.time, x1=end, line_width=0,
                      fillcolor="#2A9D8F" if on else "#9CA3AF", opacity=0.18 if on else 0.12)
        label = f"Race {race.number}" if race.start.kind == "Race" else f"Recall {race.number}"
        fig.add_annotation(x=race.start.time, y=1.0, yref="paper", text=label, showarrow=False,
                           xanchor="left", font=dict(size=11))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=20, b=10), showlegend=False,
                      yaxis=dict(title="BSP kn", rangemode="tozero"), hovermode="x unified")
    return fig
