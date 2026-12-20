"""eventField: turn an Expedition log into an RRP daysail event file."""

from .export import RaceSetup, build_day_events, write_daysail_xml
from .legs import DetectionSettings, detect
from .log import LogError, load_log
from .models import Event, Race, Start
from .rrp import DEFAULT_CONFIG, RrpConfig, parse_rrp_config
from .starts import find_starts

__all__ = [
    "DEFAULT_CONFIG",
    "DetectionSettings",
    "Event",
    "LogError",
    "Race",
    "RaceSetup",
    "RrpConfig",
    "Start",
    "build_day_events",
    "detect",
    "find_starts",
    "load_log",
    "parse_rrp_config",
    "write_daysail_xml",
]
