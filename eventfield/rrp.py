"""Read sails and manual-entry variables from an RRP config file."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import BinaryIO


@dataclass
class ManualVariable:
    name: str
    kind: str  # "list", "int" or "float"
    options: list[str] = field(default_factory=list)  # for "list"
    default: str | float | int | None = None
    units: str = ""
    comment: str = ""


@dataclass
class RrpConfig:
    mains: list[str]
    jibs: list[str]
    spinnakers: list[str]
    manual: list[ManualVariable]

    @property
    def staysails(self) -> list[str]:
        # RRP has no staysail group; staysails are chosen from the headsails.
        return [""] + self.jibs


DEFAULT_CONFIG = RrpConfig(
    mains=["Mainsail"], jibs=["Jib"], spinnakers=["Spinnaker"], manual=[]
)


def _number(value: str | None, as_int: bool) -> int | float | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value)) if as_int else float(value)
    except ValueError:
        return None


def parse_rrp_config(source: str | bytes | BinaryIO) -> RrpConfig:
    if isinstance(source, bytes):
        root = ET.fromstring(source.decode("utf-8-sig"))
    else:
        root = ET.parse(source).getroot()

    def sails(group: str) -> list[str]:
        return [i.get("name", "") for i in root.findall(f"./sailinventory/item[@sailgroup='{group}']")]

    manual: list[ManualVariable] = []
    for item in root.findall("./perfvariables/item[@calculationtype='ManualEntry']"):
        name = item.get("name", "")
        vtype = item.get("type")
        common = dict(units=item.get("units", ""), comment=item.get("comments", ""))
        if vtype == "FromList":
            options = [o for o in (item.get("calculationformula") or "").split(";") if o != ""]
            default = item.get("defaultvalue")
            manual.append(ManualVariable(name, "list", options, default if default in options else None, **common))
        elif vtype == "Scalar":
            as_int = item.get("decimals") == "0"
            manual.append(
                ManualVariable(name, "int" if as_int else "float",
                               default=_number(item.get("defaultvalue"), as_int), **common)
            )

    return RrpConfig(mains=sails("M"), jibs=sails("H"), spinnakers=sails("S"), manual=manual)
