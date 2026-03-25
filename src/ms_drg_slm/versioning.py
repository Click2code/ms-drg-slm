from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml


@dataclass
class GrouperVersion:
    version: str
    effective_start: date
    effective_end: date
    grouper_command: list[str]


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def load_versions(config_path: str | Path) -> list[GrouperVersion]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    versions = []
    for row in payload["versions"]:
        versions.append(
            GrouperVersion(
                version=row["version"],
                effective_start=_parse_date(row["effective_start"]),
                effective_end=_parse_date(row["effective_end"]),
                grouper_command=list(row["grouper_command"]),
            )
        )
    return versions


def resolve_version(discharge_date: str, config_path: str | Path) -> GrouperVersion:
    target = _parse_date(discharge_date)
    for version in load_versions(config_path):
        if version.effective_start <= target <= version.effective_end:
            return version
    raise ValueError(f"No Grouper version configured for discharge date {discharge_date}")
