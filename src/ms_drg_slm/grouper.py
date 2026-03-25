from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .schemas import EncounterRecord
from .versioning import GrouperVersion, resolve_version


class CmsGrouperClient:
    def __init__(self, version_config: str | Path) -> None:
        self.version_config = Path(version_config)

    def resolve(self, discharge_date: str) -> GrouperVersion:
        return resolve_version(discharge_date, self.version_config)

    def group(self, encounter: EncounterRecord) -> dict[str, str]:
        version = self.resolve(encounter.discharge_date)
        payload = encounter.to_dict()
        payload["ms_drg_version"] = version.version
        command = list(version.grouper_command)
        if command and command[0] == "python":
            command[0] = sys.executable
        proc = subprocess.run(
            command,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(proc.stdout)
        result["version"] = version.version
        return result
