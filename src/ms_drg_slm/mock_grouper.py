from __future__ import annotations

import json
import sys


def main() -> int:
    payload = json.load(sys.stdin)
    principal_diagnosis = payload.get("principal_diagnosis", "")
    principal_procedure = payload.get("principal_procedure", "")
    secondary = payload.get("secondary_diagnoses", [])

    if principal_procedure:
        mdc = "05"
        drg = "291" if any(code.startswith("J96") for code in secondary) else "292"
    elif principal_diagnosis.startswith("J"):
        mdc = "04"
        drg = "193"
    elif principal_diagnosis.startswith("I"):
        mdc = "05"
        drg = "293"
    else:
        mdc = "23"
        drg = "871"

    result = {
        "mdc": mdc,
        "ms_drg": drg,
        "return_code": "0",
    }
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
