"""Report this PC's training hardware as one JSON line: ``python -m app.workers.hardware_probe``."""

from __future__ import annotations

import json
import sys

from app.core.hardware import probe_hardware

RESULT_PREFIX = "HARDWARE_PROBE_RESULT "


def main() -> int:
    """Print the probe result. Never fails: an unreadable GPU is reported as unknown."""
    info = probe_hardware()
    sys.stdout.write(RESULT_PREFIX + json.dumps(info.to_dict()) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
