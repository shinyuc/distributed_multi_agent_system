"""Flushed per-tick JSONL diagnostics for the controls-only joint controller."""

import json
from collections.abc import Iterator
from pathlib import Path

from diagnostics.robust_stream import json_value


FORMAT = "centralized-exact"
VERSION = 1


class CentralizedExactTraceWriter:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._file = self.path.open("x", encoding="utf-8")
        self._started = self._finished = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._file.close()

    def write(self, kind: str, data: dict) -> None:
        if (not self._started and kind != "header") or (self._started and kind == "header") or self._finished:
            raise ValueError("A centralized-exact trace has one header and one terminal footer.")
        frame = json_value({"kind": kind, **data})
        self._file.write(json.dumps(frame, separators=(",", ":"), allow_nan=False) + "\n")
        self._file.flush()
        self._started = True
        self._finished = kind == "footer"


def iter_centralized_exact_frames(path: Path | str) -> Iterator[dict]:
    """Read the flushed prefix, including a footer if the run finalized."""
    with Path(path).open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if not line.endswith("\n"):
                break
            frame = json.loads(line)
            if index == 0 and (frame.get("kind"), frame.get("format"), frame.get("version")) != (
                "header", FORMAT, VERSION,
            ):
                raise ValueError("Unsupported centralized-exact trace format or missing header.")
            yield frame
