"""Versioned JSONL telemetry for the robust simulator."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass
from math import isfinite
from pathlib import Path
from typing import Any

FORMAT = "robust-connectivity"
VERSION = 1
_RESIDUAL_FIELDS = (
    "label", "scaled_residual", "scaled_tolerance", "intended_residual", "reserved_residual", "scale",
)


def json_value(value: Any) -> Any:
    """Detach dataclass and read-only mapping payloads. Nonfinite values are unavailable."""
    if is_dataclass(value):
        return {f.name: json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


class RobustTraceWriter:
    """Keep only the currently declared row schema per agent and flush each frame."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._file = self.path.open("x", encoding="utf-8")
        self._labels: dict[int, tuple[str, ...]] = {}
        self._started = self._finished = False

    def __enter__(self) -> RobustTraceWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._file.close()

    def _write(self, kind: str, data: dict[str, Any]) -> None:
        if self._finished:
            raise ValueError("The diagnostic stream has already been finalized.")
        frame = {"kind": kind, **data}
        self._file.write(json.dumps(json_value(frame), separators=(",", ":"), allow_nan=False) + "\n")
        self._file.flush()

    def start(self, metadata: dict[str, Any]) -> None:
        if self._started:
            raise ValueError("A diagnostic stream has one header.")
        self._write("header", {"format": FORMAT, "version": VERSION, **metadata})
        self._started = True

    def estimator(self, record: Any) -> None:
        self._write("estimator", {"record": record})

    def tick(self, record: dict[str, Any]) -> None:
        qp_frames = {}
        for i, qp in record["qp"].items():
            row = dict(qp)
            labels = tuple(row.pop("row_labels"))
            if labels != self._labels.get(i):
                self._write("row_labels", {"agent_id": i, "labels": labels})
                self._labels[i] = labels
            if (acceptance := row.get("acceptance")) is not None:
                indices = {label: index for index, label in enumerate(labels)}
                row["acceptance"] = {
                    **acceptance,
                    "residuals": [
                        [indices[entry["label"]], *(entry[field] for field in _RESIDUAL_FIELDS[1:])]
                        for entry in acceptance["residuals"]
                    ],
                }
            qp_frames[i] = row
        self._write("tick", {"record": {**record, "qp": qp_frames}})

    def finish(self, status: dict[str, Any]) -> None:
        self._write("footer", status)
        self._finished = True


def iter_robust_frames(path: Path | str) -> Iterator[dict[str, Any]]:
    """Decode the flushed prefix, including a footer when the simulator finalized it."""
    labels: dict[str, list[str]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            # A process interrupted mid-write may leave one unfinished final line.
            if not line.endswith("\n"):
                break
            frame = json.loads(line)
            kind = frame["kind"]
            if line_no == 1:
                if kind != "header" or (frame.get("format"), frame.get("version")) != (FORMAT, VERSION):
                    raise ValueError("Unsupported robust diagnostic format or missing header.")
            elif kind == "row_labels":
                labels[str(frame["agent_id"])] = frame["labels"]
                continue
            elif kind == "tick":
                for i, qp in frame["record"]["qp"].items():
                    qp["row_labels"] = labels[i]
                    if (acceptance := qp.get("acceptance")) is not None:
                        acceptance["residuals"] = [
                            dict(zip(_RESIDUAL_FIELDS, (labels[i][entry[0]], *entry[1:]), strict=True))
                            for entry in acceptance["residuals"]
                        ]
            yield frame
