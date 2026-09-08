from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast, TextIO


def write_atomic_text(path: Path, payload: str) -> None:
    def write_payload(stream: TextIO) -> None:
        stream.write(payload)
        stream.write("\n")

    write_atomic_stream(path, write_payload)


def write_atomic_stream(
    path: Path,
    write_payload: Callable[[TextIO], None],
    *,
    newline: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    owned_temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline=newline,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            owned_temporary_path = Path(stream.name)
            write_payload(cast(TextIO, stream))
            stream.flush()
            os.fsync(stream.fileno())
        owned_temporary_path.replace(path)
        owned_temporary_path = None
    finally:
        if owned_temporary_path is not None:
            owned_temporary_path.unlink(missing_ok=True)
