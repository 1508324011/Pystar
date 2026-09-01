from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


def sample_shared_path(config: SimpleNamespace, sample_id: str) -> Path:
    return (
        Path(config.pipeline.output.directory) / "sample_shared" / f"{sample_id}.json"
    )


def write_sample_shared(
    config: SimpleNamespace,
    sample_id: str,
    positions: tuple[int, ...],
    *,
    include_round_2: bool = True,
) -> Path:
    round_ids = (1, 2) if include_round_2 else (1,)
    records = []
    for position_id in positions:
        volumes = []
        for round_id in round_ids:
            source_path = (
                Path(config.pipeline.output.directory).parent
                / "raw-authoritative"
                / sample_id
                / f"Position{position_id}"
                / f"round{round_id:03d}_ch0.tif"
            )
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_bytes(b"fixture path marker")
            volumes.append(
                {
                    "round_id": round_id,
                    "channel_id": 0,
                    "source_path": str(source_path.resolve()),
                    "dtype": "uint16",
                    "lower": float(round_id * 10),
                    "upper": float(round_id * 100),
                }
            )
        records.append({"position_id": position_id, "volumes": volumes})
    path = sample_shared_path(config, sample_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": "pystar.sample_shared",
                "schema_version": 1,
                "sample_id": sample_id,
                "positions": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def write_malformed_sample_shared(config: SimpleNamespace, sample_id: str) -> Path:
    path = sample_shared_path(config, sample_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not-json", encoding="utf-8")
    return path
