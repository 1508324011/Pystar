from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

from ._io_image_loader import ImageLoader
from ._io_paths import get_sample_normalization_bounds_path
from ._sample_artifacts import (
    NormalizationBounds,
    NormalizationBoundsGroupKey,
    load_reusable_normalization_bounds,
    write_normalization_bounds,
)
from ._sample_calibration import (
    HistogramObservation,
    NormalizationSpec,
    SampleManifestVolume,
    histogram_for_pixels,
    sequencing_volumes,
    calibrate_histograms,
)
from .infrastructure import ExperimentConfig, SampleTask


QC_COLUMNS = (
    "sample_id",
    "position_id",
    "round_id",
    "channel_id",
    "source_path",
    "status",
    "dtype",
    "pixel_count",
    "error",
)


@dataclass(frozen=True, slots=True)
class ReadableVolume:
    manifest: SampleManifestVolume
    observation: HistogramObservation | None
    dtype: str
    pixel_count: int


def qc_row(
    task: SampleTask,
    round_id: int,
    channel_id: int,
    source_path: Path | str,
    status: str,
    dtype: str,
    pixel_count: int,
    error: str,
) -> tuple[str, ...]:
    return (
        task.sample_id,
        str(task.position_id),
        str(round_id),
        str(channel_id),
        str(source_path),
        status,
        dtype,
        str(pixel_count),
        error,
    )


def record_volume(
    loader: ImageLoader,
    task: SampleTask,
    round_id: int,
    channel_id: int,
    records: list[SampleManifestVolume],
    readable: list[ReadableVolume],
    qc_rows: list[tuple[str, ...]],
    failures: list[str],
) -> None:
    try:
        source_path = loader._get_path(task.fov_id, round_id, channel_id)
    except FileNotFoundError as exc:
        qc_rows.append(
            qc_row(task, round_id, channel_id, "", "missing", "", 0, str(exc))
        )
        failures.append(str(exc))
        return
    except ValueError as exc:
        qc_rows.append(
            qc_row(task, round_id, channel_id, "", "ambiguous", "", 0, str(exc))
        )
        failures.append(str(exc))
        return
    except (IndexError, KeyError, TypeError) as exc:
        qc_rows.append(
            qc_row(task, round_id, channel_id, "", "invalid_pattern", "", 0, str(exc))
        )
        failures.append(str(exc))
        return

    manifest_volume = SampleManifestVolume(
        sample_id=task.sample_id,
        position_id=task.position_id,
        round_id=round_id,
        channel_id=channel_id,
        source_path=str(source_path),
    )
    records.append(manifest_volume)
    try:
        pixels = np.asarray(tifffile.imread(source_path))
        dtype, histogram, pixel_count = histogram_for_pixels(pixels)
    except ValueError as exc:
        dtype = str(pixels.dtype) if "pixels" in locals() else ""
        pixel_count = int(pixels.size) if "pixels" in locals() else 0
        readable.append(ReadableVolume(manifest_volume, None, dtype, pixel_count))
        qc_rows.append(
            qc_row(
                task,
                round_id,
                channel_id,
                source_path,
                "unsupported_dtype" if pixel_count else "unreadable",
                dtype,
                pixel_count,
                str(exc),
            )
        )
        failures.append(str(exc))
        return
    except (OSError, tifffile.TiffFileError) as exc:
        qc_rows.append(
            qc_row(
                task, round_id, channel_id, source_path, "unreadable", "", 0, str(exc)
            )
        )
        failures.append(str(exc))
        return

    observation = HistogramObservation(
        key=NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id),
        dtype=dtype,
        histogram=histogram,
        pixel_count=pixel_count,
    )
    readable.append(ReadableVolume(manifest_volume, observation, dtype, pixel_count))
    qc_rows.append(
        qc_row(
            task, round_id, channel_id, source_path, "readable", dtype, pixel_count, ""
        )
    )


def resolve_sample_bounds(
    config: ExperimentConfig,
    sample_id: str,
    normalizer: NormalizationSpec,
    readable: list[ReadableVolume],
    recalibrate: bool,
) -> tuple[Path, NormalizationBounds]:
    bounds_path = get_sample_normalization_bounds_path(
        Path(config.pipeline.output.directory), sample_id
    )
    required_groups = tuple(
        NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id)
        for round_id, channel_id in sequencing_volumes(config)
    )
    if bounds_path.exists() and not recalibrate:
        return bounds_path, load_reusable_normalization_bounds(
            bounds_path, required_groups
        )

    observations = tuple(
        volume.observation for volume in readable if volume.observation is not None
    )
    bounds = calibrate_histograms(
        observations, normalizer.min_percentile, normalizer.max_percentile
    )
    write_normalization_bounds(bounds_path, bounds)
    return bounds_path, bounds
