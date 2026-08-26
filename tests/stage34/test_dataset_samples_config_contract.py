from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from pystar.infrastructure import SampleTask, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _representative_payload() -> dict[str, Any]:
    raw_text = (PROJECT_ROOT / "config" / "experiment_config.yaml").read_text(
        encoding="utf-8"
    )
    return yaml.safe_load(raw_text)


def _write_payload(tmp_path: Path, payload: dict[str, Any]) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return config_path


def _sample_payload(
    tmp_path: Path, samples: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    payload = copy.deepcopy(_representative_payload())
    dataset = payload["dataset"]
    dataset["raw_data_path"] = str(tmp_path / "raw")
    dataset["samples"] = samples
    payload["codebook"]["gene_list"] = str(tmp_path / "genes.csv")
    payload["pipeline"]["output"]["directory"] = str(tmp_path / "output")
    return payload


@pytest.mark.parametrize(
    ("config_name", "sample_id"),
    [
        ("experiment_config.yaml", "leica_testis"),
        ("experiment_config_matlab_provider.yaml", "leica_testis"),
    ],
)
def test_load_config_accepts_shipped_sample_configs(
    config_name: str, sample_id: str
) -> None:
    config = load_config(str(PROJECT_ROOT / "config" / config_name))

    assert config.dataset.sample_tasks[0].sample_id == sample_id
    assert config.dataset.sample_tasks[0].fov_id == 1
    assert config.dataset.sample_tasks[-1].fov_id == 324
    assert len(config.dataset.sample_tasks) == 324


def test_load_config_accepts_ordered_samples_and_exposes_flattened_tasks(
    tmp_path: Path,
) -> None:
    payload = _sample_payload(
        tmp_path,
        {
            "sample_a": {"positions": [3, {"start": 5, "end": 6}]},
            "sample_b": {"positions": [9]},
        },
    )
    config_path = _write_payload(tmp_path, payload)

    config = load_config(str(config_path))

    assert [
        (task.sample_id, task.position_id, task.fov_id)
        for task in config.dataset.sample_tasks
    ] == [
        ("sample_a", 3, 3),
        ("sample_a", 5, 5),
        ("sample_a", 6, 6),
        ("sample_b", 9, 9),
    ]
    assert [
        (task.sample_id, task.position_id)
        for task in config.dataset.tasks_for_sample("sample_b")
    ] == [("sample_b", 9)]
    assert [task.fov_id for task in config.dataset.sample_tasks] == [3, 5, 6, 9]


def test_load_config_accepts_migrated_representative_config(tmp_path: Path) -> None:
    payload = _sample_payload(
        tmp_path, {"leica_testis": {"positions": [{"start": 1, "end": 324}]}}
    )
    config_path = _write_payload(tmp_path, payload)

    config = load_config(str(config_path))

    assert config.dataset.sample_tasks[0].sample_id == "leica_testis"
    assert config.dataset.sample_tasks[0].fov_id == 1
    assert config.dataset.sample_tasks[-1].fov_id == 324
    assert len(config.dataset.sample_tasks) == 324


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda payload: payload["dataset"].pop("samples"), "samples"),
        (lambda payload: payload["dataset"].update({"fov_list": [1]}), "fov_list"),
        (
            lambda payload: payload["dataset"].update({"parsed_fovs": [1]}),
            "parsed_fovs",
        ),
        (lambda payload: payload["dataset"].update({"samples": {}}), "samples"),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": []}}}
            ),
            "sample_a",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"bad/name": {"positions": [1]}}}
            ),
            "bad/name",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": [True]}}}
            ),
            "sample_a",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": ["1"]}}}
            ),
            "sample_a",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": [1.0]}}}
            ),
            "sample_a",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": ["1e0"]}}}
            ),
            "sample_a",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": [0]}}}
            ),
            "sample_a",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": [{"start": 4, "end": 2}]}}}
            ),
            "sample_a",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": [{"start": 1.0, "end": 2}]}}}
            ),
            "sample_a",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": [1, 1]}}}
            ),
            "Duplicate position 1",
        ),
        (
            lambda payload: payload["dataset"].update(
                {
                    "samples": {
                        "sample_a": {"positions": [1]},
                        "sample_b": {"positions": [1]},
                    }
                }
            ),
            "Duplicate position 1",
        ),
        (
            lambda payload: payload["dataset"].update(
                {"samples": {"sample_a": {"positions": [1], "unexpected": True}}}
            ),
            "unexpected",
        ),
    ],
)
def test_load_config_rejects_invalid_sample_declarations(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], Any],
    message: str,
) -> None:
    payload = _sample_payload(tmp_path, {"sample_a": {"positions": [1]}})
    _ = mutate(payload)
    config_path = _write_payload(tmp_path, payload)

    with pytest.raises(ValidationError, match=message):
        _ = load_config(str(config_path))


def test_load_config_rejects_unknown_selected_sample_after_parsing(
    tmp_path: Path,
) -> None:
    payload = _sample_payload(tmp_path, {"sample_a": {"positions": [1]}})
    config_path = _write_payload(tmp_path, payload)
    config = load_config(str(config_path))

    with pytest.raises(KeyError, match="missing_sample"):
        _ = config.dataset.tasks_for_sample("missing_sample")


def test_sample_task_rejects_non_integer_position_ids() -> None:
    with pytest.raises(ValidationError, match="position_id"):
        _ = SampleTask(sample_id="sample_a", position_id=1.0)


@pytest.mark.parametrize(
    "mutate",
    (
        lambda payload: payload["pipeline"]["registration"].update(
            {"unexpected_registration": True}
        ),
        lambda payload: payload["pipeline"]["spot_finding"].update(
            {"unexpected_spot_finding": True}
        ),
        lambda payload: payload["pipeline"].update({"unexpected_pipeline": True}),
    ),
)
def test_load_config_rejects_unknown_release_facing_pipeline_fields(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], Any],
) -> None:
    payload = _sample_payload(tmp_path, {"sample_a": {"positions": [1]}})
    _ = mutate(payload)
    config_path = _write_payload(tmp_path, payload)

    with pytest.raises(ValidationError, match="unexpected"):
        _ = load_config(str(config_path))
