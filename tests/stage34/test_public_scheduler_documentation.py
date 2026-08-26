from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_SCHEDULER_FILES = (
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "config" / "README.md",
    PROJECT_ROOT / "config" / "experiment_config.yaml",
    PROJECT_ROOT / "config" / "experiment_config_matlab_provider.yaml",
    PROJECT_ROOT / "notebooks" / "01_Registration.ipynb",
)


def test_public_scheduler_files_do_not_document_removed_fov_fields() -> None:
    contents = {
        path: path.read_text(encoding="utf-8") for path in PUBLIC_SCHEDULER_FILES
    }

    stale_references = {
        path: reference
        for path, content in contents.items()
        for reference in ("fov_list", "parsed_fovs")
        if reference in content
    }

    assert not stale_references
