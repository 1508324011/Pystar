"""Global shift acceptance uses the full reference clean FOV for both providers."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from pystar.infrastructure import GlobalRegistrationParams, RegistrationConfig
from pystar.matlab_registration import (
    build_matlab_local_registration_plan,
    build_matlab_registration_plan,
)
from pystar.registration import (
    RegistrationEngine,
    _build_scope_descriptor,
    compute_global_shift_3d,
)

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
FULL_SHAPE = (35, 101, 203)


@pytest.fixture
def engine() -> RegistrationEngine:
    # ========================================================================
    # 步骤1： 构建隔离配准入口
    # 1) 使用真实配置默认值，不读取图像或历史产物。
    # 2) 仅以合成 volume 和 mock provider 检查公共判定。
    # ========================================================================
    logger.info("步骤1开始：构建隔离配准入口")
    # 1.1 保留真实配置校验和 native/MATLAB handler。
    registration = RegistrationConfig.model_validate(
        {
            "reference_round": 1,
            "source": {"mip_channels": [0]},
            "global": {"params": {"downsample_factor": 1}},
            "local": {"enabled": True, "method": "demons_3d"},
        }
    )
    result = RegistrationEngine(
        SimpleNamespace(pipeline=SimpleNamespace(registration=registration))
    )
    logger.info("步骤1结束：构建隔离配准入口")
    return result


def _scope(full_shape: tuple[int, int, int] = FULL_SHAPE) -> dict[str, Any]:
    return {
        "coverage_mode": "tile_local",
        "region_origin_zyx": [0, 20, 30],
        "region_shape_zyx": [4, 8, 12],
        "full_volume_shape_zyx": list(full_shape),
    }


def _provider_result(
    monkeypatch: pytest.MonkeyPatch,
    engine: RegistrationEngine,
    provider: str,
    shift: tuple[float, float, float],
) -> None:
    if provider == "native":
        monkeypatch.setattr(
            "pystar.registration.phase_cross_correlation",
            Mock(return_value=(np.asarray(shift, dtype=np.float32), 0.05, 0.0)),
        )
    else:
        backend = Mock()
        backend.compute_global_shift.return_value = {
            "global_shift_3d": np.asarray(shift, dtype=np.float32),
            "global_corr": 0.95,
            "backend_metadata": {"provider": "matlab", "mock": True},
        }
        monkeypatch.setattr(engine, "_get_matlab_backend", lambda: backend)


def _run(
    engine: RegistrationEngine,
    provider: str,
    full_shape: tuple[int, int, int] = FULL_SHAPE,
) -> Any:
    volume = np.ones((4, 8, 12), dtype=np.float32)
    return engine._run_global_registration(
        handler_name=f"_run_global_registration_{provider}",
        provider=provider,
        method="phase_corr_3d",
        fov_id=7,
        round_id=2,
        ref_round=1,
        ref_scope_3d=volume,
        mov_scope_3d=volume,
        scope_descriptor=_scope(full_shape),
    )


@pytest.mark.parametrize("provider", ["native", "matlab"])
@pytest.mark.parametrize("axis", [0, 1, 2], ids=["z", "y", "x"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_each_signed_axis_excess_fails_at_shared_authority(
    engine: RegistrationEngine,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    provider: str,
    axis: int,
    sign: int,
) -> None:
    shift = [0.0, 0.0, 0.0]
    shift[axis] = sign * (FULL_SHAPE[axis] * 0.1 + 0.01)
    _provider_result(monkeypatch, engine, provider, tuple(shift))
    recorder = Mock()
    engine._registration_diagnostics = recorder
    with caplog.at_level(logging.INFO), pytest.raises(ValueError) as caught:
        _run(engine, provider)
    message = str(caught.value)
    for token in (
        "fov_id=7", "round_id=2", "reference_round=1", f"provider={provider}",
        "shift_zyx=", "full_volume_shape_zyx=(35, 101, 203)",
        "axis_percent_zyx=", "limit_percent_zyx=(10.0, 10.0, 10.0)",
        f"exceeded_axes={['z', 'y', 'x'][axis]}",
    ):
        assert token in message
        assert token in caplog.text
    recorder.record_global_registration.assert_called_once()


@pytest.mark.parametrize("provider", ["native", "matlab"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_equal_limits_are_allowed_and_logged(
    engine: RegistrationEngine,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    provider: str,
    sign: int,
) -> None:
    shift = (sign * 3.0, sign * 10.0, sign * 20.0)
    _provider_result(monkeypatch, engine, provider, shift)
    with caplog.at_level(logging.INFO):
        actual, corr, _ = _run(engine, provider, (30, 100, 200))
    np.testing.assert_array_equal(actual, np.asarray(shift, dtype=np.float32))
    assert corr == pytest.approx(0.95)
    assert "axis_percent_zyx=(10.0, 10.0, 10.0)" in caplog.text
    assert "exceeded_axes=none" in caplog.text
    assert "fov_id=7" in caplog.text
    assert f"provider={provider}" in caplog.text


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["z", "y", "x"])
@pytest.mark.parametrize("direction", [-1, 0, 1], ids=["below", "equal", "above"])
def test_fractional_boundary_is_not_rounded(
    engine: RegistrationEngine, monkeypatch: pytest.MonkeyPatch, axis: int, direction: int
) -> None:
    full_shape = (35, 105, 205)
    limit = full_shape[axis] * 0.1
    value = limit if direction == 0 else np.nextafter(limit, np.inf * direction)
    shift = np.zeros(3, dtype=np.float64)
    shift[axis] = value
    result = (shift, 0.95, None)
    monkeypatch.setattr(engine, "_run_global_registration_native", Mock(return_value=result))
    if direction > 0:
        with pytest.raises(ValueError, match="exceeded_axes="):
            _run(engine, "native", full_shape)
    else:
        assert _run(engine, "native", full_shape) is result


@pytest.mark.parametrize("provider", ["native", "matlab"])
def test_full_fov_dimensions_override_crop_and_yaml_dimensions(
    engine: RegistrationEngine, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    engine.cfg.dataset = SimpleNamespace(dimensions=[1, 1, 1])
    shift = (3.0, -10.0, 20.0)
    _provider_result(monkeypatch, engine, provider, shift)
    actual, _, _ = _run(engine, provider)
    np.testing.assert_array_equal(actual, np.asarray(shift, dtype=np.float32))


@pytest.mark.parametrize("scope_mode", ["full_fov", "tile_local"])
def test_scope_full_dimensions_come_from_reference_clean_shape(scope_mode: str) -> None:
    clean = np.ones((5, 32, 48), dtype=np.float32)
    scope = _build_scope_descriptor(clean, scope_mode)
    assert scope["full_volume_shape_zyx"] == [5, 32, 48]
    if scope_mode == "tile_local":
        assert scope["region_shape_zyx"][1:] != [32, 48]


@pytest.mark.parametrize("provider", ["native", "matlab"])
def test_large_absolute_shift_within_axis_limits_is_allowed(
    engine: RegistrationEngine, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    shift = (250.0, -400.0, 500.0)
    _provider_result(monkeypatch, engine, provider, shift)
    actual, _, _ = _run(engine, provider, (3000, 5000, 6000))
    np.testing.assert_array_equal(actual, shift)


def test_xy_downsampling_restores_scale_before_limits(
    engine: RegistrationEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = GlobalRegistrationParams(downsample_factor=4)
    engine.reg_cfg = engine.reg_cfg.model_copy(
        update={"global_stage": engine.reg_cfg.global_stage.model_copy(update={"params": params})}
    )
    phase_corr = Mock(return_value=(np.array([0.0, 2.5, -5.0]), 0.05, 0.0))
    monkeypatch.setattr("pystar.registration.phase_cross_correlation", phase_corr)
    actual, _, _ = _run(engine, "native", (30, 100, 200))
    np.testing.assert_array_equal(actual, [0.0, 10.0, -20.0])
    assert phase_corr.call_args.args[0].shape == (4, 2, 3)
    phase_corr.return_value = (np.array([0.0, 2.51, 0.0]), 0.05, 0.0)
    with pytest.raises(ValueError, match="exceeded_axes=y"):
        _run(engine, "native", (30, 100, 200))


@pytest.mark.parametrize("provider", ["native", "matlab"])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_shift_fails_before_warp(
    engine: RegistrationEngine, monkeypatch: pytest.MonkeyPatch,
    provider: str, axis: int, invalid: float,
) -> None:
    shift = [0.0, 0.0, 0.0]
    shift[axis] = invalid
    _provider_result(monkeypatch, engine, provider, tuple(shift))
    with pytest.raises(ValueError, match="nonfinite_axes="):
        _run(engine, provider)


@pytest.mark.parametrize("field", ["max_shift_z_fraction", "max_shift_xy_fraction"])
@pytest.mark.parametrize("value", [0.0, -0.1, 1.000001, np.nan, np.inf, -np.inf])
def test_invalid_config_fractions_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=field):
        GlobalRegistrationParams.model_validate({field: value})


@pytest.mark.parametrize("value", [0.000001, 0.1, 1.0])
def test_valid_config_fractions(value: float) -> None:
    params = GlobalRegistrationParams.model_validate(
        {"max_shift_z_fraction": value, "max_shift_xy_fraction": value}
    )
    assert params.max_shift_z_fraction == value
    assert params.max_shift_xy_fraction == value


def test_separate_z_and_xy_limits(engine: RegistrationEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    params = GlobalRegistrationParams.model_validate(
        {
            "downsample_factor": 1,
            "max_shift_z_fraction": 0.2,
            "max_shift_xy_fraction": 0.05,
        }
    )
    engine.reg_cfg = engine.reg_cfg.model_copy(
        update={"global_stage": engine.reg_cfg.global_stage.model_copy(update={"params": params})}
    )
    _provider_result(monkeypatch, engine, "native", (6.0, 5.0, 10.0))
    _run(engine, "native", (30, 100, 200))
    _provider_result(monkeypatch, engine, "native", (0.0, 5.01, 0.0))
    with pytest.raises(ValueError, match="exceeded_axes=y"):
        _run(engine, "native", (30, 100, 200))


@pytest.mark.parametrize("name", ["experiment_config.yaml", "experiment_config_matlab_provider.yaml"])
def test_defaults_and_examples_remove_old_shift_field(name: str) -> None:
    params = GlobalRegistrationParams()
    assert params.max_shift_z_fraction == params.max_shift_xy_fraction == 0.10
    config = yaml.safe_load((ROOT / "config" / name).read_text())
    registration = RegistrationConfig.model_validate(config["pipeline"]["registration"])
    assert registration.global_stage.params.max_shift_z_fraction == 0.10
    assert registration.global_stage.params.max_shift_xy_fraction == 0.10
    assert "max_shift" not in GlobalRegistrationParams.model_fields
    assert not hasattr(registration, "global_max_shift")
    assert "max_shift" not in inspect.signature(compute_global_shift_3d).parameters
    with pytest.raises(ValidationError, match="max_shift"):
        GlobalRegistrationParams.model_validate({"max_shift": 200})
    with pytest.raises(ValidationError, match="global_max_shift"):
        RegistrationConfig.model_validate({**config["pipeline"]["registration"], "global_max_shift": 200})


@pytest.mark.parametrize("local", [False, True])
def test_matlab_plans_do_not_send_python_shift_limits(local: bool) -> None:
    config = SimpleNamespace(
        providers=SimpleNamespace(matlab=SimpleNamespace(registration=SimpleNamespace(
            volume_transfer_mode="temporary_tiff", input_volume_dtype="uint8", use_gpu=False,
        ))),
        pipeline=SimpleNamespace(registration=SimpleNamespace(
            downsample_factor=4,
            local_method="demons_3d", demons_3d=SimpleNamespace(
                num_iter=50, smoothing_sigma=1.0, pyramid_levels=None,
            ),
        )),
    )
    builder = build_matlab_local_registration_plan if local else build_matlab_registration_plan
    plan = builder(config, fov_id=7, round_id=2, reference_round=1,
                   scope_descriptor=_scope(), volume_shape_zyx=(4, 8, 12))
    assert "global_max_shift" not in plan
    assert "max_shift_z_fraction" not in plan
    assert "max_shift_xy_fraction" not in plan
    assert plan["downsample_factor"] == 4
    for name in ("pystar_register_global_entry.m", "pystar_phasecorr_global_shift.m"):
        source = (ROOT / "matlab_runtime" / "pystar_registration" / name).read_text()
        assert "max_shift" not in source
        assert "LargeShift" not in source


@pytest.mark.parametrize("provider", ["native", "matlab"])
def test_worker_exits_one_before_warp_local_or_downstream(
    engine: RegistrationEngine, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    # ========================================================================
    # 步骤2： 核对真实 worker 异常边界
    # 1) 加载仓库 worker，隔离配置、预处理和所有外部读写。
    # 2) 保留真实 orchestration；超限后所有后续入口必须未被调用。
    # ========================================================================
    logger.info("步骤2开始：核对真实 worker 异常边界")
    # 2.1 用合成超限结果触发公共 authority。
    _provider_result(monkeypatch, engine, provider, (4.0, 0.0, 0.0))
    post_global = Mock(side_effect=AssertionError("unexpected warp"))
    local = Mock(side_effect=AssertionError("unexpected local"))
    monkeypatch.setattr(engine, "_compute_post_global_registration_state", post_global)
    monkeypatch.setattr(engine, "_run_local_native_demons_3d", local)
    spec = importlib.util.spec_from_file_location("global_shift_test_worker", ROOT / "scripts" / "batch_pystar.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(sys, "argv", ["batch_pystar.py", "--config", "synthetic.yaml", "--task_id", "1"])
    monkeypatch.setattr(worker, "load_config", lambda _: engine.cfg)
    engine.cfg.pipeline.output = SimpleNamespace(directory="unused")
    monkeypatch.setattr(worker, "resolve_sample_worker_input", lambda *_: SimpleNamespace(
        task=SimpleNamespace(fov_id=7, sample_id="synthetic"), total_tasks=1, preprocessing_context=None,
    ))
    monkeypatch.setattr(worker, "setup_logger", lambda *_: logging.getLogger("global_shift_test_worker"))
    monkeypatch.setattr(worker, "should_use_shared_matlab_session", lambda _: False)
    monkeypatch.setattr(worker, "DataSanitizer", Mock())
    monkeypatch.setattr(worker, "RegistrationEngine", lambda *args, **kwargs: engine)
    strategy = engine._build_round_registration_strategy(global_provider=provider)
    volume = np.ones((4, 8, 12), dtype=np.float32)
    monkeypatch.setattr(engine, "register_fov", lambda _: engine._register_round_orchestrated(
        fov_id=7, round_id=2, ref_round=1, ref_scope_3d=volume,
        ref_mip_clean=volume.max(axis=0), mov_scope_3d=volume,
        scope_descriptor=_scope(), strategy=strategy,
    ))
    # 2.2 任何下游构造调用都视作越过失败边界。
    downstream = {name: Mock() for name in ("SpotFinder", "SignalMiner", "Decoder", "write_performance_telemetry")}
    for name, mock in downstream.items():
        monkeypatch.setattr(worker, name, mock)
    with pytest.raises(SystemExit) as caught:
        worker.main()
    assert caught.value.code == 1
    post_global.assert_not_called()
    local.assert_not_called()
    for mock in downstream.values():
        mock.assert_not_called()
    logger.info("步骤2结束：核对真实 worker 异常边界")
