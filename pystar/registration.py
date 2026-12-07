# pystar/registration.py

import logging
import os
import sys
import warnings
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from scipy.ndimage import shift as scipy_shift
from skimage.filters import gaussian
from skimage.registration import optical_flow_tvl1, phase_cross_correlation
from skimage.transform import resize

from ._registration_performance import (
    RegistrationPerformanceRecorder,
    array_diagnostics_descriptor,
    array_shape_diagnostics_descriptor,
    build_registration_provider_summary,
    diagnostics_timer_start,
    elapsed_ms_since,
    memory_delta_diagnostics,
    sample_process_memory,
)
from ._registration_tile_executor import (
    ExecutorCallable,
    MatlabLocalTileResult,
    build_matlab_local_tile_execution_plan,
    normalize_matlab_local_tile_results,
    run_matlab_local_tile_process_parallel,
)
from .infrastructure import ExperimentConfig
from .io import (
    PROVENANCE_VERSION,
    ImageLoader,
    build_execution_envelope,
    build_release_contract,
    get_fov_output_structure,
    load_transform_manifest,
    persist_flow_3d_sidecar,
    save_transform_manifest,
)
from .matlab_engine_bootstrap import MatlabSharedSessionOwner
from .matlab_registration import MATLABGlobalRegistrationBackend
from .tiling import (
    TileLayout,
    TileSpec,
    build_matlab_subtile_layout,
    build_yx_tile_layout,
    extract_tile,
    extract_tile_write_window,
    resolve_grid_shape_yx,
    stitch_tiles,
)
from .visualization import save_registration_qc

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(slots=True)
class _LocalRegistrationContext:
    fov_id: int
    round_id: int
    ref_round: int
    ref_scope_3d: FloatArray
    ref_mip_clean: FloatArray
    mov_scope_3d: FloatArray
    mov_mip_clean: FloatArray
    mov_mip_shifted: FloatArray
    shift_2d: FloatArray
    global_shift_3d: FloatArray
    corr_after_global: float
    scope_descriptor: dict[str, Any]
    backend_metadata: dict[str, Any] | None
    reject_if_worse: bool
    mask: BoolArray
    local_provider: str
    local_method: str
    local_handler_name: str | None


@dataclass(slots=True)
class _LocalRegistrationOutcome:
    flow_2d: FloatArray | None
    flow_3d: FloatArray | None
    final_corr: float
    final_img_qc: FloatArray
    backend_metadata: dict[str, Any] | None


@dataclass(slots=True)
class _NativeDemonsProfile:
    enabled: bool
    phase_timings_ms: dict[str, float]
    memory_telemetry: list[dict[str, Any]]

    def record_phase(
        self,
        phase_id: str,
        elapsed_wall_ms: float,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        **details: Any,
    ) -> None:
        self.phase_timings_ms[phase_id] = round(float(elapsed_wall_ms), 3)
        self.memory_telemetry.append(
            memory_delta_diagnostics(
                phase_id,
                before,
                after,
                details={
                    key: value for key, value in details.items() if value is not None
                },
            )
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_name": "pystar_pre_peak_native_provider_profile",
            "schema_version": 1,
            "enabled": bool(self.enabled),
            "negative_evidence": {
                "stage46": {
                    "summary": "direct-to-sidecar/tiled-flow preserved outputs but regressed wall time and did not reduce peak RSS enough",
                    "wall_time_seconds": 13931,
                    "baseline_stage45_wall_time_seconds": 3888,
                },
                "stage47": {
                    "summary": "lifecycle-shortening preserved outputs but failed peak RSS and wall-time gates",
                    "max_rss_kb": 30753044,
                    "baseline_stage45_max_rss_kb": 28956484,
                    "wall_time_seconds": 3943,
                    "baseline_stage45_wall_time_seconds": 3888,
                },
            },
            "hypothesis": "pre-peak full-volume native provider ownership overlap dominates peak RSS before sidecar spill or manifest cleanup",
            "phase_timings_ms": dict(self.phase_timings_ms),
            "memory_telemetry": [dict(record) for record in self.memory_telemetry],
        }


@dataclass(frozen=True, slots=True)
class _BoundedWarpMIPResult:
    mip: FloatArray
    diagnostics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _RoundRegistrationStrategy:
    global_provider: str
    local_provider: str
    local_method: str
    enable_local: bool
    local_skip_if_global_corr_below: float
    global_handler_name: str
    local_handler_name: str | None
    local_default_mode: str | None


_GLOBAL_REGISTRATION_HANDLER_NAMES: dict[str, str] = {
    "native": "_run_global_registration_native",
    "matlab": "_run_global_registration_matlab",
}


_LOCAL_REGISTRATION_HANDLER_NAMES: dict[tuple[str, str], str] = {
    ("native", "demons_3d"): "_run_local_native_demons_3d",
    ("native", "optical_flow"): "_run_local_native_optical_flow",
    ("native", "bspline"): "_run_local_native_bspline",
    ("matlab", "demons_3d"): "_run_local_matlab_demons_3d",
}


_LOCAL_PROVIDER_DEFAULT_MODES: dict[str, str] = {
    "native": "native_local_registration",
    "matlab": "experimental_local_kernel_swap",
}


_FINAL_QC_WARP_Z_SLAB_DEPTH = 4


def _mean_abs_displacement_bounded(
    flow_3d: FloatArray,
    *,
    z_slab_depth: int = _FINAL_QC_WARP_Z_SLAB_DEPTH,
) -> float:
    flow = np.asarray(flow_3d)
    if flow.ndim != 4 or flow.shape[0] != 3:
        return float(np.abs(flow).mean())
    if flow.size == 0:
        return float("nan")
    if isinstance(z_slab_depth, bool) or not isinstance(
        z_slab_depth, (int, np.integer)
    ):
        raise ValueError(
            f"mean displacement z_slab_depth must be a positive integer, got {z_slab_depth!r}"
        )
    slab_depth = int(z_slab_depth)
    if slab_depth <= 0:
        raise ValueError(
            f"mean displacement z_slab_depth must be positive, got {slab_depth}"
        )

    total = 0.0
    z_dim = int(flow.shape[1])
    for z_start in range(0, z_dim, slab_depth):
        z_stop = min(z_start + slab_depth, z_dim)
        total += float(np.abs(flow[:, z_start:z_stop, :, :]).sum(dtype=np.float64))
    return total / float(flow.size)


def _materialize_sitk_displacement_field_zyx(
    displacement_field_sitk: sitk.Image,
) -> FloatArray:
    """Materialize a SimpleITK 3D displacement field as ``(dz, dy, dx)`` while preserving dtype."""

    field_view = sitk.GetArrayViewFromImage(displacement_field_sitk)
    if field_view.ndim != 4 or field_view.shape[-1] != 3:
        raise ValueError(
            "SimpleITK displacement field must have shape (Z, Y, X, 3), "
            f"got {field_view.shape}"
        )

    flow_3d = np.empty((3, *field_view.shape[:3]), dtype=field_view.dtype)
    flow_3d[0] = field_view[..., 2]
    flow_3d[1] = field_view[..., 1]
    flow_3d[2] = field_view[..., 0]
    return cast(FloatArray, flow_3d)


def _ensure_supported_matlab_local_method(local_method: str) -> None:
    if local_method != "demons_3d":
        raise ValueError(
            "registration.local.provider='matlab' currently supports only local_method='demons_3d'; "
            f"refusing to skip local registration silently for local_method={local_method!r}"
        )


# ==============================================================================
# SECTION A: Data Extraction Layer
# ==============================================================================


def compute_overlap_roi(shape: tuple[int, int], shift_2d: FloatArray) -> BoolArray:
    """
    [Helper] 计算全局移动后的有效重叠区域掩码。
    shift_2d = [dy, dx]
    """
    h, w = shape
    dy, dx = int(shift_2d[0]), int(shift_2d[1])

    mask = np.ones((h, w), dtype=bool)

    # 如果向下移 (dy > 0)，顶部是无效的
    if dy > 0:
        mask[:dy, :] = False
    # 如果向上移 (dy < 0)，底部是无效的
    elif dy < 0:
        mask[dy:, :] = False

    # 如果向右移 (dx > 0)，左边是无效的
    if dx > 0:
        mask[:, :dx] = False
    # 如果向左移 (dx < 0)，右边是无效的
    elif dx < 0:
        mask[:, dx:] = False

    return mask


# ==============================================================================
# SECTION B: Global Registration (3D FFT-based)
# ==============================================================================


def compute_global_shift_3d(
    ref_3d_clean: FloatArray,
    mov_3d_clean: FloatArray,
    downsample_factor: int = 1,
) -> tuple[FloatArray, float]:
    """
    [Core] 计算 3D 全局刚性位移。

    KEY IMPROVEMENT:
    输入必须已经是 Clean Image
    我们在计算位移时使用经过去背景的图像，
    但这个去背景只用于计算位移 (calc)和寻点（spot finding），不修改原始数据。

    Parameters
    ----------
    ref_3d_clean : np.ndarray
        经过预处理的参考图像 (Z, Y, X)
    mov_3d_clean : np.ndarray
        经过预处理的移动图像 (Z, Y, X)
    downsample_factor : int
        加速倍数

    Returns
    -------
    shift : np.ndarray
        [dz, dy, dx]
    correlation : float
        Correlation score
    """
    if ref_3d_clean.ndim != 3 or mov_3d_clean.ndim != 3:
        raise ValueError(
            f"Expected 3D images, got {ref_3d_clean.ndim}D and {mov_3d_clean.ndim}D"
        )

    # 1. 下采样加速 (Downsample FIRST to save time on preprocessing)
    if downsample_factor > 1:
        # 注意: 步长是 [1, factor, factor] 还是 [factor, factor, factor]?
        # 考虑到 Z 轴层数通常很少 (30层)，Z轴最好不要降采样，否则没法对齐了。
        # 策略：Z轴保持原样，XY轴降采样。
        slice_s = slice(None, None, downsample_factor)
        # Z轴全取 (::1)，XY下采样
        ref_s = ref_3d_clean[:, slice_s, slice_s]
        mov_s = mov_3d_clean[:, slice_s, slice_s]

    else:
        ref_s, mov_s = ref_3d_clean, mov_3d_clean

    # 3. FFT 相位相关
    # 注意: normalization=None 因为我们已经手动归一化了
    shift_s, error, _ = phase_cross_correlation(
        ref_s, mov_s, upsample_factor=10, normalization=cast(Any, None)
    )

    # 4. 恢复真实尺度
    # shift_s 是 [dz, dy, dx]
    # Z 轴没缩放，XY 轴缩放了
    real_shift = np.array(shift_s)
    if downsample_factor > 1:
        real_shift[1] *= downsample_factor  # dy
        real_shift[2] *= downsample_factor  # dx

    # 计算相关性得分 (CC)
    # 这是一个反向指标，error越小越好，但在 skimage 里它不是直接的 Pearson Correlation。
    # 为了拿到真正的 Pearson Corr，我们需要手动算一下 (用对齐后的图)

    # 这里我们做一个快速验证
    correlation = 1.0 - error  # 粗略估计

    return real_shift.astype(np.float32), float(correlation)


def apply_rigid_shift_3d(img_3d: FloatArray, shift_3d: FloatArray) -> FloatArray:
    """
    [Transform] 应用 3D 刚性位移。

    Parameters
    ----------
    img_3d : np.ndarray
        (Z, Y, X)
    shift_3d : np.ndarray
        [dz, dy, dx]

    Returns
    -------
    shifted : np.ndarray
        (Z, Y, X)
    """
    return np.asarray(
        scipy_shift(img_3d, shift_3d, order=1, mode="constant", cval=0.0),
        dtype=np.float32,
    )


# ==============================================================================
# SECTION C: Local Registration (2D Optical Flow with Quality Masking)
# ==============================================================================


def create_quality_mask(
    img_2d: FloatArray,
    valid_roi_mask: BoolArray | None = None,
    edge_margin: int = 50,
    threshold: float = 1e-5,
) -> BoolArray:
    """
    [Helper] 基于 Clean MIP 创建掩码。
    """
    h, w = img_2d.shape

    # 1. 核心逻辑：有信号的地方
    mask = img_2d > threshold

    # 2. 如果有通过全局位移计算出的有效ROI，取交集
    if valid_roi_mask is not None:
        mask = mask & valid_roi_mask

    # 3. 排除边缘 (防止光流在边界处发疯)
    if edge_margin > 0:
        mask[:edge_margin, :] = False
        mask[-edge_margin:, :] = False
        mask[:, :edge_margin] = False
        mask[:, -edge_margin:] = False

    return mask


def compute_optical_flow_masked(
    ref_2d: FloatArray, mov_2d: FloatArray, mask: BoolArray | None, config_obj: Any
) -> FloatArray | None:
    """
    [Core] 计算带掩码的 2D 光流。
    使用降采样策略强制算法只关注宏观形变，忽略稀疏斑点的微小错位。

    Parameters
    ----------
    ref_2d : np.ndarray
        参考图像 (Y, X)
    mov_2d : np.ndarray
        移动图像 (Y, X)，已经过全局位移校正
    mask : np.ndarray (bool), optional
        高质量区域掩码
    config_obj : object
        光流参数配置对象

    Returns
    -------
    flow : np.ndarray or None
        Shape (2, Y, X)，[dy, dx] 或失败返回 None
    """
    if ref_2d.ndim != 2 or mov_2d.ndim != 2:
        raise ValueError("Optical flow requires 2D images")

    # ---  Downsampling (The Magic Trick) ---
    # 不要在大图上算！把图缩小。
    # 默认缩放到 0.25 (即 1/4 尺寸)，相当于金字塔的某一层。
    # 这比单纯的 blur 更有效，因为它物理上消除了高频噪声。
    scale_factor = float(getattr(config_obj, "coarse_scale", 0.25))

    h, w = ref_2d.shape

    # 简单的尺寸保护，防止缩得太小
    if h * scale_factor < 128 or w * scale_factor < 128:
        scale_factor = 1.0  # 图像太小就不缩了

    small_shape = (int(h * scale_factor), int(w * scale_factor))

    # 应用 Mask (如果有)
    if mask is not None:
        ref_2d *= mask
        mov_2d *= mask

    # 显式缩放 + 模糊 (双重保险)
    # resize 本身带有抗锯齿(anti_aliasing=True)，这就相当于一次低通滤波
    ref_small = resize(ref_2d, small_shape, anti_aliasing=True)
    mov_small = resize(mov_2d, small_shape, anti_aliasing=True)

    # 在小图上再加一点模糊，确保平滑
    blur_sigma = getattr(config_obj, "blur_sigma", 1.0)  # 在小图上，sigma=1已经很大了
    ref_small = gaussian(ref_small, sigma=blur_sigma)
    mov_small = gaussian(mov_small, sigma=blur_sigma)

    try:
        # ---  Compute Flow on Small Image ---
        flow_small = optical_flow_tvl1(
            ref_small,
            mov_small,
            attachment=cast(Any, getattr(config_obj, "attachment", 15.0)),  # 强力贴合
            tightness=getattr(config_obj, "tightness", 0.2),  # 允许形变
            num_warp=getattr(config_obj, "num_warp", 5),
            num_iter=getattr(config_obj, "num_iter", 20),
            tol=getattr(config_obj, "tol", 0.0001),
            prefilter=False,  # 我们已经手动 blur 了，这里关掉
        )

        # ---  Upscale Flow (Restore) ---
        # flow shape is (2, small_h, small_w)
        # 我们必须把它放大回 (2, h, w)

        flow_large = np.zeros((2, h, w), dtype=np.float32)

        # 关键数学细节：
        # 如果图像放大了 N 倍，位移量(像素数)也要放大 N 倍！
        correction_factor = float(1.0 / scale_factor)

        # Resize Y component
        flow_large[0] = (
            np.asarray(resize(flow_small[0], (h, w), order=1), dtype=np.float32)
            * correction_factor
        )
        # Resize X component
        flow_large[1] = (
            np.asarray(resize(flow_small[1], (h, w), order=1), dtype=np.float32)
            * correction_factor
        )

        # ---  Final Polish ---
        # 放大插值可能会带来网格效应，最后做一次平滑
        flow_large[0] = gaussian(flow_large[0], sigma=3.0)
        flow_large[1] = gaussian(flow_large[1], sigma=3.0)

        return flow_large

    except Exception as e:
        warnings.warn(f"Optical flow crashed: {e}", stacklevel=2)
        return None


def register_local_bspline(
    ref_2d: FloatArray, mov_2d: FloatArray, mask: BoolArray | None, config_obj: Any
) -> FloatArray | None:
    """
    [Core] 使用 SimpleITK B-Spline 进行局部非刚性配准。

    Returns
    -------
    flow : np.ndarray (2, H, W) -> [dy, dx]
    """
    h, w = ref_2d.shape

    # 1. 类型转换 (SimpleITK 需要 float32)
    # SimpleITK 的图像坐标是 (X, Y)，而 Numpy 是 (Y, X)。
    # 我们直接 GetImageFromArray，它会把 Numpy 的 (Y, X) 变成 SimpleITK 的 Size(X, Y)
    fixed_sitk = sitk.GetImageFromArray(ref_2d.astype(np.float32))
    moving_sitk = sitk.GetImageFromArray(mov_2d.astype(np.float32))

    # 显式声明我们不在乎物理尺寸，只在乎像素
    # 但必须要一致。
    fixed_sitk.SetSpacing([1.0, 1.0])
    moving_sitk.SetSpacing([1.0, 1.0])

    # 2. 处理 Mask
    # SimpleITK metric mask 需要是 uint8，且 1=valid, 0=invalid
    if mask is not None:
        mask_sitk = sitk.GetImageFromArray(mask.astype(np.uint8))
    else:
        mask_sitk = None

    # 3. 初始化 B-Spline
    # grid_spacing: 网格间距。越大越平滑(rigid)，越小越柔软(flexible)。
    # 默认 50 像素（约 5um），适合捕捉组织大尺度形变，忽略单个 RNA 点的抖动。
    grid_spacing = getattr(config_obj, "grid_spacing", 50)

    # 防止 grid 太密导致过拟合或崩溃
    transform_domain_mesh_size = [int(w / grid_spacing), int(h / grid_spacing)]

    # 确保至少有 3x3 个网格，否则没法弯曲
    transform_domain_mesh_size = [max(3, x) for x in transform_domain_mesh_size]

    try:
        initial_tx = sitk.BSplineTransformInitializer(
            fixed_sitk, transform_domain_mesh_size
        )

        # 4. 设置配准方法
        R = sitk.ImageRegistrationMethod()

        # 使用相关性作为指标 (Correlation) - 类似 MATLAB 的互相关
        # 注意：这里我们只计算 Mask 区域内的 Metric
        R.SetMetricAsCorrelation()
        if mask_sitk is not None:
            R.SetMetricFixedMask(mask_sitk)

        # 优化器 LBFGSB (有限内存拟牛顿法) - 适合高维优化
        R.SetOptimizerAsLBFGSB(
            gradientConvergenceTolerance=1e-5,
            numberOfIterations=getattr(config_obj, "num_iter", 50),
            maximumNumberOfCorrections=5,
            maximumNumberOfFunctionEvaluations=1000,
            costFunctionConvergenceFactor=1e7,
        )

        R.SetInitialTransform(initial_tx, inPlace=True)
        R.SetInterpolator(sitk.sitkLinear)

        # 多分辨率策略 (金字塔) - 自动处理降采样
        # [4, 2, 1] 意味着先在 1/4 尺寸跑，再 1/2，最后全尺寸微调
        R.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
        R.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
        R.SetSmoothingSigmasAreSpecifiedInPhysicalUnits(False)

        # 5. 执行
        # print("  [B-Spline] Starting SimpleITK optimization...")
        final_tx = R.Execute(fixed_sitk, moving_sitk)

        # print(f"  [B-Spline] Final Metric: {R.GetMetricValue():.4f}, "
        #       f"Stop Condition: {R.GetOptimizerStopConditionDescription()}")

        # 6. 生成位移场 (Displacement Field)
        # 我们需要把它转回 Numpy 的 [dy, dx] 格式以便应用
        displacement_filter = sitk.TransformToDisplacementFieldFilter()
        displacement_filter.SetReferenceImage(fixed_sitk)
        displacement_field = displacement_filter.Execute(final_tx)

        # sitk field 是 (X, Y, 2) 的矢量图
        # 转回 Numpy 变成 (Y, X, 2)
        field_np = sitk.GetArrayFromImage(displacement_field)

        # SimpleITK 的 vector component 0 是 X (dx), 1 是 Y (dy)
        dx = field_np[..., 0]
        dy = field_np[..., 1]

        # 我们的格式是 (2, Y, X) -> [dy, dx]
        flow = np.stack([dy, dx], axis=0)

        return flow

    except Exception as e:
        warnings.warn(f"SimpleITK B-Spline failed: {e}", stacklevel=2)
        return None


def register_local_demons_3d(
    ref_3d: FloatArray,
    mov_3d: FloatArray,
    config_obj: Any,
    *,
    profile_sink: list[dict[str, Any]] | None = None,
) -> FloatArray | None:
    """
    3D Demons 非刚性配准

    Returns
    -------
    displacement_field : np.ndarray (3, Z, Y, X) -> [dz, dy, dx]
    """

    pyramid_levels = _validate_native_demons_pyramid_levels(config_obj)
    profile = _new_native_demons_profile(config_obj)

    # 1. 转换为 SimpleITK 格式
    conversion_started = diagnostics_timer_start()
    conversion_memory_before = sample_process_memory() if profile is not None else None
    fixed_sitk = sitk.GetImageFromArray(ref_3d.astype(np.float32))
    moving_sitk = sitk.GetImageFromArray(mov_3d.astype(np.float32))
    conversion_memory_after = (
        sample_process_memory() if conversion_memory_before is not None else None
    )
    if (
        profile is not None
        and conversion_memory_before is not None
        and conversion_memory_after is not None
    ):
        profile.record_phase(
            "simpleitk_input_conversion",
            elapsed_ms_since(conversion_started),
            conversion_memory_before,
            conversion_memory_after,
            **_native_demons_array_details(ref_3d, mov_3d),
        )

    # 2. 设置物理空间（保持一致）
    fixed_sitk.SetSpacing([1.0, 1.0, 1.0])
    moving_sitk.SetSpacing([1.0, 1.0, 1.0])

    # 3. 初始化 Demons 配准
    demons = sitk.DemonsRegistrationFilter()

    # 参数对应 MATLAB 的设置
    demons.SetNumberOfIterations(getattr(config_obj, "num_iter", 50))
    demons.SetStandardDeviations(getattr(config_obj, "smoothing_sigma", 1.0))

    pyramid_status = (
        "pyramid_levels=1 (single native level; no SimpleITK pyramid)"
        if pyramid_levels == 1
        else "pyramid_levels unset (native SimpleITK DemonsRegistrationFilter has no pyramid)"
    )

    try:
        # 4. 执行配准。Do not configure ImageRegistrationMethod pyramid here:
        # those settings do not affect this direct DemonsRegistrationFilter.Execute call.
        print(f"  [Demons 3D] Starting registration ({pyramid_status})...")
        execute_started = diagnostics_timer_start()
        execute_memory_before = sample_process_memory() if profile is not None else None
        displacement_field_sitk = demons.Execute(fixed_sitk, moving_sitk)
        execute_memory_after = (
            sample_process_memory() if execute_memory_before is not None else None
        )
        if (
            profile is not None
            and execute_memory_before is not None
            and execute_memory_after is not None
        ):
            profile.record_phase(
                "simpleitk_demons_execute",
                elapsed_ms_since(execute_started),
                execute_memory_before,
                execute_memory_after,
                pyramid_status=pyramid_status,
                iterations=int(getattr(config_obj, "num_iter", 50)),
                smoothing_sigma=float(getattr(config_obj, "smoothing_sigma", 1.0)),
            )
        # 6. 转换为 numpy 格式
        # SimpleITK 返回的是 (Z, Y, X, 3) 的向量场；PyStar 保存为 (3, Z, Y, X) [dz, dy, dx]
        materialize_started = diagnostics_timer_start()
        materialize_memory_before = (
            sample_process_memory() if profile is not None else None
        )
        flow_3d = _materialize_sitk_displacement_field_zyx(displacement_field_sitk)
        materialize_memory_after = (
            sample_process_memory() if materialize_memory_before is not None else None
        )
        if (
            profile is not None
            and materialize_memory_before is not None
            and materialize_memory_after is not None
        ):
            profile.record_phase(
                "sitk_displacement_field_to_numpy_flow_3d",
                elapsed_ms_since(materialize_started),
                materialize_memory_before,
                materialize_memory_after,
                flow_3d=array_diagnostics_descriptor(
                    flow_3d, role="materialized_numpy_flow_3d"
                ),
            )
        if profile is not None and profile_sink is not None:
            profile_sink.append(profile.as_dict())

        mean_abs_displacement = _mean_abs_displacement_bounded(flow_3d)
        print(
            f"  [Demons 3D] Finished. Mean displacement: {mean_abs_displacement:.2f} px"
        )
        return flow_3d

    except Exception as e:
        warnings.warn(f"Demons 3D registration failed: {e}", stacklevel=2)
        return None


def _validate_native_demons_pyramid_levels(config_obj: Any) -> int | None:
    """Validate native SimpleITK demons pyramid semantics.

    PyStar's native 3D demons implementation calls ``DemonsRegistrationFilter``
    directly.  SimpleITK ``ImageRegistrationMethod`` multi-resolution settings
    are not consumed by that direct filter call, so accepting a multi-level
    native ``pyramid_levels`` value would be a placebo knob.  MATLAB provider
    plan construction remains separate and still forwards ``pyramid_levels``.
    """

    raw_levels = getattr(config_obj, "pyramid_levels", None)
    if raw_levels is None:
        return None
    if isinstance(raw_levels, bool):
        raise ValueError(
            "registration.local.params.demons_3d.pyramid_levels must be a positive integer "
            "when provided; booleans are not valid pyramid levels"
        )
    if not isinstance(raw_levels, (int, np.integer)):
        raise ValueError(
            "registration.local.params.demons_3d.pyramid_levels must be a positive integer "
            f"when provided, got {raw_levels!r}"
        )
    levels = int(raw_levels)
    if levels <= 0:
        raise ValueError(
            "registration.local.params.demons_3d.pyramid_levels must be positive when provided"
        )
    if levels > 1:
        raise ValueError(
            "registration.local.params.demons_3d.pyramid_levels is not supported for native "
            "demons_3d when greater than 1: PyStar's native path calls SimpleITK "
            "DemonsRegistrationFilter.Execute(...) directly, and ImageRegistrationMethod "
            "pyramid settings do not affect that filter. Set pyramid_levels to None/1 "
            "for native demons_3d, or use registration.local.provider='matlab' for "
            "MATLAB PyramidLevels semantics."
        )
    return levels


def _truthy_runtime_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _pre_peak_native_provider_profile_enabled(config_obj: Any) -> bool:
    config_flag = any(
        _truthy_runtime_flag(getattr(config_obj, attr, False))
        for attr in (
            "profile_pre_peak_native_provider",
            "pre_peak_native_provider_profile",
            "enable_pre_peak_native_provider_profiling",
        )
    )
    env_flag = os.environ.get(
        "PYSTAR_PRE_PEAK_NATIVE_PROVIDER_PROFILE", ""
    ).strip().lower() in {"1", "true", "yes", "on"}
    return bool(config_flag or env_flag)


def _native_demons_array_details(
    ref_3d: FloatArray, mov_3d: FloatArray
) -> dict[str, Any]:
    return {
        "reference_volume": array_diagnostics_descriptor(
            ref_3d, role="native_demons_reference_input"
        ),
        "moving_shifted_volume": array_diagnostics_descriptor(
            mov_3d, role="native_demons_moving_shifted_input"
        ),
    }


def _new_native_demons_profile(config_obj: Any) -> _NativeDemonsProfile | None:
    if not _pre_peak_native_provider_profile_enabled(config_obj):
        return None
    return _NativeDemonsProfile(enabled=True, phase_timings_ms={}, memory_telemetry=[])


def apply_warp_field_2d(img_2d: FloatArray, flow: FloatArray) -> FloatArray:
    """
    [Transform] 应用 2D 变形。

    Parameters
    ----------
    img_2d : np.ndarray
        (Y, X)
    flow : np.ndarray
        (2, Y, X)

    Returns
    -------
    warped : np.ndarray
        (Y, X)
    """
    if img_2d.ndim != 2:
        raise ValueError("Warp requires 2D image")

    nr, nc = img_2d.shape
    row_coords, col_coords = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")

    # Inverse mapping
    new_row = row_coords + flow[0]
    new_col = col_coords + flow[1]

    warped = map_coordinates(
        img_2d,
        np.array([new_row, new_col]),
        order=1,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    return warped.astype(img_2d.dtype)


def composite_transform_2d(
    img_2d: FloatArray, shift_2d: FloatArray, flow: FloatArray | None
) -> FloatArray:
    """
    [Helper] 一键应用 2D 位移场。

    Parameters
    ----------
    img_2d : np.ndarray
        (Y, X)
    shift_2d : np.ndarray
        [dy, dx]
    flow : np.ndarray, optional
        (2, Y, X)

    Returns
    -------
    transformed : np.ndarray
        (Y, X)
    """
    # Step 1: 刚性平移
    shifted = np.asarray(
        scipy_shift(img_2d, shift_2d, order=1, mode="constant", cval=0.0),
        dtype=np.float32,
    )

    # Step 2: 光流变形
    if flow is not None:
        return apply_warp_field_2d(shifted, flow)

    return shifted.astype(np.float32)


def apply_warp_field_3d(img_3d: FloatArray, flow_3d: FloatArray) -> FloatArray:
    """
    应用 3D 变形场

    Parameters
    ----------
    img_3d : np.ndarray (Z, Y, X)
    flow_3d : np.ndarray (3, Z, Y, X) -> [dz, dy, dx]

    Returns
    -------
    warped : np.ndarray (Z, Y, X)
    """
    nz, ny, nx = img_3d.shape

    z_coords, y_coords, x_coords = np.meshgrid(
        np.arange(nz, dtype=np.float32),
        np.arange(ny, dtype=np.float32),
        np.arange(nx, dtype=np.float32),
        indexing="ij",
    )

    # 应用位移（逆向映射）
    new_z = z_coords + flow_3d[0]
    new_y = y_coords + flow_3d[1]
    new_x = x_coords + flow_3d[2]

    # 插值
    warped = map_coordinates(
        img_3d,
        np.array([new_z, new_y, new_x], dtype=np.float32),
        order=1,
        mode="constant",
        cval=0,
        prefilter=False,
    )

    return warped.astype(img_3d.dtype)


def _compute_warped_mip_3d_bounded(
    img_3d: FloatArray,
    flow_3d: FloatArray,
    *,
    z_slab_depth: int = _FINAL_QC_WARP_Z_SLAB_DEPTH,
) -> _BoundedWarpMIPResult:
    """Compute ``apply_warp_field_3d(...).max(axis=0)`` with bounded slabs."""

    image = np.asarray(img_3d)
    flow = np.asarray(flow_3d)
    if image.ndim != 3:
        raise ValueError(
            f"final QC bounded warp MIP expected 3D image (Z, Y, X), got shape {image.shape}"
        )
    if flow.ndim != 4:
        raise ValueError(
            f"final QC bounded warp MIP expected flow_3d shape (3, Z, Y, X), got {flow.shape}"
        )
    if flow.shape[0] != 3:
        raise ValueError(
            "final QC bounded warp MIP expected flow_3d first dimension to contain "
            f"(dz, dy, dx), got shape {flow.shape}"
        )
    if tuple(int(value) for value in flow.shape[1:]) != tuple(
        int(value) for value in image.shape
    ):
        raise ValueError(
            "final QC bounded warp MIP flow_3d/image shape mismatch: "
            f"flow_3d spatial shape {flow.shape[1:]}, image shape {image.shape}"
        )
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError(
            f"final QC bounded warp MIP image dtype must be numeric, got {image.dtype}"
        )
    if not np.issubdtype(flow.dtype, np.number):
        raise ValueError(
            f"final QC bounded warp MIP flow_3d dtype must be numeric, got {flow.dtype}"
        )
    if isinstance(z_slab_depth, bool) or not isinstance(
        z_slab_depth, (int, np.integer)
    ):
        raise ValueError(
            f"final QC bounded warp MIP z_slab_depth must be a positive integer, got {z_slab_depth!r}"
        )
    slab_depth = int(z_slab_depth)
    if slab_depth <= 0:
        raise ValueError(
            f"final QC bounded warp MIP z_slab_depth must be positive, got {slab_depth}"
        )

    z_dim, y_dim, x_dim = (int(value) for value in image.shape)
    if z_dim <= 0 or y_dim <= 0 or x_dim <= 0:
        raise ValueError(
            f"final QC bounded warp MIP image dimensions must be positive, got {image.shape}"
        )

    output_mip: FloatArray | None = None
    slab_count = 0
    max_slab_depth = min(slab_depth, z_dim)
    for z_start in range(0, z_dim, slab_depth):
        z_stop = min(z_start + slab_depth, z_dim)
        z_coords, y_coords, x_coords = np.meshgrid(
            np.arange(z_start, z_stop, dtype=np.float32),
            np.arange(y_dim, dtype=np.float32),
            np.arange(x_dim, dtype=np.float32),
            indexing="ij",
        )
        coordinates = np.array(
            [
                z_coords + flow[0, z_start:z_stop, :, :],
                y_coords + flow[1, z_start:z_stop, :, :],
                x_coords + flow[2, z_start:z_stop, :, :],
            ],
            dtype=np.float32,
        )
        warped_slab = map_coordinates(
            image,
            coordinates,
            order=1,
            mode="constant",
            cval=0,
            prefilter=False,
        )
        slab_mip = np.asarray(warped_slab, dtype=image.dtype).max(axis=0)
        if output_mip is None:
            output_mip = np.array(slab_mip, dtype=image.dtype, copy=True)
        else:
            np.maximum(output_mip, slab_mip, out=output_mip)
        slab_count += 1

    if output_mip is None:
        raise ValueError("final QC bounded warp MIP did not process any z slabs")
    diagnostics: dict[str, Any] = {
        "helper_mode": "bounded_z_slab_mip",
        "z_slab_depth": slab_depth,
        "slab_count": int(slab_count),
        "max_slab_shape_zyx": [int(max_slab_depth), int(y_dim), int(x_dim)],
        "image": array_diagnostics_descriptor(image, role="final_qc_moving_shifted_3d"),
        "flow_3d": array_diagnostics_descriptor(flow, role="final_qc_flow_3d"),
        "output_mip": array_diagnostics_descriptor(
            output_mip, role="final_qc_warped_mip"
        ),
        "coordinate_working_set": array_shape_diagnostics_descriptor(
            (3, max_slab_depth, y_dim, x_dim),
            dtype=np.float32,
            role="final_qc_coordinate_slab",
        ),
        "avoided_full_warp_volume": array_shape_diagnostics_descriptor(
            image.shape,
            dtype=image.dtype,
            role="avoided_full_warp_volume",
        ),
    }
    return _BoundedWarpMIPResult(
        mip=cast(FloatArray, output_mip), diagnostics=diagnostics
    )


# ==============================================================================
# SECTION D: Quality Metrics
# ==============================================================================


def simple_correlation(img1: FloatArray, img2: FloatArray) -> float:
    """
    计算两张图像的皮尔逊相关系数（中心裁剪加速）。

    Parameters
    ----------
    img1, img2 : np.ndarray
        必须是 2D 图像

    Returns
    -------
    corr : float
    """
    if img1.ndim == 3:
        img1 = img1.max(axis=0)
    if img2.ndim == 3:
        img2 = img2.max(axis=0)

    h, w = img1.shape

    # 只算中心区域加速
    if h > 1024:
        cy, cx = h // 2, w // 2
        crop = 512
        i1 = img1[cy - crop : cy + crop, cx - crop : cx + crop].flatten()
        i2 = img2[cy - crop : cy + crop, cx - crop : cx + crop].flatten()
    else:
        i1, i2 = img1.flatten(), img2.flatten()

    return np.corrcoef(i1, i2)[0, 1]


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_available_memory_bytes() -> int | None:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None
    return page_size * available_pages


def _resolve_demons_tiling_layout(
    volume_shape_zyx: tuple[int, int, int], config_obj: Any
) -> TileLayout | None:
    if not bool(config_obj.use_tiling):
        return None

    grid_shape_yx, grid_source = resolve_grid_shape_yx(
        volume_shape_zyx,
        tile_size=int(config_obj.tile_size),
        sqrt_pieces=(
            None if config_obj.sqrt_pieces is None else int(config_obj.sqrt_pieces)
        ),
        tile_grid_shape_yx=config_obj.tile_grid_shape_yx,
    )
    if grid_shape_yx == (1, 1):
        raise ValueError(
            "registration.local.params.demons_3d.use_tiling=true requires at least a 2D multi-tile layout"
        )

    overlap_yx = None
    if config_obj.tile_overlap is not None:
        overlap_value = int(config_obj.tile_overlap)
        overlap_yx = (overlap_value, overlap_value)

    if config_obj.tiling_layout_policy == "matlab_subtile":
        return build_matlab_subtile_layout(
            volume_shape_zyx,
            sqrt_pieces=int(grid_shape_yx[0]),
            overlap_yx=overlap_yx,
            grid_source=grid_source,
        )

    overlap_value = 0 if overlap_yx is None else int(overlap_yx[0])
    return build_yx_tile_layout(
        volume_shape_zyx,
        grid_shape_yx=grid_shape_yx,
        overlap_yx=(overlap_value, overlap_value),
        grid_source=grid_source,
    )


def _build_tiling_summary(
    layout: TileLayout, tile_summaries: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "enabled": True,
        "grid_shape_yx": [int(layout.grid_shape_yx[0]), int(layout.grid_shape_yx[1])],
        "overlap_yx": [int(layout.overlap_yx[0]), int(layout.overlap_yx[1])],
        "grid_source": layout.grid_source,
        "tile_count": int(layout.tile_count),
        "tiles": tile_summaries,
    }


def _run_tiled_native_demons_registration(
    ref_volume_zyx: FloatArray,
    mov_volume_zyx: FloatArray,
    config_obj: Any,
    layout: TileLayout,
    *,
    round_id: int | None = None,
    diagnostics: RegistrationPerformanceRecorder | None = None,
) -> tuple[FloatArray | None, dict[str, Any]]:
    print(
        "     [Tiling] Native demons_3d on "
        f"{layout.tile_count} tiles ({layout.grid_shape_yx[0]}x{layout.grid_shape_yx[1]}, source={layout.grid_source})"
    )

    tile_outputs: list[tuple[TileSpec, FloatArray]] = []
    tile_summaries: list[dict[str, Any]] = []
    for tile in layout.tiles:
        tile_total_started = diagnostics_timer_start()
        tile_label = f"tile {tile.tile_index}/{layout.tile_count}"
        print(
            f"       [Tiling] {tile_label} | origin={tile.region_origin_zyx} shape={tile.region_shape_zyx}"
        )
        tile_extract_started = diagnostics_timer_start()
        ref_tile = np.asarray(extract_tile(ref_volume_zyx, tile), dtype=np.float32)
        mov_tile = np.asarray(extract_tile(mov_volume_zyx, tile), dtype=np.float32)
        tile_extract_ms = elapsed_ms_since(tile_extract_started)
        native_call_started = diagnostics_timer_start()
        flow_tile = register_local_demons_3d(ref_tile, mov_tile, config_obj)
        native_call_ms = elapsed_ms_since(native_call_started)
        if flow_tile is None:
            raise RuntimeError(
                "Tiled native demons_3d returned no flow for "
                f"{tile_label}; refusing to silently degrade local registration."
            )

        flow_validation_started = diagnostics_timer_start()
        flow_tile = np.asarray(flow_tile, dtype=np.float32)
        expected_shape = (3, *tile.region_shape_zyx)
        if flow_tile.shape != expected_shape:
            raise ValueError(
                "Native tiled demons_3d returned flow_3d with incompatible tile shape: "
                f"expected {expected_shape}, got {flow_tile.shape} for tile {tile.tile_index}"
            )
        mean_abs_displacement = _mean_abs_displacement_bounded(flow_tile)
        flow_validation_ms = elapsed_ms_since(flow_validation_started)

        tile_outputs.append((tile, flow_tile))
        tile_summaries.append(
            {
                **tile.as_dict(),
                "provider": "native",
                "status": "completed",
                "mean_abs_displacement": mean_abs_displacement,
            }
        )

        if diagnostics is not None and round_id is not None and int(round_id) >= 0:
            flow_descriptor = array_diagnostics_descriptor(
                flow_tile, role="native_tiled_flow_3d"
            )
            diagnostics.record_tiled_local_tile(
                int(round_id),
                tile_identity=tile.as_dict(),
                total_elapsed_wall_ms=elapsed_ms_since(tile_total_started),
                extraction_elapsed_wall_ms=tile_extract_ms,
                backend_call_elapsed_wall_ms=native_call_ms,
                flow_validation_elapsed_wall_ms=flow_validation_ms,
                normalized_result={
                    "provider": "native",
                    "method": "demons_3d",
                    "flow_3d_shape": [int(value) for value in flow_tile.shape],
                    "flow_3d_dtype": str(flow_tile.dtype),
                    "flow_3d_nbytes": int(flow_tile.nbytes),
                    "flow_3d_descriptor": flow_descriptor,
                    "mean_abs_displacement": mean_abs_displacement,
                },
            )

    stitch_started = diagnostics_timer_start()
    stitched = np.asarray(
        stitch_tiles(tile_outputs, full_shape_zyx=layout.full_volume_shape_zyx),
        dtype=np.float32,
    )
    stitch_ms = elapsed_ms_since(stitch_started)
    tiling_summary = _build_tiling_summary(layout, tile_summaries)
    if diagnostics is not None and round_id is not None and int(round_id) >= 0:
        diagnostics.record_tiled_local_summary(
            int(round_id),
            layout_summary=tiling_summary,
            stitch_elapsed_wall_ms=stitch_ms,
        )
    return stitched, tiling_summary


def _run_tiled_matlab_demons_registration(
    *,
    backend: MATLABGlobalRegistrationBackend,
    config: ExperimentConfig,
    ref_volume_zyx: FloatArray,
    mov_volume_zyx: FloatArray,
    fov_id: int,
    round_id: int,
    reference_round: int,
    scope_descriptor: dict[str, Any],
    layout: TileLayout,
    diagnostics: RegistrationPerformanceRecorder | None = None,
    executor: ExecutorCallable | None = None,
) -> tuple[FloatArray, dict[str, Any]]:
    parallel_config = config.pipeline.registration.matlab_local_parallel
    parallel_enabled = bool(parallel_config.enabled)
    worker_count = int(parallel_config.workers) if parallel_enabled else 1
    requested_mode = "process_parallel" if parallel_enabled else "serial"
    strict_equivalence_audit = bool(parallel_config.strict_equivalence_audit)

    print(
        "     [Tiling] MATLAB demons_3d on "
        f"{layout.tile_count} tiles ({layout.grid_shape_yx[0]}x{layout.grid_shape_yx[1]}, source={layout.grid_source}, "
        f"execution={requested_mode})"
    )

    if parallel_enabled and layout.tile_count < 2:
        raise ValueError(
            "registration.matlab_local_parallel.enabled=true requires a multi-tile MATLAB local layout"
        )

    if not parallel_enabled:
        tile_outputs: list[tuple[TileSpec, FloatArray]] = []
        tile_summaries: list[dict[str, Any]] = []
        for tile in layout.tiles:
            tile_total_started = diagnostics_timer_start()
            tile_label = f"tile {tile.tile_index}/{layout.tile_count}"
            print(
                f"       [Tiling] {tile_label} | origin={tile.region_origin_zyx} shape={tile.region_shape_zyx}"
            )
            tile_extract_started = diagnostics_timer_start()
            ref_tile = np.asarray(extract_tile(ref_volume_zyx, tile), dtype=np.float32)
            mov_tile = np.asarray(extract_tile(mov_volume_zyx, tile), dtype=np.float32)
            tile_extract_ms = elapsed_ms_since(tile_extract_started)
            backend_call_started = diagnostics_timer_start()
            local_result = backend.compute_local_flow(
                ref_tile,
                mov_tile,
                fov_id=fov_id,
                round_id=int(round_id),
                reference_round=int(reference_round),
                scope_descriptor=scope_descriptor,
                compute_tile=tile.as_dict(),
            )
            backend_call_ms = elapsed_ms_since(backend_call_started)
            validation_started = diagnostics_timer_start()
            flow_tile = np.asarray(local_result["flow_3d"], dtype=np.float32)
            if flow_tile.shape != (3, *tile.region_shape_zyx):
                raise ValueError(
                    "MATLAB tiled local registration returned flow_3d with incompatible tile shape: "
                    f"expected {(3, *tile.region_shape_zyx)}, got {flow_tile.shape} for tile {tile.tile_index}"
                )
            flow_validation_ms = elapsed_ms_since(validation_started)

            tile_outputs.append((tile, flow_tile))
            tile_backend_metadata = cast(
                dict[str, Any], local_result.get("backend_metadata", {})
            )
            tile_normalized = cast(
                dict[str, Any], tile_backend_metadata.get("normalized_result", {})
            )
            tile_summaries.append(
                {
                    **tile.as_dict(),
                    "provider": "matlab",
                    "status": "completed",
                    "mean_abs_displacement": float(
                        tile_normalized.get(
                            "mean_abs_displacement", float(np.abs(flow_tile).mean())
                        )
                    ),
                }
            )
            if diagnostics is not None:
                boundary = tile_backend_metadata.get("boundary_instrumentation")
                session_lifecycle = tile_backend_metadata.get("session_lifecycle")
                session_lifecycle_summary = tile_backend_metadata.get(
                    "session_lifecycle_summary"
                )
                matlab_metadata = tile_backend_metadata.get("matlab_metadata")
                diagnostics.record_tiled_local_tile(
                    round_id,
                    tile_identity=tile.as_dict(),
                    total_elapsed_wall_ms=elapsed_ms_since(tile_total_started),
                    extraction_elapsed_wall_ms=tile_extract_ms,
                    backend_call_elapsed_wall_ms=backend_call_ms,
                    flow_validation_elapsed_wall_ms=flow_validation_ms,
                    boundary_instrumentation=(
                        cast(Mapping[str, Any], boundary)
                        if isinstance(boundary, Mapping)
                        else None
                    ),
                    session_lifecycle=(
                        cast(Mapping[str, Any], session_lifecycle)
                        if isinstance(session_lifecycle, Mapping)
                        else None
                    ),
                    session_lifecycle_summary=(
                        cast(Mapping[str, Any], session_lifecycle_summary)
                        if isinstance(session_lifecycle_summary, Mapping)
                        else None
                    ),
                    normalized_result=tile_normalized,
                    matlab_metadata=(
                        cast(Mapping[str, Any], matlab_metadata)
                        if isinstance(matlab_metadata, Mapping)
                        else None
                    ),
                    worker_lifecycle=None,
                )

        stitch_started = diagnostics_timer_start()
        stitched = np.asarray(
            stitch_tiles(tile_outputs, full_shape_zyx=layout.full_volume_shape_zyx),
            dtype=np.float32,
        )
        stitch_ms = elapsed_ms_since(stitch_started)
        tiling_summary = _build_tiling_summary(layout, tile_summaries)
        if diagnostics is not None:
            diagnostics.record_tiled_local_summary(
                round_id,
                layout_summary=tiling_summary,
                stitch_elapsed_wall_ms=stitch_ms,
            )
        return stitched, tiling_summary

    extraction_started = diagnostics_timer_start()
    plan = build_matlab_local_tile_execution_plan(
        config=config,
        ref_volume_zyx=ref_volume_zyx,
        mov_volume_zyx=mov_volume_zyx,
        fov_id=int(fov_id),
        round_id=int(round_id),
        reference_round=int(reference_round),
        scope_descriptor=scope_descriptor,
        layout=layout,
        worker_count=worker_count,
        execution_mode=requested_mode,
        strict_equivalence_audit=strict_equivalence_audit,
    )
    total_extraction_ms = elapsed_ms_since(extraction_started)
    extraction_by_tile = round(total_extraction_ms / max(1, len(plan.jobs)), 3)
    for job in plan.jobs:
        tile_label = f"tile {job.tile_index}/{layout.tile_count}"
        print(
            f"       [Tiling] {tile_label} | origin={job.tile.region_origin_zyx} shape={job.tile.region_shape_zyx}"
        )

    raw_results: Sequence[MatlabLocalTileResult] = (
        executor or run_matlab_local_tile_process_parallel
    )(plan)

    ordered_results, execution_report = normalize_matlab_local_tile_results(
        raw_results,
        layout=layout,
        requested_mode=requested_mode,
        effective_mode=requested_mode,
        worker_count=worker_count,
        strict_equivalence_audit=strict_equivalence_audit,
    )
    tile_outputs: list[tuple[TileSpec, FloatArray]] = []
    tile_summaries: list[dict[str, Any]] = []
    for result in ordered_results:
        if result.flow_tile is None:
            raise RuntimeError(
                f"MATLAB local tile executor produced no flow for tile {result.tile_index}"
            )
        flow_tile = np.asarray(result.flow_tile, dtype=np.float32)
        if strict_equivalence_audit:
            ref_audit = result.extracted_ref_tile
            mov_audit = result.extracted_mov_tile
            if ref_audit is not None:
                expected_ref_tile = np.asarray(
                    extract_tile(ref_volume_zyx, result.tile), dtype=np.float32
                )
                if not np.array_equal(
                    expected_ref_tile, np.asarray(ref_audit, dtype=np.float32)
                ):
                    raise ValueError(
                        f"MATLAB local tile strict equivalence audit failed for reference tile {result.tile_index}"
                    )
            if mov_audit is not None:
                expected_mov_tile = np.asarray(
                    extract_tile(mov_volume_zyx, result.tile), dtype=np.float32
                )
                if not np.array_equal(
                    expected_mov_tile, np.asarray(mov_audit, dtype=np.float32)
                ):
                    raise ValueError(
                        f"MATLAB local tile strict equivalence audit failed for moving tile {result.tile_index}"
                    )
        tile_outputs.append((result.tile, flow_tile))
        tile_backend_metadata = dict(result.backend_metadata)
        tile_normalized = cast(
            dict[str, Any], tile_backend_metadata.get("normalized_result", {})
        )
        tile_summaries.append(
            {
                **result.tile.as_dict(),
                "provider": "matlab",
                "status": "completed",
                "mean_abs_displacement": float(
                    tile_normalized.get(
                        "mean_abs_displacement", float(np.abs(flow_tile).mean())
                    )
                ),
            }
        )
        if diagnostics is not None:
            boundary = tile_backend_metadata.get("boundary_instrumentation")
            session_lifecycle = tile_backend_metadata.get("session_lifecycle")
            session_lifecycle_summary = tile_backend_metadata.get(
                "session_lifecycle_summary"
            )
            matlab_metadata = tile_backend_metadata.get("matlab_metadata")
            diagnostics.record_tiled_local_tile(
                round_id,
                tile_identity=result.tile.as_dict(),
                total_elapsed_wall_ms=result.total_elapsed_wall_ms,
                extraction_elapsed_wall_ms=(
                    result.extraction_elapsed_wall_ms
                    if float(result.extraction_elapsed_wall_ms) > 0.0
                    else extraction_by_tile
                ),
                backend_call_elapsed_wall_ms=result.backend_call_elapsed_wall_ms,
                flow_validation_elapsed_wall_ms=result.flow_validation_elapsed_wall_ms,
                boundary_instrumentation=(
                    cast(Mapping[str, Any], boundary)
                    if isinstance(boundary, Mapping)
                    else None
                ),
                session_lifecycle=(
                    cast(Mapping[str, Any], session_lifecycle)
                    if isinstance(session_lifecycle, Mapping)
                    else None
                ),
                session_lifecycle_summary=(
                    cast(Mapping[str, Any], session_lifecycle_summary)
                    if isinstance(session_lifecycle_summary, Mapping)
                    else None
                ),
                normalized_result=tile_normalized,
                matlab_metadata=(
                    cast(Mapping[str, Any], matlab_metadata)
                    if isinstance(matlab_metadata, Mapping)
                    else None
                ),
                worker_lifecycle=(
                    cast(Mapping[str, Any], result.worker_lifecycle)
                    if isinstance(result.worker_lifecycle, Mapping)
                    else None
                ),
            )

    stitch_started = diagnostics_timer_start()
    stitched = np.asarray(
        stitch_tiles(tile_outputs, full_shape_zyx=layout.full_volume_shape_zyx),
        dtype=np.float32,
    )
    stitch_ms = elapsed_ms_since(stitch_started)
    tiling_summary = _build_tiling_summary(layout, tile_summaries)
    tiling_summary["execution"] = execution_report.to_dict()
    if diagnostics is not None:
        diagnostics.record_tiled_local_summary(
            round_id,
            layout_summary=tiling_summary,
            stitch_elapsed_wall_ms=stitch_ms,
            execution_report=execution_report.to_dict(),
        )
    return stitched, tiling_summary


def _build_scope_descriptor(
    ref_clean_3d: FloatArray, scope_mode: str
) -> dict[str, Any]:
    z_dim, y_dim, x_dim = (int(value) for value in ref_clean_3d.shape)
    full_volume_shape = [z_dim, y_dim, x_dim]

    if scope_mode == "full_fov":
        return {
            "coverage_mode": "full_fov",
            "region_origin_zyx": [0, 0, 0],
            "region_shape_zyx": full_volume_shape,
            "full_volume_shape_zyx": full_volume_shape,
        }

    if scope_mode != "tile_local":
        raise ValueError(f"Unsupported scope_mode: {scope_mode!r}")

    layout = build_matlab_subtile_layout(
        (z_dim, y_dim, x_dim),
        sqrt_pieces=4,
        grid_source="scope_tile_local_fixed_4x4",
    )
    tile_scores: list[float] = []
    for tile in layout.tiles:
        tile_scores.append(
            float(
                np.asarray(
                    extract_tile_write_window(ref_clean_3d, tile), dtype=np.float32
                ).sum()
            )
        )

    if not tile_scores:
        raise ValueError(
            "Unable to derive tile_local scope descriptor from an empty reference volume"
        )

    selected_index = int(np.argmax(np.asarray(tile_scores, dtype=np.float32)))
    selected_tile = layout.tiles[selected_index]
    _, y0, x0 = selected_tile.write_origin_zyx
    _, dy, dx = selected_tile.write_shape_zyx
    return {
        "coverage_mode": "tile_local",
        "region_origin_zyx": [0, int(y0), int(x0)],
        "region_shape_zyx": [z_dim, int(dy), int(dx)],
        "full_volume_shape_zyx": full_volume_shape,
        "tile_grid_shape_yx": [
            int(layout.grid_shape_yx[0]),
            int(layout.grid_shape_yx[1]),
        ],
        "tile_index": selected_index + 1,
    }


def _crop_volume_to_scope(
    img_3d: FloatArray, scope_descriptor: dict[str, Any]
) -> FloatArray:
    z0, y0, x0 = (int(value) for value in scope_descriptor["region_origin_zyx"])
    dz, dy, dx = (int(value) for value in scope_descriptor["region_shape_zyx"])
    z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx
    return img_3d[z0:z1, y0:y1, x0:x1]


def _format_scope_descriptor(scope_descriptor: dict[str, Any]) -> str:
    coverage_mode = scope_descriptor["coverage_mode"]
    z0, y0, x0 = scope_descriptor["region_origin_zyx"]
    dz, dy, dx = scope_descriptor["region_shape_zyx"]
    region_summary = f"z[{z0}:{z0 + dz}) y[{y0}:{y0 + dy}) x[{x0}:{x0 + dx})"
    if coverage_mode == "full_fov":
        return f"full_fov ({region_summary})"

    tile_grid_shape = scope_descriptor.get("tile_grid_shape_yx", [1, 1])
    tile_index = scope_descriptor.get("tile_index", "?")
    return f"tile_local tile {tile_index}/{int(tile_grid_shape[0]) * int(tile_grid_shape[1])} ({region_summary})"


def _attach_local_flow_metadata(
    backend_metadata: dict[str, Any] | None,
    *,
    provider: str,
    local_method: str,
    status: str,
    corr_after_global: float,
    corr_after_local: float | None = None,
    reject_if_worse: bool | None = None,
    default_mode: str | None = None,
) -> dict[str, Any]:
    metadata = dict(backend_metadata) if backend_metadata is not None else {}
    if default_mode is not None:
        metadata["mode"] = default_mode
    metadata.setdefault("provider", provider)

    local_flow_metadata: dict[str, Any] = {
        "provider": provider,
        "requested_local_method": local_method,
        "status": status,
        "diagnostic_corr_after_global": float(corr_after_global),
    }
    if corr_after_local is not None:
        local_flow_metadata["diagnostic_corr_after_local"] = float(corr_after_local)
        local_flow_metadata["diagnostic_corr_delta"] = float(
            corr_after_local - corr_after_global
        )
    if reject_if_worse is not None:
        local_flow_metadata["reject_if_correlation_worse_configured"] = bool(
            reject_if_worse
        )
        local_flow_metadata["correlation_gate_effective"] = (
            "reject_worse_local_corr" if reject_if_worse else "diagnostic_only"
        )

    metadata["local_flow"] = local_flow_metadata
    return metadata


def _local_execution_mode_for_strategy(
    *,
    strategy: _RoundRegistrationStrategy,
    tiling_enabled: bool | None = None,
    skipped: bool = False,
) -> str:
    if not strategy.enable_local or skipped:
        return "skipped_local_registration"
    if strategy.local_provider == "native" and strategy.local_method == "demons_3d":
        if tiling_enabled is True:
            return "tiled_native_demons_3d"
        if tiling_enabled is False:
            return "full_volume_native_demons_3d"
        return "native_demons_3d"
    if strategy.local_provider == "matlab" and strategy.local_method == "demons_3d":
        if tiling_enabled is True:
            return "tiled_matlab_demons_3d"
        if tiling_enabled is False:
            return "full_volume_matlab_demons_3d"
        return "matlab_demons_3d"
    if strategy.local_provider == "native" and strategy.local_method == "optical_flow":
        return "native_optical_flow"
    if strategy.local_provider == "native" and strategy.local_method == "bspline":
        return "native_bspline"
    return f"{strategy.local_provider}_{strategy.local_method}"


def _build_scope_diagnostics(scope_descriptor: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "coverage_mode": scope_descriptor.get("coverage_mode"),
        "region_origin_zyx": list(scope_descriptor.get("region_origin_zyx", [])),
        "region_shape_zyx": list(scope_descriptor.get("region_shape_zyx", [])),
        "full_volume_shape_zyx": list(
            scope_descriptor.get("full_volume_shape_zyx", [])
        ),
        **(
            {"tile_grid_shape_yx": list(scope_descriptor["tile_grid_shape_yx"])}
            if "tile_grid_shape_yx" in scope_descriptor
            else {}
        ),
        **(
            {"tile_index": int(scope_descriptor["tile_index"])}
            if "tile_index" in scope_descriptor
            else {}
        ),
    }


def _expected_local_flow_descriptor(
    *,
    strategy: _RoundRegistrationStrategy,
    volume_shape_zyx: Sequence[int],
    mip_shape_yx: Sequence[int],
) -> dict[str, Any] | None:
    if not strategy.enable_local:
        return None
    if strategy.local_method == "demons_3d":
        return array_shape_diagnostics_descriptor(
            (3, *tuple(int(value) for value in volume_shape_zyx)),
            dtype=np.float32,
            role="expected_flow_3d",
        )
    if strategy.local_method in {"optical_flow", "bspline"}:
        return array_shape_diagnostics_descriptor(
            (2, *tuple(int(value) for value in mip_shape_yx)),
            dtype=np.float32,
            role=f"expected_{strategy.local_method}_flow_2d",
        )
    return None


# ==============================================================================
# SECTION E: Registration Engine (Orchestration)
# ==============================================================================


class RegistrationEngine:
    """Orchestrate per-FOV registration and persist transform manifests.

    The engine reads preprocessed clean volumes from the canonical PyStar output
    tree, computes each moving round's transform relative to
    ``registration.reference_round``, and writes ``transforms_fov_<id>.npy`` plus
    provenance. Transform dictionaries use image coordinates in ``z, y, x``:
    ``global_shift_3d`` is the rigid moving-to-reference shift, while local
    ``flow_3d`` fields are residual displacements after that rigid shift. The
    ``_semantics`` and ``_scope`` annotations are part of the runtime contract
    consumed later by extraction; they prevent applying tile-local or differently
    composed fields as if they were full-FOV total transforms.

    Native and MATLAB providers share the same manifest schema. Provider choice
    only changes how global shifts and local flows are computed; missing or
    unsupported provider contracts fail explicitly instead of falling back.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        matlab_session_owner: MatlabSharedSessionOwner | None = None,
    ):
        self.cfg = config
        self.reg_cfg = config.pipeline.registration
        self._matlab_session_owner = matlab_session_owner
        self._matlab_backend: MATLABGlobalRegistrationBackend | None = None
        self._registration_diagnostics: RegistrationPerformanceRecorder | None = None

    def close(self) -> None:
        """Release the lazily-created MATLAB registration backend, if any."""
        if self._matlab_backend is None:
            return
        self._matlab_backend.close()
        self._matlab_backend = None

    def __del__(self):  # pragma: no cover - best-effort cleanup only
        with suppress(Exception):
            self.close()

    def _get_matlab_backend(self) -> MATLABGlobalRegistrationBackend:
        if self._matlab_backend is None:
            self._matlab_backend = MATLABGlobalRegistrationBackend(
                self.cfg,
                matlab_session_owner=self._matlab_session_owner,
            )
        return self._matlab_backend

    def _build_provenance(
        self,
        transforms: dict[Any, Any],
        round_summary: dict[int, dict[str, str]],
        started_at: str,
        ended_at: str,
        backend_round_metadata: dict[int, dict[str, Any]] | None = None,
        registration_backend_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the transform-manifest provenance record.

        The provenance captures the requested registration intent, provider
        boundaries, field semantics, tiling settings, software versions, hardware
        context, and per-round backend metadata. Downstream stages use this
        record as evidence that a transform bundle was produced under the same
        contract they are about to consume.
        """
        execution_envelope = build_execution_envelope(self.cfg)
        release_contract = build_release_contract(self.cfg, transforms)

        software_versions: dict[str, str] = {
            "Python": sys.version.split()[0],
            "NumPy": np.__version__,
        }
        sitk_version = (
            sitk.Version_VersionString()
            if hasattr(sitk, "Version_VersionString")
            else None
        )
        if sitk_version:
            software_versions["SimpleITK"] = sitk_version
        if registration_backend_details is not None:
            matlab_version = registration_backend_details.get("matlab_version")
            if isinstance(matlab_version, str) and matlab_version.strip():
                software_versions["MATLAB"] = matlab_version

        hardware_context: dict[str, Any] = {
            "cpu_count": os.cpu_count() or 1,
        }
        available_memory_bytes = _get_available_memory_bytes()
        if available_memory_bytes is not None:
            hardware_context["memory_available_bytes"] = available_memory_bytes

        config_source_path = self.cfg.config_source_path
        profile = release_contract["requested_intent"]["registration_profile"]
        expected_field_semantics = self.cfg.pipeline.field_semantics.as_dict()
        declared_field_semantics = (
            self.cfg.pipeline.registration.field_semantics.as_dict()
        )
        demons_tiling = self.cfg.pipeline.registration.demons_3d
        key_parameters = {
            "scope_mode": self.cfg.pipeline.scope_mode,
            "transform_application_mode": self.cfg.pipeline.extraction.transform_application_mode,
            "application_intent": release_contract["requested_intent"][
                "application_intent"
            ],
            "preprocessing_provider_mode": release_contract["requested_intent"].get(
                "preprocessing_provider_mode"
            ),
            "preprocessing_steps": release_contract["requested_intent"].get(
                "preprocessing_steps"
            ),
            "spot_finding_provider": release_contract["requested_intent"].get(
                "spot_finding_provider"
            ),
            "extraction_provider": release_contract["requested_intent"].get(
                "extraction_provider"
            ),
            "matlab_stage_contracts": release_contract["requested_intent"].get(
                "matlab_stage_contracts"
            ),
            "local_acceptance_mode": release_contract["requested_intent"][
                "local_acceptance_mode"
            ],
            "final_corr_metric": release_contract["requested_intent"][
                "final_corr_metric"
            ],
            "final_corr_diagnostic_only": release_contract["requested_intent"][
                "final_corr_diagnostic_only"
            ],
            "final_corr_release_gate": release_contract["requested_intent"][
                "final_corr_release_gate"
            ],
            "registration_profile": profile["name"],
            "registration_global_method": profile.get("global_method"),
            "registration_global_provider": profile.get("global_provider"),
            "registration_local_method": profile.get("local_method"),
            "registration_local_provider": profile.get("local_provider"),
            "declared_transform_capabilities": profile[
                "declared_transform_capabilities"
            ],
            "preprocessing_backend": execution_envelope["preprocessing_backend"],
            "registration_backend": execution_envelope["registration_backend"],
            "accelerator": self.cfg.pipeline.accelerator,
            "backend_mode_status": release_contract["requested_intent"].get(
                "backend_mode_status"
            ),
            "field_semantics": expected_field_semantics,
            "registration_field_semantics": declared_field_semantics,
            "local_tiling_enabled": bool(demons_tiling.use_tiling),
            "local_tiling_layout_policy": demons_tiling.tiling_layout_policy,
            "local_tiling_tile_size": int(demons_tiling.tile_size),
            "local_tiling_tile_overlap": (
                None
                if demons_tiling.tile_overlap is None
                else int(demons_tiling.tile_overlap)
            ),
            "local_tiling_sqrt_pieces": (
                None
                if demons_tiling.sqrt_pieces is None
                else int(demons_tiling.sqrt_pieces)
            ),
            "local_tiling_grid_shape_yx": (
                None
                if demons_tiling.tile_grid_shape_yx is None
                else [
                    int(demons_tiling.tile_grid_shape_yx[0]),
                    int(demons_tiling.tile_grid_shape_yx[1]),
                ]
            ),
        }
        if self.reg_cfg.global_provider == "matlab":
            key_parameters["matlab_registration_entrypoint"] = (
                self.cfg.providers.matlab.registration.entrypoint
            )
        if self.reg_cfg.local_provider == "matlab":
            key_parameters["matlab_local_registration_entrypoint"] = (
                self.cfg.providers.matlab.registration.local_entrypoints.get(
                    self.reg_cfg.local_method
                )
            )

        runtime_context = {
            "pipeline_version": "0+unknown",
            "execution_timestamp": ended_at,
            "start_time": started_at,
            "end_time": ended_at,
            "duration_seconds": (
                datetime.fromisoformat(ended_at).timestamp()
                - datetime.fromisoformat(started_at).timestamp()
            ),
            "software_versions": software_versions,
            "hardware_context": hardware_context,
            "config_reference": {
                "config_path": str(config_source_path)
                if config_source_path is not None
                else "inline-config",
                "key_parameters": key_parameters,
            },
        }
        if registration_backend_details is not None:
            runtime_context["registration_backend_details"] = (
                registration_backend_details
            )

        stage_outcomes: dict[str, Any] = {"round_summary": round_summary}
        if backend_round_metadata:
            stage_outcomes["registration_backend"] = {
                "name": execution_envelope["registration_backend"],
                "experimental": execution_envelope["registration_backend"]
                != "native_pystar",
                "round_results": backend_round_metadata,
            }

        return {
            "provenance_version": PROVENANCE_VERSION,
            "execution_envelope": execution_envelope,
            "runtime_context": runtime_context,
            "stage_outcomes": stage_outcomes,
            "release_contract": release_contract,
        }

    def _save_transforms(
        self,
        transforms: dict[int, dict[str, Any]],
        fov_id: int,
        provenance: dict[str, Any] | None = None,
    ):
        """Persist the full per-round transform manifest for one FOV."""
        base_dir = Path(self.cfg.pipeline.output.directory)
        save_transform_manifest(base_dir, fov_id, transforms, provenance=provenance)

    def _spill_round_flow_3d(
        self, fov_id: int, round_id: int, round_transform: dict[str, Any]
    ) -> None:
        """Move large 3-D displacement fields to sidecar files.

        ``flow_3d`` arrays have shape ``(3, z, y, x)`` and can dominate manifest
        size. This helper writes the array under the FOV transform directory and
        replaces the in-memory array with a descriptor that can be materialized
        later by ``load_transform_manifest``.
        """
        flow_3d = round_transform.get("flow_3d")
        if flow_3d is None or not isinstance(flow_3d, np.ndarray):
            if self._registration_diagnostics is not None:
                self._registration_diagnostics.record_flow_sidecar_persistence(
                    round_id,
                    elapsed_wall_ms=0.0,
                    descriptor=None,
                    sidecar_path=None,
                    in_memory_flow=None,
                )
            return

        base_dir = Path(self.cfg.pipeline.output.directory)
        diagnostics = self._registration_diagnostics
        persist_memory_before = (
            sample_process_memory() if diagnostics is not None else None
        )
        persist_started = diagnostics_timer_start()
        descriptor = persist_flow_3d_sidecar(
            base_dir, fov_id, int(round_id), np.asarray(flow_3d)
        )
        elapsed_ms = elapsed_ms_since(persist_started)
        persist_memory_after = (
            sample_process_memory() if persist_memory_before is not None else None
        )
        round_transform["flow_3d"] = descriptor
        if diagnostics is not None:
            paths = get_fov_output_structure(base_dir, fov_id)
            descriptor_path = (
                descriptor.get("path") if isinstance(descriptor, dict) else None
            )
            sidecar_path = (
                paths["transforms"] / str(descriptor_path)
                if isinstance(descriptor_path, str)
                else None
            )
            diagnostics.record_flow_sidecar_persistence(
                round_id,
                elapsed_wall_ms=elapsed_ms,
                descriptor=descriptor,
                sidecar_path=sidecar_path,
                in_memory_flow=flow_3d,
            )
            if persist_memory_before is not None and persist_memory_after is not None:
                diagnostics.record_memory_telemetry(
                    round_id,
                    memory_delta_diagnostics(
                        "flow_sidecar_persistence",
                        persist_memory_before,
                        persist_memory_after,
                        details={
                            "flow_3d": array_diagnostics_descriptor(
                                flow_3d,
                                role="flow_3d_in_memory_before_sidecar",
                            ),
                            "sidecar_path": None
                            if sidecar_path is None
                            else str(sidecar_path),
                        },
                    ),
                )

    def _annotate_transform_semantics(
        self, transforms: dict[int, dict[str, Any]]
    ) -> None:
        """Attach declared field-composition metadata to every round transform."""
        semantics = self.cfg.pipeline.registration.field_semantics.as_dict()
        recorded_at = _iso_utc_now()
        for transform_data in transforms.values():
            if (
                not isinstance(transform_data, dict)
                or "global_shift_3d" not in transform_data
            ):
                continue
            transform_data["_semantics"] = {
                **semantics,
                "recorded_at": recorded_at,
            }

    def _annotate_transform_scope(
        self, transforms: dict[int, dict[str, Any]], scope_descriptor: dict[str, Any]
    ) -> None:
        """Attach full-FOV or tile-local coverage metadata to every transform."""
        for _, transform_data in transforms.items():
            if (
                not isinstance(transform_data, dict)
                or "global_shift_3d" not in transform_data
            ):
                continue
            transform_data["_scope"] = dict(scope_descriptor)

    def _load_combined_clean_volume(self, fov_id: int, round_id: int) -> FloatArray:
        """
        加载该轮次用于 registration 的 clean data 体积。

        - method='mip_all_channels'：读取指定 seq 通道并在 channel 轴做 max projection
        - method='single_channel'：只读取单个 seq 通道，避免不必要的堆叠峰值内存

        Returns:
            volume_3d: (Z, Y, X)
        """
        loader = ImageLoader(self.cfg)
        round_structure = self.cfg.dataset.round_structure.get(int(round_id))
        if round_structure is None:
            raise KeyError(f"Round {round_id} is missing from dataset.round_structure")

        roles = self.cfg.dataset.channel_roles
        seq_channels = [c for c in round_structure if roles.get(c) == "seq"]
        if not seq_channels:
            raise ValueError(f"Round {round_id} has no SEQ channels for registration!")

        source_cfg = self.reg_cfg.source
        if source_cfg.method == "single_channel":
            single_channel_id = source_cfg.single_channel_id
            if single_channel_id is None:
                raise ValueError(
                    "registration.source.single_channel_id is required when method='single_channel'"
                )
            target_channel = int(single_channel_id)
            if target_channel not in seq_channels:
                raise ValueError(
                    f"registration.source.single_channel_id={target_channel} is not a seq channel available in round {round_id}: {seq_channels}"
                )
            return loader.load_clean_image(fov_id, round_id, target_channel)

        if source_cfg.method != "mip_all_channels":
            raise ValueError(
                f"Unsupported registration.source.method: {source_cfg.method!r}"
            )

        requested_channels = [int(c) for c in (source_cfg.mip_channels or [])]
        target_channels = [c for c in requested_channels if c in seq_channels]
        if not target_channels:
            raise ValueError(
                f"registration.source.mip_channels={requested_channels} does not overlap with available seq channels in round {round_id}: {seq_channels}"
            )

        if len(target_channels) == 1:
            return loader.load_clean_image(fov_id, round_id, target_channels[0])

        first_channel, *remaining_channels = target_channels
        combined_vol = np.array(
            loader.load_clean_image(fov_id, round_id, first_channel),
            copy=True,
        )
        for channel_id in remaining_channels:
            np.maximum(
                combined_vol,
                loader.load_clean_image(fov_id, round_id, channel_id),
                out=combined_vol,
            )
        return combined_vol

    def _resolve_global_registration_handler_name(self, provider: str) -> str:
        try:
            return _GLOBAL_REGISTRATION_HANDLER_NAMES[provider]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported registration.global.provider: {provider!r}"
            ) from exc

    def _resolve_local_registration_handler_name(
        self, *, local_provider: str, local_method: str
    ) -> str:
        try:
            return _LOCAL_REGISTRATION_HANDLER_NAMES[(local_provider, local_method)]
        except KeyError as exc:
            if local_provider == "native":
                raise ValueError(
                    f"Unsupported registration.local.method for provider 'native': {local_method!r}"
                ) from exc
            if local_provider == "matlab":
                _ensure_supported_matlab_local_method(local_method)
            raise ValueError(
                f"Unsupported registration.local.provider: {local_provider!r}"
            ) from exc

    def _build_round_registration_strategy(
        self,
        *,
        global_provider: str | None = None,
        local_provider: str | None = None,
        local_method: str | None = None,
        enable_local: bool | None = None,
        local_skip_if_global_corr_below: float | None = None,
    ) -> _RoundRegistrationStrategy:
        resolved_global_provider = cast(
            str,
            self.reg_cfg.global_provider
            if global_provider is None
            else global_provider,
        )
        resolved_local_provider = cast(
            str,
            self.reg_cfg.local_provider if local_provider is None else local_provider,
        )
        resolved_local_method = cast(
            str,
            self.reg_cfg.local_method if local_method is None else local_method,
        )
        resolved_enable_local = bool(
            self.reg_cfg.enable_local if enable_local is None else enable_local
        )
        resolved_local_threshold = float(
            self.reg_cfg.guards.skip_if_global_corr_below
            if local_skip_if_global_corr_below is None
            else local_skip_if_global_corr_below
        )

        global_handler_name = self._resolve_global_registration_handler_name(
            resolved_global_provider
        )
        local_handler_name: str | None = None
        local_default_mode: str | None = None
        if resolved_enable_local:
            try:
                local_default_mode = _LOCAL_PROVIDER_DEFAULT_MODES[
                    resolved_local_provider
                ]
            except KeyError as exc:
                raise ValueError(
                    f"Unsupported registration.local.provider: {resolved_local_provider!r}"
                ) from exc
            local_handler_name = self._resolve_local_registration_handler_name(
                local_provider=resolved_local_provider,
                local_method=resolved_local_method,
            )

        return _RoundRegistrationStrategy(
            global_provider=resolved_global_provider,
            local_provider=resolved_local_provider,
            local_method=resolved_local_method,
            enable_local=resolved_enable_local,
            local_skip_if_global_corr_below=resolved_local_threshold,
            global_handler_name=global_handler_name,
            local_handler_name=local_handler_name,
            local_default_mode=local_default_mode,
        )

    def _run_global_registration_native(
        self,
        *,
        ref_scope_3d: FloatArray,
        mov_scope_3d: FloatArray,
        **_: Any,
    ) -> tuple[FloatArray, float, dict[str, Any] | None]:
        global_shift_3d, global_corr = compute_global_shift_3d(
            ref_scope_3d,
            mov_scope_3d,
            downsample_factor=self.reg_cfg.downsample_factor,
        )
        print(
            f"     Global Shift (3D): {global_shift_3d}, Corr (Est): {global_corr:.4f}"
        )
        return global_shift_3d, global_corr, None

    def _run_global_registration_matlab(
        self,
        *,
        fov_id: int,
        round_id: int,
        ref_round: int,
        ref_scope_3d: FloatArray,
        mov_scope_3d: FloatArray,
        scope_descriptor: dict[str, Any],
        **_: Any,
    ) -> tuple[FloatArray, float, dict[str, Any] | None]:
        matlab_backend = self._get_matlab_backend()
        result = matlab_backend.compute_global_shift(
            ref_scope_3d,
            mov_scope_3d,
            fov_id=fov_id,
            round_id=int(round_id),
            reference_round=int(ref_round),
            scope_descriptor=scope_descriptor,
        )
        global_shift_3d = np.asarray(result["global_shift_3d"], dtype=np.float32)
        global_corr = float(result["global_corr"])
        backend_metadata = cast(dict[str, Any] | None, result.get("backend_metadata"))
        print(
            f"     MATLAB Global Shift (3D): {global_shift_3d}, Corr (Kernel): {global_corr:.4f}"
        )
        return global_shift_3d, global_corr, backend_metadata

    def _run_global_registration(
        self,
        *,
        handler_name: str,
        provider: str | None = None,
        method: str | None = None,
        fov_id: int,
        round_id: int,
        ref_round: int,
        ref_scope_3d: FloatArray,
        mov_scope_3d: FloatArray,
        scope_descriptor: dict[str, Any],
    ) -> tuple[FloatArray, float, dict[str, Any] | None]:
        handler = cast(Any, getattr(self, handler_name))
        global_started = diagnostics_timer_start()
        memory_before = (
            sample_process_memory()
            if self._registration_diagnostics is not None and round_id >= 0
            else None
        )
        result = handler(
            fov_id=fov_id,
            round_id=round_id,
            ref_round=ref_round,
            ref_scope_3d=ref_scope_3d,
            mov_scope_3d=mov_scope_3d,
            scope_descriptor=scope_descriptor,
        )
        memory_after = sample_process_memory() if memory_before is not None else None
        elapsed_ms = elapsed_ms_since(global_started)
        global_shift_3d, global_corr, backend_metadata = result
        if self._registration_diagnostics is not None and round_id >= 0:
            if memory_before is not None and memory_after is not None:
                self._registration_diagnostics.record_memory_telemetry(
                    round_id,
                    memory_delta_diagnostics(
                        "global_registration",
                        memory_before,
                        memory_after,
                        details={
                            "provider": provider,
                            "method": method,
                            "handler_name": handler_name,
                        },
                    ),
                )
            self._registration_diagnostics.record_global_registration(
                round_id,
                elapsed_wall_ms=elapsed_ms,
                provider=provider,
                method=method,
                global_shift_3d=global_shift_3d,
                global_corr=float(global_corr),
                backend_metadata=backend_metadata,
            )

        # ======================================================================
        # 步骤1： 按完整参考 FOV 检查全局位移
        # 1) 数据源为 provider 已恢复原尺度的 zyx 位移和参考 clean FOV 尺寸。
        # 2) 分轴比较浮点比例；非有限或严格超限时在 warp/local 之前终止。
        # ======================================================================
        logger.info("步骤1开始：检查全局位移占完整参考 FOV 的比例")
        # 1.1 只读取完整尺寸，不使用 scope crop、降采样或 YAML dimensions。
        full_shape = tuple(
            int(value) for value in scope_descriptor["full_volume_shape_zyx"]
        )
        signed_shift = tuple(float(value) for value in global_shift_3d)
        params = self.reg_cfg.global_stage.params
        limits = (
            params.max_shift_z_fraction,
            params.max_shift_xy_fraction,
            params.max_shift_xy_fraction,
        )
        axis_fractions = tuple(
            abs(shift) / size
            for shift, size in zip(signed_shift, full_shape, strict=True)
        )
        # 1.2 保留符号用于日志；判定使用绝对值，等于限制时允许。
        exceeded_axes = [
            axis
            for axis, fraction, limit in zip(
                "zyx", axis_fractions, limits, strict=True
            )
            if fraction > limit
        ]
        nonfinite_axes = [
            axis
            for axis, shift in zip("zyx", signed_shift, strict=True)
            if not np.isfinite(shift)
        ]
        report = (
            f"Global shift FOV check: fov_id={fov_id} round_id={round_id} "
            f"reference_round={ref_round} provider={provider} "
            f"shift_zyx={signed_shift} full_volume_shape_zyx={full_shape} "
            f"axis_percent_zyx={tuple(value * 100 for value in axis_fractions)} "
            f"limit_percent_zyx={tuple(value * 100 for value in limits)} "
            f"exceeded_axes={','.join(exceeded_axes) or 'none'} "
            f"nonfinite_axes={','.join(nonfinite_axes) or 'none'}"
        )
        logger.info("步骤1结束：%s", report)
        # 1.3 复用 worker 的异常退出路径，不修改位移或切换 provider。
        if exceeded_axes or nonfinite_axes:
            logger.error("%s", report)
            raise ValueError(report)
        return result

    def _compute_post_global_registration_state(
        self,
        *,
        ref_mip_clean: FloatArray,
        mov_scope_3d: FloatArray,
        global_shift_3d: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, float]:
        mov_mip_clean = mov_scope_3d.max(axis=0)
        shift_2d = global_shift_3d[1:]
        mov_mip_shifted = np.asarray(
            scipy_shift(mov_mip_clean, shift_2d, order=1),
            dtype=np.float32,
        )
        corr_after_global = simple_correlation(ref_mip_clean, mov_mip_shifted)
        print(f"     After Global (Clean MIP): Corr = {corr_after_global:.4f}")
        return mov_mip_clean, shift_2d, mov_mip_shifted, corr_after_global

    def _build_local_registration_context(
        self,
        *,
        fov_id: int,
        round_id: int,
        ref_round: int,
        ref_scope_3d: FloatArray,
        ref_mip_clean: FloatArray,
        mov_scope_3d: FloatArray,
        mov_mip_clean: FloatArray,
        mov_mip_shifted: FloatArray,
        shift_2d: FloatArray,
        global_shift_3d: FloatArray,
        corr_after_global: float,
        scope_descriptor: dict[str, Any],
        backend_metadata: dict[str, Any] | None,
        local_provider: str,
        local_method: str,
        local_handler_name: str | None = None,
    ) -> _LocalRegistrationContext:
        reject_if_worse = bool(self.reg_cfg.guards.reject_if_correlation_worse)
        overlap_mask = compute_overlap_roi(
            (int(ref_mip_clean.shape[0]), int(ref_mip_clean.shape[1])),
            shift_2d,
        )
        mask = create_quality_mask(ref_mip_clean, valid_roi_mask=overlap_mask)
        return _LocalRegistrationContext(
            fov_id=fov_id,
            round_id=round_id,
            ref_round=ref_round,
            ref_scope_3d=ref_scope_3d,
            ref_mip_clean=ref_mip_clean,
            mov_scope_3d=mov_scope_3d,
            mov_mip_clean=mov_mip_clean,
            mov_mip_shifted=mov_mip_shifted,
            shift_2d=shift_2d,
            global_shift_3d=global_shift_3d,
            corr_after_global=float(corr_after_global),
            scope_descriptor=scope_descriptor,
            backend_metadata=backend_metadata,
            reject_if_worse=reject_if_worse,
            mask=mask,
            local_provider=local_provider,
            local_method=local_method,
            local_handler_name=local_handler_name,
        )

    def _build_round_transform(
        self,
        *,
        global_shift_3d: FloatArray,
        global_corr: float,
        flow_2d: FloatArray | None,
        flow_3d: FloatArray | None,
        final_corr: float,
    ) -> dict[str, Any]:
        return {
            "global_shift_3d": np.asarray(global_shift_3d, dtype=np.float32),
            "global_corr": float(global_corr),
            "flow_2d": flow_2d,
            "flow_3d": flow_3d,
            "final_corr": float(final_corr),
            "is_reference_round": False,
        }

    def _dispatch_local_registration(
        self, context: _LocalRegistrationContext
    ) -> _LocalRegistrationOutcome:
        resolved_handler_name = context.local_handler_name
        if resolved_handler_name is None:
            resolved_handler_name = self._resolve_local_registration_handler_name(
                local_provider=context.local_provider,
                local_method=context.local_method,
            )
        handler = cast(Any, getattr(self, resolved_handler_name))
        return handler(context)

    def _run_local_native_demons_3d(
        self, context: _LocalRegistrationContext
    ) -> _LocalRegistrationOutcome:
        rigid_memory_before = (
            sample_process_memory()
            if self._registration_diagnostics is not None and context.round_id >= 0
            else None
        )
        rigid_started = diagnostics_timer_start()
        mov_shifted_3d = apply_rigid_shift_3d(
            context.mov_scope_3d, context.global_shift_3d
        )
        rigid_elapsed_ms = elapsed_ms_since(rigid_started)
        rigid_memory_after = (
            sample_process_memory() if rigid_memory_before is not None else None
        )
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_local_internal_phase(
                context.round_id,
                "local_rigid_shift_preparation",
                rigid_elapsed_ms,
            )
            if rigid_memory_before is not None and rigid_memory_after is not None:
                self._registration_diagnostics.record_memory_telemetry(
                    context.round_id,
                    memory_delta_diagnostics(
                        "local_rigid_shift_preparation",
                        rigid_memory_before,
                        rigid_memory_after,
                        details={
                            "moving_volume": array_diagnostics_descriptor(
                                context.mov_scope_3d,
                                role="moving_scope_3d",
                            ),
                            "moving_shifted_volume": array_diagnostics_descriptor(
                                mov_shifted_3d,
                                role="moving_shifted_scope_3d",
                            ),
                            "global_shift_3d": [
                                float(value)
                                for value in np.asarray(
                                    context.global_shift_3d,
                                    dtype=np.float32,
                                ).reshape(-1)
                            ],
                        },
                    ),
                )
        tiling_started = diagnostics_timer_start()
        tiling_layout = _resolve_demons_tiling_layout(
            cast(
                tuple[int, int, int],
                tuple(int(value) for value in mov_shifted_3d.shape),
            ),
            self.cfg.pipeline.registration.demons_3d,
        )
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_local_internal_phase(
                context.round_id,
                "local_tiling_layout_resolution",
                elapsed_ms_since(tiling_started),
                details={
                    "tiling_enabled": tiling_layout is not None,
                    "layout_summary": None
                    if tiling_layout is None
                    else {
                        "grid_shape_yx": [
                            int(value) for value in tiling_layout.grid_shape_yx
                        ],
                        "overlap_yx": [
                            int(value) for value in tiling_layout.overlap_yx
                        ],
                        "grid_source": tiling_layout.grid_source,
                        "tile_count": int(tiling_layout.tile_count),
                    },
                },
            )
            self._registration_diagnostics.update_registration_work_plan(
                context.round_id,
                {
                    "local_execution_mode": "full_volume_native_demons_3d"
                    if tiling_layout is None
                    else "tiled_native_demons_3d",
                    "selection_reason": "registration.local.params.demons_3d.use_tiling=false"
                    if tiling_layout is None
                    else "registration.local.params.demons_3d.use_tiling=true",
                    "moving_shifted_volume": array_diagnostics_descriptor(
                        mov_shifted_3d,
                        role="moving_shifted_scope_3d",
                    ),
                    "tiling_enabled": tiling_layout is not None,
                    "tiling_layout": None
                    if tiling_layout is None
                    else {
                        "grid_shape_yx": [
                            int(value) for value in tiling_layout.grid_shape_yx
                        ],
                        "overlap_yx": [
                            int(value) for value in tiling_layout.overlap_yx
                        ],
                        "grid_source": tiling_layout.grid_source,
                        "tile_count": int(tiling_layout.tile_count),
                    },
                },
            )
        tiling_summary: dict[str, Any] | None = None
        native_demons_started = diagnostics_timer_start()
        native_memory_before = (
            sample_process_memory()
            if self._registration_diagnostics is not None and context.round_id >= 0
            else None
        )
        if tiling_layout is None:
            native_pre_peak_profiles: list[dict[str, Any]] | None = (
                []
                if _pre_peak_native_provider_profile_enabled(
                    self.cfg.pipeline.registration.demons_3d
                )
                else None
            )
            if native_pre_peak_profiles is None:
                flow_3d = register_local_demons_3d(
                    context.ref_scope_3d,
                    mov_shifted_3d,
                    self.cfg.pipeline.registration.demons_3d,
                )
            else:
                flow_3d = register_local_demons_3d(
                    context.ref_scope_3d,
                    mov_shifted_3d,
                    self.cfg.pipeline.registration.demons_3d,
                    profile_sink=native_pre_peak_profiles,
                )
            native_pre_peak_profile = (
                native_pre_peak_profiles[0] if native_pre_peak_profiles else None
            )
        else:
            flow_3d, tiling_summary = _run_tiled_native_demons_registration(
                context.ref_scope_3d,
                mov_shifted_3d,
                self.cfg.pipeline.registration.demons_3d,
                tiling_layout,
                round_id=int(context.round_id),
                diagnostics=self._registration_diagnostics,
            )
            native_pre_peak_profile = None
        native_memory_after = (
            sample_process_memory() if native_memory_before is not None else None
        )
        if self._registration_diagnostics is not None and context.round_id >= 0:
            if native_memory_before is not None and native_memory_after is not None:
                self._registration_diagnostics.record_memory_telemetry(
                    context.round_id,
                    memory_delta_diagnostics(
                        "native_demons_registration_compute",
                        native_memory_before,
                        native_memory_after,
                        details={
                            "local_execution_mode": "full_volume_native_demons_3d"
                            if tiling_layout is None
                            else "tiled_native_demons_3d",
                        },
                    ),
                )
            self._registration_diagnostics.record_local_internal_phase(
                context.round_id,
                "native_demons_registration_compute",
                elapsed_ms_since(native_demons_started),
                details={
                    "local_execution_mode": "full_volume_native_demons_3d"
                    if tiling_layout is None
                    else "tiled_native_demons_3d",
                    "expected_flow_3d": array_shape_diagnostics_descriptor(
                        (3, *tuple(int(value) for value in mov_shifted_3d.shape)),
                        dtype=np.float32,
                        role="expected_flow_3d",
                    ),
                    "produced_flow_3d": array_diagnostics_descriptor(
                        flow_3d, role="produced_flow_3d"
                    ),
                },
            )
            if isinstance(native_pre_peak_profile, Mapping):
                self._registration_diagnostics.record_pre_peak_native_provider_profile(
                    context.round_id,
                    native_pre_peak_profile,
                )

        if flow_3d is None:
            backend_metadata = _attach_local_flow_metadata(
                context.backend_metadata,
                provider="native",
                local_method=context.local_method,
                status="no_flow_returned",
                corr_after_global=float(context.corr_after_global),
                reject_if_worse=context.reject_if_worse,
                default_mode="native_local_registration",
            )
            if tiling_summary is not None:
                backend_metadata["local_flow"]["tiling"] = tiling_summary
            return _LocalRegistrationOutcome(
                flow_2d=None,
                flow_3d=None,
                final_corr=float(context.corr_after_global),
                final_img_qc=context.mov_mip_shifted,
                backend_metadata=backend_metadata,
            )

        final_qc_started = diagnostics_timer_start()
        final_qc_memory_before = (
            sample_process_memory()
            if self._registration_diagnostics is not None and context.round_id >= 0
            else None
        )
        bounded_qc = _compute_warped_mip_3d_bounded(mov_shifted_3d, flow_3d)
        final_img_qc_clean = bounded_qc.mip
        final_qc_memory_after = (
            sample_process_memory() if final_qc_memory_before is not None else None
        )
        rec_corr = simple_correlation(context.ref_mip_clean, final_img_qc_clean)
        if self._registration_diagnostics is not None and context.round_id >= 0:
            if final_qc_memory_before is not None and final_qc_memory_after is not None:
                self._registration_diagnostics.record_memory_telemetry(
                    context.round_id,
                    memory_delta_diagnostics(
                        "final_qc_bounded_warp_mip",
                        final_qc_memory_before,
                        final_qc_memory_after,
                        details=bounded_qc.diagnostics,
                    ),
                )
            self._registration_diagnostics.record_final_qc(
                context.round_id,
                elapsed_wall_ms=elapsed_ms_since(final_qc_started),
                final_corr=float(rec_corr),
                details=bounded_qc.diagnostics,
            )
        status = "accepted"
        if rec_corr < context.corr_after_global:
            print(
                "  [Diagnostic] Candidate local 3D correlation decreased "
                f"({rec_corr:.4f} < {context.corr_after_global:.4f})"
            )
            status = "accepted_correlation_decrease"
        else:
            print(
                "  [Diagnostic] After Local 3D: "
                f"Corr = {rec_corr:.4f} (Δ = {rec_corr - context.corr_after_global:+.4f})"
            )
        backend_metadata = _attach_local_flow_metadata(
            context.backend_metadata,
            provider="native",
            local_method=context.local_method,
            status=status,
            corr_after_global=float(context.corr_after_global),
            corr_after_local=float(rec_corr),
            reject_if_worse=context.reject_if_worse,
            default_mode="native_local_registration",
        )
        if tiling_summary is not None:
            backend_metadata["local_flow"]["tiling"] = tiling_summary
        return _LocalRegistrationOutcome(
            flow_2d=None,
            flow_3d=flow_3d,
            final_corr=float(rec_corr),
            final_img_qc=final_img_qc_clean,
            backend_metadata=backend_metadata,
        )

    def _run_local_native_optical_flow(
        self, context: _LocalRegistrationContext
    ) -> _LocalRegistrationOutcome:
        compute_started = diagnostics_timer_start()
        flow_2d = compute_optical_flow_masked(
            context.ref_mip_clean,
            context.mov_mip_shifted,
            context.mask,
            self.cfg.pipeline.registration.optical_flow,
        )
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_local_internal_phase(
                context.round_id,
                "native_optical_flow_compute",
                elapsed_ms_since(compute_started),
            )
        if flow_2d is None:
            backend_metadata = _attach_local_flow_metadata(
                context.backend_metadata,
                provider="native",
                local_method=context.local_method,
                status="no_flow_returned",
                corr_after_global=float(context.corr_after_global),
                reject_if_worse=context.reject_if_worse,
                default_mode="native_local_registration",
            )
            return _LocalRegistrationOutcome(
                flow_2d=None,
                flow_3d=None,
                final_corr=float(context.corr_after_global),
                final_img_qc=context.mov_mip_shifted,
                backend_metadata=backend_metadata,
            )

        final_qc_started = diagnostics_timer_start()
        final_img_qc_clean = composite_transform_2d(
            context.mov_mip_clean, context.shift_2d, flow_2d
        )
        rec_corr = simple_correlation(context.ref_mip_clean, final_img_qc_clean)
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_final_qc(
                context.round_id,
                elapsed_wall_ms=elapsed_ms_since(final_qc_started),
                final_corr=float(rec_corr),
            )
        diff = rec_corr - context.corr_after_global
        status = "accepted"
        if rec_corr < context.corr_after_global:
            print(
                "     [Diagnostic] Candidate local correlation decreased "
                f"({rec_corr:.4f} < {context.corr_after_global:.4f})"
            )
            status = "accepted_correlation_decrease"
        else:
            print(
                "     [Diagnostic] After Local:  "
                f"Corr = {rec_corr:.4f} (Δ = {diff:+.4f})"
            )
        backend_metadata = _attach_local_flow_metadata(
            context.backend_metadata,
            provider="native",
            local_method=context.local_method,
            status=status,
            corr_after_global=float(context.corr_after_global),
            corr_after_local=float(rec_corr),
            reject_if_worse=context.reject_if_worse,
            default_mode="native_local_registration",
        )
        return _LocalRegistrationOutcome(
            flow_2d=flow_2d,
            flow_3d=None,
            final_corr=float(rec_corr),
            final_img_qc=final_img_qc_clean,
            backend_metadata=backend_metadata,
        )

    def _run_local_native_bspline(
        self, context: _LocalRegistrationContext
    ) -> _LocalRegistrationOutcome:
        compute_started = diagnostics_timer_start()
        flow_2d = register_local_bspline(
            context.ref_mip_clean,
            context.mov_mip_shifted,
            context.mask,
            self.cfg.pipeline.registration.bspline,
        )
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_local_internal_phase(
                context.round_id,
                "native_bspline_compute",
                elapsed_ms_since(compute_started),
            )
        if flow_2d is None:
            backend_metadata = _attach_local_flow_metadata(
                context.backend_metadata,
                provider="native",
                local_method=context.local_method,
                status="no_flow_returned",
                corr_after_global=float(context.corr_after_global),
                reject_if_worse=context.reject_if_worse,
                default_mode="native_local_registration",
            )
            return _LocalRegistrationOutcome(
                flow_2d=None,
                flow_3d=None,
                final_corr=float(context.corr_after_global),
                final_img_qc=context.mov_mip_shifted,
                backend_metadata=backend_metadata,
            )

        final_qc_started = diagnostics_timer_start()
        final_img_qc_clean = composite_transform_2d(
            context.mov_mip_clean, context.shift_2d, flow_2d
        )
        rec_corr = simple_correlation(context.ref_mip_clean, final_img_qc_clean)
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_final_qc(
                context.round_id,
                elapsed_wall_ms=elapsed_ms_since(final_qc_started),
                final_corr=float(rec_corr),
            )
        diff = rec_corr - context.corr_after_global
        status = "accepted"
        if rec_corr < context.corr_after_global:
            print(
                "     [Diagnostic] Candidate local correlation decreased "
                f"({rec_corr:.4f} < {context.corr_after_global:.4f})"
            )
            status = "accepted_correlation_decrease"
        else:
            print(
                "     [Diagnostic] After Local:  "
                f"Corr = {rec_corr:.4f} (Δ = {diff:+.4f})"
            )
        backend_metadata = _attach_local_flow_metadata(
            context.backend_metadata,
            provider="native",
            local_method=context.local_method,
            status=status,
            corr_after_global=float(context.corr_after_global),
            corr_after_local=float(rec_corr),
            reject_if_worse=context.reject_if_worse,
            default_mode="native_local_registration",
        )
        return _LocalRegistrationOutcome(
            flow_2d=flow_2d,
            flow_3d=None,
            final_corr=float(rec_corr),
            final_img_qc=final_img_qc_clean,
            backend_metadata=backend_metadata,
        )

    def _run_local_matlab_demons_3d(
        self, context: _LocalRegistrationContext
    ) -> _LocalRegistrationOutcome:
        _ensure_supported_matlab_local_method(context.local_method)
        matlab_backend = self._get_matlab_backend()
        rigid_started = diagnostics_timer_start()
        mov_shifted_3d = apply_rigid_shift_3d(
            context.mov_scope_3d, context.global_shift_3d
        )
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_local_internal_phase(
                context.round_id,
                "local_rigid_shift_preparation",
                elapsed_ms_since(rigid_started),
            )
        tiling_started = diagnostics_timer_start()
        tiling_layout = _resolve_demons_tiling_layout(
            cast(
                tuple[int, int, int],
                tuple(int(value) for value in mov_shifted_3d.shape),
            ),
            self.cfg.pipeline.registration.demons_3d,
        )
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_local_internal_phase(
                context.round_id,
                "local_tiling_layout_resolution",
                elapsed_ms_since(tiling_started),
                details={"tiling_enabled": tiling_layout is not None},
            )
            self._registration_diagnostics.update_registration_work_plan(
                context.round_id,
                {
                    "local_execution_mode": "full_volume_matlab_demons_3d"
                    if tiling_layout is None
                    else "tiled_matlab_demons_3d",
                    "selection_reason": "registration.local.params.demons_3d.use_tiling=false"
                    if tiling_layout is None
                    else "registration.local.params.demons_3d.use_tiling=true",
                    "moving_shifted_volume": array_diagnostics_descriptor(
                        mov_shifted_3d,
                        role="moving_shifted_scope_3d",
                    ),
                    "tiling_enabled": tiling_layout is not None,
                    "tiling_layout": None
                    if tiling_layout is None
                    else {
                        "grid_shape_yx": [
                            int(value) for value in tiling_layout.grid_shape_yx
                        ],
                        "overlap_yx": [
                            int(value) for value in tiling_layout.overlap_yx
                        ],
                        "grid_source": tiling_layout.grid_source,
                        "tile_count": int(tiling_layout.tile_count),
                    },
                },
            )
        tiling_summary: dict[str, Any] | None = None
        local_result: dict[str, Any] | None = None
        local_backend_details: dict[str, Any]

        if tiling_layout is None:
            matlab_local_started = diagnostics_timer_start()
            local_result = matlab_backend.compute_local_flow(
                context.ref_scope_3d,
                mov_shifted_3d,
                fov_id=context.fov_id,
                round_id=int(context.round_id),
                reference_round=int(context.ref_round),
                scope_descriptor=context.scope_descriptor,
            )
            if self._registration_diagnostics is not None and context.round_id >= 0:
                self._registration_diagnostics.record_local_internal_phase(
                    context.round_id,
                    "matlab_local_backend_call",
                    elapsed_ms_since(matlab_local_started),
                )
            validation_started = diagnostics_timer_start()
            flow_3d = np.asarray(local_result["flow_3d"], dtype=np.float32)
            local_backend_details = cast(
                dict[str, Any], local_result["backend_metadata"]
            )
            if self._registration_diagnostics is not None and context.round_id >= 0:
                self._registration_diagnostics.record_local_internal_phase(
                    context.round_id,
                    "matlab_local_flow_array_normalization",
                    elapsed_ms_since(validation_started),
                )
        else:
            flow_3d, tiling_summary = _run_tiled_matlab_demons_registration(
                backend=matlab_backend,
                config=self.cfg,
                ref_volume_zyx=context.ref_scope_3d,
                mov_volume_zyx=mov_shifted_3d,
                fov_id=context.fov_id,
                round_id=int(context.round_id),
                reference_round=int(context.ref_round),
                scope_descriptor=context.scope_descriptor,
                layout=tiling_layout,
                diagnostics=self._registration_diagnostics,
            )
            local_backend_details = {
                "provider": "matlab",
                "mode": "experimental_local_kernel_swap",
                "runtime": {
                    "runtime_path": str(matlab_backend.runtime_dir),
                    "runtime_manifest": str(
                        matlab_backend.runtime_dir / "runtime_manifest.json"
                    ),
                    "entrypoint": matlab_backend.local_entrypoint,
                },
                "normalized_result": {
                    "flow_3d_shape": [int(value) for value in flow_3d.shape],
                    "flow_3d_dtype": str(flow_3d.dtype),
                    "mean_abs_displacement": float(np.abs(flow_3d).mean()),
                },
            }
            tiling_execution = (
                tiling_summary.get("execution")
                if isinstance(tiling_summary, Mapping)
                else None
            )
            if isinstance(tiling_execution, Mapping):
                local_backend_details["execution"] = dict(tiling_execution)

        shape_validation_started = diagnostics_timer_start()
        expected_shape = (3, *mov_shifted_3d.shape)
        if flow_3d.shape != expected_shape:
            raise ValueError(
                "MATLAB local registration returned flow_3d with incompatible shape: "
                f"expected {expected_shape}, got {flow_3d.shape}"
            )
        if self._registration_diagnostics is not None and context.round_id >= 0:
            self._registration_diagnostics.record_local_internal_phase(
                context.round_id,
                "matlab_local_flow_shape_validation",
                elapsed_ms_since(shape_validation_started),
                details={
                    "expected_shape": list(expected_shape),
                    "actual_shape": [int(value) for value in flow_3d.shape],
                },
            )

        final_qc_started = diagnostics_timer_start()
        final_qc_memory_before = (
            sample_process_memory()
            if self._registration_diagnostics is not None and context.round_id >= 0
            else None
        )
        bounded_qc = _compute_warped_mip_3d_bounded(mov_shifted_3d, flow_3d)
        final_img_qc_clean = bounded_qc.mip
        final_qc_memory_after = (
            sample_process_memory() if final_qc_memory_before is not None else None
        )
        rec_corr = simple_correlation(context.ref_mip_clean, final_img_qc_clean)
        if self._registration_diagnostics is not None and context.round_id >= 0:
            if final_qc_memory_before is not None and final_qc_memory_after is not None:
                self._registration_diagnostics.record_memory_telemetry(
                    context.round_id,
                    memory_delta_diagnostics(
                        "final_qc_bounded_warp_mip",
                        final_qc_memory_before,
                        final_qc_memory_after,
                        details=bounded_qc.diagnostics,
                    ),
                )
            self._registration_diagnostics.record_final_qc(
                context.round_id,
                elapsed_wall_ms=elapsed_ms_since(final_qc_started),
                final_corr=float(rec_corr),
                details=bounded_qc.diagnostics,
            )
        local_backend_metadata = (
            dict(cast(dict[str, Any], local_result["backend_metadata"]))
            if local_result is not None
            else dict(local_backend_details)
        )
        local_backend_metadata["diagnostic_corr_after_global"] = float(
            context.corr_after_global
        )
        local_backend_metadata["diagnostic_corr_after_local"] = float(rec_corr)

        if rec_corr < context.corr_after_global:
            print(
                "  [Diagnostic] Candidate MATLAB local correlation decreased "
                f"({rec_corr:.4f} < {context.corr_after_global:.4f})"
            )
            status = "accepted_correlation_decrease"
        else:
            print(
                "  [Diagnostic] After MATLAB Local 3D: "
                f"Corr = {rec_corr:.4f} (Δ = {rec_corr - context.corr_after_global:+.4f})"
            )
            status = "accepted"
        final_corr = float(rec_corr)
        final_img_qc = final_img_qc_clean

        backend_metadata = _attach_local_flow_metadata(
            context.backend_metadata,
            provider="matlab",
            local_method=context.local_method,
            status=status,
            corr_after_global=float(context.corr_after_global),
            corr_after_local=float(rec_corr),
            reject_if_worse=context.reject_if_worse,
            default_mode="experimental_local_kernel_swap",
        )
        if backend_metadata is not None:
            backend_metadata["local_flow"].update(local_backend_metadata)
            if tiling_summary is not None:
                backend_metadata["local_flow"]["tiling"] = tiling_summary
                tiling_execution = tiling_summary.get("execution")
                if isinstance(tiling_execution, Mapping):
                    backend_metadata["local_flow"]["execution"] = dict(tiling_execution)

        return _LocalRegistrationOutcome(
            flow_2d=None,
            flow_3d=flow_3d,
            final_corr=final_corr,
            final_img_qc=final_img_qc,
            backend_metadata=backend_metadata,
        )

    def _register_round_orchestrated(
        self,
        *,
        fov_id: int,
        round_id: int,
        ref_round: int,
        ref_scope_3d: FloatArray,
        ref_mip_clean: FloatArray,
        mov_scope_3d: FloatArray,
        scope_descriptor: dict[str, Any],
        strategy: _RoundRegistrationStrategy | None = None,
    ) -> tuple[dict[str, Any], FloatArray, dict[str, Any] | None]:
        resolved_strategy = strategy or self._build_round_registration_strategy()

        global_shift_3d, global_corr, backend_metadata = self._run_global_registration(
            handler_name=resolved_strategy.global_handler_name,
            provider=resolved_strategy.global_provider,
            method=getattr(getattr(self.reg_cfg, "global_stage", None), "method", None),
            fov_id=fov_id,
            round_id=round_id,
            ref_round=ref_round,
            ref_scope_3d=ref_scope_3d,
            mov_scope_3d=mov_scope_3d,
            scope_descriptor=scope_descriptor,
        )
        post_global_started = diagnostics_timer_start()
        mov_mip_clean, shift_2d, mov_mip_shifted, corr_after_global = (
            self._compute_post_global_registration_state(
                ref_mip_clean=ref_mip_clean,
                mov_scope_3d=mov_scope_3d,
                global_shift_3d=global_shift_3d,
            )
        )
        if self._registration_diagnostics is not None and round_id >= 0:
            self._registration_diagnostics.record_post_global_qc(
                round_id,
                elapsed_wall_ms=elapsed_ms_since(post_global_started),
                corr_after_global=float(corr_after_global),
            )
            tiling_flag: bool | None = None
            if (
                resolved_strategy.local_method == "demons_3d"
                and resolved_strategy.enable_local
            ):
                tiling_flag = bool(self.cfg.pipeline.registration.demons_3d.use_tiling)
            expected_flow_descriptor = _expected_local_flow_descriptor(
                strategy=resolved_strategy,
                volume_shape_zyx=tuple(int(value) for value in ref_scope_3d.shape),
                mip_shape_yx=tuple(int(value) for value in ref_mip_clean.shape),
            )
            self._registration_diagnostics.record_registration_work_plan(
                round_id,
                {
                    "round_id": int(round_id),
                    "reference_round": int(ref_round),
                    "global_provider": resolved_strategy.global_provider,
                    "global_method": getattr(
                        getattr(self.reg_cfg, "global_stage", None), "method", None
                    ),
                    "global_handler_name": resolved_strategy.global_handler_name,
                    "local_provider": resolved_strategy.local_provider,
                    "local_method": resolved_strategy.local_method,
                    "local_handler_name": resolved_strategy.local_handler_name,
                    "local_enabled": bool(resolved_strategy.enable_local),
                    "local_skip_if_global_corr_below": float(
                        resolved_strategy.local_skip_if_global_corr_below
                    ),
                    "local_execution_mode": _local_execution_mode_for_strategy(
                        strategy=resolved_strategy,
                        tiling_enabled=tiling_flag,
                    ),
                    "selection_reason": "configured registration strategy before correlation guard",
                    "scope_descriptor": _build_scope_diagnostics(scope_descriptor),
                    "scope_coverage_mode": scope_descriptor.get("coverage_mode"),
                    "scope_region_origin_zyx": list(
                        scope_descriptor.get("region_origin_zyx", [])
                    ),
                    "scope_region_shape_zyx": list(
                        scope_descriptor.get("region_shape_zyx", [])
                    ),
                    "reference_volume": array_diagnostics_descriptor(
                        ref_scope_3d, role="reference_scope_3d"
                    ),
                    "moving_volume": array_diagnostics_descriptor(
                        mov_scope_3d, role="moving_scope_3d"
                    ),
                    "reference_mip": array_diagnostics_descriptor(
                        ref_mip_clean, role="reference_mip_clean"
                    ),
                    "moving_mip": array_diagnostics_descriptor(
                        mov_mip_clean, role="moving_mip_clean"
                    ),
                    "moving_mip_shifted": array_diagnostics_descriptor(
                        mov_mip_shifted, role="moving_mip_shifted"
                    ),
                    "expected_local_flow": expected_flow_descriptor,
                    **(
                        {"expected_flow_3d": expected_flow_descriptor}
                        if resolved_strategy.local_method == "demons_3d"
                        else {}
                    ),
                    "flow_3d_persisted": False,
                    "flow_3d_sidecar_path": None,
                    "flow_3d_sidecar_size_bytes": None,
                },
            )

        flow_2d = None
        flow_3d = None
        apply_global_only = False
        global_only_status = "skipped_low_global_corr"
        final_corr = float(corr_after_global)
        final_img_qc = mov_mip_shifted

        if resolved_strategy.enable_local:
            context = self._build_local_registration_context(
                fov_id=fov_id,
                round_id=int(round_id),
                ref_round=int(ref_round),
                ref_scope_3d=ref_scope_3d,
                ref_mip_clean=ref_mip_clean,
                mov_scope_3d=mov_scope_3d,
                mov_mip_clean=mov_mip_clean,
                mov_mip_shifted=mov_mip_shifted,
                shift_2d=shift_2d,
                global_shift_3d=global_shift_3d,
                corr_after_global=float(corr_after_global),
                scope_descriptor=scope_descriptor,
                backend_metadata=backend_metadata,
                local_provider=resolved_strategy.local_provider,
                local_method=resolved_strategy.local_method,
                local_handler_name=resolved_strategy.local_handler_name,
            )

            if corr_after_global < resolved_strategy.local_skip_if_global_corr_below:
                apply_global_only = True
                warnings.warn(
                    f"Low correlation {corr_after_global:.3f}, skipping local.",
                    stacklevel=2,
                )
                local_skip_started = diagnostics_timer_start()
                backend_metadata = _attach_local_flow_metadata(
                    backend_metadata,
                    provider=resolved_strategy.local_provider,
                    local_method=resolved_strategy.local_method,
                    status="skipped_low_global_corr",
                    corr_after_global=float(corr_after_global),
                    reject_if_worse=context.reject_if_worse,
                    default_mode=cast(str, resolved_strategy.local_default_mode),
                )
                if self._registration_diagnostics is not None and round_id >= 0:
                    self._registration_diagnostics.update_registration_work_plan(
                        round_id,
                        {
                            "local_execution_mode": "skipped_local_registration",
                            "selection_reason": "corr_after_global below local_skip_if_global_corr_below",
                            "skip_reason": "skipped_low_global_corr",
                        },
                    )
                    self._registration_diagnostics.record_local_registration(
                        round_id,
                        elapsed_wall_ms=elapsed_ms_since(local_skip_started),
                        provider=resolved_strategy.local_provider,
                        method=resolved_strategy.local_method,
                        status="skipped",
                        skip_reason="skipped_low_global_corr",
                        final_corr=float(corr_after_global),
                        backend_metadata=backend_metadata,
                    )
            else:
                local_handler_name = resolved_strategy.local_handler_name
                if local_handler_name is None:
                    raise ValueError(
                        "Round registration strategy enabled local registration without a local handler name"
                    )
                local_started = diagnostics_timer_start()
                local_memory_before = (
                    sample_process_memory()
                    if self._registration_diagnostics is not None and round_id >= 0
                    else None
                )
                local_result = self._dispatch_local_registration(context)
                local_memory_after = (
                    sample_process_memory() if local_memory_before is not None else None
                )
                local_elapsed_ms = elapsed_ms_since(local_started)
                flow_2d = local_result.flow_2d
                flow_3d = local_result.flow_3d
                final_corr = float(local_result.final_corr)
                final_img_qc = local_result.final_img_qc
                backend_metadata = local_result.backend_metadata
                if context.reject_if_worse and final_corr < corr_after_global:
                    global_only_status = "rejected_worse_local_corr"
                    apply_global_only = True
                    flow_2d = None
                    flow_3d = None
                    candidate_corr = final_corr
                    final_corr = float(corr_after_global)
                    final_img_qc = mov_mip_shifted
                    backend_metadata = dict(backend_metadata or {})
                    local_flow_metadata = dict(backend_metadata.get("local_flow") or {})
                    local_flow_metadata.update(
                        status=global_only_status,
                        diagnostic_corr_after_global=float(corr_after_global),
                        diagnostic_corr_after_local=float(candidate_corr),
                        diagnostic_corr_delta=float(candidate_corr - corr_after_global),
                        reject_if_correlation_worse_configured=True,
                        correlation_gate_effective="reject_worse_local_corr",
                    )
                    backend_metadata["local_flow"] = local_flow_metadata
                    print(
                        "  [Registration] Rejected worse local flow; applying global shift only"
                    )
                if self._registration_diagnostics is not None and round_id >= 0:
                    if (
                        local_memory_before is not None
                        and local_memory_after is not None
                    ):
                        self._registration_diagnostics.record_memory_telemetry(
                            round_id,
                            memory_delta_diagnostics(
                                "local_registration_dispatch",
                                local_memory_before,
                                local_memory_after,
                                details={
                                    "local_provider": resolved_strategy.local_provider,
                                    "local_method": resolved_strategy.local_method,
                                    "local_handler_name": local_handler_name,
                                },
                            ),
                        )
                    execution_mode = _local_execution_mode_for_strategy(
                        strategy=resolved_strategy,
                        tiling_enabled=(
                            bool(self.cfg.pipeline.registration.demons_3d.use_tiling)
                            if resolved_strategy.local_method == "demons_3d"
                            else None
                        ),
                    )
                    local_flow = (
                        backend_metadata.get("local_flow")
                        if isinstance(backend_metadata, Mapping)
                        else None
                    )
                    if isinstance(local_flow, Mapping):
                        tiling = local_flow.get("tiling")
                        if (
                            isinstance(tiling, Mapping)
                            and tiling.get("enabled") is True
                        ):
                            execution_mode = _local_execution_mode_for_strategy(
                                strategy=resolved_strategy, tiling_enabled=True
                            )
                        elif resolved_strategy.local_method == "demons_3d":
                            execution_mode = _local_execution_mode_for_strategy(
                                strategy=resolved_strategy, tiling_enabled=False
                            )
                    self._registration_diagnostics.update_registration_work_plan(
                        round_id,
                        {
                            "local_execution_mode": execution_mode,
                            "selection_reason": "local registration executed",
                            "produced_flow_2d": array_diagnostics_descriptor(
                                flow_2d, role="produced_flow_2d"
                            ),
                            "produced_flow_3d": array_diagnostics_descriptor(
                                flow_3d, role="produced_flow_3d"
                            ),
                            "flow_3d_persisted": False,
                        },
                    )
                    local_status = "completed"
                    local_flow = (
                        backend_metadata.get("local_flow")
                        if isinstance(backend_metadata, Mapping)
                        else None
                    )
                    if isinstance(local_flow, Mapping):
                        local_status = str(local_flow.get("status", local_status))
                    self._registration_diagnostics.record_local_registration(
                        round_id,
                        elapsed_wall_ms=local_elapsed_ms,
                        provider=resolved_strategy.local_provider,
                        method=resolved_strategy.local_method,
                        status=local_status,
                        final_corr=float(final_corr),
                        backend_metadata=backend_metadata,
                    )
        elif self._registration_diagnostics is not None and round_id >= 0:
            self._registration_diagnostics.update_registration_work_plan(
                round_id,
                {
                    "local_execution_mode": "skipped_local_registration",
                    "selection_reason": "registration.local.enabled=false",
                    "skip_reason": "local_registration_disabled",
                },
            )
            self._registration_diagnostics.record_local_registration(
                round_id,
                elapsed_wall_ms=0.0,
                provider=resolved_strategy.local_provider,
                method=resolved_strategy.local_method,
                status="skipped",
                skip_reason="local_registration_disabled",
                final_corr=float(final_corr),
                backend_metadata=backend_metadata,
            )

        round_transform = self._build_round_transform(
            global_shift_3d=global_shift_3d,
            global_corr=global_corr,
            flow_2d=flow_2d,
            flow_3d=flow_3d,
            final_corr=final_corr,
        )
        if apply_global_only:
            round_transform.update(
                registration_status=global_only_status,
                application_policy="global_only",
            )

        return (
            round_transform,
            final_img_qc,
            backend_metadata,
        )

    def _register_round_native(
        self,
        *,
        ref_scope_3d: FloatArray,
        ref_mip_clean: FloatArray,
        mov_scope_3d: FloatArray,
    ) -> tuple[dict[str, Any], FloatArray, dict[str, Any] | None]:
        """Legacy native wrapper that delegates to the canonical round authority."""
        return self._register_round_orchestrated(
            fov_id=-1,
            round_id=-1,
            ref_round=int(self.reg_cfg.reference_round),
            ref_scope_3d=ref_scope_3d,
            ref_mip_clean=ref_mip_clean,
            mov_scope_3d=mov_scope_3d,
            scope_descriptor=_build_scope_descriptor(ref_scope_3d, "full_fov"),
            strategy=self._build_round_registration_strategy(
                global_provider="native",
                local_provider="native",
            ),
        )

    def _register_round_matlab_extracted(
        self,
        *,
        fov_id: int,
        round_id: int,
        ref_round: int,
        ref_scope_3d: FloatArray,
        ref_mip_clean: FloatArray,
        mov_scope_3d: FloatArray,
        scope_descriptor: dict[str, Any],
    ) -> tuple[dict[str, Any], FloatArray, dict[str, Any] | None]:
        """Legacy MATLAB wrapper that delegates to the canonical round authority."""
        return self._register_round_orchestrated(
            fov_id=fov_id,
            round_id=round_id,
            ref_round=ref_round,
            ref_scope_3d=ref_scope_3d,
            ref_mip_clean=ref_mip_clean,
            mov_scope_3d=mov_scope_3d,
            scope_descriptor=scope_descriptor,
            strategy=self._build_round_registration_strategy(
                global_provider="matlab",
                local_provider="matlab",
            ),
        )

    def _register_round(
        self,
        *,
        fov_id: int,
        round_id: int,
        ref_round: int,
        ref_scope_3d: FloatArray,
        ref_mip_clean: FloatArray,
        mov_scope_3d: FloatArray,
        scope_descriptor: dict[str, Any],
    ) -> tuple[dict[str, Any], FloatArray, dict[str, Any] | None]:
        """Register one moving round against the reference round.

        ``ref_scope_3d`` and ``mov_scope_3d`` are already cropped to the declared
        registration scope. The returned transform dictionary always contains a
        rigid ``global_shift_3d``; local refinement may add either ``flow_2d`` for
        diagnostic 2-D methods or ``flow_3d`` for extraction-ready 3-D image
        warping. ``final_img_qc`` is a MIP for registration QC plots, not the data
        consumed by extraction.
        """
        strategy = self._build_round_registration_strategy()
        return self._register_round_orchestrated(
            fov_id=fov_id,
            round_id=round_id,
            ref_round=ref_round,
            ref_scope_3d=ref_scope_3d,
            ref_mip_clean=ref_mip_clean,
            mov_scope_3d=mov_scope_3d,
            scope_descriptor=scope_descriptor,
            strategy=strategy,
        )

    def register_fov(self, fov_id: int) -> dict[int, dict[str, Any]]:
        """Register the configured rounds from canonical clean images.

        The returned manifest keeps dense 3-D flow fields as sidecar descriptors
        until a consumer requests them. No raw image index is needed here.
        """
        base_dir = Path(self.cfg.pipeline.output.directory)
        diagnostics = RegistrationPerformanceRecorder(
            fov_id=int(fov_id),
            providers=build_registration_provider_summary(self.cfg),
        )
        previous_diagnostics = self._registration_diagnostics
        self._registration_diagnostics = diagnostics
        registration_started = diagnostics_timer_start()

        ref_round = self.reg_cfg.reference_round
        all_rounds = sorted(self.cfg.dataset.round_structure)
        run_started_at = _iso_utc_now()
        round_summary: dict[int, dict[str, str]] = {}
        backend_round_metadata: dict[int, dict[str, Any]] = {}

        print(f"\n{'=' * 60}")
        print(f"  [Registration] FOV {fov_id} | Reference: Round {ref_round}")
        print(f"{'=' * 60}")

        try:
            # --- Phase 1: Preprocess Everything ---
            ref_load_started = diagnostics_timer_start()
            ref_clean_3d = self._load_combined_clean_volume(fov_id, ref_round)
            diagnostics.record_fov_setup_timing(
                "reference_clean_volume_load",
                elapsed_ms_since(ref_load_started),
                details={
                    "round_id": int(ref_round),
                    "volume_shape_zyx": [int(value) for value in ref_clean_3d.shape],
                },
            )

            scope_started = diagnostics_timer_start()
            scope_descriptor = _build_scope_descriptor(
                ref_clean_3d, self.cfg.pipeline.scope_mode
            )
            diagnostics.record_fov_setup_timing(
                "scope_descriptor_build",
                elapsed_ms_since(scope_started),
                details={
                    "scope_mode": self.cfg.pipeline.scope_mode,
                    "scope_descriptor": scope_descriptor,
                },
            )

            ref_crop_started = diagnostics_timer_start()
            ref_scope_3d = _crop_volume_to_scope(ref_clean_3d, scope_descriptor)
            diagnostics.record_fov_setup_timing(
                "reference_scope_crop",
                elapsed_ms_since(ref_crop_started),
                details={
                    "scope_shape_zyx": [int(value) for value in ref_scope_3d.shape]
                },
            )

            ref_mip_started = diagnostics_timer_start()
            ref_mip_clean = ref_scope_3d.max(axis=0)
            diagnostics.record_fov_setup_timing(
                "reference_mip_creation",
                elapsed_ms_since(ref_mip_started),
                details={"mip_shape_yx": [int(value) for value in ref_mip_clean.shape]},
            )
            print(
                f" [Registration] Scope: {_format_scope_descriptor(scope_descriptor)}"
            )
            if (
                self.reg_cfg.local_provider == "matlab"
                and self.reg_cfg.enable_local
                and self.reg_cfg.local_method != "demons_3d"
            ):
                _ensure_supported_matlab_local_method(self.reg_cfg.local_method)

            transforms = {}

            # --- Phase 2: Register Round by Round ---
            for r_id in all_rounds:
                round_id_int = int(r_id)
                round_started_at = _iso_utc_now()
                diagnostics.start_round(
                    round_id_int,
                    is_reference_round=round_id_int == int(ref_round),
                )
                if r_id == ref_round:
                    transforms[r_id] = {
                        "global_shift_3d": np.array([0.0, 0.0, 0.0]),
                        "global_corr": 1.0,
                        "flow_2d": None,
                        "flow_3d": None,
                        "final_corr": 1.0,
                        "round_id": round_id_int,
                        "is_reference_round": True,
                    }
                    round_summary[round_id_int] = {
                        "status": "completed",
                        "start_time": round_started_at,
                        "end_time": _iso_utc_now(),
                    }
                    diagnostics.complete_round(round_id_int)
                    continue

                print(f"\n  >> Round {r_id}")

                mov_load_started = diagnostics_timer_start()
                mov_clean_3d = self._load_combined_clean_volume(fov_id, r_id)
                diagnostics.record_round_timing(
                    round_id_int,
                    "moving_clean_volume_load",
                    elapsed_ms_since(mov_load_started),
                    details={
                        "volume_shape_zyx": [int(value) for value in mov_clean_3d.shape]
                    },
                )

                mov_crop_started = diagnostics_timer_start()
                mov_scope_3d = _crop_volume_to_scope(mov_clean_3d, scope_descriptor)
                diagnostics.record_round_timing(
                    round_id_int,
                    "moving_scope_crop",
                    elapsed_ms_since(mov_crop_started),
                    details={
                        "scope_shape_zyx": [int(value) for value in mov_scope_3d.shape]
                    },
                )
                round_transform, final_img_qc, backend_metadata = self._register_round(
                    fov_id=fov_id,
                    round_id=round_id_int,
                    ref_round=int(ref_round),
                    ref_scope_3d=ref_scope_3d,
                    ref_mip_clean=ref_mip_clean,
                    mov_scope_3d=mov_scope_3d,
                    scope_descriptor=scope_descriptor,
                )

                round_transform["round_id"] = round_id_int
                if backend_metadata is not None:
                    round_transform["backend_metadata"] = backend_metadata
                self._spill_round_flow_3d(fov_id, round_id_int, round_transform)
                transforms[r_id] = round_transform
                round_summary[round_id_int] = {
                    "status": "completed",
                    "start_time": round_started_at,
                    "end_time": _iso_utc_now(),
                }
                diagnostics.complete_round(round_id_int)
                if backend_metadata is not None:
                    backend_round_metadata[round_id_int] = backend_metadata

                if self.cfg.pipeline.qc_images_enabled():
                    paths = get_fov_output_structure(base_dir, fov_id)
                    qc_dir = paths["qc"]
                    qc_started = diagnostics_timer_start()
                    mov_mip_clean = mov_scope_3d.max(axis=0)
                    save_registration_qc(
                        ref_mip_clean,
                        mov_mip_clean,
                        final_img_qc,
                        r_id,
                        simple_correlation(
                            ref_mip_clean, mov_mip_clean
                        ),  # Raw initial corr
                        float(round_transform["final_corr"]),
                        qc_dir,
                        fov_id,
                    )
                    diagnostics.record_qc_image_save(
                        round_id_int, elapsed_wall_ms=elapsed_ms_since(qc_started)
                    )

            self._annotate_transform_semantics(transforms)
            self._annotate_transform_scope(transforms, scope_descriptor)
            run_ended_at = _iso_utc_now()
            provenance_started = diagnostics_timer_start()
            provenance = self._build_provenance(
                transforms,
                round_summary,
                run_started_at,
                run_ended_at,
                backend_round_metadata=backend_round_metadata or None,
                registration_backend_details=(
                    self._get_matlab_backend().build_provenance_trace(
                        backend_round_metadata
                    )
                    if self.reg_cfg.global_provider == "matlab"
                    or self.reg_cfg.local_provider == "matlab"
                    else None
                ),
            )
            diagnostics.record_manifest_timing(
                "provenance_build", elapsed_ms_since(provenance_started)
            )

            save_started = diagnostics_timer_start()
            self._save_transforms(transforms, fov_id, provenance=provenance)
            diagnostics.record_manifest_timing(
                "save_transform_manifest",
                elapsed_ms_since(save_started),
                details={"base_dir": str(base_dir), "fov_id": int(fov_id)},
            )

            load_started = diagnostics_timer_start()
            materialized_manifest = load_transform_manifest(
                base_dir,
                fov_id,
                load_provenance=False,
                hydrate_flow_3d=False,
            )
            diagnostics.record_manifest_timing(
                "load_transform_manifest",
                elapsed_ms_since(load_started),
                details={"load_provenance": False, "hydrate_flow_3d": False},
            )

            source_stage_elapsed_wall_ms = elapsed_ms_since(registration_started)
            diagnostics_path = diagnostics.write(
                base_dir,
                source_stage_elapsed_wall_ms=source_stage_elapsed_wall_ms,
            )
            print(f" [Registration] Performance diagnostics saved: {diagnostics_path}")
            return materialized_manifest
        finally:
            self._registration_diagnostics = previous_diagnostics
