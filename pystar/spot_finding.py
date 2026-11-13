import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import KDTree
from skimage.feature import blob_dog
from skimage.morphology import local_maxima

from ._artifact_schemas import SpotTableSchema, empty_spot_table, validate_spot_table
from .extraction_utils import get_transform_scope, warp_volume_to_reference
from .io import (
    ImageLoader,
    get_fov_output_structure,
    get_matlab_stage_contract,
    load_transform_manifest,
    materialize_round_transform_entry,
)
from .matlab_engine_bootstrap import (
    MatlabSharedSessionOwner,
    merge_matlab_session_lifecycle_summaries,
    summarize_matlab_boundary_traces,
)
from .matlab_spot_finding import MATLABSpotFindingBackend
from .runtime_artifacts import is_explicit_global_only_transform
from .serialization import write_backend_metadata
from .visualization import inspect_spots_interactive

_SUPPORTED_SPOT_FINDING_PROVIDERS = ("native", "matlab")
_SUPPORTED_SPOT_FINDING_ALGORITHMS = ("spotiflow", "blob_dog", "peak_local_max")
_SPOT_FINDING_HANDLER_NAMES: dict[tuple[str, str], str] = {
    ("native", "spotiflow"): "_run_spotiflow",
    ("native", "blob_dog"): "_run_blob_dog",
    ("native", "peak_local_max"): "_run_peak_local_max",
    ("matlab", "peak_local_max"): "_run_matlab_spot_finding",
}
_SPOT_FINDING_FINAL_ALGORITHMS: dict[tuple[str, str], str] = {
    ("native", "spotiflow"): "spotiflow",
    ("native", "blob_dog"): "blob_dog",
    ("native", "peak_local_max"): "peak_local_max",
    ("matlab", "peak_local_max"): "matlab_peak_local_max",
}
_SUPPORTED_SPOT_FINDING_ROUTES = frozenset(_SPOT_FINDING_HANDLER_NAMES)


def _expected_values(values: tuple[str, ...]) -> str:
    return ", ".join(repr(value) for value in values)


def _expected_spot_finding_routes() -> str:
    return ", ".join(
        f"provider={provider!r}, algorithm={algorithm!r}"
        for provider, algorithm in sorted(_SUPPORTED_SPOT_FINDING_ROUTES)
    )


def _validate_spot_finding_string(
    value: object, *, field_name: str, expected: tuple[str, ...]
) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"{field_name} must be a string; expected one of: {_expected_values(expected)}"
        )
    if value not in expected:
        raise ValueError(
            f"Unsupported {field_name}: {value!r}. Expected one of: {_expected_values(expected)}"
        )
    return value


@dataclass(frozen=True, slots=True)
class _SpotFindingRoute:
    """Runtime-only spot-finding provider/algorithm decision."""

    provider: str
    algorithm: str
    final_algorithm: str
    handler_name: str

    @property
    def is_native(self) -> bool:
        return self.provider == "native"

    @property
    def is_matlab(self) -> bool:
        return self.provider == "matlab"


def _build_spot_finding_route(
    *, provider_value: object, algorithm_value: object
) -> _SpotFindingRoute:
    """Build the private runtime route used by ``SpotFinder`` dispatch."""

    provider = _validate_spot_finding_string(
        provider_value,
        field_name="spot_finding provider",
        expected=_SUPPORTED_SPOT_FINDING_PROVIDERS,
    )
    algorithm = _validate_spot_finding_string(
        algorithm_value,
        field_name="spot_finding algorithm",
        expected=_SUPPORTED_SPOT_FINDING_ALGORITHMS,
    )
    route_key = (provider, algorithm)
    try:
        handler_name = _SPOT_FINDING_HANDLER_NAMES[route_key]
        final_algorithm = _SPOT_FINDING_FINAL_ALGORITHMS[route_key]
    except KeyError as exc:
        message = (
            f"Unsupported spot_finding route: provider={provider!r}, algorithm={algorithm!r}. "
            f"Supported routes: {_expected_spot_finding_routes()}"
        )
        raise ValueError(message) from exc

    return _SpotFindingRoute(
        provider=provider,
        algorithm=algorithm,
        final_algorithm=final_algorithm,
        handler_name=handler_name,
    )


def _resolve_spot_finding_route(config: object) -> _SpotFindingRoute:
    """Resolve spot-finding provider/algorithm values from an experiment config."""

    spot_cfg = getattr(getattr(config, "pipeline", None), "spot_finding", None)
    return _build_spot_finding_route(
        provider_value=getattr(spot_cfg, "provider", None),
        algorithm_value=getattr(spot_cfg, "algorithm", None),
    )


def _empty_spots_dataframe() -> pd.DataFrame:
    """Return an empty spot table with the canonical numeric columns."""
    return empty_spot_table()


def _threshold_reference_value(vol_3d: NDArray[np.generic]) -> float:
    """Choose the intensity scale used by relative Max3D thresholds.

    Integer images use the physical dtype ceiling so `threshold_rel=0.1` means
    25.5 for uint8 and 6553.5 for uint16. Floating images use their observed
    maximum, which keeps notebook experiments and normalized arrays usable
    without forcing a dtype conversion.
    """
    if vol_3d.dtype == np.uint8:
        return 255.0
    if vol_3d.dtype == np.uint16:
        return 65535.0
    return float(vol_3d.max())


def _detect_max3d_regional_maxima(
    vol_3d: NDArray[np.generic],
    threshold_rel: float,
    *,
    min_distance: int,
    exclude_border: bool,
) -> pd.DataFrame:
    """Detect native Max3D spots as 26-connected regional maxima.

    The detector returns one spot per connected plateau rather than one spot per
    bright voxel. The plateau is summarized by a geometric centroid in `z, y, x`
    pixel coordinates and by the maximum voxel intensity inside that plateau.
    Native spatial filtering first removes plateaus touching the Y/X border,
    then greedily retains centroids by descending intensity (ties: z/y/x).
    Only distances strictly below min_distance are suppressed. MATLAB does
    not apply these spatial filters.
    """
    if (
        isinstance(min_distance, bool)
        or not isinstance(min_distance, (int, np.integer))
        or min_distance < 1
    ):
        raise ValueError("min_distance must be a positive integer")
    abs_thresh = threshold_rel * _threshold_reference_value(vol_3d)
    regional_max_mask = np.asarray(
        local_maxima(vol_3d, connectivity=3, allow_borders=True), dtype=bool
    )
    threshold_mask = np.asarray(np.greater(vol_3d, abs_thresh), dtype=bool)
    mask = regional_max_mask & threshold_mask
    structure = np.ones((3, 3, 3), dtype=bool)
    labeled, n_spots = cast(
        tuple[object, int], ndimage.label(mask, structure=structure)
    )

    if n_spots == 0:
        return _empty_spots_dataframe()

    indices = np.arange(1, n_spots + 1)
    if exclude_border:
        bounds = ndimage.find_objects(labeled)
        indices = np.asarray(
            [
                label_id
                for label_id, box in enumerate(bounds, start=1)
                if box is not None
                and all(
                    axis_slice.start >= min_distance
                    and axis_slice.stop <= size - min_distance
                    for axis_slice, size in zip(box[1:], vol_3d.shape[1:], strict=True)
                )
            ],
            dtype=np.int64,
        )
        if indices.size == 0:
            return _empty_spots_dataframe()
    geometric_centroids = ndimage.center_of_mass(
        mask.astype(np.uint8), labeled, indices
    )
    max_intensities = ndimage.maximum(vol_3d, labeled, indices)

    coords = np.asarray(geometric_centroids, dtype=np.float64)
    intensities = np.asarray(max_intensities, dtype=np.float32)
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0], -intensities))
    tree = KDTree(coords)
    suppressed = np.zeros(len(coords), dtype=bool)
    kept = []
    for idx in order:
        if suppressed[idx]:
            continue
        kept.append(idx)
        neighbors = np.asarray(
            tree.query_ball_point(coords[idx], min_distance), dtype=np.int64
        )
        distances = np.linalg.norm(coords[neighbors] - coords[idx], axis=1)
        suppressed[neighbors[distances < min_distance]] = True
    coords = coords[kept].astype(np.float32)
    df = pd.DataFrame({"z": coords[:, 0], "y": coords[:, 1], "x": coords[:, 2]})
    df["intensity"] = intensities[kept]
    return df


class SpotFinder:
    """Convert cleaned reference-round images into candidate spot coordinates.

    `SpotFinder` reads one clean 3D TIFF per sequencing channel from the
    canonical `clean_data/` directory and writes `spots/spots_fov_<id>.csv`.
    Spot coordinates are always `z, y, x` pixel coordinates in the reference
    round frame. The output also carries `channel`, `fov`, and `algo` columns so
    downstream extraction and QC can recover how each coordinate was produced.

    The `provider` switch is the boundary between Python-native detection and
    MATLAB-backed detection. Native algorithms run in this class; MATLAB mode
    delegates the image volume to `MATLABSpotFindingBackend` and then normalizes
    the returned table into the same PyStar schema. No provider silently falls
    back to another implementation.
    """

    def __init__(
        self, config, matlab_session_owner: MatlabSharedSessionOwner | None = None
    ):
        self.cfg = config
        self.spot_cfg = config.pipeline.spot_finding
        self.loader = ImageLoader(config)
        self._matlab_session_owner = matlab_session_owner

        # 预留模型槽位，不要在初始化时乱占显存
        self._model = None
        self._matlab_backend: MATLABSpotFindingBackend | None = None

    def close(self) -> None:
        """Release the optional MATLAB backend session owned by this finder."""
        if self._matlab_backend is None:
            return
        try:
            self._matlab_backend.close()
        finally:
            self._matlab_backend = None

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        with suppress(Exception):
            self.close()

    def _get_matlab_backend(self) -> MATLABSpotFindingBackend:
        if self._matlab_backend is None:
            self._matlab_backend = MATLABSpotFindingBackend(
                self.cfg,
                matlab_session_owner=self._matlab_session_owner,
            )
        return self._matlab_backend

    def _get_spotiflow_model(self):
        """延迟加载模型：只有真正开始挖矿时，才启动大型机械。"""
        if self._model is None:
            try:
                from spotiflow.model import (
                    Spotiflow,  # pyright: ignore[reportMissingImports]
                )

                model_name = self.spot_cfg.spotiflow.model_name
                print(f" [SpotFinder] 正在从硬盘调取 Spotiflow 模型: {model_name}...")
                self._model = Spotiflow.from_pretrained(model_name)
            except ImportError:
                print(" 错误: 未安装Spotiflow库")
                print(" 运行: pip install spotiflow")
                raise
        return self._model

    def _warp_detection_volume(
        self, volume: NDArray[np.generic], transform: dict[str, Any]
    ) -> NDArray[np.generic]:
        """Resample the selected round while preserving its intensity units."""
        transform = dict(transform)
        scope = get_transform_scope(transform)
        shape = (
            cast(tuple[int, int, int], scope["region_shape_zyx"])
            if scope is not None and scope["coverage_mode"] == "tile_local"
            else volume.shape
        )
        if transform.get("flow_3d") is None:
            flow_2d = transform.get("flow_2d")
            if isinstance(flow_2d, np.ndarray):
                # A 2-D residual is constant along Z, with no Z displacement.
                residual = np.stack((np.zeros_like(flow_2d[0]), *flow_2d))
                transform["flow_3d"] = np.broadcast_to(
                    residual[:, None, :, :], (3, *shape)
                )
                transform["flow_2d"] = None
            elif (
                not self.cfg.pipeline.registration.enable_local
                or is_explicit_global_only_transform(transform)
            ):
                # Global-only registration has an identically zero residual.
                transform["flow_3d"] = np.broadcast_to(np.float32(0), (3, *shape))
            else:
                raise ValueError(
                    "Detection round is missing its local registration field"
                )
        warped = warp_volume_to_reference(
            volume.astype(np.float32, copy=False), transform
        )
        if np.issubdtype(volume.dtype, np.integer):
            # Keep uint8/uint16 detector thresholds tied to the dtype ceiling.
            limits = np.iinfo(volume.dtype.name)
            return np.clip(np.rint(warped), limits.min, limits.max).astype(volume.dtype)
        return warped.astype(volume.dtype, copy=False)

    def find_spots_in_fov(self, fov_id: int):
        """
        Detect all sequencing-channel spots on the registration reference grid.

        Read the selected detection round from `clean_data/` and apply its
        registration transform before dispatching either detector provider.
        When it is already the registration reference round, use it directly.
        Persist canonical reference-frame coordinates to the spots CSV.
        """
        base_dir = Path(self.cfg.pipeline.output.directory)
        paths = get_fov_output_structure(base_dir, fov_id)

        ref_round = self.spot_cfg.reference_round
        # 获取所有由 'seq' 定义的通道 (通常 0,1,2,3)
        roles = self.cfg.dataset.channel_roles
        channels = sorted([c for c, role in roles.items() if role == "seq"])
        route = _resolve_spot_finding_route(self.cfg)

        print(
            f" [SpotFinding] Mining FOV {fov_id} using Clean Data (Ref Round {ref_round})..."
        )
        print(f" [SpotFinding] Target Channels: {channels}")
        print(f" [SpotFinding] Provider: {route.provider}")

        transform = None
        if ref_round != self.cfg.pipeline.registration.reference_round:
            transforms = load_transform_manifest(
                base_dir, fov_id, hydrate_flow_3d=False
            )
            transform = materialize_round_transform_entry(
                base_dir, fov_id, ref_round, transforms[ref_round]
            )
        all_spots_dfs = []
        backend_records: list[dict[str, Any]] = []

        # 用于 QC 可视化的容器 (Channel -> Image)
        qc_images = {}

        for c in channels:
            # 1. 加载 Clean Data (单通道)
            try:
                # 使用 loader 从 clean_data 目录读取
                vol = self.loader.load_clean_image(fov_id, ref_round, c)
                print(f"Data type: {vol.dtype}")
                print(f"Value range: [{vol.min():.2f}, {vol.max():.2f}]")
                print(f"Mean: {vol.mean():.2f}, Std: {vol.std():.2f}")
            except FileNotFoundError:
                print(
                    f" !!! Skip Channel {c}: Clean data not found. Run Sanitizer first!"
                )
                continue

            if transform is not None:
                vol = self._warp_detection_volume(vol, transform)

            # 3. 收集 QC 图像 (只存中间层，节省内存)
            z_mid = vol.shape[0] // 2
            qc_images[c] = (z_mid, vol[z_mid].copy())

            detection_volume = vol
            origin = (0, 0, 0)
            if transform is not None:
                scope = get_transform_scope(transform)
                if scope is not None and scope["coverage_mode"] == "tile_local":
                    origin = cast(tuple[int, int, int], scope["region_origin_zyx"])
                    shape = cast(tuple[int, int, int], scope["region_shape_zyx"])
                    detection_volume = vol[
                        tuple(
                            slice(start, start + size)
                            for start, size in zip(origin, shape, strict=True)
                        )
                    ]

            # 4. 选择算法
            df_c, backend_metadata = self._run_spot_finding_route(
                route,
                detection_volume,
                fov_id=fov_id,
                round_id=ref_round,
                channel_id=c,
            )
            df_c[["z", "y", "x"]] = df_c[["z", "y", "x"]].astype(
                np.float32
            ) + np.asarray(origin, dtype=np.float32)
            if isinstance(backend_metadata, dict):
                backend_records.append(backend_metadata)

            # 5.标签注入
            df_c["channel"] = c
            all_spots_dfs.append(df_c)
            print(f"   > Channel {c}: found {len(df_c)} spots")

        # 4. 合并结果
        if not all_spots_dfs:
            empty_df = empty_spot_table(extra_columns=("channel", "fov", "algo"))
            empty_df["fov"] = pd.Series(dtype=np.int64)
            empty_df["algo"] = pd.Series(dtype=object)
            out_csv = paths["spots"] / f"spots_fov_{fov_id}.csv"
            validated_empty_df = validate_spot_table(
                empty_df,
                fov_id=fov_id,
                path=out_csv,
                context="spot save",
            )
            validated_empty_df.to_csv(out_csv, index=False)
            if route.is_matlab and backend_records:
                boundary_traces = [
                    trace
                    for record in backend_records
                    if isinstance(record, dict)
                    for trace in [record.get("boundary_instrumentation")]
                    if isinstance(trace, dict)
                ]
                session_summaries = [
                    summary
                    for record in backend_records
                    if isinstance(record, dict)
                    for summary in [record.get("session_lifecycle_summary")]
                    if isinstance(summary, dict)
                ]
                write_backend_metadata(
                    paths["qc"] / f"spot_finding_backend_fov_{fov_id}.json",
                    {
                        "provider": route.provider,
                        "matlab_stage_contract": get_matlab_stage_contract(
                            self.cfg, "spot_finding"
                        ),
                        "fov_id": int(fov_id),
                        "reference_round": int(ref_round),
                        "algorithm": route.final_algorithm,
                        "channel_results": backend_records,
                        "boundary_instrumentation_summary": summarize_matlab_boundary_traces(
                            boundary_traces
                        )
                        if boundary_traces
                        else None,
                        "session_lifecycle_summary": merge_matlab_session_lifecycle_summaries(
                            session_summaries
                        )
                        if session_summaries
                        else None,
                    },
                )
            print(" [SpotFinding] No spots found in any channel!")
            return validated_empty_df

        df = pd.concat(all_spots_dfs, ignore_index=True)

        # 注入元数据
        df["fov"] = fov_id
        df["algo"] = route.final_algorithm
        df = validate_spot_table(
            df,
            fov_id=fov_id,
            path=paths["spots"] / f"spots_fov_{fov_id}.csv",
            context="spot save",
        )

        # 固化结果
        out_csv = paths["spots"] / f"spots_fov_{fov_id}.csv"
        persistence_started = time.perf_counter()
        df.to_csv(out_csv, index=False)
        if route.is_matlab and backend_records:
            boundary_traces = [
                trace
                for record in backend_records
                if isinstance(record, dict)
                for trace in [record.get("boundary_instrumentation")]
                if isinstance(trace, dict)
            ]
            session_summaries = [
                summary
                for record in backend_records
                if isinstance(record, dict)
                for summary in [record.get("session_lifecycle_summary")]
                if isinstance(summary, dict)
            ]
            boundary_summary = (
                summarize_matlab_boundary_traces(boundary_traces)
                if boundary_traces
                else None
            )
            persistence_ms = round(
                (time.perf_counter() - persistence_started) * 1000.0, 3
            )
            if boundary_summary is not None:
                boundary_summary["fov_canonical_persistence_ms"] = persistence_ms
            write_backend_metadata(
                paths["qc"] / f"spot_finding_backend_fov_{fov_id}.json",
                {
                    "provider": route.provider,
                    "matlab_stage_contract": get_matlab_stage_contract(
                        self.cfg, "spot_finding"
                    ),
                    "fov_id": int(fov_id),
                    "reference_round": int(ref_round),
                    "algorithm": route.final_algorithm,
                    "channel_results": backend_records,
                    "boundary_instrumentation_summary": boundary_summary,
                    "session_lifecycle_summary": merge_matlab_session_lifecycle_summaries(
                        session_summaries
                    )
                    if session_summaries
                    else None,
                },
            )
        print(
            f" [SpotFinding] Finished. Total: {len(df)} spots. Saved to {out_csv.name}"
        )

        if self.cfg.pipeline.qc_images_enabled():
            qc_dir = paths["qc"]

            # 构造一个伪 4D 数组 (C, 1, H, W)
            h, w = list(qc_images.values())[0][1].shape
            viz_stack = np.zeros((len(channels), 1, h, w), dtype=np.float32)
            z_origins = [0] * len(channels)

            for idx, c in enumerate(channels):
                if c in qc_images:
                    z_origins[idx], viz_stack[idx, 0, :, :] = qc_images[c]
            inspect_spots_interactive(
                viz_stack,
                df,
                z_plane=0,
                z_origins=z_origins,
                roi_size=128,
                output_path=qc_dir / f"spot_finding_qc_fov_{fov_id}.png",
            )

        return df

    def _run_spot_finding_route(
        self,
        route: _SpotFindingRoute,
        vol_3d: NDArray[np.generic],
        *,
        fov_id: int,
        round_id: int,
        channel_id: int,
    ) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        """Run the handler selected by a validated private route."""

        handler = cast(
            Callable[..., object] | None, getattr(self, route.handler_name, None)
        )
        if not callable(handler):
            message = (
                "Spot-finding route resolved to missing handler "
                f"{route.handler_name!r} for provider={route.provider!r}, algorithm={route.algorithm!r}"
            )
            raise ValueError(message)
        if route.is_matlab:
            matlab_result = handler(
                vol_3d,
                fov_id=fov_id,
                round_id=round_id,
                channel_id=channel_id,
            )
            return cast(tuple[pd.DataFrame, dict[str, Any] | None], matlab_result)

        native_result = handler(vol_3d)
        return cast(pd.DataFrame, native_result), None

    def _run_matlab_spot_finding(
        self,
        vol_3d: NDArray[np.generic],
        *,
        fov_id: int,
        round_id: int,
        channel_id: int,
    ) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        """Run MATLAB-backed spot finding and normalize the backend result."""

        result = self._get_matlab_backend().find_spots(
            vol_3d,
            fov_id=fov_id,
            round_id=round_id,
            channel_id=channel_id,
        )
        return result["spots"].copy(), result.get("backend_metadata")

    def _run_spotiflow(self, vol_3d):
        """Run Spotiflow on one 3D volume and normalize its coordinate table."""
        model = self._get_spotiflow_model()
        params = self.spot_cfg.spotiflow

        print(f" [Spotiflow] 正在预测，概率阈值: {params.prob_thresh}")
        # Spotiflow 的 predict 非常简洁，直接返回亚像素坐标
        coords, details = model.predict(
            vol_3d, prob_thresh=params.prob_thresh, subpix=True
        )

        # 修正：维度自适应 (Good Taste: 消除特殊情况)
        # 无论返回 (N, 3) 还是 (N, 2)，这里的逻辑都能跑
        ndim = coords.shape[1]
        cols = ["z", "y", "x"][-ndim:]  # 自动取后N个标签

        df = pd.DataFrame({col: coords[:, idx] for idx, col in enumerate(cols)})

        # 修正：防御性地获取 details
        # 有些版本返回对象，有些可能是字典，我们做一个简单的兼容处理
        # (假设这里它是对象，和你的原始代码一致，但请在运行时确认)
        if hasattr(details, "intens"):
            df["intensity"] = details.intens
            df["prob"] = details.prob
        else:
            # 如果是字典的情况
            df["intensity"] = details.get("intens", 0)
            df["prob"] = details.get("prob", 0)

        return df

    def _run_blob_dog(self, vol_3d):
        """Run Difference-of-Gaussians blob detection on one 3D volume."""
        params = self.spot_cfg.blob_dog
        blobs = blob_dog(
            vol_3d,
            min_sigma=params.min_sigma,
            max_sigma=params.max_sigma,
            threshold=params.threshold,
            overlap=params.overlap,
        )
        if blobs.shape[1] == 4:
            cols = ["z", "y", "x", "sigma"]
        elif blobs.shape[1] == 6:
            cols = ["z", "y", "x", "sigma_z", "sigma_y", "sigma_x"]
        else:
            # 万一以后有更奇怪的输出，直接按索引给个默认列名，而不是崩溃
            cols = [f"col_{i}" for i in range(blobs.shape[1])]

        df = pd.DataFrame({col: blobs[:, idx] for idx, col in enumerate(cols)})
        schema = SpotTableSchema()
        if all(column in df.columns for column in schema.required_columns):
            return df

        if not all(column in df.columns for column in ("z", "y", "x")):
            raise ValueError(
                "blob_dog output cannot be normalized to the canonical spot schema because it lacks z/y/x coordinates"
            )

        coords_zyx = np.rint(df[["z", "y", "x"]].to_numpy(dtype=np.float32)).astype(
            np.int64
        )
        z_max, y_max, x_max = vol_3d.shape
        coords_zyx[:, 0] = np.clip(coords_zyx[:, 0], 0, z_max - 1)
        coords_zyx[:, 1] = np.clip(coords_zyx[:, 1], 0, y_max - 1)
        coords_zyx[:, 2] = np.clip(coords_zyx[:, 2], 0, x_max - 1)
        df["intensity"] = vol_3d[
            coords_zyx[:, 0], coords_zyx[:, 1], coords_zyx[:, 2]
        ].astype(np.float32)
        return df

    def _run_peak_local_max(self, vol_3d):
        """Run the native Max3D regional-maxima baseline on one 3D volume."""
        params = self.spot_cfg.peak_local_max
        return _detect_max3d_regional_maxima(
            vol_3d,
            params.threshold_rel,
            min_distance=params.min_distance,
            exclude_border=params.exclude_border,
        )


def _run_algo_on_channels(vol, run_fn):
    """
    Run a notebook helper on either a single 3D volume or a channel stack.

    Input may be `(z, y, x)` or `(channel, z, y, x)`. The returned table always
    includes a `channel` column, even for single-volume input, so ad-hoc
    notebooks have the same shape as pipeline spot tables.
    """
    # 1. 维度归一化
    if vol.ndim == 3:
        # (Z, Y, X) -> (1, Z, Y, X)
        vol_4d = vol[np.newaxis, ...]
    elif vol.ndim == 4:
        # (C, Z, Y, X)
        vol_4d = vol
    else:
        raise ValueError(f"Input must be 3D or 4D, got {vol.ndim}D")

    all_dfs = []
    n_ch = vol_4d.shape[0]

    # 2. 遍历通道
    for c in range(n_ch):
        # 提取单通道 3D 数据
        vol_3d = vol_4d[c]

        # 运行具体的算法函数
        df = run_fn(vol_3d)

        # 注入 Channel ID (这在 Notebook 调试多通道时至关重要)
        df["channel"] = c
        all_dfs.append(df)

    # 3. 合并
    return pd.concat(all_dfs, ignore_index=True)


def detect_spots_max3d(vol_3d, threshold=0.05, min_dist=3, exclude_border=True):
    """
    Notebook helper for native Max3D regional-maxima detection.

    Pass an in-memory `(z, y, x)` volume or `(channel, z, y, x)` stack and get a
    `z, y, x, channel` table back. `min_dist` is the minimum Euclidean
    centroid distance in pixels. With `exclude_border`, discard whole plateaus
    touching the first or last `min_dist` pixels of Y or X; Z faces are kept.
    """

    def _logic(vol_3d):
        df = _detect_max3d_regional_maxima(
            vol_3d, threshold, min_distance=min_dist, exclude_border=exclude_border
        )
        return df[["z", "y", "x"]]

    return _run_algo_on_channels(vol_3d, _logic)


def detect_spots_blob_dog(
    vol_3d, min_sigma=(0.5, 0.5, 0.5), max_sigma=3, threshold=0.05, overlap=0.5
):
    """
    Notebook helper for DoG spot detection on a volume or channel stack.

    Sigma values are passed straight to `blob_dog`; anisotropic 3D sigmas may be
    supplied as three-element tuples when z resolution differs from xy.
    """

    def _logic(vol_3d):
        blobs = blob_dog(
            vol_3d,
            min_sigma=min_sigma,
            max_sigma=max_sigma,
            threshold=threshold,
            overlap=overlap,
        )
        if blobs.shape[1] == 4:
            cols = ["z", "y", "x", "sigma"]
        elif blobs.shape[1] == 6:
            cols = ["z", "y", "x", "sigma_z", "sigma_y", "sigma_x"]
        else:
            cols = [f"col_{i}" for i in range(blobs.shape[1])]

        return pd.DataFrame({col: blobs[:, idx] for idx, col in enumerate(cols)})

    return _run_algo_on_channels(vol_3d, _logic)


def detect_spots_spotiflow(vol_3d, model_name="general", prob_thresh=0.5, use_gpu=True):
    """
    Notebook helper for running a Spotiflow pretrained model.

    This helper loads the model immediately and is intended for interactive
    experiments, not for pipeline-scale batch execution. The pipeline class
    lazy-loads the model instead.
    """
    try:
        from spotiflow.model import Spotiflow  # pyright: ignore[reportMissingImports]
    except ImportError:
        print(" 错误: 未安装Spotiflow库")
        print(" 运行: pip install spotiflow")
        raise

    print(f" [Spotiflow] 正在加载模型: {model_name}...")
    model = Spotiflow.from_pretrained(model_name)

    def _logic(vol_3d):
        print(f" [Spotiflow] 正在预测，概率阈值: {prob_thresh}")
        coords, details = model.predict(vol_3d, prob_thresh=prob_thresh, subpix=True)

        ndim = coords.shape[1]
        cols = ["z", "y", "x"][-ndim:]

        df = pd.DataFrame({col: coords[:, idx] for idx, col in enumerate(cols)})

        if hasattr(details, "intens"):
            df["intensity"] = details.intens
            df["prob"] = details.prob
        else:
            df["intensity"] = details.get("intens", 0)
            df["prob"] = details.get("prob", 0)

        return df

    return _run_algo_on_channels(vol_3d, _logic)
