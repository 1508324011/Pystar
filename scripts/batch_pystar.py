from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

# 确保能找到 pystar 包
sys.path.append(str(Path(__file__).resolve().parents[1]))

from pystar._performance_telemetry import (
        record_stage_timing,
        utc_now_iso,
        write_performance_telemetry,
)
from pystar._sample_worker_context import resolve_sample_worker_input
from pystar._stage_contracts import get_stage_spec
from pystar.decoding import Decoder
from pystar.infrastructure import ExperimentConfig, load_config
from pystar.io import get_fov_output_structure
from pystar.matlab_engine_bootstrap import (
        MatlabSharedSessionOwner,
        should_use_shared_matlab_session,
)
from pystar.mining import SignalMiner
from pystar.preprocessing import (
        DataSanitizer,
)
from pystar.registration import RegistrationEngine
from pystar.sample_scheduler import (
        SamplePreflightError,
)
from pystar.spot_finding import SpotFinder


def log_stage_start(logger: logging.Logger, stage_id: str) -> None:
        """Render the canonical stage label without changing runner control flow."""

        stage = get_stage_spec(stage_id)
        logger.info(f">>> Stage {stage.order_index}: {stage.display_label}...")


def setup_logger(fov_id: int, output_dir_base: str | Path) -> logging.Logger:
        """
        让每个 Job 自己管理自己的日志文件，而不是全部堆在 Slurm 的 error log 里。
        """
        # 复用 io.py 里的逻辑获取标准路径
        dirs = get_fov_output_structure(Path(output_dir_base), fov_id)
        log_dir = dirs["root"].parent / "log"  # 根据你的目录结构调整: PositionX/log
        log_dir.mkdir(parents=True, exist_ok=True)

        log_file = log_dir / f"pystar_fov_{fov_id}.log"

        # 配置 Logger
        logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s | %(levelname)s | %(message)s",
                handlers=[
                        logging.FileHandler(log_file, mode="w"),  # 每次覆盖，保持干净
                        logging.StreamHandler(sys.stdout),  # 同时输出到 Slurm out
                ],
        )
        return logging.getLogger(__name__)


def main() -> None:
        parser = argparse.ArgumentParser(description="PyStar Worker Node")
        _ = parser.add_argument(
                "--config", required=True, help="Path to experiment_config.yaml"
        )
        # Slurm Array ID 是从 1 开始的，我们在内部把它转为 List Index
        _ = parser.add_argument(
                "--task_id",
                required=True,
                type=int,
                help="Slurm Array Task ID (1-based)",
        )
        _ = parser.add_argument(
                "--sample", required=False, help="Run one declared sample locally"
        )
        args = parser.parse_args()
        config_path = args.config
        task_id = int(args.task_id)
        sample_id = args.sample

        # 1. 加载配置
        try:
                cfg: ExperimentConfig = load_config(config_path)
        except Exception as e:
                print(f"FATAL: Config load failed: {e}")
                sys.exit(1)

        try:
                worker_input = resolve_sample_worker_input(cfg, task_id, sample_id)
        except (ValueError, SamplePreflightError) as e:
                print(f"FATAL: {e}")
                sys.exit(1)

        current_task = worker_input.task
        total_jobs = worker_input.total_tasks
        preprocessing_context = worker_input.preprocessing_context
        current_fov = int(current_task.fov_id)

        # 3. 初始化日志
        logger = setup_logger(current_fov, cfg.pipeline.output.directory)
        logger.info(f"{'=' * 40}")
        logger.info(" PyStar Worker Started")
        logger.info(f" Task ID: {task_id} / {total_jobs}")
        logger.info(f" Sample: {current_task.sample_id}")
        logger.info(f" Target FOV: {current_fov}")
        logger.info(f"{'=' * 40}")

        start_time_global = time.time()
        run_started_at_utc = utc_now_iso()
        stage_timings: list[dict[str, object]] = []

        try:
                matlab_session_owner_cm = nullcontext(None)
                if should_use_shared_matlab_session(cfg):
                        matlab_session_owner_cm = MatlabSharedSessionOwner.from_config(cfg, fov_id=current_fov)  # fmt: skip

                with matlab_session_owner_cm as matlab_session_owner:
                        # === Stage 1: Preprocessing ===
                        t0 = time.time()
                        log_stage_start(logger, "preprocessing")
                        if preprocessing_context is None:
                                sanitizer = DataSanitizer(cfg, matlab_session_owner=matlab_session_owner)  # fmt: skip
                        else:
                                sanitizer = DataSanitizer(
                                        cfg,
                                        matlab_session_owner=matlab_session_owner,
                                        preprocessing_context=preprocessing_context,
                                )
                        _ = sanitizer.sanitize_fov(current_fov)
                        elapsed_ms = (time.time() - t0) * 1000.0
                        stage_timings.append(
                                record_stage_timing("preprocessing", elapsed_ms)
                        )
                        logger.info(f"    Done in {elapsed_ms / 1000.0:.2f}s")

                        # === Stage 2: Registration ===
                        t0 = time.time()
                        log_stage_start(logger, "registration")
                        reg_engine = RegistrationEngine(cfg, matlab_session_owner=matlab_session_owner)  # fmt: skip
                        _ = reg_engine.register_fov(current_fov)
                        elapsed_ms = (time.time() - t0) * 1000.0
                        stage_timings.append(
                                record_stage_timing("registration", elapsed_ms)
                        )
                        logger.info(f"    Done in {elapsed_ms / 1000.0:.2f}s")

                        # === Stage 3: Spot Finding ===
                        t0 = time.time()
                        log_stage_start(logger, "spot_finding")
                        finder = SpotFinder(
                                cfg, matlab_session_owner=matlab_session_owner
                        )
                        _ = finder.find_spots_in_fov(current_fov)
                        elapsed_ms = (time.time() - t0) * 1000.0
                        stage_timings.append(
                                record_stage_timing("spot_finding", elapsed_ms)
                        )
                        logger.info(f"    Done in {elapsed_ms / 1000.0:.2f}s")

                        # === Stage 4: Mining ===
                        t0 = time.time()
                        log_stage_start(logger, "signal_extraction")
                        miner = SignalMiner(
                                cfg, matlab_session_owner=matlab_session_owner
                        )
                        _ = miner.mine_fov(current_fov)
                        elapsed_ms = (time.time() - t0) * 1000.0
                        stage_timings.append(
                                record_stage_timing("signal_extraction", elapsed_ms)
                        )
                        logger.info(f"    Done in {elapsed_ms / 1000.0:.2f}s")

                        # === Stage 5: Decoding ===
                        t0 = time.time()
                        log_stage_start(logger, "decoding")
                        decoder = Decoder(cfg)
                        _ = decoder.decode_fov(current_fov)
                        elapsed_ms = (time.time() - t0) * 1000.0
                        stage_timings.append(
                                record_stage_timing("decoding", elapsed_ms)
                        )
                        logger.info(f"    Done in {elapsed_ms / 1000.0:.2f}s")

                total_time = time.time() - start_time_global
                telemetry_path = write_performance_telemetry(
                        config=cfg,
                        fov_id=current_fov,
                        stage_timings=stage_timings,
                        run_started_at_utc=run_started_at_utc,
                        run_finished_at_utc=utc_now_iso(),
                        total_elapsed_ms=total_time * 1000.0,
                        require_completed_outputs=True,
                )
                logger.info(f"{'=' * 40}")
                logger.info(f" SUCCESS: FOV {current_fov} processing complete.")
                logger.info(f" Total Time: {total_time / 60:.2f} minutes")
                logger.info(f" Performance telemetry: {telemetry_path}")
                logger.info(f"{'=' * 40}")

        except Exception:
                logger.error(f"CRITICAL FAILURE on FOV {current_fov}")
                logger.error(traceback.format_exc())
                sys.exit(1)


if __name__ == "__main__":
        main()
