#!/bin/bash

# =================================================================
# 提交计算节点 preparation/controller job，再由它提交动态 worker array
# 用法: bash run_pystar.sh [config_path] [--sample sample_id] [--recalibrate]
#
# 注意：这是 SLURM 集群提交模板，不是通用本地运行脚本。
# 使用前请按你的集群修改 partition、qos、time、Batch_FOV、
# CPUS_PER_FOV、MATLAB_LOCAL_WORKERS 等资源设置。
# 本地单 FOV smoke test 请直接调用：
#   pixi run --manifest-path env/pixi.toml -e pystar \
#     python scripts/batch_pystar.py --config my_config.yaml --task_id 1
# =================================================================

set -euo pipefail

CONFIG_FILE="config/experiment_config.yaml"
SAMPLE_ID=""
RECALIBRATE=0
CONFIG_EXPLICIT=0
CALIBRATION_CPUS_PER_TASK=1
CALIBRATION_POSITIONS_PER_SHARD=1
CALIBRATION_MAX_CONCURRENT_PER_SAMPLE=4
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

require_positive_integer() {
    local name="$1"
    local value="$2"
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: $name must be a positive integer"
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            echo "Usage: bash scripts/run_pystar.sh [config_path] [--sample sample_id] [--recalibrate]"
            exit 0
            ;;
        --sample)
            if [[ $# -lt 2 ]]; then
                echo "Error: --sample requires a sample_id"
                exit 1
            fi
            SAMPLE_ID="$2"
            shift 2
            ;;
        --recalibrate)
            RECALIBRATE=1
            shift
            ;;
        --calibration-cpus-per-task|--calibration-positions-per-shard|--calibration-max-concurrent-per-sample)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires a value"
                exit 1
            fi
            require_positive_integer "$1" "$2"
            case "$1" in
                --calibration-cpus-per-task) CALIBRATION_CPUS_PER_TASK="$2" ;;
                --calibration-positions-per-shard) CALIBRATION_POSITIONS_PER_SHARD="$2" ;;
                --calibration-max-concurrent-per-sample) CALIBRATION_MAX_CONCURRENT_PER_SAMPLE="$2" ;;
            esac
            shift 2
            ;;
        -* )
            echo "Error: Unknown option: $1"
            exit 1
            ;;
        * )
            if [ "$CONFIG_EXPLICIT" -eq "1" ]; then
                echo "Error: Only one config path may be provided"
                exit 1
            fi
            CONFIG_FILE="$1"
            CONFIG_EXPLICIT=1
            shift
            ;;
    esac
done

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found at $CONFIG_FILE"
    exit 1
fi
CONFIG_FILE="$(cd "$(dirname "$CONFIG_FILE")" && pwd)/$(basename "$CONFIG_FILE")"

echo "--- PyStar Launcher ---"
echo "Reading config: $CONFIG_FILE"

# -----------------------------------------------------------------
# Resource model A: one MATLAB local tile worker consumes one CPU.
#
# These numbers must be treated as one resource contract:
#   CPUS_PER_FOV
#       Slurm CPUs allocated to one Position/FOV array task.
#   MATLAB_LOCAL_WORKERS
#       The intended value for YAML:
#         pipeline.registration.matlab_local_parallel.workers
#       when MATLAB local process_parallel is enabled.
#   Batch_FOV
#       Maximum number of FOV array tasks allowed to run concurrently.
#
# Model A invariant:
#   MATLAB_LOCAL_WORKERS <= CPUS_PER_FOV
#   Normally use MATLAB_LOCAL_WORKERS == CPUS_PER_FOV.
#
# Thread invariant:
#   OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1
#   because each MATLAB local worker is already a process-level worker.
#   Do NOT also give every worker CPUS_PER_FOV BLAS/OpenMP threads; that
#   creates workers * threads oversubscription inside one Slurm allocation.
#
# Cluster pressure estimate when MATLAB local parallel is enabled:
#   max concurrent MATLAB local worker processes/sessions
#     ~= Batch_FOV * MATLAB_LOCAL_WORKERS
#   Example: Batch_FOV=128 and MATLAB_LOCAL_WORKERS=4 can create up to
#   512 concurrent MATLAB worker processes/sessions. Reduce Batch_FOV if
#   licenses, memory, filesystem I/O, or MATLAB startup pressure cannot
#   tolerate that.
#
# If pipeline.registration.matlab_local_parallel.enabled is false, PyStar
# does not start the Stage18D MATLAB local worker pool; MATLAB_LOCAL_WORKERS
# is then only the intended value to keep beside the config when enabling it.
# -----------------------------------------------------------------
CPUS_PER_FOV=4
MATLAB_LOCAL_WORKERS=4
Batch_FOV=128

MAX_MATLAB_LOCAL_WORKERS=$((Batch_FOV * MATLAB_LOCAL_WORKERS))

echo "Resource model: Model A, one MATLAB local worker per CPU."
echo "CPUS_PER_FOV=$CPUS_PER_FOV"
echo "MATLAB_LOCAL_WORKERS=$MATLAB_LOCAL_WORKERS"
echo "Batch_FOV=$Batch_FOV"
echo "Max concurrent MATLAB local workers if enabled: $MAX_MATLAB_LOCAL_WORKERS"
mkdir -p logs/pystar

PREPARATION_ARGS=(
    --config "$CONFIG_FILE"
    --cpus-per-fov "$CPUS_PER_FOV"
    --matlab-local-workers "$MATLAB_LOCAL_WORKERS"
    --batch-fov "$Batch_FOV"
    --calibration-cpus-per-task "$CALIBRATION_CPUS_PER_TASK"
    --calibration-positions-per-shard "$CALIBRATION_POSITIONS_PER_SHARD"
    --calibration-max-concurrent-per-sample "$CALIBRATION_MAX_CONCURRENT_PER_SAMPLE"
)
if [ -n "$SAMPLE_ID" ]; then
    PREPARATION_ARGS+=(--sample "$SAMPLE_ID")
fi
if [ "$RECALIBRATE" -eq "1" ]; then
    PREPARATION_ARGS+=(--recalibrate)
fi
printf -v PREPARATION_COMMAND '%q ' bash scripts/prepare_pystar_slurm.sh "${PREPARATION_ARGS[@]}"

if ! PREPARATION_JOB_OUTPUT=$(sbatch --parsable --kill-on-invalid-dep=yes << EOF
#!/bin/bash
#SBATCH -J pystar_prepare
#SBATCH -o logs/pystar/%x.%j.out
#SBATCH -e logs/pystar/%x.%j.err
#SBATCH -p C64M512G
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS_PER_FOV}
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --export=ALL

cd $(printf '%q' "$REPO_ROOT")
exec ${PREPARATION_COMMAND}
EOF
); then
    echo "Error: Failed to submit the Slurm preparation job."
    exit 1
fi

PREPARATION_JOB_ID="${PREPARATION_JOB_OUTPUT%%;*}"
if [[ ! "$PREPARATION_JOB_ID" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: Slurm returned an unusable preparation job ID: $PREPARATION_JOB_OUTPUT"
    exit 1
fi

echo "PREPARATION_JOB_ID=$PREPARATION_JOB_ID"
echo "Preparation runs sample/codebook preflight on a compute node, then submits the worker array."
echo "Monitor with: squeue -j $PREPARATION_JOB_ID"
