#!/bin/bash

set -euo pipefail

CONFIG_FILE=""
SAMPLE_ID=""
CPUS_PER_FOV=""
MATLAB_LOCAL_WORKERS=""
Batch_FOV=""
CALIBRATION_CPUS_PER_TASK=""
CALIBRATION_POSITIONS_PER_SHARD=""
CALIBRATION_MAX_CONCURRENT_PER_SAMPLE=""
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PIXIRUN=(pixi run --manifest-path env/pixi.toml -e pystar)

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
    --config | --cpus-per-fov | --matlab-local-workers | --batch-fov | --calibration-cpus-per-task | --calibration-positions-per-shard | --calibration-max-concurrent-per-sample)
        if [[ $# -lt 2 ]]; then
            echo "Error: $1 requires a value"
            exit 1
        fi
        case "$1" in
        --config) CONFIG_FILE="$2" ;;
        --cpus-per-fov) CPUS_PER_FOV="$2" ;;
        --matlab-local-workers) MATLAB_LOCAL_WORKERS="$2" ;;
        --batch-fov) Batch_FOV="$2" ;;
        --calibration-cpus-per-task) CALIBRATION_CPUS_PER_TASK="$2" ;;
        --calibration-positions-per-shard) CALIBRATION_POSITIONS_PER_SHARD="$2" ;;
        --calibration-max-concurrent-per-sample) CALIBRATION_MAX_CONCURRENT_PER_SAMPLE="$2" ;;
        esac
        shift 2
        ;;
    --sample)
        if [[ $# -lt 2 ]]; then
            echo "Error: --sample requires a sample_id"
            exit 1
        fi
        SAMPLE_ID="$2"
        shift 2
        ;;
    *)
        echo "Error: Unknown option: $1"
        exit 1
        ;;
    esac
done

if [[ -z "$CONFIG_FILE" || -z "$CPUS_PER_FOV" || -z "$MATLAB_LOCAL_WORKERS" || -z "$Batch_FOV" || -z "$CALIBRATION_CPUS_PER_TASK" || -z "$CALIBRATION_POSITIONS_PER_SHARD" || -z "$CALIBRATION_MAX_CONCURRENT_PER_SAMPLE" ]]; then
    echo "Error: --config, --cpus-per-fov, --matlab-local-workers, --batch-fov, and calibration controls are required"
    exit 1
fi
require_positive_integer "--cpus-per-fov" "$CPUS_PER_FOV"
require_positive_integer "--matlab-local-workers" "$MATLAB_LOCAL_WORKERS"
require_positive_integer "--batch-fov" "$Batch_FOV"
require_positive_integer "--calibration-cpus-per-task" "$CALIBRATION_CPUS_PER_TASK"
require_positive_integer "--calibration-positions-per-shard" "$CALIBRATION_POSITIONS_PER_SHARD"
require_positive_integer "--calibration-max-concurrent-per-sample" "$CALIBRATION_MAX_CONCURRENT_PER_SAMPLE"
if [ "$MATLAB_LOCAL_WORKERS" -gt "$CPUS_PER_FOV" ]; then
    echo "Error: MATLAB_LOCAL_WORKERS ($MATLAB_LOCAL_WORKERS) must be <= CPUS_PER_FOV ($CPUS_PER_FOV)."
    exit 1
fi
if [[ ! "${SLURM_JOB_ID:-}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: prepare_pystar_slurm.sh must run inside a Slurm allocation"
    exit 1
fi

quote_args() {
    local quoted=""
    local arg=""
    local output=""
    for arg in "$@"; do
        printf -v quoted '%q' "$arg"
        output+=" $quoted"
    done
    printf '%s' "$output"
}

submit_job() {
    local description="$1"
    shift
    local output=""
    local job_id=""
    if ! output=$(sbatch --parsable "$@" --kill-on-invalid-dep=yes); then
        echo "Error: Failed to submit the Slurm $description." >&2
        return 1
    fi
    if [[ "$output" == *$'\n'* || ! "$output" =~ ^[1-9][0-9]*(\;[A-Za-z0-9_.-]+)?$ ]]; then
        echo "Error: Slurm returned an unusable $description job ID: $output" >&2
        return 1
    fi
    job_id="${output%%;*}"
    printf '%s' "$job_id"
}

submit_sample_cleanup_job() {
    local sample_id="$1"
    local dependency="$2"
    local cleanup_command=""
    cleanup_command="pixi run --manifest-path env/pixi.toml -e pystar python scripts/sample_calibration_jobs.py cleanup$(quote_args --config "$CONFIG_FILE" --sample "$sample_id" --invocation-id "$INVOCATION_ID")"
    submit_job "sample calibration cleanup" --dependency="$dependency" <<EOF
#!/bin/bash
#SBATCH -J pystar_calib_clean
#SBATCH -o logs/pystar/%x.%j.out
#SBATCH -e logs/pystar/%x.%j.err
#SBATCH -p C64M512G
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --export=ALL

cd $(printf '%q' "$REPO_ROOT")
${cleanup_command}
EOF
}

cd "$REPO_ROOT"
mkdir -p logs/pystar
MATLAB_PARALLEL_INFO=$(
    "${PIXIRUN[@]}" python - "$CONFIG_FILE" <<'PY'
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as config_file:
    data = yaml.safe_load(config_file) or {}
registration = ((data.get("pipeline") or {}).get("registration") or {})
parallel = registration.get("matlab_local_parallel") or {}
raw_enabled = parallel.get("enabled", False)
enabled = raw_enabled.strip().lower() in {"1", "true", "yes", "on"} if isinstance(raw_enabled, str) else bool(raw_enabled)
print(f"{1 if enabled else 0} {int(parallel.get('workers', 2))}")
PY
)
read -r CONFIG_MATLAB_PARALLEL_ENABLED CONFIG_MATLAB_LOCAL_WORKERS <<<"$MATLAB_PARALLEL_INFO"
if [ "$CONFIG_MATLAB_PARALLEL_ENABLED" -eq "1" ] && [ "$CONFIG_MATLAB_LOCAL_WORKERS" -ne "$MATLAB_LOCAL_WORKERS" ]; then
    echo "Error: YAML matlab_local_parallel.workers ($CONFIG_MATLAB_LOCAL_WORKERS) does not match MATLAB_LOCAL_WORKERS ($MATLAB_LOCAL_WORKERS)."
    exit 1
fi

INVOCATION_ID="slurm-${SLURM_JOB_ID}"
PLAN_ARGS=(
    plan
    --config "$CONFIG_FILE"
    --invocation-id "$INVOCATION_ID"
    --positions-per-shard "$CALIBRATION_POSITIONS_PER_SHARD"
)
WORKER_EXTRA_ARGS=()
if [ -n "$SAMPLE_ID" ]; then
    PLAN_ARGS+=(--sample "$SAMPLE_ID")
    WORKER_EXTRA_ARGS+=(--sample "$SAMPLE_ID")
fi

if ! PLAN_OUTPUT=$("${PIXIRUN[@]}" python scripts/sample_calibration_jobs.py "${PLAN_ARGS[@]}"); then
    echo "Error: sample calibration planner failed."
    exit 1
fi

PLAN_SCOPE=""
NUM_JOBS=""
PLAN_SAMPLE_COUNT=""
PLAN_RECORDS=0
SAMPLE_IDS=()
SAMPLE_TASK_COUNTS=()
SAMPLE_SHARD_COUNTS=()
while IFS=$'\t' read -r record field1 field2 field3 field4 extra; do
    if [ -z "$record" ]; then
        echo "Error: sample calibration planner emitted an empty TSV line."
        exit 1
    fi
    case "$record" in
    PLAN)
        if [[ -n "$extra" || "$field1" != "1" || ! "$field2" =~ ^(none|position|sample)$ || ! "$field3" =~ ^[1-9][0-9]*$ || ! "$field4" =~ ^[1-9][0-9]*$ || "$PLAN_RECORDS" -ne 0 ]]; then
            echo "Error: malformed sample calibration PLAN line."
            exit 1
        fi
        PLAN_RECORDS=1
        PLAN_SCOPE="$field2"
        NUM_JOBS="$field3"
        PLAN_SAMPLE_COUNT="$field4"
        ;;
    SAMPLE)
        if [[ "$PLAN_RECORDS" -ne 1 || "$PLAN_SCOPE" != "sample" || -n "$extra" || -n "$field4" || -z "$field1" || ! "$field2" =~ ^[1-9][0-9]*$ || ! "$field3" =~ ^[1-9][0-9]*$ ]]; then
            echo "Error: malformed sample calibration SAMPLE line."
            exit 1
        fi
        SAMPLE_IDS+=("$field1")
        SAMPLE_TASK_COUNTS+=("$field2")
        SAMPLE_SHARD_COUNTS+=("$field3")
        ;;
    *)
        echo "Error: unknown sample calibration planner record: $record"
        exit 1
        ;;
    esac
done <<<"$PLAN_OUTPUT"
if [[ "$PLAN_RECORDS" -ne 1 || -z "$PLAN_SCOPE" || -z "$NUM_JOBS" || -z "$PLAN_SAMPLE_COUNT" ]]; then
    echo "Error: sample calibration planner did not emit a PLAN line."
    exit 1
fi
if [ "$PLAN_SCOPE" = "sample" ]; then
    if [ "${#SAMPLE_IDS[@]}" -ne "$PLAN_SAMPLE_COUNT" ]; then
        echo "Error: sample calibration planner sample count mismatch."
        exit 1
    fi
else
    if [ "${#SAMPLE_IDS[@]}" -ne 0 ]; then
        echo "Error: non-sample plan emitted SAMPLE records."
        exit 1
    fi
fi
printf '%s\n' "$PLAN_OUTPUT"

echo "Preflighting shared codebook debug CSV..."
"${PIXIRUN[@]}" python scripts/preflight_codebook.py --config "$CONFIG_FILE"

REDUCER_JOB_IDS=()
for index in "${!SAMPLE_IDS[@]}"; do
    sample_id="${SAMPLE_IDS[$index]}"
    shard_count="${SAMPLE_SHARD_COUNTS[$index]}"
    shard_command="pixi run --manifest-path env/pixi.toml -e pystar python scripts/sample_calibration_jobs.py shard$(quote_args --config "$CONFIG_FILE" --sample "$sample_id" --invocation-id "$INVOCATION_ID" --positions-per-shard "$CALIBRATION_POSITIONS_PER_SHARD") --shard-id \"\$SLURM_ARRAY_TASK_ID\""
    if ! calibration_job_id=$(
        submit_job "sample calibration array" --dependency="afterok:${SLURM_JOB_ID}" <<EOF
#!/bin/bash
#SBATCH -J pystar_calibrate
#SBATCH -o logs/pystar/%x.%A_%a.out
#SBATCH -e logs/pystar/%x.%A_%a.err
#SBATCH -p C64M512G
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CALIBRATION_CPUS_PER_TASK}
#SBATCH --time=24:00:00
#SBATCH --array=1-${shard_count}%${CALIBRATION_MAX_CONCURRENT_PER_SAMPLE}
#SBATCH --no-requeue
#SBATCH --export=ALL

cd $(printf '%q' "$REPO_ROOT")
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
${shard_command}
EOF
    ); then
        exit 1
    fi
    echo "CALIBRATION_JOB_ID[$sample_id]=$calibration_job_id"
    if ! cleanup_job_id=$(submit_sample_cleanup_job "$sample_id" "afternotok:${calibration_job_id}"); then
        if fallback_cleanup_job_id=$(submit_sample_cleanup_job "$sample_id" "afterany:${calibration_job_id}"); then
            echo "FALLBACK_CLEANUP_JOB_ID[$sample_id]=$fallback_cleanup_job_id"
        fi
        exit 1
    fi
    echo "CLEANUP_JOB_ID[$sample_id]=$cleanup_job_id"
    reduce_command="pixi run --manifest-path env/pixi.toml -e pystar python scripts/sample_calibration_jobs.py reduce$(quote_args --config "$CONFIG_FILE" --sample "$sample_id" --invocation-id "$INVOCATION_ID" --positions-per-shard "$CALIBRATION_POSITIONS_PER_SHARD")"
    if ! reducer_job_id=$(
        submit_job "sample calibration reducer" --dependency="afterok:${calibration_job_id}" <<EOF
#!/bin/bash
#SBATCH -J pystar_calib_reduce
#SBATCH -o logs/pystar/%x.%j.out
#SBATCH -e logs/pystar/%x.%j.err
#SBATCH -p C64M512G
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CALIBRATION_CPUS_PER_TASK}
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --export=ALL

cd $(printf '%q' "$REPO_ROOT")
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
${reduce_command}
EOF
    ); then
        if fallback_cleanup_job_id=$(submit_sample_cleanup_job "$sample_id" "afterany:${calibration_job_id}"); then
            echo "FALLBACK_CLEANUP_JOB_ID[$sample_id]=$fallback_cleanup_job_id"
        fi
        exit 1
    fi
    echo "REDUCER_JOB_ID[$sample_id]=$reducer_job_id"
    # Python finally cannot run after SIGKILL or node loss. Clean after every
    # reducer terminal state, independently of worker submission or success.
    if ! reducer_cleanup_job_id=$(submit_sample_cleanup_job "$sample_id" "afterany:${reducer_job_id}"); then
        if retry_cleanup_job_id=$(submit_sample_cleanup_job "$sample_id" "afterany:${reducer_job_id}"); then
            echo "RETRY_CLEANUP_JOB_ID[$sample_id]=$retry_cleanup_job_id"
        else
            echo "Error: reducer $reducer_job_id has no terminal cleanup; manual cleanup is required for sample $sample_id, invocation $INVOCATION_ID." >&2
        fi
        exit 1
    fi
    echo "REDUCER_CLEANUP_JOB_ID[$sample_id]=$reducer_cleanup_job_id"
    REDUCER_JOB_IDS+=("$reducer_job_id")
done

WORKER_DEPENDENCY="afterok:${SLURM_JOB_ID}"
for reducer_job_id in "${REDUCER_JOB_IDS[@]}"; do
    WORKER_DEPENDENCY+=":${reducer_job_id}"
done
WORKER_ARGS_LINE=$(quote_args "${WORKER_EXTRA_ARGS[@]}")
if ! WORKER_JOB_ID=$(
    submit_job "worker array" --dependency="$WORKER_DEPENDENCY" <<EOF
#!/bin/bash
#SBATCH -J pystar_batch
#SBATCH -o logs/pystar/%x.%A_%a.out
#SBATCH -e logs/pystar/%x.%A_%a.err
#SBATCH -p C64M512G
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS_PER_FOV}
#SBATCH --time=24:00:00
#SBATCH --array=1-${NUM_JOBS}%${Batch_FOV}
#SBATCH --no-requeue
#SBATCH --export=ALL

cd $(printf '%q' "$REPO_ROOT")
echo "Running on node: \$(hostname)"
echo "Slurm Task ID: \$SLURM_ARRAY_TASK_ID"
export PYSTAR_CPUS_PER_FOV=${CPUS_PER_FOV}
export PYSTAR_MATLAB_LOCAL_WORKERS=${MATLAB_LOCAL_WORKERS}
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
pixi run --manifest-path env/pixi.toml -e pystar python scripts/batch_pystar.py --config $(printf '%q' "$CONFIG_FILE") --task_id "\$SLURM_ARRAY_TASK_ID"${WORKER_ARGS_LINE}
EOF
); then
    exit 1
fi
echo "WORKER_JOB_ID=$WORKER_JOB_ID"
