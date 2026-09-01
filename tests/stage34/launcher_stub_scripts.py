from __future__ import annotations


def pixi_stub() -> str:
    return r"""#!/bin/bash
set -euo pipefail
{
  printf 'pixi'
  for arg in "$@"; do
    printf '\037%s' "$arg"
  done
  printf '\n'
} >> "$CALL_LOG"
script=""
mode=""
previous_was_sample_cli=0
for arg in "$@"; do
  if [ "$previous_was_sample_cli" -eq 1 ]; then
    mode="$arg"
    previous_was_sample_cli=0
  fi
  case "$arg" in
    scripts/preflight_samples.py) script="preflight_samples" ;;
    scripts/preflight_codebook.py) script="preflight_codebook" ;;
    scripts/sample_calibration_jobs.py)
      script="sample_calibration_jobs"
      previous_was_sample_cli=1
      ;;
    -) script="matlab_parallel_probe" ;;
  esac
done
case "$script:$mode" in
  preflight_samples:*)
    printf '%s\n' "$PREFLIGHT_SUMMARY"
    exit "${PREFLIGHT_STATUS}"
    ;;
  preflight_codebook:*)
    exit "${CODEBOOK_STATUS}"
    ;;
  sample_calibration_jobs:plan)
    printf '%s\n' "$PLAN_OUTPUT"
    exit "${PLAN_STATUS}"
    ;;
  sample_calibration_jobs:shard)
    exit "${SHARD_STATUS}"
    ;;
  sample_calibration_jobs:reduce)
    exit "${REDUCE_STATUS}"
    ;;
  sample_calibration_jobs:cleanup)
    exit 0
    ;;
  matlab_parallel_probe:*)
    printf '0 2\n'
    exit 0
    ;;
  *)
    printf 'unexpected pixi command:' >&2
    for arg in "$@"; do
      printf ' [%s]' "$arg" >&2
    done
    printf '\n' >&2
    exit 91
    ;;
esac
"""


def sbatch_stub() -> str:
    return r"""#!/bin/bash
set -euo pipefail
count=0
if [ -f "$SBATCH_LOG" ]; then
  count=$(wc -l < "$SBATCH_LOG")
fi
count=$((count + 1))
{
  printf 'sbatch'
  for arg in "$@"; do
    printf '\037%s' "$arg"
  done
  printf '\n'
} >> "$SBATCH_LOG"
cat > "$SUBMISSIONS/submission-${count}.sh"
if [ "$SBATCH_FAIL_ON" -eq "$count" ]; then
  exit "$SBATCH_FAIL_STATUS"
fi
if [ "$SBATCH_INVALID_ON" -eq "$count" ]; then
  printf 'not-a-job-id\n'
  exit 0
fi
if [ "$count" -eq 1 ] && [ -n "$PREPARATION_SBATCH_OUTPUT" ]; then
  printf '%s\n' "$PREPARATION_SBATCH_OUTPUT"
elif [ "$count" -gt 1 ] && [ -n "$WORKER_SBATCH_OUTPUT" ]; then
  printf '%s\n' "$WORKER_SBATCH_OUTPUT"
else
  printf '810%02d;mock-cluster\n' "$count"
fi
"""
