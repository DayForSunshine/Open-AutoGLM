#!/usr/bin/env bash
# Run every task in a task file through main.py, one after another, recording
# each run with --record-dir, then print the success rate.
#
# Usage:
#   scripts/run_tasks.sh <task file> <record dir> [extra main.py args...]
#
# Task file: one task per line; blank lines and lines starting with # are skipped.
#
# Settings (environment variables):
#   BASE_URL     model API            (default http://localhost:8000/v1)
#   MODEL        served model name    (default autoglm-phone-9b)
#   DEVICE_TYPE  adb | hdc            (default adb)
#   DEVICE_ID    device to use        (default: the only connected device)
#   REPEAT       runs per task        (default 1)
#   PYTHON       python interpreter   (default python3)
#
# Before each task the phone is sent to the home screen, so every task starts
# from the same place. Ctrl+C stops the current task; you can then continue
# with the next one or quit.
#
# Example:
#   BASE_URL=http://server:8003/v1 scripts/run_tasks.sh \
#       /media/prince/data6/datasets/tasks/baseline.txt \
#       /media/prince/data6/datasets/recordings/autoglm-phone-9b
set -uo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi
TASK_FILE="$1"
RECORD_DIR="$2"
shift 2

BASE_URL="${BASE_URL:-http://localhost:8000/v1}"
MODEL="${MODEL:-autoglm-phone-9b}"
DEVICE_TYPE="${DEVICE_TYPE:-adb}"
DEVICE_ID="${DEVICE_ID:-}"
REPEAT="${REPEAT:-1}"
PYTHON="${PYTHON:-python3}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ ! -f "$TASK_FILE" ]]; then
    echo "Task file not found: $TASK_FILE" >&2
    exit 1
fi

# Strip comments, blank lines and Windows line endings.
mapfile -t TASKS < <(sed -e 's/\r$//' -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' "$TASK_FILE")
if [[ ${#TASKS[@]} -eq 0 ]]; then
    echo "No tasks in $TASK_FILE" >&2
    exit 1
fi

main_args=(--base-url "$BASE_URL" --model "$MODEL" --device-type "$DEVICE_TYPE" --record-dir "$RECORD_DIR")
[[ -n "$DEVICE_ID" ]] && main_args+=(--device-id "$DEVICE_ID")

go_home() {
    "$PYTHON" - "$DEVICE_TYPE" "$DEVICE_ID" <<'EOF' || echo "⚠️  Could not press Home; starting from the current screen."
import sys
from phone_agent.device_factory import DeviceType, get_device_factory, set_device_type
set_device_type(DeviceType(sys.argv[1]))
get_device_factory().home(sys.argv[2] or None)
EOF
}

interrupted=0
trap 'interrupted=1' INT

# The summary at the end only counts episodes started from now on, not earlier
# runs already in RECORD_DIR (same format as episode.json's started_at).
RUN_START="$(date +%Y-%m-%dT%H:%M:%S)"

total=$(( ${#TASKS[@]} * REPEAT ))
n=0
for (( r = 1; r <= REPEAT; r++ )); do
    for task in "${TASKS[@]}"; do
        n=$(( n + 1 ))
        echo
        echo "########## [$n/$total] $task"
        go_home
        "$PYTHON" main.py "${main_args[@]}" "$@" "$task"

        if (( interrupted )); then
            interrupted=0
            read -r -p "Interrupted. Enter to continue with the next task, q to quit: " ans </dev/tty || ans=q
            [[ "$ans" == q* ]] && break 2
        fi
    done
done

trap - INT
echo
"$PYTHON" scripts/summarize_recordings.py "$RECORD_DIR" --since "$RUN_START"
