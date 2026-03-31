#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "Usage:"
  echo "  $0 <project_dir> '<command>'"
  echo
  echo "Example:"
  echo "  $0 \"/Volumes/毕设实验/test3/files\" 'python -u run_pipeline.py --mode full --no-tee'"
}

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

PROJECT_DIR="$1"
shift
CMD="$*"

if [[ ! -d "$PROJECT_DIR" ]]; then
  echo "[ERROR] Project directory does not exist: $PROJECT_DIR" >&2
  exit 1
fi

PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
LOG_DIR="$PROJECT_DIR/outputs/logs"
mkdir -p "$LOG_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/full_terminal_${TIMESTAMP}.log"

echo "[INFO] project_dir=$PROJECT_DIR"
echo "[INFO] log_file=$LOG_FILE"
echo "[INFO] command=$CMD"

INNER_CMD="
set -Eeuo pipefail
cd \"$PROJECT_DIR\"
if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
  echo '[INFO] virtualenv activated: .venv'
else
  echo '[WARN] .venv/bin/activate not found; continuing without activation'
fi
echo '[INFO] working directory:' \"\$(pwd)\"
echo '[INFO] started at:' \"\$(date '+%Y-%m-%d %H:%M:%S')\"
$CMD
EXIT_CODE=\$?
echo '[INFO] finished at:' \"\$(date '+%Y-%m-%d %H:%M:%S')\"
echo '[INFO] exit code:' \"\$EXIT_CODE\"
exit \$EXIT_CODE
"

OS_NAME="$(uname -s || true)"

if [[ "$OS_NAME" == "Darwin" ]]; then
  # macOS BSD script
  script -q "$LOG_FILE" bash -lc "$INNER_CMD"
else
  # Linux util-linux script
  script -q -e -c "bash -lc '$INNER_CMD'" "$LOG_FILE"
fi

echo "[INFO] full terminal log saved to: $LOG_FILE"