#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "Usage:"
  echo "  $0 <project_dir> '<command>'"
  echo
  echo "Example:"
  echo "  $0 \"/path/to/rstpm-project\" 'PYTHONPATH=src python3 -m pytest -q'"
  echo
  echo "RSTPM_FORCE_TEE=1 forces tee-only logging (no \`script\`), e.g. in CI or non-TTY."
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

INNER_CMD=$(cat <<EOF
set -Eeuo pipefail
cd "$PROJECT_DIR"
if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
  echo "[INFO] virtualenv activated: .venv"
else
  echo "[WARN] .venv/bin/activate not found; continuing without activation"
fi
echo "[INFO] working directory:" "\$(pwd)"
echo "[INFO] started at:" "\$(date '+%Y-%m-%d %H:%M:%S')"
$CMD
EXIT_CODE=\$?
echo "[INFO] finished at:" "\$(date '+%Y-%m-%d %H:%M:%S')"
echo "[INFO] exit code:" "\$EXIT_CODE"
exit \$EXIT_CODE
EOF
)

run_with_tee() {
  echo "[WARN] Logging via tee -> $LOG_FILE" >&2
  set -o pipefail
  local st
  {
    echo "[INFO] project_dir=$PROJECT_DIR"
    echo "[INFO] log_file=$LOG_FILE"
    echo "[INFO] command=$CMD"
    bash -lc "$INNER_CMD"
  } 2>&1 | tee "$LOG_FILE"
  st="${PIPESTATUS[0]}"
  exit "$st"
}

probe_script() {
  script -q /dev/null echo ok 2>/dev/null
}

OS_NAME="$(uname -s || true)"

if [[ "${RSTPM_FORCE_TEE:-0}" == "1" ]] || ! probe_script; then
  run_with_tee
fi

TMP_INNER="$(mktemp -t rstpm_inner.XXXXXX.sh)"
cleanup() { rm -f "$TMP_INNER"; }
trap cleanup EXIT
printf '%s\n' "$INNER_CMD" >"$TMP_INNER"
chmod +x "$TMP_INNER"

if [[ "$OS_NAME" == "Darwin" ]]; then
  script -q "$LOG_FILE" bash "$TMP_INNER"
else
  script -q -e -c "bash \"$TMP_INNER\"" "$LOG_FILE"
fi

echo "[INFO] full terminal log saved to: $LOG_FILE"
