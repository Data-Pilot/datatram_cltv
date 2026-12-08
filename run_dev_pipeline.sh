#!/usr/bin/env bash
# Run the full CLTV pipeline (01 -> 05) on the Alibaba Cloud dev server.
#
#   ./run_dev_pipeline.sh              # all five scripts
#   ./run_dev_pipeline.sh 02 03        # only the listed scripts, in order
#
# Needs a .env next to this file with DEPLOY_ENV=dev and PG_SCHEMA=dev_datatram
# (template: .env.example). WRITES TO LIVE DEV TENANT DATABASES.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"   # the scripts call load_dotenv() on the current directory

VENV_DIR="${VENV_DIR:-$REPO_DIR/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_DIR="${LOG_DIR:-$REPO_DIR/logs/$(date +%Y%m%d_%H%M%S)}"
ALL_STEPS=(01_ds_actuals 02_ds_cltv 03_ds_segmentation 04_ds_predictions 05_ds_recommendations)

die() { echo "ERROR: $*" >&2; exit 1; }

# --- 1. Check .env points at dev ---------------------------------------------
[[ -f .env ]] || die ".env not found in $REPO_DIR (copy .env.example and fill it in)"
env_value() { grep -E "^$1=" .env | tail -1 | cut -d= -f2- | sed 's/[[:space:]]*#.*$//; s/^["'\'']//; s/["'\'']$//'; }
[[ "$(env_value DEPLOY_ENV)" == "dev" ]]          || die ".env DEPLOY_ENV must be 'dev' (got '$(env_value DEPLOY_ENV)')"
[[ "$(env_value PG_SCHEMA)" == "dev_datatram" ]]  || die ".env PG_SCHEMA must be 'dev_datatram' (got '$(env_value PG_SCHEMA)')"
for v in VAULT_ADDR VAULT_ROLE_ID VAULT_SECRET_ID DATATRAM_BASE_URL; do
  [[ -n "$(env_value "$v")" ]] || die ".env is missing $v"
done

# --- 2. Python env (Python 3.10+) --------------------------------------------
"$PYTHON_BIN" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
  || die "$PYTHON_BIN is older than 3.10; set PYTHON_BIN=python3.10 (or newer)"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "Creating virtualenv in $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR" || die "venv creation failed (apt/yum install python3-venv?)"
fi
"$VENV_DIR/bin/pip" install -q --upgrade pip
"$VENV_DIR/bin/pip" install -q -r requirements.txt || die "pip install failed"
PY="$VENV_DIR/bin/python"

# --- 3. Run the scripts ------------------------------------------------------
if (( $# )); then
  STEPS=()
  for arg in "$@"; do
    match=$(printf '%s\n' "${ALL_STEPS[@]}" | grep -E "^${arg}" | head -1)
    [[ -n "$match" ]] || die "unknown step '$arg' (use 01..05)"
    STEPS+=("$match")
  done
else
  STEPS=("${ALL_STEPS[@]}")
fi

mkdir -p "$LOG_DIR"
echo "Dev run $(date '+%F %T')  steps: ${STEPS[*]}  logs: $LOG_DIR"
declare -A RESULT
overall=0
for step in "${STEPS[@]}"; do
  log="$LOG_DIR/$step.log"
  echo "=== $step  ($(date '+%T'))"
  start=$SECONDS
  PYTHONUNBUFFERED=1 "$PY" "$step.py" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  # The scripts exit 0 even when some tenants fail, so check their summary line too.
  if (( rc != 0 )); then
    RESULT[$step]="CRASHED (exit $rc)"; overall=1
  elif grep -qE "^Failed (tenants|list refreshes)" "$log"; then
    RESULT[$step]="TENANT FAILURES"; overall=1
  else
    RESULT[$step]="OK"
  fi
  echo "=== $step: ${RESULT[$step]} in $(( SECONDS - start ))s"
done

echo
echo "Summary ($LOG_DIR):"
for step in "${STEPS[@]}"; do printf '  %-24s %s\n' "$step" "${RESULT[$step]}"; done
exit $overall
