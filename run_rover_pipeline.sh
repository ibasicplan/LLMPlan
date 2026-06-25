#!/bin/bash

set -Eeo pipefail

module load miniconda 2>/dev/null || true

export JAVA_HOME="${JAVA_HOME:-}"

# Uncomment and set your conda env name if needed:
# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate your_env_name

set -u
export PYTHONUNBUFFERED=1

# ===== OpenAI / Compatible Gateway =====
# Export OPENAI_API_KEY externally; do not hardcode in this script
export OPENAI_BASE_URL="${OPENAI_BASE_URL}"
export OPENAI_API_KEY="key"

if [ -z "$OPENAI_API_KEY" ]; then
  echo "[FATAL] OPENAI_API_KEY is empty. Please export OPENAI_API_KEY first." >&2
  exit 2
fi

# ===== Validate Discovery =====
DEFAULT_VALIDATE="VAL/build/linux64/bin/Validate"

try_exec() {
  [ -x "$1" ] && "$1" -h >/dev/null 2>&1
}

find_validate() {
  local cands=(
    "$DEFAULT_VALIDATE"
    "VAL/build/linux64/bin/Validate"
  )
  local p
  for p in "${cands[@]}"; do
    if try_exec "$p"; then
      echo "$p"
      return 0
    fi
  done
  if command -v validate >/dev/null 2>&1; then
    p="$(command -v validate)"
    if try_exec "$p"; then
      echo "$p"
      return 0
    fi
  fi
  echo ""
  return 1
}

if [ -n "${VALIDATE_CMD:-}" ] && try_exec "$VALIDATE_CMD"; then
  :
else
  DETECTED="$(find_validate || true)"
  if [ -n "$DETECTED" ]; then
    export VALIDATE_CMD="$DETECTED"
  else
    echo "[FATAL] No runnable validate found. Build VAL or export VALIDATE_CMD." >&2
    exit 2
  fi
fi

export LD_LIBRARY_PATH="$(dirname "$VALIDATE_CMD"):${LD_LIBRARY_PATH-}"

if ! "$VALIDATE_CMD" -h >/dev/null 2>&1; then
  echo "[FATAL] validate cannot run: $VALIDATE_CMD" >&2
  exit 2
fi

# ===== Fast Downward Entry =====
FD_ENTRY_DEFAULT="downward-main/fast-downward.py"
if [ -z "${FD_ENTRY:-}" ]; then
  if [ -f "$FD_ENTRY_DEFAULT" ]; then
    export FD_ENTRY="$FD_ENTRY_DEFAULT"
  else
    export FD_ENTRY="fast-downward.py"
  fi
fi

if [ -f "$FD_ENTRY" ] && [ ! -x "$FD_ENTRY" ]; then
  chmod +x "$FD_ENTRY" || true
fi

# ===== Path Parameters =====
CODE_DIR="${CODE_DIR:-$PWD}"
DATASET_ROOT="${DATASET_ROOT:-$PWD/rover}"
#RECOG_JAR="${RECOG_JAR:-$PWD/goalrecognizer1.2.jar}"
RECOG_JAR="goalrecognizer1.2.jar"
MODEL="${MODEL:-claude-sonnet-4-6}"

GEN_TOOL="$CODE_DIR/gen_rover_hyps_typed_subst.py"
RUN_TOOL="$CODE_DIR/run_rover_recognizer.py"
SELECTED_LIST="$CODE_DIR/rover_selected.txt"

# ===== Run Parameters =====
# No easy/hard split in this dataset; use 'all'
SELECT_MODE="${SELECT_MODE:-all}"

HYP_SEED="${HYP_SEED:-0}"
HYP_N="${HYP_N:-6}"
TOKENS_GRID="${TOKENS_GRID:-4096}"
PROMPTS="${PROMPTS:-pon,poff}"
STOPS="${STOPS:-valid}"
MAX_ROUNDS="${MAX_ROUNDS:-5}"
VAL_TIMEOUT="${VAL_TIMEOUT:-360}"
FD_TIMEOUT="${FD_TIMEOUT:-1800}"
FD_SEARCH="${FD_SEARCH:-astar(lmcut())}"

# Limit samples to select (all if empty)
SELECT_LIMIT="${SELECT_LIMIT:-}"

# Limit samples to run (all if empty)
RUN_LIMIT="${RUN_LIMIT:-}"

# ===== Info Output =====
echo "[INFO] dataset root : $DATASET_ROOT"
echo "[INFO] validate     : $VALIDATE_CMD"
echo "[INFO] fd-entry     : $FD_ENTRY"
echo "[INFO] jar          : $RECOG_JAR"
echo "[INFO] model        : $MODEL"
echo "[INFO] base-url     : $OPENAI_BASE_URL"
echo "[INFO] code dir     : $CODE_DIR"
echo "[INFO] select mode  : $SELECT_MODE"
echo "[INFO] select limit : ${SELECT_LIMIT:-ALL}"
echo "[INFO] run limit    : ${RUN_LIMIT:-ALL}"
echo "[INFO] tokens       : $TOKENS_GRID"
echo "[INFO] prompts      : $PROMPTS"
echo "[INFO] stops        : $STOPS"

cd "$CODE_DIR"

# ===== STEP A: Select Samples =====
# Recursively scan all sample dirs (no easy/hard split)
if [ -n "${SELECT_LIMIT}" ]; then
  python3 "$RUN_TOOL" \
    --dataset-root "$DATASET_ROOT" \
    --validate-cmd "$VALIDATE_CMD" \
    --fd-entry "$FD_ENTRY" \
    --fd-timeout "$FD_TIMEOUT" \
    --fd-search "$FD_SEARCH" \
    --select-mode all \
    --limit "$SELECT_LIMIT" \
    --emit-selected "$SELECTED_LIST" \
    --exit-after-select
else
  python3 "$RUN_TOOL" \
    --dataset-root "$DATASET_ROOT" \
    --validate-cmd "$VALIDATE_CMD" \
    --fd-entry "$FD_ENTRY" \
    --fd-timeout "$FD_TIMEOUT" \
    --fd-search "$FD_SEARCH" \
    --select-mode all \
    --emit-selected "$SELECTED_LIST" \
    --exit-after-select
fi

if [ ! -s "$SELECTED_LIST" ]; then
  echo "[FATAL] selected list empty or missing: $SELECTED_LIST" >&2
  exit 2
fi

echo "[INFO] selected sample list -> $SELECTED_LIST"

# ===== STEP B: Generate hyps.dat =====
echo "[STEP B] Generating hyps.dat for selected samples"
while IFS= read -r d; do
  [ -d "$d" ] || continue
  if [ ! -s "$d/hyps.dat" ]; then
    echo "  -> $d"
    python3 "$GEN_TOOL" \
      --sample-dir "$d" \
      --out hyps.dat \
      --seed "$HYP_SEED" \
      --max-n "$HYP_N" || true
  fi
done < "$SELECTED_LIST"

# ===== STEP C: Run Experiments =====
if [ -n "${RUN_LIMIT}" ]; then
  python3 "$RUN_TOOL" \
    --dataset-root "$DATASET_ROOT" \
    --selected-list "$SELECTED_LIST" \
    --validate-cmd "$VALIDATE_CMD" \
    --val-timeout "$VAL_TIMEOUT" \
    --fd-mode attempt \
    --fd-entry "$FD_ENTRY" \
    --fd-timeout "$FD_TIMEOUT" \
    --fd-search "$FD_SEARCH" \
    --prompts "$PROMPTS" \
    --stops "$STOPS" \
    --tokens-grid "$TOKENS_GRID" \
    --limit "$RUN_LIMIT" \
    --max-rounds "$MAX_ROUNDS" \
    --recognizer-jar "$RECOG_JAR" \
    --use-recognizer-each-round \
    --model "$MODEL" \
    --base-url "$OPENAI_BASE_URL"
else
  python3 "$RUN_TOOL" \
    --dataset-root "$DATASET_ROOT" \
    --selected-list "$SELECTED_LIST" \
    --validate-cmd "$VALIDATE_CMD" \
    --val-timeout "$VAL_TIMEOUT" \
    --fd-mode attempt \
    --fd-entry "$FD_ENTRY" \
    --fd-timeout "$FD_TIMEOUT" \
    --fd-search "$FD_SEARCH" \
    --prompts "$PROMPTS" \
    --stops "$STOPS" \
    --tokens-grid "$TOKENS_GRID" \
    --max-rounds "$MAX_ROUNDS" \
    --recognizer-jar "$RECOG_JAR" \
    --use-recognizer-each-round \
    --model "$MODEL" \
    --base-url "$OPENAI_BASE_URL"
fi