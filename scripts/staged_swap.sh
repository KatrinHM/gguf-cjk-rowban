#!/bin/bash
# Staged swap with a health gate and automatic rollback.
#
#   1. stop the inference server that maps the GGUF
#   2. apply the row ban in place (backup + fsync + inline verify)
#   3. start the server, wait until it reports a loaded model
#   4. run the leak battery, record a JSON verdict
#   5. on ANY failure: roll the weights back and restart
#
# Edit the CONFIG block, then run it detached so an ssh drop cannot kill the
# middle of the swap:
#   systemd-run --user --on-active=90s --collect bash /path/staged_swap.sh
# The 90 s delay gives you time to leave the shell; the swap itself keeps
# running inside the transient unit.
#
# Requirements: bash, curl, python3, and the server manageable via
# `systemctl --user stop|start <unit>`.
set -u

# ---- CONFIG ---------------------------------------------------------------
SVC="my-llama-server"                      # systemd --user unit of the server
GGUF="/models/model-00002-of-00003.gguf"   # shard whose data holds output.weight
APPLY_DIR="/opt/leak-fix"                  # where zhban_apply.py + backup live
HEALTH_URL="http://127.0.0.1:8080/v1/models"
HEALTH_GREP='"value":"loaded"'             # marker of a ready model in /v1/models
KEY_FILE=""                                # optional: file with 'API_KEY=...'
BATTERY_MODEL="my-model"                   # model id for the battery, "" to skip
BATTERY_KEY_ENV=""                         # env var name holding the API key
# ---------------------------------------------------------------------------

set -u
TS=$(date +%Y%m%d-%H%M%S)
LOG=$APPLY_DIR/swap-$TS.log
RES=$APPLY_DIR/result-$TS.json
KEY=$( [ -n "$KEY_FILE" ] && sed -n 's/^[A-Z_]*=//p' "$KEY_FILE" | head -1 || true )
exec >>"$LOG" 2>&1
echo "== swap start $(date -Is)"

loaded() {
  curl -s -m 5 ${KEY:+-H "Authorization: Bearer $KEY"} "$HEALTH_URL" \
    | tr -d ' ' | grep -c "$HEALTH_GREP" || true
}

wait_loaded() {
  for i in $(seq 1 48); do
    sleep 5
    if [ "$(loaded)" -ge 1 ]; then return 0; fi
  done
  return 1
}

res() { # status [detail]
  printf '{"status":"%s","detail":"%s","ts":"%s"}\n' \
    "$1" "${2:-}" "$(date -Is)" > "$RES"
}

systemctl --user stop "$SVC"
echo "stopped $(date -Is)"

python3 "$APPLY_DIR/zhban_apply.py" --gguf "$GGUF" --dir "$APPLY_DIR" --apply
APRC=$?
echo "apply rc=$APRC $(date -Is)"
if [ $APRC -ne 0 ]; then
  python3 "$APPLY_DIR/zhban_apply.py" --gguf "$GGUF" --dir "$APPLY_DIR" --rollback
  systemctl --user start "$SVC"
  if wait_loaded; then res APPLY_FAILED_ROLLED_BACK_HEALTH_OK "$LOG"
  else res APPLY_FAILED_NO_SERVER "$LOG"; fi
  echo "== done $(date -Is)"; exit 1
fi

systemctl --user start "$SVC"
if ! wait_loaded; then
  echo "server not loaded, rolling back $(date -Is)"
  systemctl --user stop "$SVC"
  python3 "$APPLY_DIR/zhban_apply.py" --gguf "$GGUF" --dir "$APPLY_DIR" --rollback
  systemctl --user start "$SVC"
  if wait_loaded; then res ROLLED_BACK_HEALTH_OK "$LOG"
  else res ROLLED_BACK_NO_SERVER "$LOG"; fi
  echo "== done $(date -Is)"; exit 2
fi
echo "loaded $(date -Is)"

if [ -n "$BATTERY_MODEL" ]; then
  KEY_ARG=()
  if [ -n "$BATTERY_KEY_ENV" ]; then KEY_ARG=(--key-env "$BATTERY_KEY_ENV"); fi
  python3 "$APPLY_DIR/battery.py" --model "$BATTERY_MODEL" \
    --out "$APPLY_DIR/battery_post.json" --passes 2 "${KEY_ARG[@]}"
  BRC=$?
  CT=$(python3 -c "import json;print(json.load(open('$APPLY_DIR/battery_post.json'))['cjk_total'])" 2>/dev/null || echo NA)
  LKD=$(python3 -c "import json;print(json.load(open('$APPLY_DIR/battery_post.json'))['leaked'])" 2>/dev/null || echo NA)
  res APPLIED_AND_LOADED "apply_rc=$APRC battery_rc=$BRC cjk_total=$CT leaked=$LKD"
  echo "== swap done cjk_total=$CT leaked=$LKD $(date -Is)"
else
  res APPLIED_AND_LOADED "apply_rc=$APRC battery=skipped"
  echo "== swap done $(date -Is)"
fi
