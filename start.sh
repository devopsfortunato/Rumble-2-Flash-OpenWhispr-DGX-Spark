#!/usr/bin/env bash
# Serve Reson8/Rumble-2-Flash (0.5B Qwen3-ASR, 45 languages) on a DGX Spark or any NVIDIA CUDA GPU Linux machine:
# runs scripts/prepare.sh when the image or the checkpoint is not ready, launches the FastAPI/Uvicorn server on
# port 8104 (default), waits until the OpenAI API answers, then runs a smoke test. Stop it with ./stop.sh.
#
# Usage: ./start.sh [restart|help]
#   ./start.sh                                     # bf16, batch_size 16, 30s silence-aware chunking, filler/repeat cleanup on
#   ./start.sh restart                             # stop, then start again
#   PORT=8101 HOST=127.0.0.1 ./start.sh            # custom port / bind to this machine only (default HOST=0.0.0.0)
#   DEFAULT_LANGUAGE=Italian ./start.sh restart    # force a default language instead of auto-detect
#   DEFAULT_FILLER=1 DEFAULT_VERBATIM=1 ./start.sh # keep fillers ("um/uh") and verbatim repeats by default
#   FOREGROUND=1 ./start.sh                        # stay attached to container logs
#   DRY_RUN=1 ./start.sh                           # print the docker command and exit
# Settings, from the environment or ./.env (scripts/config.sh):
#   serving   SERVED_NAME, HOST, PORT, API_KEY, BATCH_SIZE, CHUNK_SECONDS, MAX_NEW_TOKENS, MAX_UPLOAD_MB
#   controls  DEFAULT_LANGUAGE, DEFAULT_DIGITS (1|0), DEFAULT_FILLER (0|1), DEFAULT_VERBATIM (0|1)
#   files     MODEL_ID, MODEL_REVISION, DTYPE (bf16|fp16), HF_CACHE, STATE_DIR, LOG_DIR
#   image     IMAGE, BASE_IMAGE, CONTAINER_NAME, MEM_LIMIT
#   setup     PREPARE (auto|1|0), FOREGROUND=1, WAIT_TIMEOUT, DRY_RUN=1, MEM_NEED_GIB, MEM_CHECK=0
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-600}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) usage; exit 0 ;;
  "") ;;
  *) die "unknown argument: $1 (use ./start.sh [restart|help])" ;;
esac

[[ "$PORT" =~ ^[1-9][0-9]{2,4}$ ]] || die "PORT is a port number, not $PORT"
[[ "$DTYPE" =~ ^(bf16|fp16)$ ]] || die "DTYPE is bf16 or fp16, not $DTYPE"
[[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ && "$BATCH_SIZE" -le 64 ]] || die "BATCH_SIZE is 1 to 64, not $BATCH_SIZE"
[[ "$CHUNK_SECONDS" =~ ^[1-9][0-9]*$ && "$CHUNK_SECONDS" -ge 5 && "$CHUNK_SECONDS" -le 120 ]] || die "CHUNK_SECONDS is 5 to 120, not $CHUNK_SECONDS"
for v in DEFAULT_DIGITS DEFAULT_FILLER DEFAULT_VERBATIM; do
  [[ "${!v}" =~ ^[01]$ ]] || die "$v is 0 or 1, not ${!v}"
done
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

AUTH_ARGS=()
[[ -z "${API_KEY:-}" ]] || AUTH_ARGS=(-H "Authorization: Bearer $API_KEY")

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "$URL/v1/models" "${AUTH_ARGS[@]}" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  Rumble-2-Flash Start Script%s\n' "$M" "$R"
printf '%s  %s · %s · batch %s · %ss chunks · lang %s · digits %s · filler %s · verbatim %s · port %s%s\n\n' \
  "$D" "$MODEL_ID" "$DTYPE" "$BATCH_SIZE" "$CHUNK_SECONDS" "${DEFAULT_LANGUAGE:-auto}" \
  "$DEFAULT_DIGITS" "$DEFAULT_FILLER" "$DEFAULT_VERBATIM" "$PORT" "$R"
STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$STATE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing the docker command; nothing is stopped or started"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "not answering yet"), port $PORT): nothing to do."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image and checkpoint"
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Not ready yet: running scripts/prepare.sh"
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE (app $(image_hash)) and $MODEL_ID"
fi
why="scripts/prepare.sh did not"; [[ "${PREPARE:-auto}" == 0 ]] && why="PREPARE=0 skipped scripts/prepare.sh, which would"
(( DRY )) && why="DRY_RUN: scripts/prepare.sh would"
missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || missing "image $IMAGE missing: $why build it"
rev=$(snapshot_rev)
sub=$(model_sub)
if [[ ! -f "$HF_CACHE/$sub/config.json" ]]; then missing "$MODEL_ID @ ${rev:0:8} not in $HF_CACHE ($sub): $why download it"; fi
MODEL_ARG="/root/.cache/huggingface/$sub"

step 2 "Checks: previous server, port, memory"
if (( DRY )); then
  running && log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first"
elif [[ "$MODE" == restart ]] && running; then
  ./stop.sh
elif [[ "$MODE" == start ]] && running; then
  log "A server was left running: stopping it, then starting"
  ./stop.sh
fi
if (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "Removing the previous container $CONTAINER_NAME"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  if (( DRY )); then
    log "DRY_RUN: port $PORT is in use"
  else
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
  fi
fi
avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
if (( avail_gb >= MEM_NEED_GIB )); then
  log "Port $PORT free, ${avail_gb} GiB memory available (needs ~${MEM_NEED_GIB} GiB; ~1.0 GiB on GPU)"
else
  msg="only ${avail_gb} GiB memory available; needs ~${MEM_NEED_GIB} GiB (MemAvailable)"
  if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
fi

ENV_ARGS=(
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  -e MODEL_PATH="$MODEL_ARG"
  -e MODEL_ID="$MODEL_ID"
  -e SERVED_NAME="$SERVED_NAME"
  -e DTYPE="$DTYPE"
  -e BATCH_SIZE="$BATCH_SIZE"
  -e CHUNK_SECONDS="$CHUNK_SECONDS"
  -e MAX_NEW_TOKENS="$MAX_NEW_TOKENS"
  -e MAX_UPLOAD_MB="$MAX_UPLOAD_MB"
  -e DEFAULT_LANGUAGE="$DEFAULT_LANGUAGE"
  -e DEFAULT_DIGITS="$DEFAULT_DIGITS"
  -e DEFAULT_FILLER="$DEFAULT_FILLER"
  -e DEFAULT_VERBATIM="$DEFAULT_VERBATIM"
)
KEY_ARGS=(); [[ -z "${API_KEY:-}" ]] || { export API_KEY; KEY_ARGS=(-e API_KEY); }

step 3 "Launch: container $CONTAINER_NAME"
log "uvicorn server:app --host $HOST --port $PORT (model $MODEL_ARG)"
here_cmd=(docker run -d --name "$CONTAINER_NAME"
          --gpus all --ipc=host --network host
          --memory "$MEM_LIMIT"
          --ulimit memlock=-1 --ulimit stack=67108864
          "${ENV_ARGS[@]}" "${KEY_ARGS[@]}"
          -v "$HF_CACHE":/root/.cache/huggingface:ro
          "$IMAGE"
          python -m uvicorn server:app --host "$HOST" --port "$PORT" --log-level info)
if (( DRY )); then
  printf '[dry-run]\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi
"${here_cmd[@]}" >/dev/null

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~${WEIGHTS_GIB}.0 GiB of weights ($DTYPE + CUDA warmup)"
NOISE='^\s*$|^=+$|^== PyTorch ==|^NVIDIA Release|Copyright|All rights reserved|PyTorch Version|Various files include|NOTE: CUDA Forward|Using CUDA|cuda-compatibility|Container image|GET /health'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
SMOKE_WAV=""
cleanup() {
  [[ -z "$SMOKE_WAV" ]] || rm -f "$SMOKE_WAV"
  kill "$LOGS_PID" 2>/dev/null || true
}
trap cleanup EXIT

loaded_mib() {
  local pids
  pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd'|')
  [[ -n "$pids" ]] || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v re="^($pids)$" '$1 ~ re { s += $2 } END { printf "%d", s }'
}
fail() {
  kill "$LOGS_PID" 2>/dev/null || true
  sleep 0.5
  printf '\n%s── last server log lines ──%s\n' "$D" "$R"
  docker logs --tail 40 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
next_beat=10
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  running || fail "the server exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s; it is still running: docker logs -f $CONTAINER_NAME"
  a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( a < MEM_FLOOR_GIB )); then
    docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fail "only $a GiB memory left while loading (MEM_FLOOR_GIB $MEM_FLOOR_GIB): stopped"
  fi
  if (( SECONDS - start >= next_beat )); then
    printf '  %s⋯ %ss elapsed, %s MiB on the GPU (%s GiB free)%s\n' "$D" "$((SECONDS - start))" "$(loaded_mib)" "$a" "$R"
    next_beat=$((next_beat + 10))
  fi
  sleep 2
done
kill "$LOGS_PID" 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
GPU_MIB=$(curl -sf --max-time 5 "$URL/health" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("cuda_allocated_mib", "?"))' 2>/dev/null || echo "?")
log "Server answered after ${LOADED_S}s (${GPU_MIB} MiB allocated on GPU)"

step 5 "Smoke test: one audio transcription"
SERVED=$(served_name || echo "$SERVED_NAME")
SMOKE_WAV=$(mktemp --suffix=.wav)
docker exec "$CONTAINER_NAME" ffmpeg -loglevel error -y -f lavfi -i "sine=frequency=440:sample_rate=16000" -t 0.5 -f wav - > "$SMOKE_WAV"
if smoke=$(curl -sf --max-time 60 "$URL/v1/audio/transcriptions" \
           "${AUTH_ARGS[@]}" \
           -F "file=@$SMOKE_WAV" -F "model=$SERVED" -F "response_format=verbose_json" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); print("duration=%.2fs, proc=%.3fs, rtfx=%sx" % (r["duration"], r["processing_seconds"], r["rtfx"]))' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test transcription request failed; the server is still running"
fi

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED" "$PORT" "$R"
cat <<EOF
    API      http://${IP:-<server-ip>}:$PORT/v1   (model: $SERVED)
    Audio    http://${IP:-<server-ip>}:$PORT/v1/audio/transcriptions
    Chat     http://${IP:-<server-ip>}:$PORT/v1/chat/completions
    Loaded   in ${LOADED_S}s · ${GPU_MIB} MiB on GPU · ${avail_gb} GiB was free
    Model    $MODEL_ID @ ${rev:0:8} ($DTYPE, 45 languages)
    Controls lang=${DEFAULT_LANGUAGE:-auto} · digits=$DEFAULT_DIGITS · filler=$DEFAULT_FILLER · verbatim=$DEFAULT_VERBATIM · batch=$BATCH_SIZE · chunk=${CHUNK_SECONDS}s
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
