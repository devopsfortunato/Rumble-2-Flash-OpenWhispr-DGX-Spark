# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=8104 ./start.sh`, `PULL=0 scripts/prepare.sh`
#   2. ./.env (KEY=value lines, read, never run)
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Checkpoint: Reson8/Rumble-2-Flash (0.5B Qwen3-ASR architecture, 45 languages, ~1.0 GiB in bf16).
_pin=1; [[ -z "${MODEL_ID:-}" ]] || _pin=0
: "${MODEL_ID:=Reson8/Rumble-2-Flash}"
(( ! _pin )) || : "${MODEL_REVISION:=92ec9141fb1178c5e77fd0020fe86a33c355060b}"
MODEL_REVISION="${MODEL_REVISION:-}"
unset _pin

DTYPE="${DTYPE:-bf16}"
CKPT_GIB="${CKPT_GIB:-2}"
WEIGHTS_GIB="${WEIGHTS_GIB:-1}"

# Serving & endpoint defaults.
SERVED_NAME="${SERVED_NAME:-rumble-2-flash}"
# HOST=0.0.0.0 lets OpenWhispr on your LAN/Tailscale reach http://<server-ip>:PORT/v1 directly. Set HOST=127.0.0.1
# when the server sits behind a local reverse proxy or LiteLLM. start.sh and stop.sh probe 127.0.0.1 either way.
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8104}"
API_KEY="${API_KEY:-}"
MAX_UPLOAD_MB="${MAX_UPLOAD_MB:-500}"

# Decoding, batching & long-audio chunking defaults (overridable per request).
# CHUNK_SECONDS splits long meeting audio on low-energy silence boundaries near 30s windows and runs them in
# GPU batches of BATCH_SIZE so a 1-hour meeting finishes in seconds while short dictation clips run in one pass.
BATCH_SIZE="${BATCH_SIZE:-16}"
CHUNK_SECONDS="${CHUNK_SECONDS:-30}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-448}"

# Rumble-2-Flash transcription control knobs (defaults; each request can override via form fields or chat_template_kwargs):
#   DEFAULT_LANGUAGE: empty for automatic language detection, or an English name / ISO code ("English", "Italian", "en", "it")
#   DEFAULT_DIGITS:   1 formats numbers as digits (<digits>), 0 writes them as words (<nodigits>)
#   DEFAULT_FILLER:   0 strips fillers ("um", "uh") (<nofiller>), 1 keeps them (<filler>)
#   DEFAULT_VERBATIM: 0 collapses repeated stutter words (<noverbatim>), 1 keeps verbatim repeats (<verbatim>)
DEFAULT_LANGUAGE="${DEFAULT_LANGUAGE:-}"
DEFAULT_DIGITS="${DEFAULT_DIGITS:-1}"
DEFAULT_FILLER="${DEFAULT_FILLER:-0}"
DEFAULT_VERBATIM="${DEFAULT_VERBATIM:-0}"

# Container & base image settings.
# nvcr.io/nvidia/pytorch:26.07-py3 is a multi-arch (aarch64 DGX Spark, x86_64) CUDA PyTorch image; the build installs
# transformers>=5.21.0 for native Qwen3ASRForConditionalGeneration support. Rumble-2-Flash needs ~1 GiB of GPU memory,
# so any NVIDIA CUDA GPU with >= 2 GiB VRAM works. Override BASE_IMAGE with any CUDA PyTorch image
# (for example pytorch/pytorch:*-cuda*-cudnn*-runtime) if you prefer.
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
IMAGE="${IMAGE:-rumble-2-flash:v1}"
CONTAINER_NAME="${CONTAINER_NAME:-rumble-2-flash}"
MEM_LIMIT="${MEM_LIMIT:-6g}"

# Memory & disk guards.
# Rumble-2-Flash takes ~0.95 GiB on the GPU, so it can run alongside other GPU workloads (an LLM server, for example).
MEM_NEED_GIB="${MEM_NEED_GIB:-3}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-2}"
MIN_FREE_GB="${MIN_FREE_GB:-5}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-10}"

# Cache & state directories.
# Default to the standard Hugging Face cache (~/.cache/huggingface). An existing ~/.cache/speech-spark/hf is reused
# silently so hosts that already downloaded the checkpoint there do not download it twice.
if [[ -z "${HF_CACHE:-}" && -z "${HF_HOME:-}" && -d "$HOME/.cache/speech-spark/hf" ]]; then
  HF_CACHE="$HOME/.cache/speech-spark/hf"
else
  HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
fi
STATE_DIR="${STATE_DIR:-$HOME/.local/state/rumble-2-flash}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/rumble-2-flash/logs}"
LOG_KEEP="${LOG_KEEP:-10}"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

[[ -z "${HF_TOKEN:-}" ]] || export HF_TOKEN

# Hash of app/server.py + scripts/prepare.sh so changes trigger an automatic image rebuild on ./start.sh.
image_hash() {
  sha256sum app/server.py scripts/prepare.sh 2>/dev/null | sha256sum | cut -c1-12
}

model_cache_dir() { echo "$HF_CACHE/hub/models--${MODEL_ID//\//--}"; }
snapshot_rev() {
  if [[ -n "$MODEL_REVISION" ]]; then echo "$MODEL_REVISION"
  elif [[ -f "$(model_cache_dir)/refs/main" ]]; then cat "$(model_cache_dir)/refs/main" 2>/dev/null
  else
    # shellcheck disable=SC2012
    ls -1t "$(model_cache_dir)/snapshots" 2>/dev/null | head -n 1
  fi
}
model_sub() {
  echo "hub/models--${MODEL_ID//\//--}/snapshots/$(snapshot_rev)"
}

PREPARED_MARKER="$STATE_DIR/prepared"
prepared_state() {
  local hash label rev
  hash=$(image_hash)
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  rev=$(snapshot_rev)
  echo "model=$MODEL_ID@$rev image=$label app=$hash"
}
