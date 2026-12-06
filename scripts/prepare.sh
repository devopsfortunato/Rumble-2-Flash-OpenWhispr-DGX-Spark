#!/usr/bin/env bash
# Prepare a DGX Spark or any NVIDIA CUDA GPU Linux machine (>= 2 GiB VRAM) to serve Reson8/Rumble-2-Flash (0.5B Qwen3-ASR):
#   1. preflight: memory, Docker, NVIDIA driver, disk space
#   2. build the image ($IMAGE) from $BASE_IMAGE (default nvcr.io/nvidia/pytorch:26.07-py3, aarch64 and x86_64; any CUDA
#      PyTorch image works) with ffmpeg, libsndfile1, FastAPI & Uvicorn, verifying the CUDA PyTorch build and native
#      Qwen3ASRForConditionalGeneration support
#   3. download the checkpoint into $HF_CACHE/hub (resumable; skips blobs already there)
#   4. verify the checkpoint (config.json model_type == qwen3_asr, model.safetensors)
# ./start.sh runs this by itself when needed. Safe to re-run: every step skips work that is already done.
# Pass --rebuild to rebuild the image from scratch.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

mkdir -p "$STATE_DIR" "$HF_CACHE/hub"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it or stop it"

log "Preflight checks"
_mem_here=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if (( _mem_here < MEM_FLOOR_GIB )); then
  _msg="only ${_mem_here} GiB MemAvailable (the floor is MEM_FLOOR_GIB=$MEM_FLOOR_GIB): stop other work first"
  if [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$_msg"; else die "$_msg (MEM_CHECK=0 continues anyway)"; fi
fi
log "Memory: ${_mem_here} GiB MemAvailable (floor $MEM_FLOOR_GIB GiB)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
if ! command -v nvidia-smi >/dev/null; then warn "nvidia-smi not found"
elif ! nvidia-smi -L >/dev/null 2>&1; then warn "nvidia-smi failed: is the NVIDIA driver working?"; fi
docker info 2>/dev/null | grep -qi nvidia || warn "docker does not list an nvidia runtime; --gpus all may fail"

APP_HASH=$(image_hash)
built_hash=$(docker image inspect -f '{{index .Config.Labels "rumble.app_hash"}}' "$IMAGE" 2>/dev/null || true)
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }

have=$(free_gb "$HF_CACHE")
(( have >= MIN_FREE_GB )) || die "only ${have} GB free under $HF_CACHE, ~${MIN_FREE_GB} GB needed"
log "Disk: ${have} GB free under $HF_CACHE"

if [[ $REBUILD -eq 1 || "$built_hash" != "$APP_HASH" ]]; then
  log "Building image $IMAGE from $BASE_IMAGE (app hash $APP_HASH)"
  ctx=$(mktemp -d)
  trap 'rm -rf -- "$ctx"' EXIT
  cp -r app "$ctx/app"
  cat > "$ctx/Dockerfile" <<DOCKERFILE
ARG BASE_IMAGE=${BASE_IMAGE}
FROM \${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 HF_HOME=/root/.cache/huggingface PYTHONUNBUFFERED=1
RUN apt-get update \\
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \\
 && rm -rf /var/lib/apt/lists/*

RUN pip install "transformers>=5.21.0" fastapi "uvicorn[standard]" python-multipart soundfile librosa

# Fail the build if pip replaced the CUDA torch build or if Qwen3ASRForConditionalGeneration is missing.
RUN python -c "import torch, transformers; from transformers import AutoProcessor, AutoModelForMultimodalLM, Qwen3ASRForConditionalGeneration; assert torch.version.cuda, 'PyTorch lost CUDA support: ' + torch.__version__; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)" \\
 && pip freeze | grep -i -E '^(torch|transformers|huggingface[-_]hub|numpy|fastapi|uvicorn|soundfile|librosa)==' > /requirements.lock

COPY app/ /app/
WORKDIR /app
LABEL rumble.recipe="rumble-2-flash" rumble.app_hash="${APP_HASH}"
EXPOSE 8104
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8104", "--log-level", "info"]
DOCKERFILE
  docker build --build-arg "BASE_IMAGE=$BASE_IMAGE" -t "$IMAGE" "$ctx" || die "image build failed"
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built with app hash $APP_HASH"
fi

docker run --rm --network none --entrypoint test "$IMAGE" -f /app/server.py || die "$IMAGE has no /app/server.py"
log "Image $IMAGE: /app/server.py and Qwen3-ASR runtime present"

download() {   # download <repo> [revision]
  if command -v hf >/dev/null; then
    local dl_args=("$1" --cache-dir "$HF_CACHE/hub")
    [[ -z "${2:-}" ]] || dl_args+=(--revision "$2")
    hf download "${dl_args[@]}" >/dev/null
  else
    local env_args=()
    [[ -z "${HF_TOKEN:-}" ]] || env_args+=(-e HF_TOKEN)
    [[ -z "${HF_HUB_OFFLINE:-}" ]] || env_args+=(-e HF_HUB_OFFLINE)
    docker run --rm --user "$(id -u):$(id -g)" --network host --entrypoint python "${env_args[@]}" \
      -v "$HF_CACHE":/hf -e HF_HOME=/hf -e HOME=/tmp "$IMAGE" -c \
      'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2] or None)' "$1" "${2:-}"
  fi
}

dir=$(model_cache_dir)
pin=$MODEL_REVISION
had=0; [[ -n "$pin" && -f "$dir/snapshots/$pin/config.json" ]] && had=1
log "Downloading $MODEL_ID${pin:+ @ ${pin:0:8}} into $HF_CACHE/hub"
if ! download "$MODEL_ID" "$pin"; then
  [[ -n "$pin" && -f "$dir/snapshots/$pin/config.json" ]] || die "$MODEL_ID: the download failed"
  warn "$MODEL_ID: could not reach Hugging Face; using the snapshot already here (${pin:0:8})"
fi
(( had )) || [[ -z "$pin" || -f "$dir/refs/main" ]] || { mkdir -p "$dir/refs"; printf %s "$pin" > "$dir/refs/main"; }
rev=$(snapshot_rev)
[[ -n "$rev" && -d "$dir/snapshots/$rev" ]] || die "$MODEL_ID: no snapshot after the download"
log "Checkpoint: $dir/snapshots/$rev ($(du -shL "$dir/snapshots/$rev" | cut -f1))"

log "Verifying the checkpoint"
CHECK_PY='
import json, os, sys
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "qwen3_asr":
    sys.exit("model_type is %r, not qwen3_asr" % cfg.get("model_type"))
st = os.path.join(d, "model.safetensors")
if not os.path.isfile(st) or os.path.getsize(st) == 0:
    sys.exit("missing or empty model.safetensors")
langs = len(cfg.get("support_languages") or [])
print("qwen3_asr (%s), %.2f GiB model.safetensors, %d core languages" % (
    cfg.get("architectures", ["?"])[0], os.path.getsize(st) / 2**30, langs))'
snap="$dir/snapshots/$rev"
info=$(python3 -I -c "$CHECK_PY" "$snap" 2>&1) || die "the checkpoint at $snap is not ready: $info"
log "Checkpoint OK: $info"

prepared_state > "$PREPARED_MARKER"
log "Done. Start the server with ./start.sh (port $PORT)."
