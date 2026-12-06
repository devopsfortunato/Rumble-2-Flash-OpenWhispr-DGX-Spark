<h1 align="center">Rumble-2-Flash + OpenWhispr on one DGX Spark</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a> · adapted from <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a>'s DGX Spark recipe template</sub>
  <br>
  <sub><b>Reson8/Rumble-2-Flash</b> (0.5B Qwen3-ASR · 45 languages · ~1 GiB GPU) · <b>OpenWhispr</b> 100% local voice &amp; live meetings</sub>
</p>

<p align="center">
  <a href="https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/actions/workflows/ci.yml"><img src="https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
</p>

Serve **[Reson8/Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash)** (0.5B parameters, `Qwen3ASRForConditionalGeneration`, 45 languages, Apache 2.0) on a single **NVIDIA DGX Spark** (GB10, 128 GB unified memory) right next to your local LLM, and wire **[OpenWhispr](https://github.com/OpenWhispr/openwhispr)** for **100% self-hosted dictation, uploads, live meeting Note Recording, and AI agents** with zero cloud calls.

- **Model (`Reson8/Rumble-2-Flash`, rev `92ec9141`):**
  - 0.5B `qwen3_asr` (`bfloat16`, single `971 MB` `model.safetensors`): 18-layer audio encoder (128 mel bins, 16 kHz) + 14-layer `qwen3` decoder.
  - Auto-detects or forces 45 languages (including English & Italian) and supports native Reson8 control tokens (`<digits>`/`<nodigits>`, `<filler>`/`<nofiller>`, `<verbatim>`/`<noverbatim>`).
  - **Coexists alongside TensorFold without restarting it:** uses only **~973 MiB GPU** (**~1,022 MiB** peak), compared to NeMo Parakeet's ~4.7 GiB GPU / ~8.1 GiB load spike. Starts and stops cleanly while [`Qwen4-35B-A3B-FP8` on TensorFold](https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold) is actively serving on the same Spark.
- **Dual OpenAI-compatible API (`app/server.py`, port `8104`):**
  - `POST /v1/audio/transcriptions` — OpenAI Whisper drop-in (`json`, `verbose_json`, `text`, `srt`, `vtt`). Short clips (`<= 30s`) decode in RAM in a single pass; long meetings split on lowest-energy 100ms silence valleys near each 30s window and transcribe in parallel GPU batches (`BATCH_SIZE=16`).
  - `POST /v1/chat/completions` — vLLM-compatible multimodal `audio_url` / `input_audio` data URLs + `chat_template_kwargs`.
  - `GET /v1/models` and `GET /health` (active request count & CUDA MiB telemetry).
- **Full local OpenWhispr integration (both paths included):**
  - **Option A (Source Build):** Clean `git format-patch` series in `patches/openwhispr/` + `openwhispr/build-from-source.ps1` / `.sh` unlocking first-class `self-hosted` live Note Recording on latest `OpenWhispr/openwhispr` `main`.
  - **Option B (Binary Patcher):** Version-agnostic `openwhispr/patch_openwhispr_meetings.py` for installed `v1.12.2`+ Windows releases (dynamic hashed asset discovery, side-by-side `%LOCALAPPDATA%\Programs\OpenWhispr` output, and `OpenWhispr.exe` ASAR header SHA-256 verification).
- **One command on Spark:** `./start.sh` builds `rumble-2-flash-spark:v1` on `nvcr.io/nvidia/pytorch:26.07-py3`, downloads and verifies `Reson8/Rumble-2-Flash`, launches the server on port `8104`, and runs an audio smoke test; `./stop.sh` stops it cleanly.

---

## Full Local Architecture

```text
OpenWhispr Desktop (Windows / macOS / Linux)
 ├─ Push-to-Talk Dictation (Shift+Tab) ──────────────┐
 ├─ Audio/Video File Uploads ────────────────────────┤
 ├─ Live Note Recording (AEC + Speaker Separation) ──┤   POST /v1/audio/transcriptions
 ├─ Dictation / Chat / Note Formatting / Translation ┼──────────┐
 ├─ Local Semantic Search (all-MiniLM-L6-v2 + Qdrant)│          │ POST /v1/chat/completions
 └─ Local CLI Bridge (127.0.0.1:8200)                │          │
      ▲                                              ▼          ▼
      └──── tools/meeting_notes.py ────► LiteLLM Gateway on DGX Spark (:4000)
                                          ├─ rumble-2-flash ──► Rumble-2-Flash (:8104, ~1 GiB GPU)
                                          └─ local LLM alias ─► TensorFold LLM (:8888, e.g. Qwen4-35B-A3B)
```

See [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md) and [`openwhispr/config-template.json`](openwhispr/config-template.json) for the full zero-cloud client setup.

---

## Requirements

- **DGX Spark (server):**
  - NVIDIA DGX Spark (GB10, 128 GB unified memory) with Docker + NVIDIA Container Toolkit (user in the `docker` group).
  - ~3 GiB `MemAvailable` (~1.0 GiB on GPU) and ~5 GB free disk under `$HF_CACHE` (base `nvcr.io/nvidia/pytorch:26.07-py3` image cached in Docker).
  - Optional: LiteLLM gateway (`:4000`) + companion local LLM (e.g., `Qwen4-35B-A3B-FP8` on `:8888`) if you want one endpoint for STT + agents.
- **Workstation (OpenWhispr client):**
  - OpenWhispr desktop (built via Option A or installed `v1.12.2`+ patched via Option B), connected to Spark over LAN or Tailscale.
  - Python 3.10+ for `tools/verify_rumble.py`, `tools/meeting_notes.py`, and Option B's patcher.

---

## Quick Start (DGX Spark)

```bash
git clone https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark.git
cd Rumble-2-Flash-OpenWhispr-DGX-Spark
./start.sh
```

On first run, `./start.sh` executes five steps:
1. Builds `rumble-2-flash-spark:v1` from `nvcr.io/nvidia/pytorch:26.07-py3` (`ffmpeg`, `libsndfile1`, `transformers>=5.21.0`, FastAPI, Uvicorn) and verifies NVIDIA PyTorch + `Qwen3ASRForConditionalGeneration`.
2. Downloads `Reson8/Rumble-2-Flash` (`92ec9141`) into `$HF_CACHE/hub` (reusing `~/.cache/speech-spark/hf` automatically if present) and verifies `config.json` and `model.safetensors`.
3. Checks port availability and `MemAvailable` (without touching a running TensorFold container).
4. Launches `rumble-2-flash` on `HOST:PORT` (default `127.0.0.1:8104`), warms CUDA kernels, and reports GPU allocation.
5. Sends a synthetic WAV to `/v1/audio/transcriptions` to verify end-to-end serving.

Common lifecycle commands (override via environment or `.env` copied from [`.env.example`](.env.example)):

```bash
./start.sh restart                               # stop and start again
HOST=0.0.0.0 PORT=8104 ./start.sh restart        # bind on all interfaces (or set your Tailscale IP)
DEFAULT_LANGUAGE=Italian ./start.sh restart      # force default language instead of auto-detect
DEFAULT_FILLER=1 DEFAULT_VERBATIM=1 ./start.sh   # keep fillers ("um"/"uh") and verbatim repeats
FOREGROUND=1 ./start.sh                          # stay attached to container logs
DRY_RUN=1 ./start.sh                             # print the docker run command and exit
./stop.sh                                        # stop container and free ~1 GiB GPU memory
docker logs -f rumble-2-flash                    # follow server logs
```

### Wire Into LiteLLM (`:4000`)

Merge [`litellm/rumble-entry.yaml`](litellm/rumble-entry.yaml) under `model_list:` in your Spark `litellm_config.yaml` (with `litellm_settings: { drop_params: true }`) so OpenWhispr and `tools/meeting_notes.py` reach both `rumble-2-flash` STT (`:8104`) and your companion local LLM (`:8888`) at `http://<spark-ip>:4000/v1`:

```yaml
  - model_name: rumble-2-flash
    litellm_params:
      model: openai/rumble-2-flash
      api_base: http://127.0.0.1:8104/v1
      api_key: none
      timeout: 300
    model_info:
      mode: audio_transcription
```

---

## Dual API Usage

### 1. `POST /v1/audio/transcriptions` (OpenWhispr, LiteLLM, `voxtype`, `meeting_notes.py`)

```bash
# Simple JSON transcription (45-language auto-detect, digits on, fillers & stutters stripped)
curl -s http://127.0.0.1:8104/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=json

# Timestamped meeting JSON with forced language and explicit control flags
curl -s http://127.0.0.1:8104/v1/audio/transcriptions \
  -F file=@meeting.wav \
  -F language=it \
  -F response_format=verbose_json \
  -F digits=true \
  -F filler=false \
  -F verbatim=false

# Direct SRT or WebVTT subtitles
curl -s http://127.0.0.1:8104/v1/audio/transcriptions \
  -F file=@meeting.wav \
  -F response_format=srt
```

### 2. `POST /v1/chat/completions` (Multimodal `audio_url`)

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8104/v1", api_key="EMPTY")
audio_b64 = base64.b64encode(open("audio.wav", "rb").read()).decode()

resp = client.chat.completions.create(
    model="rumble-2-flash",
    messages=[{
        "role": "user",
        "content": [{"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio_b64}"}}],
    }],
    extra_body={
        "chat_template_kwargs": {
            "language": "English",  # omit for auto-detect
            "digits": True,
            "filler": False,
            "verbatim": False,
        }
    },
)
print(resp.choices[0].message.content)
```

---

## OpenWhispr Integration (Self-Hosted Live Note Recording)

Upstream OpenWhispr supports `self-hosted` endpoints for Dictation and Uploads, but blocks `self-hosted` mode on **Live Note Recording (Meetings)** (`unsupportedSelfHosted`). This repository provides two clean ways to unlock full local meeting recording with OpenWhispr's local AEC and speaker separation:

### Option A — Build from Source (`OpenWhispr/openwhispr` `main`) *(Recommended)*

Applies the clean patch series in `patches/openwhispr/*.patch` (verified on upstream `main` `7d79a411`) onto latest upstream `OpenWhispr/openwhispr` `main` — unlocking first-class `self-hosted` Note Recording using your saved OpenWhispr self-hosted base URL, model, custom headers, and encrypted API key (no hardcoded endpoints or binary repackaging):

```powershell
# Windows (PowerShell)
.\openwhispr\build-from-source.ps1
```

```bash
# macOS / Linux
./openwhispr/build-from-source.sh
```

### Option B — Dynamic Binary Patcher (Installed `v1.12.2`+ on Windows)

If you prefer the official Windows installer (`C:\Program Files\OpenWhispr`), run `openwhispr/patch_openwhispr_meetings.py`. It leaves `C:\Program Files\OpenWhispr` untouched, dynamically discovers hashed Vite bundles inside `resources/app.asar`, writes a synced & patched side-by-side install into `%LOCALAPPDATA%\Programs\OpenWhispr`, and updates `OpenWhispr.exe`'s ASAR header SHA-256 integrity hash:

```powershell
$env:RUMBLE_STT_URL   = "http://<spark-ip>:4000/v1"
$env:RUMBLE_STT_MODEL = "rumble-2-flash"
$env:RUMBLE_API_KEY   = "YOUR_LITELLM_KEY"

# Preview changes without writing files
python openwhispr/patch_openwhispr_meetings.py --dry-run

# Apply patch into %LOCALAPPDATA%\Programs\OpenWhispr and verify ASAR + EXE integrity
python openwhispr/patch_openwhispr_meetings.py
python openwhispr/patch_openwhispr_meetings.py --verify
```

Then configure OpenWhispr Settings following [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md) and [`openwhispr/config-template.json`](openwhispr/config-template.json) (disable auto-updates if using Option B so a future installer update does not revert to an unpatched `Program Files` launch).

---

## Companion Meeting CLI & OpenWhispr Bridge (`tools/meeting_notes.py`)

Record mic + system loopback (WASAPI on Windows, PulseAudio/PipeWire on Linux), transcribe via Rumble-2-Flash, generate structured Markdown notes via your local Spark LLM, save `notes.md` / `transcript.srt` / `transcript.json` under `~/Meetings/`, and push straight into OpenWhispr over its local CLI bridge (`~/.openwhispr/cli-bridge.json` on `:8200`):

```bash
export LITELLM_URL="http://<spark-ip>:4000/v1"
export LITELLM_API_KEY="YOUR_LITELLM_KEY"

python3 tools/meeting_notes.py record "Weekly Sync"
python3 tools/meeting_notes.py transcribe call.m4a "Customer Review" --language auto
python3 tools/meeting_notes.py export-openwhispr ~/Obsidian/OpenWhispr
```

---

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh). Override them from the environment or a local `.env` file (environment wins):

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` or your Tailscale IP for remote clients; `127.0.0.1` for LiteLLM-only) |
| `PORT` | `8104` | HTTP listen port |
| `SERVED_NAME` | `rumble-2-flash` | Model ID advertised by `/v1/models` |
| `API_KEY` | *(empty)* | Optional Bearer token required on `/v1/*` |
| `MODEL_ID` | `Reson8/Rumble-2-Flash` | Hugging Face model ID |
| `MODEL_REVISION` | `92ec9141...` | Pinned Hugging Face commit SHA (auto-cleared if `MODEL_ID` is overridden) |
| `DTYPE` | `bf16` | Model weights precision (`bf16` or `fp16`) |
| `DEFAULT_LANGUAGE` | *(empty)* | Default language (`empty` = auto-detect across 45 languages, or `"English"`, `"Italian"`, `"en"`, `"it"`, ...) |
| `DEFAULT_DIGITS` | `1` | `1` formats numbers as digits (`<digits>`), `0` writes words (`<nodigits>`) |
| `DEFAULT_FILLER` | `0` | `0` strips `"um"`/`"uh"` fillers (`<nofiller>`), `1` keeps them (`<filler>`) |
| `DEFAULT_VERBATIM` | `0` | `0` collapses repeated stutter words (`<noverbatim>`), `1` keeps repeats (`<verbatim>`) |
| `BATCH_SIZE` | `16` | Parallel GPU batch size for multi-chunk meeting audio (`1..64`) |
| `CHUNK_SECONDS` | `30` | Silence-aware target chunk duration in seconds for long audio (`5..120`) |
| `MAX_NEW_TOKENS` | `448` | Max generated tokens per audio chunk |
| `MAX_UPLOAD_MB` | `500` | Maximum upload file size in MiB |
| `HF_CACHE` | `~/.cache/huggingface` | Host Hugging Face cache mounted read-only (auto-uses `~/.cache/speech-spark/hf` if present) |
| `MEM_LIMIT` | `6g` | Docker container memory cap |
| `MEM_NEED_GIB` / `MEM_FLOOR_GIB` | `3` / `2` | Preflight / startup `MemAvailable` guards (`MEM_CHECK=0` overrides) |

---

## Verification

Run [`tools/verify_rumble.py`](tools/verify_rumble.py) against either the direct Spark server (`:8104`) or your LiteLLM gateway (`:4000`):

```bash
# Direct Rumble-2-Flash server (checks /health, /v1/models, /v1/audio/transcriptions, /v1/chat/completions)
python3 tools/verify_rumble.py --url http://<spark-ip>:8104

# Through LiteLLM gateway (checks /v1/models and /v1/audio/transcriptions with Bearer auth)
python3 tools/verify_rumble.py --url http://<spark-ip>:4000/v1 --api-key "$LITELLM_API_KEY" --litellm

# Test with a real audio clip instead of the built-in synthetic 16 kHz WAV
python3 tools/verify_rumble.py --url http://<spark-ip>:8104 --wav sample.wav
```
