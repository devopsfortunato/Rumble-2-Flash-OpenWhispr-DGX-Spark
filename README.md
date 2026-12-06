<h1 align="center">Rumble-2-Flash + OpenWhispr</h1>

<p align="center">
  <sub>by <a href="https://github.com/devopsfortunato">devopsfortunato</a></sub>
  <br>
  <sub><b>Reson8/Rumble-2-Flash</b> (0.5B Qwen3-ASR · 45 languages · ~1 GiB VRAM) on a DGX Spark or any NVIDIA CUDA GPU · <b>OpenWhispr Desktop</b> 100% local voice &amp; live meetings</sub>
</p>

<p align="center">
  <a href="https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/actions/workflows/ci.yml"><img src="https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/releases/latest"><img src="https://img.shields.io/github/v/release/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark?display_name=tag&amp;sort=semver" alt="Latest Release"></a>
</p>

Host **[Reson8/Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash)** (0.5B parameters, `Qwen3ASRForConditionalGeneration`, 45 languages, Apache 2.0) on an **NVIDIA DGX Spark** or **any NVIDIA CUDA GPU machine** (it needs only ~1 GiB of VRAM), then point **[OpenWhispr](https://github.com/OpenWhispr/openwhispr)** on your desktop (Windows, macOS or Linux) straight at `http://<server-ip>:8104/v1` for **100% self-hosted dictation, file uploads and live meeting Note Recording**. No cloud calls and no gateway are required.

- **Model (`Reson8/Rumble-2-Flash`, rev `92ec9141`):**
  - 0.5B `qwen3_asr` (`bfloat16`, single `971 MB` `model.safetensors`): 18-layer audio encoder (128 mel bins, 16 kHz) + 14-layer `qwen3` decoder.
  - Auto-detects or forces 45 languages and supports native Reson8 control tokens (`<digits>`/`<nodigits>`, `<filler>`/`<nofiller>`, `<verbatim>`/`<noverbatim>`).
  - **Small enough to share a GPU:** about **973 MiB** of GPU memory (**~1,022 MiB** peak), so it runs next to a local LLM server without restarting it (NeMo Parakeet needs ~4.7 GiB, with a ~8.1 GiB load spike).
- **OpenAI-compatible API (`app/server.py`, port `8104`):**
  - `POST /v1/audio/transcriptions`: OpenAI Whisper drop-in (`json`, `verbose_json`, `text`, `srt`, `vtt`). Short clips (`<= 30s`) decode in RAM in a single pass. Long meetings split on the lowest-energy 100 ms silence valley near each 30 s window and transcribe in parallel GPU batches (`BATCH_SIZE=16`).
  - `POST /v1/chat/completions`: vLLM-compatible multimodal `audio_url` / `input_audio` data URLs + `chat_template_kwargs`.
  - `GET /v1/models` and `GET /health` (active request count and CUDA MiB telemetry).
- **OpenWhispr live meetings unlocked (two paths):**
  - **Option A (source build):** a `git format-patch` series in `patches/openwhispr/` plus `openwhispr/build-from-source.ps1` / `.sh` for `OpenWhispr/openwhispr` `main`.
  - **Option B (binary patcher):** `openwhispr/patch_openwhispr_meetings.py` for installed `v1.12.2`+ Windows releases.
- **One command on the server:** `./start.sh` builds the image, downloads and verifies the model, launches the server on port `8104` and runs an audio smoke test. `./stop.sh` stops it.

---

## Architecture

```text
 Desktop (Windows / macOS / Linux)                 GPU server (DGX Spark or any NVIDIA CUDA GPU)
┌──────────────────────────────────────────┐      ┌──────────────────────────────────────────┐
│ OpenWhispr Desktop                       │      │ Rumble-2-Flash container                 │
│  ├─ Push-to-talk Dictation ──────────────┤      │  Reson8/Rumble-2-Flash (~1 GiB VRAM)     │
│  ├─ Live Note Recording (meetings) *     ├─────►│  POST /v1/audio/transcriptions           │
│  └─ File Uploads ────────────────────────┤ HTTP │  http://<server-ip>:8104/v1              │
│                                          │      └──────────────────────────────────────────┘
│  Note Formatting / Agents / Translation  │      ┌──────────────────────────────────────────┐
│   └─ optional local LLM ─────────────────┼─────►│ Any OpenAI-compatible local LLM          │
│      (built-in llama.cpp needs no server)│      │ Ollama, vLLM, llama-server, TensorFold,  │
│                                          │      │ LM Studio (optional)                     │
└──────────────────────────────────────────┘      └──────────────────────────────────────────┘
 * Live Note Recording needs Option A or Option B (see below).
```

All speech-to-text goes to Rumble-2-Flash. The LLM branch is optional and independent: use OpenWhispr's built-in on-device `llama.cpp`, or any OpenAI-compatible server you already run. See [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md) and [`openwhispr/config-template.json`](openwhispr/config-template.json) for the client setup.

---

## Standard OpenWhispr vs. This Recipe

| Capability | Standard OpenWhispr | With this recipe |
| --- | --- | --- |
| On-device local models (`whisper.cpp`, Parakeet, `llama.cpp`) | **Supported** | Unchanged |
| Self-hosted LAN/GPU server (`:8104`) for **Dictation** and **File Uploads** | **Supported** (`self-hosted` mode) | Unchanged; this repo provides the server (Rumble-2-Flash) |
| Self-hosted LAN/GPU server (`:8104`) for **Live Note Recording (Meetings)** | **Blocked** (`unsupportedSelfHosted` / "Coming Soon"), verified through `v1.12.2` and `main` `7d79a411` | **Unlocked** by Option A (source patch on `main`) or Option B (dynamic binary patcher for `v1.12.2`+) |
| Self-hosted or local LLM for Note Formatting, Agents and Translation | **Supported** | Unchanged; use any OpenAI-compatible server or the built-in `llama.cpp` |

In short: stock OpenWhispr already works with this server for dictation and uploads. You only need a patched OpenWhispr to record **live meetings** against a self-hosted server.

---

## Requirements

- **Server (DGX Spark or any NVIDIA CUDA GPU machine, `aarch64` or `x86_64`):**
  - Linux with Docker + NVIDIA Container Toolkit (user in the `docker` group).
  - About 1 GiB of free VRAM, ~3 GiB `MemAvailable` and ~5 GB free disk under `$HF_CACHE`.
  - The default `BASE_IMAGE` is `nvcr.io/nvidia/pytorch:26.07-py3` (multi-arch). Any CUDA-enabled PyTorch image works via `BASE_IMAGE=...`.
- **Desktop (OpenWhispr client, Windows / macOS / Linux):**
  - OpenWhispr, either built via Option A or installed `v1.12.2`+ and patched via Option B (only needed for live meetings), with network access to the server over LAN, VPN or Tailscale.
  - Python 3.10+ for `tools/verify_rumble.py`, `tools/meeting_notes.py` and Option B's patcher.

---

## Quick Start

On the GPU server:

```bash
git clone https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark.git
cd Rumble-2-Flash-OpenWhispr-DGX-Spark
./start.sh
```

On first run, `./start.sh` executes five steps:
1. Builds the `rumble-2-flash:v1` image from `BASE_IMAGE` (`ffmpeg`, `libsndfile1`, `transformers>=5.21.0`, FastAPI, Uvicorn) and verifies PyTorch CUDA + `Qwen3ASRForConditionalGeneration`.
2. Downloads `Reson8/Rumble-2-Flash` (`92ec9141`) into `$HF_CACHE/hub` and verifies `config.json` and `model.safetensors`.
3. Checks port availability and `MemAvailable` (without touching other running GPU containers).
4. Launches `rumble-2-flash` on `HOST:PORT` (default `0.0.0.0:8104`), warms CUDA kernels and reports GPU allocation.
5. Sends a synthetic WAV to `/v1/audio/transcriptions` to verify end-to-end serving.

Then, on your desktop, set OpenWhispr's self-hosted STT base URL to `http://<server-ip>:8104/v1` with model `rumble-2-flash` (see [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md)).

> [!WARNING]
> The server binds to `0.0.0.0` by default so desktops can reach it. On networks you do not fully trust, set `API_KEY` (clients then send it as a Bearer token), bind to a private interface with `HOST=<private-ip>`, or reach the server over a VPN such as Tailscale.

Common lifecycle commands (override via environment or a `.env` copied from [`.env.example`](.env.example)):

```bash
./start.sh restart                               # stop and start again
HOST=127.0.0.1 ./start.sh restart                # local only (e.g. behind a reverse proxy or gateway)
API_KEY=change-me ./start.sh restart             # require "Authorization: Bearer change-me" on /v1/*
DEFAULT_LANGUAGE=Italian ./start.sh restart      # force a default language instead of auto-detect
DEFAULT_FILLER=1 DEFAULT_VERBATIM=1 ./start.sh   # keep fillers ("um"/"uh") and verbatim repeats
BASE_IMAGE=<cuda-pytorch-image> ./start.sh       # use a different CUDA PyTorch base image
FOREGROUND=1 ./start.sh                          # stay attached to container logs
DRY_RUN=1 ./start.sh                             # print the docker run command and exit
./stop.sh                                        # stop container and free ~1 GiB of GPU memory
docker logs -f rumble-2-flash                    # follow server logs
```

---

## Dual API Usage

### 1. `POST /v1/audio/transcriptions` (OpenWhispr, `voxtype`, `meeting_notes.py`, any Whisper client)

```bash
# Simple JSON transcription (45-language auto-detect, digits on, fillers & stutters stripped)
curl -s http://<server-ip>:8104/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=json

# Timestamped meeting JSON with forced language and explicit control flags
curl -s http://<server-ip>:8104/v1/audio/transcriptions \
  -F file=@meeting.wav \
  -F language=it \
  -F response_format=verbose_json \
  -F digits=true \
  -F filler=false \
  -F verbatim=false

# Direct SRT or WebVTT subtitles
curl -s http://<server-ip>:8104/v1/audio/transcriptions \
  -F file=@meeting.wav \
  -F response_format=srt

# With API_KEY set on the server, add: -H "Authorization: Bearer $RUMBLE_API_KEY"
```

### 2. `POST /v1/chat/completions` (Multimodal `audio_url`)

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://<server-ip>:8104/v1", api_key="EMPTY")  # api_key = your API_KEY if set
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

Standard OpenWhispr supports `self-hosted` endpoints for Dictation and Uploads, but blocks `self-hosted` mode for **Live Note Recording (Meetings)** (`unsupportedSelfHosted`). If you only need dictation and uploads, skip this section and just configure OpenWhispr as in [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md). To record live meetings with OpenWhispr's local AEC and speaker separation against your own server, use one of two paths:

### Option A: Build from Source (`OpenWhispr/openwhispr` `main`) *(Recommended)*

Applies the patch series in `patches/openwhispr/*.patch` (verified on upstream `main` `7d79a411`) onto upstream `OpenWhispr/openwhispr` `main`. Note Recording then uses your saved OpenWhispr self-hosted base URL, model, custom headers and encrypted API key, with no hardcoded endpoints and no binary repackaging:

```powershell
# Windows (PowerShell)
.\openwhispr\build-from-source.ps1
```

```bash
# macOS / Linux
./openwhispr/build-from-source.sh
```

### Option B: Dynamic Binary Patcher (Installed `v1.12.2`+ on Windows)

If you prefer the official Windows installer (`C:\Program Files\OpenWhispr`), run `openwhispr/patch_openwhispr_meetings.py`. It leaves `C:\Program Files\OpenWhispr` untouched, discovers the hashed Vite bundles inside `resources/app.asar`, writes a patched side-by-side install into `%LOCALAPPDATA%\Programs\OpenWhispr`, and updates `OpenWhispr.exe`'s ASAR header SHA-256 integrity hash. Point it directly at Rumble:

```powershell
# Preview changes without writing files
python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8104/v1 --model rumble-2-flash --dry-run

# Apply the patch into %LOCALAPPDATA%\Programs\OpenWhispr, then verify ASAR + EXE integrity
python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8104/v1 --model rumble-2-flash
python openwhispr/patch_openwhispr_meetings.py --verify

# Same via environment variables (add --api-key only if the server sets API_KEY)
$env:RUMBLE_STT_URL   = "http://<server-ip>:8104/v1"
$env:RUMBLE_STT_MODEL = "rumble-2-flash"
python openwhispr/patch_openwhispr_meetings.py
```

Omit `--api-key` when the server runs without `API_KEY`. Then configure OpenWhispr Settings following [`openwhispr/WORKFLOW.md`](openwhispr/WORKFLOW.md) and [`openwhispr/config-template.json`](openwhispr/config-template.json). Disable auto-updates when using Option B so a later installer update does not switch you back to an unpatched `Program Files` launch.

---

## Companion Meeting CLI (`tools/meeting_notes.py`)

Record mic + system loopback (WASAPI on Windows, PulseAudio/PipeWire on Linux), transcribe with Rumble-2-Flash, optionally generate structured Markdown notes with a local LLM, save `notes.md` / `transcript.srt` / `transcript.json` under `~/Meetings/`, and push the result into OpenWhispr over its local CLI bridge (`~/.openwhispr/cli-bridge.json`, port `8200`):

```bash
# Speech-to-text (default http://127.0.0.1:8104/v1)
export RUMBLE_URL="http://<server-ip>:8104/v1"        # alias: STT_URL
# export RUMBLE_API_KEY="..."                         # only if the server sets API_KEY

# Optional note generation with any OpenAI-compatible local LLM
# (Ollama, vLLM, llama-server, TensorFold, LM Studio, or LiteLLM).
# Leave LLM_URL unset to run transcribe-only.
export LLM_URL="http://<llm-host>:11434/v1"
export LLM_MODEL="<your-model>"

python3 tools/meeting_notes.py record "Weekly Sync"
python3 tools/meeting_notes.py transcribe call.m4a "Customer Review" --language auto
python3 tools/meeting_notes.py export-openwhispr ~/Obsidian/OpenWhispr
```

---

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh). Override them from the environment or a local `.env` file (environment wins):

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Bind address (`127.0.0.1` for local-only, or a private/VPN IP) |
| `PORT` | `8104` | HTTP listen port |
| `SERVED_NAME` | `rumble-2-flash` | Model ID advertised by `/v1/models` |
| `API_KEY` | *(empty)* | Optional Bearer token required on `/v1/*` |
| `MODEL_ID` | `Reson8/Rumble-2-Flash` | Hugging Face model ID |
| `MODEL_REVISION` | `92ec9141...` | Pinned Hugging Face commit SHA (auto-cleared if `MODEL_ID` is overridden) |
| `BASE_IMAGE` | `nvcr.io/nvidia/pytorch:26.07-py3` | Base image (multi-arch `aarch64` + `x86_64`; override with any CUDA PyTorch image) |
| `IMAGE` | `rumble-2-flash:v1` | Name of the image built by `./start.sh` |
| `DTYPE` | `bf16` | Model weights precision (`bf16` or `fp16`) |
| `DEFAULT_LANGUAGE` | *(empty)* | Default language (empty = auto-detect across 45 languages, or `"English"`, `"Italian"`, `"en"`, `"it"`, ...) |
| `DEFAULT_DIGITS` | `1` | `1` formats numbers as digits (`<digits>`), `0` writes words (`<nodigits>`) |
| `DEFAULT_FILLER` | `0` | `0` strips `"um"`/`"uh"` fillers (`<nofiller>`), `1` keeps them (`<filler>`) |
| `DEFAULT_VERBATIM` | `0` | `0` collapses repeated stutter words (`<noverbatim>`), `1` keeps repeats (`<verbatim>`) |
| `BATCH_SIZE` | `16` | Parallel GPU batch size for multi-chunk meeting audio (`1..64`) |
| `CHUNK_SECONDS` | `30` | Silence-aware target chunk duration in seconds for long audio (`5..120`) |
| `MAX_NEW_TOKENS` | `448` | Max generated tokens per audio chunk |
| `MAX_UPLOAD_MB` | `500` | Maximum upload file size in MiB |
| `HF_CACHE` | `~/.cache/huggingface` | Host Hugging Face cache mounted read-only |
| `MEM_LIMIT` | `6g` | Docker container memory cap |
| `MEM_NEED_GIB` / `MEM_FLOOR_GIB` | `3` / `2` | Preflight / startup `MemAvailable` guards (`MEM_CHECK=0` overrides) |

---

## Verification

Run [`tools/verify_rumble.py`](tools/verify_rumble.py) against the server:

```bash
# Direct Rumble-2-Flash server (checks /health, /v1/models, /v1/audio/transcriptions, /v1/chat/completions)
python3 tools/verify_rumble.py --url http://<server-ip>:8104

# With API_KEY set on the server
python3 tools/verify_rumble.py --url http://<server-ip>:8104 --api-key "$RUMBLE_API_KEY"

# Test with a real audio clip instead of the built-in synthetic 16 kHz WAV
python3 tools/verify_rumble.py --url http://<server-ip>:8104 --wav sample.wav
```

---

## Optional: Serving Behind LiteLLM

Rumble-2-Flash does not need a gateway. If you already run a [LiteLLM](https://github.com/BerriAI/litellm) proxy and want one endpoint for several backends, merge [`litellm/rumble-entry.yaml`](litellm/rumble-entry.yaml) under `model_list:` in your `litellm_config.yaml` (with `litellm_settings: { drop_params: true }`), then use `http://<litellm-host>:4000/v1` as the base URL with your LiteLLM key. To check it:

```bash
python3 tools/verify_rumble.py --url http://<litellm-host>:4000/v1 --api-key "$LITELLM_API_KEY" --litellm
```
