# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

## [Unreleased]

## [1.0.0] - 2026-12-06

### Added

- **Single-command Rumble-2-Flash serving recipe** (`start.sh`, `stop.sh`, `scripts/config.sh`, `scripts/prepare.sh`, `scripts/banner.sh`, `.env.example`) for [`Reson8/Rumble-2-Flash`](https://huggingface.co/Reson8/Rumble-2-Flash) (`92ec9141`, 0.5B `Qwen3-ASR`, 45 languages, `bfloat16`, ~973 MiB GPU) targeting an **NVIDIA DGX Spark or any NVIDIA CUDA GPU Linux machine** (`aarch64` or `x86_64`, >= 2 GiB VRAM) with `HOST=0.0.0.0`, `PORT=8104`, and no gateway required.
- **OpenAI-compatible FastAPI server (`app/server.py`)**:
  - `POST /v1/audio/transcriptions` (OpenAI Whisper drop-in with `json`, `verbose_json`, `text`, `srt`, and `vtt` outputs, single-pass RAM decode for short dictation clips, silence-valley 30s chunking + `BATCH_SIZE=16` GPU batching for long meetings, and Reson8 `<digits>`, `<nofiller>`, `<noverbatim>` control knobs).
  - `POST /v1/chat/completions` (vLLM-compatible multimodal `audio_url` / `input_audio` base64 data URLs + `chat_template_kwargs`).
  - `GET /v1/models` and `GET /health` (live request counter and CUDA MiB telemetry).
- **OpenWhispr self-hosted workflow & live meeting integration (`openwhispr/`, `patches/openwhispr/`)**:
  - **Standard OpenWhispr vs. This Recipe** matrix clarifying that standard OpenWhispr supports on-device models and self-hosted Dictation/Uploads, while self-hosted Live Note Recording is blocked upstream (`unsupportedSelfHosted`, verified through `v1.12.2` and `main` `7d79a411`) and unlocked here.
  - **Option A — Source build from latest `OpenWhispr/openwhispr` `main`** (`patches/openwhispr/0001-feat-meetings-support-self-hosted-endpoints-for-live.patch`, `openwhispr/build-from-source.ps1`, `openwhispr/build-from-source.sh`) unlocking native `self-hosted` Live Note Recording with local AEC and automatic speaker separation.
  - **Option B — Version-agnostic Windows binary patcher** (`openwhispr/patch_openwhispr_meetings.py`) unlocking `self-hosted` Live Note Recording on installed `v1.12.2`+ releases into `%LOCALAPPDATA%\Programs\OpenWhispr` with dynamic Vite asset discovery, optional API key, and full ASAR + EXE SHA-256 verification.
  - Zero-cloud workflow guide (`openwhispr/WORKFLOW.md`) and model-agnostic configuration reference (`openwhispr/config-template.json`) connecting OpenWhispr directly to `http://<server-ip>:8104/v1` with optional local LLM choices (built-in `llama.cpp`, Ollama, vLLM, `llama-server`, TensorFold, LM Studio).
- **Companion tools (`tools/`)**:
  - `tools/meeting_notes.py`: cross-platform (Windows WASAPI loopback + Linux PulseAudio/PipeWire) meeting recorder, direct Rumble-2-Flash transcriber (`RUMBLE_URL` / `STT_URL`), optional independent local LLM Markdown summarizer (`LLM_URL` / `LLM_MODEL`), and OpenWhispr CLI bridge (`:8200`) sync & Markdown/Obsidian exporter.
  - `tools/verify_rumble.py`: stdlib-only end-to-end health, `/v1/models`, synthetic 16 kHz WAV `/v1/audio/transcriptions`, and `/v1/chat/completions` smoke verifier.
- **Optional LiteLLM snippet (`litellm/rumble-entry.yaml`)**: minimal `rumble-2-flash` `audio_transcription` entry plus commented generic local-LLM placeholder for users running a LiteLLM proxy.
- **Repository hygiene, CI & Release automation**: `.gitignore`, `.gitattributes` (strict LF), `.gitleaks.toml`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.github/release.yml`, `LICENSE`, `NOTICE`, `CREDITS.md`, and `CONTRIBUTING.md`.

[Unreleased]: https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/releases/tag/v1.0.0
