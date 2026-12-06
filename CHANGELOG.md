# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).

## [Unreleased]

## [1.0.0] - 2026-12-06

### Added

- **Single-command DGX Spark ASR serving recipe** (`start.sh`, `stop.sh`, `scripts/config.sh`, `scripts/prepare.sh`, `scripts/banner.sh`, `.env.example`) for [`Reson8/Rumble-2-Flash`](https://huggingface.co/Reson8/Rumble-2-Flash) (`92ec9141`, 0.5B `Qwen3-ASR`, 45 languages, `bfloat16`, ~973 MiB GPU) designed to coexist alongside TensorFold LLMs on a single 128 GB NVIDIA DGX Spark.
- **Dual OpenAI-compatible FastAPI server (`app/server.py`)**:
  - `POST /v1/audio/transcriptions` (OpenAI Whisper drop-in with `json`, `verbose_json`, `text`, `srt`, and `vtt` outputs, single-pass RAM decode for short dictation clips, silence-valley 30s chunking + `BATCH_SIZE=16` GPU batching for long meetings, and Reson8 `<digits>`, `<nofiller>`, `<noverbatim>` control knobs).
  - `POST /v1/chat/completions` (vLLM-compatible multimodal `audio_url` / `input_audio` base64 data URLs + `chat_template_kwargs`).
  - `GET /v1/models` and `GET /health` (live request counter and CUDA MiB telemetry).
- **LiteLLM gateway snippet (`litellm/rumble-entry.yaml`)**: exposes `rumble-2-flash` STT alongside companion Spark local LLM aliases (`qwen4-35b-a3b` and `qwen3.8-flash-next-nothink`) behind one OpenAI-compatible endpoint.
- **OpenWhispr self-hosted workflow & integration (`openwhispr/`, `patches/openwhispr/`)**:
  - Complete zero-cloud workflow documentation (`openwhispr/WORKFLOW.md`) and configuration reference (`openwhispr/config-template.json`).
  - Option A source-build path (`patches/openwhispr/*.patch`, `openwhispr/build-from-source.ps1`, `openwhispr/build-from-source.sh`) unlocking native `self-hosted` Live Note Recording on latest `OpenWhispr/openwhispr` `main`.
  - Option B version-agnostic binary patcher (`openwhispr/patch_openwhispr_meetings.py`) unlocking `self-hosted` Live Note Recording on installed `v1.12.2`+ releases into `%LOCALAPPDATA%\Programs\OpenWhispr` with ASAR integrity verification.
- **Companion tools (`tools/`)**:
  - `tools/meeting_notes.py`: cross-platform (Windows WASAPI loopback + Linux PulseAudio/PipeWire) meeting recorder, Rumble-2-Flash transcriber, local LLM Markdown note generator, and OpenWhispr CLI bridge (`:8200`) sync & Markdown/Obsidian exporter.
  - `tools/verify_rumble.py`: stdlib-only end-to-end health, `/v1/models`, synthetic 16 kHz WAV `/v1/audio/transcriptions`, and `/v1/chat/completions` smoke verifier.
- **Repository hygiene & CI**: `.gitignore`, `.gitattributes` (strict LF), `.gitleaks.toml`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `LICENSE`, `NOTICE`, `CREDITS.md`, and `CONTRIBUTING.md`.

[Unreleased]: https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/devopsfortunato/Rumble-2-Flash-OpenWhispr-DGX-Spark/releases/tag/v1.0.0
