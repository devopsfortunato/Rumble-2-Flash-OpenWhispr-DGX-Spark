# OpenWhispr + DGX Spark Local Voice & Meeting Workflow

This guide documents a **100% self-hosted, zero-cloud** OpenWhispr setup backed by an **NVIDIA DGX Spark** running:

1. **`Reson8/Rumble-2-Flash`** (`:8104`, ~973 MiB GPU) for multilingual speech-to-text across dictation, uploads, and live meeting recording.
2. **A companion local LLM** (`:8888`, such as [`Qwen4-35B-A3B-FP8` on TensorFold](https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold) or a non-thinking alias like `qwen3.8-flash-next-nothink`) for dictation agents, chat, note formatting, and translation.
3. **LiteLLM** (`:4000`) as a single OpenAI-compatible gateway over LAN or Tailscale.

---

## Architecture

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ Local Workstation (Windows / macOS / Linux)                               │
│                                                                           │
│  OpenWhispr Desktop                                                       │
│   ├─ Push-to-Talk Dictation (Shift+Tab) ──────────────┐                   │
│   ├─ File Uploads ────────────────────────────────────┤                   │
│   ├─ Live Note Recording (AEC + Speaker Separation) ──┤                   │
│   │   [unlocked via Option A source patch or Option B binary patch]       │
│   ├─ Dictation / Chat / Note Formatting / Translation ┼─────────┐         │
│   ├─ Local Semantic Search (all-MiniLM-L6-v2 + Qdrant)│         │         │
│   └─ Local CLI Bridge (127.0.0.1:8200) ◄── tools/meeting_notes.py         │
└───────────────────────────────────────────────────────┼─────────┼─────────┘
                                                        │         │
                     POST /v1/audio/transcriptions      │         │ POST /v1/chat/completions
                                                        ▼         ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ NVIDIA DGX Spark (128 GB Unified Memory)                                  │
│                                                                           │
│  LiteLLM Gateway (:4000)  [litellm_settings.drop_params: true]            │
│   ├─ rumble-2-flash ──────────► Rumble-2-Flash Container (:8104, ~1 GiB)  │
│   └─ qwen4-35b-a3b / nothink ─► TensorFold Local LLM (:8888)              │
└───────────────────────────────────────────────────────────────────────────┘
```

No audio, transcript, screen context, or note ever leaves your local network or Tailscale mesh.

---

## 1. OpenWhispr Account & Privacy Baseline

Use [`config-template.json`](config-template.json) as your checklist when configuring OpenWhispr:

- **Account:** Skip sign-in (`skipAuth: true`, `isSignedIn: false`).
- **Auto-updates:** Disable auto-updates when running a patched binary (`autoUpdatesEnabled: false`) so an upstream update does not overwrite or supersede your patched copy with an unpatched installer.
- **Encrypted keys:** Enter your LiteLLM key (`YOUR_LITELLM_KEY`) in the OpenWhispr Settings UI under each custom/self-hosted section. OpenWhispr stores credentials encrypted on disk (`AppData/Roaming/open-whispr/secure-keys/*.enc` on Windows).

---

## 2. Speech-to-Text (STT) Settings

Point all three STT surfaces at the Spark LiteLLM endpoint (`http://<spark-ip>:4000/v1`) or directly at Rumble (`http://<spark-ip>:8104/v1`):

| Surface | Mode | Provider | Base URL | Model |
| --- | --- | --- | --- | --- |
| **Dictation** | `self-hosted` | `custom` | `http://<spark-ip>:4000/v1` | `rumble-2-flash` |
| **Live Note Recording (Meetings)** | `self-hosted` | `custom` | `http://<spark-ip>:4000/v1` | `rumble-2-flash` |
| **Uploads** | `self-hosted` | `custom` | `http://<spark-ip>:4000/v1` | `rumble-2-flash` |

Recommended dictation ergonomics:
- **Hotkey:** `Shift+Tab` in `push` (push-to-talk) mode.
- **Language:** `auto` (Rumble-2-Flash auto-detects across 45 languages and strips `"um"`/`"uh"` fillers + stutters by default).
- **Custom dictionary:** Add domain terms (project names, acronyms, product names) and enable `autoLearnCorrections`.

### Unlocking Self-Hosted Live Note Recording

Upstream OpenWhispr disables `self-hosted` mode for Live Note Recording (`unsupportedSelfHosted`). Choose one of the two repository-supported integration paths:

- **Option A — Build from latest `OpenWhispr/openwhispr` `main` (recommended):**
  Applies `patches/openwhispr/*.patch` cleanly onto upstream `main` and builds a native OpenWhispr app with first-class `self-hosted` Note Recording (preserving OpenWhispr's local AEC and live speaker separation while posting chunks to your configured self-hosted `/audio/transcriptions` endpoint).
  See `openwhispr/build-from-source.ps1` (Windows) or `openwhispr/build-from-source.sh` (macOS/Linux).
- **Option B — Binary patcher for installed releases (`v1.12.2`+):**
  Dynamically locates hashed renderer assets inside `resources/app.asar`, unlocks `self-hosted` Note Recording into a side-by-side user install (`%LOCALAPPDATA%\Programs\OpenWhispr`), and updates `OpenWhispr.exe` ASAR header SHA-256 integrity without touching `C:\Program Files\OpenWhispr`.
  See `openwhispr/patch_openwhispr_meetings.py`.

---

## 3. Companion Local LLM Agents (Zero Cloud)

Wire every OpenWhispr LLM surface to your Spark LiteLLM gateway (`http://<spark-ip>:4000/v1`) using a fast non-thinking alias such as `qwen3.8-flash-next-nothink` (or `qwen4-35b-a3b`):

| Surface | Mode | Provider | Model | Notes |
| --- | --- | --- | --- | --- |
| **Dictation Agent** | `self-hosted` | `custom` | `qwen3.8-flash-next-nothink` | Enable screen context (`voiceAgentScreenContext`) if desired |
| **Chat Agent** | `self-hosted` | `custom` | `qwen3.8-flash-next-nothink` | Queries your notes & transcripts locally |
| **Note Formatting** | `self-hosted` | `custom` | `qwen3.8-flash-next-nothink` | Formats raw meeting transcripts into structured Markdown |
| **Translation** | `self-hosted` | `custom` | `qwen3.8-flash-next-nothink` | Local multilingual translation |

Because Rumble-2-Flash already outputs clean punctuation, digits (`<digits>`), and filler-free text (`<nofiller><noverbatim>`), you can leave the separate post-dictation cleanup model disabled (`useCleanupModel: false`) for lowest push-to-talk latency.

---

## 4. Local Knowledge Base & CLI Bridge (`:8200`)

OpenWhispr indexes your notes locally with **ONNX `all-MiniLM-L6-v2` embeddings** stored in a local **Qdrant** collection (`~/.cache/openwhispr/qdrant-data`), and exposes a localhost-only bridge described in `~/.openwhispr/cli-bridge.json` (default port `8200`, bearer token generated per install).

The companion CLI [`../tools/meeting_notes.py`](../tools/meeting_notes.py) integrates directly with that bridge:

```bash
# Set connection once (never hardcode keys in scripts)
export LITELLM_URL="http://<spark-ip>:4000/v1"
export LITELLM_API_KEY="YOUR_LITELLM_KEY"

# Record mic + system loopback (WASAPI on Windows, PulseAudio/PipeWire on Linux),
# transcribe with Rumble-2-Flash, summarize with your local LLM, save to ~/Meetings/,
# and automatically push the structured meeting note into OpenWhispr (:8200):
python3 tools/meeting_notes.py record "Architecture Review"

# Or run in background:
python3 tools/meeting_notes.py start "Architecture Review"
python3 tools/meeting_notes.py stop

# Transcribe & summarize any existing recording (.wav, .mp3, .m4a, .mp4, .webm):
python3 tools/meeting_notes.py transcribe recording.m4a "Customer Call"

# Export all OpenWhispr notes to a Markdown / Obsidian folder:
python3 tools/meeting_notes.py export-openwhispr ~/Obsidian/OpenWhispr
```

---

## 5. Windows Side-by-Side Autostart Note (Option B)

If you use the binary patcher (Option B), Windows auto-updates install unpatched releases into `C:\Program Files\OpenWhispr\OpenWhispr.exe`, while the patcher writes the patched copy to `%LOCALAPPDATA%\Programs\OpenWhispr\OpenWhispr.exe`.

To make sure your patched copy launches at login:
1. Disable auto-updates inside OpenWhispr Settings.
2. Quit the running `Program Files` instance from the system tray.
3. Launch `%LOCALAPPDATA%\Programs\OpenWhispr\OpenWhispr.exe` and update your Start Menu / Startup shortcut to point there (or switch to Option A's source build).
