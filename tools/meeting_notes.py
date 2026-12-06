#!/usr/bin/env python3
"""Meeting recorder, Rumble-2-Flash transcriber, local LLM note generator, and OpenWhispr/Markdown bridge.

Commands:
  python tools/meeting_notes.py start "Weekly Sync" [--language auto]    record mic + system loopback in background
  python tools/meeting_notes.py stop                                     stop recording, transcribe, summarize, and sync
  python tools/meeting_notes.py record "Weekly Sync"                     record in foreground (Ctrl+C to stop & process)
  python tools/meeting_notes.py transcribe FILE "Weekly Sync"            transcribe & summarize an existing audio/video file
  python tools/meeting_notes.py export-openwhispr [DEST_DIR]             export OpenWhispr notes to Markdown / Obsidian folder

Configuration (CLI flags override environment variables):
  LITELLM_URL / --url             OpenAI-compatible base URL (default: http://127.0.0.1:4000/v1)
  LITELLM_API_KEY / --api-key     Bearer token for LiteLLM or direct Rumble server (optional)
  STT_MODEL / --stt-model         STT model ID (default: rumble-2-flash)
  LLM_MODEL / --llm-model         Companion LLM model ID for notes (default: qwen3.8-flash-next-nothink)
  OUT_DIR / --out-dir             Output folder for notes & transcripts (default: ~/Meetings)

Pipeline:
  1. STT: Sends audio to Reson8/Rumble-2-Flash via LiteLLM or direct server (/v1/audio/transcriptions, verbose_json).
  2. LLM Notes: Sends the timestamped transcript to your local Spark LLM (/v1/chat/completions) for structured Markdown notes.
  3. Storage & Sync: Writes notes.md, transcript.md, transcript.srt, transcript.json to OUT_DIR/<date>_<slug>/ and
     pushes the note into OpenWhispr via its local CLI bridge (~/.openwhispr/cli-bridge.json) when running.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path

DEFAULT_URL = (
    os.environ.get("LITELLM_URL")
    or os.environ.get("OPENAI_BASE_URL")
    or "http://127.0.0.1:4000/v1"
).rstrip("/")
DEFAULT_API_KEY = (
    os.environ.get("LITELLM_API_KEY")
    or os.environ.get("LITELLM_KEY")
    or os.environ.get("API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or ""
)
DEFAULT_STT_MODEL = os.environ.get("STT_MODEL", "rumble-2-flash")
DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.8-flash-next-nothink")
DEFAULT_OUT_DIR = Path(os.environ.get("OUT_DIR", str(Path.home() / "Meetings")))
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local" / "state"))) / "rumble-meetings"
STATE_FILE = STATE_DIR / "recording.json"
BRIDGE_FILE = Path.home() / ".openwhispr" / "cli-bridge.json"
IS_WIN = os.name == "nt"
RATE = 16000

NOTE_SYSTEM_PROMPT = """Convert the provided meeting transcript into accurate, comprehensive, easy-to-scan notes in Markdown.
Priorities, in order: factual accuracy, preservation of specifics, complete coverage of substantive topics, clear decisions and action items, concise presentation.

RULES:
- Use only information supported by the transcript. Never invent facts, decisions, owners, deadlines, or names.
- Keep the exact names of people, projects, tools, acronyms, numbers, dates, and technical terms.
- Structure the output with these Markdown sections:
  ## Executive Summary
  ## Key Discussion Points
  ## Decisions Made
  ## Action Items & Next Steps
"""


@dataclass
class ClientConfig:
    base_url: str
    api_key: str
    stt_model: str
    llm_model: str
    skip_summary: bool = False

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}


def say(msg: str) -> None:
    print(f"[meeting-notes] {msg}", flush=True)


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return s[:48] or "meeting"


def fmt_hms(seconds: float) -> str:
    s = int(round(seconds))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(segments: list[dict]) -> str:
    blocks = []
    for i, seg in enumerate(segments, 1):
        start = fmt_srt_time(float(seg.get("start") or 0.0))
        end = fmt_srt_time(float(seg.get("end") or 0.0))
        txt = (seg.get("text") or "").strip()
        blocks.append(f"{i}\n{start} --> {end}\n{txt}\n")
    return "\n".join(blocks)


def record_windows(out: Path, stop_file: Path) -> None:
    """Mic + system audio (WASAPI loopback) -> 16 kHz mono WAV."""
    try:
        import numpy as np
        import pyaudiowpatch as pa
    except ImportError as exc:
        sys.exit(
            f"Windows recording requires numpy and pyaudiowpatch ({exc}). "
            "Install with: pip install numpy pyaudiowpatch"
        )

    p = pa.PyAudio()
    wasapi = p.get_host_api_info_by_type(pa.paWASAPI)
    speakers = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
    if not speakers.get("isLoopbackDevice"):
        speakers = next(d for d in p.get_loopback_device_info_generator() if speakers["name"] in d["name"])
    mic = p.get_device_info_by_index(wasapi["defaultInputDevice"])

    sources = []

    class Source:
        def __init__(self, dev: dict, idx: int) -> None:
            self.dev, self.written, self.t0 = dev, 0, None
            self.raw_path = out.with_suffix(f".{idx}.raw")
            self.raw = open(self.raw_path, "wb")
            self.ch, self.sr = int(dev["maxInputChannels"]), int(dev["defaultSampleRate"])
            self.stream = p.open(
                format=pa.paInt16,
                channels=self.ch,
                rate=self.sr,
                input=True,
                input_device_index=dev["index"],
                frames_per_buffer=1024,
                stream_callback=self.cb,
            )

        def cb(self, data: bytes, _frames: int, _info: dict, _status: int) -> tuple[None, int]:
            x = np.frombuffer(data, dtype=np.int16).reshape(-1, self.ch).mean(axis=1)
            n = max(1, int(len(x) * RATE / self.sr))
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)
            now = time.monotonic()
            self.t0 = self.t0 or now - len(x) / RATE
            gap = int((now - self.t0) * RATE) - self.written - len(x)
            if gap > RATE * 0.3:
                self.raw.write(bytes(gap * 2))
                self.written += gap
            self.raw.write(x.tobytes())
            self.written += len(x)
            return (None, pa.paContinue)

    for idx, dev in enumerate((mic, speakers)):
        sources.append(Source(dev, idx))
    say(f"recording: mic '{mic['name']}' + system '{speakers['name']}'")
    started = time.monotonic()
    try:
        while not stop_file.exists():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    total = int((time.monotonic() - started) * RATE)
    for s in sources:
        s.stream.stop_stream()
        s.stream.close()
        s.raw.close()
    p.terminate()
    arrays = []
    for s in sources:
        a = np.fromfile(s.raw_path, dtype=np.int16).astype(np.int32)
        arrays.append(np.pad(a, (0, max(0, total - len(a)))))
        s.raw_path.unlink(missing_ok=True)
    n = min(len(a) for a in arrays)
    mix = np.clip(sum(a[:n] for a in arrays), -32768, 32767).astype(np.int16)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(mix.tobytes())


def record_linux(out: Path, stop_file: Path) -> None:
    """Mic + system audio (PulseAudio/PipeWire via pactl + ffmpeg) -> 16 kHz mono WAV."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg not found in PATH")
    pactl = shutil.which("pactl")
    if not pactl:
        sys.exit("pactl not found in PATH (install pulseaudio-utils / pipewire-pulse)")
    sink = subprocess.run([pactl, "get-default-sink"], capture_output=True, text=True, check=False).stdout.strip()
    source = subprocess.run([pactl, "get-default-source"], capture_output=True, text=True, check=False).stdout.strip()
    if not sink or not source:
        sys.exit("pactl found no default sink/source")
    say(f"recording: mic '{source}' + system '{sink}.monitor'")
    cmd = [
        ffmpeg, "-loglevel", "error", "-y",
        "-f", "pulse", "-i", source,
        "-f", "pulse", "-i", f"{sink}.monitor",
        "-filter_complex", "amix=inputs=2:duration=longest:normalize=0",
        "-ac", "1", "-ar", str(RATE), str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        while proc.poll() is None and not stop_file.exists():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    if proc.poll() is None and proc.stdin:
        proc.stdin.write(b"q")
        proc.stdin.flush()
        proc.wait(timeout=15)


def run_recorder(out: Path, stop_file: Path) -> None:
    (record_windows if IS_WIN else record_linux)(out, stop_file)


def multipart_body(fields: dict[str, str], filepath: Path) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields.items():
        if v not in (None, ""):
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
            )
    mime = mimetypes.guess_type(filepath.name)[0] or "application/octet-stream"
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filepath.name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
        + filepath.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def transcribe_audio(cfg: ClientConfig, audio_path: Path, language: str = "") -> dict:
    fields = {
        "model": cfg.stt_model,
        "response_format": "verbose_json",
    }
    if language and language.lower() != "auto":
        fields["language"] = language
    body, ctype = multipart_body(fields, audio_path)
    headers = {"Content-Type": ctype, **cfg.auth_headers()}
    req = urllib.request.Request(
        f"{cfg.base_url}/audio/transcriptions",
        data=body,
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def summarize_transcript(cfg: ClientConfig, title: str, transcript_md: str) -> str:
    payload = {
        "model": cfg.llm_model,
        "temperature": 0.2,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": NOTE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Meeting Title: {title}\n\nTranscript:\n{transcript_md}"},
        ],
    }
    headers = {"Content-Type": "application/json", **cfg.auth_headers()}
    req = urllib.request.Request(
        f"{cfg.base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return (data["choices"][0]["message"].get("content") or "").strip()


def push_to_openwhispr(title: str, content: str, source_file: str, duration_s: float) -> dict | None:
    if not BRIDGE_FILE.is_file():
        return None
    try:
        bridge = json.loads(BRIDGE_FILE.read_text(encoding="utf-8"))
        port = bridge["port"]
        token = bridge["token"]
        payload = {
            "title": title,
            "content": content,
            "note_type": "meeting",
            "source_file": source_file,
            "audio_duration_seconds": round(duration_s, 1),
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/notes/create",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8")).get("data")
    except Exception as exc:
        say(f"note: OpenWhispr bridge push skipped ({exc})")
        return None


def process_audio(
    cfg: ClientConfig,
    audio_path: Path,
    title: str,
    language: str = "",
    out_dir: Path = DEFAULT_OUT_DIR,
    sync_ow: bool = True,
) -> Path:
    if not audio_path.is_file():
        sys.exit(f"audio file not found: {audio_path}")
    t0 = time.perf_counter()
    say(f"transcribing '{audio_path.name}' ({audio_path.stat().st_size / 1e6:.2f} MB) with {cfg.stt_model} via {cfg.base_url}...")
    stt = transcribe_audio(cfg, audio_path, language)
    t_stt = time.perf_counter() - t0

    full_text = (stt.get("text") or "").strip()
    segments = stt.get("segments") or []
    duration = float(stt.get("duration") or 0.0)
    det_lang = stt.get("language") or language or "auto"
    say(f"transcribed {duration:.1f}s audio in {t_stt:.2f}s ({duration / max(0.01, t_stt):.1f}x realtime, lang={det_lang})")

    if segments:
        lines = [
            f"- **[{fmt_hms(float(s.get('start') or 0))} -> {fmt_hms(float(s.get('end') or 0))}]** {(s.get('text') or '').strip()}"
            for s in segments
            if (s.get("text") or "").strip()
        ]
        transcript_formatted = "\n".join(lines)
    else:
        transcript_formatted = full_text

    if cfg.skip_summary:
        summary_md = "_Summary skipped (`--no-summary`)._"
    else:
        say(f"generating structured meeting notes with {cfg.llm_model}...")
        t1 = time.perf_counter()
        summary_md = summarize_transcript(cfg, title, transcript_formatted)
        t_llm = time.perf_counter() - t1
        say(f"generated meeting notes in {t_llm:.2f}s")

    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    date_iso = time.strftime("%Y-%m-%d %H:%M:%S")
    dest = out_dir / f"{stamp}_{slugify(title)}"
    dest.mkdir(parents=True, exist_ok=True)

    full_note_md = (
        f"---\n"
        f'title: "{title}"\n'
        f'date: "{date_iso}"\n'
        f"duration_seconds: {round(duration, 1)}\n"
        f'language: "{det_lang}"\n'
        f'stt_model: "{cfg.stt_model}"\n'
        f'llm_model: "{cfg.llm_model}"\n'
        f"tags:\n  - meeting\n  - rumble-2-flash\n"
        f"---\n\n"
        f"# {title}\n\n"
        f"{summary_md}\n\n"
        f"---\n\n"
        f"## Timestamped Transcript\n\n"
        f"{transcript_formatted}\n"
    )

    (dest / "notes.md").write_text(full_note_md, encoding="utf-8")
    (dest / "transcript.md").write_text(f"# {title} — Transcript\n\n{transcript_formatted}\n", encoding="utf-8")
    (dest / "transcript.txt").write_text(full_text + "\n", encoding="utf-8")
    (dest / "transcript.json").write_text(json.dumps(stt, indent=2, ensure_ascii=False), encoding="utf-8")
    if segments:
        (dest / "transcript.srt").write_text(build_srt(segments), encoding="utf-8")

    if sync_ow:
        ow_note = push_to_openwhispr(title, full_note_md, str(audio_path), duration)
        if ow_note:
            say(f"synced note to OpenWhispr (note id={ow_note.get('id')})")

    say(f"saved notes & transcript -> {dest / 'notes.md'}")
    return dest


def export_openwhispr_notes(dest_dir: Path) -> None:
    if not BRIDGE_FILE.is_file():
        sys.exit(f"OpenWhispr CLI bridge file not found at {BRIDGE_FILE} (is OpenWhispr running?)")
    bridge = json.loads(BRIDGE_FILE.read_text(encoding="utf-8"))
    req = urllib.request.Request(
        f"http://127.0.0.1:{bridge['port']}/v1/notes/list?limit=100",
        headers={"Authorization": f"Bearer {bridge['token']}"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        notes = json.loads(resp.read().decode("utf-8")).get("data") or []
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for n in notes:
        nid = n.get("id")
        title = n.get("title") or f"Note {nid}"
        content = n.get("content") or ""
        created = (n.get("created_at") or "")[:10] or time.strftime("%Y-%m-%d")
        fname = f"{created}_{nid}_{slugify(title)}.md"
        body = content if content.startswith("---") else f"# {title}\n\n{content}\n"
        (dest_dir / fname).write_text(body, encoding="utf-8")
        count += 1
    say(f"exported {count} OpenWhispr note(s) to {dest_dir}")


def pid_alive(pid: int) -> bool:
    if IS_WIN:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True, check=False).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def cmd_start(a: argparse.Namespace) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if STATE_FILE.exists():
        sys.exit(f"a recording is already running ({STATE_FILE}); run 'stop' first")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out, stop_file = STATE_DIR / f"{stamp}.wav", STATE_DIR / f"{stamp}.stop"
    args = [sys.executable, os.path.abspath(__file__), "_recorder", str(out), str(stop_file)]
    kw: dict = {"creationflags": 0x00000008 | 0x00000200} if IS_WIN else {"start_new_session": True}
    with open(STATE_DIR / "recorder.log", "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(args, stdout=log_f, stderr=subprocess.STDOUT, **kw)
    STATE_FILE.write_text(
        json.dumps({"pid": proc.pid, "wav": str(out), "stop": str(stop_file), "title": a.title, "language": a.language}),
        encoding="utf-8",
    )
    time.sleep(2)
    if proc.poll() is not None:
        STATE_FILE.unlink(missing_ok=True)
        sys.exit("recorder failed to start:\n" + (STATE_DIR / "recorder.log").read_text(encoding="utf-8", errors="replace"))
    say(f"recording '{a.title}' in background (stop with: python tools/meeting_notes.py stop)")


def cmd_stop(a: argparse.Namespace, cfg: ClientConfig) -> None:
    if not STATE_FILE.exists():
        sys.exit("no recording is running")
    st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    Path(st["stop"]).touch()
    for _ in range(60):
        if not pid_alive(st["pid"]):
            break
        time.sleep(0.5)
    STATE_FILE.unlink(missing_ok=True)
    wav = Path(st["wav"])
    if not wav.exists() or wav.stat().st_size < 10000:
        sys.exit("recording is empty")
    process_audio(cfg, wav, st["title"], st.get("language", ""), Path(a.out_dir), not a.no_openwhispr)
    Path(st["stop"]).unlink(missing_ok=True)


def cmd_record(a: argparse.Namespace, cfg: ClientConfig) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    wav, stop_file = STATE_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.wav", STATE_DIR / "fg.stop"
    stop_file.unlink(missing_ok=True)
    say(f"recording '{a.title}'. Press Ctrl+C to stop, transcribe, and generate meeting notes.")
    run_recorder(wav, stop_file)
    process_audio(cfg, wav, a.title, a.language, Path(a.out_dir), not a.no_openwhispr)


def add_common_api_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--url", default=DEFAULT_URL, help=f"OpenAI-compatible /v1 base URL (default: {DEFAULT_URL})")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="Bearer token (or set LITELLM_API_KEY / API_KEY)")
    parser.add_argument("--stt-model", default=DEFAULT_STT_MODEL, help=f"STT model ID (default: {DEFAULT_STT_MODEL})")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help=f"LLM model ID (default: {DEFAULT_LLM_MODEL})")
    parser.add_argument("--no-summary", action="store_true", help="Skip LLM note summarization and write transcript only")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("start", "record"):
        s = sub.add_parser(name)
        s.add_argument("title")
        s.add_argument("--language", default="")
        s.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
        s.add_argument("--no-openwhispr", action="store_true")
        add_common_api_args(s)

    s = sub.add_parser("stop")
    s.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    s.add_argument("--no-openwhispr", action="store_true")
    add_common_api_args(s)

    s = sub.add_parser("transcribe")
    s.add_argument("file")
    s.add_argument("title")
    s.add_argument("--language", default="")
    s.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    s.add_argument("--no-openwhispr", action="store_true")
    add_common_api_args(s)

    s = sub.add_parser("export-openwhispr")
    s.add_argument("dest_dir", nargs="?", default=str(DEFAULT_OUT_DIR / "openwhispr-notes"))

    s = sub.add_parser("_recorder")
    s.add_argument("out")
    s.add_argument("stop_file")

    a = ap.parse_args()
    if a.cmd == "_recorder":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        run_recorder(Path(a.out), Path(a.stop_file))
        return
    if a.cmd == "export-openwhispr":
        export_openwhispr_notes(Path(a.dest_dir))
        return

    cfg = ClientConfig(
        base_url=a.url.rstrip("/"),
        api_key=a.api_key,
        stt_model=a.stt_model,
        llm_model=a.llm_model,
        skip_summary=a.no_summary,
    )
    if a.cmd == "start":
        cmd_start(a)
    elif a.cmd == "stop":
        cmd_stop(a, cfg)
    elif a.cmd == "record":
        cmd_record(a, cfg)
    elif a.cmd == "transcribe":
        process_audio(cfg, Path(a.file), a.title, a.language, Path(a.out_dir), not a.no_openwhispr)


if __name__ == "__main__":
    main()
