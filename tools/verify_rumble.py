#!/usr/bin/env python3
"""End-to-end smoke verifier for Reson8/Rumble-2-Flash (direct :8104 primary; optional LiteLLM/proxy testing).

Checks:
  1. GET  /health                  (direct server health, model info & GPU MiB; skipped with --skip-health / --litellm)
  2. GET  /v1/models               (confirms served model ID is listed)
  3. POST /v1/audio/transcriptions (synthetic 16 kHz mono WAV in json + verbose_json formats)
  4. POST /v1/chat/completions     (multimodal base64 audio_url data URL + chat_template_kwargs; skipped with --litellm)

Usage:
  python3 tools/verify_rumble.py                                   # http://127.0.0.1:8104 (env: RUMBLE_URL)
  python3 tools/verify_rumble.py --url http://<server-ip>:8104     # direct, no auth unless the server sets API_KEY
  python3 tools/verify_rumble.py --url http://<server-ip>:8104 --api-key "$RUMBLE_API_KEY"
  python3 tools/verify_rumble.py --url http://<proxy-host>:4000/v1 --api-key "$LITELLM_API_KEY" --litellm   # optional proxy test
  python3 tools/verify_rumble.py --wav sample.wav
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path


def make_synthetic_wav(duration_s: float = 0.8, freq_hz: float = 440.0, sample_rate: int = 16000) -> bytes:
    """Generates a deterministic 16 kHz 16-bit mono WAV sine tone in memory (stdlib only)."""
    n_samples = int(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(8000.0 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def build_multipart(fields: dict[str, str], filename: str, payload: bytes, mime: str = "audio/wav") -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields.items():
        if v not in (None, ""):
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
            )
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
        + payload
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def normalize_urls(raw_url: str) -> tuple[str, str]:
    cleaned = raw_url.rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned[:-3], cleaned
    return cleaned, f"{cleaned}/v1"


def request_json(
    url: str,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict, float]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        dt = time.perf_counter() - t0
        return resp.status, json.loads(raw), dt


def main() -> int:
    default_key = (
        os.environ.get("RUMBLE_API_KEY")
        or os.environ.get("API_KEY")
        or os.environ.get("LITELLM_API_KEY")
        or ""
    )
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("RUMBLE_URL", "http://127.0.0.1:8104"), help="Rumble server base URL, with or without /v1 (env: RUMBLE_URL; default: http://127.0.0.1:8104)")
    ap.add_argument("--api-key", default=default_key, help="Optional Bearer token, only if the server sets API_KEY (env: RUMBLE_API_KEY / API_KEY / LITELLM_API_KEY)")
    ap.add_argument("--model", default=os.environ.get("SERVED_NAME", "rumble-2-flash"), help="Model ID to test")
    ap.add_argument("--wav", default="", help="Optional path to a real WAV/audio file (default: synthetic 0.8s 16kHz WAV)")
    ap.add_argument("--skip-health", action="store_true", help="Skip GET /health (useful behind gateways)")
    ap.add_argument("--skip-chat", action="store_true", help="Skip POST /v1/chat/completions multimodal audio_url test")
    ap.add_argument("--litellm", action="store_true", help="Optional proxy/gateway preset (LiteLLM etc.): implies --skip-health and --skip-chat")
    ap.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds")
    args = ap.parse_args()

    if args.litellm:
        args.skip_health = True
        args.skip_chat = True

    root_url, api_url = normalize_urls(args.url)
    auth = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    if args.wav:
        wav_path = Path(args.wav)
        if not wav_path.is_file():
            print(f"[FAIL] audio file not found: {wav_path}", file=sys.stderr)
            return 2
        wav_bytes = wav_path.read_bytes()
        wav_name = wav_path.name
    else:
        wav_bytes = make_synthetic_wav()
        wav_name = "smoke_440hz.wav"

    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        results.append((name, ok, detail))

    # 1. GET /health
    if not args.skip_health:
        try:
            code, body, dt = request_json(f"{root_url}/health", timeout=args.timeout)
            ok = code == 200 and body.get("status") == "ok"
            detail = (
                f"status={body.get('status')} model={body.get('served_name')} "
                f"gpu={body.get('cuda_allocated_mib')} MiB ({dt * 1000:.0f}ms)"
            )
            record("GET /health", ok, detail)
        except Exception as exc:
            record("GET /health", False, str(exc))

    # 2. GET /v1/models
    try:
        code, body, dt = request_json(f"{api_url}/models", headers=auth, timeout=args.timeout)
        ids = [item.get("id") for item in (body.get("data") or []) if isinstance(item, dict)]
        ok = code == 200 and args.model in ids
        detail = f"found {len(ids)} model(s); '{args.model}' {'present' if args.model in ids else 'MISSING'} ({dt * 1000:.0f}ms)"
        record("GET /v1/models", ok, detail)
    except Exception as exc:
        record("GET /v1/models", False, str(exc))

    # 3a. POST /v1/audio/transcriptions (json)
    try:
        body_bytes, ctype = build_multipart(
            {"model": args.model, "response_format": "json"},
            wav_name,
            wav_bytes,
        )
        code, body, dt = request_json(
            f"{api_url}/audio/transcriptions",
            method="POST",
            data=body_bytes,
            headers={"Content-Type": ctype, **auth},
            timeout=args.timeout,
        )
        ok = code == 200 and isinstance(body.get("text"), str)
        preview = repr((body.get("text") or "")[:60])
        record("POST /v1/audio/transcriptions (json)", ok, f"text={preview} ({dt * 1000:.0f}ms)")
    except Exception as exc:
        record("POST /v1/audio/transcriptions (json)", False, str(exc))

    # 3b. POST /v1/audio/transcriptions (verbose_json)
    try:
        body_bytes, ctype = build_multipart(
            {"model": args.model, "response_format": "verbose_json"},
            wav_name,
            wav_bytes,
        )
        code, body, dt = request_json(
            f"{api_url}/audio/transcriptions",
            method="POST",
            data=body_bytes,
            headers={"Content-Type": ctype, **auth},
            timeout=args.timeout,
        )
        ok = code == 200 and isinstance(body.get("text"), str)
        detail = (
            f"duration={body.get('duration')}s proc={body.get('processing_seconds')}s "
            f"rtfx={body.get('rtfx')}x ({dt * 1000:.0f}ms)"
        )
        record("POST /v1/audio/transcriptions (verbose_json)", ok, detail)
    except Exception as exc:
        record("POST /v1/audio/transcriptions (verbose_json)", False, str(exc))

    # 4. POST /v1/chat/completions (multimodal audio_url)
    if not args.skip_chat:
        try:
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
            payload = {
                "model": args.model,
                "max_tokens": 64,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "audio_url",
                                "audio_url": {"url": f"data:audio/wav;base64,{audio_b64}"},
                            }
                        ],
                    }
                ],
                "chat_template_kwargs": {
                    "digits": True,
                    "filler": False,
                    "verbatim": False,
                },
            }
            code, body, dt = request_json(
                f"{api_url}/chat/completions",
                method="POST",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", **auth},
                timeout=args.timeout,
            )
            choices = body.get("choices") or []
            content = (choices[0].get("message") or {}).get("content") if choices else None
            ok = code == 200 and isinstance(content, str)
            record("POST /v1/chat/completions (audio_url)", ok, f"content={repr((content or '')[:60])} ({dt * 1000:.0f}ms)")
        except Exception as exc:
            record("POST /v1/chat/completions (audio_url)", False, str(exc))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nSummary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
