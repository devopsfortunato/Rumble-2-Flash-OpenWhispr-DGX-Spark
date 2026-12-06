"""OpenAI-compatible ASR & Multimodal Chat Server for Reson8/Rumble-2-Flash (0.5B Qwen3-ASR, 45 languages) on DGX Spark.

Endpoints:
  POST /v1/audio/transcriptions  (OpenAI Whisper drop-in for OpenWhispr, LiteLLM, voxtype, meeting_notes.py)
  POST /v1/chat/completions      (vLLM-compatible multimodal audio_url + chat_template_kwargs)
  GET  /v1/models
  GET  /health

Highlights:
  - Fast single-pass RAM decoding for short voice clips (<= CHUNK_SECONDS, e.g. push-to-talk dictation & 5s meeting chunks).
  - Silence-aware chunking + GPU batching (BATCH_SIZE=16) for long meeting recordings, with segment timestamps & SRT/VTT export.
  - Native Reson8 control tokens (<digits>/<nodigits>, <filler>/<nofiller>, <verbatim>/<noverbatim>) and 45-language auto-detect or forced language.
"""
import asyncio
import base64
import os
import re
import subprocess
import tempfile
import time
import uuid
from typing import Any, Optional

import numpy as np
import soundfile
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse

MODEL_PATH = os.environ.get("MODEL_PATH") or os.environ.get("MODEL_ID", "Reson8/Rumble-2-Flash")
MODEL_ID = os.environ.get("MODEL_ID", "Reson8/Rumble-2-Flash")
SERVED_NAME = os.environ.get("SERVED_NAME", "rumble-2-flash")
DTYPE_STR = os.environ.get("DTYPE", "bf16").lower()
API_KEY = os.environ.get("API_KEY", "")
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "500"))

DEFAULT_BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
DEFAULT_CHUNK_SECONDS = float(os.environ.get("CHUNK_SECONDS", "30"))
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "448"))

DEFAULT_LANGUAGE = os.environ.get("DEFAULT_LANGUAGE", "").strip()
DEFAULT_DIGITS = os.environ.get("DEFAULT_DIGITS", "1").lower() in ("1", "true", "yes", "on")
DEFAULT_FILLER = os.environ.get("DEFAULT_FILLER", "0").lower() in ("1", "true", "yes", "on")
DEFAULT_VERBATIM = os.environ.get("DEFAULT_VERBATIM", "0").lower() in ("1", "true", "yes", "on")

SAMPLE_RATE = 16000
LANG_PREFIX_RE = re.compile(r"^\s*language\s+([^<\r\n]+)<asr_text>(.*)$", re.I | re.S)
CLEAN_TAG_RE = re.compile(r"^<asr_text>|</asr_text>$|<\|im_end\|>|<\|endoftext\|>", re.I)

# Map common ISO-639 codes and lowercase names to the exact English language names Qwen3-ASR / Rumble-2-Flash expects.
ISO_TO_LANG = {
    "af": "Afrikaans", "ar": "Arabic", "bn": "Bengali", "bs": "Bosnian", "ca": "Catalan",
    "ceb": "Cebuano", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek",
    "en": "English", "es": "Spanish", "eu": "Basque", "fa": "Persian", "fi": "Finnish",
    "fil": "Filipino", "tl": "Filipino", "fr": "French", "hi": "Hindi", "hr": "Croatian",
    "hu": "Hungarian", "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "ko": "Korean", "lt": "Lithuanian", "lv": "Latvian", "mk": "Macedonian", "ms": "Malay",
    "mt": "Maltese", "nb": "Norwegian", "no": "Norwegian", "nl": "Dutch", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sq": "Albanian", "sr": "Serbian",
    "sv": "Swedish", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "vi": "Vietnamese",
    "yue": "Cantonese", "zh": "Chinese",
}
NAME_TO_LANG = {v.lower(): v for v in ISO_TO_LANG.values()}

app = FastAPI(title="rumble-2-flash-spark")
state: dict[str, Any] = {
    "processor": None,
    "model": None,
    "loaded_s": None,
    "running": 0,
    "requests_total": 0,
}
gpu_lock = asyncio.Lock()


def resolve_language(lang: Optional[str]) -> Optional[str]:
    if not lang:
        return None
    cleaned = lang.strip()
    if not cleaned or cleaned.lower() in ("auto", "none", "null"):
        return None
    low = cleaned.lower().split("-")[0].split("_")[0]
    if low in ISO_TO_LANG:
        return ISO_TO_LANG[low]
    if cleaned.lower() in NAME_TO_LANG:
        return NAME_TO_LANG[cleaned.lower()]
    return cleaned[0].upper() + cleaned[1:]


def parse_bool(val: Any, default: bool) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


@app.on_event("startup")
def load_model():
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    t0 = time.time()
    torch_dtype = torch.float16 if DTYPE_STR in ("fp16", "float16") else torch.bfloat16
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_PATH, dtype=torch_dtype).to("cuda")
    model.eval()

    # Warm up CUDA kernels so the first live request does not pay compilation latency.
    silent = np.zeros(SAMPLE_RATE, dtype=np.float32)
    with torch.inference_mode():
        inp = processor.apply_transcription_request(
            audio=silent,
            sampling_rate=SAMPLE_RATE,
            language="English",
            digits=DEFAULT_DIGITS,
            filler=DEFAULT_FILLER,
            verbatim=DEFAULT_VERBATIM,
        ).to(model.device, dtype=model.dtype)
        _ = model.generate(**inp, max_new_tokens=16, do_sample=False)
    torch.cuda.synchronize()
    state["processor"] = processor
    state["model"] = model
    state["loaded_s"] = round(time.time() - t0, 2)


def check_key(authorization: str = Header(default="")):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="bad or missing API key")


def decode_audio_16k(raw_bytes: bytes) -> np.ndarray:
    """Decodes arbitrary audio bytes via ffmpeg to 16 kHz mono float32 PCM in memory."""
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.bin")
        dst = os.path.join(tmp, "out.wav")
        with open(src, "wb") as f:
            f.write(raw_bytes)
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", dst],
            check=True,
            timeout=300,
        )
        audio, _sr = soundfile.read(dst, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio


def split_on_silence(audio: np.ndarray, chunk_seconds: float) -> list[tuple[float, float, np.ndarray]]:
    """Splits 16 kHz mono audio into chunks up to chunk_seconds, cutting at the lowest-RMS 100ms valley near the end."""
    total_samples = len(audio)
    max_chunk = int(chunk_seconds * SAMPLE_RATE)
    if total_samples <= max_chunk:
        return [(0.0, round(total_samples / SAMPLE_RATE, 3), audio)]

    search_window = min(int(4.0 * SAMPLE_RATE), max_chunk // 3)
    frame_len = int(0.1 * SAMPLE_RATE)  # 100ms RMS frame
    chunks: list[tuple[float, float, np.ndarray]] = []
    pos = 0
    while pos < total_samples:
        remaining = total_samples - pos
        if remaining <= max_chunk:
            chunks.append((round(pos / SAMPLE_RATE, 3), round(total_samples / SAMPLE_RATE, 3), audio[pos:]))
            break
        target_end = pos + max_chunk
        win_start = max(pos + max_chunk - search_window, pos + frame_len)
        best_cut = target_end
        min_energy = float("inf")
        for idx in range(win_start, target_end - frame_len, frame_len // 2):
            frame = audio[idx : idx + frame_len]
            energy = float(np.dot(frame, frame))
            if energy < min_energy:
                min_energy = energy
                best_cut = idx + frame_len // 2
        chunks.append((round(pos / SAMPLE_RATE, 3), round(best_cut / SAMPLE_RATE, 3), audio[pos:best_cut]))
        pos = best_cut
    return chunks


def parse_model_output(raw_decoded: str, forced_lang: Optional[str]) -> tuple[str, Optional[str]]:
    cleaned = CLEAN_TAG_RE.sub("", raw_decoded).strip()
    m = LANG_PREFIX_RE.match(cleaned)
    if m:
        return m.group(2).strip(), m.group(1).strip()
    return cleaned, forced_lang


def transcribe_chunks_sync(
    chunks: list[tuple[float, float, np.ndarray]],
    language: Optional[str],
    digits: bool,
    filler: bool,
    verbatim: bool,
    batch_size: int,
    max_new_tokens: int,
    system_prompt: str = "",
) -> tuple[str, Optional[str], list[dict[str, Any]]]:
    processor = state["processor"]
    model = state["model"]
    segments: list[dict[str, Any]] = []
    detected_lang: Optional[str] = language

    ctl = (
        ("<digits>" if digits else "<nodigits>")
        + ("<filler>" if filler else "<nofiller>")
        + ("<verbatim>" if verbatim else "<noverbatim>")
    )
    sys_content = ctl + (system_prompt.strip() if system_prompt else "")

    with torch.inference_mode():
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            waves = [c[2] for c in batch]
            conversations = [
                [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": [{"type": "audio", "audio": w}]},
                ]
                for w in waves
            ]
            tpl_kwargs: dict[str, Any] = {
                "digits": digits,
                "filler": filler,
                "verbatim": verbatim,
            }
            if language:
                tpl_kwargs["language"] = language

            inputs = processor.apply_chat_template(
                conversations,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                sampling_rate=SAMPLE_RATE,
                **tpl_kwargs,
            ).to(model.device, dtype=model.dtype)

            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            generated = output[:, inputs["input_ids"].shape[-1] :]
            raw_texts = processor.batch_decode(generated, skip_special_tokens=True)

            for idx, ((start_s, end_s, _), raw_txt) in enumerate(zip(batch, raw_texts)):
                text, seg_lang = parse_model_output(raw_txt, language)
                if not detected_lang and seg_lang:
                    detected_lang = seg_lang
                segments.append({
                    "id": i + idx,
                    "start": start_s,
                    "end": end_s,
                    "text": text,
                    "language": seg_lang,
                })

    full_text = " ".join(s["text"] for s in segments if s["text"]).strip()
    return full_text, detected_lang, segments


def format_timestamp_srt(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    return format_timestamp_srt(seconds).replace(",", ".")


def to_srt(segments: list[dict[str, Any]]) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        lines.append(f"{i}\n{format_timestamp_srt(seg['start'])} --> {format_timestamp_srt(seg['end'])}\n{seg['text']}\n")
    return "\n".join(lines)


def to_vtt(segments: list[dict[str, Any]]) -> str:
    lines = ["WEBVTT\n"]
    for seg in segments:
        lines.append(f"{format_timestamp_vtt(seg['start'])} --> {format_timestamp_vtt(seg['end'])}\n{seg['text']}\n")
    return "\n".join(lines)


@app.get("/health")
def health():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="model loading")
    return {
        "status": "ok",
        "model": MODEL_ID,
        "served_name": SERVED_NAME,
        "dtype": DTYPE_STR,
        "load_seconds": state["loaded_s"],
        "running": state["running"],
        "requests_total": state["requests_total"],
        "cuda_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
        "cuda_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "defaults": {
            "language": DEFAULT_LANGUAGE or "auto",
            "digits": DEFAULT_DIGITS,
            "filler": DEFAULT_FILLER,
            "verbatim": DEFAULT_VERBATIM,
            "batch_size": DEFAULT_BATCH_SIZE,
            "chunk_seconds": DEFAULT_CHUNK_SECONDS,
        },
    }


@app.get("/v1/models", dependencies=[Depends(check_key)])
def models():
    return {
        "object": "list",
        "data": [
            {"id": SERVED_NAME, "object": "model", "owned_by": "reson8"},
            {"id": MODEL_ID, "object": "model", "owned_by": "reson8"},
        ],
    }


@app.post("/v1/audio/transcriptions", dependencies=[Depends(check_key)])
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default=""),
    language: str = Form(default=""),
    response_format: str = Form(default="json"),
    prompt: str = Form(default=""),
    temperature: float = Form(default=0.0),
    digits: Optional[str] = Form(default=None),
    filler: Optional[str] = Form(default=None),
    verbatim: Optional[str] = Form(default=None),
    batch_size: Optional[int] = Form(default=None),
    chunk_seconds: Optional[float] = Form(default=None),
):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="model loading")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 2**20:
        raise HTTPException(status_code=413, detail=f"over {MAX_UPLOAD_MB} MB")

    state["running"] += 1
    state["requests_total"] += 1
    try:
        try:
            audio = await asyncio.to_thread(decode_audio_16k, data)
        except subprocess.CalledProcessError:
            raise HTTPException(status_code=400, detail="could not decode the audio")

        duration = len(audio) / SAMPLE_RATE
        lang = resolve_language(language or DEFAULT_LANGUAGE)
        use_digits = parse_bool(digits, DEFAULT_DIGITS)
        use_filler = parse_bool(filler, DEFAULT_FILLER)
        use_verbatim = parse_bool(verbatim, DEFAULT_VERBATIM)
        bsize = max(1, min(64, batch_size or DEFAULT_BATCH_SIZE))
        csec = max(5.0, min(120.0, chunk_seconds or DEFAULT_CHUNK_SECONDS))

        t0 = time.time()
        if duration < 0.1:
            text, detected_lang, segments = "", lang, []
        else:
            chunks = split_on_silence(audio, csec)
            async with gpu_lock:
                text, detected_lang, segments = await asyncio.to_thread(
                    transcribe_chunks_sync,
                    chunks,
                    lang,
                    use_digits,
                    use_filler,
                    use_verbatim,
                    bsize,
                    DEFAULT_MAX_NEW_TOKENS,
                    prompt,
                )
        took = round(time.time() - t0, 3)
    finally:
        state["running"] -= 1

    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "srt":
        return PlainTextResponse(to_srt(segments))
    if response_format == "vtt":
        return PlainTextResponse(to_vtt(segments))
    if response_format == "verbose_json":
        return {
            "task": "transcribe",
            "language": detected_lang,
            "duration": round(duration, 3),
            "text": text,
            "segments": segments,
            "processing_seconds": took,
            "rtfx": round(duration / max(0.001, took), 1),
        }
    return {"text": text}


@app.post("/v1/chat/completions", dependencies=[Depends(check_key)])
async def chat_completions(request: Request):
    """vLLM-compatible OpenAI chat completions endpoint for audio_url data URLs + text smoke tests."""
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="model loading")
    body = await request.json()
    messages = body.get("messages") or []
    tpl_kwargs = body.get("chat_template_kwargs") or {}
    max_tokens = int(body.get("max_tokens") or DEFAULT_MAX_NEW_TOKENS)

    lang = resolve_language(tpl_kwargs.get("language") or DEFAULT_LANGUAGE)
    use_digits = parse_bool(tpl_kwargs.get("digits"), DEFAULT_DIGITS)
    use_filler = parse_bool(tpl_kwargs.get("filler"), DEFAULT_FILLER)
    use_verbatim = parse_bool(tpl_kwargs.get("verbatim"), DEFAULT_VERBATIM)

    audio_bytes_list: list[bytes] = []
    sys_prompt = ""
    for m in messages:
        role = m.get("role", "")
        content = m.get("content")
        if role == "system" and isinstance(content, str):
            sys_prompt += content
        elif isinstance(content, list):
            for part in content:
                ptype = part.get("type", "")
                if ptype == "audio_url":
                    url = (part.get("audio_url") or {}).get("url", "")
                    if url.startswith("data:") and ";base64," in url:
                        b64 = url.split(";base64,", 1)[1]
                        audio_bytes_list.append(base64.b64decode(b64))
                elif ptype == "input_audio":
                    b64 = (part.get("input_audio") or {}).get("data", "")
                    if b64:
                        audio_bytes_list.append(base64.b64decode(b64))

    state["running"] += 1
    state["requests_total"] += 1
    try:
        if not audio_bytes_list:
            # Lightweight text smoke-test reply if no audio_url was provided.
            reply_text = "OK"
        else:
            texts = []
            for raw in audio_bytes_list:
                audio = await asyncio.to_thread(decode_audio_16k, raw)
                chunks = split_on_silence(audio, DEFAULT_CHUNK_SECONDS)
                async with gpu_lock:
                    t, _, _ = await asyncio.to_thread(
                        transcribe_chunks_sync,
                        chunks,
                        lang,
                        use_digits,
                        use_filler,
                        use_verbatim,
                        DEFAULT_BATCH_SIZE,
                        max_tokens,
                        sys_prompt,
                    )
                texts.append(t)
            reply_text = "\n".join(texts).strip()
    finally:
        state["running"] -= 1

    tok_est = max(1, len(reply_text.split()))
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model") or SERVED_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 16,
            "completion_tokens": tok_est,
            "total_tokens": 16 + tok_est,
        },
    }
