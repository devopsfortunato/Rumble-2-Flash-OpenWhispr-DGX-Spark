#!/usr/bin/env python3
"""Version-agnostic binary patcher unlocking Self-Hosted Live Note Recording in OpenWhispr.

Reads a pristine installed OpenWhispr directory (default: C:\\Program Files\\OpenWhispr)
read-only, syncs all runtime files into a user-writable target directory (default:
%LOCALAPPDATA%\\Programs\\OpenWhispr), dynamically locates hashed Vite renderer assets
inside resources/app.asar, applies exact-length in-place patches to unlock self-hosted
live Note Recording (routing 5-second AEC + diarized 16 kHz WAV chunks to an
OpenAI-compatible /audio/transcriptions endpoint such as Reson8/Rumble-2-Flash),
updates ASAR file/block/header SHA-256 integrity hashes, and updates the embedded
ASAR header SHA-256 inside OpenWhispr.exe.

Never embeds real API keys or private IPs. Provide endpoint settings via CLI flags
(--url, --model, --api-key) or environment variables (RUMBLE_STT_URL,
RUMBLE_STT_MODEL, RUMBLE_API_KEY). The API key is optional: without it the patched
fetch() sends no Authorization header, so a direct Rumble-2-Flash server without
API_KEY works with zero auth.

Examples (run against your Rumble-2-Flash server on a DGX Spark or any NVIDIA CUDA GPU host):
  python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8104/v1
  python openwhispr/patch_openwhispr_meetings.py --url http://<server-ip>:8104/v1 --api-key "$RUMBLE_API_KEY"
  python openwhispr/patch_openwhispr_meetings.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import sys
import time
from typing import Callable


DEFAULT_SOURCE = pathlib.Path(r"C:\Program Files\OpenWhispr")
DEFAULT_TARGET = (
    pathlib.Path(os.environ.get("LOCALAPPDATA", pathlib.Path.home() / "AppData" / "Local"))
    / "Programs"
    / "OpenWhispr"
)
DEFAULT_MODEL = "rumble-2-flash"


class PatchError(RuntimeError):
    """Raised when an expected pattern, size invariant, or integrity check fails."""


def normalize_transcription_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        raise PatchError("Missing STT endpoint URL. Pass --url or set RUMBLE_STT_URL.")
    if not (url.startswith("http://") or url.startswith("https://")):
        raise PatchError(f"STT endpoint URL must start with http:// or https:// (got {url!r}).")
    url = url.rstrip("/")
    for suffix in ("/audio/transcriptions", "/audio/translations", "/chat/completions", "/models"):
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
            break
    return f"{url}/audio/transcriptions"


def parse_asar(asar_bytes: bytes | bytearray) -> tuple[bytes, dict, int, int]:
    if len(asar_bytes) < 16:
        raise PatchError("app.asar is too small to be a valid ASAR archive.")
    _, header_size, _, json_size = struct.unpack("<IIII", asar_bytes[:16])
    if 16 + json_size > len(asar_bytes):
        raise PatchError(f"Invalid ASAR header json_size={json_size} for archive of {len(asar_bytes)} bytes.")
    header_raw = bytes(asar_bytes[16 : 16 + json_size])
    header = json.loads(header_raw.decode("utf-8"))
    data_offset = 16 + header_size - 8
    return header_raw, header, data_offset, json_size


def get_asar_node(header: dict, rel_parts: list[str]) -> dict:
    node = header
    for part in rel_parts:
        files = node.get("files")
        if not isinstance(files, dict) or part not in files:
            raise PatchError(f"File not found in app.asar: {'/'.join(rel_parts)}")
        node = files[part]
    return node


def read_asar_file_bytes(asar_bytes: bytes | bytearray, data_offset: int, node: dict) -> bytes:
    if "offset" not in node or "size" not in node:
        raise PatchError("ASAR node is unpacked or missing offset/size.")
    off = data_offset + int(node["offset"])
    size = int(node["size"])
    return bytes(asar_bytes[off : off + size])


def read_asar_version(asar_bytes: bytes | bytearray, header: dict, data_offset: int) -> str:
    try:
        pkg = json.loads(
            read_asar_file_bytes(asar_bytes, data_offset, get_asar_node(header, ["package.json"])).decode("utf-8")
        )
        return str(pkg.get("version", "unknown"))
    except Exception:
        return "unknown"


def pad_js_to_bytes(core: str, target_byte_len: int, label: str, newline: str = "") -> str:
    """Pad JS snippet with a block comment so UTF-8 byte length equals target_byte_len."""
    core_len = len(core.encode("utf-8"))
    diff = target_byte_len - core_len
    if diff < 0:
        raise PatchError(
            f"Patch for {label} exceeds in-place byte budget by {-diff} bytes "
            f"(replacement={core_len}, budget={target_byte_len}). "
            "Shorten --url, --model, or --api-key, or use Option A (build from source)."
        )
    if diff == 0:
        return core
    if diff >= 4 + len(newline.encode("utf-8")):
        pad_spaces = diff - 4 - len(newline.encode("utf-8"))
        return core + newline + "/*" + (" " * pad_spaces) + "*/"
    return core + (" " * diff)


def discover_renderer_assets(
    asar_bytes: bytes | bytearray, header: dict, data_offset: int
) -> tuple[list[str], list[str]]:
    assets_node = get_asar_node(header, ["src", "dist", "assets"])
    asset_files = assets_node.get("files", {})
    settings_store_matches: list[list[str]] = []
    settings_modal_matches: list[list[str]] = []

    store_re = re.compile(
        r"""if\(([A-Za-z_$][\w$]*)\s*===\s*[`'"]self-hosted[`'"]\)\s*throw\s+(?:new\s+)?Error\([`'"]unsupportedSelfHosted[`'"]\)"""
    )
    modal_btn_re = re.compile(
        r"""settingsPage\.transcription\.modes\.selfHosted.{0,220}common\.comingSoon""",
        re.DOTALL,
    )

    for name, node in sorted(asset_files.items()):
        if not name.endswith(".js") or "offset" not in node:
            continue
        text = read_asar_file_bytes(asar_bytes, data_offset, node).decode("utf-8", errors="replace")
        if store_re.search(text):
            settings_store_matches.append(["src", "dist", "assets", name])
        if modal_btn_re.search(text):
            settings_modal_matches.append(["src", "dist", "assets", name])

    if len(settings_store_matches) != 1:
        raise PatchError(
            f"Expected exactly 1 renderer settingsStore asset matching unsupportedSelfHosted, "
            f"found {len(settings_store_matches)}: {['/'.join(p) for p in settings_store_matches]}. "
            "OpenWhispr may have changed its bundle structure or already supports self-hosted meetings."
        )
    if len(settings_modal_matches) != 1:
        raise PatchError(
            f"Expected exactly 1 renderer SettingsModal asset matching selfHosted + common.comingSoon, "
            f"found {len(settings_modal_matches)}: {['/'.join(p) for p in settings_modal_matches]}. "
            "OpenWhispr may have changed its bundle structure or already supports self-hosted meetings."
        )
    return settings_store_matches[0], settings_modal_matches[0]


def make_routing_patcher(model: str) -> Callable[[str], str]:
    model_js = json.dumps(model)
    pattern = re.compile(
        r"""(?:[ \t]*//[^\r\n]*\r?\n)*"""
        r"""([ \t]*)if\s*\(\s*transcriptionMode\s*===\s*["']self-hosted["']\s*\)\s*\{\r?\n"""
        r"""[ \t]*throw\s+new\s+Error\(\s*["']unsupportedSelfHosted["']\s*\);\r?\n"""
        r"""[ \t]*\}"""
    )

    def transform(text: str) -> str:
        matches = list(pattern.finditer(text))
        if len(matches) != 1:
            raise PatchError(
                f"Expected 1 self-hosted block in meetingTranscriptionRouting.js, found {len(matches)}."
            )
        m = matches[0]
        old_block = m.group(0)
        indent = m.group(1)
        eol = "\r\n" if "\r\n" in old_block else "\n"
        replacement = (
            f'{indent}if (transcriptionMode === "self-hosted") {{{eol}'
            f'{indent}  return {{ provider: "local", localProvider: "sh", localModel: selectedModel || {model_js}, language }};{eol}'
            f"{indent}}}"
        )
        new_block = pad_js_to_bytes(replacement, len(old_block.encode("utf-8")), "meetingTranscriptionRouting.js")
        return text[: m.start()] + new_block + text[m.end() :]

    return transform


def make_settings_store_patcher() -> Callable[[str], str]:
    # Matches the minified resolveMeetingTranscriptionOptions self-hosted throw inside settingsStore-*.js
    # and captures the minified local variable names for mode, selectedModel, and language.
    ctx_pattern = re.compile(
        r"""mode:[`'"]openwhispr[`'"],language:([A-Za-z_$][\w$]*)\}\}\s*"""
        r"""(if\(([A-Za-z_$][\w$]*)\s*===\s*[`'"]self-hosted[`'"]\)\s*throw\s+(?:new\s+)?Error\([`'"]unsupportedSelfHosted[`'"]\);"""
        r"""if\(\3\s*!==\s*[`'"]providers[`'"]\)\s*throw\s+(?:new\s+)?Error\([`'"]Unsupported Note Recording transcription mode: \$\{\3\}[`'"]\);)"""
    )
    model_var_pattern = re.compile(r"""model:[A-Za-z_$][\w$]*\([A-Za-z_$][\w$]*,([A-Za-z_$][\w$]*)\)""")

    def transform(text: str) -> str:
        matches = list(ctx_pattern.finditer(text))
        if len(matches) != 1:
            raise PatchError(
                f"Expected 1 unsupportedSelfHosted guard in settingsStore asset, found {len(matches)}."
            )
        m = matches[0]
        lang_var = m.group(1)
        old_stmt = m.group(2)
        mode_var = m.group(3)
        lookback = text[max(0, m.start() - 120) : m.start()]
        mv = model_var_pattern.search(lookback)
        if not mv:
            raise PatchError(
                f"Could not resolve minified selectedModel variable before unsupportedSelfHosted: {lookback!r}"
            )
        model_var = mv.group(1)
        new_core = (
            f"if({mode_var}===`self-hosted`)return{{provider:`local`,localProvider:`sh`,"
            f"localModel:{model_var},language:{lang_var}}};"
            f"if({mode_var}!==`providers`)throw Error({mode_var});"
        )
        new_stmt = pad_js_to_bytes(new_core, len(old_stmt.encode("utf-8")), "settingsStore asset")
        stmt_start = m.start(2)
        stmt_end = m.end(2)
        return text[:stmt_start] + new_stmt + text[stmt_end:]

    return transform


def make_settings_modal_patcher() -> Callable[[str], str]:
    # Matches the disabled self-hosted mode card inside MeetingTranscriptionPanel (may contain
    # nested JSX braces like `{className:`w-4 h-4`}` between description and disabled).
    btn_flex_pattern = re.compile(
        r"""(\{id:[`'"]self-hosted[`'"],label:.{0,220}?settingsPage\.transcription\.modes\.selfHostedDesc.{0,180}?,)"""
        r"""(disabled:!0,badge:[A-Za-z_$][\w$]*\([`'"]common\.comingSoon[`'"]\)\})""",
        re.DOTALL,
    )
    click_guard_pattern = re.compile(
        r"""(if\([A-Za-z_$][\w$]*\(([A-Za-z_$][\w$]*)\))(&&\2!==[`'"]self-hosted[`'"])(\)\{)"""
    )

    def transform(text: str) -> str:
        btn_matches = list(btn_flex_pattern.finditer(text))
        if len(btn_matches) != 1:
            raise PatchError(
                f"Expected 1 disabled self-hosted mode button in SettingsModal asset, found {len(btn_matches)}."
            )
        bm = btn_matches[0]
        old_tail = bm.group(2)
        new_tail = pad_js_to_bytes("disabled:!1}", len(old_tail.encode("utf-8")), "SettingsModal button")
        text = text[: bm.start(2)] + new_tail + text[bm.end(2) :]

        # Locate the click handler guard immediately after the self-hosted mode button (within 512 chars).
        search_start = bm.start(1)
        search_window = text[search_start : search_start + 768]
        gm = click_guard_pattern.search(search_window)
        if not gm:
            # Also support `if(mode==="self-hosted")return;` style in newer bundles
            alt_pattern = re.compile(r"""if\(([A-Za-z_$][\w$]*)\s*===\s*[`'"]self-hosted[`'"]\)return;""")
            am = alt_pattern.search(search_window)
            if not am:
                raise PatchError(
                    "Could not find self-hosted click guard near MeetingTranscriptionPanel in SettingsModal asset."
                )
            old_guard = am.group(0)
            replacement = pad_js_to_bytes("", len(old_guard.encode("utf-8")), "SettingsModal click guard")
            abs_start = search_start + am.start(0)
            abs_end = search_start + am.end(0)
            return text[:abs_start] + replacement + text[abs_end:]

        old_cond = gm.group(3)
        replacement = pad_js_to_bytes("", len(old_cond.encode("utf-8")), "SettingsModal click guard")
        abs_start = search_start + gm.start(3)
        abs_end = search_start + gm.end(3)
        return text[:abs_start] + replacement + text[abs_end:]

    return transform


def make_ipc_handlers_patcher(stt_url: str, model: str, api_key: str) -> Callable[[str], str]:
    url_js = json.dumps(stt_url)
    model_js = json.dumps(model)
    headers_js = f"{{ Authorization: {json.dumps('Bearer ' + api_key)} }}" if api_key else "{}"

    auth_pattern = re.compile(
        r"""(meetingTranscriptionStartInProgress = true;\r?\n[ \t]*)"""
        r"""(if \(options\.provider === "local" && this\._localModelPolicy\))"""
        r"""([\s\S]{0,600}?)"""
        r"""([ \t]*// The lifecycle wrapper is the only caller and always injects the same\r?\n"""
        r"""[ \t]*// sessionId it registered; re-deriving one here would silently break\r?\n"""
        r"""[ \t]*// scoped stop/auto-end matching\.)"""
    )

    chunk_pattern = re.compile(
        r"""([ \t]*)const transcribeChunk = \(\) => \{\r?\n"""
        r"""[\s\S]{150,1500}?"""
        r"""const result = await \(this\._activeLocalMeetingLease\r?\n"""
        r"""[ \t]*\? this\._localModelPolicy\.runWithLease\(this\._activeLocalMeetingLease, transcribeChunk\)\r?\n"""
        r"""[ \t]*: transcribeChunk\(\)\);\r?\n"""
        r"""[ \t]*// A decode that outlives a revocation must not deliver its text, as\r?\n"""
        r"""[ \t]*// the streaming path's uncommitted disconnect does not\."""
    )

    def transform(text: str) -> str:
        am = auth_pattern.search(text)
        if not am:
            raise PatchError(
                "Could not locate local-model meeting lease guard in src/helpers/ipcHandlers.js."
            )
        old_if = am.group(2)
        new_if = 'if (options.provider === "local" && options.localProvider !== "sh" && this._localModelPolicy)'
        extra_bytes = len(new_if.encode("utf-8")) - len(old_if.encode("utf-8"))
        old_comment = am.group(4)
        new_comment_len = len(old_comment.encode("utf-8")) - extra_bytes
        if new_comment_len < 3:
            raise PatchError("Insufficient comment slack to patch local-model meeting lease guard.")
        new_comment = "// " + (" " * (new_comment_len - 3))
        text = (
            text[: am.start(2)]
            + new_if
            + text[am.end(2) : am.start(4)]
            + new_comment
            + text[am.end(4) :]
        )

        cm = chunk_pattern.search(text)
        if not cm:
            raise PatchError(
                "Could not locate local meeting transcribeChunk block in src/helpers/ipcHandlers.js."
            )
        old_chunk = cm.group(0)
        indent = cm.group(1)
        eol = "\r\n" if "\r\n" in old_chunk else "\n"
        new_chunk_core = (
            f"{indent}const transcribeChunk = async () => {{{eol}"
            f'{indent}  if (meetingLocalProvider === "sh") {{{eol}'
            f"{indent}    const f = new FormData();{eol}"
            f'{indent}    f.append("file", new Blob([wav], {{ type: "audio/wav" }}), "c.wav");{eol}'
            f'{indent}    f.append("model", meetingLocalModel || {model_js});{eol}'
            f'{indent}    if (meetingLocalLanguage && meetingLocalLanguage !== "auto") f.append("language", meetingLocalLanguage);{eol}'
            f'{indent}    const r = await fetch({url_js}, {{ method: "POST", headers: {headers_js}, body: f }});{eol}'
            f"{indent}    if (!r.ok) throw new Error(`HTTP ${{r.status}}`);{eol}"
            f"{indent}    const d = await r.json();{eol}"
            f'{indent}    return {{ success: true, text: (d.text || "").trim() }};{eol}'
            f"{indent}  }}{eol}"
            f"{indent}  if (isSherpaLocalProvider(meetingLocalProvider)) {{{eol}"
            f"{indent}    return this.parakeetManager.transcribeLocalParakeet(wav, {{ model: meetingLocalModel, language: meetingLocalLanguage }});{eol}"
            f"{indent}  }}{eol}"
            f'{indent}  return this.whisperManager.transcribeLocalWhisper(wav, {{ model: meetingLocalModel, language: meetingLocalLanguage, skipDecoderThresholds: true, ...this._resolveWhisperVadOptions("meeting") }});{eol}'
            f"{indent}}};{eol}"
            f"{indent}try {{{eol}"
            f"{indent}  const result = await (this._activeLocalMeetingLease ? this._localModelPolicy.runWithLease(this._activeLocalMeetingLease, transcribeChunk) : transcribeChunk());"
        )
        new_chunk = pad_js_to_bytes(new_chunk_core, len(old_chunk.encode("utf-8")), "ipcHandlers.js transcribeChunk")
        return text[: cm.start(0)] + new_chunk + text[cm.end(0) :]

    return transform


def iter_asar_files(node: dict, prefix: list[str] | None = None):
    prefix = prefix or []
    for name, child in node.get("files", {}).items():
        path_parts = [*prefix, name]
        if "files" in child:
            yield from iter_asar_files(child, path_parts)
        else:
            yield path_parts, child


def verify_target(target_dir: pathlib.Path) -> int:
    asar_path = target_dir / "resources" / "app.asar"
    exe_path = target_dir / "OpenWhispr.exe"
    if not asar_path.is_file():
        print(f"ERROR: Missing {asar_path}", file=sys.stderr)
        return 1
    if not exe_path.is_file():
        print(f"ERROR: Missing {exe_path}", file=sys.stderr)
        return 1

    asar_bytes = asar_path.read_bytes()
    header_raw, header, data_offset, _ = parse_asar(asar_bytes)
    version = read_asar_version(asar_bytes, header, data_offset)
    header_sha = hashlib.sha256(header_raw).hexdigest()

    exe_bytes = exe_path.read_bytes()
    exe_has_hash = header_sha.encode("ascii") in exe_bytes

    checked_files = 0
    integrity_errors: list[str] = []
    for parts, node in iter_asar_files(header):
        integrity = node.get("integrity")
        if not integrity or "offset" not in node:
            continue
        raw = read_asar_file_bytes(asar_bytes, data_offset, node)
        checked_files += 1
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != integrity.get("hash"):
            integrity_errors.append(
                f"File hash mismatch for {'/'.join(parts)}: expected {integrity.get('hash')}, got {actual_hash}"
            )
        block_size = int(integrity.get("blockSize", 4194304))
        expected_blocks = integrity.get("blocks", [])
        actual_blocks = [
            hashlib.sha256(raw[i : i + block_size]).hexdigest()
            for i in range(0, len(raw), block_size)
        ] if raw else [hashlib.sha256(b"").hexdigest()]
        if expected_blocks != actual_blocks:
            integrity_errors.append(f"Block hash mismatch for {'/'.join(parts)}")

    # Check patched semantics
    routing = read_asar_file_bytes(
        asar_bytes, data_offset, get_asar_node(header, ["src", "helpers", "meetingTranscriptionRouting.js"])
    ).decode("utf-8", errors="replace")
    ipc = read_asar_file_bytes(
        asar_bytes, data_offset, get_asar_node(header, ["src", "helpers", "ipcHandlers.js"])
    ).decode("utf-8", errors="replace")

    patch_checks = {
        "routing_unlocked": 'localProvider: "sh"' in routing and 'throw new Error("unsupportedSelfHosted")' not in routing,
        "ipc_lease_bypassed": 'options.localProvider !== "sh"' in ipc,
        "ipc_chunk_patched": 'meetingLocalProvider === "sh"' in ipc and "/audio/transcriptions" in ipc,
    }

    # Check renderer assets for unlocked state
    assets_node = get_asar_node(header, ["src", "dist", "assets"])
    store_patched = False
    modal_patched = False
    for name, node in assets_node.get("files", {}).items():
        if not name.endswith(".js") or "offset" not in node:
            continue
        txt = read_asar_file_bytes(asar_bytes, data_offset, node).decode("utf-8", errors="replace")
        if 'localProvider:`sh`' in txt:
            store_patched = True
        if (
            "settingsPage.transcription.modes.selfHosted" in txt
            and "disabled:!1}" in txt
            and "common.comingSoon" not in txt[txt.find("settingsPage.transcription.modes.selfHosted") : txt.find("settingsPage.transcription.modes.selfHosted") + 240]
        ):
            modal_patched = True
    patch_checks["renderer_store_unlocked"] = store_patched
    patch_checks["renderer_modal_unlocked"] = modal_patched

    print(f"Target directory : {target_dir}")
    print(f"OpenWhispr version: {version}")
    print(f"ASAR header SHA256: {header_sha}")
    print(f"EXE integrity hash: {'OK (exact match)' if exe_has_hash else 'MISMATCH'}")
    print(f"ASAR files checked: {checked_files} (errors: {len(integrity_errors)})")
    for name, ok in patch_checks.items():
        print(f"Patch check [{name}]: {'PASS' if ok else 'FAIL'}")

    if integrity_errors:
        for err in integrity_errors[:20]:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if not exe_has_hash:
        print("ERROR: OpenWhispr.exe does not contain the ASAR header SHA-256 hash.", file=sys.stderr)
        return 1
    if not all(patch_checks.values()):
        print("ERROR: One or more patch checks failed.", file=sys.stderr)
        return 1

    print("VERIFIED: 100% ASAR + EXE integrity and self-hosted meeting patches confirmed.")
    return 0


def sync_install_tree(source_dir: pathlib.Path, target_dir: pathlib.Path, backup_dir: pathlib.Path | None) -> pathlib.Path | None:
    created_backup: pathlib.Path | None = None
    if target_dir.exists():
        if backup_dir is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            backup_dir = target_dir.parent / f"{target_dir.name}.backup-{stamp}"
        if backup_dir.exists():
            raise PatchError(f"Backup path already exists: {backup_dir}")
        shutil.move(str(target_dir), str(backup_dir))
        created_backup = backup_dir
        print(f"Backed up previous target install to: {backup_dir}")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    # Copy everything except resources/app.asar and OpenWhispr.exe (which we write patched directly),
    # ensuring all DLLs, .pak, locales, and resources/app.asar.unpacked match the source version.
    shutil.copytree(source_dir, target_dir)
    return created_backup


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dynamically patch installed OpenWhispr (v1.12.2+) for Self-Hosted Live Note Recording."
    )
    parser.add_argument(
        "--source",
        type=pathlib.Path,
        default=DEFAULT_SOURCE,
        help=f"Pristine OpenWhispr install directory (read-only). Default: {DEFAULT_SOURCE}",
    )
    parser.add_argument(
        "--target",
        type=pathlib.Path,
        default=DEFAULT_TARGET,
        help=f"User-writable output directory for the patched install. Default: {DEFAULT_TARGET}",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("RUMBLE_STT_URL") or os.environ.get("RUMBLE_URL") or "",
        help=(
            "Self-hosted STT base or transcriptions URL (env: RUMBLE_STT_URL). Point it straight at your "
            "Rumble-2-Flash server, e.g. http://<server-ip>:8104/v1 (DGX Spark or any NVIDIA CUDA GPU host); "
            "a LiteLLM/proxy URL also works."
        ),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("RUMBLE_STT_MODEL", DEFAULT_MODEL),
        help=f"Default STT model name (env: RUMBLE_STT_MODEL). Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("RUMBLE_API_KEY", ""),
        help=(
            "Optional Bearer API key (env: RUMBLE_API_KEY); omit it for a direct Rumble server without API_KEY, "
            "in which case no Authorization header is sent. Needed only if the server sets API_KEY or you use "
            "LiteLLM. Never printed to stdout."
        ),
    )
    parser.add_argument(
        "--backup-dir",
        type=pathlib.Path,
        default=None,
        help="Optional custom backup path if --target already exists.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Replace --target in place without moving the existing directory to a backup.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover assets and test all patches in memory without modifying any files on disk.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify ASAR file/block hashes, EXE header SHA-256, and patch markers in --target.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.verify:
        return verify_target(args.target)

    source_dir: pathlib.Path = args.source.resolve()
    target_dir: pathlib.Path = args.target.resolve()
    if source_dir == target_dir:
        raise PatchError(
            "Refusing to patch --source in place. Choose a separate user-writable --target directory."
        )

    asar_orig = source_dir / "resources" / "app.asar"
    exe_orig = source_dir / "OpenWhispr.exe"
    if not asar_orig.is_file() or not exe_orig.is_file():
        raise PatchError(f"Source directory does not look like a Windows OpenWhispr install: {source_dir}")

    stt_url = normalize_transcription_url(args.url)
    model = args.model.strip() or DEFAULT_MODEL
    api_key = args.api_key.strip()

    asar_bytes = bytearray(asar_orig.read_bytes())
    header_raw, header, data_offset, json_size = parse_asar(asar_bytes)
    version = read_asar_version(asar_bytes, header, data_offset)
    old_header_sha = hashlib.sha256(header_raw).hexdigest()

    exe_bytes = exe_orig.read_bytes()
    if old_header_sha.encode("ascii") not in exe_bytes:
        raise PatchError(
            f"Source OpenWhispr.exe does not contain expected ASAR header SHA-256 ({old_header_sha})."
        )

    store_asset, modal_asset = discover_renderer_assets(asar_bytes, header, data_offset)

    print(f"Source install    : {source_dir} (OpenWhispr v{version})")
    print(f"Target install    : {target_dir}")
    print(f"STT endpoint      : {stt_url}")
    print(f"STT model         : {model}")
    print(f"Auth header       : {'Bearer <redacted>' if api_key else 'none'}")
    print(f"Original ASAR SHA : {old_header_sha}")
    print(f"Discovered store  : {'/'.join(store_asset)}")
    print(f"Discovered modal  : {'/'.join(modal_asset)}")

    def patch_asar_file(rel_parts: list[str], transform_fn: Callable[[str], str]):
        node = get_asar_node(header, rel_parts)
        off = data_offset + int(node["offset"])
        size = int(node["size"])
        orig_text = bytes(asar_bytes[off : off + size]).decode("utf-8")
        new_text = transform_fn(orig_text)
        new_bytes = new_text.encode("utf-8")
        if len(new_bytes) != size:
            raise PatchError(
                f"In-place size invariant failed for {'/'.join(rel_parts)}: {len(new_bytes)} != {size}"
            )
        asar_bytes[off : off + size] = new_bytes

        old_file_hash = node["integrity"]["hash"]
        new_file_hash = hashlib.sha256(new_bytes).hexdigest()
        block_size = int(node["integrity"].get("blockSize", 4194304))
        old_blocks = node["integrity"]["blocks"]
        new_blocks = [
            hashlib.sha256(new_bytes[i : i + block_size]).hexdigest()
            for i in range(0, len(new_bytes), block_size)
        ]
        if len(old_blocks) != len(new_blocks):
            raise PatchError(f"Block count mismatch for {'/'.join(rel_parts)}")
        print(f"Patched {'/'.join(rel_parts)} ({size} B): {old_file_hash[:12]} -> {new_file_hash[:12]}")
        return old_file_hash, new_file_hash, list(zip(old_blocks, new_blocks))

    replacements = [
        patch_asar_file(["src", "helpers", "meetingTranscriptionRouting.js"], make_routing_patcher(model)),
        patch_asar_file(store_asset, make_settings_store_patcher()),
        patch_asar_file(modal_asset, make_settings_modal_patcher()),
        patch_asar_file(
            ["src", "helpers", "ipcHandlers.js"],
            make_ipc_handlers_patcher(stt_url, model, api_key),
        ),
    ]

    new_header_raw = header_raw
    for old_fh, new_fh, block_pairs in replacements:
        if old_fh.encode("ascii") not in new_header_raw:
            raise PatchError(f"Could not find old file hash {old_fh} in ASAR header.")
        new_header_raw = new_header_raw.replace(old_fh.encode("ascii"), new_fh.encode("ascii"))
        for old_bh, new_bh in block_pairs:
            new_header_raw = new_header_raw.replace(old_bh.encode("ascii"), new_bh.encode("ascii"))

    if len(new_header_raw) != len(header_raw):
        raise PatchError("ASAR header length changed unexpectedly during hash replacement.")

    asar_bytes[16 : 16 + json_size] = new_header_raw
    new_header_sha = hashlib.sha256(new_header_raw).hexdigest()
    print(f"Patched ASAR SHA  : {new_header_sha}")

    if args.dry_run:
        print("DRY RUN COMPLETE: All 4 targets matched and patched cleanly in memory. No files written.")
        return 0

    if args.no_backup and target_dir.exists():
        shutil.rmtree(target_dir)
    sync_install_tree(source_dir, target_dir, None if args.no_backup else args.backup_dir)

    asar_target = target_dir / "resources" / "app.asar"
    exe_target = target_dir / "OpenWhispr.exe"
    asar_target.write_bytes(asar_bytes)
    exe_target.write_bytes(
        exe_bytes.replace(old_header_sha.encode("ascii"), new_header_sha.encode("ascii"), 1)
    )
    print(f"Wrote patched binary install to: {target_dir}")
    return verify_target(target_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PatchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
