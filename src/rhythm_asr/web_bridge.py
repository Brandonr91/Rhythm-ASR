"""Zero-dependency stdlib asyncio HTTP/1.1 + RFC 6455 WebSocket bridge for Rhythm-ASR v2 (Wave 0).

Contracts governed by docs/spine/CONTRACTS.md Sections 4 & 5:
  - Bound strictly to 127.0.0.1:8765 by default (opt-in host override for Tailscale/LAN).
  - Random 256-bit bearer token stored exclusively in gitignored bridge_token.secret
    (never in config.json, never logged, never exposed by /api/health).
  - Strict Origin allowlist (never '*'), DNS-rebinding Host validation, CSWSH Origin check
    on WS /ws upgrades, and Chrome/Edge Access-Control-Allow-Private-Network: true.
  - Local Ollama/LM Studio proxy (/api/ollama/models + streaming WS analyzer) so the browser
    never calls Ollama port 11434 directly.
  - Clean socket & event-loop teardown with zero stray listening ports on stop().
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import mimetypes
import os
import re
import secrets
import struct
import threading
import time
from dataclasses import asdict, fields
from pathlib import Path

from rhythm_asr.paths import APP_ROOT
from typing import Any, Callable, Protocol
from urllib.parse import parse_qs, unquote, urlsplit

from rhythm_asr.gui_config import (
    LOOK_PRESETS,
    MODEL_PRESETS,
    OverlayConfig,
    VALID_DUAL_TRANSLATORS,
    VALID_SOURCE_LANGUAGES,
    VALID_SPEAKER_MODELS,
    VALID_TARGET_LANGUAGES,
    VALID_TRANSLATION_VIEWS,
    VALID_UI_MODES,
    detect_gpu_vram_mb,
    normalize_bridge_origins,
)
from rhythm_asr.text_format import list_vocab_packs, search_transcript_entries
from rhythm_asr.transcript_analyzer import (
    ANALYSIS_MODULES,
    AnalysisOptions,
    list_backend_models,
    normalize_summary_modules,
    parse_transcript_lines,
    run_analysis,
    run_catch_me_up,
    validate_analysis_options,
    validate_catch_me_up_lines,
)

logger = logging.getLogger("parakeet_web_bridge")

ENGINE_VERSION = "2.2.0"
API_VERSION = 1
APP_DIR = APP_ROOT
DEFAULT_TOKEN_PATH = APP_DIR / "bridge_token.secret"
DEFAULT_WEB_DIST_DIR = APP_DIR / "web" / "dist"
DEFAULT_HOSTED_ORIGINS: tuple[str, ...] = ("https://asr.eudaemon.cloud",)

_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_HTTP_HEADER_BYTES = 16_384
MAX_HTTP_BODY_BYTES = 1_048_576
MAX_WS_FRAME_BYTES = 262_144
MAX_WS_CLIENTS = 32
WS_CLIENT_QUEUE_MAX = 128
PAIR_REQUEST_TTL_S = 60.0
PAIR_DENY_COOLDOWN_S = 5.0

# Security boundary: bridge network/security and LLM credential/endpoint settings cannot be rewritten over HTTP
PATCH_FORBIDDEN_CONFIG_KEYS = frozenset(
    {
        "web_bridge_enabled",
        "web_bridge_host",
        "web_bridge_port",
        "web_bridge_allowed_origins",
        "summary_base_url",
        "summary_api_key_env",
        "transcript_dir",
    }
)
_VALID_CONFIG_KEYS = frozenset(f.name for f in fields(OverlayConfig))
_DEFAULT_CONFIG_DICT: dict[str, Any] = asdict(OverlayConfig())

_STATUS_PHRASES = {
    101: "Switching Protocols",
    200: "OK",
    202: "Accepted",
    204: "No Content",
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    409: "Conflict",
    413: "Payload Too Large",
    426: "Upgrade Required",
    429: "Too Many Requests",
    500: "Internal Server Error",
    501: "Not Implemented",
    503: "Service Unavailable",
}

_LOCAL_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rhythm-ASR Local Bridge</title>
<style>
  body { background:#0b0d12; color:#eaeaea; font-family:system-ui,-apple-system,Segoe UI,sans-serif; margin:0; padding:32px; }
  .card { max-width:560px; margin:48px auto; padding:24px 28px; background:#141821; border:1px solid #262c38; border-radius:14px; }
  h1 { margin:0 0 8px; font-size:20px; }
  p { margin:8px 0; color:#b6bcc8; line-height:1.5; font-size:14px; }
  code { background:#1d2330; padding:2px 6px; border-radius:5px; color:#7ae59b; }
</style>
</head>
<body>
  <div class="card">
    <h1>Rhythm-ASR Local Bridge Ready</h1>
    <p>Wave 0 HTTP + WebSocket bridge is active on loopback. Full PWA UI assets will mount here once <code>web/dist/</code> is built (Issue #11).</p>
    <p>Health endpoint: <code>GET /api/health</code> | WebSocket: <code>/ws</code> | OBS route: <code>/obs</code></p>
  </div>
</body>
</html>
"""

_OBS_PLACEHOLDER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Rhythm-ASR OBS Browser Source</title>
<style>
  html, body { margin:0; padding:0; background:rgba(0,0,0,0); overflow:hidden; color:#eaeaea; font-family:Segoe UI,sans-serif; }
</style>
</head>
<body>
  <div id="rhythm-obs-root" data-api-version="1"></div>
</body>
</html>
"""


class BridgeAdapter(Protocol):
    """Thread-safe controller boundary decoupling web_bridge.py from PySide6."""

    def get_config(self) -> OverlayConfig: ...
    def get_state_snapshot(self) -> dict[str, Any]: ...
    def get_caption_snapshot(self) -> list[dict[str, Any]]: ...
    def get_transcript_entries(self) -> list[str]: ...
    def patch_config(self, updates: dict[str, Any]) -> dict[str, Any]: ...
    def run_action(self, action: str, params: dict[str, Any]) -> dict[str, Any]: ...
    def unload_gpu_models(self) -> None: ...
    def get_vram_mb(self) -> int: ...


def load_or_create_bridge_token(path: Path = DEFAULT_TOKEN_PATH) -> str:
    """Load or generate a persistent 256-bit random bearer token in gitignored bridge_token.secret."""
    token_path = Path(path)
    if token_path.is_file():
        try:
            existing = token_path.read_text(encoding="utf-8").strip()
            if len(existing) >= 32 and not any(ch.isspace() for ch in existing):
                return existing
        except Exception:
            pass
    token = secrets.token_urlsafe(32)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = token_path.with_suffix(token_path.suffix + ".tmp")
    if os.name != "nt":
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.chmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(token + "\n")
    else:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(token + "\n")
    tmp.replace(token_path)
    return token


def suggest_ollama_model(
    vram_mb: int,
    *,
    concurrent_asr_live: bool = False,
    free_vram_mb: int | None = None,
) -> dict[str, Any]:
    """Return VRAM-matched local Ollama suggestion per docs/spine/CONTRACTS.md Section 4.

    Distinguishes post-session / ASR-unloaded capacity (`recommended_model` by default) from
    simultaneous live ASR + local LLM coexistence (`live_recommended_model`), because a 9B
    local model (~6.55 GiB) alongside desktop + live ASR (~8.8-9.3 GiB) spills WDDM VRAM on
    12-16 GB GPUs.
    """
    v = max(0, int(vram_mb))
    free_mb = max(0, int(free_vram_mb)) if free_vram_mb is not None else None
    if v >= 20000 or (free_mb is not None and free_mb >= 7500 and v >= 11500):
        live_model = "qwen3.5:9b"
        live_smaller = False
        live_note = "Sufficient VRAM headroom for simultaneous live ASR + qwen3.5:9b."
    elif v >= 11500:
        live_model = "qwen3.5:4b"
        live_smaller = True
        live_note = (
            "For simultaneous live ASR + local LLM (Live Translate / Pass 3C) on 12-16 GB GPUs, "
            "use qwen3.5:4b or a remote OpenAI-compatible API to avoid WDDM VRAM spill; "
            "qwen3.5:9b works best post-session or with Unload ASR GPU."
        )
    elif v >= 7500:
        live_model = "qwen3.5:4b"
        live_smaller = True
        live_note = "Use qwen3.5:4b with Unload ASR GPU or configure a remote OpenAI-compatible API."
    else:
        live_model = ""
        live_smaller = True
        live_note = "Use $0 Speaker Talk Stats or configure a remote OpenAI-compatible env-var API key."

    if v >= 11500:
        rec_model = live_model if concurrent_asr_live else "qwen3.5:9b"
        return {
            "recommended_model": rec_model,
            "tier": "high_vram",
            "recommend_unload_asr": bool(concurrent_asr_live and live_smaller),
            "note": live_note if concurrent_asr_live else "Plenty of VRAM for post-session qwen3.5:9b with keep_alive=0 release.",
            "live_recommended_model": live_model,
            "live_recommend_remote_or_smaller": live_smaller,
            "live_note": live_note,
        }
    if v >= 7500:
        return {
            "recommended_model": "qwen3.5:4b",
            "tier": "mid_vram",
            "recommend_unload_asr": True,
            "note": "Use qwen3.5:4b or enable Unload ASR GPU during analysis.",
            "live_recommended_model": live_model,
            "live_recommend_remote_or_smaller": live_smaller,
            "live_note": live_note,
        }
    return {
        "recommended_model": "",
        "tier": "low_vram_or_cpu",
        "recommend_unload_asr": True,
        "note": "Use $0 Speaker Talk Stats or configure an OpenAI-compatible env-var API key.",
        "live_recommended_model": "",
        "live_recommend_remote_or_smaller": True,
        "live_note": live_note,
    }


_ENV_VAR_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,119}_API_KEY$")
_STRICT_ENUM_CONFIG: dict[str, frozenset[str]] = {
    "ui_mode": VALID_UI_MODES,
    "ui_theme": frozenset({"Dark", "OLED", "Light"}),
    "provider": frozenset({"cuda", "cpu"}),
    "refiner_model": frozenset({"cohere-2b", "cohere-nano", "tdt-v2", "tdt-v3", "canary-1b"}),
    "refiner_precision": frozenset({"fp32", "q4f16", "int8"}),
    "speaker_model": VALID_SPEAKER_MODELS,
    "source_language": VALID_SOURCE_LANGUAGES,
    "target_language": VALID_TARGET_LANGUAGES,
    "translation_view": VALID_TRANSLATION_VIEWS,
    "dual_translator": VALID_DUAL_TRANSLATORS,
    "summary_provider": frozenset({"ollama", "lmstudio", "openai_compat"}),
    "align": frozenset({"left", "center", "right"}),
    "background": frozenset({"none", "line", "block"}),
    "flow_mode": frozenset({"rollup", "pop"}),
}
_INT_BOUNDS_CONFIG: dict[str, tuple[int, int]] = {
    "font_size": (12, 120),
    "text_opacity": (10, 100),
    "bg_opacity": (0, 100),
    "padding_x": (0, 120),
    "padding_y": (0, 80),
    "corner_radius": (0, 48),
    "max_lines": (1, 12),
    "max_chars": (20, 240),
    "width": (240, 5120),
    "fade_ms": (0, 2000),
    "copy_lines_count": (1, 500),
    "replay_buffer_seconds": (15, 120),
    "recap_window_min": (1, 30),
    "keyword_watch_cooldown_s": (5, 300),
    "speaker_max_count": (2, 50),
    "speaker_collar_ms": (0, 400),
    "dual_context_lines": (0, 4),
    "pass3_window_s": (30, 60),
    "pass3_beam_size": (2, 4),
}
_INT_ENUM_CONFIG: dict[str, frozenset[int]] = {
    "step_chunks": frozenset({1, 2, 3}),
    "right_frames": frozenset({8, 16}),
    "capture_block_ms": frozenset({5, 10, 25}),
}
_FLOAT_BOUNDS_CONFIG: dict[str, tuple[float, float]] = {
    "outline_width": (0.0, 12.0),
    "shadow_offset": (0.0, 20.0),
    "shadow_softness": (0.0, 30.0),
    "line_spacing": (0.8, 3.0),
    "clear_after_s": (0.5, 120.0),
    "speaker_threshold": (0.20, 0.95),
    "speaker_ambiguity_margin": (0.0, 0.25),
    "speaker_enroll_min_quality": (0.20, 0.95),
    "speaker_min_turn_s": (0.20, 2.00),
    "dual_flush_gap_s": (0.50, 3.00),
    "refiner_timeout_s": (1.0, 20.0),
    "refiner_min_word_retention": (0.0, 0.85),
    "pass3_min_token_retention": (0.60, 0.95),
}


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def _loads_strict_json(raw_bytes: bytes) -> Any:
    return json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)


def _resolve_within_dist(candidate: Path, root_resolved: Path) -> Path | None:
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root_resolved)
        return resolved
    except (ValueError, OSError):
        return None


def _validate_http_base_url(raw: str) -> tuple[bool, str]:
    s = raw.strip()
    if not s:
        return True, ""
    if any(ch.isspace() for ch in s):
        return False, "base_url must not contain whitespace"
    parts = urlsplit(s)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False, "base_url must be an http:// or https:// URL"
    try:
        _ = parts.port
    except ValueError:
        return False, "base_url has an invalid port"
    host = parts.hostname.strip().lower().rstrip(".")
    if host == "metadata.google.internal":
        return False, "base_url cannot target cloud metadata hosts"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (ip.is_link_local or ip.is_unspecified or ip.is_multicast):
        return False, "base_url cannot target link-local, unspecified, or multicast IPs"
    return True, s


def _validate_env_var_name(raw: str) -> tuple[bool, str]:
    s = raw.strip()
    if not s:
        return True, ""
    if not _ENV_VAR_RE.match(s):
        return False, "summary_api_key_env must be an *_API_KEY environment variable name (never a raw API key)"
    return True, s


def sanitize_config_patch(updates: object) -> tuple[dict[str, Any], list[str]]:
    """Validate incoming PATCH /api/config payloads fail-closed against OverlayConfig."""
    if not isinstance(updates, dict):
        return {}, ["body must be a JSON object"]
    clean: dict[str, Any] = {}
    errors: list[str] = []
    defaults = _DEFAULT_CONFIG_DICT
    for k, v in updates.items():
        if not isinstance(k, str):
            errors.append("non-string config key")
            continue
        if k in PATCH_FORBIDDEN_CONFIG_KEYS:
            errors.append(f"field {k!r} cannot be modified over HTTP")
            continue
        if k not in _VALID_CONFIG_KEYS:
            errors.append(f"unknown config field {k!r}")
            continue
        if k in _STRICT_ENUM_CONFIG:
            if not isinstance(v, str) or v.strip() not in _STRICT_ENUM_CONFIG[k]:
                errors.append(f"invalid {k} {v!r}")
                continue
            clean[k] = v.strip()
        elif k == "summary_modules":
            if not isinstance(v, dict):
                errors.append("summary_modules must be an object")
                continue
            clean[k] = normalize_summary_modules(v)
        elif k == "enabled_vocab_packs":
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                errors.append("enabled_vocab_packs must be a list of strings")
                continue
            seen: set[str] = set()
            packs: list[str] = []
            for x in v:
                s = x.strip()
                if s and s not in seen:
                    seen.add(s)
                    packs.append(s)
            clean[k] = packs
        elif k in ("auto_stop_idle_min", "standby_audio_remind_s", "standby_audio_cooldown_min"):
            bounds = {
                "auto_stop_idle_min": (1, 60),
                "standby_audio_remind_s": (5, 120),
                "standby_audio_cooldown_min": (1, 60),
            }
            lo, hi = bounds[k]
            if isinstance(v, bool) or not isinstance(v, int):
                errors.append(f"{k} must be an integer")
                continue
            clean[k] = max(lo, min(hi, v))
        elif k in (
            "text_color",
            "outline_color",
            "shadow_color",
            "background_color",
            "overlay_highlight_entity_color",
            "overlay_highlight_keyword_color",
            "transcript_text_color",
            "translation_text_color",
        ):
            if not isinstance(v, str):
                errors.append(f"{k} must be a hex color string")
                continue
            cval = v.strip()
            if cval == "" and k in ("transcript_text_color", "translation_text_color"):
                clean[k] = ""
            elif len(cval) == 7 and cval.startswith("#") and all(ch in "0123456789abcdefABCDEF" for ch in cval[1:]):
                clean[k] = f"#FF{cval[1:].upper()}"
            elif len(cval) == 9 and cval.startswith("#") and all(ch in "0123456789abcdefABCDEF" for ch in cval[1:]):
                clean[k] = cval.upper()
            else:
                errors.append(f"invalid hex color for {k}: {v!r}")
        elif k in ("x", "y"):
            if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
                errors.append(f"{k} must be an integer or null")
                continue
            clean[k] = v
        else:
            ref = defaults[k]
            if isinstance(ref, bool):
                if not isinstance(v, bool):
                    errors.append(f"{k} must be a boolean")
                    continue
                clean[k] = v
            elif isinstance(ref, int):
                if isinstance(v, bool) or not isinstance(v, int):
                    errors.append(f"{k} must be an integer")
                    continue
                if k in _INT_ENUM_CONFIG and v not in _INT_ENUM_CONFIG[k]:
                    errors.append(f"invalid {k} {v!r}")
                    continue
                if k in _INT_BOUNDS_CONFIG:
                    lo, hi = _INT_BOUNDS_CONFIG[k]
                    if v < lo or v > hi:
                        errors.append(f"{k} must be between {lo} and {hi}")
                        continue
                clean[k] = v
            elif isinstance(ref, float):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    errors.append(f"{k} must be a number")
                    continue
                fval = float(v)
                if not math.isfinite(fval):
                    errors.append(f"{k} must be a finite number")
                    continue
                if k in _FLOAT_BOUNDS_CONFIG:
                    lo, hi = _FLOAT_BOUNDS_CONFIG[k]
                    if fval < lo or fval > hi:
                        errors.append(f"{k} must be between {lo} and {hi}")
                        continue
                clean[k] = fval
            elif isinstance(ref, str):
                if not isinstance(v, str):
                    errors.append(f"{k} must be a string")
                    continue
                clean[k] = v
            else:
                clean[k] = v
    return clean, errors


def _ws_accept_key(client_key: str) -> str:
    digest = hashlib.sha1((client_key.strip() + _WS_MAGIC_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _ws_encode_frame(opcode: int, payload: bytes = b"") -> bytes:
    """Encode an unmasked server-to-client RFC 6455 frame."""
    header = bytearray()
    header.append(0x80 | (opcode & 0x0F))
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n <= 0xFFFF:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


class _WSFragState:
    __slots__ = ("opcode", "fragments", "total_len")

    def __init__(self) -> None:
        self.opcode: int | None = None
        self.fragments: list[bytes] = []
        self.total_len: int = 0

    def reset(self) -> None:
        self.opcode = None
        self.fragments.clear()
        self.total_len = 0


async def _ws_read_frame(
    reader: asyncio.StreamReader,
    frag_state: _WSFragState | None = None,
) -> tuple[int, bytes] | None:
    """Read one masked client-to-server RFC 6455 frame (preserving fragmentation across control frames)."""
    state = frag_state if frag_state is not None else _WSFragState()

    while True:
        try:
            hdr = await reader.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            return None
        b0, b1 = hdr[0], hdr[1]
        if b0 & 0x70:
            raise ValueError("ws_protocol_rsv_nonzero")
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        if opcode not in (0x0, 0x1, 0x2, 0x8, 0x9, 0xA):
            raise ValueError("ws_protocol_reserved_opcode")
        masked = bool(b1 & 0x80)
        if not masked:
            raise ValueError("ws_protocol_unmasked_client_frame")

        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]

        if length > MAX_WS_FRAME_BYTES:
            raise OverflowError("ws_frame_too_large")
        if opcode < 0x8 and (state.total_len + length) > MAX_WS_FRAME_BYTES:
            raise OverflowError("ws_frame_too_large")

        mask_key = await reader.readexactly(4)
        raw = await reader.readexactly(length) if length else b""
        unmasked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(raw))

        # Control frames (close=8, ping=9, pong=10) MUST NOT be fragmented and MUST be <= 125 bytes
        if opcode >= 0x8:
            if not fin or length > 125:
                raise ValueError("ws_protocol_invalid_control_frame")
            return opcode, unmasked

        if opcode == 0x0:
            if state.opcode is None:
                raise ValueError("ws_protocol_unexpected_continuation")
            state.fragments.append(unmasked)
            state.total_len += len(unmasked)
        else:
            if state.opcode is not None:
                raise ValueError("ws_protocol_interleaved_data_frame")
            state.opcode = opcode
            state.fragments = [unmasked]
            state.total_len = len(unmasked)

        if fin:
            done_op = state.opcode
            done_bytes = b"".join(state.fragments)
            state.reset()
            return done_op, done_bytes


class _WSClient:
    __slots__ = ("client_id", "writer", "queue")

    def __init__(self, client_id: int, writer: asyncio.StreamWriter) -> None:
        self.client_id = client_id
        self.writer = writer
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=WS_CLIENT_QUEUE_MAX)


class _PairSession:
    __slots__ = ("request_id", "poll_secret", "origin", "created_at", "expires_at", "status")

    def __init__(self, request_id: str, poll_secret: str, origin: str, ttl_s: float) -> None:
        now = time.monotonic()
        self.request_id = request_id
        self.poll_secret = poll_secret
        self.origin = origin
        self.created_at = now
        self.expires_at = now + max(0.05, float(ttl_s))
        self.status = "pending"


class LocalWebBridge:
    """Async HTTP/1.1 + WebSocket local control bridge running on a dedicated daemon thread."""

    def __init__(
        self,
        adapter: BridgeAdapter,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        allowed_origins: list[str] | None = None,
        token_path: Path = DEFAULT_TOKEN_PATH,
        web_dist_dir: Path = DEFAULT_WEB_DIST_DIR,
        pair_ttl_s: float = PAIR_REQUEST_TTL_S,
        pair_deny_cooldown_s: float = PAIR_DENY_COOLDOWN_S,
    ) -> None:
        self.adapter = adapter
        self.host = (host or "127.0.0.1").strip() or "127.0.0.1"
        self.port = int(port)
        self._extra_origins = normalize_bridge_origins(list(DEFAULT_HOSTED_ORIGINS) + list(allowed_origins or []))
        self.token_path = Path(token_path)
        self.web_dist_dir = Path(web_dist_dir)
        self.token = load_or_create_bridge_token(self.token_path)
        self._pair_ttl_s = max(0.05, float(pair_ttl_s))
        self._pair_deny_cooldown_s = max(0.0, float(pair_deny_cooldown_s))

        self.bound_port: int = 0
        self.running: bool = False
        self.start_error: str = ""

        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.AbstractServer | None = None
        self._thread: threading.Thread | None = None
        self._ready_evt = threading.Event()
        self._clients: dict[int, _WSClient] = {}
        self._active_writers: set[asyncio.StreamWriter] = set()
        self._ws_clients_count: int = 0
        self._ws_dropped_frames: int = 0
        self._next_client_id: int = 1
        self._event_seq: int = 0
        self._seq_lock = threading.Lock()
        self._analysis_lock = threading.Lock()
        self._analysis_active: bool = False
        self._analysis_cancel: threading.Event | None = None
        self._analysis_thread: threading.Thread | None = None
        self._analysis_job_id: int = 0
        self._recap_lock = threading.Lock()
        self._recap_active: bool = False
        self._recap_cancel: threading.Event | None = None
        self._recap_thread: threading.Thread | None = None
        self._recap_job_id: int = 0
        self._config_patch_lock = threading.Lock()
        self._pair_lock = threading.Lock()
        self._pair_session: _PairSession | None = None
        self._pair_deny_cooldown_until: float = 0.0
        self._origins_cache_key: tuple[int, str, tuple[str, ...], tuple[str, ...]] | None = None
        self._origins_cache_set: set[str] = set()
        self._origins_cache_hosts: set[str] = set()

    def _allowed_origins(self) -> set[str]:
        p = self.bound_port or self.port
        get_orig_fn = getattr(self.adapter, "get_allowed_origins", None)
        if callable(get_orig_fn):
            raw_cfg_origins = tuple(get_orig_fn() or ())
        else:
            cfg = self.adapter.get_config()
            raw_cfg_origins = tuple(getattr(cfg, "web_bridge_allowed_origins", ()) or ())
        cache_key = (p, self.host, tuple(self._extra_origins), raw_cfg_origins)
        if cache_key == self._origins_cache_key:
            return self._origins_cache_set
        allowed = {
            f"http://127.0.0.1:{p}",
            f"http://localhost:{p}",
            f"http://[::1]:{p}",
        }
        h_low = self.host.lower()
        if h_low not in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::"):
            h_fmt = f"[{h_low}]" if (":" in h_low and not h_low.startswith("[")) else h_low
            allowed.add(f"http://{h_fmt}:{p}")
        for orig in self._extra_origins:
            allowed.add(orig)
        for orig in normalize_bridge_origins(list(raw_cfg_origins)):
            allowed.add(orig)
        hosts = {
            (urlsplit(o).hostname or "").strip().lower().rstrip(".")
            for o in allowed
        }
        self._origins_cache_set = allowed
        self._origins_cache_hosts = hosts
        self._origins_cache_key = cache_key
        return allowed

    def _allowed_host_headers(self) -> set[str]:
        p = self.bound_port or self.port
        hosts = {
            "127.0.0.1",
            f"127.0.0.1:{p}",
            "localhost",
            f"localhost:{p}",
            "[::1]",
            f"[::1]:{p}",
        }
        h_low = self.host.lower()
        if h_low not in ("0.0.0.0", "::"):
            h_fmt = f"[{h_low}]" if (":" in h_low and not h_low.startswith("[")) else h_low
            hosts.add(h_fmt)
            hosts.add(f"{h_fmt}:{p}")
        return hosts

    def _is_host_allowed(self, headers: dict[str, str]) -> bool:
        host_hdr = headers.get("host", "").strip().lower()
        if not host_hdr or any(ch.isspace() for ch in host_hdr):
            return False
        if self.host in ("0.0.0.0", "::"):
            if host_hdr in self._allowed_host_headers():
                return True
            try:
                parsed = urlsplit(f"http://{host_hdr}")
                _ = parsed.port
                hn = (parsed.hostname or "").strip().lower().rstrip(".")
            except ValueError:
                return False
            if not hn:
                return False
            if hn in ("localhost", "127.0.0.1", "::1"):
                return True
            try:
                ip = ipaddress.ip_address(hn)
            except ValueError:
                ip = None
            if ip is not None:
                is_cgnat = isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10")
                return bool(
                    (ip.is_loopback or ip.is_private or is_cgnat)
                    and not ip.is_link_local
                    and not ip.is_unspecified
                    and not ip.is_multicast
                )
            self._allowed_origins()
            return hn in self._origins_cache_hosts
        return host_hdr in self._allowed_host_headers()

    def _check_origin(self, headers: dict[str, str]) -> tuple[bool, str]:
        """Return (allowed, matched_origin). Rejects non-allowlisted browser Origins fail-closed."""
        raw_origin = headers.get("origin", "").strip()
        if not raw_origin:
            return True, ""
        norm = raw_origin.rstrip("/").lower()
        if norm in self._allowed_origins():
            return True, raw_origin.rstrip("/")
        return False, ""

    def _extract_bearer(self, headers: dict[str, str], query_params: dict[str, list[str]] | None = None) -> str:
        auth = headers.get("authorization", "").strip()
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        if query_params is not None:
            toks = query_params.get("token")
            if toks:
                return toks[0].strip()
        return ""

    def _is_authorized(self, headers: dict[str, str], query_params: dict[str, list[str]] | None = None) -> bool:
        cand = self._extract_bearer(headers, query_params=query_params)
        if not cand:
            return False
        return hmac.compare_digest(cand.encode("utf-8"), self.token.encode("utf-8"))

    def start(self, timeout: float = 3.0) -> bool:
        if self.running:
            return True
        self.start_error = ""
        self._ready_evt.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="rhythm-web-bridge",
        )
        self._thread.start()
        if not self._ready_evt.wait(timeout=timeout):
            self.start_error = "Timed out starting local web bridge"
            logger.warning("%s", self.start_error)
            return False
        return self.running

    def _supports_interactive_pairing(self) -> bool:
        return callable(getattr(self.adapter, "request_pairing", None))

    def resolve_pairing(self, request_id: str, approved: bool) -> bool:
        """Thread-safe decision callback invoked by desktop Allow/Deny pairing UI."""
        rid = str(request_id or "")
        if not rid or not rid.isascii():
            return False
        rid_bytes = rid.encode("utf-8")
        now = time.monotonic()
        with self._pair_lock:
            sess = self._pair_session
            if sess is None or not hmac.compare_digest(sess.request_id.encode("utf-8"), rid_bytes):
                return False
            if now >= sess.expires_at:
                sess.status = "expired"
                return False
            if sess.status != "pending":
                return False
            if approved:
                sess.status = "approved"
            else:
                sess.status = "denied"
                self._pair_deny_cooldown_until = now + self._pair_deny_cooldown_s
            return True

    def stop(self, timeout: float = 3.0) -> None:
        stale_pair_id = ""
        with self._pair_lock:
            if self._pair_session is not None:
                stale_pair_id = self._pair_session.request_id
                self._pair_session.status = "cancelled"
                self._pair_session = None
        if stale_pair_id:
            cancel_fn = getattr(self.adapter, "cancel_pairing", None)
            if callable(cancel_fn):
                try:
                    cancel_fn(stale_pair_id)
                except Exception:
                    pass
        with self._analysis_lock:
            if self._analysis_cancel is not None:
                self._analysis_cancel.set()
            ath = self._analysis_thread
        with self._recap_lock:
            if self._recap_cancel is not None:
                self._recap_cancel.set()
            rth = self._recap_thread
        loop = self._loop
        if loop is not None and loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._shutdown_async(), loop)
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout)
        if ath is not None and ath.is_alive():
            ath.join(timeout=min(1.5, timeout))
        if rth is not None and rth.is_alive():
            rth.join(timeout=min(1.5, timeout))
        self._thread = None
        self._loop = None
        self._server = None
        self.running = False
        self.bound_port = 0
        self._ws_clients_count = 0

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        """Thread-safe broadcast of a structured JSON event to all connected WS clients."""
        if not self.running or self._ws_clients_count <= 0:
            return
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        with self._seq_lock:
            self._event_seq += 1
            seq = self._event_seq
        msg = {
            "type": event_type,
            "seq": seq,
            "ts": round(time.time(), 3),
            "data": payload,
        }
        frame = _ws_encode_frame(
            0x1,
            json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8"),
        )
        try:
            loop.call_soon_threadsafe(self._fanout_frame, event_type, frame)
        except RuntimeError:
            pass

    @property
    def ws_dropped_frames(self) -> int:
        return self._ws_dropped_frames

    def _fanout_frame(self, event_type: str, frame: bytes) -> None:
        _ = event_type
        for client in list(self._clients.values()):
            q = client.queue
            if q.full():
                # Evict oldest queued frame so slow/backgrounded tabs never bloat RAM or
                # drop newer critical control events (config_updated, speaker_update, etc.).
                try:
                    evicted = q.get_nowait()
                    if evicted is None:
                        # Preserve shutdown sentinel; client is closing.
                        try:
                            q.put_nowait(None)
                        except asyncio.QueueFull:
                            pass
                        self._ws_dropped_frames += 1
                        continue
                    self._ws_dropped_frames += 1
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(frame)
            except asyncio.QueueFull:
                self._ws_dropped_frames += 1

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._start_server_async())
            self.running = True
            self._ready_evt.set()
            loop.run_forever()
        except Exception as exc:
            self.start_error = str(exc)
            self.running = False
            logger.warning("Local web bridge failed to bind %s:%s (%s)", self.host, self.port, exc)
            self._ready_evt.set()
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            loop.close()
            self.running = False
            self._ws_clients_count = 0

    async def _start_server_async(self) -> None:
        # On Windows, reuse_address=False prevents silently double-binding an occupied port
        server = await asyncio.start_server(
            self._handle_connection,
            host=self.host,
            port=self.port,
            reuse_address=(os.name != "nt"),
        )
        self._server = server
        if server.sockets:
            self.bound_port = int(server.sockets[0].getsockname()[1])
        logger.info("Local web bridge listening on http://%s:%d", self.host, self.bound_port)

    async def _shutdown_async(self) -> None:
        close_frame = _ws_encode_frame(0x8, struct.pack("!H", 1001))
        for client in list(self._clients.values()):
            # Make room for both CLOSE frame and None sentinel without racing writer.drain()
            while client.queue.qsize() >= max(1, client.queue.maxsize - 1):
                try:
                    client.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                client.queue.put_nowait(close_frame)
                client.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
        await asyncio.sleep(0.02)
        for client in list(self._clients.values()):
            try:
                client.writer.close()
            except Exception:
                pass
        self._clients.clear()
        self._ws_clients_count = 0
        for w in list(self._active_writers):
            try:
                w.close()
            except Exception:
                pass
        self._active_writers.clear()
        if self._server is not None:
            self._server.close()
            close_clients = getattr(self._server, "close_clients", None)
            if callable(close_clients):
                try:
                    close_clients()
                except Exception:
                    pass
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=0.5)
            except asyncio.TimeoutError:
                abort_clients = getattr(self._server, "abort_clients", None)
                if callable(abort_clients):
                    try:
                        abort_clients()
                    except Exception:
                        pass
            self._server = None

    async def _send_http(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        body: bytes = b"",
        *,
        content_type: str = "application/json; charset=utf-8",
        origin: str = "",
        extra_headers: dict[str, str] | None = None,
        allow_frame: bool = False,
    ) -> None:
        phrase = _STATUS_PHRASES.get(status, "OK")
        has_custom_cc = bool(
            extra_headers and any(k.lower() == "cache-control" for k in extra_headers)
        )
        lines = [
            f"HTTP/1.1 {status} {phrase}",
            f"Content-Length: {len(body)}",
            "Connection: close",
        ]
        if not has_custom_cc:
            lines.append("Cache-Control: no-store")
        lines.append("X-Content-Type-Options: nosniff")
        if content_type.startswith("text/html") and not allow_frame:
            lines.append("X-Frame-Options: DENY")
            lines.append("Content-Security-Policy: frame-ancestors 'none'")
        if body or status not in (204,):
            lines.append(f"Content-Type: {content_type}")
        if origin:
            lines.append(f"Access-Control-Allow-Origin: {origin}")
            lines.append("Vary: Origin")
            lines.append("Access-Control-Allow-Private-Network: true")
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        raw = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body
        writer.write(raw)
        await writer.drain()

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        data: dict[str, Any],
        *,
        origin: str = "",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8")
        await self._send_http(writer, status, body, origin=origin, extra_headers=extra_headers)

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self._active_writers.add(writer)
        ws_upgraded = False
        matched_origin = ""
        try:
            try:
                raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
                if len(raw_head) > MAX_HTTP_HEADER_BYTES:
                    await self._send_json(writer, 413, {"error": "headers_too_large"})
                    return
            except asyncio.LimitOverrunError:
                await self._send_json(writer, 413, {"error": "headers_too_large"})
                return
            except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, OSError):
                return

            head_text = raw_head[:-4].decode("latin-1")
            head_lines = head_text.split("\r\n")
            if not head_lines:
                await self._send_json(writer, 400, {"error": "empty_request"})
                return
            req_parts = head_lines[0].split(" ", 2)
            if len(req_parts) != 3:
                await self._send_json(writer, 400, {"error": "malformed_request_line"})
                return
            method, target, _proto = req_parts[0].upper(), req_parts[1], req_parts[2]

            headers: dict[str, str] = {}
            for ln in head_lines[1:]:
                if ":" not in ln:
                    continue
                k, v = ln.split(":", 1)
                kl = k.strip().lower()
                if kl in ("host", "origin", "content-length") and kl in headers:
                    await self._send_json(writer, 400, {"error": f"duplicate_{kl}_header"})
                    return
                headers[kl] = v.strip()

            if not self._is_host_allowed(headers):
                await self._send_json(writer, 403, {"error": "forbidden_host"})
                return

            origin_ok, matched_origin = self._check_origin(headers)
            if not origin_ok:
                await self._send_json(writer, 403, {"error": "forbidden_origin"})
                return

            parsed = urlsplit(target)
            path = parsed.path or "/"
            query = parse_qs(parsed.query, keep_blank_values=False)

            if method == "OPTIONS":
                cors_extra = {
                    "Access-Control-Allow-Methods": "GET, POST, PATCH, OPTIONS",
                    "Access-Control-Allow-Headers": "Authorization, Content-Type",
                    "Access-Control-Max-Age": "600",
                }
                if not matched_origin:
                    cors_extra["Access-Control-Allow-Private-Network"] = "true"
                await self._send_http(
                    writer,
                    204,
                    b"",
                    origin=matched_origin,
                    extra_headers=cors_extra,
                )
                return

            # WebSocket upgrade on /ws
            if path == "/ws":
                if method != "GET":
                    await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=matched_origin)
                    return
                if headers.get("upgrade", "").lower() != "websocket":
                    await self._send_json(writer, 426, {"error": "websocket_upgrade_required"}, origin=matched_origin)
                    return
                if headers.get("sec-websocket-version", "").strip() != "13":
                    await self._send_json(
                        writer,
                        426,
                        {"error": "unsupported_ws_version"},
                        origin=matched_origin,
                        extra_headers={"Sec-WebSocket-Version": "13"},
                    )
                    return
                if not self._is_authorized(headers, query_params=query):
                    await self._send_json(writer, 401, {"error": "unauthorized"}, origin=matched_origin)
                    return
                ws_key = headers.get("sec-websocket-key", "").strip()
                if not ws_key or not ws_key.isascii() or any(ch.isspace() for ch in ws_key):
                    await self._send_json(writer, 400, {"error": "invalid_ws_key"}, origin=matched_origin)
                    return
                if len(self._clients) >= MAX_WS_CLIENTS:
                    await self._send_json(writer, 503, {"error": "too_many_ws_clients"}, origin=matched_origin)
                    return
                ws_upgraded = True
                await self._handle_websocket(reader, writer, ws_key, matched_origin)
                return

            # Read request body if Content-Length present
            body_bytes = b""
            if method in ("POST", "PATCH", "PUT"):
                if "transfer-encoding" in headers:
                    await self._send_json(writer, 501, {"error": "transfer_encoding_not_supported"}, origin=matched_origin)
                    return
                raw_cl = headers.get("content-length", "0").strip()
                try:
                    cl = int(raw_cl)
                except ValueError:
                    await self._send_json(writer, 400, {"error": "invalid_content_length"}, origin=matched_origin)
                    return
                if cl < 0 or cl > MAX_HTTP_BODY_BYTES:
                    await self._send_json(writer, 413, {"error": "body_too_large"}, origin=matched_origin)
                    return
                if cl > 0:
                    body_bytes = await asyncio.wait_for(reader.readexactly(cl), timeout=10.0)

            await self._dispatch_http(method, path, query, headers, body_bytes, writer, matched_origin)
        except (asyncio.IncompleteReadError, ConnectionError, OSError, asyncio.CancelledError):
            pass
        except Exception:
            logger.exception("Bridge request error")
            if not ws_upgraded:
                try:
                    await self._send_json(writer, 500, {"error": "internal_server_error"}, origin=matched_origin)
                except Exception:
                    pass
        finally:
            self._active_writers.discard(writer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _build_state_snapshot(self) -> dict[str, Any]:
        state = await asyncio.to_thread(self.adapter.get_state_snapshot)
        state.setdefault("api_version", API_VERSION)
        state.setdefault("engine_version", ENGINE_VERSION)
        state.setdefault("look_presets", list(LOOK_PRESETS.keys()))
        state.setdefault("model_presets", list(MODEL_PRESETS.keys()))
        state.setdefault(
            "vocab_packs",
            [
                {
                    "pack_id": pk.pack_id,
                    "title": pk.title,
                    "description": pk.description,
                    "rule_count": pk.rule_count,
                }
                for pk in list_vocab_packs()
            ],
        )
        state.setdefault(
            "analysis_modules",
            [
                {
                    "key": m.key,
                    "label": m.label,
                    "description": m.description,
                    "requires_llm": m.requires_llm,
                }
                for m in ANALYSIS_MODULES
            ],
        )
        with self._analysis_lock:
            state["analysis_running"] = bool(
                self._analysis_active or (self._analysis_thread is not None and self._analysis_thread.is_alive())
            )
        with self._recap_lock:
            state["recap_running"] = bool(
                self._recap_active or (self._recap_thread is not None and self._recap_thread.is_alive())
            )
        return state

    async def _dispatch_http(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        headers: dict[str, str],
        body_bytes: bytes,
        writer: asyncio.StreamWriter,
        origin: str,
    ) -> None:
        # 1. Unauthenticated metadata-only handshake (CONTRACTS.md Section 5)
        if path == "/api/health":
            if method != "GET":
                await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=origin)
                return
            cfg = self.adapter.get_config()
            payload = {
                "app": "rhythm-asr",
                "engine_version": ENGINE_VERSION,
                "api_version": API_VERSION,
                "ui_mode": cfg.ui_mode,
                "paired": self._is_authorized(headers),
                "interactive_pair": self._supports_interactive_pairing(),
                "port": self.bound_port or self.port,
                "ws_path": "/ws",
                "obs_path": "/obs",
            }
            await self._send_json(writer, 200, payload, origin=origin)
            return

        # 1b. Origin-gated 1-click desktop interactive pairing (CONTRACTS.md Section 5)
        if path in ("/api/pair/request", "/api/pair/poll", "/api/pair/cancel"):
            if method != "POST":
                await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=origin)
                return
            if not origin:
                await self._send_json(writer, 403, {"error": "origin_required"}, origin=origin)
                return
            if path == "/api/pair/request":
                await self._handle_pair_request(writer, origin)
                return
            if path == "/api/pair/poll":
                await self._handle_pair_poll(body_bytes, writer, origin)
                return
            await self._handle_pair_cancel(body_bytes, writer, origin)
            return

        # 2. Authenticated /api/* routes (header bearer token strictly required)
        if path.startswith("/api/"):
            if not self._is_authorized(headers):
                await self._send_json(writer, 401, {"error": "unauthorized"}, origin=origin)
                return

            if path == "/api/state":
                if method != "GET":
                    await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=origin)
                    return
                state = await self._build_state_snapshot()
                await self._send_json(writer, 200, state, origin=origin)
                return

            if path == "/api/transcript":
                if method != "GET":
                    await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=origin)
                    return
                q_text = (query.get("query") or [""])[0]
                sp_filter = (query.get("speaker") or [""])[0]
                try:
                    offset = max(0, int((query.get("offset") or ["0"])[0]))
                    limit = max(1, min(2000, int((query.get("limit") or ["500"])[0])))
                except ValueError:
                    await self._send_json(writer, 400, {"error": "invalid_pagination"}, origin=origin)
                    return
                if q_text.strip() or sp_filter.strip():
                    entries = await asyncio.to_thread(self.adapter.get_transcript_entries)
                    matches = await asyncio.to_thread(
                        search_transcript_entries,
                        entries,
                        query=q_text,
                        speaker_filter=sp_filter,
                    )
                    page = matches[offset : offset + limit]
                    items = [
                        {"index": m.entry_index, "line": m.line, "spans": [list(sp) for sp in m.spans]}
                        for m in page
                    ]
                    total = len(matches)
                    session_total = len(entries)
                elif hasattr(self.adapter, "get_transcript_entries_slice"):
                    page_lines, total = await asyncio.to_thread(
                        self.adapter.get_transcript_entries_slice,
                        offset,
                        limit,
                    )
                    items = [
                        {"index": offset + i, "line": ln, "spans": []}
                        for i, ln in enumerate(page_lines)
                    ]
                    session_total = total
                else:
                    entries = await asyncio.to_thread(self.adapter.get_transcript_entries)
                    page_lines = entries[offset : offset + limit]
                    items = [
                        {"index": offset + i, "line": ln, "spans": []}
                        for i, ln in enumerate(page_lines)
                    ]
                    total = len(entries)
                    session_total = total
                await self._send_json(
                    writer,
                    200,
                    {"total": total, "session_total": session_total, "offset": offset, "limit": limit, "items": items},
                    origin=origin,
                )
                return

            if path == "/api/config":
                if method != "PATCH":
                    await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=origin)
                    return
                try:
                    raw_patch = _loads_strict_json(body_bytes) if body_bytes else {}
                except Exception:
                    await self._send_json(writer, 400, {"error": "invalid_json"}, origin=origin)
                    return
                clean, errs = sanitize_config_patch(raw_patch)
                if errs:
                    await self._send_json(writer, 400, {"error": "invalid_config_patch", "details": errs}, origin=origin)
                    return
                def _apply_and_publish() -> dict[str, Any]:
                    with self._config_patch_lock:
                        upd = self.adapter.patch_config(clean)
                        self.publish("config_updated", {"config": upd})
                        return upd

                updated = await asyncio.to_thread(_apply_and_publish)
                await self._send_json(writer, 200, {"ok": True, "config": updated}, origin=origin)
                return

            if path == "/api/ollama/models":
                if method != "GET":
                    await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=origin)
                    return
                cfg = self.adapter.get_config()
                provider = ((query.get("provider") or [cfg.summary_provider or "ollama"])[0]).strip().lower()
                if provider not in ("ollama", "lmstudio", "openai_compat"):
                    await self._send_json(writer, 400, {"error": "invalid_provider"}, origin=origin)
                    return
                cfg_base_url = (cfg.summary_base_url or "").strip()
                cfg_api_key_env = (cfg.summary_api_key_env or "").strip()
                q_base_url = ((query.get("base_url") or [""])[0]).strip()
                if q_base_url and q_base_url != cfg_base_url:
                    await self._send_json(
                        writer,
                        400,
                        {"error": "summary_base_url cannot be overridden over HTTP; configure it in Desktop Settings"},
                        origin=origin,
                    )
                    return
                q_env = ((query.get("api_key_env") or [""])[0]).strip()
                if q_env and q_env != cfg_api_key_env:
                    await self._send_json(
                        writer,
                        400,
                        {"error": "summary_api_key_env cannot be overridden over HTTP; configure it in Desktop Settings"},
                        origin=origin,
                    )
                    return
                ok_url, base_url = _validate_http_base_url(cfg_base_url)
                if not ok_url:
                    await self._send_json(writer, 400, {"error": base_url}, origin=origin)
                    return
                ok_env, api_key_env = _validate_env_var_name(cfg_api_key_env)
                if not ok_env:
                    await self._send_json(writer, 400, {"error": api_key_env}, origin=origin)
                    return
                vram_mb = await asyncio.to_thread(self.adapter.get_vram_mb)
                rec = suggest_ollama_model(vram_mb)
                try:
                    models = await asyncio.to_thread(
                        list_backend_models,
                        provider,
                        base_url=base_url,
                        api_key_env=api_key_env,
                        timeout=3.0,
                    )
                    await self._send_json(
                        writer,
                        200,
                        {
                            "ok": True,
                            "provider": provider,
                            "models": models,
                            "vram_mb": vram_mb,
                            "recommendation": rec,
                        },
                        origin=origin,
                    )
                except Exception as exc:
                    await self._send_json(
                        writer,
                        200,
                        {
                            "ok": False,
                            "provider": provider,
                            "models": [],
                            "error": str(exc),
                            "vram_mb": vram_mb,
                            "recommendation": rec,
                        },
                        origin=origin,
                    )
                return

            if path == "/api/action":
                if method != "POST":
                    await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=origin)
                    return
                try:
                    req = _loads_strict_json(body_bytes) if body_bytes else {}
                except Exception:
                    await self._send_json(writer, 400, {"error": "invalid_json"}, origin=origin)
                    return
                if not isinstance(req, dict) or not isinstance(req.get("action"), str):
                    await self._send_json(writer, 400, {"error": "missing_action"}, origin=origin)
                    return
                action = req["action"].strip()
                params = req.get("params") if isinstance(req.get("params"), dict) else {}

                if action == "catch_me_up":
                    status, resp = await self._start_recap_job(params)
                    await self._send_json(writer, status, resp, origin=origin)
                    return
                if action == "cancel_recap":
                    cancelled = self._cancel_recap_job()
                    await self._send_json(writer, 200, {"ok": True, "cancelled": cancelled}, origin=origin)
                    return
                if action == "analyze":
                    status, resp = await self._start_analysis_job(params)
                    await self._send_json(writer, status, resp, origin=origin)
                    return
                if action == "cancel_analyze":
                    cancelled = self._cancel_analysis_job()
                    await self._send_json(writer, 200, {"ok": True, "cancelled": cancelled}, origin=origin)
                    return

                try:
                    result = await asyncio.to_thread(self.adapter.run_action, action, params)
                    code = 200 if result.get("ok", True) else int(result.get("status", 400))
                    await self._send_json(writer, code, result, origin=origin)
                except ValueError as exc:
                    await self._send_json(writer, 400, {"ok": False, "error": str(exc)}, origin=origin)
                return

            await self._send_json(writer, 404, {"error": "not_found"}, origin=origin)
            return

        # 3. OBS transparent Browser Source route (#7 hook) & static PWA bundle (#11 hook)
        if method != "GET":
            await self._send_json(writer, 405, {"error": "method_not_allowed"}, origin=origin)
            return

        if path in ("/obs", "/obs/"):
            dist = self.web_dist_dir
            if dist.is_dir():
                root_resolved = dist.resolve()
                obs_candidate = dist / "obs.html"
                if obs_candidate.exists() or obs_candidate.is_symlink():
                    obs_resolved = _resolve_within_dist(obs_candidate, root_resolved)
                    if obs_resolved is None:
                        await self._send_json(writer, 403, {"error": "forbidden_path"}, origin=origin)
                        return
                    if obs_resolved.is_file():
                        await self._send_static_file(writer, obs_resolved, root_resolved, origin=origin, allow_frame=True)
                        return
            await self._send_http(
                writer,
                200,
                _OBS_PLACEHOLDER_HTML.encode("utf-8"),
                content_type="text/html; charset=utf-8",
                origin=origin,
                allow_frame=True,
            )
            return

        await self._serve_static_or_fallback(writer, path, origin=origin)

    async def _serve_static_or_fallback(
        self,
        writer: asyncio.StreamWriter,
        req_path: str,
        *,
        origin: str = "",
    ) -> None:
        decoded_path = unquote(req_path)
        if "\x00" in decoded_path or "\\" in decoded_path:
            await self._send_json(writer, 403, {"error": "forbidden_path"}, origin=origin)
            return
        dist = self.web_dist_dir
        if not dist.is_dir():
            if decoded_path in ("/", "/index.html"):
                await self._send_http(
                    writer,
                    200,
                    _LOCAL_FALLBACK_HTML.encode("utf-8"),
                    content_type="text/html; charset=utf-8",
                    origin=origin,
                )
            else:
                await self._send_json(writer, 404, {"error": "not_found"}, origin=origin)
            return

        rel = decoded_path.lstrip("/") or "index.html"
        root_resolved = dist.resolve()
        candidate = _resolve_within_dist(dist / rel, root_resolved)
        if candidate is None:
            await self._send_json(writer, 403, {"error": "forbidden_path"}, origin=origin)
            return
        if candidate.is_dir():
            dir_idx = candidate / "index.html"
            if dir_idx.exists() or dir_idx.is_symlink():
                dir_resolved = _resolve_within_dist(dir_idx, root_resolved)
                if dir_resolved is None:
                    await self._send_json(writer, 403, {"error": "forbidden_path"}, origin=origin)
                    return
                candidate = dir_resolved
            else:
                candidate = dir_idx
        if not candidate.is_file():
            # SPA client-side route fallback to index.html if no file extension
            spa_idx = root_resolved / "index.html"
            if "." not in Path(rel).name and (spa_idx.exists() or spa_idx.is_symlink()):
                spa_resolved = _resolve_within_dist(spa_idx, root_resolved)
                if spa_resolved is None:
                    await self._send_json(writer, 403, {"error": "forbidden_path"}, origin=origin)
                    return
                if spa_resolved.is_file():
                    candidate = spa_resolved
                else:
                    await self._send_http(
                        writer,
                        404,
                        b"Not Found\n",
                        content_type="text/plain; charset=utf-8",
                        origin=origin,
                    )
                    return
            else:
                # Return text/plain (never application/json) for missing static assets so
                # stale hashed CSS/JS links do not trigger strict MIME-type console errors.
                await self._send_http(
                    writer,
                    404,
                    b"Not Found\n",
                    content_type="text/plain; charset=utf-8",
                    origin=origin,
                )
                return
        await self._send_static_file(writer, candidate, root_resolved, origin=origin)

    async def _send_static_file(
        self,
        writer: asyncio.StreamWriter,
        file_path: Path,
        root_resolved: Path,
        *,
        origin: str = "",
        allow_frame: bool = False,
    ) -> None:
        safe_path = _resolve_within_dist(file_path, root_resolved)
        if safe_path is None:
            await self._send_json(writer, 403, {"error": "forbidden_path"}, origin=origin)
            return
        ctype, _ = mimetypes.guess_type(str(safe_path))
        if safe_path.suffix.lower() == ".webmanifest":
            ctype = "application/manifest+json; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"
        elif ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype = f"{ctype}; charset=utf-8"
        extra_headers: dict[str, str] = {}
        try:
            rel_posix = safe_path.relative_to(root_resolved).as_posix()
        except ValueError:
            rel_posix = safe_path.name
        if rel_posix in ("sw.js", "index.html", "obs.html", "manifest.webmanifest"):
            extra_headers["Cache-Control"] = "no-cache"
        elif rel_posix.startswith("assets/"):
            extra_headers["Cache-Control"] = "public, max-age=31536000, immutable"
        data = await asyncio.to_thread(safe_path.read_bytes)
        await self._send_http(
            writer,
            200,
            data,
            content_type=ctype,
            origin=origin,
            allow_frame=allow_frame,
            extra_headers=extra_headers or None,
        )

    async def _handle_pair_request(
        self,
        writer: asyncio.StreamWriter,
        origin: str,
    ) -> None:
        req_fn = getattr(self.adapter, "request_pairing", None)
        if not callable(req_fn):
            await self._send_json(writer, 501, {"error": "interactive_pairing_unavailable"}, origin=origin)
            return

        now = time.monotonic()
        expired_id = ""
        conflict_rem: int | None = None
        cooldown_retry: int | None = None
        sess: _PairSession | None = None
        with self._pair_lock:
            existing = self._pair_session
            if existing is not None:
                if now >= existing.expires_at:
                    expired_id = existing.request_id
                    existing.status = "expired"
                    self._pair_session = None
                elif existing.status in ("pending", "approved"):
                    conflict_rem = max(1, int(math.ceil(existing.expires_at - now)))

            if conflict_rem is None:
                if now < self._pair_deny_cooldown_until:
                    cooldown_retry = max(1, int(math.ceil(self._pair_deny_cooldown_until - now)))
                else:
                    sess = _PairSession(
                        secrets.token_urlsafe(16),
                        secrets.token_urlsafe(16),
                        origin,
                        self._pair_ttl_s,
                    )
                    self._pair_session = sess

        if conflict_rem is not None:
            await self._send_json(
                writer,
                409,
                {"error": "pairing_in_progress", "expires_in": conflict_rem},
                origin=origin,
            )
            return

        if cooldown_retry is not None:
            await self._send_json(
                writer,
                429,
                {"error": "pairing_cooldown", "retry_after": cooldown_retry},
                origin=origin,
            )
            return

        assert sess is not None

        if expired_id:
            cancel_fn = getattr(self.adapter, "cancel_pairing", None)
            if callable(cancel_fn):
                try:
                    await asyncio.to_thread(cancel_fn, expired_id)
                except Exception:
                    pass

        ttl_int = max(1, int(math.ceil(self._pair_ttl_s)))
        try:
            opened = bool(
                await asyncio.to_thread(
                    req_fn,
                    sess.request_id,
                    origin,
                    ttl_int,
                    self.resolve_pairing,
                )
            )
        except Exception:
            opened = False

        if not opened:
            with self._pair_lock:
                if self._pair_session is sess:
                    self._pair_session = None
            cancel_fn = getattr(self.adapter, "cancel_pairing", None)
            if callable(cancel_fn):
                try:
                    await asyncio.to_thread(cancel_fn, sess.request_id)
                except Exception:
                    pass
            await self._send_json(writer, 503, {"error": "pairing_prompt_unavailable"}, origin=origin)
            return

        await self._send_json(
            writer,
            202,
            {
                "ok": True,
                "request_id": sess.request_id,
                "poll_secret": sess.poll_secret,
                "expires_in": ttl_int,
            },
            origin=origin,
        )

    async def _handle_pair_poll(
        self,
        body_bytes: bytes,
        writer: asyncio.StreamWriter,
        origin: str,
    ) -> None:
        try:
            req = _loads_strict_json(body_bytes) if body_bytes else {}
        except Exception:
            await self._send_json(writer, 400, {"error": "invalid_json"}, origin=origin)
            return
        if not isinstance(req, dict):
            await self._send_json(writer, 400, {"error": "invalid_payload"}, origin=origin)
            return
        req_id = req.get("request_id")
        poll_secret = req.get("poll_secret")
        if (
            not isinstance(req_id, str)
            or not req_id
            or not req_id.isascii()
            or not isinstance(poll_secret, str)
            or not poll_secret
            or not poll_secret.isascii()
        ):
            await self._send_json(writer, 400, {"error": "missing_pair_credentials"}, origin=origin)
            return

        req_id_b = req_id.encode("utf-8")
        secret_b = poll_secret.encode("utf-8")
        now = time.monotonic()
        expired_id = ""
        resp_status = 200
        resp_body: dict[str, Any] = {}

        with self._pair_lock:
            sess = self._pair_session
            if sess is None or not hmac.compare_digest(sess.request_id.encode("utf-8"), req_id_b):
                resp_status = 404
                resp_body = {"error": "pair_request_not_found"}
            elif origin.lower() != sess.origin.lower() or not hmac.compare_digest(
                sess.poll_secret.encode("utf-8"), secret_b
            ):
                resp_status = 403
                resp_body = {"error": "invalid_pair_secret"}
            elif now >= sess.expires_at:
                expired_id = sess.request_id
                sess.status = "expired"
                self._pair_session = None
                resp_body = {"status": "expired"}
            elif sess.status == "pending":
                rem = max(1, int(math.ceil(sess.expires_at - now)))
                resp_body = {"status": "pending", "expires_in": rem}
            elif sess.status == "approved":
                # Single-use delivery: destroy session immediately so replay returns 404
                self._pair_session = None
                resp_body = {"status": "approved", "token": self.token}
            elif sess.status == "denied":
                self._pair_session = None
                resp_body = {"status": "denied"}
            else:
                st_val = sess.status
                self._pair_session = None
                resp_body = {"status": st_val}

        if expired_id:
            cancel_fn = getattr(self.adapter, "cancel_pairing", None)
            if callable(cancel_fn):
                try:
                    await asyncio.to_thread(cancel_fn, expired_id)
                except Exception:
                    pass

        await self._send_json(writer, resp_status, resp_body, origin=origin)

    async def _handle_pair_cancel(
        self,
        body_bytes: bytes,
        writer: asyncio.StreamWriter,
        origin: str,
    ) -> None:
        try:
            req = _loads_strict_json(body_bytes) if body_bytes else {}
        except Exception:
            await self._send_json(writer, 400, {"error": "invalid_json"}, origin=origin)
            return
        if not isinstance(req, dict):
            await self._send_json(writer, 400, {"error": "invalid_payload"}, origin=origin)
            return
        req_id = req.get("request_id")
        poll_secret = req.get("poll_secret")
        if (
            not isinstance(req_id, str)
            or not req_id
            or not req_id.isascii()
            or not isinstance(poll_secret, str)
            or not poll_secret
            or not poll_secret.isascii()
        ):
            await self._send_json(writer, 400, {"error": "missing_pair_credentials"}, origin=origin)
            return

        req_id_b = req_id.encode("utf-8")
        secret_b = poll_secret.encode("utf-8")
        cancelled = False
        forbidden = False
        with self._pair_lock:
            sess = self._pair_session
            if sess is not None and hmac.compare_digest(sess.request_id.encode("utf-8"), req_id_b):
                if origin.lower() != sess.origin.lower() or not hmac.compare_digest(
                    sess.poll_secret.encode("utf-8"), secret_b
                ):
                    forbidden = True
                else:
                    sess.status = "cancelled"
                    self._pair_session = None
                    self._pair_deny_cooldown_until = max(
                        self._pair_deny_cooldown_until,
                        time.monotonic() + self._pair_deny_cooldown_s,
                    )
                    cancelled = True

        if forbidden:
            await self._send_json(writer, 403, {"error": "invalid_pair_secret"}, origin=origin)
            return

        if cancelled:
            cancel_fn = getattr(self.adapter, "cancel_pairing", None)
            if callable(cancel_fn):
                try:
                    await asyncio.to_thread(cancel_fn, req_id)
                except Exception:
                    pass

        await self._send_json(writer, 200, {"ok": True, "cancelled": cancelled}, origin=origin)

    async def _start_analysis_job(self, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cfg = self.adapter.get_config()
        entries = await asyncio.to_thread(self.adapter.get_transcript_entries)
        turns = parse_transcript_lines(entries)
        if not turns:
            return 400, {"ok": False, "error": "no_transcript_lines"}

        provider = str(params.get("provider") or cfg.summary_provider or "ollama").strip().lower()
        if provider not in ("ollama", "lmstudio", "openai_compat"):
            return 400, {"ok": False, "error": "invalid_provider"}
        model = str(params.get("model") or cfg.summary_model or "qwen3.5:9b").strip()
        cfg_base_url = (cfg.summary_base_url or "").strip()
        cfg_api_key_env = (cfg.summary_api_key_env or "").strip()
        req_base_url = str(params.get("base_url") or "").strip() if params.get("base_url") is not None else ""
        if req_base_url and req_base_url != cfg_base_url:
            return 400, {"ok": False, "error": "summary_base_url cannot be overridden over HTTP; configure it in Desktop Settings"}
        req_env = str(params.get("api_key_env") or "").strip() if params.get("api_key_env") is not None else ""
        if req_env and req_env != cfg_api_key_env:
            return 400, {"ok": False, "error": "summary_api_key_env cannot be overridden over HTTP; configure it in Desktop Settings"}
        ok_url, base_url = _validate_http_base_url(cfg_base_url)
        if not ok_url:
            return 400, {"ok": False, "error": base_url}
        ok_env, api_key_env = _validate_env_var_name(cfg_api_key_env)
        if not ok_env:
            return 400, {"ok": False, "error": api_key_env}
        fast_no_think = bool(
            params["fast_no_think"] if params.get("fast_no_think") is not None else cfg.summary_fast_no_think
        )
        raw_modules = params["modules"] if params.get("modules") is not None else cfg.summary_modules
        modules = normalize_summary_modules(raw_modules)
        unload_asr = bool(
            params["unload_asr_gpu"] if params.get("unload_asr_gpu") is not None else cfg.summary_unload_asr_gpu
        )
        start_idx = params.get("start_index")
        end_idx = params.get("end_index")
        speaker_focus = str(params.get("speaker_focus") or "").strip()
        isolate_speaker = bool(params.get("isolate_speaker", False))
        custom_prompt = str(params.get("custom_prompt") or "").strip()

        opts = AnalysisOptions(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            fast_no_think=fast_no_think,
            modules=modules,
            start_index=start_idx if isinstance(start_idx, int) and not isinstance(start_idx, bool) else None,
            end_index=end_idx if isinstance(end_idx, int) and not isinstance(end_idx, bool) else None,
            speaker_focus=speaker_focus,
            isolate_speaker=isolate_speaker,
            custom_prompt=custom_prompt,
        )
        try:
            _filtered, llm_mods, has_custom, _want_stats = validate_analysis_options(turns, opts)
        except Exception as exc:
            return 400, {"ok": False, "error": str(exc)}

        with self._analysis_lock:
            if self._analysis_active or (self._analysis_thread is not None and self._analysis_thread.is_alive()):
                return 409, {"ok": False, "error": "analysis_already_running"}
            self._analysis_active = True
            self._analysis_job_id += 1
            job_id = self._analysis_job_id
            cancel_evt = threading.Event()
            self._analysis_cancel = cancel_evt

        needs_llm = bool(llm_mods or has_custom)
        if needs_llm and unload_asr and provider in ("ollama", "lmstudio"):
            try:
                self.publish("analyzer_status", {"job_id": job_id, "message": "Unloading ASR GPU models..."})
                await asyncio.to_thread(self.adapter.unload_gpu_models)
                # Re-snapshot transcript after stop/unload so trailing flushed words are included
                post_entries = await asyncio.to_thread(self.adapter.get_transcript_entries)
                post_turns = parse_transcript_lines(post_entries)
                if post_turns:
                    turns = post_turns
            except Exception as exc:
                with self._analysis_lock:
                    self._analysis_active = False
                    self._analysis_cancel = None
                self.publish("analyzer_error", {"job_id": job_id, "error": str(exc), "cancelled": False})
                return 500, {"ok": False, "error": "unload_gpu_failed"}

        if cancel_evt.is_set() or not self.running:
            with self._analysis_lock:
                self._analysis_active = False
                self._analysis_cancel = None
            self.publish("analyzer_error", {"job_id": job_id, "error": "cancelled", "cancelled": True})
            return 200, {"ok": False, "job_id": job_id, "cancelled": True}

        def _worker() -> None:
            try:
                self.publish("analyzer_status", {"job_id": job_id, "message": "Running analysis..."})
                md = run_analysis(
                    turns,
                    opts,
                    source_label="Active Session",
                    cancel_evt=cancel_evt,
                    on_status=lambda msg: self.publish("analyzer_status", {"job_id": job_id, "message": msg}),
                    on_token=lambda tok: self.publish("analyzer_chunk", {"job_id": job_id, "token": tok}),
                )
                self.publish("analyzer_done", {"job_id": job_id, "markdown": md})
            except InterruptedError:
                self.publish("analyzer_error", {"job_id": job_id, "error": "cancelled", "cancelled": True})
            except Exception as exc:
                self.publish("analyzer_error", {"job_id": job_id, "error": str(exc), "cancelled": False})
            finally:
                with self._analysis_lock:
                    self._analysis_active = False
                    if self._analysis_cancel is cancel_evt:
                        self._analysis_cancel = None

        th = threading.Thread(target=_worker, daemon=True, name=f"rhythm-bridge-analyze-{job_id}")
        with self._analysis_lock:
            self._analysis_thread = th
        th.start()
        return 202, {"ok": True, "job_id": job_id, "status": "started"}

    def _cancel_analysis_job(self) -> bool:
        with self._analysis_lock:
            if self._analysis_cancel is not None and (
                self._analysis_active or (self._analysis_thread is not None and self._analysis_thread.is_alive())
            ):
                self._analysis_cancel.set()
                return True
        return False

    async def _start_recap_job(self, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cfg = self.adapter.get_config()
        raw_min = params.get("window_min")
        if raw_min is None:
            window_min = max(1, min(30, int(getattr(cfg, "recap_window_min", 5))))
        elif isinstance(raw_min, bool):
            return 400, {"ok": False, "error": "invalid_window_min"}
        else:
            try:
                window_min = max(1, min(30, int(raw_min)))
            except (TypeError, ValueError):
                return 400, {"ok": False, "error": "invalid_window_min"}

        raw_provider = params.get("provider")
        provider = (str(raw_provider) if raw_provider is not None else cfg.summary_provider).strip().lower()
        if provider not in ("ollama", "lmstudio", "openai_compat"):
            return 400, {"ok": False, "error": "invalid_provider"}
        raw_model = params.get("model")
        model = (str(raw_model) if raw_model is not None else cfg.summary_model).strip()
        cfg_base_url = (cfg.summary_base_url or "").strip()
        cfg_api_key_env = (cfg.summary_api_key_env or "").strip()
        req_base_url = str(params.get("base_url") or "").strip() if params.get("base_url") is not None else ""
        if req_base_url and req_base_url != cfg_base_url:
            return 400, {"ok": False, "error": "summary_base_url cannot be overridden over HTTP; configure it in Desktop Settings"}
        req_env = str(params.get("api_key_env") or "").strip() if params.get("api_key_env") is not None else ""
        if req_env and req_env != cfg_api_key_env:
            return 400, {"ok": False, "error": "summary_api_key_env cannot be overridden over HTTP; configure it in Desktop Settings"}
        ok_url, base_url = _validate_http_base_url(cfg_base_url)
        if not ok_url:
            return 400, {"ok": False, "error": base_url}
        ok_env, api_key_env = _validate_env_var_name(cfg_api_key_env)
        if not ok_env:
            return 400, {"ok": False, "error": api_key_env}
        raw_fast = params.get("fast_no_think")
        fast_no_think = bool(cfg.summary_fast_no_think if raw_fast is None else raw_fast)

        recent_fn = getattr(self.adapter, "get_recent_transcript_entries", None)
        if callable(recent_fn):
            lines = await asyncio.to_thread(recent_fn, window_min * 60.0)
        else:
            lines = await asyncio.to_thread(self.adapter.get_transcript_entries)

        opts = AnalysisOptions(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            fast_no_think=fast_no_think,
        )
        try:
            turns, first_ts, last_ts, _wc = validate_catch_me_up_lines(lines, opts, window_min=window_min)
        except Exception as exc:
            return 400, {"ok": False, "error": str(exc)}

        # Cancel any running desktop Catch Me Up job so concurrent recaps never race on recapMarkdown
        cancel_fn = getattr(self.adapter, "cancel_recap", None)
        if callable(cancel_fn):
            try:
                await asyncio.to_thread(cancel_fn)
            except Exception:
                pass

        with self._recap_lock:
            if self._recap_active or (self._recap_thread is not None and self._recap_thread.is_alive()):
                return 409, {"ok": False, "error": "recap_already_running"}
            self._recap_active = True
            self._recap_job_id += 1
            job_id = self._recap_job_id
            cancel_evt = threading.Event()
            self._recap_cancel = cancel_evt

        span = f"{first_ts} - {last_ts}"
        turn_count = len(turns)

        def _worker() -> None:
            try:
                self.publish(
                    "recap_status",
                    {
                        "job_id": job_id,
                        "window_min": window_min,
                        "turn_count": turn_count,
                        "span": span,
                        "message": f"Recapping last {window_min} min ({turn_count} turns)...",
                    },
                )
                cfg_recap = self.adapter.get_config()
                vram_recap = self.adapter.get_vram_mb()
                live_llm_active = bool(
                    getattr(cfg_recap, "pass3_refiner_enabled", False)
                    or getattr(cfg_recap, "dual_subtitles_enabled", False)
                )
                heavy_canary_recap = (
                    cfg_recap.provider == "cuda"
                    and cfg_recap.refiner_enabled
                    and cfg_recap.refiner_model == "canary-1b"
                )
                same_live_model = (
                    (opts.provider or "").strip().lower()
                    == (getattr(cfg_recap, "summary_provider", "ollama") or "ollama").strip().lower()
                    and (opts.model or "").strip()
                    == (getattr(cfg_recap, "summary_model", "") or "").strip()
                )
                if live_llm_active and same_live_model and not heavy_canary_recap and not (0 < vram_recap < 11500):
                    win_s_recap = max(30, min(60, int(getattr(cfg_recap, "pass3_window_s", 45) or 45)))
                    recap_ka: int | str = (
                        f"{max(120, win_s_recap * 2 + 30)}s"
                        if getattr(cfg_recap, "pass3_refiner_enabled", False)
                        else "45s"
                    )
                    recap_pref_ctx = 8192 if getattr(cfg_recap, "pass3_refiner_enabled", False) else 0
                else:
                    recap_ka = 0
                    recap_pref_ctx = 0
                md = run_catch_me_up(
                    lines,
                    opts,
                    window_min=window_min,
                    keep_alive=recap_ka,
                    preferred_num_ctx=recap_pref_ctx,
                    cancel_evt=cancel_evt,
                    on_status=lambda msg: self.publish(
                        "recap_status",
                        {
                            "job_id": job_id,
                            "window_min": window_min,
                            "turn_count": turn_count,
                            "span": span,
                            "message": msg,
                        },
                    ),
                    on_token=lambda tok: self.publish(
                        "recap_chunk",
                        {"job_id": job_id, "token": tok},
                    ),
                )
                self.publish(
                    "recap_done",
                    {
                        "job_id": job_id,
                        "window_min": window_min,
                        "turn_count": turn_count,
                        "span": span,
                        "markdown": md,
                    },
                )
            except InterruptedError:
                self.publish("recap_error", {"job_id": job_id, "error": "cancelled", "cancelled": True})
            except Exception as exc:
                self.publish("recap_error", {"job_id": job_id, "error": str(exc), "cancelled": False})
            finally:
                with self._recap_lock:
                    self._recap_active = False
                    if self._recap_cancel is cancel_evt:
                        self._recap_cancel = None

        th = threading.Thread(target=_worker, daemon=True, name=f"rhythm-bridge-recap-{job_id}")
        with self._recap_lock:
            self._recap_thread = th
        th.start()
        return 202, {
            "ok": True,
            "job_id": job_id,
            "status": "started",
            "window_min": window_min,
            "turn_count": turn_count,
            "span": span,
        }

    def _cancel_recap_job(self) -> bool:
        cancelled = False
        with self._recap_lock:
            if self._recap_cancel is not None and (
                self._recap_active or (self._recap_thread is not None and self._recap_thread.is_alive())
            ):
                self._recap_cancel.set()
                cancelled = True
        cancel_fn = getattr(self.adapter, "cancel_recap", None)
        if callable(cancel_fn):
            try:
                if cancel_fn():
                    cancelled = True
            except Exception:
                pass
        return cancelled

    @staticmethod
    def _try_enqueue_ws(client: _WSClient, frame: bytes) -> bool:
        try:
            client.queue.put_nowait(frame)
            return True
        except asyncio.QueueFull:
            return False

    async def _handle_websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        ws_key: str,
        origin: str,
    ) -> None:
        cid: int | None = None
        client: _WSClient | None = None
        wtask: asyncio.Task[None] | None = None
        close_payload: bytes | None = None
        try:
            accept = _ws_accept_key(ws_key)
            hs_lines = [
                "HTTP/1.1 101 Switching Protocols",
                "Upgrade: websocket",
                "Connection: Upgrade",
                f"Sec-WebSocket-Accept: {accept}",
            ]
            if origin:
                hs_lines.append(f"Access-Control-Allow-Origin: {origin}")
                hs_lines.append("Vary: Origin")
                hs_lines.append("Access-Control-Allow-Private-Network: true")
            writer.write(("\r\n".join(hs_lines) + "\r\n\r\n").encode("latin-1"))
            await writer.drain()

            cid = self._next_client_id
            self._next_client_id += 1
            client = _WSClient(cid, writer)

            # Enqueue initial hello snapshot BEFORE registering client so hello is guaranteed first
            try:
                snap = await self._build_state_snapshot()
                caps = await asyncio.to_thread(self.adapter.get_caption_snapshot)
                hello = {
                    "type": "hello",
                    "seq": self._event_seq,
                    "ts": round(time.time(), 3),
                    "data": {
                        "api_version": API_VERSION,
                        "engine_version": ENGINE_VERSION,
                        "state": snap,
                        "captions": caps,
                    },
                }
                hello_bytes = json.dumps(hello, separators=(",", ":"), allow_nan=False).encode("utf-8")
                client.queue.put_nowait(_ws_encode_frame(0x1, hello_bytes))
            except Exception as exc:
                logger.warning("WS hello snapshot failed; closing client %d with 1011: %s", cid, exc)
                try:
                    writer.write(_ws_encode_frame(0x8, struct.pack("!H", 1011)))
                    await writer.drain()
                except Exception:
                    pass
                return

            self._clients[cid] = client
            self._ws_clients_count = len(self._clients)

            async def _writer_task() -> None:
                try:
                    while True:
                        frame = await client.queue.get()
                        if frame is None:
                            break
                        writer.write(frame)
                        await writer.drain()
                except (ConnectionError, OSError, asyncio.CancelledError):
                    try:
                        writer.close()
                    except Exception:
                        pass

            wtask = asyncio.create_task(_writer_task())
            frag_state = _WSFragState()
            while True:
                res = await _ws_read_frame(reader, frag_state)
                if res is None:
                    break
                opcode, payload = res
                if opcode == 0x8:  # CLOSE
                    close_payload = payload[:2]
                    break
                if opcode == 0x9:  # PING
                    if not self._try_enqueue_ws(client, _ws_encode_frame(0xA, payload)):
                        close_payload = struct.pack("!H", 1008)
                        break
                elif opcode == 0x1:  # TEXT
                    try:
                        msg = _loads_strict_json(payload)
                    except Exception:
                        continue
                    if isinstance(msg, dict) and msg.get("type") == "ping":
                        pong = json.dumps(
                            {"type": "pong", "ts": round(time.time(), 3)},
                            separators=(",", ":"),
                            allow_nan=False,
                        ).encode("utf-8")
                        if not self._try_enqueue_ws(client, _ws_encode_frame(0x1, pong)):
                            close_payload = struct.pack("!H", 1008)
                            break
        except (ValueError, OverflowError) as exc:
            code = 1009 if isinstance(exc, OverflowError) else 1002
            close_payload = struct.pack("!H", code)
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            if cid is not None:
                self._clients.pop(cid, None)
                self._ws_clients_count = len(self._clients)
            if client is not None and wtask is not None:
                needed = 2 if close_payload is not None else 1
                while client.queue.qsize() > max(0, client.queue.maxsize - needed):
                    try:
                        client.queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                if close_payload is not None:
                    try:
                        client.queue.put_nowait(_ws_encode_frame(0x8, close_payload))
                    except asyncio.QueueFull:
                        pass
                try:
                    client.queue.put_nowait(None)
                except asyncio.QueueFull:
                    wtask.cancel()
                try:
                    await asyncio.wait_for(wtask, timeout=0.5)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    wtask.cancel()
