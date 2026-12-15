"""Spoken replies for Discord voice messages and WebUI voice turns.

Inbound speech still uses the shared transcription service; this module
decides when a finished answer should be spoken and writes the audio file.

The TTS backend is selected with ``voice.provider``: ``grok`` (xAI Grok Voice,
the default) or ``kokoro`` (an OpenAI-compatible ``/v1/audio/speech`` endpoint,
such as a local speaches server, configured under ``providers.kokoro``).
"""

from __future__ import annotations

import io
import re
import uuid
import wave
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from nanobot.audio.transcription import (
    transcription_provider_api_base,
    transcription_provider_api_key,
)
from nanobot.config.paths import get_media_dir
from nanobot.config.schema import Config
from nanobot.providers.speech import GrokTextToSpeech, KokoroTextToSpeech

VOICE_REPLY_META = "grok_voice_reply"
_KOKORO_DEFAULT_API_BASE = "http://localhost:8000/v1"
_KOKORO_DEFAULT_MODEL = "speaches-ai/Kokoro-82M-v1.0-ONNX"
_KOKORO_DEFAULT_VOICE = "af_heart"
# Kokoro (kokoro_onnx) truncates a request at MAX_PHONEME_LENGTH=510 phonemes
# and then dies on an off-by-one (voice[len(tokens)] with len(tokens)==510).
# Measured ~1.1-1.5 phonemes/char, so ~250 chars stays safely under the ceiling
# instead of the old 500, which overflowed on dense text and went out silent.
_TTS_CHUNK_CHARS = 250
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_LANGUAGE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z]{2})?$|^auto$")
# English sentences end with .!? followed by whitespace; CJK sentences end with
# 。！？； and carry no trailing whitespace, so the CJK arm uses \s* (zero-width
# ok). English "." still requires trailing whitespace so decimals like 3.14
# are not split.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|(?<=[。！？；;])\s*")
# Kokoro derives the espeak-ng language from the voice id. English voices
# cannot phonemize Hanzi: speaches' VOCAB filter drops the unrenderable
# glyphs and the chunk comes back as a silent 44-byte WAV. Route Hanzi text
# to a Mandarin voice and kana to Japanese; Latin/other text keeps the
# configured voice. Hangul has no Kokoro voice, so Korean stays on default.
_ZH_VOICE = "zf_xiaoxiao"  # female Mandarin, matches the assistant persona
_JA_VOICE = "jf_alpha"  # female Japanese
_KANA_RE = re.compile(r"[\u3040-\u30ff]")  # hiragana + katakana
_HANS_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")  # CJK ideographs


@dataclass(frozen=True)
class EffectiveVoiceConfig:
    enabled: bool
    speak_replies: bool
    voice_id: str
    language: str
    api_key: str
    api_base: str
    max_chars: int
    provider: str = "grok"
    model: str | None = None

    @property
    def configured(self) -> bool:
        if self.provider == "kokoro":
            # Local Kokoro servers typically do not require a key.
            return bool(self.api_base)
        return bool(self.api_key)


def voice_reply_requested(metadata: Mapping[str, Any] | None) -> bool:
    """True when this turn started as speech and should be answered in speech."""
    return bool(metadata and metadata.get(VOICE_REPLY_META) is True)


def prepare_speech_text(text: str, max_chars: int) -> str:
    """Turn an assistant reply into text that is reasonable to read aloud."""
    cleaned = _CODE_FENCE.sub(" ", text or "")
    cleaned = _MARKDOWN_LINK.sub(r"\1", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        clipped = cleaned[:max_chars]
        pivot = max(clipped.rfind(". "), clipped.rfind("! "), clipped.rfind("? "))
        if pivot > max_chars // 2:
            clipped = clipped[: pivot + 1]
        cleaned = clipped.strip()
    return cleaned


def split_speech_text(text: str, chunk_chars: int | None = None) -> list[str]:
    """Split prepared speech text into sentence-friendly chunks for TTS.

    ``chunk_chars`` defaults to the current ``_TTS_CHUNK_CHARS`` value, resolved
    at call time so tests (and runtime tuning) can monkeypatch the module global.
    """
    if chunk_chars is None:
        chunk_chars = _TTS_CHUNK_CHARS
    normalized = re.sub(r"\s+", " ", (text or "")).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_chars:
        return [normalized]

    chunks: list[str] = []
    current = ""
    for part in _SENTENCE_BOUNDARY.split(normalized):
        sentence = part.strip()
        if not sentence:
            continue
        if len(sentence) > chunk_chars:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(sentence), chunk_chars):
                piece = sentence[start:start + chunk_chars].strip()
                if piece:
                    chunks.append(piece)
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = sentence
    if current:
        chunks.append(current)
    return chunks


def _combine_audio_parts(parts: list[bytes], suffix: str) -> bytes:
    """Combine chunked TTS audio into one playable file."""
    if not parts:
        return b""
    if len(parts) == 1:
        return parts[0]
    if suffix.lower() == ".wav" and all(part.startswith(b"RIFF") for part in parts):
        try:
            return _concat_wav(parts)
        except Exception:
            logger.warning("WAV chunk merge failed; falling back to byte concatenation")
    # MP3/OGG frames are generally stream-concatenable; this avoids extra deps.
    return b"".join(parts)


def _concat_wav(parts: list[bytes]) -> bytes:
    with wave.open(io.BytesIO(parts[0]), "rb") as first:
        params = first.getparams()
        frames = [first.readframes(first.getnframes())]
        for part in parts[1:]:
            with wave.open(io.BytesIO(part), "rb") as chunk:
                if chunk.getparams() != params:
                    raise ValueError("WAV chunk parameters do not match")
                frames.append(chunk.readframes(chunk.getnframes()))
    out = io.BytesIO()
    with wave.open(out, "wb") as merged:
        merged.setparams(params)
        for frame in frames:
            merged.writeframes(frame)
    return out.getvalue()


def _tts_language(voice_language: str | None, transcription_language: str | None) -> str:
    for candidate in (voice_language, transcription_language):
        if isinstance(candidate, str) and _LANGUAGE.fullmatch(candidate.strip()):
            value = candidate.strip()
            return "auto" if value.lower() == "auto" else value
    return "auto"


def kokoro_voice_for_text(text: str, configured_voice: str) -> str:
    """Pick the Kokoro voice whose language matches the script of ``text``.

    Hanzi routes to Mandarin, kana to Japanese; Latin/other text keeps
    ``configured_voice``. An explicitly configured voice (anything other
    than the Kokoro default) always wins, so operators keep full control.
    """
    if configured_voice != _KOKORO_DEFAULT_VOICE:
        return configured_voice
    if _KANA_RE.search(text):
        return _JA_VOICE
    if _HANS_RE.search(text):
        return _ZH_VOICE
    return configured_voice


def resolve_voice_config(config: Config) -> EffectiveVoiceConfig:
    """Resolve spoken-reply settings and credentials for the configured provider."""
    voice = config.voice
    provider = (getattr(voice, "provider", None) or "grok").strip().lower()
    transcription_language = getattr(config.transcription, "language", None)
    if provider == "kokoro":
        api_base = (
            transcription_provider_api_base(config, "kokoro")
            or _KOKORO_DEFAULT_API_BASE
        )
        api_key = transcription_provider_api_key(config, "kokoro")
        voice_id = (voice.voice_id or "").strip()
        # Grok's default voice id is not a Kokoro voice; swap in a Kokoro default.
        if not voice_id or voice_id == "eve":
            voice_id = _KOKORO_DEFAULT_VOICE
        return EffectiveVoiceConfig(
            enabled=bool(voice.enabled),
            speak_replies=bool(voice.speak_replies),
            voice_id=voice_id,
            language=_tts_language(voice.language, transcription_language),
            api_key=api_key,
            api_base=api_base,
            max_chars=int(voice.max_chars),
            provider="kokoro",
            model=(getattr(voice, "model", None) or None) or _KOKORO_DEFAULT_MODEL,
        )
    return EffectiveVoiceConfig(
        enabled=bool(voice.enabled),
        speak_replies=bool(voice.speak_replies),
        voice_id=(voice.voice_id or "eve").strip() or "eve",
        language=_tts_language(voice.language, transcription_language),
        api_key=transcription_provider_api_key(config, "grok"),
        api_base=transcription_provider_api_base(config, "grok"),
        max_chars=int(voice.max_chars),
        provider="grok",
        model=None,
    )


async def synthesize_voice_reply(
    text: str,
    metadata: Mapping[str, Any] | None,
    *,
    on_chunk: Any = None,
) -> Path | None:
    """Write a spoken reply, or return None when this turn should stay text.

    When ``on_chunk`` is provided, it is awaited with each synthesized chunk path
    as soon as that chunk is ready, allowing callers to stream playback.
    """
    if not voice_reply_requested(metadata):
        return None
    try:
        from nanobot.config.loader import load_config

        resolved = resolve_voice_config(load_config())
    except Exception:
        logger.exception("voice config could not be loaded")
        return None
    if not resolved.enabled or not resolved.speak_replies or not resolved.configured:
        return None
    spoken = prepare_speech_text(text, resolved.max_chars)
    if not spoken:
        return None
    chunks = split_speech_text(spoken)
    if not chunks:
        return None
    voice_id = resolved.voice_id
    if resolved.provider == "kokoro":
        # Script-based routing keeps CJK replies audible; an explicitly
        # configured voice is respected as-is (inside the helper).
        voice_id = kokoro_voice_for_text(spoken, voice_id)
        synth = KokoroTextToSpeech(
            api_key=resolved.api_key or None,
            api_base=resolved.api_base or None,
            model=resolved.model,
            voice_id=voice_id,
        )
    else:
        synth = GrokTextToSpeech(
            api_key=resolved.api_key,
            api_base=resolved.api_base or None,
            voice_id=voice_id,
            language=resolved.language,
        )

    audio_parts: list[bytes] = []
    suffix = ".mp3"
    for idx, chunk in enumerate(chunks):
        audio, chunk_suffix = await synth.synthesize(chunk)
        if not audio:
            logger.warning(
                "{} voice synthesis returned no audio for chunk {}/{}",
                resolved.provider,
                idx + 1,
                len(chunks),
            )
            return None
        if idx == 0:
            suffix = chunk_suffix or ".mp3"
        audio_parts.append(audio)
        if on_chunk is not None:
            chunk_path = get_media_dir("voice") / f"voice-{uuid.uuid4().hex}.chunk{idx}{suffix}"
            try:
                chunk_path.write_bytes(audio)
            except OSError:
                logger.exception("Failed to store {} voice chunk {}", resolved.provider, idx + 1)
                return None
            try:
                await on_chunk(chunk_path)
            except Exception:
                logger.exception("Voice chunk callback failed for chunk {}", idx + 1)
                return None

    audio = _combine_audio_parts(audio_parts, suffix)
    path = get_media_dir("voice") / f"voice-{uuid.uuid4().hex}{suffix}"
    try:
        path.write_bytes(audio)
    except OSError:
        logger.exception("Failed to store {} voice reply", resolved.provider)
        return None
    logger.info(
        "Synthesized {} voice reply ({} bytes, voice={}, chunks={})",
        resolved.provider,
        len(audio),
        voice_id,
        len(chunks),
    )
    return path
