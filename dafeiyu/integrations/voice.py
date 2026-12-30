"""Short, in-memory audio only. No shell, filesystem input or network codecs."""

from __future__ import annotations

import asyncio
import re

MAX_BYTES = 8 * 1024 * 1024
SAMPLE_BYTES_PER_SEC = 16000 * 2

_REQUEST = re.compile(
    r"^[，,\s]*(?:能不能|可以|能|麻烦|帮我|请)?(?:你)?"
    r"(?:(?:用|发)(?:一段|个|条)?语音(?:回我|回复|回答|说|念|读|讲|回)?"
    r"|(?:念|读|讲|朗读)(?:一下|出来|一遍|这段(?:话)?)?给我听"
    r"|(?:给我|帮我)(?:念|读)(?:一下|一遍))"
    r"(?:吧|嘛|吗|呀|啊)?(?:[，,。！？!:：?\s]|$)"
)


def requests_voice(text: str) -> bool:
    return bool(
        _REQUEST.search(text)
        and not re.search(
            r"别|不要|不用|不必|不许|不需要|停止|取消|算了|只要文字|纯文字|还是打字", text
        )
    )


def spoken_text(text: str) -> str:
    # Do not read program text, links, private markup or tables aloud.
    clean = re.sub(r"```.*?(?:```|$)|`[^`]*`|https?://\S+|<[^>]+>", "", text, flags=re.S)
    clean = "\n".join(line for line in clean.splitlines() if not line.strip().startswith("|"))
    return clean.strip() if len(clean) <= 1200 else ""


async def decode_pcm(audio: bytes, limit_seconds: int) -> bytes:
    if not audio or len(audio) > MAX_BYTES:
        raise ValueError("Invalid audio size")
    if audio.startswith(b"OggS") and b"OpusHead" in audio[:128]:
        container = "ogg"
    elif audio.startswith(b"#!AMR"):
        container = "amr"
    elif audio.startswith(b"RIFF") and audio[8:12] == b"WAVE":
        container = "wav"
    else:
        raise ValueError("Unsupported audio stream")
    # Decode at most the limit; reaching it means the input was too long.
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "pipe",
        "-threads",
        "1",
        "-f",
        container,
        "-i",
        "pipe:0",
        "-map",
        "0:a:0",
        "-t",
        str(limit_seconds),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(4):
            raw, _ = await proc.communicate(audio)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode or not 0 < len(raw) < limit_seconds * SAMPLE_BYTES_PER_SEC:
        raise ValueError("Invalid or overlong audio")
    return raw


async def synthesize(client, model: str, voice: str, text: str) -> tuple[bytes, int]:
    buf = bytearray()
    api = client.with_options(max_retries=0).audio.speech
    async with api.with_streaming_response.create(
        model=model,
        voice=voice,
        input=text,
        response_format="opus",
    ) as response:
        async for chunk in response.iter_bytes():
            if len(buf) + len(chunk) > MAX_BYTES:
                raise ValueError("Overlong synthesis")
            buf.extend(chunk)
    audio = bytes(buf)
    if not audio.startswith(b"OggS") or b"OpusHead" not in audio[:128]:
        raise ValueError("TTS returned non-Opus audio")
    samples = await decode_pcm(audio, 300)
    return audio, round(len(samples) * 1000 / SAMPLE_BYTES_PER_SEC)
