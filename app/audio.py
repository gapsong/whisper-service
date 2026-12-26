"""Turn the WAV bytes a client uploads into the float samples whisper expects.

Both clients (mac-voice-dictation, linux-voice-dictation) send 16 kHz, mono,
16-bit PCM. That is exactly whisper's native input, so we only accept that
format and reject anything else with a clear message instead of guessing.

A client may also send what the Mac played during the recording, so the
server can subtract it (app/echo.py): header `X-Echo-Reference: system-output`
and a 2-channel WAV, channel 0 the mic, channel 1 the system output.
"""

import io
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np

SAMPLE_RATE = 16_000
SYSTEM_OUTPUT = "system-output"

# Channels each X-Echo-Reference value needs (None: header not sent).
CHANNELS_FOR_REFERENCE = {None: 1, SYSTEM_OUTPUT: 2}
LAYOUT_HELP = {
    None: (
        "got {channels} channels; send mono, or 2 channels (0: mic, 1: system output) "
        f"with the header X-Echo-Reference: {SYSTEM_OUTPUT}"
    ),
    SYSTEM_OUTPUT: (
        f"X-Echo-Reference: {SYSTEM_OUTPUT} needs 2 channels "
        "(0: mic, 1: system output), got {channels}"
    ),
}


class AudioError(ValueError):
    """The upload is not a WAV file we can transcribe."""


@dataclass(frozen=True)
class Recording:
    """The mic samples and, if the client sent it, what the Mac played."""

    mic: np.ndarray
    reference: Optional[np.ndarray] = None


def check_layout(echo_reference: Optional[str], channels: int) -> None:
    """Reject a channel count that does not fit the X-Echo-Reference header."""
    key = (echo_reference or "").strip().lower() or None
    if key not in CHANNELS_FOR_REFERENCE:
        raise AudioError(f"unsupported X-Echo-Reference {echo_reference!r}; only {SYSTEM_OUTPUT!r} is known")
    if channels != CHANNELS_FOR_REFERENCE[key]:
        raise AudioError(LAYOUT_HELP[key].format(channels=channels))


def decode_wav(data: bytes, echo_reference: Optional[str] = None) -> Recording:
    """The WAV's samples as float32 in [-1, 1]: channel 0 is the mic,
    channel 1 (only with X-Echo-Reference) the system output."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"not a readable WAV file: {exc}") from exc

    if sample_width != 2:
        raise AudioError(f"expected 16-bit PCM, got {sample_width * 8}-bit")
    if rate != SAMPLE_RATE:
        raise AudioError(f"expected {SAMPLE_RATE} Hz, got {rate} Hz")
    check_layout(echo_reference, channels)

    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    columns = [np.ascontiguousarray(column) for column in samples.reshape(-1, channels).T]
    return Recording(mic=columns[0], reference=columns[1] if channels == 2 else None)
