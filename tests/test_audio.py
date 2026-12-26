import re

import numpy as np
import pytest

from app.audio import AudioError, decode_wav
from tests.wav import make_wav


def test_mono_16bit_is_scaled_to_minus_one_to_one():
    recording = decode_wav(make_wav(np.array([0, 16384, -32768], dtype=np.int16)))
    assert recording.mic.dtype == np.float32
    assert recording.mic.tolist() == [0.0, 0.5, -1.0]
    assert recording.reference is None


def test_stereo_with_echo_reference_splits_mic_and_system_output():
    # Interleaved (mic, system output) frames: (1000, 3000) and (-2000, 0).
    wav = make_wav(np.array([1000, 3000, -2000, 0], dtype=np.int16), channels=2)
    recording = decode_wav(wav, "system-output")
    assert recording.mic.tolist() == pytest.approx([1000 / 32768, -2000 / 32768])
    assert recording.reference.tolist() == pytest.approx([3000 / 32768, 0.0])
    assert recording.mic.dtype == recording.reference.dtype == np.float32


def test_wrong_sample_rate_is_rejected():
    with pytest.raises(AudioError, match="16000 Hz"):
        decode_wav(make_wav(np.zeros(10, dtype=np.int16), rate=44_100))


def test_8bit_audio_is_rejected():
    with pytest.raises(AudioError, match="16-bit"):
        decode_wav(make_wav(np.zeros(10), sample_width=1))


def test_garbage_is_rejected():
    with pytest.raises(AudioError, match="not a readable WAV"):
        decode_wav(b"definitely not a wav file")


def test_empty_body_is_rejected():
    with pytest.raises(AudioError):
        decode_wav(b"")


ACCEPTED = [
    # (id, X-Echo-Reference, channels)
    ("old client: mono, no header", None, 1),
    ("empty header counts as none", "", 1),
    ("reference: two channels", "system-output", 2),
    ("header value is case-insensitive", " System-Output ", 2),
]
REJECTED = [
    # (id, X-Echo-Reference, channels, message)
    ("stereo without header is not guessed", None, 2, "with the header X-Echo-Reference: system-output"),
    ("6 channels without header", None, 6, "got 6 channels"),
    ("header with mono body", "system-output", 1, "needs 2 channels (0: mic, 1: system output), got 1"),
    ("header with 3 channels", "system-output", 3, "got 3"),
    ("unknown reference kind", "loopback", 2, "unsupported X-Echo-Reference 'loopback'"),
]


def silent_wav(channels):
    return make_wav(np.zeros(4 * channels, dtype=np.int16), channels=channels)


@pytest.mark.parametrize("header, channels", [r[1:] for r in ACCEPTED], ids=[r[0] for r in ACCEPTED])
def test_accepted_channel_layout(header, channels):
    recording = decode_wav(silent_wav(channels), header)
    assert len(recording.mic) == 4
    assert (recording.reference is None) == (channels == 1)


@pytest.mark.parametrize("header, channels, message", [r[1:] for r in REJECTED], ids=[r[0] for r in REJECTED])
def test_rejected_channel_layout(header, channels, message):
    with pytest.raises(AudioError, match=re.escape(message)):
        decode_wav(silent_wav(channels), header)
