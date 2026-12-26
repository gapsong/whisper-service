"""Music/echo cancellation (app/echo.py): the decision table and the canceller
on synthetic music. Pure numpy/scipy, no VAD, no model."""

import logging
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pytest

from app import echo
from app.echo import (
    NOT_SENT,
    EchoReason,
    EchoReport,
    decide,
    find_lag,
    remove_echo,
    subtract_reference,
)
from tests.echo_signals import correlation, energy_db, room_echo, scaled_to, synthetic_music
from tests.wav import fixture_samples, room_noise

SPEECH = fixture_samples("speech_message.wav")
RATE = 16_000


@dataclass
class Measured:
    """Evidence for `decide`. None means "must not be measured": reading it
    fails the test, which proves the costly step was skipped."""

    rms: float
    corr: Optional[float] = None
    gain: Optional[float] = None

    @property
    def ref_rms_dbfs(self) -> float:
        return self.rms

    @property
    def peak_correlation(self) -> float:
        assert self.corr is not None, "correlation measured although the reference is silent"
        return self.corr

    @property
    def reduction_db(self) -> float:
        assert self.gain is not None, "cancellation ran although it was skipped"
        return self.gain


# Thresholds as literals on purpose: the rows pin the measured values.
DECISIONS = [
    # (id, evidence, expected)
    ("digital silence skips correlation and cancellation", Measured(-200.0), EchoReason.SILENT_REFERENCE),
    ("just below -60 dBFS", Measured(-60.1), EchoReason.SILENT_REFERENCE),
    ("exactly -60 dBFS is audible", Measured(-60.0, 0.5, 12.0), EchoReason.CANCELLED),
    ("headphones skip the cancellation", Measured(-20.0, 0.0), EchoReason.NO_ECHO_FOUND),
    ("correlation just below 0.15", Measured(-20.0, 0.149), EchoReason.NO_ECHO_FOUND),
    ("correlation at 0.15", Measured(-20.0, 0.15, 8.0), EchoReason.CANCELLED),
    ("real MacBook recording", Measured(-15.0, 0.33, 9.8), EchoReason.CANCELLED),
    ("tiny gain still counts", Measured(-20.0, 0.5, 0.1), EchoReason.CANCELLED),
    ("no gain at all", Measured(-20.0, 0.5, 0.0), EchoReason.NO_GAIN),
    ("cancellation made it worse", Measured(-20.0, 0.5, -3.0), EchoReason.NO_GAIN),
]


@pytest.mark.parametrize("evidence, expected", [row[1:] for row in DECISIONS], ids=[row[0] for row in DECISIONS])
def test_decide(evidence, expected):
    assert decide(evidence) == expected


def hold(delay_ms=115.0, music_over_speech_db=0.0, seconds_before=1.5, seconds_after=1.5):
    """(mic, reference, clean speech in the mic, echo in the mic) as float32."""
    start = int(seconds_before * RATE)
    n = start + len(SPEECH) + int(seconds_after * RATE)
    clean = np.zeros(n, dtype=np.float32)
    clean[start:start + len(SPEECH)] = SPEECH
    music = synthetic_music(n / RATE)
    music_in_mic = scaled_to(room_echo(music, delay_ms), SPEECH, music_over_speech_db)
    return (clean + music_in_mic).astype(np.float32), music.astype(np.float32), clean, music_in_mic


@pytest.mark.parametrize("delay_ms", [0.0, 115.0, 300.0, 480.0])
@pytest.mark.parametrize("music_over_speech_db", [0.0, 10.0])
def test_music_is_removed_and_speech_kept(delay_ms, music_over_speech_db):
    mic, reference, clean, music_in_mic = hold(delay_ms, music_over_speech_db)
    cleaned, report = remove_echo(mic, reference)

    assert report.reason == EchoReason.CANCELLED and report.applied
    assert report.lag_ms == pytest.approx(delay_ms, abs=1.0)
    assert report.reduction_db > 3.0
    assert cleaned.dtype == np.float32 and cleaned.shape == mic.shape
    assert energy_db(music_in_mic) - energy_db(cleaned - clean) >= 10.0
    assert correlation(cleaned, clean) > 0.9
    assert correlation(mic, clean) < 0.6  # the input really was drowned in music


def test_a_short_word_under_quiet_music_never_gets_worse():
    ja = fixture_samples("speech_ja.wav")
    music = synthetic_music(len(ja) / RATE + 0.01, seed=3)[: len(ja)]
    mic = (ja + scaled_to(room_echo(music, 115.0), ja, -10.0)).astype(np.float32)
    cleaned, _ = remove_echo(mic, music.astype(np.float32))
    assert correlation(cleaned, ja) >= correlation(mic, ja)


def test_lag_search_stays_within_500_ms():
    mic, reference, _, _ = hold(delay_ms=700.0, music_over_speech_db=10.0)
    lag, _ = find_lag(mic.astype(np.float64), reference.astype(np.float64))
    assert lag <= RATE // 2


@pytest.mark.parametrize("reference_level_db", [None, -70.0, -61.0])
def test_silent_reference_returns_the_mic_untouched(reference_level_db):
    mic, _, _, _ = hold()
    reference = np.zeros_like(mic) if reference_level_db is None else room_noise(len(mic) / RATE, reference_level_db)
    cleaned, report = remove_echo(mic, reference)
    assert cleaned is mic
    assert report == EchoReport(EchoReason.SILENT_REFERENCE)


def test_headphones_reference_not_in_mic_returns_the_mic_untouched():
    _, reference, clean, _ = hold()
    mic = (clean + room_noise(len(clean) / RATE, -55.0)).astype(np.float32)
    cleaned, report = remove_echo(mic, reference)
    assert cleaned is mic
    assert report.reason == EchoReason.NO_ECHO_FOUND and not report.applied
    assert report.reduction_db is None


def test_no_gain_returns_the_original_mic(monkeypatch):
    mic, reference, _, _ = hold()
    monkeypatch.setattr(echo, "_cancel", lambda m, r, lag: 2.0 * m)  # a canceller gone wrong
    cleaned, report = remove_echo(mic, reference)
    assert cleaned is mic
    assert report.reason == EchoReason.NO_GAIN
    assert report.reduction_db == pytest.approx(-6.0, abs=0.1)


def test_music_stopping_mid_hold_leaves_the_rest_alone():
    mic, reference, clean, _ = hold(music_over_speech_db=10.0)
    reference[len(reference) // 2:] = 0.0
    quiet = slice(len(mic) // 2 + 4 * RATE, None)  # beyond the last window touching the music
    cleaned, report = remove_echo(mic, reference)
    assert report.reason == EchoReason.CANCELLED
    np.testing.assert_array_equal(cleaned[quiet], mic[quiet])


@pytest.mark.parametrize("samples", [0, 1, 400, 4_000])
def test_very_short_holds_do_not_crash(samples):
    rng = np.random.default_rng(0)
    reference = (0.3 * rng.standard_normal(samples)).astype(np.float32)
    mic = (0.5 * reference).astype(np.float32)
    cleaned, report = remove_echo(mic, reference)
    assert cleaned.shape == mic.shape
    assert report.reason in set(EchoReason)


def test_report_wire_shape():
    assert NOT_SENT.to_dict() == {"applied": False, "reason": "not_sent", "reduction_db": None, "lag_ms": None}
    report = EchoReport(EchoReason.CANCELLED, 9.6449, 110.625)
    assert report.to_dict() == {"applied": True, "reason": "cancelled", "reduction_db": 9.6, "lag_ms": 110.6}


def test_without_reference_nothing_runs_and_one_line_is_logged(caplog):
    mic, _, _, _ = hold()
    with caplog.at_level(logging.INFO, logger="app.echo"):
        cleaned, report = subtract_reference(mic, None)
    assert cleaned is mic and report == NOT_SENT
    (record,) = caplog.records
    assert re.fullmatch(r"echo reason=not_sent reduction_db=None lag_ms=None ms=\d+", record.getMessage())


def test_log_line_has_numbers_only(caplog):
    mic, reference, _, _ = hold(music_over_speech_db=10.0)
    with caplog.at_level(logging.INFO, logger="app.echo"):
        subtract_reference(mic, reference)
    (record,) = caplog.records
    assert re.fullmatch(r"echo reason=cancelled reduction_db=\d+\.\d lag_ms=115\.0 ms=\d+", record.getMessage())
