"""Subtract the music the Mac itself plays from the microphone before whisper.

Loud music from the Mac's own speakers reaches the built-in mic. Whisper then
transcribes the song lyrics instead of the dictation. The Mac app can record
what the Mac plays (the "system output") during a hold and send it as channel
1 of the WAV. Because we only transcribe after the key is released, the whole
hold is available at once, so the echo path speaker -> mic can be fitted
offline by least squares and subtracted:

  1. Find the delay: the strongest normalized cross-correlation between mic
     and reference within 0..MAX_LAG_MS (the app aligns both by host time;
     speaker latency and buffers add ~115 ms on a MacBook).
  2. Fit a TAPS-long FIR echo path per WINDOW_S window (hop HOP_S, Hann
     crossfade). MacBook speaker DSP changes its gain over time, so short
     windows beat one filter for the whole hold (+1..6 dB measured).
  3. Keep the result only if it removed energy where the reference plays;
     otherwise return the mic untouched. Never make dictation worse.

The reference audio is only ever held in memory for this one request.
"""

from __future__ import annotations

import enum
import functools
import logging
import time
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
from scipy.linalg import solve_toeplitz

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000

# Below this the reference is silence: nothing played, nothing to subtract.
SILENT_REFERENCE_DBFS = -60.0
# Below this peak normalized cross-correlation the mic does not hear the
# reference (headphones, muted speakers). Measured: 0.33 on two real MacBook
# speaker recordings; simulated echoes 0.11 - 0.39 (music 10 dB below to 20 dB
# above the voice, 1.5 - 25 s); speech without echo against unrelated music
# at most 0.089 (200 pairs, 1.5 - 25 s, the shorter the higher).
MIN_ECHO_CORRELATION = 0.15
# The app's host-time alignment leaves 0..500 ms of residual offset.
MAX_LAG_MS = 500
# The fitted echo path starts this much before the correlation peak, so the
# filter also catches the part of the impulse response before its maximum.
LAG_LEAD_MS = 20
# Echo path length per window: 2048 taps = 128 ms after the lead. Measured on
# the real recordings: 4096 taps gained only 0.2 - 0.5 dB but took 2.6x the
# time (260 vs 100 ms for 25 s on an M5 Pro).
TAPS = 2048
# Measured on a 0.56 s "Ja." under music 10 dB quieter than the voice: with
# 2048 taps the speech came out worse than it went in (correlation with the
# clean speech 0.92 vs 0.95), with at most n / 16 taps better (0.96).
MIN_SAMPLES_PER_TAP = 16
WINDOW_S = 4.0
HOP_S = 2.0
# Frames for "where the reference plays" when the gain is measured.
FRAME_MS = 20
# Tiny diagonal loading keeps the normal equations solvable for tonal music.
DIAGONAL_LOADING = 1e-3


class EchoReason(enum.StrEnum):
    CANCELLED = "cancelled"
    SILENT_REFERENCE = "silent_reference"
    NO_ECHO_FOUND = "no_echo_found"
    NO_GAIN = "no_gain"
    NOT_SENT = "not_sent"


@dataclass(frozen=True)
class EchoReport:
    reason: EchoReason
    reduction_db: Optional[float] = None
    lag_ms: Optional[float] = None

    @property
    def applied(self) -> bool:
        return self.reason is EchoReason.CANCELLED

    def to_dict(self) -> dict:
        return {
            "applied": self.applied,
            "reason": self.reason.value,
            "reduction_db": _rounded(self.reduction_db),
            "lag_ms": _rounded(self.lag_ms),
        }


NOT_SENT = EchoReport(EchoReason.NOT_SENT)


class Evidence(Protocol):
    """What `decide` looks at, measured lazily in this order."""

    ref_rms_dbfs: float
    peak_correlation: float
    reduction_db: float


def decide(evidence: Evidence) -> EchoReason:
    """What to do with one hold. Each check reads only what it needs, so the
    correlation and the (costly) cancellation run only when they matter."""
    if evidence.ref_rms_dbfs < SILENT_REFERENCE_DBFS:
        return EchoReason.SILENT_REFERENCE
    if evidence.peak_correlation < MIN_ECHO_CORRELATION:
        return EchoReason.NO_ECHO_FOUND
    if evidence.reduction_db <= 0.0:
        return EchoReason.NO_GAIN
    return EchoReason.CANCELLED


class _Hold:
    """The evidence for one hold, each value computed on first use."""

    def __init__(self, mic: np.ndarray, reference: np.ndarray):
        self.mic = mic.astype(np.float64)
        self.reference = reference.astype(np.float64)

    @functools.cached_property
    def ref_rms_dbfs(self) -> float:
        return rms_dbfs(self.reference)

    @functools.cached_property
    def lag_and_correlation(self) -> tuple[int, float]:
        return find_lag(self.mic, self.reference)

    @property
    def peak_correlation(self) -> float:
        return self.lag_and_correlation[1]

    @property
    def lag_ms(self) -> float:
        return 1000.0 * self.lag_and_correlation[0] / SAMPLE_RATE

    @functools.cached_property
    def cancelled(self) -> np.ndarray:
        return _cancel(self.mic, self.reference, self.lag_and_correlation[0])

    @functools.cached_property
    def reduction_db(self) -> float:
        return _reduction_db(self.mic, self.cancelled, _aligned(self.reference, self.lag_and_correlation[0]))


def remove_echo(mic: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, EchoReport]:
    """The mic with the reference's echo subtracted, or the mic unchanged
    (never worse than what the client sent)."""
    hold = _Hold(mic, reference)
    reason = decide(hold)
    match reason:
        case EchoReason.SILENT_REFERENCE:
            return mic, EchoReport(reason)
        case EchoReason.NO_ECHO_FOUND:
            return mic, EchoReport(reason, lag_ms=hold.lag_ms)
        case EchoReason.NO_GAIN:
            return mic, EchoReport(reason, hold.reduction_db, hold.lag_ms)
        case _:  # CANCELLED
            return hold.cancelled.astype(np.float32), EchoReport(reason, hold.reduction_db, hold.lag_ms)


def subtract_reference(mic: np.ndarray, reference: Optional[np.ndarray]) -> tuple[np.ndarray, EchoReport]:
    """Server entry point: cancel if a reference came, log one line (numbers only)."""
    started = time.monotonic()
    samples, report = (mic, NOT_SENT) if reference is None else remove_echo(mic, reference)
    log.info(
        "echo reason=%s reduction_db=%s lag_ms=%s ms=%d",
        report.reason.value, _rounded(report.reduction_db), _rounded(report.lag_ms),
        round((time.monotonic() - started) * 1000),
    )
    return samples, report


def rms_dbfs(samples: np.ndarray) -> float:
    energy = float(np.mean(np.square(samples))) if samples.size else 0.0
    return 10.0 * np.log10(max(energy, 1e-20))


def find_lag(mic: np.ndarray, reference: np.ndarray) -> tuple[int, float]:
    """(lag in samples, peak normalized cross-correlation) with the mic
    lagging the reference by 0..MAX_LAG_MS."""
    max_lag = min(SAMPLE_RATE * MAX_LAG_MS // 1000, max(len(mic) - 1, 0))
    norm = float(np.linalg.norm(mic) * np.linalg.norm(reference))
    if norm == 0.0:
        return 0, 0.0
    size = _fft_size(len(reference) + max_lag)  # no wrap-around for lags up to max_lag
    spectrum = np.fft.rfft(mic, size) * np.conj(np.fft.rfft(reference, size))
    correlation = np.abs(np.fft.irfft(spectrum, size)[: max_lag + 1]) / norm
    lag = int(np.argmax(correlation))
    return lag, float(correlation[lag])


def _aligned(reference: np.ndarray, lag: int) -> np.ndarray:
    """The reference delayed so the fitted echo path starts LAG_LEAD_MS before the peak."""
    shift = max(0, lag - SAMPLE_RATE * LAG_LEAD_MS // 1000)
    aligned = np.zeros_like(reference)
    aligned[shift:] = reference[: len(reference) - shift]
    return aligned


def _cancel(mic: np.ndarray, reference: np.ndarray, lag: int) -> np.ndarray:
    return mic - _sliding_echo(mic, _aligned(reference, lag))


def _sliding_echo(mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The echo estimate, one least-squares filter per window, crossfaded."""
    n = len(mic)
    window = int(WINDOW_S * SAMPLE_RATE)
    hop = int(HOP_S * SAMPLE_RATE)
    starts = list(range(0, max(1, n - window + hop), hop))
    # Periodic Hann: with hop = window / 2 the overlapping halves sum to 1.
    # The first window fades in from 1 and the last one fades out at 1, so
    # the edges of the hold are not attenuated.
    hann = np.hanning(window + 1)[:window]
    left_half = (np.arange(window) < window // 2).astype(np.float64)
    right_half = 1.0 - left_half
    echo = np.zeros(n)
    weight = np.zeros(n)
    for start in starts:
        context = max(0, start - TAPS)  # history, so the filter has its full input
        end = min(n, start + window)
        estimate = _fit_echo(mic[context:end], reference[context:end])[start - context:]
        edge = left_half * (start == starts[0]) + right_half * (start == starts[-1])
        fade = np.maximum(hann, edge)[: end - start]
        echo[start:end] += estimate * fade
        weight[start:end] += fade
    return echo / np.maximum(weight, 1e-12)


def _fit_echo(mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Least-squares FIR echo path reference -> mic (Toeplitz normal equations)."""
    n = len(mic)
    # At least MIN_SAMPLES_PER_TAP samples per tap: on a short hold a long
    # filter would fit the speech too and carve it out.
    taps = max(1, min(TAPS, n // MIN_SAMPLES_PER_TAP))
    # Long enough that neither the correlations up to `taps` nor the first n
    # samples of the convolution wrap around.
    size = _fft_size(n + taps)
    ref_spectrum = np.fft.rfft(reference, size)
    autocorrelation = np.fft.irfft(np.abs(ref_spectrum) ** 2, size)[:taps]
    crosscorrelation = np.fft.irfft(np.conj(ref_spectrum) * np.fft.rfft(mic, size), size)[:taps]
    autocorrelation[0] = autocorrelation[0] * (1.0 + DIAGONAL_LOADING) + 1e-12
    path = solve_toeplitz(autocorrelation, crosscorrelation)
    # A window where nothing plays gets no echo: fitting 2048 taps to near
    # silence would only carve pieces out of the speech.
    audible = rms_dbfs(reference) >= SILENT_REFERENCE_DBFS
    return np.fft.irfft(ref_spectrum * np.fft.rfft(path, size), size)[:n] * audible


def _reduction_db(mic: np.ndarray, cleaned: np.ndarray, reference: np.ndarray) -> float:
    frame = SAMPLE_RATE * FRAME_MS // 1000
    frames = len(mic) // frame
    if frames == 0:
        return 0.0

    def energies(x: np.ndarray) -> np.ndarray:
        return np.mean(np.square(x[: frames * frame].reshape(frames, frame)), axis=1)

    active = energies(reference) >= 10 ** (SILENT_REFERENCE_DBFS / 10)
    before = float(np.sum(energies(mic)[active]))
    after = float(np.sum(energies(cleaned)[active]))
    if before <= 0.0:
        return 0.0
    return 10.0 * np.log10(before / max(after, 1e-20))


def _fft_size(n: int) -> int:
    return 1 << max(1, int(np.ceil(np.log2(max(n, 2)))))


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 1)
