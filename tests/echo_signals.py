"""Synthetic music and speaker-to-mic echo for the echo cancellation tests.

No recordings of anyone: the "music" is generated (kick, snare, bass and
square-wave chords, like a pop loop), the echo is that music through a
made-up speaker (slight cubic distortion) and room (direct path after a
delay, then an exponentially decaying tail).
"""

import numpy as np

SAMPLE_RATE = 16_000


def synthetic_music(seconds: float, seed: int = 0) -> np.ndarray:
    """A 120 bpm loop, peak 0.5, float64."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SAMPLE_RATE)
    music = np.zeros(n)
    beat = SAMPLE_RATE // 2
    for index, start in enumerate(range(0, n, beat)):
        hit = np.arange(min(SAMPLE_RATE // 4, n - start)) / SAMPLE_RATE
        kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-hit * 30)) * hit) * np.exp(-hit * 12)
        snare = 0.5 * rng.standard_normal(len(hit)) * np.exp(-hit * 25) * (index % 2)
        music[start:start + len(hit)] += 0.9 * kick + snare
    roots = (110.0, 87.31, 130.81, 98.0)  # Am F C G
    bar = 4 * beat
    for index, start in enumerate(range(0, n, bar)):
        t = np.arange(min(bar, n - start)) / SAMPLE_RATE
        envelope = np.minimum(1, t * 20) * np.exp(-t * 0.8)
        root = roots[index % len(roots)]
        chord = sum(np.sign(np.sin(2 * np.pi * root * ratio * t)) for ratio in (2, 2.52, 3))
        music[start:start + len(t)] += (0.35 * np.sin(2 * np.pi * root * t) + 0.06 * chord) * envelope
    return 0.5 * music / np.max(np.abs(music))


def room_echo(signal: np.ndarray, delay_ms: float, seed: int = 1) -> np.ndarray:
    """What the mic hears of `signal` played on the speakers: distorted,
    delayed by `delay_ms`, with a 120 ms decaying room tail."""
    rng = np.random.default_rng(seed)
    tail = np.arange(int(0.12 * SAMPLE_RATE)) / SAMPLE_RATE
    response = 0.3 * rng.standard_normal(len(tail)) * np.exp(-tail / 0.025)
    response[0] = 1.0
    response = np.concatenate([np.zeros(int(delay_ms * SAMPLE_RATE / 1000)), response])
    played = signal + 0.03 * signal ** 3
    return np.convolve(played, response)[: len(signal)]


def scaled_to(signal: np.ndarray, reference: np.ndarray, ratio_db: float) -> np.ndarray:
    """`signal` scaled so its RMS is `ratio_db` above `reference`'s RMS."""
    gain = np.sqrt(np.mean(reference ** 2) / np.mean(signal ** 2)) * 10 ** (ratio_db / 20)
    return signal * gain


def energy_db(x: np.ndarray) -> float:
    return 10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20)


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
