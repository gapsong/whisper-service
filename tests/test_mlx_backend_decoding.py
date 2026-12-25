"""How the backend drives whisper: greedy decoding only, a German-aware prompt
and a repetition-loop guard that never samples.

MLX only runs on Apple Silicon, so `mlx` and `mlx_whisper` are replaced by a
scripted stand-in. Like the real model on noisy audio, the stand-in answers in
German at temperature 0.0 and with an English translation as soon as it is
allowed to sample (a temperature tuple, mlx_whisper's default, or t > 0).
"""

import importlib
import logging
import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pytest

MLX_DEFAULT_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
HINTS = "Flocta, Vercel"
DE_PROMPT = "Diktat auf Deutsch: Flocta, Vercel"


@dataclass(frozen=True)
class Reply:
    text: str
    compression_ratio: float
    avg_logprob: float


GERMAN = Reply("Also nutzen wir die Top-Up Version von Stripe.", 1.2, -0.25)
ENGLISH = Reply("So we use the top-up version of Stripe.", 1.1, -0.6)
LOOP = Reply("Stripe, Stripe, Stripe, Stripe, Stripe, Stripe, Stripe, Stripe.", 9.5, -0.15)
LONG_LOOP = Reply("Ja, ja, ja, ja, ja, ja, ja, ja, ja, ja, ja, ja, ja, ja, ja, ja.", 12.0, -0.1)
SILENCE = Reply("", 0.0, -1.0)


@dataclass
class FakeWhisper:
    """Greedy replies by prompt; anything that samples gets ENGLISH."""

    greedy: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)

    def transcribe(self, samples, path_or_hf_repo, **kwargs):
        temperature = kwargs.get("temperature", MLX_DEFAULT_TEMPERATURES)
        prompt = kwargs.get("initial_prompt")
        self.calls.append((temperature, prompt))
        greedy = isinstance(temperature, float) and temperature == 0.0
        reply = self.greedy.get(prompt, GERMAN) if greedy else ENGLISH
        segments = [] if not reply.text else [{
            "text": reply.text,
            "temperature": 0.0 if greedy else 1.0,
            "avg_logprob": reply.avg_logprob,
            "compression_ratio": reply.compression_ratio,
        }]
        return {"text": " " + reply.text, "language": kwargs.get("language"), "segments": segments}


@pytest.fixture
def make_backend(monkeypatch, tmp_path):
    def make(greedy=None):
        fake = FakeWhisper(greedy=greedy or {})
        mlx = types.ModuleType("mlx")
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.float16 = "float16"
        mlx_core.clear_cache = lambda: None
        mlx.core = mlx_core
        mlx_whisper = types.ModuleType("mlx_whisper")
        mlx_whisper.transcribe = fake.transcribe
        mlx_whisper_transcribe = types.ModuleType("mlx_whisper.transcribe")
        mlx_whisper_transcribe.ModelHolder = type("ModelHolder", (), {"model": None, "model_path": None})
        monkeypatch.setitem(sys.modules, "mlx", mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)
        monkeypatch.setitem(sys.modules, "mlx_whisper", mlx_whisper)
        monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", mlx_whisper_transcribe)
        monkeypatch.delitem(sys.modules, "app.mlx_backend", raising=False)
        backend = importlib.import_module("app.mlx_backend").MlxWhisperBackend("unused")
        backend.model_path = str(tmp_path)
        return backend, fake

    return make


# (row id, X-Language, dictionary hints, greedy replies by prompt, expected text, expected (temperature, prompt) calls)
SCENARIOS = [
    ("de clean: greedy German, never the sampled English",
     "de", HINTS, {}, GERMAN.text, [(0.0, DE_PROMPT)]),
    ("de without dictionary: no prompt at all",
     "de", None, {}, GERMAN.text, [(0.0, None)]),
    ("de empty hints: no prompt at all",
     "de", "", {}, GERMAN.text, [(0.0, None)]),
    ("en keeps the bare word list",
     "en", HINTS, {}, GERMAN.text, [(0.0, HINTS)]),
    ("auto keeps the bare word list",
     None, HINTS, {}, GERMAN.text, [(0.0, HINTS)]),
    ("fr keeps the bare word list",
     "fr", HINTS, {}, GERMAN.text, [(0.0, HINTS)]),
    ("upper-case DE still gets the German prefix",
     "DE", HINTS, {}, GERMAN.text, [(0.0, DE_PROMPT)]),
    ("prompted loop, then clean without prompt: take the retry",
     "de", HINTS, {DE_PROMPT: LOOP}, GERMAN.text, [(0.0, DE_PROMPT), (0.0, None)]),
    ("prompted loop, retry loops too: give up with empty text",
     "de", HINTS, {DE_PROMPT: LOOP, None: LONG_LOOP}, "", [(0.0, DE_PROMPT), (0.0, None)]),
    ("loop without any prompt: no identical retry, give up",
     "de", None, {None: LOOP}, "", [(0.0, None)]),
    ("loop with en prompt: retry without prompt",
     "en", HINTS, {HINTS: LOOP}, GERMAN.text, [(0.0, HINTS), (0.0, None)]),
    ("empty greedy result is accepted, not retried",
     "de", HINTS, {DE_PROMPT: SILENCE}, "", [(0.0, DE_PROMPT)]),
    ("clean first try: exactly one decode",
     "de", HINTS, {DE_PROMPT: GERMAN}, GERMAN.text, [(0.0, DE_PROMPT)]),
]


@pytest.mark.parametrize(
    "language, hints, greedy, expected_text, expected_calls",
    [row[1:] for row in SCENARIOS],
    ids=[row[0] for row in SCENARIOS],
)
def test_backend_decodes_greedy_with_loop_guard(make_backend, language, hints, greedy, expected_text, expected_calls):
    backend, fake = make_backend(greedy)

    result = backend.transcribe(np.zeros(16_000, dtype=np.float32), language, hints)

    assert result["text"] == expected_text
    assert fake.calls == expected_calls
    assert all(type(t) is float and t == 0.0 for t, _ in fake.calls)


def test_backend_logs_decode_numbers_but_no_text(make_backend, caplog):
    backend, _ = make_backend({DE_PROMPT: LOOP})

    with caplog.at_level(logging.INFO, logger="app.mlx_backend"):
        backend.transcribe(np.zeros(16_000, dtype=np.float32), "de", HINTS)

    lines = [r.getMessage() for r in caplog.records if r.name == "app.mlx_backend"]
    assert len(lines) == 1
    line = lines[0]
    for expected in ("temperature=0.0", "avg_logprob=-0.15", "compression_ratio=9.50",
                     "avg_logprob=-0.25", "compression_ratio=1.20", "guard=retry_without_prompt>accept"):
        assert expected in line
    for secret in ("Stripe", "Top-Up", "Flocta", "Diktat"):
        assert secret not in line
