"""The HTTP contract both dictation clients depend on, with a fake model."""

import threading
import time

import pytest
import numpy as np
from fastapi.testclient import TestClient

import app.server
from app.dictionary import DictionaryStore
from app.engine import LOADING, READY, SLEEPING, Engine
from app.server import create_app
from tests.echo_signals import correlation, energy_db, room_echo, scaled_to, synthetic_music
from tests.wav import fixture_bytes, fixture_samples, make_wav, one_second_of_silence

SPEECH = fixture_bytes("speech_message.wav")


class FakeBackend:
    """Stands in for whisper. Loading blocks until the test allows it."""

    def __init__(self, reply_text="Hallo Welt"):
        self.allow_load = threading.Event()
        self.fail_next_load = False
        self.loads = 0
        self.unloads = 0
        self.languages = []
        self.prompts = []
        self.samples = []
        self.reply_text = reply_text

    def load(self):
        self.allow_load.wait(timeout=5)
        if self.fail_next_load:
            self.fail_next_load = False
            raise RuntimeError("model download failed")
        self.loads += 1

    def unload(self):
        self.unloads += 1

    def transcribe(self, samples, language, initial_prompt=None):
        self.languages.append(language)
        self.prompts.append(initial_prompt)
        self.samples.append(samples)
        return {"text": self.reply_text, "language": language or "de"}


def wait_for(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


@pytest.fixture
def backend():
    return FakeBackend()


def make_client(backend, idle_unload_seconds=60.0, dictionary_store=None):
    return TestClient(create_app(backend, "test-model", idle_unload_seconds, dictionary_store))


def is_ready(client):
    return client.get("/health").json()["ready"]


def test_boots_asleep(backend):
    with make_client(backend) as client:
        assert client.get("/health").json() == {"model": "test-model", "state": "sleeping", "ready": False}
        assert backend.loads == 0


def test_start_does_not_block_and_reports_sleeping_while_loading(backend):
    with make_client(backend) as client:
        body = client.post("/start").json()
        # "loading" is not a state the Mac client can decode, so it must say sleeping.
        assert body == {"model": "test-model", "state": "sleeping", "ready": False}

        backend.allow_load.set()
        wait_for(lambda: is_ready(client))
        assert client.get("/health").json() == {"model": "test-model", "state": "ready", "ready": True}


def test_start_twice_loads_once(backend):
    backend.allow_load.set()
    with make_client(backend) as client:
        client.post("/start")
        client.post("/start")
        wait_for(lambda: is_ready(client))
        client.post("/start")
        assert backend.loads == 1


def test_transcribe_while_asleep_returns_503_and_starts_loading(backend):
    with make_client(backend) as client:
        response = client.post("/transcribe", content=SPEECH,
                               headers={"Content-Type": "audio/wav", "X-Language": "de"})
        assert response.status_code == 503

        backend.allow_load.set()
        wait_for(lambda: is_ready(client))


def test_transcribe_when_ready(backend):
    backend.allow_load.set()
    with make_client(backend) as client:
        client.post("/start")
        wait_for(lambda: is_ready(client))

        response = client.post("/transcribe", content=SPEECH,
                               headers={"Content-Type": "audio/wav", "X-Language": "de"})
        assert response.status_code == 200
        body = response.json()
        assert body["text"] == "Hallo Welt"
        assert body["language"] == "de"
        assert isinstance(body["ms"], int)


@pytest.mark.parametrize("header, expected", [("de", "de"), ("en", "en"), ("auto", None), (None, None)])
def test_language_header(backend, header, expected):
    backend.allow_load.set()
    with make_client(backend) as client:
        client.post("/start")
        wait_for(lambda: is_ready(client))
        headers = {"Content-Type": "audio/wav"}
        if header is not None:
            headers["X-Language"] = header
        client.post("/transcribe", content=SPEECH, headers=headers)
        assert backend.languages == [expected]


def test_silence_is_empty_text_without_running_whisper(backend):
    backend.allow_load.set()
    with make_client(backend) as client:
        client.post("/start")
        wait_for(lambda: is_ready(client))

        response = client.post("/transcribe", content=one_second_of_silence(),
                               headers={"Content-Type": "audio/wav", "X-Language": "de"})
        assert response.status_code == 200
        assert response.json()["text"] == ""
        assert backend.languages == []  # whisper never ran


def test_silence_while_asleep_is_empty_text_not_503(backend):
    with make_client(backend) as client:
        response = client.post("/transcribe", content=one_second_of_silence(),
                               headers={"Content-Type": "audio/wav"})
        assert response.status_code == 200
        assert response.json()["text"] == ""


def test_bad_audio_is_400(backend):
    with make_client(backend) as client:
        response = client.post("/transcribe", content=b"not audio", headers={"Content-Type": "audio/wav"})
        assert response.status_code == 400
        assert "WAV" in response.json()["detail"]


def test_unloads_after_idle_and_wakes_again(backend):
    backend.allow_load.set()
    with make_client(backend, idle_unload_seconds=0.2) as client:
        client.post("/start")
        wait_for(lambda: is_ready(client))

        wait_for(lambda: backend.unloads == 1)
        assert client.get("/health").json()["state"] == "sleeping"

        client.post("/start")
        wait_for(lambda: is_ready(client))
        assert backend.loads == 2


def test_use_keeps_model_loaded(backend):
    backend.allow_load.set()
    with make_client(backend, idle_unload_seconds=0.5) as client:
        client.post("/start")
        wait_for(lambda: is_ready(client))
        for _ in range(4):
            time.sleep(0.2)
            client.post("/transcribe", content=SPEECH, headers={"Content-Type": "audio/wav"})
        assert backend.unloads == 0
        assert is_ready(client)


def test_failed_load_falls_back_to_sleeping_and_can_retry(backend):
    # Checked on the engine itself: /health reports "loading" as "sleeping"
    # too, so only the engine can tell a failed load from one in progress.
    backend.fail_next_load = True
    backend.allow_load.set()
    engine = Engine(backend, idle_unload_seconds=60.0)
    try:
        assert engine.start() == LOADING
        wait_for(lambda: engine.state == SLEEPING)
        assert backend.loads == 0

        engine.start()
        wait_for(lambda: engine.state == READY)
        assert backend.loads == 1
    finally:
        engine.shutdown()


def test_dictionary_endpoints_and_transcription_hook(tmp_path):
    backend = FakeBackend(reply_text="Hallo Super base und super-base!")
    backend.allow_load.set()
    store = DictionaryStore(tmp_path / "dictionary.json")

    with make_client(backend, dictionary_store=store) as client:
        assert client.get("/dictionary").json() == {"words": [], "replacements": {}}

        put_resp = client.put(
            "/dictionary",
            json={
                "words": ["Supabase", "supabase", "Kubernetes"],
                "replacements": {"Super base": "Supabase", "super-base": "Supabase"},
            },
        )
        assert put_resp.status_code == 200
        assert put_resp.json() == {
            "words": ["Supabase", "Kubernetes"],
            "replacements": {"Super base": "Supabase", "super-base": "Supabase"},
        }
        assert client.get("/dictionary").json() == put_resp.json()

        client.post("/start")
        wait_for(lambda: is_ready(client))

        resp = client.post(
            "/transcribe",
            content=SPEECH,
            headers={"Content-Type": "audio/wav", "X-Language": "de"},
        )
        assert resp.status_code == 200
        assert resp.json()["text"] == "Hallo Supabase und Supabase!"
        assert backend.prompts == ["Supabase, Kubernetes"]


def test_dictionary_put_rejects_oversized_word(backend):
    with make_client(backend) as client:
        resp = client.put("/dictionary", json={"words": ["x" * 250], "replacements": {}})
        assert resp.status_code == 400
        assert "characters" in resp.json()["detail"]


# --- music from the Mac's own speakers (X-Echo-Reference) ---------------------

ECHO_HEADERS = {"Content-Type": "audio/wav", "X-Language": "de", "X-Echo-Reference": "system-output"}
NOT_SENT = {"applied": False, "reason": "not_sent", "reduction_db": None, "lag_ms": None}


def stereo_wav(mic, system_output):
    frames = np.stack([mic, system_output], axis=1).reshape(-1)
    return make_wav(np.clip(frames * 32768, -32768, 32767).astype(np.int16), channels=2)


def music_over_speech():
    """(mic, system output, clean speech): speech in the middle of 5 s of
    synthetic music that reaches the mic 115 ms late, as loud as the voice."""
    speech = fixture_samples("speech_message.wav")
    start = int(1.5 * 16_000)
    clean = np.zeros(start + len(speech) + start, dtype=np.float32)
    clean[start:start + len(speech)] = speech
    music = synthetic_music(len(clean) / 16_000)
    music_in_mic = scaled_to(room_echo(music, delay_ms=115.0), speech, 0.0)
    return (clean + music_in_mic).astype(np.float32), music.astype(np.float32), clean, music_in_mic


@pytest.fixture
def ready_client(backend):
    backend.allow_load.set()
    with make_client(backend) as client:
        client.post("/start")
        wait_for(lambda: is_ready(client))
        yield client


def test_music_is_subtracted_before_the_vad_and_whisper(backend, ready_client, monkeypatch):
    mic, system_output, clean, music_in_mic = music_over_speech()
    seen_by_vad = []

    def passthrough_vad(samples):
        # Whisper then gets exactly what the VAD got, so it can be compared
        # sample by sample with the clean speech.
        seen_by_vad.append(samples)
        return samples

    monkeypatch.setattr(app.server, "keep_speech", passthrough_vad)

    response = ready_client.post("/transcribe", content=stereo_wav(mic, system_output), headers=ECHO_HEADERS)

    assert response.status_code == 200
    (received,) = backend.samples
    assert received is seen_by_vad[0]  # cancellation ran before the VAD
    assert len(received) == len(clean)
    music_left = energy_db(music_in_mic) - energy_db(received - clean)
    assert music_left >= 10.0, f"music only {music_left:.1f} dB lower"
    assert correlation(received, clean) > 0.9
    echo = response.json()["echo"]
    assert echo["applied"] is True and echo["reason"] == "cancelled"
    assert echo["lag_ms"] == pytest.approx(115.0, abs=1.0)
    assert echo["reduction_db"] > 3.0


def test_silent_system_output_keeps_the_real_vad_path(backend, ready_client):
    speech = fixture_samples("speech_message.wav")
    response = ready_client.post("/transcribe", content=stereo_wav(speech, np.zeros_like(speech)),
                                 headers=ECHO_HEADERS)
    assert response.status_code == 200
    assert response.json()["text"] == "Hallo Welt"
    assert response.json()["echo"] == {"applied": False, "reason": "silent_reference",
                                       "reduction_db": None, "lag_ms": None}
    assert len(backend.samples) == 1


def test_stereo_without_echo_header_is_400(backend, ready_client):
    speech = fixture_samples("speech_message.wav")
    response = ready_client.post("/transcribe", content=stereo_wav(speech, speech),
                                 headers={"Content-Type": "audio/wav"})
    assert response.status_code == 400
    assert "X-Echo-Reference: system-output" in response.json()["detail"]
    assert backend.samples == []


def test_echo_header_with_mono_body_is_400(backend, ready_client):
    response = ready_client.post("/transcribe", content=SPEECH, headers=ECHO_HEADERS)
    assert response.status_code == 400
    assert "needs 2 channels" in response.json()["detail"]
    assert backend.samples == []


def test_mono_reports_echo_not_sent(ready_client):
    response = ready_client.post("/transcribe", content=SPEECH, headers={"Content-Type": "audio/wav"})
    assert response.json()["echo"] == NOT_SENT


def test_silence_reports_echo_too(ready_client):
    response = ready_client.post("/transcribe", content=one_second_of_silence(),
                                 headers={"Content-Type": "audio/wav"})
    assert response.json() == {"text": "", "language": None, "ms": response.json()["ms"], "echo": NOT_SENT}
