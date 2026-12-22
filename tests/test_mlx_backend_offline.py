"""After install the model is in the Hugging Face cache, and loading it must
not touch the network - not at start, and not again after an idle unload.

MLX only runs on Apple Silicon, so `mlx` and `mlx_whisper` are replaced by
small stand-ins. The stand-in loader does what mlx_whisper 0.4.3 does in
`load_models.load_model`: a path that exists is read from disk, anything else
goes through `huggingface_hub.snapshot_download(repo_id=...)`. The Hugging Face
library itself is real; only the sockets are blocked, and every attempt to
open one is recorded.
"""

import importlib
import socket
import sys
import types
from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub import constants as hf_constants

REPO = "mlx-community/whisper-large-v3-turbo"


def make_cached_model(cache_dir: Path, repo: str = REPO, complete: bool = True) -> Path:
    """Lay out a model the way huggingface_hub caches it after a download."""
    commit = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
    repo_dir = cache_dir / ("models--" + repo.replace("/", "--"))
    (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "refs" / "main").write_text(commit)
    snapshot = repo_dir / "snapshots" / commit
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "weights.safetensors").write_bytes(b"weights")
    if complete:
        (snapshot / "config.json").write_text("{}")
    return snapshot


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    cache.mkdir()
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    return cache


@pytest.fixture
def network_attempts(monkeypatch):
    """Block all outgoing connections and record every attempt."""
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args[:2])
        raise OSError("network blocked by test")

    def refuse_connect(self, address):
        attempts.append(address)
        raise OSError("network blocked by test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse_connect)
    return attempts


@pytest.fixture
def fake_mlx(monkeypatch):
    """Stand-ins for mlx and mlx_whisper; returns the paths whisper loaded from."""
    loaded = []

    class ModelHolder:
        model = None
        model_path = None

        @classmethod
        def get_model(cls, path_or_hf_repo, dtype):
            if cls.model is None or path_or_hf_repo != cls.model_path:
                model_path = Path(path_or_hf_repo)
                if not model_path.exists():
                    model_path = Path(huggingface_hub.snapshot_download(repo_id=path_or_hf_repo))
                loaded.append(model_path)
                cls.model = object()
                cls.model_path = path_or_hf_repo
            return cls.model

    def transcribe(samples, path_or_hf_repo, **kwargs):
        ModelHolder.get_model(path_or_hf_repo, None)
        return {"text": "", "language": kwargs.get("language")}

    mlx = types.ModuleType("mlx")
    mlx_core = types.ModuleType("mlx.core")
    mlx_core.float16 = "float16"
    mlx_core.clear_cache = lambda: None
    mlx.core = mlx_core
    mlx_whisper = types.ModuleType("mlx_whisper")
    mlx_whisper.transcribe = transcribe
    mlx_whisper_transcribe = types.ModuleType("mlx_whisper.transcribe")
    mlx_whisper_transcribe.ModelHolder = ModelHolder

    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)
    monkeypatch.setitem(sys.modules, "mlx_whisper", mlx_whisper)
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", mlx_whisper_transcribe)
    monkeypatch.delitem(sys.modules, "app.mlx_backend", raising=False)
    return loaded


def test_cached_model_loads_and_reloads_without_network(hf_cache, network_attempts, fake_mlx):
    snapshot = make_cached_model(hf_cache)
    backend = importlib.import_module("app.mlx_backend").MlxWhisperBackend(REPO)

    backend.load()
    backend.unload()
    backend.load()  # the reload after the 30-minute idle unload

    assert network_attempts == []
    assert fake_mlx == [snapshot, snapshot]
