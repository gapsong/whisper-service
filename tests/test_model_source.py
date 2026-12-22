"""Model resolution: a cached or local model never needs the network."""

import huggingface_hub
import pytest
from huggingface_hub import constants as hf_constants
from huggingface_hub.errors import LocalEntryNotFoundError

from app import model_source
from app.model_source import ModelSource, local_model_path
from tests.test_mlx_backend_offline import REPO, make_cached_model

SNAPSHOT = "/cache/models--mlx-community--whisper-large-v3-turbo/snapshots/abc"


@pytest.mark.parametrize(
    "repo_or_path, is_local_dir, cached_path, expected",
    [
        # installed: the cached snapshot, no network
        (REPO, False, SNAPSHOT, ModelSource.local(SNAPSHOT)),
        # first install: download once
        (REPO, False, None, ModelSource.download(REPO)),
        # WHISPER_MODEL set to a model directory
        ("/models/whisper", True, None, ModelSource.local("/models/whisper")),
        # a repo id that happens to be a directory under the working directory
        ("mlx-community/whisper-tiny", True, SNAPSHOT, ModelSource.local("mlx-community/whisper-tiny")),
        # another repo via WHISPER_MODEL, cached or not
        ("mlx-community/whisper-tiny", False, SNAPSHOT, ModelSource.local(SNAPSHOT)),
        ("mlx-community/whisper-tiny", False, None, ModelSource.download("mlx-community/whisper-tiny")),
    ],
)
def test_resolve(repo_or_path, is_local_dir, cached_path, expected):
    assert ModelSource.resolve(repo_or_path, is_local_dir, cached_path) == expected


@pytest.mark.parametrize("missing", ["/models/missing", "~/models/missing", "./missing", "../missing"])
def test_resolve_rejects_a_missing_directory(missing):
    # A path is never sent to Hugging Face as if it were a repo id.
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        ModelSource.resolve(missing, False, None)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A temporary HF cache; online downloads are recorded instead of made."""
    cache = tmp_path / "hub"
    cache.mkdir()
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    real = huggingface_hub.snapshot_download
    downloads = []

    def snapshot_download(repo_id, local_files_only=False, **kwargs):
        if local_files_only:
            return real(repo_id=repo_id, local_files_only=True, **kwargs)
        downloads.append(repo_id)
        return str(make_cached_model(cache, repo_id))

    monkeypatch.setattr(model_source.huggingface_hub, "snapshot_download", snapshot_download)
    return cache, downloads


def test_cached_model_is_used_without_download(hub):
    cache, downloads = hub
    snapshot = make_cached_model(cache)
    assert local_model_path(REPO) == str(snapshot)
    assert downloads == []


def test_missing_model_is_downloaded_once(hub):
    cache, downloads = hub
    first = local_model_path(REPO)
    second = local_model_path(REPO)
    assert first == second
    assert downloads == [REPO]


def test_incomplete_snapshot_is_downloaded_again(hub):
    cache, downloads = hub
    make_cached_model(cache, complete=False)  # e.g. download interrupted
    local_model_path(REPO)
    assert downloads == [REPO]


def test_offline_without_model_says_how_to_fix(hub, monkeypatch):
    _cache, downloads = hub
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(RuntimeError, match="scripts/install.sh"):
        local_model_path(REPO)
    assert downloads == []


def test_local_directory_never_asks_the_hub(tmp_path, monkeypatch):
    def no_hub(*args, **kwargs):
        raise AssertionError("Hugging Face must not be asked for a local directory")

    monkeypatch.setattr(model_source.huggingface_hub, "snapshot_download", no_hub)
    model_dir = tmp_path / "whisper"
    model_dir.mkdir()
    assert local_model_path(str(model_dir)) == str(model_dir)


def test_home_relative_directory_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "whisper").mkdir()
    assert local_model_path("~/whisper") == str(tmp_path / "whisper")


def test_uncached_lookup_raises_local_entry_not_found(hub):
    # The contract cached_snapshot relies on in huggingface_hub.
    with pytest.raises(LocalEntryNotFoundError):
        huggingface_hub.snapshot_download(repo_id=REPO, local_files_only=True)
