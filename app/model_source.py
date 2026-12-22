"""Where the whisper model is loaded from: always a directory on this Mac.

mlx-whisper accepts a Hugging Face repo id, but then calls
`huggingface_hub.snapshot_download` on every load - which asks huggingface.co
for the latest revision each time, even when the model is cached. So the
server resolves the model to its local snapshot directory first and hands
mlx-whisper only that path. The network is used only when the model is not
on disk yet, which `scripts/install.sh` takes care of once:

    python -m app.model_source [REPO]    download REPO (default: the default model) and print its path
"""

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import huggingface_hub
from huggingface_hub import constants as hf_constants
from huggingface_hub.errors import LocalEntryNotFoundError

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"

# mlx-whisper reads config.json plus one of these weight files.
_WEIGHT_FILES = ("weights.safetensors", "weights.npz")

log = logging.getLogger(__name__)


def looks_like_path(repo_or_path: str) -> bool:
    """A filesystem path rather than a Hugging Face repo id ("org/name")."""
    return repo_or_path.startswith(("/", "~", "./", "../")) or repo_or_path in (".", "..")


@dataclass(frozen=True)
class ModelSource:
    kind: Literal["local", "download"]
    value: str

    @classmethod
    def local(cls, path: str) -> "ModelSource":
        return cls("local", path)

    @classmethod
    def download(cls, repo: str) -> "ModelSource":
        return cls("download", repo)

    @classmethod
    def resolve(
        cls, repo_or_path: str, is_local_dir: bool, cached_path: Optional[str]
    ) -> "ModelSource":
        """Decide where to load from. Pure: the caller does the disk lookups.

        repo_or_path  WHISPER_MODEL: a repo id or a model directory
        is_local_dir  repo_or_path is an existing directory
        cached_path   the complete cached snapshot of the repo, if any
        """
        if is_local_dir:
            return cls.local(repo_or_path)
        if looks_like_path(repo_or_path):
            raise FileNotFoundError(f"model directory not found: {repo_or_path}")
        if cached_path is not None:
            return cls.local(cached_path)
        return cls.download(repo_or_path)


def cached_snapshot(repo: str) -> Optional[str]:
    """The cached snapshot directory of `repo`, without any network access."""
    try:
        path = huggingface_hub.snapshot_download(repo_id=repo, local_files_only=True)
    except LocalEntryNotFoundError:
        return None
    snapshot = Path(path)
    # An interrupted download can leave a snapshot without its weights.
    if not (snapshot / "config.json").is_file():
        return None
    if not any((snapshot / name).is_file() for name in _WEIGHT_FILES):
        return None
    return str(snapshot)


def local_model_path(repo_or_path: str) -> str:
    """Return a model directory for mlx-whisper; downloads only if not cached."""
    candidate = Path(repo_or_path).expanduser()
    is_local_dir = candidate.is_dir()
    cached = None
    if not is_local_dir and not looks_like_path(repo_or_path):
        cached = cached_snapshot(repo_or_path)
    source = ModelSource.resolve(
        str(candidate) if is_local_dir else repo_or_path, is_local_dir, cached
    )
    if source.kind == "local":
        return source.value
    if hf_constants.HF_HUB_OFFLINE:
        raise RuntimeError(
            f"model {source.value} is not downloaded and HF_HUB_OFFLINE is set; "
            "run scripts/install.sh to download it"
        )
    log.info("downloading %s", source.value)
    return huggingface_hub.snapshot_download(repo_id=source.value)


if __name__ == "__main__":
    print(local_model_path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL))
