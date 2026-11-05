"""One-time downloader for the local embedding model weights.

Run either as a console script::

    bagent-download-model

or as a module::

    python -m bash_agent.install_models --check

The weights (~1.5 GB) are fetched once into a shared, per-user directory
(``~/.local/share/bash-agent/models/embeddinggemma-2`` by default, honouring
``XDG_DATA_HOME`` / ``BASH_AGENT_MODEL_DIR``) so every project on the machine
reuses the same copy.
"""
import argparse
import os
import sys
from typing import Optional

from bash_agent import embeddings

#: Files the Rust binary needs. Downloading only these keeps it to ~1.5 GB
#: (vs. pulling every auxiliary artefact in the repo).
_ALLOW_PATTERNS = ["*.json", "*.jinja", "model.safetensors"]


def download(
    model_path: Optional[str] = None,
    revision: Optional[str] = None,
    force: bool = False,
) -> str:
    """Download the model weights into *model_path* and return that path.

    Short-circuits (cheaply) when the model is already present unless *force*
    is set.  Uses ``huggingface_hub.snapshot_download`` with ``local_dir=`` so
    the files land as a plain directory tree (what ``--model-dir`` expects)
    rather than a symlinked cache snapshot.
    """
    dest = os.path.abspath(os.path.expanduser(model_path or embeddings.default_model_dir()))

    if not force and embeddings.model_available(dest):
        print(f"Embedding model already installed at: {dest}")
        return dest

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - env dependent
        raise embeddings.ModelNotInstalledError(
            "huggingface_hub is required to download the embedding model.\n"
            "Install the optional extra with:\n"
            "    pip install 'bash-agent[local-embeddings]'"
        ) from exc

    os.makedirs(dest, exist_ok=True)
    print(f"Downloading {embeddings.MODEL_REPO} -> {dest} (~1.5 GB, one time)...")
    snapshot_download(
        repo_id=embeddings.MODEL_REPO,
        revision=revision,
        local_dir=dest,
        allow_patterns=_ALLOW_PATTERNS,
    )

    if not embeddings.model_available(dest):
        raise embeddings.ModelNotInstalledError(
            f"Download finished but the model looks incomplete at: {dest}\n"
            "Expected config.json and model.safetensors to be present."
        )

    print(f"Embedding model installed at: {dest}")
    print("It is shared across all projects; re-running this command is a no-op.")
    return dest


def main(argv: Optional[list] = None) -> int:
    """CLI entry point. Returns a process exit code (no bare sys.exit)."""
    parser = argparse.ArgumentParser(
        prog="bagent-download-model",
        description="Download the local embedding model weights (one time, ~1.5 GB).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Target directory (default: the shared per-user data dir).",
    )
    parser.add_argument("--revision", default=None, help="HuggingFace revision to fetch.")
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if already present."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only report whether the model is installed (exit 0 if yes, 1 if no).",
    )
    args = parser.parse_args(argv)

    dest = os.path.abspath(
        os.path.expanduser(args.model_dir or embeddings.model_dir())
    )

    if args.check:
        if embeddings.model_available(dest):
            print(f"Embedding model installed at: {dest}")
            return 0
        print(f"Embedding model NOT installed at: {dest}")
        print("Run `bagent-download-model` to fetch it (~1.5 GB, one time).")
        return 1

    try:
        download(model_path=dest, revision=args.revision, force=args.force)
    except embeddings.ModelNotInstalledError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
