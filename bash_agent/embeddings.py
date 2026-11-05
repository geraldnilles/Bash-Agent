"""Local embedding backend for the semantic search tool.

This module provides a thin, dependency-light wrapper around the
``egemma2`` Rust implementation of Google's EmbeddingGemma model
(https://huggingface.co/google/embeddinggemma-2).

Design choices
--------------
* **CPU only.** The agent runs inside a bubblewrap sandbox with no GPU
  passthrough, so we always request ``device="cpu"`` from the backend.
* **FP32.** ``precision=None`` maps to float32 in ``egemma2`` ("tf32" and
  "bf16" are CUDA-only knobs). FP32 is the safest, most portable choice
  on CPU and avoids quantisation surprises.
* **Capped at 4 cores.** We pass ``--threads 4 --small-threads 4`` to the
  Rust binary *and* set ``RAYON_NUM_THREADS=4`` (the binary's thread pool
  is Rayon-based) so the embedder never oversubscribes the machine.

Importing this module is cheap: ``egemma2`` and the model are only
touched when an :class:`LocalEmbedder` is actually constructed / used.
"""
import hashlib
import os
import subprocess
import sys
import threading
from typing import Iterable, List, Optional, Sequence, Union

# --- Identifiers / constants ------------------------------------------------

MODEL_REPO = "google/embeddinggemma-2"
#: Bumped whenever the *text fed to the model* changes shape (not just the
#: weights), so cached vectors cannot be silently mixed across formats.
#: v2 = documents embedded as ``title: {title} | text: {content}``.
EMBEDDING_FORMAT_VERSION = 2
#: Model id recorded in the on-disk embeddings DB so a backend/model change
#: invalidates previously stored vectors. The format version is part of the
#: id: vectors indexed before titles existed are incompatible, and comparing
#: this string is what makes `search` re-embed them exactly once.
EMBEDDING_MODEL_ID = f"google/embeddinggemma-2#fmt{EMBEDDING_FORMAT_VERSION}"
#: Directory name used inside the shared models root.
MODEL_DIRNAME = "embeddinggemma-2"
#: Hard cap on worker threads (see module docstring).
DEFAULT_THREADS = 4
#: Files that must be present for a directory to count as a usable model.
_REQUIRED_FILES = ("config.json", "model.safetensors")

#: EmbeddingGemma's document format. The model card
#: (https://huggingface.co/google/embeddinggemma-2) specifies that corpus items
#: are embedded as ``title: {title} | text: {content}`` (use ``title: none``
#: when no title exists). The sentence-transformers ``Document`` prompt in the
#: model config only ever expands to the hardcoded ``title: none | text: ``,
#: so a real title has to be formatted into the input by hand.
DOCUMENT_TEMPLATE = "title: {title} | text: {content}"
#: Placeholder used when a document has no title of its own.
NO_TITLE = "none"


# --- Multimodal support -----------------------------------------------------

#: Image formats the egemma2 vision tower accepts.
IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
)
#: Audio formats embedded natively (egemma2 accepts WAV only).
AUDIO_EXTENSIONS = frozenset({".wav", ".wave"})
#: Audio formats we can transcode to WAV with ffmpeg before embedding.
AUDIO_TRANSCODE_EXTENSIONS = frozenset(
    {".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".opus", ".wma"}
)
#: Video formats (require ffmpeg/ffprobe at embed time).
VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
)
#: Every extension that must be routed through the media (non-text) path.
MEDIA_EXTENSIONS = (
    IMAGE_EXTENSIONS
    | AUDIO_EXTENSIONS
    | AUDIO_TRANSCODE_EXTENSIONS
    | VIDEO_EXTENSIONS
)

#: Modality labels recorded per DB record.
MODALITY_TEXT = "text"
MODALITY_IMAGE = "image"
MODALITY_AUDIO = "audio"
MODALITY_VIDEO = "video"

#: Refuse to embed media files bigger than this (protects the CPU/time budget:
#: images cost ~5-6s and video ~9-10s per file on 4 threads).
MAX_MEDIA_BYTES = 32 * 1024 * 1024
#: Audio longer than this is truncated by egemma2 anyway; convert with a cap.
MAX_AUDIO_SECONDS = 30
#: Timeout (seconds) for a single ffmpeg transcode.
AUDIO_TRANSCODE_TIMEOUT = 120


class ModelNotInstalledError(RuntimeError):
    """Raised when the local embedding model or its runtime is missing."""


# --- Path resolution --------------------------------------------------------

def default_model_dir() -> str:
    """Return the XDG-aware, per-user shared model directory.

    We deliberately put weights under ``~/.local/share`` (shared across all
    projects / checkouts) rather than inside a single repo, so a 1.5 GB
    download only ever happens once per machine.
    """
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )
    return os.path.join(base, "bash-agent", "models", MODEL_DIRNAME)


def model_dir() -> str:
    """Resolve the active model directory.

    Precedence:
      1. ``BASH_AGENT_MODEL_DIR``  (bash-agent specific override)
      2. ``EGEMMA2_MODEL_DIR``     (backend native override)
      3. :func:`default_model_dir`
    """
    override = (
        os.environ.get("BASH_AGENT_MODEL_DIR")
        or os.environ.get("EGEMMA2_MODEL_DIR")
    )
    path = override or default_model_dir()
    return os.path.abspath(os.path.expanduser(path))


def model_available(path: Optional[str] = None) -> bool:
    """Return True iff *path* holds the two essential model files."""
    path = path or model_dir()
    return all(os.path.isfile(os.path.join(path, name)) for name in _REQUIRED_FILES)


def _missing_message(path: str) -> str:
    return (
        "Local embedding model not found at:\n"
        f"    {path}\n"
        "Download it once with:\n"
        "    bagent-download-model\n"
        "(or `python -m bash_agent.install_models`). The model is ~1.5 GB and is\n"
        "shared across projects under ~/.local/share/bash-agent/models.\n"
        "If the `egemma2` runtime itself is missing install the optional extra:\n"
        "    pip install 'bash-agent[local-embeddings]'"
    )


def ensure_model(download: bool = False, model_path: Optional[str] = None) -> str:
    """Return a usable model directory, optionally downloading it.

    Raises :class:`ModelNotInstalledError` with an actionable message when the
    weights are absent and ``download`` is False (or the download fails).
    """
    path = model_path or model_dir()
    if model_available(path):
        return path
    if download:
        # Import lazily to avoid an import cycle (install_models imports us).
        from bash_agent.install_models import download
        try:
            download(model_path=path)
        except ModelNotInstalledError:
            raise
        except Exception as exc:  # pragma: no cover - network/env dependent
            raise ModelNotInstalledError(_missing_message(path)) from exc
        if model_available(path):
            return path
    raise ModelNotInstalledError(_missing_message(path))


def _resolve_auto_download(explicit: bool) -> bool:
    """Combine the explicit flag with the two environment escape hatches.

    ``BASH_AGENT_NO_AUTO_DOWNLOAD=1`` always wins (force OFF); otherwise
    ``BASH_AGENT_AUTO_DOWNLOAD_MODEL=1`` force-enables auto-download with a
    printed notice. Anything else leaves *explicit* untouched.
    """
    if os.environ.get("BASH_AGENT_NO_AUTO_DOWNLOAD") == "1":
        return False
    if os.environ.get("BASH_AGENT_AUTO_DOWNLOAD_MODEL") == "1":
        if not explicit:
            print(
                "BASH_AGENT_AUTO_DOWNLOAD_MODEL=1: the local embedding model "
                "may be downloaded (~1.5 GB) on first use.",
                file=sys.stderr,
            )
        return True
    return explicit


# --- Document formatting ----------------------------------------------------

def format_document(content: str, title: Optional[str] = None) -> str:
    """Format *content* as an EmbeddingGemma document input.

    Returns ``title: {title} | text: {content}`` per the model card, falling
    back to ``title: none`` when *title* is empty. Newlines (and other
    whitespace runs) inside the title are collapsed to single spaces so a
    multi-line title cannot break the ``title: ... | text: ...`` framing.
    """
    clean_title = " ".join(str(title or "").split()) or NO_TITLE
    return DOCUMENT_TEMPLATE.format(title=clean_title, content=content)


# --- Multimodal helpers -----------------------------------------------------

def default_media_cache_dir() -> str:
    """Return the default cache directory for transcoded audio.

    Lives under ``.bash_agent_tmp/`` because that is the only scratch tree the
    agent sandbox guarantees is writable. Resolved relative to the *current*
    working directory at call time (not import time).
    """
    return os.path.abspath(os.path.join(".bash_agent_tmp", "media_cache"))


def modality_for_path(path) -> Optional[str]:
    """Return ``"image"``/``"audio"``/``"video"`` for *path*, else ``None``.

    Dispatch is purely extension-based and case-insensitive. Anything unknown
    (including ``.svg``, which is text) yields ``None`` and is handled by the
    text path. ``.mp3``/``.flac``/... are reported as ``"audio"`` because they
    can be transcoded to WAV before embedding.
    """
    if path is None:
        return None
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix in IMAGE_EXTENSIONS:
        return MODALITY_IMAGE
    if suffix in AUDIO_EXTENSIONS or suffix in AUDIO_TRANSCODE_EXTENSIONS:
        return MODALITY_AUDIO
    if suffix in VIDEO_EXTENSIONS:
        return MODALITY_VIDEO
    return None


def embed_input_for_media(path) -> dict:
    """Return the egemma2 input dict for a media file path.

    The path is made absolute and stringified so it does not depend on the
    caller's cwd. ``egemma2`` dispatches on the *dict key*, which sidesteps the
    trap that a bare ``str`` path is always embedded as TEXT.
    """
    modality = modality_for_path(path)
    if modality is None:
        raise ValueError(
            f"Unsupported media type for {path!r} (extension not recognised)"
        )
    return {modality: os.path.abspath(os.fspath(path))}


def _unlink_quietly(path: str) -> None:
    """Remove *path*, ignoring any error (used to clean partial ffmpeg output)."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _audio_cache_key(src_path, max_seconds: int) -> str:
    """Return a cache key covering the source identity and the truncation cap."""
    st = os.stat(src_path)
    raw = "|".join(
        [
            os.path.abspath(os.fspath(src_path)),
            str(st.st_size),
            str(st.st_mtime_ns),
            str(int(max_seconds)),
        ]
    )
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def transcode_audio_to_wav(
    src_path,
    cache_dir: Optional[str] = None,
    max_seconds: int = MAX_AUDIO_SECONDS,
) -> str:
    """Convert any ffmpeg-readable audio to 16kHz mono PCM-s16le WAV (cached).

    The output is keyed on the source's absolute path, size, mtime and the
    ``max_seconds`` cap, so an unchanged source is only converted once. The
    cached WAV is returned directly on a cache hit.

    Raises :class:`RuntimeError` (with the ffmpeg stderr tail) on any failure,
    or when ``ffmpeg`` is not installed.
    """
    cache_dir = cache_dir or default_media_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)

    try:
        key = _audio_cache_key(src_path, max_seconds)
    except OSError as exc:
        raise RuntimeError(f"Cannot stat audio file {src_path!r}: {exc}") from exc
    out_path = os.path.join(cache_dir, f"{key}.wav")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
        return out_path

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-i", os.fspath(src_path),
        "-t", str(int(max_seconds)),
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        out_path,
    ]
    try:
        result = subprocess.run(
            cmd,
            # ffmpeg only reads stdin for interactive commands, which a batch
            # transcode never needs; detaching it (equivalent to ffmpeg's own
            # ``-nostdin``) also stops it consuming the parent's terminal input.
            # ``capture_output`` redirects only stdout/stderr, hence the
            # explicit DEVNULL. The actual safety net against a wedged ffmpeg is
            # ``timeout=AUDIO_TRANSCODE_TIMEOUT`` plus the partial-file cleanup
            # below -- not this guard.
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=AUDIO_TRANSCODE_TIMEOUT,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffmpeg is required to embed non-WAV audio but was not found on "
            "PATH. Install ffmpeg, or pass --no-audio-transcode / --no-media."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        _unlink_quietly(out_path)
        raise RuntimeError(
            f"ffmpeg timed out after {AUDIO_TRANSCODE_TIMEOUT}s converting "
            f"{src_path!r}"
        ) from exc

    if result.returncode != 0:
        _unlink_quietly(out_path)
        tail = " | ".join((result.stderr or "").strip().splitlines()[-5:])
        raise RuntimeError(f"ffmpeg failed converting {src_path!r}: {tail}")

    if not (os.path.isfile(out_path) and os.path.getsize(out_path) > 0):
        _unlink_quietly(out_path)
        raise RuntimeError(f"ffmpeg produced no audio for {src_path!r}")
    return out_path


# --- Embedder ---------------------------------------------------------------

class LocalEmbedder:
    """Thin context-manager wrapper around ``egemma2.Egemma2``.

    The heavy subprocess is spawned lazily on first :meth:`embed` call so that
    merely constructing this object (e.g. in tests) costs nothing.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        threads: int = DEFAULT_THREADS,
        max_tokens: int = 2048,
        auto_download: bool = False,
        media_cache_dir: Optional[str] = None,
    ) -> None:
        self.threads = max(1, int(threads))
        self.max_tokens = int(max_tokens)
        # Where transcoded audio clips are cached. ``None`` -> the runtime
        # default (``<cwd>/.bash_agent_tmp/media_cache``), resolved eagerly so a
        # later chdir cannot move it.
        self.media_cache_dir = (
            os.path.abspath(os.fspath(media_cache_dir))
            if media_cache_dir is not None
            else default_media_cache_dir()
        )
        # Downloading the ~1.5 GB weights is an INSTALL-time concern
        # (`bagent-download-model`, run by install.sh). We therefore default to
        # NO auto-download so a plain `search` invocation can never block on a
        # huge network fetch (which would blow the agent's 60s command budget
        # and, in the read-only sandbox, could not even write to $HOME).
        #
        # Escape hatches, in priority order:
        #   BASH_AGENT_NO_AUTO_DOWNLOAD=1  -> force OFF (wins over the opt-in)
        #   BASH_AGENT_AUTO_DOWNLOAD_MODEL=1 -> opt IN to first-use download
        auto_download = _resolve_auto_download(auto_download)
        self.auto_download = auto_download
        self.model_path = ensure_model(download=auto_download, model_path=model_path)
        self._model = None
        self._lock = threading.Lock()

        # Force the environment BEFORE the backend spawns its subprocess.
        os.environ["RAYON_NUM_THREADS"] = str(self.threads)
        os.environ["EGEMMA2_MODEL_DIR"] = self.model_path
        # Weights are already on disk; keep the backend fully offline so it
        # never surprises us with a network call at query time.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    # -- underlying model (lazy) --------------------------------------------
    @property
    def model(self):
        """Construct (once) and return the underlying ``Egemma2`` instance."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from egemma2 import Egemma2
                    except ImportError as exc:
                        raise ModelNotInstalledError(
                            "The `egemma2` runtime is not installed.\n"
                            "Install the optional extra with:\n"
                            "    pip install 'bash-agent[local-embeddings]'\n"
                            "or directly with `pip install egemma2`."
                        ) from exc
                    self._model = Egemma2(
                        model_dir=self.model_path,
                        device="cpu",
                        precision=None,  # None => FP32
                        max_tokens=self.max_tokens,
                        args=[
                            "--threads", str(self.threads),
                            "--small-threads", str(self.threads),
                        ],
                    )
        return self._model

    # -- context-manager protocol -------------------------------------------
    def __enter__(self) -> "LocalEmbedder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Release the underlying subprocess. Idempotent; never raises."""
        model, self._model = self._model, None
        if model is not None:
            try:
                model.close()
            except Exception:
                pass

    # -- embedding -----------------------------------------------------------
    def embed(
        self,
        texts: Union[
            str,
            os.PathLike,
            dict,
            Sequence[Union[str, os.PathLike, dict]],
        ],
        prompt_name: Optional[str] = None,
    ) -> List[List[float]]:
        """Embed one or more inputs, returning a list of float vectors.

        *texts* may be a plain string (embedded as TEXT), a single
        :class:`os.PathLike` or media dict, or a sequence mixing all three.
        Paths and dicts are passed through to the backend **unconverted** so
        egemma2 can dispatch them by extension / dict key; wrapping a path in
        ``str`` would silently embed the filename as text instead.
        """
        if isinstance(texts, str):
            batch: List[object] = [texts]
        elif isinstance(texts, (os.PathLike, dict)):
            batch = [texts]
        else:
            batch = list(texts)
        if not batch:
            return []
        vectors = self.model.embed(batch, prompt_name=prompt_name)
        return [list(map(float, vec)) for vec in vectors]

    def embed_media(
        self,
        paths: Sequence[os.PathLike],
        transcode_audio: bool = True,
    ) -> List[List[float]]:
        """Embed media files (image/audio/video) with **no** prompt applied.

        The model card prescribes text prompts only; applying one to a media
        input measurably shifts the vector away from the shared space (cosine
        ~0.93 for an image with vs. without the ``Document`` prompt), so media
        vectors are always computed with ``prompt_name=None``.

        Non-WAV audio is transcoded to WAV first (unless *transcode_audio* is
        false, in which case it is skipped silently). Files above
        :data:`MAX_MEDIA_BYTES` raise :class:`ValueError`.
        """
        if isinstance(paths, (str, os.PathLike)):
            path_list: List[object] = [paths]
        else:
            path_list = list(paths)

        items: List[dict] = []
        for path in path_list:
            modality = modality_for_path(path)
            if modality is None:
                raise ValueError(
                    f"Unsupported media type for {path!r} "
                    "(extension not recognised)"
                )
            full = os.path.abspath(os.fspath(path))
            try:
                size = os.path.getsize(full)
            except OSError as exc:
                raise RuntimeError(f"Cannot stat media file {full!r}: {exc}") from exc
            if size > MAX_MEDIA_BYTES:
                raise ValueError(
                    f"Media file too large to embed: {full} "
                    f"({size} bytes > {MAX_MEDIA_BYTES} byte cap)"
                )

            suffix = os.path.splitext(full)[1].lower()
            if modality == MODALITY_AUDIO and suffix not in AUDIO_EXTENSIONS:
                if not transcode_audio:
                    continue
                full = transcode_audio_to_wav(full, self.media_cache_dir)

            items.append({modality: full})

        if not items:
            return []
        vectors = self.model.embed(items, prompt_name=None)
        return [list(map(float, vec)) for vec in vectors]

    def embed_documents(
        self,
        texts: Union[str, Sequence[str]],
        titles: Optional[Union[str, Sequence[str]]] = None,
    ) -> List[List[float]]:
        """Embed corpus documents (index-time) using the ``Document`` format.

        Each input is formatted as ``title: {title} | text: {content}`` and
        embedded *without* a ``prompt_name``: the ``Document`` prompt in the
        model config is a hardcoded ``title: none | text: `` prefix, so passing
        it here as well would yield ``title: none | text: title: X | text: ...``
        (a double prefix that all but discards the title). Formatting the
        prefix ourselves is what the model card prescribes for titled
        documents.

        ``titles`` may be a single string (broadcast to every text) or a
        sequence matching ``texts``. Missing/empty titles become ``none``,
        which reproduces the stock ``Document`` prompt exactly.
        """
        if isinstance(texts, str):
            contents = [texts]
        else:
            contents = list(texts)

        if titles is None:
            title_list: List[Optional[str]] = [None] * len(contents)
        elif isinstance(titles, str):
            title_list = [titles] * len(contents)
        else:
            title_list = list(titles)
            if len(title_list) != len(contents):
                raise ValueError(
                    "titles must match texts in length "
                    f"(got {len(title_list)} titles for {len(contents)} texts)"
                )

        documents = [
            format_document(content, title)
            for content, title in zip(contents, title_list)
        ]
        return self.embed(documents, prompt_name=None)

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query using the ``SearchQuery`` prompt."""
        return self.embed([text], prompt_name="SearchQuery")[0]


# --- Process-wide singleton -------------------------------------------------

_EMBEDDER: Optional[LocalEmbedder] = None
_EMBEDDER_LOCK = threading.Lock()


def get_embedder(**kwargs) -> LocalEmbedder:
    """Return a process-wide cached :class:`LocalEmbedder`.

    Repeated calls reuse the same backend subprocess so a single CLI run
    only pays the model load cost once.  Extra kwargs are only honoured on
    the first call (subsequent calls return the cached instance).

    By default the model is **not** auto-downloaded: weights are expected to
    have been fetched at install time via ``bagent-download-model``. If they
    are missing, :class:`ModelNotInstalledError` is raised with instructions.
    Set the ``BASH_AGENT_AUTO_DOWNLOAD_MODEL=1`` environment variable to opt
    into a first-use download instead.
    """
    global _EMBEDDER
    if _EMBEDDER is None:
        with _EMBEDDER_LOCK:
            if _EMBEDDER is None:
                _EMBEDDER = LocalEmbedder(**kwargs)
    return _EMBEDDER


def reset_embedder() -> None:
    """Close and forget the cached singleton (used by tests)."""
    global _EMBEDDER
    with _EMBEDDER_LOCK:
        if _EMBEDDER is not None:
            _EMBEDDER.close()
        _EMBEDDER = None
