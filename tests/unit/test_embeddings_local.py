"""Hermetic unit tests for the LOCAL embedding backend (no model, no network).

Everything here fakes the `egemma2` runtime and the weights directory so the
suite stays fast and independent of cwd / $HOME.
"""
import os
import sys
import types

import pytest

from bash_agent import embeddings, install_models


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_fake_model_dir(path):
    """Create a dir that *looks like* an installed model."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"\0")
    return path


class FakeEgemma2:
    """Drop-in stub recording how the backend was constructed."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.embed_calls = []
        self.closed = False
        FakeEgemma2.instances.append(self)

    def embed(self, texts, prompt_name=None, **kwargs):
        # Record the RAW items exactly as the backend received them, so tests
        # can assert that Paths/dicts were NOT stringified before dispatch.
        raw = list(texts)
        self.embed_calls.append((raw, prompt_name))
        self.embed_kwargs = kwargs
        # 3-dim vectors, deterministic, so tests can assert on output shape.
        return [[0.1, 0.2, 0.3] for _ in raw]

    def close(self):
        self.closed = True


@pytest.fixture
def fake_egemma2(monkeypatch):
    """Inject a fake `egemma2` module and guarantee a clean singleton."""
    mod = types.ModuleType("egemma2")
    mod.Egemma2 = FakeEgemma2
    monkeypatch.setitem(sys.modules, "egemma2", mod)
    FakeEgemma2.instances = []
    embeddings.reset_embedder()
    yield mod
    embeddings.reset_embedder()


@pytest.fixture
def clean_env(monkeypatch):
    """Remove every env var that influences path / download resolution."""
    for var in (
        "BASH_AGENT_MODEL_DIR",
        "EGEMMA2_MODEL_DIR",
        "XDG_DATA_HOME",
        "BASH_AGENT_NO_AUTO_DOWNLOAD",
        "BASH_AGENT_AUTO_DOWNLOAD_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def model_dir_env(tmp_path, monkeypatch):
    """Point BASH_AGENT_MODEL_DIR at a real-looking fake model dir."""
    d = make_fake_model_dir(tmp_path / "embeddinggemma-2")
    monkeypatch.setenv("BASH_AGENT_MODEL_DIR", str(d))
    return d


# --------------------------------------------------------------------------- #
# 1. model_dir() precedence
# --------------------------------------------------------------------------- #
def test_model_dir_default_honours_xdg(clean_env, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", "/custom/data")
    expected = os.path.join("/custom/data", "bash-agent", "models", "embeddinggemma-2")
    assert embeddings.model_dir() == expected


def test_model_dir_egemma2_override(clean_env, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", "/custom/data")
    monkeypatch.setenv("EGEMMA2_MODEL_DIR", "/from/egemma2")
    assert embeddings.model_dir() == "/from/egemma2"


def test_model_dir_bash_agent_override_wins(clean_env, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", "/custom/data")
    monkeypatch.setenv("EGEMMA2_MODEL_DIR", "/from/egemma2")
    monkeypatch.setenv("BASH_AGENT_MODEL_DIR", "/from/bash-agent")
    assert embeddings.model_dir() == "/from/bash-agent"


# --------------------------------------------------------------------------- #
# 2. model_available(): BOTH files required
# --------------------------------------------------------------------------- #
def test_model_available_requires_both_files(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    assert embeddings.model_available(str(d)) is False  # 0 files

    (d / "config.json").write_text("{}")
    assert embeddings.model_available(str(d)) is False  # 1 file

    (d / "model.safetensors").write_bytes(b"x")
    assert embeddings.model_available(str(d)) is True  # 2 files


# --------------------------------------------------------------------------- #
# 3. ensure_model(download=False) raises with actionable message
# --------------------------------------------------------------------------- #
def test_ensure_model_raises_with_hint(clean_env, monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("BASH_AGENT_MODEL_DIR", str(empty))
    with pytest.raises(embeddings.ModelNotInstalledError) as exc:
        embeddings.ensure_model(download=False)
    assert "bagent-download-model" in str(exc.value)


# --------------------------------------------------------------------------- #
# 4. Construction does not import egemma2 (lazy)
# --------------------------------------------------------------------------- #
def test_construction_is_lazy(clean_env, model_dir_env, monkeypatch):
    # Belt and braces: make sure the real/fake module is absent.
    monkeypatch.delitem(sys.modules, "egemma2", raising=False)
    emb = embeddings.LocalEmbedder()
    assert "egemma2" not in sys.modules, "egemma2 must not be imported on construction"
    emb.close()


# --------------------------------------------------------------------------- #
# 5. Spawned backend kwargs + RAYON_NUM_THREADS
# --------------------------------------------------------------------------- #
def test_backend_kwargs_and_env(clean_env, model_dir_env, fake_egemma2, monkeypatch):
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    emb = embeddings.LocalEmbedder()
    # Import happens lazily on first embed.
    emb.embed_documents(["hello"])

    assert len(FakeEgemma2.instances) == 1
    inst = FakeEgemma2.instances[0]
    kw = inst.kwargs
    assert kw["device"] == "cpu"
    assert kw["precision"] is None  # None => FP32
    assert os.path.abspath(kw["model_dir"]) == os.path.abspath(str(model_dir_env))
    assert "--threads" in kw["args"] and "4" in kw["args"]
    assert "--small-threads" in kw["args"]
    assert os.environ["RAYON_NUM_THREADS"] == "4"
    emb.close()


# --------------------------------------------------------------------------- #
# 6. Singleton reuse + reset
# --------------------------------------------------------------------------- #
def test_get_embedder_singleton_and_reset(clean_env, model_dir_env, fake_egemma2):
    a = embeddings.get_embedder()
    b = embeddings.get_embedder()
    assert a is b
    embeddings.reset_embedder()
    c = embeddings.get_embedder()
    assert c is not a


# --------------------------------------------------------------------------- #
# 7. embed(str) wraps into a 1-element batch
# --------------------------------------------------------------------------- #
def test_embed_single_string_wraps(clean_env, model_dir_env, fake_egemma2):
    emb = embeddings.LocalEmbedder()
    out = emb.embed("single string")
    inst = FakeEgemma2.instances[0]
    texts, _prompt = inst.embed_calls[0]
    assert isinstance(texts, list) and len(texts) == 1
    assert out == [[0.1, 0.2, 0.3]]
    assert all(isinstance(x, float) for x in out[0])
    emb.close()



# --------------------------------------------------------------------------- #
# 8. Document formatting: `title: {title} | text: {content}` (model card)
# --------------------------------------------------------------------------- #
def test_format_document_with_and_without_title():
    assert embeddings.format_document("body", "pkg/mod.py") == (
        "title: pkg/mod.py | text: body"
    )
    # No title -> the model card's documented placeholder.
    assert embeddings.format_document("body") == "title: none | text: body"
    assert embeddings.format_document("body", "") == "title: none | text: body"
    assert embeddings.format_document("body", "   ") == "title: none | text: body"


def test_format_document_collapses_title_whitespace():
    # A newline in the title must not break the `title: ... | text: ...` frame.
    assert embeddings.format_document("body", "a\nb\t c") == (
        "title: a b c | text: body"
    )


def test_embed_documents_includes_title_prefix(
    clean_env, model_dir_env, fake_egemma2
):
    emb = embeddings.LocalEmbedder()
    emb.embed_documents(["alpha", "beta"], titles=["one.py", "two.py"])
    inst = FakeEgemma2.instances[0]
    texts, prompt_name = inst.embed_calls[0]
    assert texts == [
        "title: one.py | text: alpha",
        "title: two.py | text: beta",
    ]
    # The prefix is ours; passing prompt_name="Document" would add a SECOND
    # hardcoded `title: none | text: ` prefix and bury the real title.
    assert prompt_name is None
    emb.close()


def test_embed_documents_without_titles_matches_document_prompt(
    clean_env, model_dir_env, fake_egemma2
):
    emb = embeddings.LocalEmbedder()
    emb.embed_documents(["alpha"])
    inst = FakeEgemma2.instances[0]
    texts, _ = inst.embed_calls[0]
    # Escaping reproduces the stock `Document` prompt exactly.
    assert texts == ["title: none | text: alpha"]
    emb.close()


def test_embed_documents_scalar_title_broadcasts(
    clean_env, model_dir_env, fake_egemma2
):
    emb = embeddings.LocalEmbedder()
    emb.embed_documents(["a", "b"], titles="same.txt")
    inst = FakeEgemma2.instances[0]
    texts, _ = inst.embed_calls[0]
    assert texts == [
        "title: same.txt | text: a",
        "title: same.txt | text: b",
    ]
    emb.close()


def test_embed_documents_length_mismatch_raises(
    clean_env, model_dir_env, fake_egemma2
):
    emb = embeddings.LocalEmbedder()
    with pytest.raises(ValueError, match="titles must match texts"):
        emb.embed_documents(["a", "b"], titles=["only-one"])
    emb.close()


# --------------------------------------------------------------------------- #
# 9. The format change invalidates pre-existing cached vectors
# --------------------------------------------------------------------------- #
def test_model_id_encodes_format_version():
    # `search` compares the stored `_model` string against this id to decide
    # whether to re-embed. Pre-title vectors were stored under the bare repo
    # id, so the format version MUST be part of the string or stale vectors
    # (embedded without titles) would be silently mixed with new ones.
    assert "google/embeddinggemma-2" in embeddings.EMBEDDING_MODEL_ID
    assert embeddings.EMBEDDING_MODEL_ID != "google/embeddinggemma-2"
    assert "fmt2" in embeddings.EMBEDDING_MODEL_ID

# --------------------------------------------------------------------------- #
# 10. install_models.download short-circuits when model present
# --------------------------------------------------------------------------- #
def test_download_short_circuits_when_present(tmp_path, monkeypatch):
    d = make_fake_model_dir(tmp_path / "m")
    monkeypatch.setattr(embeddings, "model_available", lambda *a, **k: True)

    import huggingface_hub

    def _boom(*a, **k):  # pragma: no cover - must never run
        raise AssertionError("snapshot_download must not be called")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _boom)

    result = install_models.download(model_path=str(d))
    assert os.path.abspath(result) == os.path.abspath(str(d))


# --------------------------------------------------------------------------- #
# 11. modality_for_path(): extension-based, case-insensitive dispatch
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name, expected",
    [
        ("a.png", "image"),
        ("a.JPG", "image"),
        ("a.jpeg", "image"),
        ("a.webp", "image"),
        ("a.gif", "image"),
        ("a.bmp", "image"),
        ("a.tif", "image"),
        ("a.tiff", "image"),
        ("a.wav", "audio"),
        ("a.WAVE", "audio"),
        ("a.mp3", "audio"),
        ("a.flac", "audio"),
        ("a.ogg", "audio"),
        ("a.oga", "audio"),
        ("a.m4a", "audio"),
        ("a.aac", "audio"),
        ("a.opus", "audio"),
        ("a.wma", "audio"),
        ("a.mp4", "video"),
        ("a.mov", "video"),
        ("a.mkv", "video"),
        ("a.webm", "video"),
        ("a.avi", "video"),
        ("a.m4v", "video"),
        # Unknown / text-like extensions are NOT media.
        ("a.txt", None),
        ("a.py", None),
        ("a.svg", None),  # svg is text, not raster image
        ("noext", None),
    ],
)
def test_modality_for_path(name, expected):
    assert embeddings.modality_for_path(name) == expected


def test_modality_for_path_uppercase_extension():
    assert embeddings.modality_for_path("PHOTO.PNG") == "image"
    assert embeddings.modality_for_path("Song.Mp3") == "audio"


def test_modality_for_path_accepts_pathlike(tmp_path):
    p = tmp_path / "clip.MP4"
    assert embeddings.modality_for_path(p) == "video"


def test_modality_for_path_none_input():
    assert embeddings.modality_for_path(None) is None


# --------------------------------------------------------------------------- #
# 12. embed_input_for_media(): abspath dict, ValueError for unknown
# --------------------------------------------------------------------------- #
def test_embed_input_for_media_dispatch(tmp_path):
    img = tmp_path / "pic.png"
    aud = tmp_path / "clip.wav"
    vid = tmp_path / "movie.mp4"
    for path in (img, aud, vid):
        path.write_bytes(b"\0")

    assert embeddings.embed_input_for_media(img) == {
        "image": os.path.abspath(str(img))
    }
    assert embeddings.embed_input_for_media(str(aud)) == {
        "audio": os.path.abspath(str(aud))
    }
    assert embeddings.embed_input_for_media(vid) == {
        "video": os.path.abspath(str(vid))
    }


def test_embed_input_for_media_unknown_raises():
    with pytest.raises(ValueError):
        embeddings.embed_input_for_media("notes.txt")


# --------------------------------------------------------------------------- #
# 13. embed(): Path / dict / mixed batches reach the backend unconverted
# --------------------------------------------------------------------------- #
def test_embed_accepts_single_path_unconverted(
    clean_env, model_dir_env, fake_egemma2, tmp_path
):
    p = tmp_path / "pic.png"
    p.write_bytes(b"\0")
    emb = embeddings.LocalEmbedder()
    emb.embed(p)
    texts, prompt_name = FakeEgemma2.instances[0].embed_calls[0]
    assert len(texts) == 1
    # The RAW Path object must arrive — not str(p) — or egemma2 would embed
    # the filename as TEXT.
    assert texts[0] is p  # exact same object, not a str/Path round-trip
    assert prompt_name is None
    emb.close()


def test_embed_mixed_sequence_unconverted(
    clean_env, model_dir_env, fake_egemma2, tmp_path
):
    p = tmp_path / "clip.wav"
    p.write_bytes(b"\0")
    media_dict = {"image": "/abs/other.png"}
    emb = embeddings.LocalEmbedder()
    emb.embed(["a text", p, media_dict])
    texts, _ = FakeEgemma2.instances[0].embed_calls[0]
    assert texts[0] == "a text"
    assert texts[1] == p and not isinstance(texts[1], str)  # Path intact
    assert texts[2] == media_dict and isinstance(texts[2], dict)  # dict intact
    emb.close()


# --------------------------------------------------------------------------- #
# 14. embed_media(): always no prompt; MAX_MEDIA_BYTES guard; transcode skip
# --------------------------------------------------------------------------- #
def test_embed_media_uses_no_prompt(
    clean_env, model_dir_env, fake_egemma2, tmp_path
):
    p = tmp_path / "pic.png"
    p.write_bytes(b"\0")
    emb = embeddings.LocalEmbedder()
    out = emb.embed_media([p])
    inst = FakeEgemma2.instances[0]
    items, prompt_name = inst.embed_calls[0]
    assert prompt_name is None  # media vectors MUST NOT be prompted
    assert items == [{"image": os.path.abspath(str(p))}]
    assert out == [[0.1, 0.2, 0.3]]
    emb.close()


def test_embed_media_oversize_raises(
    clean_env, model_dir_env, fake_egemma2, tmp_path, monkeypatch
):
    p = tmp_path / "huge.png"
    p.write_bytes(b"\0")
    monkeypatch.setattr(embeddings.os.path, "getsize", lambda _p: 10**12)
    emb = embeddings.LocalEmbedder()
    with pytest.raises(ValueError, match="too large"):
        emb.embed_media([p])
    emb.close()


def test_embed_media_skips_non_wav_without_transcode(
    clean_env, model_dir_env, fake_egemma2, tmp_path, monkeypatch
):
    mp3 = tmp_path / "song.mp3"
    mp3.write_bytes(b"\0")

    def _boom(*a, **k):  # pragma: no cover - must never be called
        raise AssertionError("transcode must be skipped")

    monkeypatch.setattr(embeddings, "transcode_audio_to_wav", _boom)
    emb = embeddings.LocalEmbedder()
    out = emb.embed_media([mp3], transcode_audio=False)
    assert out == []  # nothing embedded, no backend call
    # embed_media returns before touching self.model, so no backend exists.
    assert FakeEgemma2.instances == []
    emb.close()


# --------------------------------------------------------------------------- #
# 15. transcode_audio_to_wav(): argv shape, cache reuse, failure path
# --------------------------------------------------------------------------- #
def test_transcode_audio_to_wav_argv_and_cache(tmp_path, monkeypatch):
    src = tmp_path / "in.mp3"
    src.write_bytes(b"fake-mp3-bytes")
    cache = tmp_path / "cache"
    calls = []

    class _Result:
        returncode = 0
        stdout = ""
        stderr = ""

    kwargs_seen = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        kwargs_seen.append(kwargs)
        # Emulate ffmpeg: create a non-empty output file at the last argv slot.
        with open(cmd[-1], "wb") as f:
            f.write(b"RIFF....WAVE")
        return _Result()

    monkeypatch.setattr(embeddings.subprocess, "run", fake_run)

    out1 = embeddings.transcode_audio_to_wav(src, str(cache), max_seconds=30)

    assert len(calls) == 1
    # Defensive contract: ffmpeg must NOT inherit the caller's stdin, so it can
    # never consume the user's terminal input. This pins the intended behaviour
    # (not a hang that has been reproduced).
    assert kwargs_seen[0]["stdin"] is embeddings.subprocess.DEVNULL
    argv = calls[0]
    assert argv[0] == "ffmpeg"
    # Exact documented argv shape.
    assert argv[:6] == [
        "ffmpeg", "-v", "error", "-y", "-i", os.fspath(src)
    ]
    assert argv[6:8] == ["-t", "30"]
    assert argv[8:12] == ["-ar", "16000", "-ac", "1"]
    assert argv[12] == "-c:a"
    assert argv[13] == "pcm_s16le"
    assert argv[14] == out1
    assert os.path.dirname(out1) == str(cache)
    assert out1.endswith(".wav")

    # Second call must hit the cache: subprocess.run NOT called again.
    out2 = embeddings.transcode_audio_to_wav(src, str(cache), max_seconds=30)
    assert out2 == out1
    assert len(calls) == 1


def test_transcode_audio_to_wav_failure_raises(tmp_path, monkeypatch):
    src = tmp_path / "bad.mp3"
    src.write_bytes(b"junk")
    cache = tmp_path / "cache"

    class _Result:
        returncode = 1
        stdout = ""
        stderr = "Invalid data found when processing input"

    def fake_run(cmd, **kwargs):
        return _Result()

    monkeypatch.setattr(embeddings.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        embeddings.transcode_audio_to_wav(src, str(cache))


def test_transcode_audio_to_wav_missing_ffmpeg(tmp_path, monkeypatch):
    src = tmp_path / "in.mp3"
    src.write_bytes(b"x")
    cache = tmp_path / "cache"

    def fake_run(cmd, **kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(embeddings.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        embeddings.transcode_audio_to_wav(src, str(cache))
