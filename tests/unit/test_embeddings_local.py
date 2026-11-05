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

    def embed(self, texts, prompt_name=None):
        self.embed_calls.append((list(texts), prompt_name))
        # 3-dim vectors, deterministic, so tests can assert on output shape.
        return [[0.1, 0.2, 0.3] for _ in texts]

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
