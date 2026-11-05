"""Hermetic unit tests for the multimodal indexing helpers in search.py.

No model, no ffmpeg, no network: these exercise the pure ``get_index_item``
dispatch plus its text-only wrapper. The heavy ``main()`` loop is covered by
the e2e harness.
"""
import os

import pytest

from bash_agent import embeddings, search


# --------------------------------------------------------------------------- #
# get_index_item(): modality dispatch
# --------------------------------------------------------------------------- #
def test_get_index_item_image_returns_abspath(tmp_path):
    png = tmp_path / "pic.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 32)

    payload, modality = search.get_index_item("pic.png", str(tmp_path))
    assert modality == "image"
    assert payload == os.path.abspath(str(png))
    assert os.path.isabs(payload)


def test_get_index_item_text_returns_content(tmp_path):
    txt = tmp_path / "note.txt"
    txt.write_text("hello world", encoding="utf-8")

    payload, modality = search.get_index_item("note.txt", str(tmp_path))
    assert modality == "text"
    assert payload == "hello world"


@pytest.mark.parametrize("ext, modality", [(".wav", "audio"), (".mp3", "audio"),
                                           (".mp4", "video")])
def test_get_index_item_audio_video(tmp_path, ext, modality):
    f = tmp_path / ("clip" + ext)
    f.write_bytes(b"\0" * 8)
    payload, mod = search.get_index_item(f.name, str(tmp_path))
    assert mod == modality
    assert payload == os.path.abspath(str(f))


def test_get_index_item_binary_junk_is_skipped(tmp_path):
    jnk = tmp_path / "blob.bin"
    jnk.write_bytes(b"\xff\xfe\x00\x01binary\x80\x81")
    payload, modality = search.get_index_item("blob.bin", str(tmp_path))
    assert payload is None
    assert modality is None


def test_get_index_item_missing_file(tmp_path):
    payload, modality = search.get_index_item("nope.txt", str(tmp_path))
    assert payload is None and modality is None


def test_get_index_item_allow_media_false_skips_media_branch(tmp_path):
    png = tmp_path / "pic.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    # With media disabled the PNG falls through to the text path, which fails
    # to decode -> (None, None). The key assertion: the media branch is NOT
    # taken (no path payload is ever returned for a media file).
    payload, modality = search.get_index_item(
        "pic.png", str(tmp_path), allow_media=False
    )
    assert modality in (None, "text")
    assert modality != "image"
    assert payload != os.path.abspath(str(png))


def test_get_index_item_text_still_works_with_media_disabled(tmp_path):
    txt = tmp_path / "note.txt"
    txt.write_text("plain text", encoding="utf-8")
    payload, modality = search.get_index_item(
        "note.txt", str(tmp_path), allow_media=False
    )
    assert modality == "text"
    assert payload == "plain text"


def test_get_index_item_truncates_long_text(tmp_path):
    txt = tmp_path / "big.txt"
    txt.write_text("x" * 100, encoding="utf-8")
    payload, modality = search.get_index_item(
        "big.txt", str(tmp_path), max_chars=10
    )
    assert modality == "text"
    assert payload.startswith("x" * 10)
    assert "truncated" in payload


# --------------------------------------------------------------------------- #
# Oversize media guard (MAX_MEDIA_BYTES)
# --------------------------------------------------------------------------- #
def test_get_index_item_oversize_media_skipped(tmp_path, monkeypatch):
    png = tmp_path / "huge.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr(embeddings, "MAX_MEDIA_BYTES", 4)

    payload, modality = search.get_index_item("huge.png", str(tmp_path))
    assert payload is None
    assert modality is None


def test_get_index_item_media_at_cap_is_allowed(tmp_path, monkeypatch):
    png = tmp_path / "ok.png"
    png.write_bytes(b"1234")
    monkeypatch.setattr(embeddings, "MAX_MEDIA_BYTES", 4)
    payload, modality = search.get_index_item("ok.png", str(tmp_path))
    assert modality == "image"
    assert payload == os.path.abspath(str(png))


# --------------------------------------------------------------------------- #
# get_file_content(): text-only backwards-compatible wrapper
# --------------------------------------------------------------------------- #
def test_get_file_content_text_only_drops_media(tmp_path):
    png = tmp_path / "pic.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    txt = tmp_path / "note.txt"
    txt.write_text("body", encoding="utf-8")

    assert search.get_file_content("note.txt", str(tmp_path)) == "body"
    # Media is unindexable through the legacy text-only API.
    assert search.get_file_content("pic.png", str(tmp_path)) is None
