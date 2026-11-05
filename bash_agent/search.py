#!/usr/bin/env python3
"""
Semantic search tool that indexes files and finds similar documents using a
LOCAL embedding model (google/embeddinggemma-2 via the `egemma2` runtime).

Everything runs on the CPU in FP32 using at most 4 threads. No network calls
are made at query time; the model weights are downloaded once by the
`bagent-download-model` install hook (see bash_agent/install_models.py).
"""
import os
import sys
import json
import argparse
import hashlib
import fnmatch
import numpy as np
# NOTE: `requests` is imported at module level (and intentionally kept even
# though this module no longer performs HTTP requests) because the e2e test
# harness patches `bash_agent.search.requests.post`. Removing the import would
# break that patch target.
import requests  # noqa: F401  (kept for tests/e2e/harness.py)

from bash_agent import embeddings

# Constants
EMBEDDINGS_DB = os.path.abspath(".bash_agent_tmp/embeddings.json")
EMBEDDING_MODEL = embeddings.EMBEDDING_MODEL_ID
SEARCH_DISABLED_FLAG = os.path.abspath(".bash_agent_tmp/search_disabled")

# Index-time tunables (CPU-friendly).
MAX_INDEX_CHARS = 8000
BATCH_SIZE = 8


def get_ignore_patterns():
    """Get ignore patterns from .gitignore and hardcoded exclusions.

    Git-style directory entries ("build/") are normalized to bare names
    ("build") so fnmatch can prune them during the directory walk; fnmatch
    has no trailing-slash semantics, so the raw entry would match nothing
    and every file under the ignored tree would be indexed/embedded.
    """
    ignore_patterns = {".git", ".bash_agent_tmp", "__pycache__"}
    gitignore_path = ".gitignore"
    if os.path.exists(gitignore_path):
        with open(gitignore_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    ignore_patterns.add(line.rstrip("/"))
    return ignore_patterns


def get_file_hash(file_path):
    """Calculate MD5 hash of a file."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_all_files(root_dir):
    """Walk directory and return list of files respecting ignore patterns."""
    ignore_patterns = get_ignore_patterns()

    def _ignored(rel_path, filename):
        # Match the basename, the relative path, or ANY ancestor directory
        # component against the patterns. Ancestor matching gives git-style
        # pruning for nested paths under ignored trees (e.g. "build/x/y.o"
        # when "build/" is ignored) even if the walk somehow descends there.
        parts = []
        head = rel_path
        while head:
            head, tail = os.path.split(head)
            if tail:
                parts.append(tail)
        candidates = [filename, rel_path] + parts
        return any(
            fnmatch.fnmatch(cand, pat)
            for cand in candidates
            for pat in ignore_patterns
        )

    files = []
    for root, dirs, filenames in os.walk(root_dir):
        # Filter out ignored directories BEFORE descending into them.
        dirs[:] = [d for d in dirs if not any(fnmatch.fnmatch(d, p) for p in ignore_patterns)]
        for filename in filenames:
            full_path = os.path.join(root, filename)
            rel_path = os.path.relpath(full_path, root_dir)
            if not _ignored(rel_path, filename):
                files.append(rel_path)
    return files


def load_embeddings_db():
    """Load the embeddings database from JSON file."""
    if os.path.exists(EMBEDDINGS_DB):
        with open(EMBEDDINGS_DB, "r") as f:
            return json.load(f)
    return {}


def save_embeddings_db(db):
    """Save the embeddings database to JSON file."""
    # Record which embedding model was used
    db["_model"] = EMBEDDING_MODEL
    os.makedirs(os.path.dirname(EMBEDDINGS_DB), exist_ok=True)
    with open(EMBEDDINGS_DB, "w") as f:
        json.dump(db, f, indent=2)


def get_file_content(file_path, root_dir, max_chars=MAX_INDEX_CHARS):
    """Read file content for embedding. Skip binary files."""
    try:
        full_path = os.path.join(root_dir, file_path)
        with open(full_path, "r", encoding="utf-8") as f:
            content = f.read()
            # Truncate very long files (CPU + embedding quality).
            if len(content) > max_chars:
                content = content[:max_chars] + f"\n... [truncated {len(content) - max_chars} characters]"
            return content
    except (UnicodeDecodeError, PermissionError, FileNotFoundError):
        return None


def fetch_embedding(embedder, texts, prompt_name=None, titles=None):
    """Embed *texts* locally, returning a list of float vectors.

    *embedder* is a :class:`bash_agent.embeddings.LocalEmbedder`. Queries are
    embedded with ``prompt_name="SearchQuery"``.

    Documents take a different path: EmbeddingGemma expects corpus items as
    ``title: {title} | text: {content}``, so ``titles`` (typically file paths)
    are routed through :meth:`LocalEmbedder.embed_documents`, which formats
    that prefix itself. Passing ``prompt_name="Document"`` for documents would
    only inject the hardcoded ``title: none`` prefix, discarding the title.
    """
    if titles is not None:
        return embedder.embed_documents(texts, titles=titles)
    return embedder.embed(texts, prompt_name=prompt_name)


def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot_product / (norm_a * norm_b))


def main():
    parser = argparse.ArgumentParser(description="Semantic search tool for the codebase")
    parser.add_argument("query", type=str, help="The search query")
    parser.add_argument("-n", "--top-k", type=int, default=5, help="Number of results to return (default: 5)")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug/informational output")
    args = parser.parse_args()

    def debug_print(*a, **kw):
        """Print only when --debug flag is enabled."""
        if args.debug:
            print(*a, **kw)

    root_dir = os.getcwd()

    # Check if search has been disabled for this directory
    if os.path.exists(SEARCH_DISABLED_FLAG):
        print("The user has disabled search for this directory. Use other commands to navigate.", file=sys.stderr)
        sys.exit(1)

    # Create ONE embedder for the whole run (model loads once). Everything —
    # indexing and the query — happens inside this context manager.
    try:
        embedder = embeddings.get_embedder()
    except embeddings.ModelNotInstalledError as exc:
        print(f"Search unavailable: {exc}", file=sys.stderr)
        sys.exit(1)

    with embedder:
        debug_print(f"Indexing files in {root_dir}...", file=sys.stderr)

        # Load existing embeddings database
        db = load_embeddings_db()

        # If the embedding model changed, clear all entries to force re-embedding
        stored_model = db.get("_model", None)
        if stored_model and stored_model != EMBEDDING_MODEL:
            debug_print(
                f"Embedding model changed from '{stored_model}' to '{EMBEDDING_MODEL}'. Re-embedding all files.",
                file=sys.stderr,
            )
            db = {}
        elif not stored_model:
            debug_print(
                "No model recorded in existing database; treating as model change. Re-embedding all files.",
                file=sys.stderr,
            )
            db = {}

        # Get all files in the directory
        all_files = get_all_files(root_dir)
        debug_print(f"Found {len(all_files)} files to consider.", file=sys.stderr)

        # Remove stale entries from database (files that no longer exist)
        stale_keys = []
        for db_file_path in list(db.keys()):
            if db_file_path == "_model":
                continue  # skip metadata key, not a file path
            full_path = os.path.join(root_dir, db_file_path)
            if not os.path.exists(full_path):
                stale_keys.append(db_file_path)
        if stale_keys:
            for key in stale_keys:
                del db[key]
            debug_print(f"Cleaned up {len(stale_keys)} stale entries from embedding database.", file=sys.stderr)

        # Check which files need re-embedding
        needs_embedding = []
        for file_path in all_files:
            try:
                full_path = os.path.join(root_dir, file_path)
                current_hash = get_file_hash(full_path)
            except (FileNotFoundError, PermissionError):
                continue

            if file_path not in db or db[file_path].get("hash") != current_hash:
                needs_embedding.append(file_path)

        debug_print(f"Files needing re-embedding: {len(needs_embedding)}", file=sys.stderr)

        # Visible progress on stderr (stdout carries results only). Announce
        # the plan up front, then log one line per file as it is embedded so
        # long indexing runs show live progress instead of appearing hung.
        if needs_embedding:
            print(
                f"Embedding {len(needs_embedding)} new/changed file(s)...",
                file=sys.stderr,
                flush=True,
            )
        embedded_count = 0

        # Fetch embeddings for files that need it (batched)
        for batch_start in range(0, len(needs_embedding), BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, len(needs_embedding))
            batch = needs_embedding[batch_start:batch_end]
            debug_print(f"Embedding batch {batch_start+1}-{batch_end}/{len(needs_embedding)}", file=sys.stderr)

            # Collect content for this batch
            batch_contents = []
            batch_file_paths = []
            for file_path in batch:
                content = get_file_content(file_path, root_dir)
                if content is not None:
                    batch_contents.append(content)
                    batch_file_paths.append(file_path)

            if not batch_contents:
                continue

            try:
                # Corpus documents carry their file path as the title so the
                # embedding includes ``title: <path> | text: <content>``.
                vecs = fetch_embedding(
                    embedder, batch_contents, titles=batch_file_paths
                )
            except embeddings.ModelNotInstalledError as exc:
                # Fatal: the backend/model is unusable. Do not pretend the
                # index is complete; persist whatever did succeed and abort.
                save_embeddings_db(db)
                print(f"Search unavailable: {exc}", file=sys.stderr)
                sys.exit(1)
            except Exception as e:
                # Any other failure means we cannot build a trustworthy index.
                # Save the batches that already succeeded so work is not lost,
                # then abort loudly with a non-zero exit code.
                print(f"Error embedding batch {batch_start+1}-{batch_end}: {e}", file=sys.stderr)
                print("Indexing aborted; partial index saved.", file=sys.stderr)
                save_embeddings_db(db)
                sys.exit(1)

            for file_path, embedding in zip(batch_file_paths, vecs):
                full_path = os.path.join(root_dir, file_path)
                file_hash = get_file_hash(full_path)
                db[file_path] = {"hash": file_hash, "embedding": embedding}
                embedded_count += 1
                print(
                    f"  [{embedded_count}/{len(needs_embedding)}] {file_path}",
                    file=sys.stderr,
                    flush=True,
                )

        # Save updated database
        if needs_embedding:
            save_embeddings_db(db)
            print(
                f"Done: embedded {embedded_count} file(s).",
                file=sys.stderr,
                flush=True,
            )
            debug_print(f"Saved embeddings database to {EMBEDDINGS_DB}", file=sys.stderr)

        # Get query embedding (SearchQuery prompt for best query/document separation)
        debug_print(f"Embedding query: {args.query[:50]}...", file=sys.stderr)
        try:
            query_embedding = fetch_embedding(embedder, [args.query], prompt_name="SearchQuery")[0]
        except embeddings.ModelNotInstalledError as exc:
            print(f"Search unavailable: {exc}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"Error embedding query: {e}", file=sys.stderr)
            sys.exit(1)

        # Rank purely by cosine similarity (query vs stored doc embeddings).
        results = []
        for file_path, data in db.items():
            if file_path == "_model":
                continue
            if isinstance(data, dict) and "embedding" in data:
                sim = cosine_similarity(query_embedding, data["embedding"])
                results.append((file_path, sim))

        results.sort(key=lambda x: x[1], reverse=True)

        # Output results
        for file_path, score in results[:args.top_k]:
            print(f"{score:.4f}\t{file_path}")


if __name__ == "__main__":
    main()
