# tests/unit

Fast, hermetic unit tests. **No network, no real external binaries, no real
model weights.** Anything that would spawn a subprocess or hit the disk outside
`tmp_path` must be faked/monkeypatched.

## Conventions
- Use `pytest` fixtures (`tmp_path`, `monkeypatch`) — never write to `$HOME`.
- Import from `bash_agent.*` directly; do not shell out.
- For the local embedding backend (`bash_agent/embeddings.py`), fake the
  `egemma2` runtime by inserting a `types.ModuleType("egemma2")` with an
  `Egemma2` attribute into `sys.modules`, and point
  `BASH_AGENT_MODEL_DIR` at a `tmp_path` containing empty `config.json` +
  `model.safetensors`. See `test_embeddings_local.py`.
- Always call `embeddings.reset_embedder()` between tests that touch the
  singleton.

## Files
- `test_embeddings_local.py` — path precedence, `model_available`,
  `ensure_model` errors, lazy import, spawned-backend kwargs/env, singleton,
  single-string embed wrapping, and `install_models.download` short-circuit.
