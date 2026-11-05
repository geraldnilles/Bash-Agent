#!/usr/bin/env bash
# Install bash-agent with the local embedding backend and (once) download the
# ~1.5 GB embedding weights into the shared per-user model directory.
#
# Usage:
#   ./install.sh                    # install code + extras + download model
#   SKIP_MODEL_DOWNLOAD=1 ./install.sh   # install code only (skip weights)
#
# Idempotent: a second run is cheap (pip no-ops, download short-circuits).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

# --- Pick the python / pip to use ------------------------------------------
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PYTHON="${VIRTUAL_ENV}/bin/python"
elif [[ -x "${REPO_DIR}/venv/bin/python" ]]; then
    PYTHON="${REPO_DIR}/venv/bin/python"
else
    PYTHON="$(command -v python3 || command -v python)"
fi
echo "Using python: ${PYTHON}"

# --- Install the package with the local-embeddings extra -------------------
echo "Installing bash-agent with [local-embeddings] extra..."
"${PYTHON}" -m pip install -e '.[local-embeddings]'

# --- Download the model weights (once, shared across projects) -------------
if [[ "${SKIP_MODEL_DOWNLOAD:-0}" == "1" ]]; then
    echo "SKIP_MODEL_DOWNLOAD=1 set; skipping embedding model download."
    echo "Run 'bagent-download-model' later to fetch the weights."
    exit 0
fi

echo "Downloading embedding model weights (one time, ~1.5 GB)..."
if command -v bagent-download-model >/dev/null 2>&1; then
    bagent-download-model
else
    "${PYTHON}" -m bash_agent.install_models
fi

echo
echo "Done. Model weights live under ~/.local/share/bash-agent/models/embeddinggemma-2"
echo "(shared across all projects). Re-run this script any time; it is idempotent."
echo "To re-download/skip later: 'bagent-download-model' or 'SKIP_MODEL_DOWNLOAD=1 ./install.sh'."
