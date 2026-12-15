#!/usr/bin/env bash
# Download the pinned Qwen/Qwen4-35B-A3B snapshot files this package reads (about 114 GB) into a directory.
# The text samples ship in code/tt_qwen4/samples; only the weights and tokenizer files are fetched.
# Usage: code/scripts/fetch_samples.sh <dest dir>
set -euo pipefail
DEST=${1:?destination directory}
REV=849378c8db0d4537b7c6731738147378729d8920
HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1} python - "$DEST" "$REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
dest, rev = sys.argv[1:3]
snapshot_download("Qwen/Qwen4-35B-A3B", revision=rev, local_dir=dest, max_workers=8,
                  allow_patterns=["config.json", "generation_config.json", "model-*.safetensors",
                                  "model.safetensors.index.json", "tokenizer-compat/*"])
print(dest)
PY
sync
