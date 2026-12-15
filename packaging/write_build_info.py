"""Write build_info.json with code_sha256 computed by tt-model-manager's own stage_code + _sha256_tree.

    TTM=/path/to/tt-model-manager
    $TTM/.venv/bin/python packaging/write_build_info.py --metal-root $TTM/.tt-metal-18b718f8

Run it last, after the final edit under the shipped code/ paths.
"""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from tt_kernel.build import _sha256_tree, stage_code
from tt_kernel.container_manifest import load_container_manifest

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--metal-root", required=True)
a = ap.parse_args()
m = load_container_manifest(ROOT / "tt-model.yaml", check_sources=True)
with tempfile.TemporaryDirectory() as tmp:
    dest = Path(tmp) / "code"
    stage_code(m, Path(a.metal_root), dest, [ROOT / e.root for e in m.source.extra_code])
    digest = _sha256_tree(dest)
ttm = Path(__import__("tt_kernel").__file__).resolve().parents[2]
info = {
    "schema": "tt-medical-build-info/1",
    "bundle": m.name,
    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "image": None,
    "image_status": "not built: tt-model package --container needs amd64 Docker; not run",
    "code_sha256": digest,
    "tt_metal": {"sha": "18b718f8cc9c9f15ecec754e28489d1dc915dd81", "describe": "v0.81.0-rc1", "dirty": False,
                 "remote": "https://github.com/tenstorrent/tt-metal.git", "mode": "git"},
    "tools": {"tt_model": "0.1.0",
              "tt_model_manager": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ttm, text=True).strip()},
}
(ROOT / "build_info.json").write_text(json.dumps(info, indent=1) + "\n")
print(digest)
