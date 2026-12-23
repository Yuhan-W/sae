"""Record the frozen P2 inputs and the verified Modal volume locations."""

import hashlib
import json
import zipfile
from pathlib import Path

root = Path("tmp/p2")
out = Path("experiments/visual_binding/results/natural-p2")


def digest(v):
    return hashlib.sha256(v).hexdigest()


def register():
    with zipfile.ZipFile(root / "pilot.zip") as z:
        manifest = {
            "panel_sha256": digest((root / "pilot.zip").read_bytes()),
            "members": {k: digest(z.read(k)) for k in z.namelist()},
            "protocol_sha256": digest((out / "protocol.md").read_bytes()),
            "motion_sha256": {
                k: digest(Path(f"tmp/direct/{k}.npz").read_bytes())
                for k in ("qwen", "llava")
            },
        }
        assert json.loads(z.read("meta.json")) == json.loads(
            (out / "panels.json").read_text()
        )
    for k in ["qwen", "llava"]:
        f = root / (k + ".json")
        if f.exists():
            manifest[k] = json.loads(f.read_text())
            assert manifest["panel_sha256"][:12] in manifest[k][0]
            assert len(manifest[k][1]) == len(manifest["members"]) - 1
    (out / "cache.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest["panel_sha256"])


if __name__ == "__main__":
    register()
