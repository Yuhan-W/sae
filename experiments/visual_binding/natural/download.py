"""Resume and verify the two local caches from the pilot run volume."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROOT = Path("tmp/p2" if os.getenv("NATURAL_PANEL") == "p2" else "tmp/natural")
runs = modal.Volume.from_name("sae-visual-binding-runs")


def fetch(job):
    src, f, sha = job
    if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == sha:
        return
    for i in range(3):
        try:
            with f.with_suffix(".part").open("wb") as out:
                for chunk in runs.read_file("/" + src):
                    out.write(chunk)
            assert (
                hashlib.sha256(f.with_suffix(".part").read_bytes()).hexdigest() == sha
            )
            f.with_suffix(".part").rename(f)
            return
        except Exception:
            if i == 2:
                raise


if __name__ == "__main__":
    import sys

    for model in sys.argv[1:] or ["qwen", "llava"]:
        dest = ROOT / (model + ".json")
        remote, hashes = (
            json.loads(dest.read_text())
            if dest.exists()
            else json.loads(
                (
                    Path(__file__).resolve().parents[1]
                    / (
                        "results/natural-p2/cache.json"
                        if ROOT.name == "p2"
                        else "results/natural-pilot/cache.json"
                    )
                ).read_text()
            )[model]
        )
        folder = ROOT / model
        folder.mkdir(exist_ok=True, parents=True)
        jobs = [
            (remote + "/" + k + ".npz", folder / (k + ".npz"), v)
            for k, v in hashes.items()
        ]
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(fetch, jobs))
        print(model, len(jobs), "files verified")
