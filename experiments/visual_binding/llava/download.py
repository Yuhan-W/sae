"""Download only complete shards. Resume local analysis without any GPU calls."""

import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import modal

from .panels import CACHE


def fetch(name):
    target = CACHE / name
    tmp = target.with_suffix(".part")
    with tmp.open("wb") as out:
        for chunk in volume.read_file("llava-ab-v1/" + name):
            out.write(chunk)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(target)
    print(name, target.stat().st_size, flush=True)


if __name__ == "__main__":
    volume = modal.Volume.from_name("sae-visual-binding-runs")
    for _ in range(120):
        remote = {a.path.split("/")[-1] for a in volume.listdir("llava-ab-v1")}
        missing = sorted(
            n for n in remote if n.endswith(".npz") and not (CACHE / n).exists()
        )
        if missing:
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(fetch, missing))
        elif len(list(CACHE.glob("*.npz"))) >= 75:
            break
        else:
            time.sleep(10)
