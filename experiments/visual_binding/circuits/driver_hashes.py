"""Verify archived circuit drivers across the package move at 090e874."""

from hashlib import sha256
from pathlib import Path
import re


def driver_hashes(filename):
    """Accept current bytes or the same code with the original flat imports."""
    source = Path(__file__).with_name(filename).read_bytes()
    original = re.sub(
        rb"(?m)^from experiments\.visual_binding\.(?:binding|steering|circuits)\.",
        b"from experiments.visual_binding.",
        source,
    )
    return {sha256(data).hexdigest() for data in (source, original)}
