"""Cross-check the Phase 1 exports in a checkout without model assets."""

from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.affordance import verify_phase1 as v


def test_published_comparisons():
    site, paired, controls, counts = v.verify()
    assert site == "image_mean_6"
    assert counts == {"n60": 24660, "n120": 17580}
    for d, improved in zip(v.DIRECTIONS, (74, 80), strict=True):
        assert int(paired[d, "combined"]["change_improved"]) == improved
        for b in v.BLOCKS:
            assert float(paired[d, b]["change_difference"]) > 0
            for n in v.SIZES:
                for name in v.CONTROLS:
                    assert controls[d, b, n][name + "_old_dev_calibrated"] == "False"


def test_table_integrity(tmp_path):
    path = tmp_path / "example.csv"
    path.write_bytes(b"a,b\n1,2\n")
    spec = {path.name: {"rows": 1, "sha256": sha256(path.read_bytes()).hexdigest()}}
    assert v.load_tables(tmp_path, spec)[path.name] == [{"a": "1", "b": "2"}]
    path.write_bytes(b"a,b\n1,3\n")
    with pytest.raises(ValueError, match="Digest mismatch"):
        v.load_tables(tmp_path, spec)
    with pytest.raises(ValueError, match="Missing table"):
        v.load_tables(tmp_path / "empty", spec)
    with pytest.raises(ValueError, match="Duplicate key"):
        v.index([{"scene": "s1"}, {"scene": "s1"}], "scene")


def test_percentile_and_precision():
    assert v.percentile(range(200)) == pytest.approx(189.05)
    assert v.first_multiple(1, 0) is None
    assert v.first_multiple(1, -0.01) is None
    assert v.first_multiple(65, 1) == 7800


def test_signed_drift_fixture():
    program = v.BASE / "phase1" / "pilot_drift.py"
    result = subprocess.run([sys.executable, "-B", str(program), "test"], cwd=Path.cwd(),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "SYNTHETIC PASS" in result.stdout
