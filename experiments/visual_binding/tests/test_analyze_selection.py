import json

from experiments.visual_binding.analyze_selection import (
    analyze, bootstrap_median_ci, layer_profile_markdown, load_sweep, margins, summarize,
)
from experiments.visual_binding.common import atomic_json
from experiments.visual_binding.dataset import SHAPES
from experiments.visual_binding.selection_pairs import generate_pairs
from experiments.visual_binding.selection_sweep import sweep


def test_margins_and_bootstrap():
    assert margins({"original": 1.0, "transfer": 3.0, "content": 2.0}) == (2.0, -1.0)
    lo, hi = bootstrap_median_ci([1, 2, 3, 4, 5], n_boot=500, seed=4)
    assert lo <= 3 <= hi
    assert (lo, hi) == bootstrap_median_ci([1, 2, 3, 4, 5], n_boot=500, seed=4)
    assert bootstrap_median_ci([]) == (None, None)


def _baseline(correct=True):
    scores = [float(i) for i in range(len(SHAPES))]
    return {"receiver": {"log_probs": scores, "correct": correct},
            "donor": {"log_probs": scores, "correct": correct}}


def _group(group_id, split, donor_wrong=False):
    baselines = {str(t): _baseline() for t in (0, 1)}
    if donor_wrong:
        baselines["1"]["donor"]["correct"] = False
    rows = []
    for template in (0, 1):
        for condition in ("identity", "cross_query"):
            if condition == "identity":
                lp = {"original": 0.0, "transfer": 1.0, "content": 2.0,
                      "donor_left": 3.0}
            else:
                lp = {"original": 1.0, "transfer": 2.0 + template, "content": 4.0,
                      "donor_left": 0.0}
            rows.append({"group_id": group_id, "split": split, "template": template,
                         "condition": condition, "site": "final", "layer": 6,
                         "logp": lp, "outcome": "transfer", "max_score_change": 0.0})
    return {"run_id": "r", "group_id": group_id, "split": split,
            "candidates": {"original": "circle", "transfer": "square",
                           "content": "triangle", "donor_left": "pentagon"},
            "baselines": baselines, "rows": rows}


def test_summarize_synthetic(tmp_path):
    sweep_dir = tmp_path / "sweep"
    (sweep_dir / "groups").mkdir(parents=True)
    atomic_json(sweep_dir / "run.json", {"run_id": "r"})
    groups = [_group("g0000", "dev"), _group("g0001", "dev"), _group("g0002", "test", True)]
    for group in groups:
        atomic_json(sweep_dir / "groups" / f"{group['group_id']}.json", group)
    loaded = load_sweep(sweep_dir)
    summary = summarize(loaded, split="dev", n_boot=100, seed=3)
    all_summary = summarize(loaded, split="all", n_boot=100, seed=3)
    assert all_summary["excluded"] == [{"group_id": "g0002", "template": 1, "reason": "donor_wrong"}]
    assert summary["n_groups_included"] == 2
    cross = next(cell for cell in summary["cells"] if cell["condition"] == "cross_query")
    assert cross["median_d_sel"] == 0.5
    assert cross["median_d_cont"] == 0.5
    identity = next(cell for cell in summary["cells"] if cell["condition"] == "identity")
    assert identity["median_d_sel"] == 0.0
    assert identity["median_d_cont"] == 0.0
    assert identity["max_identity_change"] == 0.0
    assert sum(cross["outcomes"].values()) == cross["n_rows"]
    markdown = layer_profile_markdown(summary)
    assert "## cross_query @ final" in markdown
    assert "| layer | groups | median dM_sel [95% CI] |" in markdown


def test_end_to_end_tiny(tmp_path, tiny_backend):
    data = tmp_path / "data"
    generate_pairs(data, dev_groups=1, test_groups=1, seed=8, size=56)
    sweep_dir = tmp_path / "sweep"
    sweep(data, sweep_dir, tiny_backend, {"name": "tiny"}, [0, 2], groups_limit=2)
    output = tmp_path / "analysis"
    result = analyze(sweep_dir, output, split="all", n_boot=50)
    assert (output / "summary.json").exists()
    assert (output / "layer_profile.md").exists()
    loaded_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert {"split", "n_boot", "seed", "sweep_run_id", "n_groups_total", "n_groups_included",
            "excluded", "cells"} <= loaded_summary.keys()
    assert loaded_summary["n_groups_total"] == 2
    assert isinstance(loaded_summary["cells"], list)
    groups = load_sweep(sweep_dir)
    for group in groups:
        for baseline in group["baselines"].values():
            baseline["receiver"]["correct"] = True
            baseline["donor"]["correct"] = True
    full = summarize(groups, n_boot=10)
    assert len(full["cells"]) == 5 * 2 * 2
    assert all(cell["n_groups"] == 2 for cell in full["cells"])
    assert result["n_groups_total"] == 2


def test_sbatch_directives():
    path = __import__("pathlib").Path(__file__).parents[1] / "selection_smoke.sbatch"
    text = path.read_text(encoding="utf-8")
    for expected in ("--account=csci_ga_2271-2026fa", "--partition=c12m85-a100-1", "--gres=gpu:1",
                     "--cpus-per-task=8", "--mem=64G", "--time=00:30:00", "venv-sae", "hf_cache",
                     "--layers 6,18", "--groups-limit 4", "runs/q1_selection/smoke_", "sacct"):
        assert expected in text
    assert "\r" not in text
