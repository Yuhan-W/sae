import numpy as np
import pytest
import torch
from PIL import Image

from experiments.visual_binding import selection_swap_mechanism as swap
from experiments.visual_binding.analyze_selection import margins
from experiments.visual_binding.common import atomic_json, read_json
from experiments.visual_binding.dataset import SHAPES
from experiments.visual_binding.model import Patch
from experiments.visual_binding.selection_decompose import _candidate_logp
from experiments.visual_binding.selection_pairs import generate_pairs
from experiments.visual_binding.selection_sweep import POSITION_WORDS, capture_sites, locate_word


@pytest.fixture
def prompt(tiny_backend):
    inputs = tiny_backend.prepare(Image.new("RGB", (56, 56), "red"), ["What shape is on the left?"])
    return inputs, inputs["input_ids"].shape[1] - 1


def test_freeze_hooks(tiny_backend, prompt):
    inputs, final = prompt
    blocks = tiny_backend.model.model.language_model.layers
    later = range(1, len(blocks))
    clean = swap.capture_sublayers(tiny_backend, inputs, later, final)
    assert set(clean) == {(kind, layer) for kind in ("attn", "mlp") for layer in later}
    assert all(value.shape == (32,) and value.dtype == torch.float32 for value in clean.values())

    # The two multi-token candidates exercise broadcasting and right-padded continuation scoring.
    candidates = ["circle", "dark blue", "red square star"]
    unpatched = tiny_backend.score(inputs, candidates)["log_probs"]
    for kind in ("attn", "mlp"):
        frozen = {key: value for key, value in clean.items() if key[0] == kind}
        with swap.freeze_hooks(tiny_backend, later, final, frozen):
            scored = tiny_backend.score(inputs, candidates)
        np.testing.assert_allclose(scored["log_probs"], unpatched, atol=1e-5, rtol=0)

    patch = Patch(0, torch.linspace(-1, 1, 32).unsqueeze(0))
    expected = patch.values + sum(clean.values())
    observed = []

    def record_last_block(module, args, output):
        states = output[0] if isinstance(output, tuple) else output
        observed.append(states[:, final].detach().clone())

    with blocks[-1].register_forward_hook(record_last_block):
        with swap.freeze_hooks(tiny_backend, later, final, clean):
            tiny_backend.score(inputs, candidates, patch=patch, patch_position=final)
    assert [value.shape[0] for value in observed] == [1, 2]
    for value in observed:
        torch.testing.assert_close(value, expected.expand_as(value), atol=1e-4, rtol=0)

    with pytest.raises(RuntimeError, match="inside freeze"):
        with swap.freeze_hooks(tiny_backend, later, final, clean):
            raise RuntimeError("inside freeze")
    for layer in later:
        assert not blocks[layer].self_attn._forward_hooks
        assert not blocks[layer].mlp._forward_hooks


def test_condition_algebra(tiny_backend, prompt):
    receiver_final = torch.tensor([[1.0, 2.0, 3.0]])
    receiver_position = torch.tensor([[4.0, -2.0, 1.0]])
    donor_final = torch.tensor([[2.0, 0.0, -3.0]])
    donor_position = torch.tensor([[-1.0, 3.0, 8.0]])
    direction = torch.tensor([1.0, 2.0, 3.0])
    direction /= direction.norm()
    conditions = {name: state for name, state, _ in swap.conditions_for(
        receiver_final, receiver_position, donor_final, donor_position, direction,
    )}
    parallel = conditions["swap_donor_par"] - receiver_final
    perpendicular = conditions["swap_donor_perp"] - receiver_final
    torch.testing.assert_close(parallel + perpendicular, conditions["swap_donor"] - receiver_final)
    inputs, final = prompt
    layer = 1
    position = locate_word(tiny_backend.processor.tokenizer, inputs["input_ids"][0], POSITION_WORDS[0])
    residuals = capture_sites(tiny_backend, inputs, [layer], {"position": position, "final": final})
    receiver_final = residuals["final", layer]
    receiver_position = residuals["position", layer]
    assert position != final
    assert not torch.equal(receiver_position, receiver_final)
    direction = torch.ones_like(receiver_final[0])
    direction /= direction.norm()
    conditions = {name: state for name, state, _ in swap.conditions_for(
        receiver_final, receiver_position, receiver_final, receiver_position, direction,
    )}
    assert torch.equal(conditions["swap_self"], receiver_position)
    assert torch.equal(conditions["raw"], receiver_final)
    assert torch.equal(conditions["add_dP"], receiver_final)
    candidates = {"original": "circle", "transfer": "square", "content": "triangle"}
    baseline = tiny_backend.score(inputs, list(SHAPES))
    patched = tiny_backend.score(inputs, list(SHAPES), patch=Patch(layer, conditions["add_dP"]),
                                 patch_position=final)
    np.testing.assert_allclose(patched["log_probs"], baseline["log_probs"], atol=1e-5, rtol=0)
    base_sel, _ = margins(_candidate_logp(candidates, baseline["log_probs"]))
    patched_sel, _ = margins(_candidate_logp(candidates, patched["log_probs"]))
    assert patched_sel - base_sel == pytest.approx(0, abs=1e-5)


def test_cli_outputs_and_resume(tmp_path, tiny_backend, monkeypatch):
    data, output = tmp_path / "data", tmp_path / "out"
    generate_pairs(data, 2, 1, seed=5, size=56)
    argv = ["--data", str(data), "--output", str(output), "--model", "tiny",
            "--revision", "tiny-revision", "--device", "cpu", "--dtype", "float32",
            "--layers", "1,2", "--bootstrap", "20"]

    def load_backend(args, size):
        assert args.layers == [1, 2]
        assert size == 56
        return tiny_backend

    monkeypatch.setattr(swap, "backend_from_args", load_backend)
    swap.main(argv)

    fit_path = output / "fit.json"
    fit = read_json(fit_path)
    assert fit["n_rows"] == 4
    assert fit["directions"].keys() == fit["ranks"].keys() == {"1", "2"}
    for layer, direction in fit["directions"].items():
        assert np.linalg.norm(direction) == pytest.approx(1)
        assert 1 <= fit["ranks"][layer] <= fit["n_rows"]

    group_path, = (output / "groups").glob("*.json")
    group = read_json(group_path)
    names = {"raw", "swap_donor", "swap_self", "add_dP", "swap_donor_par", "swap_donor_perp",
             "swap_donor_attnfreeze", "swap_donor_mlpfreeze", "raw_attnfreeze", "raw_mlpfreeze"}
    assert len(group["rows"]) == 40
    for template in (0, 1):
        for layer in (1, 2):
            rows = [row for row in group["rows"] if (row["template"], row["layer"]) == (template, layer)]
            assert {row["name"] for row in rows} == names
            assert all(np.isfinite(row["log_probs"]).all() for row in rows)
    summary_path = output / "summary.json"
    summary = read_json(summary_path)
    assert summary["layers"].keys() == {"1", "2"}
    assert all(edits.keys() == names for edits in summary["layers"].values())
    markdown = (output / "summary.md").read_text(encoding="utf-8")
    assert markdown.count("## Layer ") == 2
    assert all(markdown.count(f"`{name}`") == 2 for name in names)

    mtimes = (fit_path.stat().st_mtime_ns, group_path.stat().st_mtime_ns)

    def unexpected_capture(*args, **kwargs):
        pytest.fail("Resume captured states again.")

    monkeypatch.setattr(swap, "capture_group", unexpected_capture)
    swap.main(argv)
    assert (fit_path.stat().st_mtime_ns, group_path.stat().st_mtime_ns) == mtimes
    assert read_json(summary_path) == summary
    with pytest.raises(ValueError, match="Existing fit"):
        swap.main([*argv, "--seed", "6"])

    # Use controlled rows to verify aggregation independently of the tiny model's accuracy.
    for template, baseline in group["baselines"].items():
        baseline["receiver"]["correct"] = True
        baseline["donor"]["correct"] = template == "0"
    for row in group["rows"]:
        scale = row["layer"] if row["template"] == 0 else 100
        row["d_sel"] = scale * {"raw": 2, "swap_donor": 4}.get(row["name"], 1)
        row["coef_u"] = scale * {"raw": 3, "swap_donor": 6}.get(row["name"], 0)
    atomic_json(group_path, group)
    for layer, edits in swap.summarize(output, n_boot=20)["layers"].items():
        assert edits["swap_donor"]["ci_d_sel"] == [4 * int(layer)] * 2
        assert edits["swap_donor"]["ci_coef_u"] == [6 * int(layer)] * 2
        assert edits["swap_donor"]["coef_u_ratio_to_raw"] == 2
        assert edits["add_dP"]["fraction_of_raw"] == 0.5
        assert edits["add_dP"]["fraction_of_swap_donor"] == 0.25
        assert all(sum(result["outcomes"].values()) == 1 for result in edits.values())

    group["run_id"] = "different-run"
    atomic_json(group_path, group)
    with pytest.raises(ValueError, match="Mismatched group file"):
        swap.main(argv)
