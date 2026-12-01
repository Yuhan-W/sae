import numpy as np
import pytest
import torch

from experiments.sae_analysis.sae import TopKSAE, save_checkpoint
from experiments.visual_binding import selection_direction_compare as comparison
from experiments.visual_binding.common import atomic_json, read_json
from experiments.visual_binding.selection_pairs import generate_pairs


def test_fit_direction_and_principal_cosines():
    rng = np.random.default_rng(5)
    v = rng.standard_normal(32)
    v /= np.linalg.norm(v)
    amplitudes = rng.uniform(1, 3, size=(100, 1))
    dh = amplitudes * v + 0.02 * rng.standard_normal((100, 32))

    u, basis, c, rank = comparison.fit_direction(dh)
    assert abs(u @ v) > 0.99
    assert (dh @ u).mean() > 0
    assert c == pytest.approx(np.median(dh @ u))
    assert rank == 32
    assert basis.shape == (4, 32)
    np.testing.assert_allclose(comparison.principal_cosines(basis, basis), np.ones(4))


def test_fit_direction_rejects_zero_signal():
    with pytest.raises(ValueError, match="no signal"):
        comparison.fit_direction(np.zeros((10, 16)))


def test_fit_direction_uses_supported_rank():
    rng = np.random.default_rng(5)
    dh = rng.standard_normal((10, 2)) @ rng.standard_normal((2, 16))

    _, basis, _, rank = comparison.fit_direction(dh)
    assert rank == 2
    assert basis.shape == (2, 16)
    np.testing.assert_allclose(comparison.principal_cosines(basis, basis), np.ones(2))


def test_edit_algebra():
    fit = {"directions": {"F21": [1.0, 0.0, 0.0], "P21": [0.0, 1.0, 0.0],
                          "P12": [0.0, 0.0, 1.0]},
           "c": {"F21": 1.5, "F21p": -0.5}}
    dh_final = torch.tensor([[2.0, -3.0, 4.0]])
    dh_early = torch.tensor([[5.0, 6.0, -7.0]])
    dh_same = torch.tensor([[-8.0, 9.0, 10.0]])

    def edits(dh):
        return {name: (coefficient, edit) for name, _, _, coefficient, edit
                in comparison.edits_for(dh, dh_early, dh_same, fit, 21, 12, 5)}

    first, second = edits(dh_final), edits(-2 * dh_final)
    for name, (values, direction) in {
        "proj_F21": (dh_final, "F21"), "proj_P21": (dh_final, "P21"),
        "proj_P12": (dh_final, "P12"), "proj_F21_samequery": (dh_same, "F21"),
        "p12_proj_P12": (dh_early, "P12"), "p12_proj_F21": (dh_early, "F21"),
        "p12_proj_P21": (dh_early, "P21"),
    }.items():
        u = torch.tensor([fit["directions"][direction]])
        coefficient, edit = first[name]
        assert coefficient == (values @ u.T).item()
        torch.testing.assert_close(edit, coefficient * u)

    for r in range(5):
        name = f"rand1_r{r}"
        assert first[name][1].norm().item() == pytest.approx(first["proj_F21"][1].norm().item())
        torch.testing.assert_close(second[name][1], -2 * first[name][1])
    for name, expected in (("const_F21", [[1.5, 0, 0]]), ("const_P21", [[0, -0.5, 0]])):
        torch.testing.assert_close(first[name][1], torch.tensor(expected))
        torch.testing.assert_close(first[name][1], second[name][1])


@pytest.mark.parametrize("with_sae", [False, True])
def test_cli_outputs_and_resume(tmp_path, tiny_backend, monkeypatch, with_sae):
    data, output = tmp_path / "data", tmp_path / "out"
    generate_pairs(data, 2, 1, seed=5, size=56)
    argv = ["--data", str(data), "--output", str(output), "--model", "tiny",
            "--revision", "tiny-revision", "--device", "cpu", "--dtype", "float32",
            "--layers-final", "2", "--layer-position-early", "1", "--bootstrap", "20"]
    if with_sae:
        checkpoint = tmp_path / "sae.pt"
        save_checkpoint(TopKSAE(32, 16, 4), checkpoint, {})
        argv.extend(["--sae-checkpoints", str(checkpoint)])

    def load_backend(args, size):
        assert args.layers == [1, 2]
        assert size == 56
        return tiny_backend

    capture_sites = comparison.capture_sites
    captures = []

    def record_capture(backend, inputs, layers, positions):
        captures.append((tuple(layers), set(positions)))
        return capture_sites(backend, inputs, layers, positions)

    monkeypatch.setattr(comparison, "backend_from_args", load_backend)
    monkeypatch.setattr(comparison, "capture_sites", record_capture)
    comparison.main(argv)
    assert captures == [((1, 2), {"final", "position"})] * 18
    fit_path = output / "fit.json"
    fit = read_json(fit_path)
    assert fit["n_rows"] == 4
    assert set(fit["directions"]) == {"F2", "P2", "P1", "F2same"}
    assert set(fit["c"]) == {"F2", "P2", "P1", "F2same", "F2p"}
    assert set(fit["ranks"]) == set(fit["directions"])
    assert all(1 <= rank <= fit["n_rows"] for rank in fit["ranks"].values())
    for name, rank in fit["ranks"].items():
        assert len(fit["bases"][name]) == min(4, rank)
    assert len(fit["geometry"]["cosines"]) == 6
    for pair, cosines in fit["geometry"]["principal_angle_cosines"].items():
        a, b = pair.split("/")
        assert len(cosines) == min(4, fit["ranks"][a], fit["ranks"][b])
    if with_sae:
        alignment, = fit["geometry"]["sae_alignment"]
        assert alignment["path"] == str(checkpoint)
        assert alignment["directions"].keys() == {"F2", "P2"}
        for metrics in alignment["directions"].values():
            assert 0 <= metrics["argmax_latent"] < 16
            assert 1 <= metrics["decomposition_rank"] <= 16
            assert 0 <= metrics["top_ranked_latent"] < 16
            assert abs(metrics["top_ranked_cos"]) <= metrics["max_abs_cos"] <= 1
    else:
        assert "sae_alignment" not in fit["geometry"]

    group_path, = (output / "groups").glob("g*.json")
    group = read_json(group_path)
    names = {"raw", "proj_F2", "proj_P2", "proj_P1", "const_F2", "const_P2",
             "proj_F2_samequery", "raw_samequery", "p1_raw", "p1_proj_P1", "p1_proj_F2",
             "p1_proj_P2", *(f"rand1_r{r}" for r in range(5))}
    for template in (0, 1):
        rows = [row for row in group["rows"] if row["template"] == template]
        assert len(rows) == len(names)
        assert {row["name"] for row in rows} == names
        for row in rows:
            expected_site = ("position", 1) if row["name"].startswith("p1_") else ("final", 2)
            assert (row["site"], row["layer"]) == expected_site
            assert np.isfinite(row["log_probs"]).all()
    summary = read_json(output / "summary.json")
    assert summary["edits"].keys() == names
    assert summary["geometry"] == fit["geometry"]
    markdown = (output / "summary.md").read_text(encoding="utf-8")
    assert all(f"`{name}`" in markdown for name in names)

    fit_mtime, group_mtime = fit_path.stat().st_mtime_ns, group_path.stat().st_mtime_ns

    def unexpected_capture(*args, **kwargs):
        pytest.fail("Resume captured states again.")

    monkeypatch.setattr(comparison, "capture_group", unexpected_capture)
    comparison.main(argv)
    assert (fit_path.stat().st_mtime_ns, group_path.stat().st_mtime_ns) == (fit_mtime, group_mtime)
    assert read_json(output / "summary.json") == summary
    with pytest.raises(ValueError, match="Existing fit"):
        comparison.main([*argv, "--seed", "6"])

    # The untrained model need not produce correct baselines. Use known shifts to test aggregation.
    for template, baseline in group["baselines"].items():
        baseline["receiver"]["correct"] = True
        baseline["donor"]["correct"] = template == "0"
    for row in group["rows"]:
        if row["template"] == 1:
            row["d_sel"] = 100.0
        else:
            row["d_sel"] = {"raw": 2.0, "p1_raw": 4.0}.get(row["name"], 1.0)
    atomic_json(group_path, group)
    edits = comparison.summarize(output, n_boot=20)["edits"]
    assert edits["proj_F2"]["fraction_of_raw"] == 0.5
    assert edits["p1_proj_F2"]["fraction_of_raw"] == 0.25
    assert edits["p1_raw"]["ci_d_sel"] == [4.0, 4.0]
    assert all(sum(row["outcomes"].values()) == 1 for row in edits.values())
