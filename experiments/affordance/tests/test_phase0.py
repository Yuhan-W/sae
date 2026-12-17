"""Model-free checks for the Q4 phase 0 estimators and behavior gate."""

import math

import numpy as np
import pytest

from experiments.affordance import behavior, dataset, phase0


def synthetic(split="test_iid", slope=2., noise=0., seed=1, always_yes=False):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(15):
        for rep in range(2 if split == "dev" else 4):
            m0 = -8 if rep % 2 else 8
            for name, delta in zip(behavior.PRIMARY_IMAGES, (0, 16, -16, 16, -16, 0, 0)):
                m = m0 + delta
                side = "right" if name == "arc" else "left"
                for j in behavior.JUDGMENTS:
                    for t in behavior.TEMPLATES:
                        polarity = behavior.POLARITY.get(j)
                        if polarity:
                            aligned = slope*m/16 + 0.02*c + noise*rng.normal()
                            margin = polarity*aligned
                            answer = "yes" if (m >= 0) == (polarity == 1) else "no"
                            prediction = "yes" if always_yes or margin >= 0 else "no"
                        else:
                            aligned = None
                            answer = prediction = side
                            margin = 3 if side == "left" else -3
                        rows.append(dict(group_id=f"{split}_c{c:02d}_r{rep}", cell=c, split=split,
                                         replicate=rep, m0=m0, image_name=name, m=m, reach=m >= 0,
                                         half_disagrees=bool(rep % 2 and name != "arc"), judgment=j,
                                         polarity=polarity, template=t, margin=margin,
                                         aligned_margin=aligned, prediction=prediction,
                                         answer=answer, correct=prediction == answer))
    return rows


@pytest.mark.parametrize("df, expected", [(1, 12.706), (5, 2.571), (30, 2.042), (1e6, 1.960)])
def test_student(df, expected):
    assert phase0.t_ppf(.975, df) == pytest.approx(expected, abs=.001)


def test_stratified():
    cells = dict(a=0, b=0, c=1, d=1, e=1)
    values = dict(a=0, b=4, c=2, d=4, e=6)
    stats = phase0.stratified(values, cells, 2)
    # Cell variances are 8 and 4. Weighted variance contributions are 1 and 1/3.
    assert stats["estimate"] == 3
    assert abs(stats["se"]**2 - 4/3) < 1e-12
    assert abs(stats["df"] - (4/3)**2 / (1 + 1/18)) < 1e-12
    assert phase0.hoeffding(2, [2, 3]) == pytest.approx(math.sqrt(math.log(40)*5/12))
    for subset, reason in ((dict(a=0), "missing cells"), (dict(a=0, c=2), "cell with one group")):
        result = phase0.stratified(subset, cells, 2)
        assert result["reason"] == reason and result["interval"] is None
    constant = phase0.stratified(dict.fromkeys(values, 4), cells, 2, analytic_constant=True)
    assert constant["interval"] == [4, 4] and constant["zero_variance"]


def test_reach_and_position_gates():
    dev = synthetic("dev")
    cal = phase0.calibrate(dev)
    assert cal == phase0.calibrate(dev)
    assert cal["accuracy_floor"] >= .5 and cal["position_floor"] >= .5
    result = phase0.gate(synthetic(), cal)
    assert not result["reach_pass"] and not result["position_pass"]
    for f in phase0.FAMILIES:
        assert 0 <= cal["slope_floor"][f] < 2
        assert cal["null_quantiles"][f]["q95"] < cal["observed"]["slopes"][f]["primary"]["estimate"]
        largest_slope = (phase0.CLIP - (-phase0.CLIP)) / 2
        smallest_slope = (-phase0.CLIP - phase0.CLIP) / 2
        width = phase0.hoeffding(largest_slope - smallest_slope, [4] * 15)
        assert result["slopes"][f]["primary"]["interval"] == pytest.approx([2-width, 2+width])
        assert result["balanced_accuracy"][f]["estimate"] == 1
    flat = phase0.gate(synthetic(slope=0, always_yes=True), cal)
    assert flat["reach_pass"] is False
    assert flat["balanced_accuracy"]["primary"]["estimate"] == .5
    clipped = phase0.gate(synthetic(slope=100), cal)
    assert clipped["slopes"]["radial"]["primary"]["estimate"] == 20
    unresolved = phase0.gate(dev, cal)
    assert unresolved["position_pass"] is None
    assert unresolved["position_reason"] == "cell with one group"


def test_noise_calibration():
    cal = phase0.calibrate(synthetic("dev", slope=0, noise=2))
    for f in phase0.FAMILIES:
        q = cal["null_quantiles"][f]
        assert q["q5"] < cal["observed"]["slopes"][f]["primary"]["estimate"] < q["q95"]


def test_manifest_baselines(tmp_path):
    manifest = dataset.generate(tmp_path, splits=["dev"])
    rows = []
    for group in manifest["groups"]:
        for r in behavior.plan_rows(group, manifest["config"]):
            margin = 1 if r["answer"] in ("yes", "left") else -1
            rows.append(dict(r, prediction=r["answer"], correct=True, margin=margin,
                             aligned_margin=margin*r["polarity"] if r["polarity"] else None))
    stats = phase0.summarize(rows, manifest)["dev"]
    rules = stats["position"]["baselines"]
    assert rules["button_only"]["disagreement"]["accuracy"] == 1
    assert rules["image_half"]["disagreement"]["accuracy"] == 0
    assert rules["button_only"]["arc_pairs"]["accuracy"] == 1
    assert stats["denominators"]["rows"] == len(rows)


def test_cli_refuses_dev(capsys):
    with pytest.raises(SystemExit):
        phase0.main(["gate", "--scores", ".", "--split", "dev", "--calibration", "unused"])
    assert "other than dev" in capsys.readouterr().err
