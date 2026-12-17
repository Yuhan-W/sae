"""Temporary inputs for the behavior and grounding checks."""

import pytest

from experiments.affordance import dataset


@pytest.fixture(scope="session")
def v1_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("train_dev")
    dataset.generate(path, splits=("train", "dev"))
    return path


@pytest.fixture(scope="session")
def v1_manifest(v1_dir):
    return dataset.load_dataset(v1_dir)
