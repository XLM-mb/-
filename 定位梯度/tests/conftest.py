from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fault_detection_matrix import EXPECTED_FAILURES  # noqa: E402
from gradloc.reproducibility import enable_determinism, set_global_seed  # noqa: E402
from gradloc.synthetic_dataset import build_dataloaders, make_default_splits  # noqa: E402
from gradloc.training_recipes import RECIPES  # noqa: E402

enable_determinism(num_threads=1)


def pytest_generate_tests(metafunc):
    if "recipe" not in metafunc.fixturenames:
        return
    only = os.environ.get("GRADLOC_RECIPE")
    if only and only not in RECIPES:
        raise pytest.UsageError(f"未知配方 {only},可选: {list(RECIPES)}")
    test_name = metafunc.function.__name__
    expected = EXPECTED_FAILURES.get(test_name, set())
    params = []
    for name in ([only] if only else list(RECIPES)):
        marks = []
        if not only and name in expected:
            marks.append(pytest.mark.xfail(strict=True, reason=f"{test_name} 必须检出故障 {name}"))
        params.append(pytest.param(RECIPES[name], id=name, marks=marks))
    metafunc.parametrize("recipe", params)


@pytest.fixture(autouse=True)
def _seed_everything():
    set_global_seed(0)
    yield


@pytest.fixture(scope="session")
def splits():
    return make_default_splits(seed=0)


@pytest.fixture(scope="session")
def loaders(splits):
    return build_dataloaders(splits, batch_size=64, seed=0)


@pytest.fixture
def fixed_batch(splits):
    x, y = splits.train.tensors
    return x[:64].clone(), y[:64].clone()


@pytest.fixture
def loss_fn():
    return torch.nn.CrossEntropyLoss()
