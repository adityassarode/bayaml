import os

import pytest

from bayaml.hooks import HookManager
from bayaml.integrations.model_registry import ModelRegistry


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ModelRegistry.clear()
    HookManager.clear()
    yield
    ModelRegistry.clear()
    HookManager.clear()
    os.environ["PYTHONHASHSEED"] = "0"
