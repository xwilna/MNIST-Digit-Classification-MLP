import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "main_module", ROOT / "MNIST-Digit-Classification-MLP.py")
mod = importlib.util.module_from_spec(_spec)
sys.modules["main_module"] = mod
_spec.loader.exec_module(mod)

import numpy as np


def test_build_model_is_mlp():
    from sklearn.neural_network import MLPClassifier
    model = mod.build_model(hidden=64, seed=0)
    assert isinstance(model, MLPClassifier)
    assert model.hidden_layer_sizes == (64,)
    assert model.activation == "relu"


def test_mlp_learns_synthetic():
    rng = np.random.default_rng(0)
    templates = (rng.random((10, 28, 28)) > 0.7).astype(np.float32)
    y = np.repeat(np.arange(10), 40)
    X = np.clip(templates[y] + rng.normal(0, 0.05, (400, 28, 28)), 0, 1)
    X_flat = (X.reshape(400, -1) * 255).astype(np.uint8)
    model = mod.build_model(hidden=32, seed=0)
    model.max_iter = 30
    model.fit(mod.flatten_scale(X_flat), y)
    assert model.score(mod.flatten_scale(X_flat), y) > 0.9


def test_flatten_scale():
    X = np.zeros((3, 28, 28), dtype=np.uint8)
    assert mod.flatten_scale(X).shape == (3, 784)
