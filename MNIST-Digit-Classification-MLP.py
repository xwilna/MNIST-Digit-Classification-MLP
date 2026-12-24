"""MNIST digit classification with a Multi-Layer Perceptron (MLP).

A feed-forward neural network (784 -> 128 -> 10, ReLU hidden layer,
softmax output) trained with Adam via scikit-learn's ``MLPClassifier``.
Early stopping on an internal validation split decides the number of
epochs; the loss curve is saved as a plot.

Data: canonical MNIST split (60,000 train / 10,000 test), downloaded once
as ``mnist.npz`` and cached outside the repository.  A subsample of the
training set is used so the run finishes quickly on a CPU; exact sizes
are recorded in ``artifacts/metrics.json`` and in the README.

Usage:
    python MNIST-Digit-Classification-MLP.py
    python MNIST-Digit-Classification-MLP.py --train-size 8000 --hidden 256
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neural_network import MLPClassifier

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
ROOT = Path(__file__).resolve().parent


def load_mnist(cache_dir: str | Path | None = None):
    """Download (once) and load MNIST. Returns uint8 images and int labels."""
    cache = Path(
        cache_dir or os.environ.get("MNIST_DATA_HOME", Path.home() / ".cache" / "mnist")
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "mnist.npz"
    if not path.exists():
        print(f"Downloading MNIST to {path} ...")
        urllib.request.urlretrieve(MNIST_URL, path)
    with np.load(path) as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


def subsample(X, y, n, rng):
    idx = rng.permutation(len(X))[:n]
    return X[idx], y[idx]


def flatten_scale(X):
    """uint8 (N, 28, 28) -> float32 (N, 784) in [0, 1]."""
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


def build_model(hidden=128, seed=42):
    return MLPClassifier(
        hidden_layer_sizes=(hidden,),
        activation="relu",
        solver="adam",
        alpha=1e-3,               # L2 regularization strength
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=40,
        early_stopping=True,      # 10% internal validation split
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=seed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--test-size", type=int, default=3000)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    x_train, y_train, x_test, y_test = load_mnist()
    X_tr_raw, y_tr = subsample(x_train, y_train, args.train_size, rng)
    X_te_raw, y_te = subsample(x_test, y_test, args.test_size, rng)
    X_tr, y_tr = flatten_scale(X_tr_raw), y_tr.astype(int)
    X_te, y_te = flatten_scale(X_te_raw), y_te.astype(int)
    print(f"train={len(X_tr)} (10% held out internally for early stopping)"
          f"  test={len(X_te)}  (subsampled from 60,000 / 10,000)")

    model = build_model(hidden=args.hidden, seed=args.seed)
    start = time.time()
    model.fit(X_tr, y_tr)
    runtime = time.time() - start
    y_pred = model.predict(X_te)
    test_acc = float(accuracy_score(y_te, y_pred))
    train_acc = float(accuracy_score(y_tr[:3000], model.predict(X_tr[:3000])))
    print(f"epochs run: {model.n_iter_}   final train loss: {model.loss_:.4f}")
    print(f"train accuracy (first 3,000): {train_acc:.4f}")
    print(f"test accuracy: {test_acc:.4f}   runtime: {runtime:.1f}s")
    print(classification_report(y_te, y_pred, digits=4))

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with open(artifacts / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    metrics = {
        "model": f"sklearn MLPClassifier 784-{args.hidden}-10, ReLU, Adam, alpha=1e-3, early stopping",
        "dataset": "MNIST canonical split (60,000 train / 10,000 test), subsampled as below",
        "train_size": int(len(X_tr)), "test_size": int(len(X_te)),
        "hidden_units": args.hidden, "seed": args.seed,
        "epochs_run": int(model.n_iter_),
        "final_train_loss": round(float(model.loss_), 4),
        "loss_curve": [round(float(v), 4) for v in model.loss_curve_],
        "train_accuracy_first3000": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "per_class_test_accuracy": {
            str(d): round(float((y_pred[y_te == d] == d).mean()), 4) for d in range(10)
        },
        "runtime_seconds": round(runtime, 1),
    }
    (artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Wrote {artifacts / 'metrics.json'} and model.pkl")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(range(1, len(model.loss_curve_) + 1), model.loss_curve_, marker="o")
        ax.set_xlabel("epoch"); ax.set_ylabel("training loss")
        ax.grid(alpha=0.3); ax.set_title(f"MLP 784-{args.hidden}-10 on MNIST")
        fig.tight_layout(); fig.savefig(artifacts / "loss_curve.png", dpi=120)
    except ImportError:
        print("matplotlib not installed; skipping plot")


if __name__ == "__main__":
    main()
