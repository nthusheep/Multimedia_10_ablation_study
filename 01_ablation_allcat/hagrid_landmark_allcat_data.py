from __future__ import annotations

from pathlib import Path

import numpy as np


TARGET_TO_LABEL = {
    "one": 1,
    "like": 2,
    "fist": 3,
    "palm": 4,
    "ok": 5,
}


def _stable_categories(data_root: Path) -> list[str]:
    categories = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    missing = sorted(set(TARGET_TO_LABEL) - set(categories))
    if missing:
        raise FileNotFoundError(f"Missing target categories under {data_root}: {missing}")
    return categories


def build_splits_by_ratio(
    data_root: str | Path,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    max_per_class: int | None = None,
):
    root = Path(data_root)
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.")
    rng = np.random.default_rng(seed)
    all_categories = _stable_categories(root)
    train_samples = []
    val_samples = []
    test_samples = []
    for category in all_categories:
        files = sorted((root / category).glob("*.npy"))
        if max_per_class is not None and len(files) > max_per_class:
            picked = rng.choice(len(files), size=max_per_class, replace=False)
            files = [files[int(i)] for i in picked]
        order = rng.permutation(len(files))
        files = [files[int(i)] for i in order]
        n = len(files)
        n_val = int(round(n * val_ratio))
        n_test = int(round(n * test_ratio))
        n_train = n - n_val - n_test
        label = TARGET_TO_LABEL.get(category, 0)
        train_samples.extend((path, label, category) for path in files[:n_train])
        val_samples.extend((path, label, category) for path in files[n_train : n_train + n_val])
        test_samples.extend((path, label, category) for path in files[n_train + n_val :])
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)
    return train_samples, val_samples, test_samples, all_categories
