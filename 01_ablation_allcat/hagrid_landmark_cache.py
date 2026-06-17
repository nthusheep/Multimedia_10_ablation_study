from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from dataset import preprocess_landmarks


class CachedHagridLandmarkDataset(Dataset):
    def __init__(self, samples, all_categories: list[str], augment: bool = False):
        self.samples = list(samples)
        self.all_categories = list(all_categories)
        self.cat_to_idx = {category: idx for idx, category in enumerate(self.all_categories)}
        self.augment = augment
        self.landmarks: list[np.ndarray] = []
        self.labels: list[int] = []
        self.category_indices: list[int] = []
        for path, label, category in tqdm(self.samples, desc="cache landmarks", leave=False):
            arr = np.load(Path(path)).astype(np.float32)
            self.landmarks.append(arr)
            self.labels.append(int(label))
            self.category_indices.append(int(self.cat_to_idx[category]))

    def __len__(self) -> int:
        return len(self.landmarks)

    def __getitem__(self, idx: int):
        feat = preprocess_landmarks(self.landmarks[idx], augment=self.augment)
        return (
            torch.from_numpy(feat.astype(np.float32)),
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.tensor(self.category_indices[idx], dtype=torch.long),
        )
