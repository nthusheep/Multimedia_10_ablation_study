from __future__ import annotations

import math
import random

import numpy as np


def _to_landmarks(arr: np.ndarray) -> np.ndarray:
    lm = np.asarray(arr, dtype=np.float32)
    if lm.ndim == 1:
        if lm.size == 42:
            lm = lm.reshape(21, 2)
        elif lm.size == 63:
            lm = lm.reshape(21, 3)[:, :2]
        else:
            raise ValueError(f"Unexpected landmark size: {lm.size}")
    elif lm.ndim == 2 and lm.shape == (21, 3):
        lm = lm[:, :2]
    elif lm.ndim != 2 or lm.shape != (21, 2):
        raise ValueError(f"Unexpected landmark shape: {lm.shape}")
    if not np.isfinite(lm).all():
        raise ValueError("Landmark contains NaN/Inf.")
    return lm.astype(np.float32, copy=False)


def _augment_landmarks(lm: np.ndarray) -> np.ndarray:
    out = lm.copy()
    if random.random() < 0.5:
        out[:, 0] = 1.0 - out[:, 0]
    center = out.mean(axis=0, keepdims=True)
    angle = math.radians(random.uniform(-10.0, 10.0))
    rot = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=np.float32,
    )
    scale = random.uniform(0.90, 1.10)
    out = (out - center) @ rot.T * scale + center
    out += np.random.normal(0.0, 0.006, size=out.shape).astype(np.float32)
    if random.random() < 0.35:
        idx = np.random.choice(np.arange(21), size=random.randint(1, 3), replace=False)
        out[idx] += np.random.normal(0.0, 0.018, size=(len(idx), 2)).astype(np.float32)
    return out.astype(np.float32)


def preprocess_landmarks(arr: np.ndarray, augment: bool = False) -> np.ndarray:
    lm = _to_landmarks(arr)
    if augment:
        lm = _augment_landmarks(lm)

    eps = np.float32(1e-6)
    pts = lm.reshape(1, 21, 2)
    raw = pts.reshape(1, -1)
    min_xy = pts.min(axis=1, keepdims=True)
    max_xy = pts.max(axis=1, keepdims=True)
    bbox = max_xy - min_xy
    box_scale = np.maximum(np.max(bbox, axis=2, keepdims=True), eps)
    box_center = (min_xy + max_xy) * 0.5
    wrist = pts[:, 0:1, :]
    wrist_rel = (pts - wrist) / box_scale
    box_rel = (pts - box_center) / box_scale

    edges = np.array(
        [
            [0, 1], [1, 2], [2, 3], [3, 4],
            [0, 5], [5, 6], [6, 7], [7, 8],
            [0, 9], [9, 10], [10, 11], [11, 12],
            [0, 13], [13, 14], [14, 15], [15, 16],
            [0, 17], [17, 18], [18, 19], [19, 20],
        ],
        dtype=np.int64,
    )
    bone_vec = (pts[:, edges[:, 1], :] - pts[:, edges[:, 0], :]) / box_scale
    bone_len = np.linalg.norm(bone_vec, axis=2)
    bone_unit = bone_vec / np.maximum(bone_len[:, :, None], eps)

    tips = np.array([4, 8, 12, 16, 20], dtype=np.int64)
    mcps = np.array([1, 5, 9, 13, 17], dtype=np.int64)
    tip_pts = pts[:, tips, :]
    mcp_pts = pts[:, mcps, :]
    tip_to_wrist = np.linalg.norm((tip_pts - wrist) / box_scale, axis=2)
    tip_to_mcp = np.linalg.norm((tip_pts - mcp_pts) / box_scale, axis=2)

    pair_dists = []
    for i in range(len(tips)):
        for j in range(i + 1, len(tips)):
            pair_dists.append(np.linalg.norm((tip_pts[:, i, :] - tip_pts[:, j, :]) / box_scale[:, 0, :], axis=1))
    pair_dists_arr = np.stack(pair_dists, axis=1)

    bbox_summary = np.concatenate(
        [
            bbox[:, 0, :],
            bbox[:, 0, 0:1] / np.maximum(bbox[:, 0, 1:2], eps),
            bbox[:, 0, 1:2] / np.maximum(bbox[:, 0, 0:1], eps),
        ],
        axis=1,
    )
    feat = np.concatenate(
        [
            raw,
            wrist_rel.reshape(1, -1),
            box_rel.reshape(1, -1),
            bone_vec.reshape(1, -1),
            bone_unit.reshape(1, -1),
            bone_len,
            tip_to_wrist,
            tip_to_mcp,
            pair_dists_arr,
            bbox_summary,
        ],
        axis=1,
    ).astype(np.float32)
    return feat[0]


LANDMARK_FEATURE_DIM = int(preprocess_landmarks(np.zeros((21, 2), dtype=np.float32)).shape[0])
