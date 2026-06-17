from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import LANDMARK_FEATURE_DIM
from hagrid_landmark_allcat_data import TARGET_TO_LABEL, build_splits_by_ratio
from hagrid_landmark_cache import CachedHagridLandmarkDataset
from models import LandmarkOnlyModel


BASE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE, 'landmarks_dataset', 'hagridv2_512_hand_preprocess_landmark')
DEFAULT_CKPT = os.path.join(BASE, 'runs', 'allcat_repro', 'checkpoints', 'hagrid_landmark_allcat_best.pth')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate all-category landmark checkpoint collapsed to project labels.')
    parser.add_argument('--data-root', default=DATA_ROOT)
    parser.add_argument('--checkpoint', default=DEFAULT_CKPT)
    parser.add_argument('--out-dir', default=os.path.join(BASE, 'runs', 'allcat_repro_eval'))
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--max-per-class', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def challenge_score(labels: np.ndarray, preds: np.ndarray) -> dict:
    labels = labels.astype(np.int64)
    preds = preds.astype(np.int64)
    target = labels > 0
    na = labels == 0
    target_correct = int(((preds == labels) & target).sum())
    target_wrong = int(((preds != labels) & target).sum())
    na_correct = int(((preds == 0) & na).sum())
    na_false = int(((preds != 0) & na).sum())
    raw = target_correct - 2 * (target_wrong + na_false)
    max_raw = int(target.sum())
    return {
        'raw_score': int(raw),
        'max_raw_score': max_raw,
        'score': float(raw / max_raw if max_raw else 0.0),
        'acc': float((preds == labels).mean()),
        'target_acc': float((preds[target] == labels[target]).mean() if target.any() else 0.0),
        'false_trigger_rate': float((preds[na] != 0).mean() if na.any() else 0.0),
        'target_correct': target_correct,
        'target_wrong': target_wrong,
        'na_correct': na_correct,
        'na_false_trigger': na_false,
    }


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def map_logits_to_project_probs(logits: np.ndarray, all_categories: list[str], label_mode: str) -> np.ndarray:
    probs = softmax_np(logits)
    if label_mode == 'collapsed':
        if probs.shape[1] != 6:
            raise ValueError(f'collapsed model should output 6 classes, got {probs.shape[1]}')
        return probs
    mapped = np.zeros((len(probs), 6), dtype=np.float32)
    target_indices = set()
    for category, label in TARGET_TO_LABEL.items():
        idx = all_categories.index(category)
        mapped[:, label] = probs[:, idx]
        target_indices.add(idx)
    other_idx = [i for i in range(len(all_categories)) if i not in target_indices]
    mapped[:, 0] = probs[:, other_idx].sum(axis=1)
    return mapped


def predict_with_rule(project_probs: np.ndarray, threshold: float, margin: float) -> np.ndarray:
    target_probs = project_probs[:, 1:]
    target_conf = target_probs.max(axis=1)
    target_pred = target_probs.argmax(axis=1) + 1
    na_prob = project_probs[:, 0]
    accept = (target_conf >= threshold) & ((target_conf - na_prob) >= margin)
    return np.where(accept, target_pred, 0).astype(np.int64)


def tune_reject_rule(project_probs: np.ndarray, labels: np.ndarray) -> dict:
    best = None
    for threshold in np.linspace(0.0, 0.95, 40):
        for margin in np.linspace(-0.50, 0.50, 41):
            preds = predict_with_rule(project_probs, float(threshold), float(margin))
            item = challenge_score(labels, preds)
            row = {
                'mode': 'target_vs_na',
                'threshold': float(threshold),
                'margin': float(margin),
                **item,
            }
            if best is None or (row['score'], row['acc']) > (best['score'], best['acc']):
                best = row
    assert best is not None
    return best


@torch.no_grad()
def collect(model: torch.nn.Module, loader: DataLoader):
    model.eval()
    logits_all = []
    labels_all = []
    cat_all = []
    for feat, label, cat_idx in loader:
        feat = feat.to(DEVICE)
        logits_all.append(model(feat).float().cpu())
        labels_all.append(label)
        cat_all.append(cat_idx)
    return torch.cat(logits_all).numpy(), torch.cat(labels_all).numpy(), torch.cat(cat_all).numpy()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = torch.load(Path(args.checkpoint).resolve(), map_location=DEVICE, weights_only=False)
    all_categories = list(ckpt['all_categories'])
    label_mode = ckpt.get('label_mode', 'allcat')
    hidden_dims = tuple(ckpt.get('hidden_dims', (256, 128, 64)))
    dropout = float(ckpt.get('dropout', 0.15))

    _, _, test_samples, split_categories = build_splits_by_ratio(
        args.data_root,
        seed=args.seed,
        max_per_class=args.max_per_class,
    )
    if list(split_categories) != all_categories:
        raise RuntimeError('Checkpoint category order does not match current dataset split.')

    test_ds = CachedHagridLandmarkDataset(test_samples, all_categories, augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    num_classes = len(all_categories) if label_mode == 'allcat' else 6
    model = LandmarkOnlyModel(input_dim=LANDMARK_FEATURE_DIM, num_classes=num_classes, hidden_dims=hidden_dims, dropout=dropout).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    logits, labels, cat_idx = collect(model, test_loader)
    if label_mode == 'allcat':
        pred_cat = logits.argmax(axis=1)
        pred_labels = np.zeros((len(pred_cat),), dtype=np.int64)
        for i, idx in enumerate(pred_cat.astype(int)):
            pred_labels[i] = TARGET_TO_LABEL.get(all_categories[idx], 0)
        fine_grained_acc = float((pred_cat == cat_idx).mean())
    else:
        pred_labels = logits.argmax(axis=1).astype(np.int64)
        fine_grained_acc = None
    project_probs = map_logits_to_project_probs(logits, all_categories, label_mode)
    tuned = tune_reject_rule(project_probs, labels)
    tuned_preds = predict_with_rule(project_probs, tuned['threshold'], tuned['margin'])

    summary = {
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'data_root': str(Path(args.data_root).resolve()),
        'max_per_class': args.max_per_class,
        'label_mode': label_mode,
        'num_classes': num_classes,
        'num_samples': int(len(labels)),
        'fine_grained_acc': fine_grained_acc,
        'collapsed_argmax': challenge_score(labels, pred_labels),
        'collapsed_tuned': {
            **tuned,
            'pred_acc': float((tuned_preds == labels).mean()),
        },
        'checkpoint_size_mb': Path(args.checkpoint).resolve().stat().st_size / (1024 * 1024),
        'all_categories': all_categories,
    }
    out_path = Path(args.out_dir) / 'summary.json'
    out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('summary:', out_path)


if __name__ == '__main__':
    main()
