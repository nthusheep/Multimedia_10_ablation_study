"""train_hagrid_landmark_allcat.py

Train a landmark-only MLP that predicts each HaGRIDv2 category SEPARATELY
(~34-way classification) instead of collapsing every non-target category into
a single N/A bucket the way train_hagrid_landmark.py does.

Why: train_hagrid_landmark.py's N/A class lumps ~29 visually-distinct gestures
(stop, mute, grabbing, ...) into one output, so the model only ever has to draw
ONE boundary between "target" and "everything else" -- it never gets a signal
that distinguishes, say, "stop" from "mute". This script instead gives every
category its own output index, using HagridLandmarkDataset's `category_idx`
(already a stable per-category label derived from the shared `all_categories`
ordering -- no change to hagrid_landmark_data.py needed) as the training
target, so the model has to learn fine-grained boundaries everywhere. At
eval time, predictions for non-target categories are collapsed back to N/A for
+1/-2 scoring (see eval_hagrid_landmark_allcat.py).

Standalone experiment file -- train_hagrid_landmark.py / eval_hagrid_landmark.py
are left untouched.
"""

from __future__ import annotations

import os
import time
import argparse
import json
from collections import Counter
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import LANDMARK_FEATURE_DIM
from models import LandmarkOnlyModel
from hagrid_landmark_allcat_data import build_splits_by_ratio
from hagrid_landmark_cache import CachedHagridLandmarkDataset

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE, 'landmarks_dataset', 'hagridv2_512_hand_preprocess_landmark')
RUNS_DIR = os.path.join(BASE, 'runs', 'allcat_repro')
CKPT_DIR = os.path.join(RUNS_DIR, 'checkpoints')
os.makedirs(CKPT_DIR, exist_ok=True)
BEST_CKPT = os.path.join(CKPT_DIR, 'hagrid_landmark_allcat_best.pth')

BATCH_SIZE = 512
EPOCHS = 80
WARMUP_EPOCHS = 3
LR = 1e-3
WEIGHT_DECAY = 1e-4
FOCAL_GAMMA = 2.0
NUM_WORKERS = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def parse_args():
    parser = argparse.ArgumentParser(description='Train HaGRID landmark all-category classifier.')
    parser.add_argument('--data-root', default=DATA_ROOT)
    parser.add_argument('--out-dir', default=RUNS_DIR)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--num-workers', type=int, default=NUM_WORKERS)
    parser.add_argument('--max-per-class', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--label-mode', choices=['allcat', 'collapsed'], default='allcat')
    parser.add_argument('--loss', choices=['focal', 'ce'], default='focal')
    parser.add_argument('--focal-gamma', type=float, default=FOCAL_GAMMA)
    parser.add_argument('--no-class-weight', action='store_true')
    parser.add_argument('--hidden-dims', default='256,128,64')
    parser.add_argument('--dropout', type=float, default=0.15)
    return parser.parse_args()


class FocalLoss(nn.Module):
    """Standard multi-class focal loss with optional per-class weighting."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        if weight is not None:
            self.register_buffer('weight', weight)
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        log_pt = log_p[torch.arange(len(targets), device=logits.device), targets]
        pt = log_pt.exp()
        loss = -(1 - pt) ** self.gamma * log_pt
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


def class_weights_from_samples(train_samples, all_categories, label_mode: str, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights over `all_categories`, mean-normalised to ~1.

    Needed because the per-category sample budget in hagrid_landmark_data.py is
    heavily skewed -- the 5 target categories get TARGET_TRAIN_PER_CLASS samples
    each while every other category only gets OTHER_TRAIN_PER_CLASS (a ~20x
    gap). Without this, the ~29 "other" classes would be starved relative to
    the 5 target classes in this fine-grained setup.
    """
    if label_mode == 'allcat':
        cat_to_idx = {c: i for i, c in enumerate(all_categories)}
        counts = Counter(cat_to_idx[cat] for _, _label, cat in train_samples)
    else:
        counts = Counter(label for _, label, _cat in train_samples)
    inv = torch.tensor([1.0 / max(1, counts[i]) for i in range(num_classes)], dtype=torch.float32)
    return inv / inv.mean()


def make_loaders(args):
    # `test_samples` stays unseen here (held out for eval_hagrid_landmark_allcat.py),
    # mirroring train_hagrid_landmark.py's split discipline. Unlike that script,
    # the split itself is ratio-based (8:1:1 per category, see
    # hagrid_landmark_allcat_data.py) rather than a fixed per-category budget --
    # categories vary too much in raw sample count for a fixed budget to make
    # sense once every category is its own class.
    train_samples, val_samples, _test_samples, all_categories = build_splits_by_ratio(
        args.data_root,
        seed=args.seed,
        max_per_class=args.max_per_class,
    )
    # Cached dataset: raw landmarks live in RAM (see precompute_hagrid_landmark_cache.py /
    # hagrid_landmark_cache.py) -- __getitem__ does zero disk reads, only the cheap
    # preprocess_landmarks() transform (with augmentation, same as before) runs live.
    # This removes the ~1M-reads-per-epoch disk-I/O bottleneck that was starving the GPU.
    train_ds = CachedHagridLandmarkDataset(train_samples, all_categories, augment=True)
    val_ds = CachedHagridLandmarkDataset(val_samples, all_categories, augment=False)
    print(f'Train: {len(train_ds)} | Val: {len(val_ds)} | categories: {len(all_categories)}')
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    return train_loader, val_loader, train_samples, all_categories


def train_one_epoch(model, loader, criterion, optimizer, label_mode: str):
    model.train()
    total_loss = correct = total = 0
    for feat, _label, cat_idx in loader:
        y_src = cat_idx if label_mode == 'allcat' else _label
        feat, y = feat.to(DEVICE), y_src.to(DEVICE)
        optimizer.zero_grad()
        logits = model(feat)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * feat.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += feat.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    return evaluate_with_mode(model, loader, criterion, 'allcat')


@torch.no_grad()
def evaluate_with_mode(model, loader, criterion, label_mode: str):
    model.eval()
    total_loss = correct = total = 0
    for feat, _label, cat_idx in loader:
        y_src = cat_idx if label_mode == 'allcat' else _label
        feat, y = feat.to(DEVICE), y_src.to(DEVICE)
        logits = model(feat)
        loss = criterion(logits, y)
        total_loss += loss.item() * feat.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += feat.size(0)
    return total_loss / total, correct / total


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, 'hagrid_landmark_allcat_best.pth')
    run_id = datetime.now().strftime('%Y%m%d_%H%M')
    print(f'Device: {DEVICE} | Run: {run_id} | landmark feature dim: {LANDMARK_FEATURE_DIM}')
    print(f'Data root: {os.path.abspath(args.data_root)}')
    print(f'Out dir: {os.path.abspath(args.out_dir)}')
    print(f'Epochs: {args.epochs} | batch: {args.batch_size} | workers: {args.num_workers} | max_per_class: {args.max_per_class}')
    print(f'Label mode: {args.label_mode} | loss: {args.loss} | class_weight: {not args.no_class_weight} | hidden: {args.hidden_dims}')

    train_loader, val_loader, train_samples, all_categories = make_loaders(args)
    num_classes = len(all_categories) if args.label_mode == 'allcat' else 6
    hidden_dims = tuple(int(x.strip()) for x in args.hidden_dims.split(',') if x.strip())
    print(f'Fine-grained classes: {num_classes} (every category gets its own output)')
    model = LandmarkOnlyModel(input_dim=LANDMARK_FEATURE_DIM, num_classes=num_classes, hidden_dims=hidden_dims, dropout=args.dropout).to(DEVICE)

    weights = None if args.no_class_weight else class_weights_from_samples(train_samples, all_categories, args.label_mode, num_classes).to(DEVICE)
    if args.loss == 'focal':
        criterion = FocalLoss(gamma=args.focal_gamma, weight=weights)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    warmup_epochs = min(WARMUP_EPOCHS, max(1, args.epochs))
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - warmup_epochs))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])

    best_val_acc = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, args.label_mode)
        va_loss, va_acc = evaluate_with_mode(model, val_loader, criterion, args.label_mode)
        scheduler.step()
        marker = ''
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'val_acc': va_acc, 'run_id': run_id,
                        'all_categories': all_categories,
                        'label_mode': args.label_mode,
                        'hidden_dims': hidden_dims,
                        'dropout': args.dropout,
                        'input_dim': LANDMARK_FEATURE_DIM}, best_ckpt)
            marker = '  -> saved'
        row = {
            'epoch': epoch,
            'train_loss': tr_loss,
            'train_acc': tr_acc,
            'val_loss': va_loss,
            'val_acc': va_acc,
            'seconds': time.time() - t0,
        }
        history.append(row)
        print(f"E{epoch:02d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {row['seconds']:.1f}s{marker}")

    print(f'\nBest val acc : {best_val_acc:.4f}  (fine-grained, {num_classes}-way)')
    print(f'Checkpoint   : {best_ckpt}')
    summary = {
        'run_id': run_id,
        'data_root': os.path.abspath(args.data_root),
        'max_per_class': args.max_per_class,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'num_classes': num_classes,
        'label_mode': args.label_mode,
        'loss': args.loss,
        'class_weight': not args.no_class_weight,
        'focal_gamma': args.focal_gamma if args.loss == 'focal' else None,
        'hidden_dims': list(hidden_dims),
        'dropout': args.dropout,
        'all_categories': all_categories,
        'best_val_acc': best_val_acc,
        'checkpoint': os.path.abspath(best_ckpt),
        'checkpoint_size_mb': os.path.getsize(best_ckpt) / (1024 * 1024) if os.path.exists(best_ckpt) else None,
        'history': history,
    }
    with open(os.path.join(args.out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary      : {os.path.join(args.out_dir, 'summary.json')}")


if __name__ == '__main__':
    main()
