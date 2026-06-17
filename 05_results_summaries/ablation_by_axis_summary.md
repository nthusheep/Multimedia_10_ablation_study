# Ablation Study by Axis

All scores below are local validation/test proxies. The mpc3000 experiments use
`landmarks_dataset/hagridv2_512_hand_preprocess_landmark` with max 3000 samples
per category. The data quality comparison uses the earlier noisy/clean landmark
diagnostic runs, so it should be described as a data-cleaning diagnostic rather
than a same-split model ablation.

## 1. Data Quality

| Setting | Source / Run | Score | Acc | Target Acc | FA Rate | FP16 Size | Local Proxy |
|---|---|---:|---:|---:|---:|---:|---:|
| Noisy / before cleaning | `runs/N4_landmark_advanced_correct_seed2026` | 0.7220 | 93.90% | 91.72% | 2.47% | 0.163 MB | 72.83 |
| Clean landmark data | `runs/P2_project_mapping_landmark_clean_npz_seed1234` | 0.9731 | 99.23% | 99.66% | 1.60% | 0.163 MB | 87.90 |

Key point: data cleaning gives the largest jump. The model size is almost
unchanged, but target accuracy and score improve dramatically.

## 2. N/A Label Design

| Setting | Run | Tuned Score | Tuned Acc | Target Acc | FA Rate | Size |
|---|---|---:|---:|---:|---:|---:|
| Collapsed N/A, 6-way | `runs/ablation_collapsed_focal_weight_mpc3000_e30_eval` | 0.7953 | 98.84% | 95.13% | 0.51% | 0.419 MB |
| 34-class AllCat then map to N/A | `runs/ablation_allcat_focal_weight_mpc3000_e30_eval` | 0.8200 | 99.01% | 95.33% | 0.35% | 0.426 MB |

Key point: training all 34 categories gives a cleaner reject boundary than
collapsing all non-target gestures into a single N/A class.

## 3. Loss Design

| Setting | Run | Tuned Score | Tuned Acc | Target Acc | FA Rate | Size |
|---|---|---:|---:|---:|---:|---:|
| AllCat + Focal + class weight | `runs/ablation_allcat_focal_weight_mpc3000_e30_eval` | 0.8200 | 99.01% | 95.33% | 0.35% | 0.426 MB |
| AllCat + CE + no class weight | `runs/ablation_allcat_ce_noweight_mpc3000_e30_eval` | 0.8220 | 99.01% | 95.53% | 0.38% | 0.426 MB |

Key point: plain CE is slightly better here. Since the dataset is already
balanced by max-per-class sampling, extra focal/weighting does not clearly help.

## 4. Reject Threshold

| Model | Argmax Score | Tuned Score | Argmax FA | Tuned FA | Effect |
|---|---:|---:|---:|---:|---|
| Collapsed N/A + Focal | 0.3680 | 0.7953 | 4.74% | 0.51% | Huge improvement |
| AllCat + Focal Medium | 0.8000 | 0.8200 | 0.31% | 0.35% | Better target recall |
| AllCat + CE Medium | 0.8053 | 0.8220 | 0.37% | 0.38% | Best tuned score |
| AllCat + Focal Small | 0.7913 | 0.8113 | 0.34% | 0.44% | Better total score |
| AllCat + Focal Large | 0.7960 | 0.8160 | 0.35% | 0.38% | Mild improvement |

Key point: tuned rejection is essential because false trigger costs -2 points.
It is especially important for the collapsed N/A model.

## 5. Model Capacity

| Capacity | Hidden Dims | Run | Tuned Score | Tuned Acc | Target Acc | FA Rate | Size |
|---|---|---|---:|---:|---:|---:|---:|
| Small | 128,64 | `runs/ablation_allcat_small_mpc3000_e30_eval` | 0.8113 | 98.94% | 95.40% | 0.44% | 0.172 MB |
| Medium | 256,128,64 | `runs/ablation_allcat_focal_weight_mpc3000_e30_eval` | 0.8200 | 99.01% | 95.33% | 0.35% | 0.426 MB |
| Large | 512,256,128 | `runs/ablation_allcat_large_mpc3000_e30_eval` | 0.8160 | 98.98% | 95.33% | 0.38% | 1.156 MB |

Key point: medium has the best raw tuned score among focal models, but large
does not improve enough to justify the size penalty.

## 6. Model Size Trade-off

| Model | Size | Size Points | Tuned Score | Proxy Total / 90 |
|---|---:|---:|---:|---:|
| AllCat + Focal Small | 0.172 MB | 29.48 | 0.8113 | 78.16 |
| AllCat + CE Medium | 0.426 MB | 28.72 | 0.8220 | 78.04 |
| AllCat + Focal Medium | 0.426 MB | 28.72 | 0.8200 | 77.92 |
| AllCat + Focal Large | 1.156 MB | 26.53 | 0.8160 | 75.49 |
| Collapsed N/A + Focal Medium | 0.419 MB | 28.74 | 0.7953 | 76.46 |

Key point: the best pure tuned score is AllCat + CE Medium, but the best
size-performance trade-off is AllCat + Focal Small.

## Recommended Report Claim

The ablation study shows that the most important factors are clean landmark
data, fine-grained 34-class N/A modeling, and reject-threshold calibration.
Increasing MLP capacity gives limited gain, while a very small landmark MLP
keeps almost the same accuracy and receives a better model-size score.
