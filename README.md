# Report Code Bundle

This folder contains the code and result summaries that are directly related to
the final report and ablation study for the hand gesture classification project.

Large datasets and checkpoints are intentionally not copied into this bundle.
The code assumes the original project layout:

```text
gesture_final_project/
  landmarks_dataset/hagridv2_512_hand_preprocess_landmark/
  baseline_dataset/
  landmark.clean.npz
  runs/
```

## Folder Layout

### `01_ablation_allcat/`

Core code for the report's AllCat landmark ablation.

- `train_hagrid_landmark_allcat.py`
- `eval_hagrid_landmark_allcat.py`
- `dataset.py`
- `models.py`
- `hagrid_landmark_allcat_data.py`
- `hagrid_landmark_cache.py`

This is the main code behind:

- Collapsed N/A vs 34-class AllCat
- Focal loss vs CE loss
- Small / Medium / Large MLP capacity
- Size-aware proxy comparison

### `02_final_landmark_model/`

Code for the high-performing cleaned landmark model and deployment-style
inference.

- `train_landmark_only_advanced_correct.py`
- `evaluate_landmark_advanced_checkpoint.py`
- `infer_landmark_advanced.py`

This corresponds to the cleaned landmark diagnostic result:

- score: `0.9731`
- accuracy: `99.23%`
- fp16 state size: about `0.163 MB`

### `03_data_cleaning_and_error_analysis/`

Code used to inspect suspicious landmark samples, hard N/A categories, and
model disagreement cases.

- `find_landmark_outliers.py`
- `export_clean_baseline_from_outliers.py`
- `find_landmark_model_disagreements.py`
- `report_landmark_34class_errors.py`

These scripts support the report claim that data quality was the dominant
bottleneck.

### `04_report_table_builders/`

Scripts used to generate report tables and formatted ablation artifacts.

- `build_ablation_study_docx.py`
- `build_ablation_tables_xlsx.mjs`

### `05_results_summaries/`

Result summaries and formatted tables used in the report.

- `ablation_by_axis_summary.md`
- `ablation_summary_mpc3000.csv`
- `ablation_study_by_axis.docx`
- `ablation_study_tables_academic_corrected.xlsx`

### `06_extra_experiment_references/`

Extra experiment code that was useful during exploration but is not the final
landmark-only report baseline.

- `train_shufflenet_landmark_fusion.py`
- `infer_shufflenet_landmark_fusion.py`
- `train_tiny_student_distill.py`

These are included for traceability because ShuffleNet fusion and tiny student
distillation were discussed during model exploration.

## Recommended Report Narrative

The report should emphasize that the final improvements came mostly from:

1. cleaning polluted landmark samples,
2. training with fine-grained 34-class hard-negative labels before mapping to
   N/A,
3. using tuned rejection thresholds to reduce false triggers,
4. choosing a small or medium MLP based on the official size-aware scoring rule.

## Notes

- `Proxy Total` is a local development estimate:

```text
Proxy Total = Size Points + 60 * Tuned Score
Size Points = (10 - Model_Size_MB) * 3
```

- It is not the official hidden-test score.
- Dataset files and model checkpoints are not included to keep this bundle small.
