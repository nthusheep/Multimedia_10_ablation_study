# Run Commands

Use these commands from the original project root:

```powershell
cd "C:\Users\User\Desktop\Introduction to Multimedia\Final\gesture_final_project"
```

Python used during experiments:

```powershell
$PY = "C:\Users\User\AppData\Local\Python\pythoncore-3.14-64\python.exe"
```

## 1. AllCat Ablation: Focal + Class Weight, Medium MLP

```powershell
& $PY -u .\train_hagrid_landmark_allcat.py `
  --label-mode allcat `
  --loss focal `
  --max-per-class 3000 `
  --epochs 30 `
  --batch-size 512 `
  --num-workers 0 `
  --hidden-dims 256,128,64 `
  --out-dir .\runs\ablation_allcat_focal_weight_mpc3000_e30

& $PY -u .\eval_hagrid_landmark_allcat.py `
  --checkpoint .\runs\ablation_allcat_focal_weight_mpc3000_e30\checkpoints\hagrid_landmark_allcat_best.pth `
  --max-per-class 3000 `
  --batch-size 2048 `
  --out-dir .\runs\ablation_allcat_focal_weight_mpc3000_e30_eval
```

## 2. Collapsed N/A Ablation

```powershell
& $PY -u .\train_hagrid_landmark_allcat.py `
  --label-mode collapsed `
  --loss focal `
  --max-per-class 3000 `
  --epochs 30 `
  --batch-size 512 `
  --num-workers 0 `
  --hidden-dims 256,128,64 `
  --out-dir .\runs\ablation_collapsed_focal_weight_mpc3000_e30

& $PY -u .\eval_hagrid_landmark_allcat.py `
  --checkpoint .\runs\ablation_collapsed_focal_weight_mpc3000_e30\checkpoints\hagrid_landmark_allcat_best.pth `
  --max-per-class 3000 `
  --batch-size 2048 `
  --out-dir .\runs\ablation_collapsed_focal_weight_mpc3000_e30_eval
```

## 3. CE Loss Ablation

```powershell
& $PY -u .\train_hagrid_landmark_allcat.py `
  --label-mode allcat `
  --loss ce `
  --no-class-weight `
  --max-per-class 3000 `
  --epochs 30 `
  --batch-size 512 `
  --num-workers 0 `
  --hidden-dims 256,128,64 `
  --out-dir .\runs\ablation_allcat_ce_noweight_mpc3000_e30

& $PY -u .\eval_hagrid_landmark_allcat.py `
  --checkpoint .\runs\ablation_allcat_ce_noweight_mpc3000_e30\checkpoints\hagrid_landmark_allcat_best.pth `
  --max-per-class 3000 `
  --batch-size 2048 `
  --out-dir .\runs\ablation_allcat_ce_noweight_mpc3000_e30_eval
```

## 4. Capacity / Size Ablation

Small:

```powershell
& $PY -u .\train_hagrid_landmark_allcat.py `
  --label-mode allcat `
  --loss focal `
  --max-per-class 3000 `
  --epochs 30 `
  --batch-size 512 `
  --num-workers 0 `
  --hidden-dims 128,64 `
  --out-dir .\runs\ablation_allcat_small_mpc3000_e30
```

Large:

```powershell
& $PY -u .\train_hagrid_landmark_allcat.py `
  --label-mode allcat `
  --loss focal `
  --max-per-class 3000 `
  --epochs 30 `
  --batch-size 512 `
  --num-workers 0 `
  --hidden-dims 512,256,128 `
  --out-dir .\runs\ablation_allcat_large_mpc3000_e30
```

Evaluate each checkpoint with `eval_hagrid_landmark_allcat.py` using the same
pattern as above.

## 5. Clean Landmark Diagnostic Model

```powershell
& $PY -u .\scripts\train_landmark_only_advanced_correct.py `
  --source-npz .\landmark.clean.npz `
  --class-order project `
  --source-label-order notebook `
  --out-dir .\runs\P2_project_mapping_landmark_clean_npz_seed1234 `
  --seed 1234
```

## 6. Generate Report Tables

```powershell
& "C:\Users\User\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" `
  .\scripts\build_ablation_study_docx.py

& "C:\Users\User\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe" `
  .\scripts\build_ablation_tables_xlsx.mjs
```

