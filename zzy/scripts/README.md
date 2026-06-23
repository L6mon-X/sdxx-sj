# Scripts

This folder contains the runnable scripts for the independent Chinese traffic sign branch.

```text
data/   dataset conversion, class statistics, split generation
train/  model training scripts
eval/   evaluation scripts
infer/  inference and visualization scripts
```

## Current Main Scripts

- `data/convert_tsr_classifier.py`: converts raw TSRD files into a YOLO11-cls compatible folder dataset.
- `data/sync_tsr_semantic_labels.py`: mirrors reviewed semantic names into mapping and distribution reports.
- `analysis/build_stage2_optimization_plan.py`: builds the second-stage optimization plan from test reports.
- `train/train_tsr_cls.py`: trains or checks the TSRD 58-class YOLO11-cls model.

Recommended commands should be run from the workspace root:

```powershell
& "C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe" "Chinese traffic-sign\scripts\data\convert_tsr_classifier.py" --clean-output
& "C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe" "Chinese traffic-sign\scripts\train\train_tsr_cls.py" --check-only
```
