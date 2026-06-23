# Chinese Traffic Sign Semantic Recognition Task Plan

## Main Route

Use an independent Chinese traffic sign model instead of extending the earlier foreign GTSDB 3-class detector.

Current route:

```text
TSRD raw data
  -> 58-class classification conversion
  -> YOLO11-cls fine-grained semantic recognition
  -> validation/test metrics and confusion analysis
  -> ADAS/autonomous-driving perception discussion
```

## Current Dataset Decision

- Primary dataset: TSRD.
- Current processed split:
  - train: 3546 images
  - val: 624 images
  - test: 1994 images
  - classes: 58
- TT100K has been downloaded and verified, but it is kept as a later detection/two-stage extension because its categories are long-tail and the dataset is much larger.

## Model Decision

Primary model: `YOLO11-cls`.

Reason:

- TSRD is already a cropped traffic sign recognition dataset, so classification is the cleanest and fastest professional route.
- It upgrades the old 3-class detector into fine-grained semantic recognition.
- It can later be connected after a detector as the second stage of a detection + recognition pipeline.

## Innovation Points

- Independent Chinese traffic sign semantic-recognition branch.
- Full 58-class TSRD setup instead of only coarse prohibitory/warning/mandatory classes.
- Conservative augmentation because color and shape carry traffic-sign semantics.
- Long-tail class analysis is kept as an explicit deep-learning problem, not hidden.
- Future extension can combine TT100K detection with TSRD/TT100K cropped recognition for an ADAS-style two-stage system.

## Current Commands

```powershell
& "C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe" "Chinese traffic-sign\scripts\data\convert_tsr_classifier.py" --clean-output
& "C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe" "Chinese traffic-sign\scripts\train\train_tsr_cls.py" --check-only
& "C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe" "Chinese traffic-sign\scripts\train\train_tsr_cls.py"
```

If training is interrupted, rerun the training command with the same config. The script uses `--resume auto` by default.
