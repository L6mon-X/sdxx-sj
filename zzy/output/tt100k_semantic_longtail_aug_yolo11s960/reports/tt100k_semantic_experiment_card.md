# TT100K Semantic YOLO11 Training Card

Generated at: 2026-06-20 01:45:45

## Experiment

- Name: `tt100k_semantic_longtail_aug_yolo11s960`
- Framework: `TT100K-LongTailAug-Semantic-YOLO11s960`
- Task: `detect`
- Description: Fine-grained Chinese traffic-sign semantic detection on real road images. This experiment keeps the full 201-class TT100K task, uses train-only long-tail targeted augmentation, and combines YOLO11s with 960px input for the strongest small-object and fine-grained semantic capacity test in this project.

## Dataset

- Dataset yaml: `datasets/processed/detection_longtail_aug/tt100k_semantic_longtail_aug.yaml`
- Mapping: `datasets/processed/detection_longtail_aug/tt100k_class_mapping.csv`
- Classes policy: `keep_full_201_classes`

## Training Setup

- Model: `yolo11s.pt`
- Image size: `960`
- Epochs: `100`
- Batch: `16`
- Class weight power cls_pw: `0.5`
- Seed: `42`
- Workers: `0`
- Resume: `false`
- Run name: `tt100k_semantic_longtail_aug_yolo11s960`
- Early stop enabled: `False`
- Effective patience: `101`
- Class weight report: `D:\Study\ZZY\Chinese_traffic-sign\output\tt100k_semantic_longtail_aug_yolo11s960\reports\tt100k_semantic_train_class_weights.csv`

## Augmentation

- `copy_paste`: `0.0`
- `degrees`: `5.0`
- `fliplr`: `0.0`
- `flipud`: `0.0`
- `hsv_h`: `0.005`
- `hsv_s`: `0.2`
- `hsv_v`: `0.2`
- `mixup`: `0.0`
- `mosaic`: `0.8`
- `perspective`: `0.0005`
- `scale`: `0.35`
- `shear`: `0.0`
- `translate`: `0.08`

## Notes

- TT100K is the detection training source.
- TSRD remains a semantic reference and is not directly mixed into this first detection run.
- `cls_pw > 0` enables inverse-frequency class weighting in Ultralytics classification BCE loss.
- Early stopping is disabled by default so the run completes the full epoch budget.
- If training is interrupted, rerun the same command with `--resume auto`.
