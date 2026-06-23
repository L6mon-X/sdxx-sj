# TT100K Threshold And Visualization Summary

Generated at: 2026-06-21 14:41:37
Output directory: `C:\Users\34395\Desktop\深度学习实践课程文档\Chinese traffic-sign\output\tt100k_semantic_longtail_aug_yolo11s960\predictions\threshold_analysis`

## Threshold Metrics

| conf | Precision | Recall | F1 | TP | FP | FN | success images | miss images | fp images | wrong-class images |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.809387 | 0.853771 | 0.830987 | 7053 | 1661 | 1208 | 1694 | 841 | 1091 | 742 |
| 0.25 | 0.838772 | 0.843239 | 0.841000 | 6966 | 1339 | 1295 | 1754 | 891 | 936 | 656 |
| 0.30 | 0.860585 | 0.830166 | 0.845102 | 6858 | 1111 | 1403 | 1784 | 949 | 793 | 554 |
| 0.40 | 0.897798 | 0.799661 | 0.845893 | 6606 | 752 | 1655 | 1761 | 1082 | 589 | 400 |
| 0.50 | 0.926468 | 0.765646 | 0.838415 | 6325 | 502 | 1936 | 1696 | 1210 | 422 | 277 |

## Recommended Display Threshold

- Recommended conf: `0.40`
- Precision: `0.897798`
- Recall: `0.799661`
- F1: `0.845893`

This recommendation is based on the highest fixed-threshold F1 in the tested threshold list.
For classroom demonstration, this threshold usually gives a better balance between missed detections and extra boxes.

## Visualization Legend

- `GT`: matched ground-truth box.
- `MISS GT`: ground-truth box missed at the selected confidence threshold.
- `TP`: prediction matched to a ground-truth box with the same class.
- `FP`: extra prediction not matched to a ground-truth box.
- `WRONG`: prediction overlaps a ground-truth box but predicts a different class.
