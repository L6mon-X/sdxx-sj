# Dataset Workspace

本目录只存放中国交通标志语义识别项目的数据。

## raw

放原始下载数据，尽量保持官方原始结构，不要直接修改。

```text
raw/TT100K/
raw/TSRD/
raw/CCTSDB2021/
```

## processed

放转换后的训练数据。

```text
processed/detection/
processed/classification/
```

- `detection`：用于 YOLO 检测任务，结构为 images/labels/train/val/test。
- `classification`：用于细粒度语义分类，结构为 train/val/test/class_name。

## analysis

放类别分布、标注框分布、样本可视化、质量检查和 hard case 分析结果。
