# Chinese Traffic Sign Semantic Recognition

本目录用于独立存放“中国交通标志语义识别”相关文件，和原有国外交通标志三类检测项目分开。

## 项目目标

构建更贴近中国道路场景的交通标志语义识别模型，面向智能交通、辅助驾驶和自动驾驶环境感知任务。

当前建议路线：

```text
中国交通标志数据集
        ↓
数据清洗与类别筛选
        ↓
细粒度语义识别训练
        ↓
模型测试与误差分析
        ↓
面向自动驾驶场景的结果说明
```

## 推荐数据集

1. TT100K
   - 中国真实道路场景，适合交通标志检测和自动驾驶叙事。
   - 建议优先下载。

2. TSRD
   - 中国交通标志识别数据集，适合做细粒度语义分类。
   - 如果目标是“专业语义识别”，建议重点考虑。

3. CCTSDB2021
   - 中国交通标志检测基准，可作为补充数据或报告背景。
   - 类别粒度偏粗，未必适合作为细粒度语义识别主数据。

## 目录说明

```text
datasets/raw/              原始下载数据，不手动改动
datasets/processed/        转换后的训练数据
datasets/analysis/         统计、可视化、质量检查、难例分析
configs/                   训练配置
scripts/data/              数据转换、清洗、划分脚本
scripts/train/             训练脚本
scripts/eval/              评估脚本
scripts/infer/             推理脚本
output/runs/               训练过程输出
output/weights/            最终模型权重
output/reports/            指标、报告、分析结论
output/predictions/        预测可视化结果
docs/                      项目说明与报告素材
```

## 当前阶段

等待下载数据集。下载完成后先不要移动或重命名内部文件，直接放入 `datasets/raw/` 对应目录，之后再根据真实结构写转换脚本。
