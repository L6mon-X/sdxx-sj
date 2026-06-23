# YOLO 多场景目标检测交互系统

本项目是深度学习应用实践课程设计，围绕 YOLO 目标检测完成三个场景的训练、评估和网页交互演示：

- 安全帽检测：`head / helmet` 2 类
- 口罩检测：`without_mask / with_mask` 2 类
- 交通标志检测：`traffic_sign.pt` 三类模型 + `YOLO11s-960 TT100K` 201 类长尾增强最终模型

## 项目结构

```text
实践/
├── yolo-app/                 # FastAPI + Vue 单页交互系统
├── invicible/                # 交付模型权重、训练配置和评估摘要
├── zzy/                      # TT100K 交通标志语义检测脚本、配置、报告
├── datasets/                 # 数据集说明与下载来源，大型图片/标签默认不上传
├── 说明/                     # 问题修复说明
└── 深度学习应用实践课程设计方案.md
```

## 快速运行

进入网页应用目录：

```bash
cd yolo-app
pip install -r requirements.txt
python3 backend.py
```

浏览器打开：

```text
http://localhost:8060/
```

## 模型文件

网页后端默认从仓库内 `invicible/weights/` 读取三个交付模型：

```text
invicible/weights/helmet.pt
invicible/weights/mask.pt
invicible/weights/traffic_sign.pt
```

TT100K 201 类最终模型和离线评估结果位于：

```text
zzy/output/tt100k_semantic_longtail_aug_yolo11s960/
```

为减少仓库体积，`.gitignore` 已排除大规模原始数据集、训练过程输出、重复权重和缓存文件；必要的交付模型、核心报告和可视化结果会保留。

## 主要功能

- 单图检测：上传图片，选择检测场景，输出检测框、类别统计、检测清单和结果图。
- 交通标志模型切换：仅交通标志场景支持在三类模型和 TT100K 201 类最终模型之间切换。
- 模型评估与可视化：支持多图评估、指标表格、曲线图、每类别指标、随机可视化结果。
- TT100K 离线评估：可直接加载已有评估报告、PR/F1/P/R 曲线、混淆矩阵和测试可视化图。

## 数据集说明

大型训练数据没有直接纳入 GitHub 仓库。数据来源、下载建议和目录规范见：

- `datasets/README.md`
- `datasets/SOURCES_AND_DOWNLOADS.md`
- `zzy/docs/DATASET_SOURCES.md`

克隆仓库后如需重新训练，请按上述文档下载数据集，并放回对应目录。

## 发布整理说明

本仓库发布前已做如下整理：

- 删除 Python 缓存文件。
- 排除 `datasets/*/images`、`datasets/*/labels` 等大型原始数据。
- 排除 `runs/` 和大部分 `zzy/output/` 训练中间产物。
- 保留网页运行需要的源码、配置、报告、核心可视化图和必要模型权重。
- 将后端模型路径改为仓库相对路径，避免依赖本机绝对路径软链接。

