YOLO 多场景目标检测数据集工作区

本目录专门存放课程设计的数据集、数据说明、质量检查结果和可视化分析结果，避免与根目录下的课程文档混在一起。

一、总训练策略

本项目不训练一个包含安全帽、口罩、交通标志所有类别的“大杂烩模型”。最终采用：

```text
同一个 YOLO 架构
        ↓
helmet.pt        安全帽检测专用权重
mask.pt          口罩检测专用权重
traffic_sign.pt  交通标志检测专用权重
        ↓
交互界面根据检测任务加载对应权重
```

这样设计的原因：

1. 安全帽、口罩、交通标志的目标尺度、场景背景和类别语义差异很大，混合训练会增加类别冲突和样本不均衡风险。
2. 多个专用权重更容易获得稳定准确率，也更方便分别分析 Precision、Recall、mAP 和误检漏检。
3. 报告中仍然可以统一表述为“基于 YOLO 的多场景目标检测系统”，因为三者使用的是同一类深度学习检测框架和统一的数据规范。
4. 泛化能力不靠把所有数据强行混在一起体现，而是靠各任务 test 集和后续 hard_case_set 做额外验证。

二、推荐最终数据策略：

1. helmet：主数据集，推荐 Roboflow Hard Hat Workers，优先使用 Head/Helmet 类版本，聚焦安全帽与未佩戴头部区域检测。
2. mask：主数据集，推荐 Kaggle Face Mask Detection YOLO/Darknet Format；如果下载受限，可用 Roboflow Mask Wearing 作为轻量补充或演示集。
3. traffic_sign：主数据集，推荐 GTSDB，采用 prohibitory、danger、mandatory 三类粗粒度检测，突出小目标与交通场景泛化。
4. COCO/VOC：本轮不单独整理为训练数据目录，也不交付给训练人员；只在报告中作为 YOLO 预训练权重和通用检测基准背景说明。

三、给训练模型组员的使用说明

训练组员应分别使用各数据集目录下的 yaml 文件训练对应模型：

```bash
yolo detect train model=yolo11n.pt data=datasets/helmet/helmet.yaml imgsz=640 epochs=80 batch=16
yolo detect train model=yolo11n.pt data=datasets/mask/mask.yaml imgsz=640 epochs=80 batch=16
yolo detect train model=yolo11n.pt data=datasets/traffic_sign/traffic_sign.yaml imgsz=640 epochs=80 batch=16
```

如果显存不足，可把 batch 调低到 8，或先使用 yolo11n.pt 这类轻量模型。第一版建议全部使用 COCO 预训练权重进行迁移学习，不建议从零训练。

建议输出权重命名：

```text
weights/helmet.pt
weights/mask.pt
weights/traffic_sign.pt
```

训练时不要把三个主数据集混在一起。本轮交付数据中已经不包含 `general_subset`，训练人员只需要使用 helmet、mask、traffic_sign 三个 yaml。

四、各数据集的训练目标

helmet：

- 默认类别：0 head，1 helmet。
- 推荐目标：训练安全帽检测专用模型，重点提升未佩戴安全帽 head 的召回率。
- 不建议第一版加入 person 类，避免人体大框干扰头部小框检测。

mask：

- 默认类别：0 without_mask，1 with_mask。
- 如果数据源明确提供错误佩戴标注，可扩展 2 incorrect_mask。
- 推荐目标：训练口罩佩戴检测专用模型，重点关注遮挡、侧脸、低光照和多人密集场景。

traffic_sign：

- 默认类别：0 prohibitory，1 danger，2 mandatory。
- 推荐目标：训练交通标志检测专用模型，重点体现小目标检测和粗粒度类别重映射。
- GTSDB 原始细分类较多，本项目采用三类合并，是为了减少小样本类别稀疏问题，提高课程周期内的训练稳定性。
- 交通标志训练集较小，后续只对 train 进行图像增强，扩展到约 5000 张训练图片；val/test 保持原始 clean 数据，用于公平评估增强策略是否真的提升泛化能力。

COCO/VOC：

- 本轮不提供 `general_subset`，也不要求训练人员额外整理 COCO/VOC 子集。
- COCO 的作用主要体现在 YOLO11 预训练权重的迁移学习来源。
- VOC/COCO 可在报告中作为公开检测基准背景说明，不进入本次训练交付数据。

五、核心原则：

1. train、val、test 三个集合不能有重复图片。
2. 数据增强只放入 train，不放入 val/test。
3. 所有标签统一为 YOLO txt 格式：class_id x_center y_center width height。
4. x_center、y_center、width、height 必须归一化到 0 到 1。
5. 每次修改类别顺序后必须同步更新 yaml、README_dataset.md 和 metadata.csv。
6. 如果要增强模型泛化能力，优先提升数据多样性和 hard_case_set 质量，而不是无控制地堆叠数据集。
7. 不要在未沟通的情况下改变 yaml 中的类别顺序，否则已有标签会全部错位。
8. val/test 不用于训练，只用于调参观察和最终泛化评估。

六、训练前数据检查清单

每个主数据集交给训练组员前，请至少确认：

1. 图片和标签文件一一对应。
2. 标签 class_id 从 0 开始连续编号。
3. 标签坐标全部归一化到 0 到 1。
4. 不存在 width 或 height 为 0 的异常框。
5. train、val、test 中都至少覆盖主要类别。
6. test 中没有增强图片。
7. 数据来源、类别表、划分比例已经写入对应 README_dataset.md 和 metadata.csv。
8. 已准备若干适合最终演示的样本图。

七、评估与报告建议

训练组员每个模型至少记录：

- Precision
- Recall
- mAP50
- mAP50-95
- F1-score
- 推理时间
- 混淆矩阵
- PR 曲线

报告中建议单独分析：

1. 普通 test 集结果。
2. hard_case_set 难例结果。
3. 小目标、遮挡、低光照、模糊、密集场景中的失败案例。
4. 为什么使用多专用权重而不是一个混合模型。
5. COCO 预训练权重在迁移学习中的作用。
6. traffic_sign clean 与 augmented 训练结果对比，说明数据增强对小目标检测和鲁棒性的影响。

八、推荐下载地址：

- Hard Hat Workers: https://public.roboflow.com/object-detection/hard-hat-workers
- Mask Wearing: https://public.roboflow.com/object-detection/mask-wearing
- Face Mask Detection YOLO/Darknet Format: https://www.kaggle.com/datasets/parot99/face-mask-detection-yolo-darknet-format
- GTSDB: https://benchmark.ini.rub.de/gtsdb_dataset.html
- COCO 2017: https://cocodataset.org/#download
- Ultralytics VOC reference: https://docs.ultralytics.com/datasets/detect/voc/
- Ultralytics COCO reference: https://docs.ultralytics.com/datasets/detect/coco/
