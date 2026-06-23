数据集来源与选择说明

一、最终优先级

1. 安全帽检测：Hard Hat Workers
   下载地址：https://public.roboflow.com/object-detection/hard-hat-workers
   推荐版本：raw_HeadHelmetClasses 或 raw_AllClasses。
   优先理由：场景贴近工业安全检测，目标明确，样本量适中，适合 YOLO 迁移学习和课程验收演示。

2. 口罩检测：Face Mask Detection YOLO/Darknet Format
   下载地址：https://www.kaggle.com/datasets/parot99/face-mask-detection-yolo-darknet-format
   备用地址：https://public.roboflow.com/object-detection/mask-wearing
   优先理由：YOLO/Darknet 格式能减少转换成本；Roboflow Mask Wearing 可作为小规模快速验证或泛化补充。

3. 交通标志检测：GTSDB
   下载地址：https://benchmark.ini.rub.de/gtsdb_dataset.html
   推荐类别：prohibitory、danger、mandatory。
   优先理由：官方基准数据集，目标尺寸小、光照和视角变化明显，非常适合展示小目标检测与泛化分析。

4. 通用基准背景：COCO val2017
   下载地址：https://cocodataset.org/#download
   推荐类别：person、bicycle、car、motorcycle、bus、truck、traffic light、stop sign。
   当前处理：本轮不整理为训练交付数据，也不创建 general_subset；只作为 YOLO 预训练权重和报告背景说明。

5. VOC：备用标准基准
   说明地址：https://docs.ultralytics.com/datasets/detect/voc/
   用法：可抽取 person、car、bus、bicycle、motorbike 等类别做小规模对照，不作为主训练数据。

二、为什么这样选

本项目要突出泛化能力，因此不把所有数据混成一个类别体系混乱的大训练集，而是采用“场景专用模型 + 独立测试/难例分析”的方式。安全帽、口罩、交通标志分别训练和评估；COCO/VOC 只作为公开基准和预训练背景说明，不进入本轮训练数据交付。

三、数据层面创新点

构建 hard_case_set：从 test 或外部公开图片中挑选小目标、遮挡、低光照、模糊、密集目标、相似背景、边缘裁切样本。后续报告中单独比较普通 test 与 hard_case_set 的结果，用数据分布和难例解释模型误检、漏检和泛化能力。
