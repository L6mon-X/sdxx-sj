交通标志检测数据集说明

推荐来源：

- 首选：German Traffic Sign Detection Benchmark, GTSDB
- 地址：https://benchmark.ini.rub.de/gtsdb_dataset.html

推荐类别设计：

- 0: prohibitory
- 1: danger
- 2: mandatory

数据层面创新：

GTSDB 原始细分类较多，本项目建议将类别重映射为 prohibitory、danger、mandatory 三个粗粒度大类。这能缓解小数据集细分类样本稀疏问题，使模型更稳定地学习交通标志的定位和上层语义类别，也更适合课程周期内做出可靠结果。

放置规则：

1. images/train、images/val、images/test 存放图片。
2. labels/train、labels/val、labels/test 存放转换后的 YOLO txt 标签。
3. GTSDB 原始图片为 PPM 格式，可转换为 jpg 或 png 后再训练。
4. GTSDB 原始标注为 CSV，需要转换为 YOLO 归一化坐标。

划分建议：

1. 原始 600 张训练图像划分为 train/val，建议 80/20。
2. 原始 300 张评估图像作为 test。
3. 如果 test 缺少标签，需要先确认官方包中的评估标注是否可用；不可用时从训练图像中独立划分 test。

泛化要求：

1. test 中保留小目标、不同光照、不同视角和背景复杂的样本。
2. hard_case_set 中重点放 small_object、blur、low_light、similar_background、edge_cut。
3. 交通标志小目标较多，后续模型训练可考虑较大 imgsz 或重点分析小框召回率。

数据增强创新点：

本数据集由 GTSDB 原始数据转换而来，三类样本总量相对较小。为了提升 YOLO 模型在小目标、不同光照、轻微模糊和视角变化下的鲁棒性，本项目计划只对 train 集进行图像增强，将训练图片扩展到约 5000 张。

增强原则：

1. 只增强 train，不增强 val/test，保证验证集和测试集仍是真实 clean 数据。
2. 保留原始 clean train 图片，增强图片作为额外训练样本。
3. 可使用水平翻转、轻微缩放、轻微平移、轻微旋转、亮度/对比度/轻微饱和度变化、轻微模糊等方法。
4. 不做大幅 Hue 色相变化，不做颜色反转，避免破坏交通标志依赖颜色的语义特征。
5. 增强后标签仍需保持 YOLO 格式，并保证坐标在 0 到 1 范围内。

后续报告中可对比：

- clean 训练集模型
- augmented 训练集模型
- 普通 test 集表现
- hard_case_set 难例表现

通过 mAP、Recall、小目标漏检情况和失败案例，分析数据增强对模型泛化能力的影响。
