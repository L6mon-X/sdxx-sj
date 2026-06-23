口罩检测数据集说明

推荐来源：

- 首选：Face Mask Detection YOLO/Darknet Format
- 地址：https://www.kaggle.com/datasets/parot99/face-mask-detection-yolo-darknet-format
- 备用：Mask Wearing Dataset
- 地址：https://public.roboflow.com/object-detection/mask-wearing

当前默认类别：

- 0: without_mask
- 1: with_mask

可选三分类扩展：

- 0: without_mask
- 1: with_mask
- 2: incorrect_mask

只有在数据源明确提供错误佩戴标注时，才启用 incorrect_mask。不要把“模糊看不清”或“遮挡”强行标为 incorrect_mask，可把它们写入 difficulty_tags。

放置规则：

1. images/train、images/val、images/test 存放图片。
2. labels/train、labels/val、labels/test 存放同名 YOLO txt 标签。
3. 如果使用 Kaggle YOLO/Darknet 格式，先检查类别顺序，再决定是否需要重映射 class_id。
4. 如果使用 Roboflow 导出，建议导出 YOLOv8/YOLOv11 可直接读取的格式。

泛化要求：

1. test 中保留室内、室外、多人、侧脸、遮挡和低光照样本。
2. hard_case_set 中优先放遮挡、模糊、侧脸、密集人群和边缘裁切样本。
3. 口罩检测容易受人脸尺度影响，建议记录每张图片中目标框尺度分布。
