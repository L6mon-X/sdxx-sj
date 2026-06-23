安全帽检测数据集说明

推荐来源：

- 首选：Hard Hat Workers Dataset
- 地址：https://public.roboflow.com/object-detection/hard-hat-workers

推荐版本：

1. raw_HeadHelmetClasses：优先推荐，只保留 helmet 与 head，任务集中，适合训练“佩戴/未佩戴安全帽”检测模型。
2. raw_AllClasses：可选，保留 person、head、helmet，更适合做人-头-安全帽关系分析，但类别关系更复杂。

当前默认类别：

- 0: head
- 1: helmet

放置规则：

1. images/train、images/val、images/test 存放图片。
2. labels/train、labels/val、labels/test 存放同名 YOLO txt 标签。
3. 图片和标签必须一一对应，例如 images/train/0001.jpg 对应 labels/train/0001.txt。
4. 如果决定加入 person 类，必须先修改 helmet.yaml，并统一修改所有标签 class_id。

泛化要求：

1. test 中保留未增强真实图片。
2. hard_case_set 中优先放远距离安全帽、小目标、遮挡、低光照、黄色背景干扰和密集多人场景。
3. 不建议只使用 resize/augment 后的数据版本；最好保留 clean 版本作为基线。
