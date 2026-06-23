# TT100K 阈值对比与预测可视化运行说明

## 运行命令

在项目根目录 `C:\Users\34395\Desktop\深度学习实践课程文档` 下运行：

```powershell
C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe "Chinese traffic-sign\scripts\eval\tt100k_threshold_visualization.py" --batch 1 --chunk-size 2 --sample-per-type 10
```

如果中途关机或显存不足被迫停止，下一次用续跑命令：

```powershell
C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe "Chinese traffic-sign\scripts\eval\tt100k_threshold_visualization.py" --batch 1 --chunk-size 2 --sample-per-type 10 --resume-cache
```

如果依然爆显存，把 `--chunk-size 2` 改成 `--chunk-size 1`。如果还不稳定，可以临时使用 CPU：

```powershell
C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe "Chinese traffic-sign\scripts\eval\tt100k_threshold_visualization.py" --batch 1 --chunk-size 1 --sample-per-type 10 --device cpu --resume-cache
```

如果只想先快速测试：

```powershell
C:\Users\34395\anaconda3\envs\deep-yolo11\python.exe "Chinese traffic-sign\scripts\eval\tt100k_threshold_visualization.py" --limit 20 --batch 1 --chunk-size 2 --sample-per-type 3
```

## 默认设置

- 模型：`output/tt100k_semantic_longtail_aug_yolo11s960/weights/tt100k_semantic_longtail_aug_yolo11s960.pt`
- 数据集：`datasets/processed/detection_longtail_aug/tt100k_semantic_longtail_aug.yaml`
- split：`test`
- imgsz：`800`
- IoU：`0.50`
- 阈值：`0.20, 0.25, 0.30, 0.40, 0.50`

说明：这里默认 `imgsz=800` 是为了低显存稳定生成可视化和固定阈值对比；最终模型的正式 mAP 仍以之前 `imgsz=960` 的 official test 为准。

## 输出目录

脚本会输出到：

`Chinese traffic-sign/output/tt100k_semantic_longtail_aug_yolo11s960/predictions/threshold_analysis`

主要文件：

- `threshold_metrics.csv`：不同置信度阈值下的 Precision / Recall / F1。
- `threshold_visualization_summary.md`：阈值对比摘要和推荐展示阈值。
- `per_image_eval_at_recommended_threshold.csv`：推荐阈值下每张图的 TP/FP/FN 情况。
- `prediction_records.jsonl`：低阈值预测缓存，便于后续复查。
- `selected_visualization_samples.csv`：被挑选出来的可视化样例清单。
- `samples/success`：成功检测样例。
- `samples/miss`：漏检样例。
- `samples/false_positive`：误检样例。
- `samples/wrong_class`：错分类样例。

## 可视化标注含义

- `GT`：匹配成功的真实框。
- `MISS GT`：在当前阈值下漏检的真实框。
- `TP`：类别正确且 IoU 匹配的预测框。
- `FP`：没有匹配到真实框的多余预测。
- `WRONG`：位置重叠但类别预测错误。
