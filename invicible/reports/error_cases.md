# MSA-YOLO11 错误案例分析报告

> 生成日期: 2026-06-13
> 基于: test set 评估, 所有交付模型
> 交付权重: helmet.pt (yolo11n), mask.pt (yolo11n), traffic_sign.pt (yolo11s)

---

## 一、总体评估

| 模型 | mAP50 | mAP50-95 | Precision | Recall | 推理速度 |
|---|---|---|---|---|---|
| helmet (yolo11n) | 0.9763 | 0.6790 | 0.9369 | 0.9438 | 2.1ms |
| mask (yolo11n) | 0.9856 | 0.7523 | 0.9734 | 0.9577 | 1.9ms |
| traffic_sign (yolo11s) | 0.9937 | 0.8780 | 0.9515 | 0.9788 | 5.9ms |

---

## 二、安全帽检测 (helmet) — 主要问题: 小目标

### 2.1 每类指标

| 类别 | mAP50 | mAP50-95 | Precision | Recall | 分析 |
|---|---|---|---|---|---|
| head | 0.9687 | 0.6750 | 0.9278 | 0.9380 | 召回偏低, 6.2% 的人头漏检 |
| helmet | 0.9840 | 0.6830 | 0.9459 | 0.9495 | 略好于 head, 仍有 5% 漏检 |

### 2.2 核心问题: mAP50-95 偏低 (0.679)

- **28.8% 的目标为小目标** (宽或高 < 图像 5%), 小目标定位精度天然不足导致 IoU 阈值提升时 AP 快速下降
- imgsz=768 实验仅提升 +0.004 mAP50-95, 说明**瓶颈不在分辨率, 而在场景复杂度**
- head (未戴安全帽) 的 recall 低于 helmet, 与颜色/背景混淆有关

### 2.3 典型误检场景

| 难度标签 | 预期风险 | 说明 |
|---|---|---|
| small_object | bad_bbox, miss_detection | 远距离小目标框不准或漏检, 是 mAP50-95 主因 |
| similar_background | miss_detection | 深色安全帽与深色背景混淆 |
| dense_scene | miss_detection | 密集人群中人头漏检 |
| edge_cut | bad_bbox | 边缘截断目标定位偏差大 |

### 2.4 改进方向

- 增加小目标专项增强 (如 mosaic 中更多保留小目标)
- 考虑针对 head 类别降低 confidence threshold
- hard_case_set 重点收集: small_object, similar_background

---

## 三、口罩检测 (mask) — 表现最稳定

### 3.1 每类指标

| 类别 | mAP50 | mAP50-95 | Precision | Recall | 分析 |
|---|---|---|---|---|---|
| without_mask | 0.9863 | 0.7640 | 0.9740 | 0.9521 | 未戴口罩漏检率 4.8% |
| with_mask | 0.9849 | 0.7407 | 0.9728 | 0.9632 | 戴口罩 mAP50-95 较低, 遮挡影响 |

### 3.2 核心问题: with_mask 定位精度

- with_mask mAP50-95 (0.741) 低于 without_mask (0.764), 差距 0.023
- 戴口罩时面部特征被遮挡, 边界框回归难度增大
- 侧脸场景下口罩边界模糊, IoU 一致性差

### 3.3 典型误检场景

| 难度标签 | 预期风险 | 说明 |
|---|---|---|
| occlusion | bad_bbox, miss_detection | 手部/物体遮挡口鼻区域 |
| angle_view | bad_bbox | 侧脸口罩框不准 |
| dense_scene | miss_detection | 密集人群远景漏检 |
| blur | miss_detection | 运动模糊导致特征不清 |

### 3.4 改进方向

- 增加侧脸/遮挡场景的增强
- without_mask 召回提升: 考虑降低该类的 NMS threshold

---

## 四、交通标志检测 (traffic_sign) — 最佳但类别不均衡

### 4.1 每类指标

| 类别 | mAP50 | mAP50-95 | Precision | Recall | 分析 |
|---|---|---|---|---|---|
| prohibitory | 0.9950 | 0.8956 | 0.9892 | 1.0000 | 完美召回, 接近完美 |
| danger | 0.9911 | 0.8592 | 1.0000 | 0.9363 | **召回最低, 6.4% 危险标志漏检** |
| mandatory | 0.9950 | 0.8791 | 0.8653 | 1.0000 | **精度最低, 13.5% 误检率** |

### 4.2 核心问题

1. **danger (危险标志) 召回不足 (0.9363)**: 危险标志样本量少, 形状/颜色变化大, 部分被误判为 prohibitory
2. **mandatory (强制标志) 误检率高 (Precision=0.865)**: 圆形蓝色标志易与其他圆形路牌混淆, 产生 false positive
3. **类别不均衡**: test 集仅 64 张图 88 个实例, 统计波动大

### 4.3 yolo11s vs yolo11n 对比

| 指标 | yolo11n | yolo11s | Δ |
|---|---|---|---|
| mAP50 | 0.9862 | 0.9937 | +0.0075 |
| mAP50-95 | 0.8302 | 0.8780 | **+0.0478** |
| Precision | 0.9740 | 0.9515 | -0.0225 |
| Recall | 0.9497 | 0.9788 | **+0.0291** |

yolo11s 在 traffic_sign 上的提升显著 (mAP50-95 +0.048), 召回率大幅提高。精度下降主要来自 mandatory 类误检增加, 但整体收益远超代价。

### 4.4 典型误检场景

| 难度标签 | 预期风险 | 说明 |
|---|---|---|
| small_object | miss_detection, bad_bbox | 远距离小标志最难 (traffic_sign 主力场景) |
| similar_background | false_positive | mandatory 圆形蓝牌与广告牌混淆 |
| low_light | miss_detection | 低光照下 danger 标志颜色特征弱 |
| angle_view | bad_bbox | 斜视角标志变形 |

### 4.5 改进方向

- danger 类增强: 增加颜色抖动和视角变换
- mandatory 误检抑制: 考虑在 NMS 阶段提高该类的 confidence threshold
- 收集更多 danger 类真实场景数据

---

## 五、yolo11n vs yolo11s 模型选择结论

| 场景 | 推荐模型 | 原因 |
|---|---|---|
| helmet | yolo11n | yolo11s 仅 +0.004 mAP50-95, 推理慢 2.8x (6.3 vs 21.3 GFLOPs) |
| mask | yolo11n | yolo11s 仅 +0.002 mAP50-95, 同上 |
| traffic_sign | **yolo11s** | +0.048 mAP50-95 显著提升, 小目标场景大模型有价值 |

**交付权重**: helmet.pt (yolo11n, 5.2M), mask.pt (yolo11n, 5.2M), traffic_sign.pt (yolo11s, 19M)

---

## 六、hard_case_set 建议

待队友完成 hard_case_set 标注后, 在此补充难例评估对比。预期:

- helmet hard cases: mAP50-95 可能降至 0.4-0.5 (高比例小目标+遮挡)
- mask hard cases: 侧脸/遮挡场景 without_mask 召回可能明显下降
- traffic_sign hard cases: small_object 场景的 mAP50-95 是核心考核指标
