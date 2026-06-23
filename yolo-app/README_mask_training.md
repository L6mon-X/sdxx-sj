# 口罩检测模型训练

当前数据集：`../datasets/mask`

当前类别：

- `0`: `without_mask`
- `1`: `with_mask`

注意：现有标注只有“未戴口罩”和“戴口罩”两类。如果需要检测“错误佩戴”，需要先补充或重新标注第三类，例如：

```yaml
names:
  0: without_mask
  1: with_mask
  2: incorrect_mask
```

## 训练

在 `实践/yolo-app` 目录运行：

```bash
/home/lemon/.pyenv/versions/3.12.13/bin/python train_mask.py --epochs 50 --batch 8
```

快速验证训练流程可以先跑 1 个 epoch：

```bash
/home/lemon/.pyenv/versions/3.12.13/bin/python train_mask.py --epochs 1 --batch 4 --imgsz 160 --fraction 0.02 --no-val --name smoke-mask --export /tmp/smoke-mask.pt
```

训练结果会保存到：

```text
../runs/mask/<运行名>/weights/best.pt
```

脚本会自动把最佳权重复制到：

```text
weights/mask.pt
```

重启后端后，页面模型列表会出现 `mask (自定义)`。

## 启动检测服务

```bash
/home/lemon/.pyenv/versions/3.12.13/bin/uvicorn backend:app --host 0.0.0.0 --port 8000
```

然后浏览器打开：

```text
http://127.0.0.1:8000
```
