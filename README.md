<h1 align="center">🛰️ YOLO for Small Objects</h1>

<p align="center">
  <strong>航拍图里的小目标，在不同尺度的特征图上有多大？</strong><br>
  用同一组航拍数据，探索 YOLOv8 的高分辨率检测头、特征融合与注意力机制。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-9FCEEF?logo=python&amp;logoColor=white&amp;labelColor=41485D" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-FFB8A7?logo=pytorch&amp;logoColor=white&amp;labelColor=41485D" alt="PyTorch 2.5.1">
  <a href="__init__.py"><img src="https://img.shields.io/badge/Ultralytics-8.0.198-A6E3CD?labelColor=41485D" alt="Ultralytics 8.0.198"></a>
</p>

<p align="center">
  <a href="models/yolo/detect/datasets/VEDIA/images/train/00000463.jpg"><img src="models/yolo/detect/datasets/VEDIA/images/train/00000463.jpg" width="47%" alt="航拍原图，左上角车道旁停着一辆车和一艘小船"></a>
  <a href="sc2/final_heatmap.png"><img src="sc2/final_heatmap.png" width="47%" alt="同一场景的热力图，叠加了检测框和置信度"></a>
  <br>
  <sub>左 · 航拍原图　｜　右 · 检测框与热力图　｜　点击查看大图</sub>
</p>

## 🔍 一个小目标能占几格？

仓库里有 **1,244 张** 1024 × 1024 航拍图，共 **3,076 个标注框**。把图缩到 640 × 640 后，标注框短边的中位数只有 **15.6 像素**。在步长为 8 的 P3 层上，短边大约跨 2 格。在步长为 4 的 P2 层上，能跨将近 4 格。

下面是 6 份配置在 CPU 上实际跑出的特征图宽度。输入均为 640 × 640，模型使用 n 规模和各自默认的类别数。

| 模型配置 | 观察重点 | 特征图宽度 |
| --- | --- | --- |
| [YOLOv8](cfg/models/v8/yolov8.yaml) | P3–P5 基线 | 80 · 40 · 20 |
| [YOLOv8-P2](cfg/models/v8/yolov8-p2.yaml) | 增加高分辨率检测头 | **160** · 80 · 40 · 20 |
| [Small Detect](cfg/models/v8/yolov8-small-dect.yaml) | 单类别四尺度检测 | **160** · 80 · 40 · 20 |
| [SPD + GAM](cfg/models/v8/yolov8_gam.yaml) | 空间重排与注意力 | **160** · 80 · 40 |
| [BiFPN](cfg/models/v8/module/yolov8_BiFPN.yaml) | 加权特征融合 | 80 · 40 · 20 |
| [CoordAtt](cfg/models/v8/module/yolov8_CoordAtt.yaml) | 坐标注意力 | 80 · 40 · 20 |

这些数值只描述模型结构。要比较检测精度，还需要统一类别、训练条件和验证集。

## 🌱 快速上手

在新的 Python 3.10 环境中执行以下命令。仓库本身就是 `ultralytics` 包，克隆后请留在它的**上一级目录**运行示例。

```bash
git clone https://github.com/ShuoFeng-n/Yolo-for-small-object.git ultralytics
python -m pip install torch==2.5.1 torchvision==0.20.1
python -m pip install "numpy<2" "opencv-python<4.12" mmcv-lite==2.2.0 mmengine==0.10.6 timm==1.0.14 einops
python -m pip install matplotlib pandas seaborn scipy pillow pyyaml requests tqdm psutil py-cpuinfo
```

用一张全零图对比两种检测头。无需下载训练权重，CPU 即可运行。

```python
import torch
from ultralytics import YOLO

for name in ("yolov8.yaml", "yolov8-p2.yaml"):
    model = YOLO(f"ultralytics/cfg/models/v8/{name}").model.eval()
    with torch.inference_mode():
        _, maps = model(torch.zeros(1, 3, 640, 640))
    print(name, [m.shape[-1] for m in maps])
```

```text
yolov8.yaml [80, 40, 20]
yolov8-p2.yaml [160, 80, 40, 20]
```

<details>
<summary><strong>数据集与训练</strong></summary>

[航拍数据](models/yolo/detect/datasets/VEDIA) 包含 995 张训练图和 249 张验证图，分为 Car、Truck、Boat、Tractor、Camping、Pickup、Plane、Others 和 Vans 共 9 类。

1. 将 [VEDIA.yaml](cfg/datasets/VEDIA.yaml) 中的 `path` 改为本机 `ultralytics/models/yolo/detect/datasets/VEDIA` 的绝对路径。
2. 在 [train.py](train.py) 中替换模型和数据集路径。原脚本默认选用 YOLOv3，复现上面的 P2 结构时请改用 `ultralytics/cfg/models/v8/yolov8-p2.yaml`。
3. 从仓库上一级目录运行 `python -m ultralytics.train`。脚本默认训练 200 轮，结束后导出 ONNX，导出前需安装 `onnx`。

</details>

<details>
<summary><strong>批量预测与热力图</strong></summary>

- [mypre.py](mypre.py) 用于批量预测。修改权重、输入目录、输出目录和设备，默认使用 GPU 0。
- [yolov8_heatmap.py](yolov8_heatmap.py) 用于生成 Grad-CAM 热力图，需另装 `grad-cam`，并指定匹配的模型配置、权重和输入图片。

**两个脚本都会先删除已有输出目录。** 请为每次实验指定尚未使用的输出路径，尤其注意热力图脚本默认使用的 `sc2`。仓库没有附带示例使用的 `best.pt`，请换成自己训练的权重。

</details>

---

基于 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/tree/v8.0.198) 开展实验，原始源码标注 AGPL-3.0。更多实现见 [模块配置](cfg/models/v8/module) · [网络层](nn/modules/conv.py) · [模型解析](nn/tasks.py)。
