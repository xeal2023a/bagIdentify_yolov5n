# Bag Identification ROS2 Node

基于 YOLOv5 的书包识别系统，使用 ROS2 Humble 调用 YOLO 模型识别视频中的书包目标。

## 系统架构（微服务模式）

```
┌─────────────────────────────────────────────────────────────────┐
│                     run_bag_identify.sh                         │
│  ┌─────────────────────────┐    ┌─────────────────────────────┐ │
│  │  YOLO Service           │    │  ROS2 Node                  │ │
│  │  (Flask + Conda Python) │◄──►│  (rclpy + System Python)    │ │
│  │  Port 5000              │ HTTP│  bag_identify_node         │ │
│  └─────────────────────────┘    └─────────────────────────────┘ │
│           │                              │                       │
│           ▼                              ▼                       │
│  ┌─────────────────┐           ┌─────────────────┐              │
│  │  YOLOv5 Model   │           │  OpenCV Display │              │
│  │  best.pt        │           │  cv2.imshow()   │              │
│  └─────────────────┘           └─────────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

## 为什么用微服务架构？

| 问题 | 解决方案 |
|------|---------|
| conda Python 3.8 与 ROS2 Humble (需要 Python 3.10) 不兼容 | YOLO 推理放在 conda 服务中，ROS2 节点放在系统 Python 中 |
| 通过 HTTP 解耦 | 两边可以独立运行、升级 |

## 文件结构

```
~/bag_ros2/
├── README.md                 # 本文件
├── yolo_service.py          # YOLO 推理服务（conda 环境）
├── run_bag_identify.sh      # 启动脚本
└── src/bag_identify/
    ├── package.xml
    ├── setup.py
    └── bag_identify/
        ├── __init__.py
        ├── bag_identify_node.py  # ROS2 节点
        └── resource/
```

## 工作流程

```
1. run_bag_identify.sh
   ├── 启动 yolo_service.py (conda env) → 加载 best.pt 模型
   ├── 等待服务就绪
   └── 启动 bag_identify_node (系统 Python)

2. bag_identify_node (ROS2)
   ├── cv2.VideoCapture() 读取视频帧
   ├── base64 编码帧
   ├── HTTP POST 到 http://localhost:5000/detect
   └── 接收检测结果，在帧上画框，cv2.imshow() 显示

3. yolo_service.py (Flask)
   ├── 接收 base64 图片
   ├── 预处理（letterbox，保持宽高比）
   ├── model() 推理
   ├── scale_boxes() 坐标映射回原图尺寸
   └── 返回检测结果 JSON
```

## 预处理说明（与 detect.py 一致）

YOLO 官方 detect.py 使用 letterbox 保持宽高比 resize，本系统完全复用其逻辑：

```python
# 保持宽高比 resize（不同于简单的 cv2.resize）
img = letterbox(frame, imgsz, stride=stride, auto=True)[0]

# 坐标映射回原图尺寸
det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
```

## 模型配置

- **当前模型**: `/home/zhongxiaye/bag/yolov5/runs/train/exp5_cpu_finetune/weights/best.pt`
- **类别名**: schoolbag

如需更换模型，修改 `yolo_service.py` 中的：
```python
model_path = '/path/to/your/model/weights/best.pt'
```

## 视频配置

当前视频: `/home/zhongxiaye/bag/VID_20260328_224947.mp4`

如需更换视频，修改 `bag_identify_node.py` 中的 `video_path` 参数，或重新构建包：
```python
self.declare_parameter('video_path', '/path/to/your/video.mp4')
```

## 构建与运行

### 构建包
```bash
cd ~/bag_ros2
colcon build --packages-select bag_identify
```

### 运行
```bash
cd ~/bag_ros2
./run_bag_identify.sh
```

### 分步运行（如需调试）
```bash
# 终端1：启动 YOLO 服务
source ~/miniconda3/etc/profile.d/conda.sh
conda activate bagIdentify
cd ~/bag_ros2
python3 yolo_service.py

# 终端2：启动 ROS2 节点
cd ~/bag_ros2
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run bag_identify bag_identify_node
```

## ROS2 节点参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `yolo_service_url` | string | `http://localhost:5000/detect` | YOLO 服务地址 |
| `video_path` | string | `/home/zhongxiaye/bag/VID_20260328_224947.mp4` | 视频文件路径 |
| `show_display` | bool | `True` | 是否显示视频窗口 |

## API 接口

### POST /detect
检测单张图片

**请求**:
```json
{
  "image": "<base64 encoded image>"
}
```

**响应**:
```json
{
  "success": true,
  "detections": [
    {
      "box": [x1, y1, x2, y2],
      "confidence": 0.85,
      "class": 0
    }
  ]
}
```

### GET /health
健康检查

**响应**:
```json
{
  "status": "ok",
  "model_loaded": true
}
```

## 训练新模型

如需重新训练 YOLOv5 模型：

```bash
cd ~/bag/yolov5
python train.py \
  --img 640 \
  --batch 4 \
  --epochs 50 \
  --data your_data.yaml \
  --weights runs/train/exp5_cpu_finetune/weights/best.pt \
  --project runs/train \
  --name exp6 \
  --device cpu
```

训练完成后，更新 `yolo_service.py` 中的 `model_path` 为新模型路径。
