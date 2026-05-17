# 🚗 Autonomous Driving with CARLA Simulator

Đồ án xe tự hành sử dụng CARLA 0.9.13 Simulator + PyTorch.  
Tập trung vào **Perception Pipeline**: Image Processing, Object Detection, Semantic Segmentation, Lane Detection, và Camera-LiDAR Sensor Fusion.

## 📋 Yêu Cầu

- **CARLA Simulator** 0.9.13
- **Python** 3.7+
- **PyTorch** 1.12+
- **CUDA** (recommended cho training)

## 🚀 Cài Đặt

```bash
# 1. Clone repository
git clone https://github.com/<username>/autonomous-driving-carla.git

# 2. Tạo virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

# 3. Cài dependencies
pip install -r requirements.txt
```

## 📁 Cấu Trúc Dự Án

```
autonomous_driving/
├── config/settings.yaml              # Cấu hình hệ thống
├── data_collection/                  # Thu thập dữ liệu từ CARLA
│   ├── sync_collector.py             # Thu thập đồng bộ multi-sensor
│   ├── traffic_scenario.py           # Tạo kịch bản giao thông
│   └── data_validator.py             # Kiểm tra dataset
├── perception/                       # Perception Pipeline
│   ├── image_processing/             # Xử lý ảnh
│   │   ├── preprocessor.py           # Tiền xử lý & augmentation
│   │   ├── lane_detection.py         # Phát hiện làn đường
│   │   ├── object_detection.py       # YOLOv8 object detection
│   │   ├── semantic_segmentation.py  # DeepLabV3+ segmentation
│   │   ├── traffic_light.py          # Phân loại đèn giao thông
│   │   └── depth_estimation.py       # Ước lượng độ sâu
│   ├── lidar_processing/             # Xử lý LiDAR
│   │   ├── pointcloud_processor.py   # Lọc & downsample
│   │   ├── ground_segmentation.py    # RANSAC tách mặt đất
│   │   └── obstacle_detection.py     # DBSCAN clustering
│   └── fusion/                       # Sensor Fusion
│       ├── calibration.py            # Hiệu chuẩn Camera-LiDAR
│       └── camera_lidar_fusion.py    # Late fusion
├── planning/                         # Path Planning
├── control/                          # Vehicle Control (PID)
├── models/                           # Neural Networks & Training
├── utils/                            # Utilities
├── dataset/                          # Training data
├── evaluation/                       # Benchmarks
└── main.py                           # Entry point
```

## 🎮 Sử Dụng

```bash
# Bước 1: Khởi động CARLA server
# Chạy CarlaUE4.exe

# Bước 2: Thu thập dữ liệu
python main.py --mode collect --frames 5000

# Bước 3: Kiểm tra dataset
python main.py --mode validate --output dataset/raw/<session>

# Bước 4: Chạy perception demo
python main.py --mode perception
```

## 🔬 Perception Pipeline

| Module | Phương pháp | Framework |
|--------|-------------|-----------|
| Lane Detection | Canny + Hough (baseline) → LaneNet | OpenCV / PyTorch |
| Object Detection | YOLOv8 | Ultralytics + PyTorch |
| Semantic Segmentation | DeepLabV3+ (ResNet101) | PyTorch (torchvision) |
| Traffic Light | HSV color (baseline) → CNN | OpenCV / PyTorch |
| Depth Estimation | CARLA depth camera | NumPy |
| LiDAR Processing | RANSAC + DBSCAN | Open3D + scikit-learn |
| Sensor Fusion | Late fusion Camera-LiDAR | NumPy |

## 📊 Metrics

- **Object Detection**: mAP@0.5, mAP@0.5:0.95, Precision, Recall
- **Segmentation**: mIoU, Pixel Accuracy, Dice Coefficient
- **Lane Detection**: Accuracy, F1-score
- **Depth**: RMSE, Absolute Relative Error, δ < 1.25

## 📝 License

MIT License
