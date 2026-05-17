"""
Object Detection Module
========================
Phát hiện vật thể sử dụng YOLOv8 (Ultralytics) với PyTorch.
Classes: vehicle, pedestrian, traffic_light, traffic_sign.

Usage:
    detector = ObjectDetector(config)
    results = detector.detect(image)
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class ObjectDetector:
    """
    Object Detection sử dụng YOLOv8.
    Hỗ trợ pretrained model và fine-tuning trên CARLA dataset.
    """

    # Mapping classes cho CARLA
    CARLA_CLASSES = {
        0: 'vehicle',
        1: 'pedestrian',
        2: 'traffic_light',
        3: 'traffic_sign'
    }

    def __init__(self, config, model_path=None):
        """
        Args:
            config: Dictionary cấu hình.
            model_path: Đường dẫn tới model weights. None = dùng pretrained.
        """
        self.config = config
        model_cfg = config['models']['object_detection']

        self.model_type = model_cfg['type']
        self.conf_threshold = model_cfg['confidence_threshold']
        self.iou_threshold = model_cfg['iou_threshold']
        self.device = config['training']['device']

        self.model = None
        self._load_model(model_path)

    def _load_model(self, model_path):
        """Load YOLOv8 model."""
        try:
            from ultralytics import YOLO

            if model_path and os.path.exists(model_path):
                # Load custom trained model
                self.model = YOLO(model_path)
                print(f"[INFO] Loaded custom model: {model_path}")
            else:
                # Load pretrained model
                self.model = YOLO(f'{self.model_type}.pt')
                print(f"[INFO] Loaded pretrained model: {self.model_type}")

        except ImportError:
            print("[WARNING] ultralytics chưa được cài. Chạy: pip install ultralytics")
            self.model = None

    def detect(self, image, verbose=False):
        """
        Phát hiện vật thể trong ảnh.

        Args:
            image: Ảnh numpy BGR (H, W, 3).
            verbose: In chi tiết kết quả.

        Returns:
            list: List of [x1, y1, x2, y2, confidence, class_id].
        """
        if self.model is None:
            return []

        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=verbose
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    detections.append([x1, y1, x2, y2, conf, cls_id])

        return detections

    def train(self, data_yaml, epochs=None, batch_size=None):
        """
        Fine-tune YOLOv8 trên CARLA dataset.

        Args:
            data_yaml: Đường dẫn tới file data.yaml cho YOLOv8.
            epochs: Số epoch training.
            batch_size: Batch size.
        """
        if self.model is None:
            print("[ERROR] Model chưa được load.")
            return

        train_cfg = self.config['training']
        epochs = epochs or train_cfg['epochs']
        batch_size = batch_size or train_cfg['batch_size']

        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=self.config['image_processing']['input_size'][0],
            device=self.device,
            workers=train_cfg['num_workers'],
            project='models/checkpoints',
            name='yolov8_carla'
        )

        return results
