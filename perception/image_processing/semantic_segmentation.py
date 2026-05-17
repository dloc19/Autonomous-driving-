"""
Semantic Segmentation Module
==============================
Phân vùng ngữ nghĩa sử dụng DeepLabV3+ với PyTorch.
Ground truth từ CARLA sensor.camera.semantic_segmentation.

13 classes CARLA: Unlabeled, Building, Fence, Other, Pedestrian,
Pole, RoadLine, Road, SideWalk, Vegetation, Vehicles, Wall, TrafficSign.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class SemanticSegmentor:
    """
    Semantic Segmentation sử dụng DeepLabV3+ (torchvision).
    Train trên CARLA RGB images với ground truth từ semantic camera.
    """

    # CARLA class names
    CLASS_NAMES = [
        'Unlabeled', 'Building', 'Fence', 'Other', 'Pedestrian',
        'Pole', 'RoadLine', 'Road', 'SideWalk', 'Vegetation',
        'Vehicles', 'Wall', 'TrafficSign'
    ]

    def __init__(self, config, model_path=None):
        """
        Args:
            config: Dictionary cấu hình.
            model_path: Đường dẫn model đã train. None = pretrained backbone.
        """
        self.config = config
        self.device = config['training']['device']
        seg_cfg = config['models']['semantic_segmentation']

        self.num_classes = seg_cfg['num_classes']
        self.backbone = seg_cfg['backbone']

        self.model = self._build_model()

        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"[INFO] Loaded segmentation model: {model_path}")

        self.model.to(self.device)
        self.model.eval()

    def _build_model(self):
        """Khởi tạo DeepLabV3+ model."""
        if self.backbone == 'resnet101':
            model = models.segmentation.deeplabv3_resnet101(
                pretrained=True)
        elif self.backbone == 'resnet50':
            model = models.segmentation.deeplabv3_resnet50(
                pretrained=True)
        elif self.backbone == 'mobilenetv2':
            model = models.segmentation.deeplabv3_mobilenet_v3_large(
                pretrained=True)
        else:
            raise ValueError(f"Backbone không hỗ trợ: {self.backbone}")

        # Thay đổi classifier head cho số classes CARLA
        in_channels = model.classifier[4].in_channels
        model.classifier[4] = nn.Conv2d(in_channels, self.num_classes, kernel_size=1)

        # Thay đổi auxiliary classifier nếu có
        if model.aux_classifier is not None:
            in_channels_aux = model.aux_classifier[4].in_channels
            model.aux_classifier[4] = nn.Conv2d(in_channels_aux, self.num_classes, kernel_size=1)

        return model

    def predict(self, image_tensor):
        """
        Dự đoán semantic segmentation.

        Args:
            image_tensor: PyTorch tensor (1, 3, H, W) đã normalize.

        Returns:
            np.ndarray: Predicted class map (H, W) int.
        """
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            output = self.model(image_tensor)['out']
            pred = torch.argmax(output, dim=1).squeeze(0)
            return pred.cpu().numpy()

    def get_road_mask(self, prediction):
        """
        Trích xuất mask đường từ kết quả segmentation.

        Args:
            prediction: Predicted class map (H, W).

        Returns:
            np.ndarray: Binary mask (H, W) - 1 = road, 0 = not road.
        """
        road_class = 7      # Road
        roadline_class = 6   # RoadLine
        road_mask = np.logical_or(prediction == road_class,
                                  prediction == roadline_class)
        return road_mask.astype(np.uint8)
