"""
Image Preprocessor
===================
Tiền xử lý ảnh: resize, normalize, augmentation.
Sử dụng cho tất cả các task trong perception pipeline.
"""

import cv2
import numpy as np
import torch
from torchvision import transforms


class ImagePreprocessor:
    """Pipeline tiền xử lý ảnh cho training và inference."""

    def __init__(self, config):
        """
        Args:
            config: Dictionary cấu hình image_processing.
        """
        self.input_size = tuple(config['image_processing']['input_size'])  # (W, H)
        self.mean = config['image_processing']['normalize']['mean']
        self.std = config['image_processing']['normalize']['std']

        # PyTorch transforms cho training
        self.train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.input_size[1], self.input_size[0])),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

        # PyTorch transforms cho inference (không augmentation)
        self.val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.input_size[1], self.input_size[0])),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

    def preprocess_cv2(self, image, target_size=None):
        """
        Tiền xử lý bằng OpenCV (cho classical CV pipeline).

        Args:
            image: Ảnh numpy BGR (H, W, 3).
            target_size: (width, height) hoặc None dùng default.

        Returns:
            np.ndarray: Ảnh đã xử lý.
        """
        if target_size is None:
            target_size = self.input_size

        # Resize
        processed = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)

        return processed

    def to_tensor(self, image, is_training=False):
        """
        Chuyển ảnh numpy sang PyTorch tensor (có normalize + augmentation).

        Args:
            image: Ảnh numpy RGB (H, W, 3) uint8.
            is_training: True để áp dụng augmentation.

        Returns:
            torch.Tensor: Tensor (3, H, W) đã normalize.
        """
        if is_training:
            return self.train_transform(image)
        else:
            return self.val_transform(image)

    def extract_roi(self, image, roi_ratio=0.4):
        """
        Trích xuất Region of Interest (phần dưới ảnh cho lane detection).

        Args:
            image: Ảnh numpy (H, W, 3).
            roi_ratio: Tỷ lệ phần dưới ảnh cần giữ (0.4 = 40% dưới).

        Returns:
            np.ndarray: Ảnh ROI.
        """
        h = image.shape[0]
        start_y = int(h * (1 - roi_ratio))
        return image[start_y:, :]

    @staticmethod
    def bgr_to_rgb(image):
        """Chuyển BGR sang RGB."""
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def to_grayscale(image):
        """Chuyển sang ảnh xám."""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    @staticmethod
    def to_hsv(image):
        """Chuyển BGR sang HSV."""
        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
