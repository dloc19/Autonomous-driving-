"""
Depth Estimation Module
========================
Ước lượng khoảng cách sử dụng:
- CARLA depth camera (ground truth)
- Monocular depth estimation (MiDaS/DPT) - TODO Phase 3
"""

import numpy as np


class DepthProcessor:
    """Xử lý depth map từ CARLA depth camera."""

    @staticmethod
    def carla_depth_to_meters(depth_image):
        """
        Chuyển CARLA depth buffer sang khoảng cách (mét).
        CARLA depth encoding: R + G*256 + B*256*256 (normalized 0-1, max 1000m).

        Args:
            depth_image: Ảnh depth raw từ CARLA (H, W, 4) BGRA uint8.

        Returns:
            np.ndarray: Depth map (H, W) float32 tính bằng mét.
        """
        # CARLA encoding: depth = (R + G*256 + B*65536) / (256^3 - 1) * 1000
        depth_image = depth_image.astype(np.float32)
        normalized = (depth_image[:, :, 2]
                      + depth_image[:, :, 1] * 256
                      + depth_image[:, :, 0] * 65536)
        normalized /= (256 * 256 * 256 - 1)
        depth_meters = normalized * 1000.0  # Max range 1000m

        return depth_meters

    @staticmethod
    def get_distance_at_point(depth_map, x, y):
        """
        Lấy khoảng cách tại điểm (x, y) trên depth map.

        Args:
            depth_map: Depth map (H, W) float, đơn vị mét.
            x: Tọa độ x (pixel).
            y: Tọa độ y (pixel).

        Returns:
            float: Khoảng cách tính bằng mét.
        """
        h, w = depth_map.shape
        x = np.clip(x, 0, w - 1)
        y = np.clip(y, 0, h - 1)
        return depth_map[int(y), int(x)]

    @staticmethod
    def get_distance_in_bbox(depth_map, bbox):
        """
        Tính khoảng cách trung bình trong bounding box.

        Args:
            depth_map: Depth map (H, W) float, đơn vị mét.
            bbox: [x1, y1, x2, y2].

        Returns:
            float: Khoảng cách trung bình (mét).
        """
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        region = depth_map[y1:y2, x1:x2]
        if region.size == 0:
            return float('inf')

        # Dùng median thay vì mean để robust hơn
        return float(np.median(region))
