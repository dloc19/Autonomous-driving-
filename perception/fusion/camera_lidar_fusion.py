"""
Camera-LiDAR Fusion
=====================
Kết hợp kết quả detection từ camera (2D) và LiDAR (3D).
Late fusion: kết hợp ở mức kết quả detection.
"""

import numpy as np
from .calibration import project_to_2d


class CameraLidarFusion:
    """Late fusion giữa camera 2D detection và LiDAR 3D obstacles."""

    def __init__(self, K, iou_threshold=0.3):
        """
        Args:
            K: Camera intrinsic matrix (3x3).
            iou_threshold: Ngưỡng IoU để match detections.
        """
        self.K = K
        self.iou_threshold = iou_threshold

    def fuse(self, camera_detections, lidar_obstacles, camera_points_3d):
        """
        Kết hợp camera detections với LiDAR obstacles.

        Args:
            camera_detections: List of [x1, y1, x2, y2, conf, cls].
            lidar_obstacles: List of obstacle dicts (from ObstacleDetector).
            camera_points_3d: LiDAR points đã transform sang camera coords.

        Returns:
            list: Fused detections với khoảng cách 3D.
        """
        fused = []

        for cam_det in camera_detections:
            x1, y1, x2, y2 = cam_det[:4]
            best_distance = None

            for obs in lidar_obstacles:
                centroid = np.array(obs['centroid']).reshape(3, 1)
                proj = project_to_2d(centroid, self.K)

                if proj is not None and len(proj) > 0:
                    px, py = proj[0, 0], proj[0, 1]

                    # Kiểm tra xem centroid có nằm trong bbox không
                    if x1 <= px <= x2 and y1 <= py <= y2:
                        distance = np.linalg.norm(obs['centroid'])
                        if best_distance is None or distance < best_distance:
                            best_distance = distance

            fused.append({
                'bbox': cam_det[:4],
                'confidence': cam_det[4] if len(cam_det) > 4 else 1.0,
                'class_id': int(cam_det[5]) if len(cam_det) > 5 else 0,
                'distance_3d': best_distance
            })

        return fused
