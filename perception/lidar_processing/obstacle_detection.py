"""
Obstacle Detection
===================
Phát hiện chướng ngại vật từ point cloud sử dụng DBSCAN clustering.
"""

import numpy as np
from sklearn.cluster import DBSCAN


class ObstacleDetector:
    """DBSCAN-based obstacle clustering from point cloud."""

    def __init__(self, eps=0.5, min_samples=10):
        self.eps = eps
        self.min_samples = min_samples

    def detect(self, obstacle_points):
        """
        Gom cụm các obstacle points thành vật thể riêng biệt.

        Args:
            obstacle_points: numpy array (N, 3+) - points đã loại mặt đất.

        Returns:
            list: List of dicts {
                'points': numpy array,
                'centroid': (x, y, z),
                'bbox_3d': (min_xyz, max_xyz)
            }
        """
        if len(obstacle_points) < self.min_samples:
            return []

        clustering = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        labels = clustering.fit_predict(obstacle_points[:, :3])

        obstacles = []
        unique_labels = set(labels)
        unique_labels.discard(-1)  # Bỏ noise

        for label in unique_labels:
            cluster_mask = labels == label
            cluster_points = obstacle_points[cluster_mask]

            centroid = cluster_points[:, :3].mean(axis=0)
            min_xyz = cluster_points[:, :3].min(axis=0)
            max_xyz = cluster_points[:, :3].max(axis=0)

            obstacles.append({
                'points': cluster_points,
                'centroid': tuple(centroid),
                'bbox_3d': (tuple(min_xyz), tuple(max_xyz)),
                'num_points': len(cluster_points)
            })

        return obstacles
