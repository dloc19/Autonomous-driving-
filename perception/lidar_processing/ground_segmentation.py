"""
Ground Segmentation
====================
Tách mặt đất khỏi point cloud sử dụng RANSAC Plane Fitting.
"""

import numpy as np


class GroundSegmenter:
    """RANSAC-based ground plane segmentation."""

    def __init__(self, distance_threshold=0.2, max_iterations=1000):
        self.distance_threshold = distance_threshold
        self.max_iterations = max_iterations

    def segment(self, points):
        """
        Tách mặt đất khỏi point cloud.

        Args:
            points: numpy array (N, 3+) - x, y, z, [intensity].

        Returns:
            tuple: (ground_points, obstacle_points)
        """
        try:
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points[:, :3])

            plane_model, inliers = pcd.segment_plane(
                distance_threshold=self.distance_threshold,
                ransac_n=3,
                num_iterations=self.max_iterations
            )

            ground_mask = np.zeros(len(points), dtype=bool)
            ground_mask[inliers] = True

            return points[ground_mask], points[~ground_mask]

        except ImportError:
            # Fallback: simple height-based filtering
            ground_mask = points[:, 2] < -1.5  # Points below -1.5m
            return points[ground_mask], points[~ground_mask]
