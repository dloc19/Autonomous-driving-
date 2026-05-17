"""
Point Cloud Processor
======================
Tiền xử lý LiDAR point cloud: lọc nhiễu, voxel grid downsampling, ROI filter.
"""

import numpy as np


class PointCloudProcessor:
    """Xử lý và lọc point cloud từ LiDAR."""

    def __init__(self, voxel_size=0.1, roi_range=None):
        """
        Args:
            voxel_size: Kích thước voxel cho downsampling (mét).
            roi_range: Dict {x: (min, max), y: (min, max), z: (min, max)}.
        """
        self.voxel_size = voxel_size
        self.roi_range = roi_range or {
            'x': (-50, 50),
            'y': (-50, 50),
            'z': (-3, 10)
        }

    def filter_roi(self, points):
        """
        Lọc points trong vùng quan tâm (ROI).

        Args:
            points: numpy array (N, 4) - x, y, z, intensity.

        Returns:
            np.ndarray: Points đã lọc.
        """
        mask = (
            (points[:, 0] >= self.roi_range['x'][0]) &
            (points[:, 0] <= self.roi_range['x'][1]) &
            (points[:, 1] >= self.roi_range['y'][0]) &
            (points[:, 1] <= self.roi_range['y'][1]) &
            (points[:, 2] >= self.roi_range['z'][0]) &
            (points[:, 2] <= self.roi_range['z'][1])
        )
        return points[mask]

    def voxel_downsample(self, points):
        """
        Voxel grid downsampling để giảm số lượng points.

        Args:
            points: numpy array (N, 4).

        Returns:
            np.ndarray: Points đã downsample.
        """
        try:
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points[:, :3])
            down_pcd = pcd.voxel_down_sample(voxel_size=self.voxel_size)
            down_points = np.asarray(down_pcd.points)
            # Thêm intensity = 1.0 cho các points đã downsample
            intensity = np.ones((down_points.shape[0], 1))
            return np.hstack([down_points, intensity])
        except ImportError:
            print("[WARNING] open3d chưa cài. Trả về points gốc.")
            return points

    def process(self, points):
        """
        Pipeline xử lý point cloud đầy đủ.

        Args:
            points: Raw point cloud (N, 4).

        Returns:
            np.ndarray: Processed points.
        """
        points = self.filter_roi(points)
        points = self.voxel_downsample(points)
        return points
