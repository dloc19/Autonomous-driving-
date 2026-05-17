"""
Camera-LiDAR Calibration
==========================
Tính toán ma trận chuyển đổi tọa độ giữa camera và LiDAR.
"""

import numpy as np


def get_camera_intrinsic(image_w, image_h, fov):
    """
    Tính ma trận intrinsic K của camera.

    Returns:
        np.ndarray: Ma trận K (3x3).
    """
    focal = image_w / (2.0 * np.tan(fov * np.pi / 360.0))
    K = np.identity(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = image_w / 2.0
    K[1, 2] = image_h / 2.0
    return K


def transform_lidar_to_camera(lidar_points, lidar_transform, camera_transform):
    """
    Chuyển đổi LiDAR points sang tọa độ camera.

    Args:
        lidar_points: numpy array (N, 3) - x, y, z trong LiDAR space.
        lidar_transform: carla.Transform của LiDAR.
        camera_transform: carla.Transform của camera.

    Returns:
        np.ndarray: Points trong camera coordinate (3, N).
    """
    # Homogeneous coordinates (4, N)
    points_h = np.vstack([lidar_points.T, np.ones(lidar_points.shape[0])])

    # LiDAR to World
    lidar_2_world = np.array(lidar_transform.get_matrix())
    world_points = lidar_2_world @ points_h

    # World to Camera
    world_2_camera = np.array(camera_transform.get_inverse_matrix())
    camera_points = world_2_camera @ world_points

    # UE4 to standard camera coordinates: (x,y,z) -> (y, -z, x)
    camera_coords = np.array([
        camera_points[1],
        -camera_points[2],
        camera_points[0]
    ])

    return camera_coords


def project_to_2d(camera_points_3d, K):
    """
    Chiếu 3D points lên mặt phẳng ảnh 2D.

    Args:
        camera_points_3d: (3, N) points trong camera space.
        K: Ma trận intrinsic (3, 3).

    Returns:
        np.ndarray: 2D points (N, 3) - u, v, depth.
    """
    points_2d = K @ camera_points_3d
    points_2d = np.array([
        points_2d[0] / points_2d[2],
        points_2d[1] / points_2d[2],
        points_2d[2]
    ]).T

    return points_2d
