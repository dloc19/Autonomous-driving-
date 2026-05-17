"""
Visualization Utilities
========================
Các hàm hiển thị và debug trực quan.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def show_image(image, title="Image", wait=0):
    """Hiển thị ảnh bằng OpenCV."""
    cv2.imshow(title, image)
    cv2.waitKey(wait)


def draw_bounding_boxes(image, detections, class_names=None, colors=None):
    """
    Vẽ bounding boxes lên ảnh.

    Args:
        image: Ảnh numpy (H, W, 3) BGR.
        detections: List of [x1, y1, x2, y2, confidence, class_id].
        class_names: Dict {class_id: name}.
        colors: Dict {class_id: (B, G, R)}.

    Returns:
        np.ndarray: Ảnh đã vẽ bounding boxes.
    """
    img = image.copy()
    default_colors = {
        0: (0, 255, 0),    # vehicle - xanh lá
        1: (0, 0, 255),    # pedestrian - đỏ
        2: (0, 255, 255),  # traffic_light - vàng
        3: (255, 0, 0),    # traffic_sign - xanh dương
    }
    if colors is None:
        colors = default_colors

    for det in detections:
        x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
        conf = det[4] if len(det) > 4 else 1.0
        cls_id = int(det[5]) if len(det) > 5 else 0

        color = colors.get(cls_id, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        label = f"{class_names.get(cls_id, str(cls_id))}: {conf:.2f}" if class_names else f"{conf:.2f}"
        cv2.putText(img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return img


def draw_lanes(image, left_lane, right_lane, color=(0, 255, 0), thickness=5):
    """
    Vẽ làn đường lên ảnh.

    Args:
        image: Ảnh numpy (H, W, 3).
        left_lane: Numpy array điểm làn trái [(x, y), ...].
        right_lane: Numpy array điểm làn phải [(x, y), ...].
        color: Màu vẽ (B, G, R).
        thickness: Độ dày đường kẻ.

    Returns:
        np.ndarray: Ảnh đã vẽ làn đường.
    """
    img = image.copy()
    overlay = img.copy()

    if left_lane is not None and len(left_lane) > 1:
        pts_left = np.array(left_lane, dtype=np.int32)
        cv2.polylines(img, [pts_left], False, color, thickness)

    if right_lane is not None and len(right_lane) > 1:
        pts_right = np.array(right_lane, dtype=np.int32)
        cv2.polylines(img, [pts_right], False, color, thickness)

    # Vẽ vùng lái xe an toàn (lane area)
    if (left_lane is not None and right_lane is not None
            and len(left_lane) > 1 and len(right_lane) > 1):
        pts = np.vstack([
            np.array(left_lane, dtype=np.int32),
            np.array(right_lane[::-1], dtype=np.int32)
        ])
        cv2.fillPoly(overlay, [pts], (0, 255, 0))
        img = cv2.addWeighted(overlay, 0.3, img, 0.7, 0)

    return img


def visualize_semantic(semantic_image, palette=None):
    """
    Chuyển semantic segmentation map sang ảnh màu.

    Args:
        semantic_image: Ảnh segmentation (H, W) với class IDs.
        palette: Dict {class_id: (R, G, B)} hoặc None dùng CARLA palette.

    Returns:
        np.ndarray: Ảnh màu (H, W, 3) RGB.
    """
    if palette is None:
        # CARLA default palette
        palette = {
            0: (0, 0, 0),        # Unlabeled
            1: (70, 70, 70),     # Building
            2: (100, 40, 40),    # Fence
            3: (55, 90, 80),     # Other
            4: (220, 20, 60),    # Pedestrian
            5: (153, 153, 153),  # Pole
            6: (157, 234, 50),   # RoadLine
            7: (128, 64, 128),   # Road
            8: (244, 35, 232),   # SideWalk
            9: (107, 142, 35),   # Vegetation
            10: (0, 0, 142),     # Vehicles
            11: (102, 102, 156), # Wall
            12: (220, 220, 0),   # TrafficSign
        }

    h, w = semantic_image.shape[:2]
    color_image = np.zeros((h, w, 3), dtype=np.uint8)

    for cls_id, color in palette.items():
        mask = semantic_image == cls_id
        color_image[mask] = color

    return color_image


def visualize_depth(depth_image, max_depth=1000.0):
    """
    Chuyển depth map sang ảnh màu dễ nhìn.

    Args:
        depth_image: Depth map (H, W) float, đơn vị mét.
        max_depth: Khoảng cách tối đa để normalize.

    Returns:
        np.ndarray: Ảnh depth đã colormap (H, W, 3).
    """
    normalized = np.clip(depth_image / max_depth, 0, 1)
    depth_colored = (plt.cm.plasma(normalized)[:, :, :3] * 255).astype(np.uint8)
    return depth_colored


def plot_training_curves(train_losses, val_losses, metric_name="Loss", save_path=None):
    """
    Vẽ biểu đồ training/validation loss.

    Args:
        train_losses: List train loss theo epoch.
        val_losses: List validation loss theo epoch.
        metric_name: Tên metric.
        save_path: Đường dẫn lưu hình. None = chỉ hiển thị.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label=f'Train {metric_name}', linewidth=2)
    plt.plot(val_losses, label=f'Val {metric_name}', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel(metric_name)
    plt.title(f'Training & Validation {metric_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] Saved plot to {save_path}")
    else:
        plt.show()

    plt.close()
