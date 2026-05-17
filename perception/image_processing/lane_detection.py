"""
Lane Detection Module
======================
Phát hiện làn đường sử dụng:
- Classical: Canny Edge Detection + Hough Transform (baseline)
- Deep Learning: LaneNet (advanced) - sẽ implement ở Phase 3

Thuật toán Classical pipeline:
    RGB → Grayscale → GaussianBlur → Canny → ROI Mask → Hough Lines → Lane Fitting
"""

import cv2
import numpy as np


class ClassicalLaneDetector:
    """
    Phát hiện làn đường bằng phương pháp truyền thống (Canny + Hough).
    Dùng làm baseline để so sánh với Deep Learning.
    """

    def __init__(self, config=None):
        # Canny parameters
        self.canny_low = 50
        self.canny_high = 150

        # Hough parameters
        self.hough_rho = 2
        self.hough_theta = np.pi / 180
        self.hough_threshold = 50
        self.hough_min_line_length = 40
        self.hough_max_line_gap = 150

        # ROI
        self.roi_vertices = None  # Sẽ tính dựa trên kích thước ảnh

    def _create_roi_mask(self, image):
        """Tạo mask cho vùng quan tâm (hình thang phía dưới ảnh)."""
        h, w = image.shape[:2]
        mask = np.zeros_like(image)

        vertices = np.array([[
            (int(w * 0.05), h),           # Bottom left
            (int(w * 0.40), int(h * 0.6)), # Top left
            (int(w * 0.60), int(h * 0.6)), # Top right
            (int(w * 0.95), h),            # Bottom right
        ]], dtype=np.int32)

        cv2.fillPoly(mask, vertices, 255)
        return cv2.bitwise_and(image, mask)

    def _classify_lines(self, lines, image_center_x):
        """Phân loại đường thẳng thành làn trái / làn phải dựa trên slope."""
        left_lines = []
        right_lines = []

        if lines is None:
            return left_lines, right_lines

        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue

            slope = (y2 - y1) / (x2 - x1)

            # Lọc slope quá nhỏ (gần ngang)
            if abs(slope) < 0.3:
                continue

            if slope < 0 and x1 < image_center_x:
                left_lines.append(line[0])
            elif slope > 0 and x1 > image_center_x:
                right_lines.append(line[0])

        return left_lines, right_lines

    def _average_lane(self, lines, image_height):
        """Tính đường trung bình từ nhiều đường phát hiện được."""
        if not lines:
            return None

        x_coords = []
        y_coords = []
        for x1, y1, x2, y2 in lines:
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])

        # Fit đường thẳng (bậc 1) hoặc đường cong (bậc 2)
        try:
            poly = np.polyfit(y_coords, x_coords, deg=1)
        except (np.RankWarning, ValueError):
            return None

        y_start = image_height
        y_end = int(image_height * 0.6)

        x_start = int(np.polyval(poly, y_start))
        x_end = int(np.polyval(poly, y_end))

        return [(x_start, y_start), (x_end, y_end)]

    def detect(self, image):
        """
        Phát hiện làn đường từ ảnh RGB.

        Args:
            image: Ảnh numpy BGR (H, W, 3).

        Returns:
            dict: {
                'left_lane': [(x,y), ...] hoặc None,
                'right_lane': [(x,y), ...] hoặc None,
                'debug_image': ảnh debug với edges & lines
            }
        """
        h, w = image.shape[:2]

        # 1. Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 2. Gaussian Blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 3. Canny Edge Detection
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)

        # 4. ROI Mask
        roi_edges = self._create_roi_mask(edges)

        # 5. Hough Line Transform
        lines = cv2.HoughLinesP(
            roi_edges,
            rho=self.hough_rho,
            theta=self.hough_theta,
            threshold=self.hough_threshold,
            minLineLength=self.hough_min_line_length,
            maxLineGap=self.hough_max_line_gap
        )

        # 6. Phân loại và trung bình hóa
        left_lines, right_lines = self._classify_lines(lines, w // 2)
        left_lane = self._average_lane(left_lines, h)
        right_lane = self._average_lane(right_lines, h)

        return {
            'left_lane': left_lane,
            'right_lane': right_lane,
            'edges': roi_edges
        }


# ====================================================
# TODO Phase 3: LaneNet Deep Learning Implementation
# ====================================================
# class LaneNetDetector:
#     """
#     LaneNet: Instance segmentation cho lane detection.
#     Architecture: ENet encoder + binary/instance decoder
#     Paper: "Towards End-to-End Lane Detection: an Instance Segmentation Approach"
#     """
#     def __init__(self, model_path=None, device='cuda'):
#         pass
#
#     def detect(self, image):
#         pass
