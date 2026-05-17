"""
Traffic Light Classification Module
======================================
Phân loại trạng thái đèn giao thông: Red, Yellow, Green.
"""

import cv2
import numpy as np


class TrafficLightClassifier:
    """
    Phân loại đèn giao thông bằng phương pháp màu sắc (HSV).
    Dùng làm baseline. Sẽ thêm CNN classifier ở Phase 3.
    """

    # HSV ranges cho mỗi màu đèn
    COLOR_RANGES = {
        'red': {
            'lower1': np.array([0, 100, 100]),
            'upper1': np.array([10, 255, 255]),
            'lower2': np.array([160, 100, 100]),
            'upper2': np.array([180, 255, 255]),
        },
        'yellow': {
            'lower': np.array([15, 100, 100]),
            'upper': np.array([35, 255, 255]),
        },
        'green': {
            'lower': np.array([40, 50, 50]),
            'upper': np.array([90, 255, 255]),
        }
    }

    def classify(self, traffic_light_crop):
        """
        Phân loại màu đèn giao thông từ ảnh crop.

        Args:
            traffic_light_crop: Ảnh BGR đã crop vùng đèn (H, W, 3).

        Returns:
            str: 'red', 'yellow', 'green', hoặc 'unknown'.
        """
        hsv = cv2.cvtColor(traffic_light_crop, cv2.COLOR_BGR2HSV)

        # Đếm pixel cho mỗi màu
        counts = {}

        # Red (2 ranges vì red wraps around 0/180)
        red_mask1 = cv2.inRange(hsv,
                                self.COLOR_RANGES['red']['lower1'],
                                self.COLOR_RANGES['red']['upper1'])
        red_mask2 = cv2.inRange(hsv,
                                self.COLOR_RANGES['red']['lower2'],
                                self.COLOR_RANGES['red']['upper2'])
        counts['red'] = cv2.countNonZero(red_mask1) + cv2.countNonZero(red_mask2)

        # Yellow
        yellow_mask = cv2.inRange(hsv,
                                  self.COLOR_RANGES['yellow']['lower'],
                                  self.COLOR_RANGES['yellow']['upper'])
        counts['yellow'] = cv2.countNonZero(yellow_mask)

        # Green
        green_mask = cv2.inRange(hsv,
                                 self.COLOR_RANGES['green']['lower'],
                                 self.COLOR_RANGES['green']['upper'])
        counts['green'] = cv2.countNonZero(green_mask)

        if max(counts.values()) == 0:
            return 'unknown'

        return max(counts, key=counts.get)


# TODO Phase 3: CNN-based Traffic Light Classifier
# class TrafficLightCNN:
#     """CNN classifier cho traffic light recognition."""
#     pass
