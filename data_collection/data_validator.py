"""
Data Validator
===============
Kiểm tra và thống kê chất lượng dataset đã thu thập.
"""

import os
import sys
import json
import glob
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import setup_logger


class DataValidator:
    """Kiểm tra tính toàn vẹn và thống kê dataset."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.logger = setup_logger('DataValidator')

    def validate(self):
        """Chạy toàn bộ kiểm tra và in báo cáo."""
        self.logger.info(f"Đang kiểm tra dataset: {self.data_dir}")

        report = {}
        subdirs = ['rgb', 'depth', 'semantic', 'lidar', 'telemetry']

        for subdir in subdirs:
            path = os.path.join(self.data_dir, subdir)
            if not os.path.exists(path):
                report[subdir] = {'count': 0, 'status': 'MISSING'}
                continue

            if subdir == 'lidar':
                files = glob.glob(os.path.join(path, '*.npy'))
            elif subdir == 'telemetry':
                files = glob.glob(os.path.join(path, '*.json'))
            else:
                files = glob.glob(os.path.join(path, '*.png'))

            report[subdir] = {
                'count': len(files),
                'status': 'OK' if len(files) > 0 else 'EMPTY'
            }

        # Kiểm tra đồng bộ
        counts = [r['count'] for r in report.values() if r['status'] == 'OK']
        sync_ok = len(set(counts)) <= 1 if counts else False

        # In báo cáo
        self.logger.info("=" * 50)
        self.logger.info("   DATASET VALIDATION REPORT")
        self.logger.info("=" * 50)
        for subdir, info in report.items():
            status_icon = "✓" if info['status'] == 'OK' else "✗"
            self.logger.info(f"  {status_icon} {subdir:12s}: {info['count']:6d} files [{info['status']}]")

        self.logger.info("-" * 50)
        sync_icon = "✓" if sync_ok else "✗"
        self.logger.info(f"  {sync_icon} Synchronization: {'ALIGNED' if sync_ok else 'MISMATCH'}")
        self.logger.info("=" * 50)

        return report

    def get_telemetry_stats(self):
        """Phân tích thống kê từ telemetry data."""
        telemetry_dir = os.path.join(self.data_dir, 'telemetry')
        files = sorted(glob.glob(os.path.join(telemetry_dir, '*.json')))

        if not files:
            self.logger.warning("Không tìm thấy file telemetry.")
            return None

        speeds = []
        steers = []
        throttles = []
        brakes = []

        for f in files:
            with open(f, 'r') as fp:
                data = json.load(fp)
            speeds.append(data['speed_kmh'])
            steers.append(data['control']['steer'])
            throttles.append(data['control']['throttle'])
            brakes.append(data['control']['brake'])

        stats = {
            'num_frames': len(files),
            'speed': {'mean': np.mean(speeds), 'std': np.std(speeds),
                      'min': np.min(speeds), 'max': np.max(speeds)},
            'steer': {'mean': np.mean(steers), 'std': np.std(steers)},
            'throttle': {'mean': np.mean(throttles)},
            'brake': {'mean': np.mean(brakes)},
        }

        self.logger.info(f"Tốc độ TB: {stats['speed']['mean']:.1f} km/h "
                         f"(min={stats['speed']['min']:.1f}, max={stats['speed']['max']:.1f})")
        self.logger.info(f"Steering TB: {stats['steer']['mean']:.3f} "
                         f"(std={stats['steer']['std']:.3f})")

        return stats
