"""
Autonomous Driving - Main Entry Point
========================================
Chạy toàn bộ pipeline xe tự hành trong CARLA.

Usage:
    # Thu thập dữ liệu
    python main.py --mode collect --frames 5000

    # Chạy perception demo
    python main.py --mode perception

    # Chạy full pipeline
    python main.py --mode drive
"""

import os
import sys
import argparse

# Đảm bảo project root trong path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from utils.carla_utils import load_config
from utils.logger import setup_logger


def mode_collect(config, args):
    """Chế độ thu thập dữ liệu."""
    from data_collection.sync_collector import SyncDataCollector

    collector = SyncDataCollector(config, output_dir=args.output)
    try:
        collector.setup()
        collector.collect(num_frames=args.frames)
    finally:
        collector.teardown()


def mode_perception_demo(config, args):
    """Chế độ demo perception pipeline."""
    print("[INFO] Perception demo - Sẽ implement chi tiết ở Phase 2-3")
    print("[INFO] Modules sẵn sàng:")
    print("  - perception/image_processing/lane_detection.py (Classical)")
    print("  - perception/image_processing/object_detection.py (YOLOv8)")
    print("  - perception/image_processing/semantic_segmentation.py (DeepLabV3+)")
    print("  - perception/image_processing/traffic_light.py (HSV)")
    print("  - perception/image_processing/depth_estimation.py (CARLA)")
    print("  - perception/lidar_processing/ (RANSAC + DBSCAN)")
    print("  - perception/fusion/ (Camera-LiDAR)")


def mode_validate(config, args):
    """Chế độ kiểm tra dataset."""
    from data_collection.data_validator import DataValidator

    data_dir = args.output or config['data_collection']['output_dir']
    validator = DataValidator(data_dir)
    validator.validate()
    validator.get_telemetry_stats()


def main():
    parser = argparse.ArgumentParser(
        description='Autonomous Driving System - CARLA 0.9.13',
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--mode', type=str, default='collect',
                        choices=['collect', 'perception', 'drive', 'validate'],
                        help='Chế độ chạy:\n'
                             '  collect    - Thu thập dữ liệu\n'
                             '  perception - Demo perception pipeline\n'
                             '  drive      - Chạy full pipeline tự lái\n'
                             '  validate   - Kiểm tra dataset')
    parser.add_argument('--config', type=str, default=None,
                        help='Đường dẫn tới file config YAML')
    parser.add_argument('--frames', type=int, default=None,
                        help='Số frames (cho mode collect)')
    parser.add_argument('--output', type=str, default=None,
                        help='Thư mục output')

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    logger = setup_logger('Main', log_dir='logs')
    logger.info(f"Mode: {args.mode}")

    # Dispatch
    if args.mode == 'collect':
        mode_collect(config, args)
    elif args.mode == 'perception':
        mode_perception_demo(config, args)
    elif args.mode == 'validate':
        mode_validate(config, args)
    elif args.mode == 'drive':
        print("[INFO] Full driving pipeline - Sẽ implement ở Phase 5-6")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
