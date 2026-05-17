"""
Synchronized Data Collector
=============================
Thu thập dữ liệu đồng bộ từ tất cả sensors trong CARLA.
Sử dụng Queue để đảm bảo mọi sensor data cùng frame.

Dữ liệu thu thập:
- RGB Camera images (PNG)
- Depth Camera images (PNG)
- Semantic Segmentation images (PNG)
- LiDAR Point Clouds (PLY)
- Vehicle Telemetry (JSON)

Usage:
    python -m data_collection.sync_collector --frames 5000
"""

import os
import sys
import json
import argparse
import numpy as np
from queue import Queue, Empty
from datetime import datetime

# Thêm project root vào path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.carla_utils import load_config, connect_carla, spawn_vehicle, setup_sensors, cleanup
from utils.logger import setup_logger
import carla


class SyncDataCollector:
    """
    Thu thập dữ liệu đồng bộ từ tất cả sensors.
    Sử dụng synchronous mode và Queue để đảm bảo data alignment.
    """

    def __init__(self, config, output_dir=None):
        """
        Args:
            config: Dictionary cấu hình từ settings.yaml.
            output_dir: Thư mục lưu dữ liệu. None = dùng từ config.
        """
        self.config = config
        self.logger = setup_logger('DataCollector', log_dir='logs')

        # Output directory
        data_cfg = config['data_collection']
        if output_dir is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_dir = os.path.join(data_cfg['output_dir'], f'session_{timestamp}')

        self.output_dir = output_dir
        self._create_output_dirs()

        # Sensor queues
        self.sensor_queues = {}

        # CARLA objects
        self.client = None
        self.world = None
        self.vehicle = None
        self.sensors = {}
        self.original_settings = None

    def _create_output_dirs(self):
        """Tạo cấu trúc thư mục lưu dữ liệu."""
        subdirs = ['rgb', 'depth', 'semantic', 'lidar', 'telemetry']
        for subdir in subdirs:
            path = os.path.join(self.output_dir, subdir)
            os.makedirs(path, exist_ok=True)
        self.logger.info(f"Output directory: {self.output_dir}")

    def _sensor_callback(self, data, sensor_name):
        """
        Callback function cho mỗi sensor.
        Lưu data vào queue tương ứng.
        """
        self.sensor_queues[sensor_name].put(data)

    def setup(self):
        """Khởi tạo kết nối CARLA, spawn xe và gắn sensors."""
        self.logger.info("Đang thiết lập môi trường CARLA...")

        # Kết nối
        self.client, self.world = connect_carla(self.config)
        self.original_settings = self.world.get_settings()

        # Spawn vehicle
        self.vehicle = spawn_vehicle(self.world, self.config)

        # Setup sensors
        self.sensors = setup_sensors(self.world, self.vehicle, self.config)

        # Tạo queue cho mỗi sensor và đăng ký callback
        for sensor_name, sensor_actor in self.sensors.items():
            self.sensor_queues[sensor_name] = Queue()
            sensor_actor.listen(
                lambda data, name=sensor_name: self._sensor_callback(data, name)
            )

        # Tick vài frame để sensors ổn định
        for _ in range(10):
            self.world.tick()

        self.logger.info(f"Setup hoàn tất. {len(self.sensors)} sensors đã sẵn sàng.")

    def _save_rgb(self, image_data, frame_id):
        """Lưu ảnh RGB."""
        img_array = np.frombuffer(image_data.raw_data, dtype=np.uint8)
        img_array = img_array.reshape((image_data.height, image_data.width, 4))
        img_array = img_array[:, :, :3]  # Bỏ alpha channel

        from PIL import Image
        img = Image.fromarray(img_array[:, :, ::-1])  # BGRA -> RGB
        img.save(os.path.join(self.output_dir, 'rgb', f'frame_{frame_id:06d}.png'))

    def _save_depth(self, depth_data, frame_id):
        """Lưu depth map (normalized to 0-255 cho visualization, raw cho training)."""
        depth_data.convert(carla.ColorConverter.LogarithmicDepth)
        img_array = np.frombuffer(depth_data.raw_data, dtype=np.uint8)
        img_array = img_array.reshape((depth_data.height, depth_data.width, 4))
        img_array = img_array[:, :, :3]

        from PIL import Image
        img = Image.fromarray(img_array[:, :, ::-1])
        img.save(os.path.join(self.output_dir, 'depth', f'frame_{frame_id:06d}.png'))

    def _save_semantic(self, sem_data, frame_id):
        """Lưu semantic segmentation map."""
        sem_data.convert(carla.ColorConverter.CityScapesPalette)
        img_array = np.frombuffer(sem_data.raw_data, dtype=np.uint8)
        img_array = img_array.reshape((sem_data.height, sem_data.width, 4))
        img_array = img_array[:, :, :3]

        from PIL import Image
        img = Image.fromarray(img_array[:, :, ::-1])
        img.save(os.path.join(self.output_dir, 'semantic', f'frame_{frame_id:06d}.png'))

    def _save_lidar(self, lidar_data, frame_id):
        """Lưu LiDAR point cloud (dạng numpy .npy cho tốc độ)."""
        points = np.frombuffer(lidar_data.raw_data, dtype=np.float32)
        points = points.reshape((-1, 4))  # x, y, z, intensity

        save_path = os.path.join(self.output_dir, 'lidar', f'frame_{frame_id:06d}.npy')
        np.save(save_path, points)

    def _save_telemetry(self, frame_id):
        """Lưu thông tin telemetry của xe."""
        transform = self.vehicle.get_transform()
        velocity = self.vehicle.get_velocity()
        control = self.vehicle.get_control()

        speed = 3.6 * np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)  # km/h

        telemetry = {
            'frame': frame_id,
            'location': {
                'x': transform.location.x,
                'y': transform.location.y,
                'z': transform.location.z
            },
            'rotation': {
                'pitch': transform.rotation.pitch,
                'yaw': transform.rotation.yaw,
                'roll': transform.rotation.roll
            },
            'velocity': {
                'x': velocity.x,
                'y': velocity.y,
                'z': velocity.z
            },
            'speed_kmh': speed,
            'control': {
                'throttle': control.throttle,
                'steer': control.steer,
                'brake': control.brake,
                'hand_brake': control.hand_brake,
                'reverse': control.reverse,
                'gear': control.gear
            }
        }

        save_path = os.path.join(self.output_dir, 'telemetry', f'frame_{frame_id:06d}.json')
        with open(save_path, 'w') as f:
            json.dump(telemetry, f, indent=2)

    def collect(self, num_frames=None):
        """
        Thu thập dữ liệu đồng bộ.

        Args:
            num_frames: Số frame cần thu thập. None = dùng từ config.
        """
        if num_frames is None:
            num_frames = self.config['data_collection']['num_frames']

        save_interval = self.config['data_collection'].get('save_interval', 1)
        saved_count = 0

        self.logger.info(f"Bắt đầu thu thập {num_frames} frames...")

        try:
            for frame_idx in range(num_frames):
                # Tick simulation
                self.world.tick()
                world_frame = self.world.get_snapshot().frame

                # Lấy dữ liệu từ tất cả sensors
                sensor_data = {}
                try:
                    for sensor_name in self.sensor_queues:
                        data = self.sensor_queues[sensor_name].get(timeout=2.0)
                        sensor_data[sensor_name] = data
                except Empty:
                    self.logger.warning(f"Frame {frame_idx}: Thiếu dữ liệu sensor, bỏ qua.")
                    continue

                # Chỉ lưu theo interval
                if frame_idx % save_interval != 0:
                    continue

                # Lưu từng loại dữ liệu
                frame_id = saved_count

                if 'rgb_camera' in sensor_data:
                    self._save_rgb(sensor_data['rgb_camera'], frame_id)

                if 'depth_camera' in sensor_data:
                    self._save_depth(sensor_data['depth_camera'], frame_id)

                if 'semantic_camera' in sensor_data:
                    self._save_semantic(sensor_data['semantic_camera'], frame_id)

                if 'lidar' in sensor_data:
                    self._save_lidar(sensor_data['lidar'], frame_id)

                self._save_telemetry(frame_id)
                saved_count += 1

                # Progress
                if (frame_idx + 1) % 100 == 0:
                    progress = (frame_idx + 1) / num_frames * 100
                    self.logger.info(
                        f"Progress: {frame_idx + 1}/{num_frames} ({progress:.1f}%) | "
                        f"Saved: {saved_count} frames"
                    )

        except KeyboardInterrupt:
            self.logger.info("Thu thập bị dừng bởi người dùng.")

        self.logger.info(f"Hoàn tất! Đã lưu {saved_count} frames vào {self.output_dir}")

    def teardown(self):
        """Dọn dẹp tài nguyên."""
        cleanup(self.world, self.vehicle, self.sensors, self.original_settings)


def main():
    parser = argparse.ArgumentParser(description='CARLA Synchronized Data Collector')
    parser.add_argument('--config', type=str, default=None,
                        help='Đường dẫn tới file config YAML')
    parser.add_argument('--frames', type=int, default=None,
                        help='Số frames cần thu thập (override config)')
    parser.add_argument('--output', type=str, default=None,
                        help='Thư mục lưu dữ liệu (override config)')
    args = parser.parse_args()

    config = load_config(args.config)
    collector = SyncDataCollector(config, output_dir=args.output)

    try:
        collector.setup()
        collector.collect(num_frames=args.frames)
    finally:
        collector.teardown()


if __name__ == '__main__':
    main()
