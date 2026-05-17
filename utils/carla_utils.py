"""
CARLA Utility Functions
========================
Các hàm tiện ích để kết nối và tương tác với CARLA Simulator.
"""

import glob
import os
import sys
import yaml
import numpy as np

# -------------------------------------------------------
# Thêm CARLA Python API vào sys.path
# -------------------------------------------------------
try:
    sys.path.append(glob.glob(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        'PythonAPI', 'carla', 'dist', 'carla-*%d.%d-%s.egg' % (
            sys.version_info.major,
            sys.version_info.minor,
            'win-amd64' if os.name == 'nt' else 'linux-x86_64')))[0])
except IndexError:
    pass

try:
    sys.path.append(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        'PythonAPI', 'carla'))
except IndexError:
    pass

import carla


def load_config(config_path=None):
    """
    Load cấu hình từ file YAML.

    Args:
        config_path: Đường dẫn tới file settings.yaml.
                     Nếu None, sử dụng đường dẫn mặc định.

    Returns:
        dict: Dictionary chứa cấu hình hệ thống.
    """
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'config', 'settings.yaml')

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def connect_carla(config):
    """
    Kết nối tới CARLA server.

    Args:
        config: Dictionary cấu hình (từ load_config).

    Returns:
        tuple: (client, world) - CARLA client và world objects.
    """
    carla_cfg = config['carla']
    client = carla.Client(carla_cfg['host'], carla_cfg['port'])
    client.set_timeout(carla_cfg['timeout'])
    world = client.get_world()

    # Áp dụng synchronous mode nếu cấu hình yêu cầu
    if carla_cfg.get('synchronous_mode', False):
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = carla_cfg.get('fixed_delta_seconds', 0.05)
        world.apply_settings(settings)

        # Traffic manager cũng cần sync
        traffic_manager = client.get_trafficmanager()
        traffic_manager.set_synchronous_mode(True)

    # Load bản đồ nếu cần
    target_map = carla_cfg.get('map', None)
    if target_map:
        current_map = world.get_map().name.split('/')[-1]
        if current_map != target_map:
            print(f"[INFO] Đang chuyển bản đồ từ {current_map} sang {target_map}...")
            client.load_world(target_map)
            world = client.get_world()
            # Re-apply sync settings sau khi load world mới
            if carla_cfg.get('synchronous_mode', False):
                settings = world.get_settings()
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = carla_cfg.get('fixed_delta_seconds', 0.05)
                world.apply_settings(settings)

    print(f"[INFO] Đã kết nối CARLA: {carla_cfg['host']}:{carla_cfg['port']}")
    print(f"[INFO] Bản đồ: {world.get_map().name.split('/')[-1]}")
    return client, world


def spawn_vehicle(world, config):
    """
    Spawn xe vào thế giới mô phỏng.

    Args:
        world: CARLA world object.
        config: Dictionary cấu hình.

    Returns:
        carla.Actor: Vehicle actor đã spawn.
    """
    vehicle_cfg = config['vehicle']
    bp_lib = world.get_blueprint_library()

    vehicle_bp = bp_lib.filter(vehicle_cfg['blueprint'])[0]
    vehicle_bp.set_attribute('role_name', 'hero')

    spawn_points = world.get_map().get_spawn_points()
    spawn_idx = vehicle_cfg.get('spawn_index', 0)

    if spawn_idx < 0 or spawn_idx >= len(spawn_points):
        import random
        spawn_point = random.choice(spawn_points)
    else:
        spawn_point = spawn_points[spawn_idx]

    vehicle = world.spawn_actor(vehicle_bp, spawn_point)
    print(f"[INFO] Đã spawn xe: {vehicle.type_id} tại {spawn_point.location}")

    if vehicle_cfg.get('autopilot', False):
        vehicle.set_autopilot(True)
        print("[INFO] Autopilot: ON")

    return vehicle


def setup_sensors(world, vehicle, config):
    """
    Gắn các sensor lên xe theo cấu hình.

    Args:
        world: CARLA world object.
        vehicle: Vehicle actor.
        config: Dictionary cấu hình.

    Returns:
        dict: Dictionary chứa {sensor_name: sensor_actor}.
    """
    sensor_cfg = config['sensors']
    bp_lib = world.get_blueprint_library()
    sensors = {}

    for sensor_name, s_cfg in sensor_cfg.items():
        bp = bp_lib.find(s_cfg['blueprint'])

        # Set attributes dựa trên loại sensor
        if 'image_size_x' in s_cfg:
            bp.set_attribute('image_size_x', str(s_cfg['image_size_x']))
            bp.set_attribute('image_size_y', str(s_cfg['image_size_y']))
        if 'fov' in s_cfg:
            bp.set_attribute('fov', str(s_cfg['fov']))
        if 'channels' in s_cfg:
            bp.set_attribute('channels', str(s_cfg['channels']))
        if 'points_per_second' in s_cfg:
            bp.set_attribute('points_per_second', str(s_cfg['points_per_second']))
        if 'range' in s_cfg:
            bp.set_attribute('range', str(s_cfg['range']))
        if 'upper_fov' in s_cfg:
            bp.set_attribute('upper_fov', str(s_cfg['upper_fov']))
        if 'lower_fov' in s_cfg:
            bp.set_attribute('lower_fov', str(s_cfg['lower_fov']))
        if 'rotation_frequency' in s_cfg:
            bp.set_attribute('rotation_frequency', str(s_cfg['rotation_frequency']))

        # Vị trí sensor
        pos = s_cfg.get('position', {'x': 0, 'y': 0, 'z': 0})
        rot = s_cfg.get('rotation', {'pitch': 0, 'yaw': 0, 'roll': 0})
        transform = carla.Transform(
            carla.Location(x=pos['x'], y=pos['y'], z=pos['z']),
            carla.Rotation(pitch=rot.get('pitch', 0),
                           yaw=rot.get('yaw', 0),
                           roll=rot.get('roll', 0))
        )

        sensor = world.spawn_actor(bp, transform, attach_to=vehicle)
        sensors[sensor_name] = sensor
        print(f"[INFO] Đã gắn sensor: {sensor_name} ({s_cfg['blueprint']})")

    return sensors


def get_intrinsic_matrix(sensor_config):
    """
    Tính ma trận intrinsic (K) của camera từ cấu hình.

    Args:
        sensor_config: Cấu hình sensor camera.

    Returns:
        np.ndarray: Ma trận K (3x3).
    """
    image_w = sensor_config['image_size_x']
    image_h = sensor_config['image_size_y']
    fov = sensor_config['fov']

    focal = image_w / (2.0 * np.tan(fov * np.pi / 360.0))

    K = np.identity(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = image_w / 2.0
    K[1, 2] = image_h / 2.0

    return K


def cleanup(world, vehicle, sensors, original_settings=None):
    """
    Dọn dẹp: destroy sensors và vehicle, khôi phục settings.

    Args:
        world: CARLA world object.
        vehicle: Vehicle actor.
        sensors: Dictionary {name: sensor_actor}.
        original_settings: Settings gốc để khôi phục.
    """
    print("\n[INFO] Đang dọn dẹp...")
    for name, sensor in sensors.items():
        if sensor is not None:
            sensor.destroy()
            print(f"  - Destroyed sensor: {name}")

    if vehicle is not None:
        vehicle.destroy()
        print("  - Destroyed vehicle")

    if original_settings is not None:
        world.apply_settings(original_settings)
        print("  - Restored original settings")

    print("[INFO] Dọn dẹp hoàn tất.")
