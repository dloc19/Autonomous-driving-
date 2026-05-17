"""
Traffic Scenario Generator
============================
Tạo các kịch bản giao thông đa dạng trong CARLA.
"""

import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.carla_utils import load_config, connect_carla
from utils.logger import setup_logger
import carla


class TrafficScenario:
    """Tạo và quản lý traffic trong CARLA."""

    def __init__(self, client, world, config):
        self.client = client
        self.world = world
        self.config = config
        self.logger = setup_logger('TrafficScenario')
        self.vehicles = []
        self.walkers = []
        self.walker_controllers = []

    def spawn_vehicles(self, num_vehicles=None):
        """Spawn xe NPC vào world."""
        if num_vehicles is None:
            num_vehicles = self.config['traffic'].get('num_vehicles', 50)

        bp_lib = self.world.get_blueprint_library()
        vehicle_bps = bp_lib.filter('vehicle.*')
        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        batch = []
        for i in range(min(num_vehicles, len(spawn_points))):
            bp = random.choice(vehicle_bps)
            if bp.has_attribute('color'):
                color = random.choice(bp.get_attribute('color').recommended_values)
                bp.set_attribute('color', color)
            bp.set_attribute('role_name', 'autopilot')
            batch.append(carla.command.SpawnActor(bp, spawn_points[i])
                         .then(carla.command.SetAutopilot(carla.command.FutureActor, True)))

        results = self.client.apply_batch_sync(batch, True)
        for result in results:
            if not result.error:
                self.vehicles.append(result.actor_id)

        self.logger.info(f"Đã spawn {len(self.vehicles)} xe NPC")

    def spawn_walkers(self, num_walkers=None):
        """Spawn người đi bộ vào world."""
        if num_walkers is None:
            num_walkers = self.config['traffic'].get('num_walkers', 30)

        bp_lib = self.world.get_blueprint_library()
        walker_bps = bp_lib.filter('walker.pedestrian.*')

        spawn_points = []
        for _ in range(num_walkers):
            loc = self.world.get_random_location_from_navigation()
            if loc is not None:
                spawn_points.append(carla.Transform(loc))

        # Spawn walkers
        batch = []
        for sp in spawn_points:
            bp = random.choice(walker_bps)
            if bp.has_attribute('is_invincible'):
                bp.set_attribute('is_invincible', 'false')
            batch.append(carla.command.SpawnActor(bp, sp))

        results = self.client.apply_batch_sync(batch, True)
        walker_ids = [r.actor_id for r in results if not r.error]

        # Spawn walker controllers
        walker_controller_bp = bp_lib.find('controller.ai.walker')
        batch = []
        for wid in walker_ids:
            batch.append(carla.command.SpawnActor(
                walker_controller_bp, carla.Transform(),
                wid))

        results = self.client.apply_batch_sync(batch, True)
        controller_ids = [r.actor_id for r in results if not r.error]

        self.walkers = walker_ids
        self.walker_controllers = controller_ids

        # Start walkers
        self.world.tick()
        all_actors = self.world.get_actors(controller_ids)
        for actor in all_actors:
            actor.start()
            actor.go_to_location(self.world.get_random_location_from_navigation())
            actor.set_max_speed(1.0 + random.random() * 1.5)

        self.logger.info(f"Đã spawn {len(self.walkers)} người đi bộ")

    def destroy_all(self):
        """Xóa tất cả traffic actors."""
        # Stop walker controllers
        all_actors = self.world.get_actors(self.walker_controllers)
        for actor in all_actors:
            actor.stop()

        # Destroy all
        all_ids = self.vehicles + self.walkers + self.walker_controllers
        self.client.apply_batch([carla.command.DestroyActor(x) for x in all_ids])

        self.vehicles.clear()
        self.walkers.clear()
        self.walker_controllers.clear()
        self.logger.info("Đã xóa tất cả traffic actors")
