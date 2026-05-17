"""
Global Route Planner
=====================
Lập tuyến đường tổng thể sử dụng CARLA's built-in planner.
Kế thừa từ PythonAPI/carla/agents/navigation/global_route_planner.py
"""

# TODO Phase 5: Implement custom global planner
# Hiện tại sử dụng CARLA's built-in GlobalRoutePlanner

import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'PythonAPI', 'carla'))

try:
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    CARLA_PLANNER_AVAILABLE = True
except ImportError:
    CARLA_PLANNER_AVAILABLE = False


def plan_route(world, start_location, end_location, sampling_resolution=2.0):
    """
    Lập route từ điểm bắt đầu đến điểm kết thúc.

    Args:
        world: CARLA world object.
        start_location: carla.Location bắt đầu.
        end_location: carla.Location kết thúc.
        sampling_resolution: Khoảng cách giữa các waypoints (mét).

    Returns:
        list: List of (waypoint, road_option) tuples.
    """
    if not CARLA_PLANNER_AVAILABLE:
        print("[ERROR] CARLA GlobalRoutePlanner không khả dụng.")
        return []

    planner = GlobalRoutePlanner(world.get_map(), sampling_resolution)
    route = planner.trace_route(start_location, end_location)
    return route
