"""
PID Controller
================
Bộ điều khiển PID cho throttle, brake, và steering.
"""

import numpy as np


class PIDController:
    """PID controller cho 1 biến điều khiển."""

    def __init__(self, kp=1.0, ki=0.0, kd=0.0, output_limits=(-1.0, 1.0)):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limits = output_limits

        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self):
        """Reset trạng thái PID."""
        self._integral = 0.0
        self._prev_error = 0.0

    def step(self, error, dt=0.05):
        """
        Tính output PID cho 1 timestep.

        Args:
            error: Sai số hiện tại (setpoint - measured).
            dt: Delta time (giây).

        Returns:
            float: Control output.
        """
        self._integral += error * dt
        derivative = (error - self._prev_error) / dt if dt > 0 else 0.0

        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        self._prev_error = error

        # Clamp output
        output = np.clip(output, self.output_limits[0], self.output_limits[1])
        return output


class VehiclePIDController:
    """PID controller cho xe: kết hợp longitudinal + lateral control."""

    def __init__(self, config):
        pid_cfg = config['control']['pid']
        self.target_speed = config['control']['target_speed']

        self.speed_controller = PIDController(
            kp=pid_cfg['longitudinal_kp'],
            ki=pid_cfg['longitudinal_ki'],
            kd=pid_cfg['longitudinal_kd'],
            output_limits=(-1.0, 1.0)
        )

        self.steer_controller = PIDController(
            kp=pid_cfg['lateral_kp'],
            ki=pid_cfg['lateral_ki'],
            kd=pid_cfg['lateral_kd'],
            output_limits=(-1.0, 1.0)
        )

    def run_step(self, current_speed, waypoint_error, dt=0.05):
        """
        Tính toán control signals.

        Args:
            current_speed: Tốc độ hiện tại (km/h).
            waypoint_error: Sai số lateral so với waypoint (mét).
            dt: Delta time.

        Returns:
            dict: {'throttle': float, 'steer': float, 'brake': float}
        """
        # Longitudinal control
        speed_error = self.target_speed - current_speed
        acceleration = self.speed_controller.step(speed_error, dt)

        throttle = max(0, acceleration)
        brake = max(0, -acceleration)

        # Lateral control
        steer = self.steer_controller.step(waypoint_error, dt)

        return {
            'throttle': float(np.clip(throttle, 0, 1)),
            'steer': float(np.clip(steer, -1, 1)),
            'brake': float(np.clip(brake, 0, 1))
        }
