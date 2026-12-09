"""
Mobile Robot Model for AdaptNav.
Handles continuous differential/holonomic kinematics, waypoint following,
safety states (SAFE, WARNING, DANGER), and navigation metrics.
"""

import math
from enum import Enum
from typing import Tuple, List, Optional, Dict, Any


class NavigationState(Enum):
    IDLE = "IDLE"
    NAVIGATING = "NAVIGATING"
    SAFE = "SAFE"
    WARNING = "WARNING"
    DANGER = "DANGER"
    REACHED_GOAL = "REACHED_GOAL"
    COLLISION = "COLLISION"


class MobileRobot:
    """
    Virtual autonomous mobile robot with continuous positioning,
    smooth trajectory following, dynamic speed adjustment, and telemetry.
    """

    def __init__(
        self,
        start_pos: Tuple[float, float],
        radius: float = 13.0,
        safety_margin: float = 12.0,
        max_speed: float = 85.0,
        sensor_radius: float = 220.0
    ):
        self.start_pos = (float(start_pos[0]), float(start_pos[1]))
        self.x = float(start_pos[0])
        self.y = float(start_pos[1])
        self.heading = 0.0  # Radians
        self.radius = float(radius)
        self.safety_margin = float(safety_margin)

        # Kinematic limits
        self.max_speed = float(max_speed)
        self.current_speed = 0.0
        self.acceleration = 160.0  # px/s^2
        self.max_yaw_rate = 5.0     # rad/s
        self.sensor_radius = float(sensor_radius)

        # Navigation state
        self.state = NavigationState.IDLE
        self.planned_path: List[Tuple[float, float]] = []
        self.current_waypoint_idx: int = 0
        self.waypoint_tolerance = 12.0

        # Performance metrics
        self.distance_traveled: float = 0.0
        self.navigation_time: float = 0.0
        self.replan_count: int = 0
        self.collision_count: int = 0
        self.is_in_collision: bool = False
        self.min_obstacle_distance: float = float('inf')
        self.trajectory_trail: List[Tuple[float, float]] = []

    @property
    def position(self) -> Tuple[float, float]:
        return self.x, self.y

    @property
    def velocity(self) -> Tuple[float, float]:
        return (
            self.current_speed * math.cos(self.heading),
            self.current_speed * math.sin(self.heading)
        )

    @property
    def heading_deg(self) -> float:
        return math.degrees(self.heading) % 360.0

    def set_path(self, path: List[Tuple[float, float]], increment_replan: bool = True):
        """Assign a new planned path from the path planner."""
        if not path:
            return
        self.planned_path = list(path)
        # Target first reachable waypoint ahead
        self.current_waypoint_idx = 0
        if len(self.planned_path) > 1:
            # If robot is already at path[0], start targeting path[1]
            if math.hypot(self.x - path[0][0], self.y - path[0][1]) < self.waypoint_tolerance:
                self.current_waypoint_idx = 1

        if increment_replan and self.state != NavigationState.IDLE:
            self.replan_count += 1

        if self.state in (NavigationState.IDLE, NavigationState.REACHED_GOAL):
            self.state = NavigationState.SAFE

    def reset(self, start_pos: Optional[Tuple[float, float]] = None):
        """Reset robot to initial or specified state."""
        pos = start_pos or self.start_pos
        self.x = float(pos[0])
        self.y = float(pos[1])
        self.current_speed = 0.0
        self.heading = 0.0
        self.state = NavigationState.IDLE
        self.planned_path = []
        self.current_waypoint_idx = 0
        self.distance_traveled = 0.0
        self.navigation_time = 0.0
        self.replan_count = 0
        self.collision_count = 0
        self.is_in_collision = False
        self.min_obstacle_distance = float('inf')
        self.trajectory_trail = [(self.x, self.y)]

    def update(self, dt: float, destination: Tuple[float, float]) -> NavigationState:
        """Advance robot motion along path using smooth waypoint tracking."""
        if dt <= 0:
            return self.state

        # Check goal arrival
        dist_to_goal = math.hypot(self.x - destination[0], self.y - destination[1])
        if dist_to_goal <= self.waypoint_tolerance + 2.0:
            self.current_speed = max(0.0, self.current_speed - self.acceleration * dt)
            if self.current_speed < 1.0:
                self.state = NavigationState.REACHED_GOAL
                return self.state

        if not self.planned_path or self.current_waypoint_idx >= len(self.planned_path):
            self.current_speed = max(0.0, self.current_speed - self.acceleration * dt)
            return self.state

        self.navigation_time += dt

        # Target waypoint
        target_wp = self.planned_path[self.current_waypoint_idx]
        dist_to_wp = math.hypot(self.x - target_wp[0], self.y - target_wp[1])

        # Advance to next waypoint if reached
        while dist_to_wp < self.waypoint_tolerance and self.current_waypoint_idx < len(self.planned_path) - 1:
            self.current_waypoint_idx += 1
            target_wp = self.planned_path[self.current_waypoint_idx]
            dist_to_wp = math.hypot(self.x - target_wp[0], self.y - target_wp[1])

        # Heading alignment
        desired_angle = math.atan2(target_wp[1] - self.y, target_wp[0] - self.x)
        angle_diff = (desired_angle - self.heading + math.pi) % (2.0 * math.pi) - math.pi
        max_rot = self.max_yaw_rate * dt
        self.heading += max(-max_rot, min(max_rot, angle_diff))

        # Pivot in place if turning sharply (avoids corner-cutting drift)
        if abs(angle_diff) > 0.95:
            desired_speed = 0.0
        else:
            # Speed policy based on safety state
            if self.state == NavigationState.DANGER:
                desired_speed = 0.0  # Stop or hold
            elif self.state == NavigationState.WARNING:
                desired_speed = self.max_speed * 0.45  # Reduce speed
            else:
                desired_speed = self.max_speed

            # Cornering slowdown: scale with cosine of remaining angle error
            desired_speed *= max(0.25, math.cos(angle_diff) ** 2)

        # Accelerate / decelerate
        if self.current_speed < desired_speed:
            self.current_speed = min(desired_speed, self.current_speed + self.acceleration * dt)
        else:
            self.current_speed = max(desired_speed, self.current_speed - self.acceleration * 1.5 * dt)

        # Integrate translation
        dx = self.current_speed * math.cos(self.heading) * dt
        dy = self.current_speed * math.sin(self.heading) * dt
        self.x += dx
        self.y += dy
        self.distance_traveled += math.hypot(dx, dy)

        # Update trajectory breadcrumbs (downsampled)
        if not self.trajectory_trail or math.hypot(self.x - self.trajectory_trail[-1][0], self.y - self.trajectory_trail[-1][1]) > 5.0:
            self.trajectory_trail.append((self.x, self.y))
            if len(self.trajectory_trail) > 500:
                self.trajectory_trail.pop(0)

        return self.state

    def get_telemetry(self) -> Dict[str, Any]:
        """Telemetry snapshot for UI and benchmark reporting."""
        return {
            "position": (round(self.x, 2), round(self.y, 2)),
            "heading_deg": round(self.heading_deg, 1),
            "speed": round(self.current_speed, 2),
            "state": self.state.value,
            "distance_traveled": round(self.distance_traveled, 2),
            "navigation_time": round(self.navigation_time, 2),
            "replan_count": self.replan_count,
            "collision_count": self.collision_count,
            "min_obstacle_dist": round(self.min_obstacle_distance, 2) if self.min_obstacle_distance != float('inf') else None,
            "path_remaining_nodes": max(0, len(self.planned_path) - self.current_waypoint_idx)
        }
