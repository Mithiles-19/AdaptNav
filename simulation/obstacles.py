"""
Obstacle Models for AdaptNav Simulation.
Includes Static obstacles and diverse Dynamic Obstacles with realistic
kinematic movement patterns (linear bounce, harmonic patrol, circular orbit, unpredictable drift).
"""

import math
import random
from collections import deque
from enum import Enum
from typing import Tuple, List, Dict, Optional, Any
import numpy as np


class MovementPattern(Enum):
    LINEAR_BOUNCE = "linear_bounce"
    HARMONIC = "harmonic"
    CIRCULAR = "circular"
    UNPREDICTABLE = "unpredictable"


class StaticObstacle:
    """Represents an immobile rectangular obstacle (wall, pillar, cabinet)."""

    def __init__(self, x: float, y: float, width: float, height: float, label: str = "wall"):
        self.x = float(x)
        self.y = float(y)
        self.width = float(width)
        self.height = float(height)
        self.label = label

    @property
    def rect(self) -> Tuple[float, float, float, float]:
        """Return (x, y, width, height)."""
        return self.x, self.y, self.width, self.height

    @property
    def center(self) -> Tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    def contains_point(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height


class DynamicObstacle:
    """
    Autonomous dynamic obstacle with kinematic movement patterns,
    real-time tracking history, and ground-truth forward simulation.
    """

    def __init__(
        self,
        obstacle_id: int,
        initial_pos: Tuple[float, float],
        initial_vel: Tuple[float, float],
        radius: float = 14.0,
        pattern: MovementPattern = MovementPattern.LINEAR_BOUNCE,
        bounds: Tuple[float, float, float, float] = (40.0, 760.0, 40.0, 680.0),
        history_len: int = 60,
        pattern_params: Optional[Dict[str, Any]] = None
    ):
        self.id = obstacle_id
        self.x = float(initial_pos[0])
        self.y = float(initial_pos[1])
        self.vx = float(initial_vel[0])
        self.vy = float(initial_vel[1])
        self.radius = float(radius)
        self.pattern = pattern
        self.bounds = bounds  # (min_x, max_x, min_y, max_y)
        self.history_len = history_len

        # History buffer: stores tuples of (x, y, vx, vy, t)
        self.history: deque = deque(maxlen=history_len)
        self.time_elapsed: float = 0.0

        # Pattern-specific state configuration
        self.pattern_params = pattern_params or {}
        self._init_pattern_state()

        # Seed initial history record
        self.history.append((self.x, self.y, self.vx, self.vy, 0.0))

    def _init_pattern_state(self):
        """Configure internal parameters for movement dynamics."""
        speed = math.hypot(self.vx, self.vy)
        if speed < 1e-4:
            speed = 50.0
            angle = random.uniform(0, 2 * math.pi)
            self.vx = speed * math.cos(angle)
            self.vy = speed * math.sin(angle)
        self.base_speed = speed

        # Harmonic oscillation
        if self.pattern == MovementPattern.HARMONIC:
            self.origin_x = self.pattern_params.get("origin_x", self.x)
            self.origin_y = self.pattern_params.get("origin_y", self.y)
            self.amplitude = self.pattern_params.get("amplitude", 120.0)
            self.frequency = self.pattern_params.get("frequency", 0.4)
            self.axis = self.pattern_params.get("axis", "x")
            self.phase = self.pattern_params.get("phase", random.uniform(0, 2 * math.pi))

        # Circular orbit
        elif self.pattern == MovementPattern.CIRCULAR:
            self.center_x = self.pattern_params.get("center_x", self.x)
            self.center_y = self.pattern_params.get("center_y", self.y)
            self.orbit_radius = self.pattern_params.get("radius", 80.0)
            self.angular_speed = self.pattern_params.get("angular_speed", 0.8)
            self.current_angle = self.pattern_params.get("angle", random.uniform(0, 2 * math.pi))

        # Unpredictable Brownian-like wander with inertia
        elif self.pattern == MovementPattern.UNPREDICTABLE:
            self.turn_timer = 0.0
            self.turn_interval = random.uniform(0.5, 1.5)
            self.target_heading = math.atan2(self.vy, self.vx)

    @property
    def position(self) -> Tuple[float, float]:
        return self.x, self.y

    @property
    def velocity(self) -> Tuple[float, float]:
        return self.vx, self.vy

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def heading_deg(self) -> float:
        deg = math.degrees(math.atan2(self.vy, self.vx))
        return deg % 360.0

    def update(self, dt: float):
        """Advance kinematic simulation by dt seconds."""
        if dt <= 0:
            return

        self.time_elapsed += dt
        min_x, max_x, min_y, max_y = self.bounds

        if self.pattern == MovementPattern.LINEAR_BOUNCE:
            new_x = self.x + self.vx * dt
            new_y = self.y + self.vy * dt

            # Bounce with border containment
            if new_x - self.radius < min_x:
                new_x = min_x + self.radius
                self.vx = abs(self.vx)
            elif new_x + self.radius > max_x:
                new_x = max_x - self.radius
                self.vx = -abs(self.vx)

            if new_y - self.radius < min_y:
                new_y = min_y + self.radius
                self.vy = abs(self.vy)
            elif new_y + self.radius > max_y:
                new_y = max_y - self.radius
                self.vy = -abs(self.vy)

            self.x = new_x
            self.y = new_y

        elif self.pattern == MovementPattern.HARMONIC:
            # Smooth sinusoidal oscillation around baseline
            omega = 2.0 * math.pi * self.frequency
            phase_t = omega * self.time_elapsed + self.phase
            displacement = self.amplitude * math.sin(phase_t)
            deriv = self.amplitude * omega * math.cos(phase_t)

            if self.axis == "x":
                self.x = self.origin_x + displacement
                self.vx = deriv
                self.y = self.origin_y
                self.vy = 0.0
            else:
                self.x = self.origin_x
                self.vx = 0.0
                self.y = self.origin_y + displacement
                self.vy = deriv

        elif self.pattern == MovementPattern.CIRCULAR:
            self.current_angle += self.angular_speed * dt
            self.x = self.center_x + self.orbit_radius * math.cos(self.current_angle)
            self.y = self.center_y + self.orbit_radius * math.sin(self.current_angle)
            self.vx = -self.orbit_radius * self.angular_speed * math.sin(self.current_angle)
            self.vy = self.orbit_radius * self.angular_speed * math.cos(self.current_angle)

        elif self.pattern == MovementPattern.UNPREDICTABLE:
            self.turn_timer += dt
            if self.turn_timer >= self.turn_interval:
                self.turn_timer = 0.0
                self.turn_interval = random.uniform(0.6, 1.8)
                # Random steering angle change within [-60, +60] deg
                self.target_heading += random.uniform(-math.pi / 3, math.pi / 3)

            current_heading = math.atan2(self.vy, self.vx)
            # Smooth steering towards target heading
            heading_diff = (self.target_heading - current_heading + math.pi) % (2 * math.pi) - math.pi
            new_heading = current_heading + heading_diff * min(1.0, 4.0 * dt)

            self.vx = self.base_speed * math.cos(new_heading)
            self.vy = self.base_speed * math.sin(new_heading)

            new_x = self.x + self.vx * dt
            new_y = self.y + self.vy * dt

            # Soft boundary redirection
            if new_x - self.radius < min_x:
                new_x = min_x + self.radius
                self.vx = abs(self.vx)
                self.target_heading = 0.0
            elif new_x + self.radius > max_x:
                new_x = max_x - self.radius
                self.vx = -abs(self.vx)
                self.target_heading = math.pi

            if new_y - self.radius < min_y:
                new_y = min_y + self.radius
                self.vy = abs(self.vy)
                self.target_heading = math.pi / 2
            elif new_y + self.radius > max_y:
                new_y = max_y - self.radius
                self.vy = -abs(self.vy)
                self.target_heading = -math.pi / 2

            self.x = new_x
            self.y = new_y

        # Append to historical buffer
        self.history.append((self.x, self.y, self.vx, self.vy, self.time_elapsed))

    def get_recent_history(self, n_records: int = 10) -> List[Tuple[float, float, float, float]]:
        """Return the most recent n recorded states as [(x, y, vx, vy), ...]."""
        records = list(self.history)[-n_records:]
        return [(r[0], r[1], r[2], r[3]) for r in records]

    def get_telemetry(self) -> Dict[str, Any]:
        """Telemetry snapshot for interface and logging."""
        return {
            "id": self.id,
            "position": (round(self.x, 2), round(self.y, 2)),
            "velocity": (round(self.vx, 2), round(self.vy, 2)),
            "speed": round(self.speed, 2),
            "heading_deg": round(self.heading_deg, 1),
            "pattern": self.pattern.value,
            "radius": self.radius,
            "history_count": len(self.history)
        }

    def simulate_ground_truth(self, steps: int, dt: float) -> List[Tuple[float, float]]:
        """
        Simulate forward ground truth positions for verification and comparison.
        Does not mutate the current obstacle state.
        """
        future_positions = []
        cur_t = self.time_elapsed
        cx, cy = self.x, self.y
        cvx, cvy = self.vx, self.vy
        min_x, max_x, min_y, max_y = self.bounds

        if self.pattern == MovementPattern.LINEAR_BOUNCE:
            for _ in range(steps):
                cx += cvx * dt
                cy += cvy * dt
                if cx - self.radius < min_x:
                    cx = min_x + self.radius
                    cvx = abs(cvx)
                elif cx + self.radius > max_x:
                    cx = max_x - self.radius
                    cvx = -abs(cvx)
                if cy - self.radius < min_y:
                    cy = min_y + self.radius
                    cvy = abs(cvy)
                elif cy + self.radius > max_y:
                    cy = max_y - self.radius
                    cvy = -abs(cvy)
                future_positions.append((cx, cy))

        elif self.pattern == MovementPattern.HARMONIC:
            omega = 2.0 * math.pi * self.frequency
            for step in range(1, steps + 1):
                t_fut = cur_t + step * dt
                disp = self.amplitude * math.sin(omega * t_fut + self.phase)
                if self.axis == "x":
                    future_positions.append((self.origin_x + disp, self.origin_y))
                else:
                    future_positions.append((self.origin_x, self.origin_y + disp))

        elif self.pattern == MovementPattern.CIRCULAR:
            angle = self.current_angle
            for _ in range(steps):
                angle += self.angular_speed * dt
                px = self.center_x + self.orbit_radius * math.cos(angle)
                py = self.center_y + self.orbit_radius * math.sin(angle)
                future_positions.append((px, py))

        elif self.pattern == MovementPattern.UNPREDICTABLE:
            # Linear inertial projection
            for _ in range(steps):
                cx += cvx * dt
                cy += cvy * dt
                future_positions.append((cx, cy))

        return future_positions
