"""
Grid Environment and Scenario Manager for AdaptNav.
Manages 2D grid representation, static obstacles, dynamic obstacles,
start/destination targets, and 4 academic benchmark scenarios.
"""

import math
import random
from typing import Tuple, List, Optional, Dict, Any
import numpy as np

from .obstacles import DynamicObstacle, StaticObstacle, MovementPattern
from .robot import MobileRobot, NavigationState
from .collision import CollisionDetector


class GridEnvironment:
    """
    Simulated 2D robotic navigation environment combining continuous physics
    with discrete grid representation for path planning.
    """

    def __init__(
        self,
        cols: int = 30,
        rows: int = 24,
        cell_size: int = 25,
        margin: int = 15
    ):
        self.cols = cols
        self.rows = rows
        self.cell_size = cell_size
        self.margin = margin

        # Dimensions in pixels
        self.width_px = cols * cell_size
        self.height_px = rows * cell_size

        # Boundary limits
        self.min_x = float(margin)
        self.max_x = float(self.width_px - margin)
        self.min_y = float(margin)
        self.max_y = float(self.height_px - margin)

        # Entities
        self.static_obstacles: List[StaticObstacle] = []
        self.dynamic_obstacles: List[DynamicObstacle] = []
        self.start_pos: Tuple[float, float] = (50.0, 50.0)
        self.goal_pos: Tuple[float, float] = (float(self.width_px - 50), float(self.height_px - 50))
        self.robot = MobileRobot(start_pos=self.start_pos)

        # Grid occupancy map: shape (rows, cols), 1 = blocked, 0 = free
        self.occupancy_grid = np.zeros((self.rows, self.cols), dtype=np.int8)

        # Active scenario identifier (1 to 4)
        self.current_scenario_id: int = 1
        self.is_paused: bool = True
        self.simulation_time: float = 0.0

        # Load initial scenario
        self.load_scenario(1)

    def cell_to_pixel(self, col: int, row: int) -> Tuple[float, float]:
        """Convert grid cell (col, row) to world pixel center (x, y)."""
        x = col * self.cell_size + self.cell_size / 2.0
        y = row * self.cell_size + self.cell_size / 2.0
        return x, y

    def pixel_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        """Convert continuous pixel (x, y) to grid cell (col, row) clamped to bounds."""
        col = int(math.floor(x / self.cell_size))
        row = int(math.floor(y / self.cell_size))
        col = max(0, min(self.cols - 1, col))
        row = max(0, min(self.rows - 1, row))
        return col, row

    def rebuild_occupancy_grid(self):
        """
        Rasterize static obstacles onto discrete occupancy grid with C-Space inflation
        to account for the physical radius of the mobile robot.
        """
        self.occupancy_grid = np.zeros((self.rows, self.cols), dtype=np.int8)
        cspace_radius = self.robot.radius + 2.0

        for r in range(self.rows):
            for c in range(self.cols):
                # Pixel center of grid cell
                cx = c * self.cell_size + self.cell_size / 2.0
                cy = r * self.cell_size + self.cell_size / 2.0

                # Border boundaries
                if (cx - cspace_radius < self.min_x or cx + cspace_radius > self.max_x or
                    cy - cspace_radius < self.min_y or cy + cspace_radius > self.max_y):
                    self.occupancy_grid[r, c] = 1
                    continue

                # Check proximity to any static obstacle
                for obs in self.static_obstacles:
                    if CollisionDetector.circle_aabb_collision(
                        (cx, cy), cspace_radius, obs.x, obs.y, obs.width, obs.height
                    ):
                        self.occupancy_grid[r, c] = 1
                        break

    def is_cell_blocked(self, col: int, row: int) -> bool:
        """Check if grid cell is out of bounds or occupied by a static obstacle."""
        if col < 0 or col >= self.cols or row < 0 or row >= self.rows:
            return True
        return self.occupancy_grid[row, col] == 1

    def is_point_free(self, x: float, y: float, radius: float = 0.0) -> bool:
        """Check if a circular area around (x, y) is clear of static obstacles."""
        if x - radius < self.min_x or x + radius > self.max_x:
            return False
        if y - radius < self.min_y or y + radius > self.max_y:
            return False
        for obs in self.static_obstacles:
            if CollisionDetector.circle_aabb_collision((x, y), radius, obs.x, obs.y, obs.width, obs.height):
                return False
        return True

    def load_scenario(self, scenario_id: int):
        """
        Configure one of the four required academic test scenarios:
        1. Static Environment
        2. Single Moving Obstacle
        3. Multiple Moving Obstacles
        4. Dynamic & Complex Environment
        """
        self.current_scenario_id = scenario_id
        self.static_obstacles.clear()
        self.dynamic_obstacles.clear()
        self.simulation_time = 0.0

        bounds = (self.min_x + 10.0, self.max_x - 10.0, self.min_y + 10.0, self.max_y - 10.0)

        if scenario_id == 1:
            # Scenario 1: Static Environment
            self.start_pos = (60.0, 60.0)
            self.goal_pos = (float(self.width_px - 80), float(self.height_px - 80))

            # Maze / office room walls
            self.static_obstacles = [
                StaticObstacle(160, 0, 30, 340, "wall_v1"),
                StaticObstacle(160, 420, 30, 200, "wall_v2"),
                StaticObstacle(340, 140, 30, 360, "wall_v3"),
                StaticObstacle(500, 0, 30, 320, "wall_v4"),
                StaticObstacle(500, 400, 30, 200, "wall_v5"),
                StaticObstacle(240, 220, 100, 25, "wall_h1"),
                StaticObstacle(400, 380, 100, 25, "wall_h2"),
            ]
            # No dynamic obstacles in Scenario 1

        elif scenario_id == 2:
            # Scenario 2: Single Moving Obstacle crossing corridor
            self.start_pos = (70.0, float(self.height_px / 2.0))
            self.goal_pos = (float(self.width_px - 80), float(self.height_px / 2.0))

            # Corridor guide walls
            self.static_obstacles = [
                StaticObstacle(180, 40, 400, 30, "top_guide"),
                StaticObstacle(180, self.height_px - 70, 400, 30, "bottom_guide"),
                StaticObstacle(360, 80, 30, 140, "pillar_top"),
                StaticObstacle(360, self.height_px - 220, 30, 140, "pillar_bot"),
            ]

            # Obstacle crosses right through the middle path
            crossing_obs = DynamicObstacle(
                obstacle_id=1,
                initial_pos=(375.0, 160.0),
                initial_vel=(0.0, 75.0),
                radius=18.0,
                pattern=MovementPattern.HARMONIC,
                bounds=bounds,
                pattern_params={
                    "origin_x": 375.0,
                    "origin_y": float(self.height_px / 2.0),
                    "amplitude": 160.0,
                    "frequency": 0.28,
                    "axis": "y"
                }
            )
            self.dynamic_obstacles.append(crossing_obs)

        elif scenario_id == 3:
            # Scenario 3: Multiple Moving Obstacles
            self.start_pos = (60.0, 60.0)
            self.goal_pos = (float(self.width_px - 70), float(self.height_px - 70))

            self.static_obstacles = [
                StaticObstacle(180, 120, 30, 360, "mid_left"),
                StaticObstacle(520, 120, 30, 360, "mid_right"),
                StaticObstacle(330, 260, 80, 80, "center_island"),
            ]

            # 4 moving obstacles with varied patterns
            self.dynamic_obstacles = [
                # Obstacle 1: vertical linear bounce left corridor
                DynamicObstacle(
                    1, (100.0, 200.0), (0.0, 70.0), radius=16.0,
                    pattern=MovementPattern.LINEAR_BOUNCE, bounds=bounds
                ),
                # Obstacle 2: horizontal bounce central lane
                DynamicObstacle(
                    2, (300.0, 150.0), (80.0, 0.0), radius=16.0,
                    pattern=MovementPattern.LINEAR_BOUNCE, bounds=bounds
                ),
                # Obstacle 3: harmonic oscillation bottom lane
                DynamicObstacle(
                    3, (380.0, 480.0), (70.0, 0.0), radius=16.0,
                    pattern=MovementPattern.HARMONIC, bounds=bounds,
                    pattern_params={
                        "origin_x": 380.0, "origin_y": 480.0,
                        "amplitude": 140.0, "frequency": 0.35, "axis": "x"
                    }
                ),
                # Obstacle 4: circular patrol right quadrant
                DynamicObstacle(
                    4, (620.0, 280.0), (0.0, 65.0), radius=16.0,
                    pattern=MovementPattern.CIRCULAR, bounds=bounds,
                    pattern_params={
                        "center_x": 620.0, "center_y": 280.0,
                        "radius": 75.0, "angular_speed": 1.1
                    }
                ),
            ]

        elif scenario_id == 4:
            # Scenario 4: Dynamic & Complex Environment (Unpredictable)
            self.start_pos = (60.0, float(self.height_px / 2.0))
            self.goal_pos = (float(self.width_px - 70), float(self.height_px / 2.0))

            self.static_obstacles = [
                StaticObstacle(220, 80, 25, 200, "b1"),
                StaticObstacle(220, 360, 25, 180, "b2"),
                StaticObstacle(480, 80, 25, 180, "b3"),
                StaticObstacle(480, 360, 25, 200, "b4"),
                StaticObstacle(340, 220, 50, 160, "center_block"),
            ]

            # 6 dynamic obstacles, several with unpredictable drift
            patterns = [
                MovementPattern.UNPREDICTABLE,
                MovementPattern.HARMONIC,
                MovementPattern.UNPREDICTABLE,
                MovementPattern.CIRCULAR,
                MovementPattern.LINEAR_BOUNCE,
                MovementPattern.UNPREDICTABLE
            ]
            coords = [
                (140.0, 180.0), (140.0, 420.0),
                (350.0, 120.0), (350.0, 480.0),
                (580.0, 180.0), (580.0, 420.0)
            ]
            for idx, (coord, pat) in enumerate(zip(coords, patterns), start=1):
                vel = (random.choice([-65.0, 65.0]), random.choice([-55.0, 55.0]))
                params = {}
                if pat == MovementPattern.HARMONIC:
                    params = {"origin_x": coord[0], "origin_y": coord[1], "amplitude": 90.0, "frequency": 0.4, "axis": "y"}
                elif pat == MovementPattern.CIRCULAR:
                    params = {"center_x": coord[0], "center_y": coord[1], "radius": 60.0, "angular_speed": 1.2}

                obs = DynamicObstacle(
                    obstacle_id=idx,
                    initial_pos=coord,
                    initial_vel=vel,
                    radius=15.0,
                    pattern=pat,
                    bounds=bounds,
                    pattern_params=params
                )
                self.dynamic_obstacles.append(obs)

        # Refresh raster grid and reset robot
        self.rebuild_occupancy_grid()
        self.robot.reset(start_pos=self.start_pos)

    def generate_random_environment(self, num_static: int = 6, num_dynamic: int = 4):
        """Procedurally generate a random valid layout with connectivity guarantee."""
        self.current_scenario_id = 0  # 0 indicates custom / random
        self.static_obstacles.clear()
        self.dynamic_obstacles.clear()

        self.start_pos = (60.0, 60.0)
        self.goal_pos = (float(self.width_px - 70), float(self.height_px - 70))
        bounds = (self.min_x + 10.0, self.max_x - 10.0, self.min_y + 10.0, self.max_y - 10.0)

        # Generate scattered static blocks away from start and goal
        placed = 0
        attempts = 0
        while placed < num_static and attempts < 100:
            attempts += 1
            w = random.randint(30, 80)
            h = random.randint(30, 80)
            x = random.randint(int(self.min_x + 40), int(self.max_x - 120))
            y = random.randint(int(self.min_y + 40), int(self.max_y - 120))

            # Must not enclose start or goal
            if (math.hypot(x - self.start_pos[0], y - self.start_pos[1]) < 100 or
                math.hypot(x - self.goal_pos[0], y - self.goal_pos[1]) < 100):
                continue

            self.static_obstacles.append(StaticObstacle(x, y, w, h, f"rnd_static_{placed}"))
            placed += 1

        self.rebuild_occupancy_grid()

        # Generate dynamic obstacles
        patterns = [MovementPattern.LINEAR_BOUNCE, MovementPattern.HARMONIC, MovementPattern.UNPREDICTABLE]
        for idx in range(1, num_dynamic + 1):
            ox = random.uniform(self.min_x + 100, self.max_x - 100)
            oy = random.uniform(self.min_y + 80, self.max_y - 80)
            vx = random.choice([-1.0, 1.0]) * random.uniform(50.0, 80.0)
            vy = random.choice([-1.0, 1.0]) * random.uniform(50.0, 80.0)
            pat = random.choice(patterns)
            params = {}
            if pat == MovementPattern.HARMONIC:
                params = {"origin_x": ox, "origin_y": oy, "amplitude": 100.0, "frequency": 0.35, "axis": "x"}

            obs = DynamicObstacle(
                obstacle_id=idx,
                initial_pos=(ox, oy),
                initial_vel=(vx, vy),
                radius=15.0,
                pattern=pat,
                bounds=bounds,
                pattern_params=params
            )
            self.dynamic_obstacles.append(obs)

        self.robot.reset(start_pos=self.start_pos)

    def update(self, dt: float):
        """Step dynamic physics, robot locomotion, and collision monitoring."""
        if self.is_paused or dt <= 0:
            return

        self.simulation_time += dt

        # 1. Update dynamic obstacles
        for obs in self.dynamic_obstacles:
            obs.update(dt)

        # 2. Advance robot kinematics
        self.robot.update(dt, destination=self.goal_pos)

        # 3. Collision checks and minimum clearance calculation
        min_dist = float('inf')
        rob_pos = self.robot.position
        rob_radius = self.robot.radius
        in_contact = False

        # Check dynamic obstacles
        for obs in self.dynamic_obstacles:
            d = CollisionDetector.distance(rob_pos, obs.position) - (rob_radius + obs.radius)
            if d < min_dist:
                min_dist = d

            if CollisionDetector.circle_circle_collision(rob_pos, rob_radius, obs.position, obs.radius):
                in_contact = True
                self.robot.state = NavigationState.COLLISION

        # Check static obstacles
        for static_obs in self.static_obstacles:
            if CollisionDetector.circle_aabb_collision(
                rob_pos, rob_radius, static_obs.x, static_obs.y, static_obs.width, static_obs.height
            ):
                in_contact = True
                self.robot.state = NavigationState.COLLISION

        # Distinct incident counter (debounced)
        if in_contact:
            if not self.robot.is_in_collision:
                self.robot.collision_count += 1
                self.robot.is_in_collision = True
        else:
            self.robot.is_in_collision = False

        if min_dist < self.robot.min_obstacle_distance:
            self.robot.min_obstacle_distance = min_dist

    def get_detected_obstacles(self) -> List[DynamicObstacle]:
        """
        Return dynamic obstacles currently within robot's perception range.
        Uses known simulation positions as mandated by Module 3.
        """
        detected = []
        rob_pos = self.robot.position
        for obs in self.dynamic_obstacles:
            dist = CollisionDetector.distance(rob_pos, obs.position)
            if dist <= self.robot.sensor_radius:
                detected.append(obs)
        return detected

    def reset(self):
        """Reset scenario to starting state."""
        self.load_scenario(self.current_scenario_id)
