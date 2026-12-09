"""
Adaptive Path Planning and Decision System for AdaptNav.
Integrates A* navigation with Machine Learning trajectory predictions to achieve
proactive, risk-aware collision avoidance in dynamic environments.
"""

import math
import time
from enum import Enum
from typing import Tuple, List, Dict, Optional, Any
import numpy as np

from simulation.robot import NavigationState, MobileRobot
from simulation.environment import GridEnvironment
from simulation.collision import CollisionDetector
from simulation.obstacles import DynamicObstacle
from .astar import AStarPlanner
from .prediction import TrajectoryPredictorBridge


class NavigationMode(Enum):
    TRADITIONAL_ASTAR = "Traditional A* (Reactive)"
    ADAPTNAV = "AdaptNav (ML Predictive)"


class AdaptiveNavigationPlanner:
    """
    Coordinates path planning, ML trajectory risk assessment,
    dynamic cost-field inflation, and proactive replanning.
    """

    def __init__(
        self,
        planner: AStarPlanner,
        predictor_bridge: TrajectoryPredictorBridge,
        mode: NavigationMode = NavigationMode.ADAPTNAV,
        replan_cooldown: float = 0.35
    ):
        self.planner = planner
        self.predictor_bridge = predictor_bridge
        self.mode = mode
        self.replan_cooldown = replan_cooldown

        # Safety thresholds
        self.danger_distance = 36.0    # Combined radii (~29px) + 7px buffer
        self.warning_distance = 75.0   # Lookahead proximity
        self.ttc_danger_thresh = 1.4   # Critical seconds to collision
        self.ttc_warning_thresh = 3.2  # Warning seconds to collision

        # Timers and state
        self.last_replan_time: float = -1.0
        self.active_predicted_trajectories: Dict[int, List[Tuple[float, float]]] = {}
        self.dynamic_cost_field: Optional[np.ndarray] = None
        self.last_conflict_coord: Optional[Tuple[float, float]] = None
        self.last_ttc: float = float('inf')

    def set_mode(self, mode: NavigationMode):
        """Toggle between Traditional A* and AdaptNav."""
        self.mode = mode
        self.dynamic_cost_field = None

    def plan_initial_path(self, env: GridEnvironment) -> bool:
        """Calculate primary route from start to destination."""
        path = self.planner.plan_continuous(
            occupancy_grid=env.occupancy_grid,
            start_pixel=env.robot.position,
            goal_pixel=env.goal_pos,
            smooth=True
        )
        if path:
            env.robot.set_path(path, increment_replan=False)
            env.robot.state = NavigationState.SAFE
            return True
        return False

    def build_dynamic_cost_field(
        self,
        grid_shape: Tuple[int, int],
        cell_size: float,
        conflict_points: List[Tuple[float, float]],
        sigma_cells: float = 2.2,
        peak_weight: float = 14.0
    ) -> np.ndarray:
        """
        Synthesize a 2D Gaussian cost inflation field centered around predicted collision coordinates.
        Allows A* to find smooth proactive detours away from dynamic danger zones.
        """
        rows, cols = grid_shape
        cost_field = np.zeros((rows, cols), dtype=np.float32)

        for px, py in conflict_points:
            target_col = int(math.floor(px / cell_size))
            target_row = int(math.floor(py / cell_size))

            # Inflate a spatial radius of 4 cells around conflict
            r_radius = int(math.ceil(sigma_cells * 2.2))
            for dr in range(-r_radius, r_radius + 1):
                for dc in range(-r_radius, r_radius + 1):
                    nr = target_row + dr
                    nc = target_col + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        dist_sq = dr * dr + dc * dc
                        added = peak_weight * math.exp(-dist_sq / (2.0 * sigma_cells * sigma_cells))
                        cost_field[nr, nc] += added

        return cost_field

    def evaluate_and_adapt(self, env: GridEnvironment, current_time: float) -> NavigationState:
        """
        Core navigation loop called every simulation frame.
        Evaluates risk and triggers adaptive replanning if necessary.
        """
        robot = env.robot

        # If already finished or idle, skip
        if robot.state in (NavigationState.REACHED_GOAL, NavigationState.IDLE):
            return robot.state

        # Get detected dynamic obstacles
        obstacles = env.get_detected_obstacles()

        # Compute nearest obstacle distance
        nearest_dist = float('inf')
        rob_pos = robot.position
        for obs in obstacles:
            d = CollisionDetector.distance(rob_pos, obs.position) - (robot.radius + obs.radius)
            if d < nearest_dist:
                nearest_dist = d

        # =====================================================================
        # APPROACH B: AdaptNav (Machine Learning-Based Predictive Navigation)
        # =====================================================================
        if self.mode == NavigationMode.ADAPTNAV:
            # 1. Generate ML trajectory predictions
            self.active_predicted_trajectories = self.predictor_bridge.predict_all(
                obstacles=obstacles,
                current_time=current_time
            )

            # 2. Path-level spatial-temporal collision risk assessment
            dt_step = self.predictor_bridge.predictor.dt
            # Evaluate along the remaining route ahead from robot's CURRENT position
            remaining_path = [robot.position] + list(robot.planned_path[robot.current_waypoint_idx:])
            has_conflict, conflict_pt, ttc = CollisionDetector.path_risk_assessment(
                path=remaining_path,
                robot_speed=robot.current_speed if robot.current_speed > 15 else robot.max_speed,
                predicted_trajectories=self.active_predicted_trajectories,
                dt=dt_step,
                safety_radius=robot.radius + 20.0
            )

            self.last_conflict_coord = conflict_pt
            self.last_ttc = ttc

            # 3. Decision Rules (SAFE / WARNING / DANGER)
            is_danger = False
            is_warning = False

            if nearest_dist < self.danger_distance or (has_conflict and ttc <= self.ttc_danger_thresh):
                is_danger = True
            elif nearest_dist < self.warning_distance or (has_conflict and ttc <= self.ttc_warning_thresh):
                is_warning = True

            if is_danger:
                robot.state = NavigationState.DANGER
            elif is_warning:
                robot.state = NavigationState.WARNING
            else:
                robot.state = NavigationState.SAFE

            # 4. Proactive Adaptive Replanning
            can_replan = (current_time - self.last_replan_time) >= self.replan_cooldown

            if (has_conflict or is_warning) and can_replan:
                # Collect all predicted obstacle locations around the conflict horizon
                risk_coords = []
                for obs_id, traj in self.active_predicted_trajectories.items():
                    for pt in traj:
                        risk_coords.append(pt)
                # Also include current obstacle locations if within warning range
                for obs in obstacles:
                    if CollisionDetector.distance(rob_pos, obs.position) <= self.warning_distance + 20:
                        risk_coords.append(obs.position)

                # Synthesize dynamic cost field
                self.dynamic_cost_field = self.build_dynamic_cost_field(
                    grid_shape=env.occupancy_grid.shape,
                    cell_size=env.cell_size,
                    conflict_points=risk_coords,
                    sigma_cells=2.4,
                    peak_weight=22.0
                )

                # Proactively calculate alternative route around predicted danger zone
                new_path = self.planner.plan_continuous(
                    occupancy_grid=env.occupancy_grid,
                    start_pixel=robot.position,
                    goal_pixel=env.goal_pos,
                    cost_field=self.dynamic_cost_field,
                    smooth=True
                )

                if new_path and len(new_path) >= 2:
                    robot.set_path(new_path, increment_replan=True)
                    self.last_replan_time = current_time

            elif not has_conflict and self.dynamic_cost_field is not None and can_replan:
                # Path is clear; gently relax back to direct optimal path
                self.dynamic_cost_field = None
                direct_path = self.planner.plan_continuous(
                    occupancy_grid=env.occupancy_grid,
                    start_pixel=robot.position,
                    goal_pixel=env.goal_pos,
                    cost_field=None,
                    smooth=True
                )
                if direct_path:
                    robot.set_path(direct_path, increment_replan=False)
                    self.last_replan_time = current_time

        # =====================================================================
        # APPROACH A: Traditional A* (Reactive Only, No ML Prediction)
        # =====================================================================
        else:
            self.active_predicted_trajectories.clear()
            self.last_conflict_coord = None
            self.last_ttc = float('inf')

            # State based purely on current distance
            if nearest_dist < self.danger_distance:
                robot.state = NavigationState.DANGER
            elif nearest_dist < self.warning_distance:
                robot.state = NavigationState.WARNING
            else:
                robot.state = NavigationState.SAFE

            # Reactive blockage detection: check if obstacle currently blocks next waypoint segment
            can_replan = (current_time - self.last_replan_time) >= self.replan_cooldown
            is_blocked = False

            if robot.planned_path and robot.current_waypoint_idx < len(robot.planned_path):
                target_wp = robot.planned_path[robot.current_waypoint_idx]
                for obs in obstacles:
                    if CollisionDetector.segment_circle_intersection(
                        robot.position, target_wp, obs.position, obs.radius + robot.radius
                    ):
                        is_blocked = True
                        break

            if is_blocked and can_replan:
                # Temporarily rasterize instantaneous obstacle positions onto a reactive grid
                reactive_grid = env.occupancy_grid.copy()
                for obs in obstacles:
                    oc, or_idx = env.pixel_to_cell(obs.x, obs.y)
                    # Mark cell and immediate 1-cell radius
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr = or_idx + dr
                            nc = oc + dc
                            if 0 <= nr < env.rows and 0 <= nc < env.cols:
                                reactive_grid[nr, nc] = 1

                replan_path = self.planner.plan_continuous(
                    occupancy_grid=reactive_grid,
                    start_pixel=robot.position,
                    goal_pixel=env.goal_pos,
                    smooth=True
                )
                if replan_path:
                    robot.set_path(replan_path, increment_replan=True)
                    self.last_replan_time = current_time

        return robot.state

    def get_telemetry(self) -> Dict[str, Any]:
        """Telemetry snapshot for UI and benchmark reporting."""
        return {
            "mode": self.mode.value,
            "has_conflict": self.last_conflict_coord is not None,
            "conflict_coord": self.last_conflict_coord,
            "ttc": round(self.last_ttc, 2) if self.last_ttc != float('inf') else None,
            "replan_cooldown_ready": (time.time() - self.last_replan_time) >= self.replan_cooldown
        }
