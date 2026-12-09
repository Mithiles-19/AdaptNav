"""
Collision Detection and Geometric Utilities for AdaptNav.
Provides exact continuous circle-circle, circle-AABB, segment-circle,
and Time-To-Collision (TTC) calculations.
"""

import math
from typing import Tuple, List, Optional, Dict
import numpy as np


class CollisionDetector:
    """Provides spatial collision checks and clearance calculations."""

    @staticmethod
    def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """Euclidean distance between two 2D points."""
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    @staticmethod
    def circle_circle_collision(
        p1: Tuple[float, float], r1: float,
        p2: Tuple[float, float], r2: float,
        margin: float = 0.0
    ) -> bool:
        """True if two circles intersect or violate safety margin."""
        dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        return dist <= (r1 + r2 + margin)

    @staticmethod
    def circle_aabb_collision(
        circle_pos: Tuple[float, float], radius: float,
        rect_x: float, rect_y: float, rect_w: float, rect_h: float,
        margin: float = 0.0
    ) -> bool:
        """True if circle intersects axis-aligned bounding box with optional margin."""
        cx, cy = circle_pos
        # Find closest point on rectangle to circle center
        closest_x = max(rect_x - margin, min(cx, rect_x + rect_w + margin))
        closest_y = max(rect_y - margin, min(cy, rect_y + rect_h + margin))
        dist = math.hypot(cx - closest_x, cy - closest_y)
        return dist <= radius

    @staticmethod
    def segment_circle_intersection(
        seg_start: Tuple[float, float],
        seg_end: Tuple[float, float],
        circle_pos: Tuple[float, float],
        radius: float
    ) -> bool:
        """True if 2D line segment intersects or passes within radius of circle."""
        x1, y1 = seg_start
        x2, y2 = seg_end
        cx, cy = circle_pos

        dx = x2 - x1
        dy = y2 - y1
        seg_len_sq = dx * dx + dy * dy

        if seg_len_sq < 1e-9:
            return math.hypot(cx - x1, cy - y1) <= radius

        # Project circle onto segment line: t = dot(C - P1, P2 - P1) / len_sq
        t = max(0.0, min(1.0, ((cx - x1) * dx + (cy - y1) * dy) / seg_len_sq))
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy

        dist = math.hypot(cx - proj_x, cy - proj_y)
        return dist <= radius

    @staticmethod
    def calculate_ttc(
        robot_pos: Tuple[float, float],
        robot_vel: Tuple[float, float],
        robot_radius: float,
        obs_pos: Tuple[float, float],
        obs_vel: Tuple[float, float],
        obs_radius: float,
        max_horizon: float = 5.0
    ) -> Tuple[Optional[float], float]:
        """
        Calculate Time-To-Collision (TTC) and minimum predicted separation distance.
        Assumes current linear velocities continue over max_horizon.

        Returns:
            (ttc_seconds_or_None, min_distance)
        """
        rx, ry = robot_pos
        rvx, rvy = robot_vel
        ox, oy = obs_pos
        ovx, ovy = obs_vel

        # Relative position and velocity: r = p_obs - p_rob, v = v_obs - v_rob
        dx = ox - rx
        dy = oy - ry
        dvx = ovx - rvx
        dvy = ovy - rvy

        combined_radius = robot_radius + obs_radius

        # Current distance
        cur_dist = math.hypot(dx, dy)
        if cur_dist <= combined_radius:
            return 0.0, cur_dist

        # Relative speed squared
        rel_speed_sq = dvx * dvx + dvy * dvy
        if rel_speed_sq < 1e-6:
            # Moving in parallel / same speed
            return None, cur_dist

        # Time of closest approach t_min = - dot(d, dv) / |dv|^2
        dot_d_dv = dx * dvx + dy * dvy
        t_min = -dot_d_dv / rel_speed_sq

        if t_min < 0 or t_min > max_horizon:
            # Diverging or closest approach occurs past horizon
            dist_at_horizon = math.hypot(dx + dvx * max_horizon, dy + dvy * max_horizon)
            return None, min(cur_dist, dist_at_horizon)

        # Distance at closest approach
        closest_dx = dx + dvx * t_min
        closest_dy = dy + dvy * t_min
        min_dist = math.hypot(closest_dx, closest_dy)

        if min_dist <= combined_radius:
            return t_min, min_dist
        else:
            return None, min_dist

    @staticmethod
    def path_risk_assessment(
        path: List[Tuple[float, float]],
        robot_speed: float,
        predicted_trajectories: Dict[int, List[Tuple[float, float]]],
        dt: float,
        safety_radius: float
    ) -> Tuple[bool, Optional[Tuple[float, float]], float]:
        """
        Check if robot following planned path will collide with any ML-predicted obstacle trajectory.
        Simulates the robot advancing along its waypoints step by step at robot_speed.

        Returns:
            (collision_predicted, conflict_coordinate, time_to_conflict)
        """
        if not path or len(path) < 2 or not predicted_trajectories:
            return False, None, float('inf')

        # Compute cumulative distance along path
        cum_dists = [0.0]
        for i in range(1, len(path)):
            d = math.hypot(path[i][0] - path[i-1][0], path[i][1] - path[i-1][1])
            cum_dists.append(cum_dists[-1] + d)

        total_length = cum_dists[-1]
        effective_speed = max(10.0, robot_speed)

        # Determine maximum forecast horizon available
        max_steps = max((len(traj) for traj in predicted_trajectories.values()), default=0)
        if max_steps == 0:
            return False, None, float('inf')

        # Check at each prediction time step tau = step * dt
        for step_idx in range(max_steps):
            t_eval = (step_idx + 1) * dt
            target_dist = t_eval * effective_speed

            if target_dist > total_length:
                # Robot has already reached destination
                break

            # Find robot position along polyline at distance target_dist
            rob_x, rob_y = path[0]
            for seg_i in range(len(path) - 1):
                if cum_dists[seg_i] <= target_dist <= cum_dists[seg_i + 1]:
                    seg_len = cum_dists[seg_i + 1] - cum_dists[seg_i]
                    alpha = (target_dist - cum_dists[seg_i]) / max(1e-6, seg_len)
                    rob_x = path[seg_i][0] + alpha * (path[seg_i + 1][0] - path[seg_i][0])
                    rob_y = path[seg_i][1] + alpha * (path[seg_i + 1][1] - path[seg_i][1])
                    break

            # Check distance against all obstacles predicted at step_idx
            for obs_id, traj in predicted_trajectories.items():
                if step_idx < len(traj):
                    ox, oy = traj[step_idx]
                    dist = math.hypot(rob_x - ox, rob_y - oy)
                    if dist <= safety_radius:
                        return True, (ox, oy), t_eval

        return False, None, float('inf')
