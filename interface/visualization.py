"""
High-Resolution Simulation Viewport Renderer for AdaptNav.
Renders the grid environment, robot chassis, static structures, dynamic obstacles,
ML predicted future trajectories, and risk heatmaps with native resolution vector scaling.
"""

import math
from typing import Tuple, List, Dict, Optional
import pygame
import numpy as np

from simulation.environment import GridEnvironment
from simulation.robot import MobileRobot, NavigationState
from simulation.obstacles import DynamicObstacle, StaticObstacle


class SimulationRenderer:
    """Visualizes 2D robotics simulation elements with dynamic resolution scaling."""

    def __init__(self, cell_size: int = 25):
        self.cell_size = cell_size

        # Color Palette (Nord / Modern Dark Theme)
        self.COLOR_BG = (18, 22, 31)
        self.COLOR_GRID = (28, 34, 48)
        self.COLOR_BORDER = (45, 55, 75)

        # Static Obstacles
        self.COLOR_STATIC = (60, 68, 86)
        self.COLOR_STATIC_BORDER = (90, 102, 128)

        # Dynamic Obstacles
        self.COLOR_DYNAMIC = (235, 75, 75)
        self.COLOR_DYNAMIC_CORE = (180, 40, 40)
        self.COLOR_DYNAMIC_TRAIL = (210, 60, 60)

        # Robot
        self.COLOR_ROBOT = (40, 140, 245)
        self.COLOR_ROBOT_CORE = (20, 90, 190)
        self.COLOR_ROBOT_HEADING = (120, 220, 255)
        self.COLOR_SENSOR_RANGE = (30, 90, 170, 35)

        # Target Goal
        self.COLOR_GOAL = (50, 215, 120)
        self.COLOR_GOAL_PULSE = (50, 215, 120, 60)

        # Path & Predictions
        self.COLOR_PATH = (0, 215, 255)
        self.COLOR_PREDICTION_LINE = (255, 205, 50)
        self.COLOR_PREDICTION_PT = (255, 230, 90)

    def draw_grid(self, surface: pygame.Surface, cols: int, rows: int, scale: float = 1.0):
        """Render background canvas and discrete grid lines at native scaled resolution."""
        surface.fill(self.COLOR_BG)
        cell = self.cell_size * scale
        w_px = int(cols * cell)
        h_px = int(rows * cell)

        for c in range(cols + 1):
            x = int(c * cell)
            pygame.draw.line(surface, self.COLOR_GRID, (x, 0), (x, h_px), 1)

        for r in range(rows + 1):
            y = int(r * cell)
            pygame.draw.line(surface, self.COLOR_GRID, (0, y), (w_px, y), 1)

    def draw_dynamic_cost_field(self, surface: pygame.Surface, cost_field: Optional[np.ndarray], scale: float = 1.0):
        """Render semi-transparent heat glow over cells with high predicted collision risk."""
        if cost_field is None:
            return

        rows, cols = cost_field.shape
        max_cost = float(np.max(cost_field))
        if max_cost < 0.1:
            return

        cell = self.cell_size * scale
        cell_int = int(math.ceil(cell))
        heat_surf = pygame.Surface((cell_int, cell_int), pygame.SRCALPHA)

        for r in range(rows):
            for c in range(cols):
                val = cost_field[r, c]
                if val > 0.4:
                    intensity = min(1.0, val / max(1.0, max_cost))
                    alpha = int(intensity * 120)
                    heat_surf.fill((255, 110, 20, alpha))
                    surface.blit(heat_surf, (int(c * cell), int(r * cell)))

    def draw_static_obstacles(self, surface: pygame.Surface, obstacles: List[StaticObstacle], scale: float = 1.0):
        """Draw rounded rectangular walls and barriers with scaled shadow and borders."""
        for obs in obstacles:
            ox = int(obs.x * scale)
            oy = int(obs.y * scale)
            ow = int(obs.width * scale)
            oh = int(obs.height * scale)
            b_rad = max(2, int(4 * scale))
            r = pygame.Rect(ox, oy, ow, oh)

            # Drop shadow
            shadow_offset = max(2, int(3 * scale))
            shadow_r = pygame.Rect(r.x + shadow_offset, r.y + shadow_offset, r.width, r.height)
            pygame.draw.rect(surface, (12, 15, 22), shadow_r, border_radius=b_rad)

            # Body and border
            pygame.draw.rect(surface, self.COLOR_STATIC, r, border_radius=b_rad)
            pygame.draw.rect(surface, self.COLOR_STATIC_BORDER, r, width=max(1, int(2 * scale)), border_radius=b_rad)

    def draw_goal(self, surface: pygame.Surface, goal_pos: Tuple[float, float], anim_time: float, scale: float = 1.0):
        """Draw animated pulsing destination beacon."""
        gx, gy = int(goal_pos[0] * scale), int(goal_pos[1] * scale)
        base_r = 14.0 * scale
        pulse_r = int(base_r + (8.0 * scale) * (0.5 + 0.5 * math.sin(anim_time * 5.0)))

        # Pulsing outer ring
        pulse_surf = pygame.Surface((pulse_r * 2 + 6, pulse_r * 2 + 6), pygame.SRCALPHA)
        pygame.draw.circle(
            pulse_surf, self.COLOR_GOAL_PULSE,
            (pulse_r + 3, pulse_r + 3), pulse_r, width=max(1, int(2 * scale))
        )
        surface.blit(pulse_surf, (gx - pulse_r - 3, gy - pulse_r - 3))

        # Main marker
        main_r = max(6, int(12 * scale))
        pygame.draw.circle(surface, self.COLOR_GOAL, (gx, gy), main_r)
        pygame.draw.circle(surface, (15, 75, 40), (gx, gy), main_r, width=max(1, int(2 * scale)))
        pygame.draw.circle(surface, (230, 255, 240), (gx, gy), max(2, int(4 * scale)))

    def draw_planned_path(
        self,
        surface: pygame.Surface,
        path: List[Tuple[float, float]],
        current_idx: int = 0,
        scale: float = 1.0
    ):
        """Draw electric blue glowing path polyline and waypoint markers."""
        if not path or len(path) < 2:
            return

        points = [(int(p[0] * scale), int(p[1] * scale)) for p in path]
        line_w = max(2, int(3 * scale))
        pygame.draw.lines(surface, self.COLOR_PATH, False, points, line_w)

        # Waypoint nodes
        wp_r = max(2, int(3 * scale))
        for i, (px, py) in enumerate(points):
            if i >= current_idx:
                pygame.draw.circle(surface, (130, 230, 255), (px, py), wp_r)

    def draw_dynamic_obstacles(
        self,
        surface: pygame.Surface,
        obstacles: List[DynamicObstacle],
        font: pygame.font.Font,
        scale: float = 1.0
    ):
        """Draw moving obstacles with history trails and heading vectors."""
        for obs in obstacles:
            ox, oy = int(obs.x * scale), int(obs.y * scale)
            rad = max(4, int(obs.radius * scale))

            # Motion trail
            history = list(obs.history)
            if len(history) > 2:
                trail_pts = [(int(h[0] * scale), int(h[1] * scale)) for h in history[-14::2]]
                if len(trail_pts) >= 2:
                    pygame.draw.lines(surface, (140, 50, 60), False, trail_pts, max(1, int(2 * scale)))

            # Body circle
            pygame.draw.circle(surface, self.COLOR_DYNAMIC, (ox, oy), rad)
            pygame.draw.circle(surface, self.COLOR_DYNAMIC_CORE, (ox, oy), rad, width=max(1, int(2 * scale)))

            # Velocity vector line
            speed = obs.speed
            if speed > 1.0:
                vx_norm = obs.vx / speed
                vy_norm = obs.vy / speed
                arrow_len = (obs.radius + speed * 0.15) * scale
                end_x = int(ox + vx_norm * arrow_len)
                end_y = int(oy + vy_norm * arrow_len)
                pygame.draw.line(surface, (255, 190, 190), (ox, oy), (end_x, end_y), max(1, int(2 * scale)))

            # Label badge
            lbl = font.render(f"O{obs.id}", True, (255, 230, 230))
            surface.blit(lbl, (ox - lbl.get_width() // 2, oy - rad - int(15 * scale)))

    def draw_predicted_trajectories(
        self,
        surface: pygame.Surface,
        predicted_trajectories: Dict[int, List[Tuple[float, float]]],
        obstacles_map: Dict[int, DynamicObstacle],
        scale: float = 1.0
    ):
        """Draw ML-predicted future positions as dashed trajectory markers."""
        for obs_id, traj in predicted_trajectories.items():
            if not traj:
                continue

            obs = obstacles_map.get(obs_id)
            start_pt = (obs.x * scale, obs.y * scale) if obs else (traj[0][0] * scale, traj[0][1] * scale)

            curr_pt = start_pt
            dash_w = max(1, int(2 * scale))
            dash_len = max(4.0, 6.0 * scale)

            for step_i, (px, py) in enumerate(traj):
                target_pt = (px * scale, py * scale)
                self._draw_dashed_line(surface, self.COLOR_PREDICTION_LINE, curr_pt, target_pt, width=dash_w, dash_len=dash_len)
                curr_pt = target_pt

                # Future predicted position circle
                rad = max(3, int((12 - step_i * 1.5) * scale))
                pygame.draw.circle(surface, self.COLOR_PREDICTION_PT, (int(target_pt[0]), int(target_pt[1])), rad, width=1)
                pygame.draw.circle(surface, (255, 240, 140), (int(target_pt[0]), int(target_pt[1])), max(1, int(2 * scale)))

    def draw_robot(
        self,
        surface: pygame.Surface,
        robot: MobileRobot,
        anim_time: float,
        scale: float = 1.0
    ):
        """Draw autonomous mobile robot with heading vector, wheels, and perception field."""
        rx, ry = int(robot.x * scale), int(robot.y * scale)
        rad = max(5, int(robot.radius * scale))

        # 1. Past trajectory breadcrumbs
        if len(robot.trajectory_trail) > 1:
            trail_pts = [(int(p[0] * scale), int(p[1] * scale)) for p in robot.trajectory_trail[-80::3]]
            if len(trail_pts) >= 2:
                pygame.draw.lines(surface, (30, 85, 140), False, trail_pts, max(1, int(2 * scale)))

        # 2. Sensor detection radius circle
        sensor_r = int(robot.sensor_radius * scale)
        sensor_surf = pygame.Surface((sensor_r * 2 + 4, sensor_r * 2 + 4), pygame.SRCALPHA)
        pygame.draw.circle(sensor_surf, (30, 110, 190, 22), (sensor_r + 2, sensor_r + 2), sensor_r)
        pygame.draw.circle(sensor_surf, (60, 140, 230, 60), (sensor_r + 2, sensor_r + 2), sensor_r, width=1)
        surface.blit(sensor_surf, (rx - sensor_r - 2, ry - sensor_r - 2))

        # 3. Safety clearance perimeter ring
        safety_r = int((robot.radius + robot.safety_margin) * scale)
        self._draw_dashed_circle(surface, (50, 160, 255, 100), (rx, ry), safety_r, num_segments=16)

        # 4. Robot Chassis
        body_color = self.COLOR_ROBOT
        if robot.state == NavigationState.DANGER:
            body_color = (235, 60, 60)
        elif robot.state == NavigationState.WARNING:
            body_color = (245, 175, 45)
        elif robot.state == NavigationState.COLLISION:
            body_color = (190, 50, 210)

        pygame.draw.circle(surface, body_color, (rx, ry), rad)
        pygame.draw.circle(surface, (15, 45, 90), (rx, ry), rad, width=max(1, int(2 * scale)))

        # 5. Wheels
        cos_h = math.cos(robot.heading)
        sin_h = math.sin(robot.heading)
        wheel_r = max(2, int(4 * scale))
        for side in (-1, 1):
            wx = rx + side * (rad + 1) * (-sin_h)
            wy = ry + side * (rad + 1) * (cos_h)
            pygame.draw.circle(surface, (30, 35, 45), (int(wx), int(wy)), wheel_r)

        # 6. Heading orientation pointer
        arrow_len = (robot.radius + 9.0) * scale
        head_x = int(rx + arrow_len * cos_h)
        head_y = int(ry + arrow_len * sin_h)
        pygame.draw.line(surface, self.COLOR_ROBOT_HEADING, (rx, ry), (head_x, head_y), max(2, int(3 * scale)))
        pygame.draw.circle(surface, (255, 255, 255), (head_x, head_y), max(1, int(2 * scale)))

    def _draw_dashed_line(
        self,
        surface: pygame.Surface,
        color: Tuple[int, int, int],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        width: int = 1,
        dash_len: float = 6.0
    ):
        """Draw dashed 2D line segment."""
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if dist < 1e-4:
            return
        dashes = max(1, int(dist / (dash_len * 2.0)))
        dx = (p2[0] - p1[0]) / dist
        dy = (p2[1] - p1[1]) / dist

        for i in range(dashes):
            s = i * 2.0 * dash_len
            e = min(dist, s + dash_len)
            start = (int(p1[0] + dx * s), int(p1[1] + dy * s))
            end = (int(p1[0] + dx * e), int(p1[1] + dy * e))
            pygame.draw.line(surface, color, start, end, width)

    def _draw_dashed_circle(
        self,
        surface: pygame.Surface,
        color: Tuple[int, int, int, int],
        center: Tuple[int, int],
        radius: int,
        num_segments: int = 16
    ):
        """Draw dashed circle perimeter."""
        cx, cy = center
        arc_len = (2.0 * math.pi) / num_segments
        circ_surf = pygame.Surface((radius * 2 + 4, radius * 2 + 4), pygame.SRCALPHA)
        for i in range(0, num_segments, 2):
            a1 = i * arc_len
            a2 = (i + 1) * arc_len
            p1 = (radius + 2 + radius * math.cos(a1), radius + 2 + radius * math.sin(a1))
            p2 = (radius + 2 + radius * math.cos(a2), radius + 2 + radius * math.sin(a2))
            pygame.draw.line(circ_surf, color, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 1)
        surface.blit(circ_surf, (cx - radius - 2, cy - radius - 2))
