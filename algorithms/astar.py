"""
A* Path Planning Algorithm for AdaptNav.
Provides 8-connected grid navigation with octile heuristic,
obstacle cost inflation, corner-cutting prevention, and line-of-sight path smoothing.
"""

import math
import heapq
from typing import Tuple, List, Optional, Dict
import numpy as np


class AStarPlanner:
    """
    Cost-aware A* path planner on 2D discrete grids.
    Supports dynamic cost fields (risk maps) and path smoothing.
    """

    def __init__(self, cell_size: int = 25):
        self.cell_size = float(cell_size)

        # 8-connected motion primitives: (d_col, d_row, cost)
        SQRT2 = math.sqrt(2.0)
        self.motions = [
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, SQRT2),
            (-1, 1, SQRT2),
            (1, -1, SQRT2),
            (-1, -1, SQRT2),
        ]

    @staticmethod
    def heuristic(c1: int, r1: int, c2: int, r2: int) -> float:
        """Octile distance heuristic for 8-connected grid navigation."""
        dx = abs(c1 - c2)
        dy = abs(r1 - r2)
        # D * (dx + dy) + (D2 - 2 * D) * min(dx, dy)
        return 1.0 * (dx + dy) + (math.sqrt(2.0) - 2.0) * min(dx, dy)

    def plan(
        self,
        occupancy_grid: np.ndarray,
        start_cell: Tuple[int, int],
        goal_cell: Tuple[int, int],
        cost_field: Optional[np.ndarray] = None,
        safety_inflation: int = 1
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Find minimum-cost discrete path from start_cell to goal_cell.

        Args:
            occupancy_grid: 2D array (rows, cols) where 1=blocked, 0=free.
            start_cell: (start_col, start_row).
            goal_cell: (goal_col, goal_row).
            cost_field: Optional 2D array of additional cell traversal penalties.
            safety_inflation: Cells adjacent to walls receive penalty to prevent wall grazing.

        Returns:
            List of (col, row) grid cells or None if unreachable.
        """
        rows, cols = occupancy_grid.shape
        sc, sr = start_cell
        gc, gr = goal_cell

        # Clamp bounds
        sc = max(0, min(cols - 1, sc))
        sr = max(0, min(rows - 1, sr))
        gc = max(0, min(cols - 1, gc))
        gr = max(0, min(rows - 1, gr))

        # Check if endpoints are impassable
        if occupancy_grid[sr, sc] == 1:
            # Shift start to closest free cell
            sc, sr = self._find_nearest_free_cell(occupancy_grid, sc, sr)
            if sc is None:
                return None

        if occupancy_grid[gr, gc] == 1:
            gc, gr = self._find_nearest_free_cell(occupancy_grid, gc, gr)
            if gc is None:
                return None

        # Precompute static obstacle proximity cost if enabled
        proximity_cost = np.zeros_like(occupancy_grid, dtype=np.float32)
        if safety_inflation > 0:
            for r in range(rows):
                for c in range(cols):
                    if occupancy_grid[r, c] == 1:
                        # Inflate neighboring ring
                        for dr in range(-safety_inflation, safety_inflation + 1):
                            for dc in range(-safety_inflation, safety_inflation + 1):
                                nr, nc = r + dr, c + dc
                                if 0 <= nr < rows and 0 <= nc < cols and occupancy_grid[nr, nc] == 0:
                                    dist = math.hypot(dr, dc)
                                    if dist > 0:
                                        proximity_cost[nr, nc] += 3.0 / dist

        # Priority queue: entries are (f_score, h_score, (col, row))
        open_set: List[Tuple[float, float, Tuple[int, int]]] = []
        h_start = self.heuristic(sc, sr, gc, gr)
        heapq.heappush(open_set, (h_start, h_start, (sc, sr)))

        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {(sc, sr): 0.0}

        visited = set()

        while open_set:
            f, h, current = heapq.heappop(open_set)
            cc, cr = current

            if (cc, cr) == (gc, gr):
                # Reconstruct path
                path = [(gc, gr)]
                while (gc, gr) in came_from:
                    gc, gr = came_from[(gc, gr)]
                    path.append((gc, gr))
                path.reverse()
                return path

            if current in visited:
                continue
            visited.add(current)

            for dc, dr, move_cost in self.motions:
                nc, nr = cc + dc, cr + dr

                # Bounds check
                if nc < 0 or nc >= cols or nr < 0 or nr >= rows:
                    continue

                # Impassable obstacle
                if occupancy_grid[nr, nc] == 1:
                    continue

                # Prevent diagonal corner cutting through blocked adjacent orthogonal cells
                if dc != 0 and dr != 0:
                    if occupancy_grid[cr, nc] == 1 and occupancy_grid[nr, cc] == 1:
                        continue

                # Extra traversal costs
                added_penalty = proximity_cost[nr, nc]
                if cost_field is not None and cost_field.shape == occupancy_grid.shape:
                    added_penalty += float(cost_field[nr, nc])

                tentative_g = g_score[current] + move_cost * (1.0 + added_penalty)

                if tentative_g < g_score.get((nc, nr), float('inf')):
                    came_from[(nc, nr)] = current
                    g_score[(nc, nr)] = tentative_g
                    h_val = self.heuristic(nc, nr, gc, gr)
                    f_val = tentative_g + h_val
                    heapq.heappush(open_set, (f_val, h_val, (nc, nr)))

        # No path found
        return None

    def plan_continuous(
        self,
        occupancy_grid: np.ndarray,
        start_pixel: Tuple[float, float],
        goal_pixel: Tuple[float, float],
        cost_field: Optional[np.ndarray] = None,
        smooth: bool = True
    ) -> Optional[List[Tuple[float, float]]]:
        """
        High-level planner interface accepting continuous pixel coordinates.
        Returns continuous waypoint polyline in pixels.
        """
        sc = int(math.floor(start_pixel[0] / self.cell_size))
        sr = int(math.floor(start_pixel[1] / self.cell_size))
        gc = int(math.floor(goal_pixel[0] / self.cell_size))
        gr = int(math.floor(goal_pixel[1] / self.cell_size))

        grid_path = self.plan(occupancy_grid, (sc, sr), (gc, gr), cost_field)
        if not grid_path:
            return None

        # Convert to pixel centers
        pixel_path: List[Tuple[float, float]] = []
        for c, r in grid_path:
            px = c * self.cell_size + self.cell_size / 2.0
            py = r * self.cell_size + self.cell_size / 2.0
            pixel_path.append((px, py))

        # Anchor exact start and goal continuous positions
        pixel_path[0] = (start_pixel[0], start_pixel[1])
        pixel_path[-1] = (goal_pixel[0], goal_pixel[1])

        if smooth and len(pixel_path) > 2:
            pixel_path = self.smooth_path(pixel_path, occupancy_grid)

        return pixel_path

    def smooth_path(
        self,
        pixel_path: List[Tuple[float, float]],
        occupancy_grid: np.ndarray
    ) -> List[Tuple[float, float]]:
        """
        Line-of-Sight shortcutting to remove redundant zigzag nodes
        while strictly preserving obstacle clearance.
        """
        if len(pixel_path) <= 2:
            return pixel_path

        smoothed = [pixel_path[0]]
        current_idx = 0

        while current_idx < len(pixel_path) - 1:
            furthest = current_idx + 1
            for next_idx in range(len(pixel_path) - 1, current_idx, -1):
                if self._line_of_sight(pixel_path[current_idx], pixel_path[next_idx], occupancy_grid):
                    furthest = next_idx
                    break
            smoothed.append(pixel_path[furthest])
            current_idx = furthest

        return smoothed

    def _line_of_sight(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        occupancy_grid: np.ndarray,
        step_px: float = 8.0
    ) -> bool:
        """Raycast check between two pixel coordinates against occupancy grid."""
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if dist < 1e-4:
            return True

        steps = max(2, int(dist / step_px))
        rows, cols = occupancy_grid.shape

        for s in range(1, steps):
            alpha = s / float(steps)
            x = p1[0] + alpha * (p2[0] - p1[0])
            y = p1[1] + alpha * (p2[1] - p1[1])

            c = int(math.floor(x / self.cell_size))
            r = int(math.floor(y / self.cell_size))

            if c < 0 or c >= cols or r < 0 or r >= rows or occupancy_grid[r, c] == 1:
                return False

        return True

    def _find_nearest_free_cell(
        self,
        occupancy_grid: np.ndarray,
        c: int,
        r: int
    ) -> Tuple[Optional[int], Optional[int]]:
        """Breadth-first search for nearest free cell if query is inside wall."""
        rows, cols = occupancy_grid.shape
        queue = [(c, r)]
        visited = {(c, r)}

        while queue:
            qc, qr = queue.pop(0)
            if 0 <= qc < cols and 0 <= qr < rows:
                if occupancy_grid[qr, qc] == 0:
                    return qc, qr

            for dc, dr, _ in self.motions[:4]:  # Orthogonal search
                nc, nr = qc + dc, qr + dr
                if 0 <= nc < cols and 0 <= nr < rows and (nc, nr) not in visited:
                    visited.add((nc, nr))
                    queue.append((nc, nr))

        return None, None
