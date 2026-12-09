"""
Dataset Generator for Dynamic Obstacle Trajectory Prediction.
Simulates diverse kinematic trajectories (linear, harmonic, circular, unpredictable)
and formats them into supervised sliding-window training samples.
"""

import math
import random
import os
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd

from simulation.obstacles import DynamicObstacle, MovementPattern


class ObstacleDatasetGenerator:
    """
    Generates rich kinematic training datasets for supervised ML trajectory prediction.
    """

    def __init__(
        self,
        history_steps: int = 5,
        forecast_steps: int = 5,
        dt: float = 0.15,
        bounds: Tuple[float, float, float, float] = (30.0, 720.0, 30.0, 570.0)
    ):
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.dt = dt
        self.bounds = bounds

    def extract_features(self, history_slice: List[Tuple[float, float, float, float]]) -> np.ndarray:
        """
        Convert a sequence of M=(x, y, vx, vy) states into a rich feature vector.
        Includes positions, velocities, speed, heading cos/sin, and acceleration.
        """
        features = []
        for x, y, vx, vy in history_slice:
            features.extend([x, y, vx, vy])

        # Current state is the latest element
        curr_x, curr_y, curr_vx, curr_vy = history_slice[-1]
        speed = math.hypot(curr_vx, curr_vy)
        heading = math.atan2(curr_vy, curr_vx)

        # Acceleration estimate from last 2 steps
        prev_x, prev_y, prev_vx, prev_vy = history_slice[-2]
        ax = (curr_vx - prev_vx) / max(1e-4, self.dt)
        ay = (curr_vy - prev_vy) / max(1e-4, self.dt)

        features.extend([
            speed,
            math.cos(heading),
            math.sin(heading),
            ax,
            ay
        ])
        return np.array(features, dtype=np.float32)

    def generate_trajectory_samples(
        self,
        num_episodes: int = 250,
        steps_per_episode: int = 150
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run kinematic simulations across all movement patterns and assemble (X, y) arrays.

        Returns:
            X: (N, num_features) matrix of historical features.
            y: (N, forecast_steps * 2) matrix of future (x, y) coordinates.
        """
        patterns = [
            MovementPattern.LINEAR_BOUNCE,
            MovementPattern.HARMONIC,
            MovementPattern.CIRCULAR,
            MovementPattern.UNPREDICTABLE
        ]

        X_samples = []
        y_samples = []

        total_window = self.history_steps + self.forecast_steps

        for ep in range(num_episodes):
            pat = random.choice(patterns)
            ox = random.uniform(self.bounds[0] + 50, self.bounds[1] - 50)
            oy = random.uniform(self.bounds[2] + 50, self.bounds[3] - 50)
            speed = random.uniform(40.0, 95.0)
            angle = random.uniform(0, 2 * math.pi)
            vx = speed * math.cos(angle)
            vy = speed * math.sin(angle)

            params = {}
            if pat == MovementPattern.HARMONIC:
                params = {
                    "origin_x": ox,
                    "origin_y": oy,
                    "amplitude": random.uniform(70.0, 160.0),
                    "frequency": random.uniform(0.2, 0.5),
                    "axis": random.choice(["x", "y"]),
                    "phase": random.uniform(0, 2 * math.pi)
                }
            elif pat == MovementPattern.CIRCULAR:
                params = {
                    "center_x": ox,
                    "center_y": oy,
                    "radius": random.uniform(50.0, 100.0),
                    "angular_speed": random.uniform(0.7, 1.4),
                    "angle": random.uniform(0, 2 * math.pi)
                }

            obs = DynamicObstacle(
                obstacle_id=ep,
                initial_pos=(ox, oy),
                initial_vel=(vx, vy),
                radius=15.0,
                pattern=pat,
                bounds=self.bounds,
                history_len=steps_per_episode + 10,
                pattern_params=params
            )

            # Roll out trajectory
            recorded_states: List[Tuple[float, float, float, float]] = []
            for _ in range(steps_per_episode):
                obs.update(self.dt)
                recorded_states.append((obs.x, obs.y, obs.vx, obs.vy))

            # Slide window across recorded states
            for start_i in range(len(recorded_states) - total_window):
                hist_slice = recorded_states[start_i : start_i + self.history_steps]
                future_slice = recorded_states[start_i + self.history_steps : start_i + total_window]

                feat = self.extract_features(hist_slice)
                target = []
                for fx, fy, _, _ in future_slice:
                    target.extend([fx, fy])

                X_samples.append(feat)
                y_samples.append(target)

        X = np.array(X_samples, dtype=np.float32)
        y = np.array(y_samples, dtype=np.float32)

        return X, y

    def save_dataset(self, filepath: str, X: np.ndarray, y: np.ndarray):
        """Save formatted dataset to disk as CSV."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

        feature_cols = []
        for i in range(self.history_steps):
            feature_cols.extend([f"x_t-{self.history_steps-1-i}", f"y_t-{self.history_steps-1-i}",
                                 f"vx_t-{self.history_steps-1-i}", f"vy_t-{self.history_steps-1-i}"])
        feature_cols.extend(["speed", "cos_heading", "sin_heading", "ax", "ay"])

        target_cols = []
        for k in range(1, self.forecast_steps + 1):
            target_cols.extend([f"x_t+{k}", f"y_t+{k}"])

        df = pd.DataFrame(np.hstack([X, y]), columns=feature_cols + target_cols)
        df.to_csv(filepath, index=False)
        print(f"Dataset saved to {filepath}: {df.shape[0]} samples, {df.shape[1]} columns.")
