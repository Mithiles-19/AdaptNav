"""
Comprehensive Unit and Integration Test Suite for AdaptNav.
Tests Environment, Kinematics, Collision, A*, ML Predictors, and Adaptive Replanning.
"""

import unittest
import numpy as np
import math

from simulation.environment import GridEnvironment
from simulation.obstacles import DynamicObstacle, StaticObstacle, MovementPattern
from simulation.robot import MobileRobot, NavigationState
from simulation.collision import CollisionDetector
from algorithms.astar import AStarPlanner
from algorithms.prediction import TrajectoryPredictorBridge
from algorithms.adaptive_navigation import AdaptiveNavigationPlanner, NavigationMode
from machine_learning.dataset_generator import ObstacleDatasetGenerator
from machine_learning.predictor import TrajectoryPredictor, ModelType
from machine_learning.lstm_model import LSTMPredictorWrapper


class TestAdaptNav(unittest.TestCase):
    """Integration test suite verifying core system modules."""

    def test_grid_environment_and_scenarios(self):
        """Verify grid rasterization and scenario configurations."""
        env = GridEnvironment(cols=30, rows=24, cell_size=25)

        for s in range(1, 5):
            env.load_scenario(s)
            self.assertEqual(env.current_scenario_id, s)
            self.assertTrue(len(env.static_obstacles) > 0)
            if s > 1:
                self.assertTrue(len(env.dynamic_obstacles) > 0)
            # Start and goal should not be inside walls
            sc, sr = env.pixel_to_cell(*env.start_pos)
            gc, gr = env.pixel_to_cell(*env.goal_pos)
            self.assertEqual(env.occupancy_grid[sr, sc], 0)
            self.assertEqual(env.occupancy_grid[gr, gc], 0)

    def test_dynamic_obstacle_kinematics(self):
        """Verify kinematic movement patterns and boundary containment."""
        bounds = (20.0, 300.0, 20.0, 300.0)
        obs = DynamicObstacle(
            obstacle_id=1,
            initial_pos=(100.0, 100.0),
            initial_vel=(50.0, 50.0),
            radius=15.0,
            pattern=MovementPattern.LINEAR_BOUNCE,
            bounds=bounds
        )

        for _ in range(50):
            obs.update(0.05)
            self.assertTrue(bounds[0] <= obs.x <= bounds[1])
            self.assertTrue(bounds[2] <= obs.y <= bounds[3])

        self.assertTrue(len(obs.history) > 10)
        telemetry = obs.get_telemetry()
        self.assertIn("speed", telemetry)
        self.assertIn("heading_deg", telemetry)

    def test_collision_detection(self):
        """Verify geometric collision checks and TTC calculations."""
        # Circle vs Circle
        self.assertTrue(CollisionDetector.circle_circle_collision((0, 0), 10, (15, 0), 10))
        self.assertFalse(CollisionDetector.circle_circle_collision((0, 0), 10, (30, 0), 10))

        # Circle vs Rect
        self.assertTrue(CollisionDetector.circle_aabb_collision((50, 50), 10, 45, 45, 20, 20))
        self.assertFalse(CollisionDetector.circle_aabb_collision((10, 10), 5, 40, 40, 20, 20))

        # Time-to-Collision: distance 50, relative speed 20 -> time = 2.5s
        ttc, min_dist = CollisionDetector.calculate_ttc(
            robot_pos=(0, 0), robot_vel=(10, 0), robot_radius=5,
            obs_pos=(50, 0), obs_vel=(-10, 0), obs_radius=5
        )
        self.assertIsNotNone(ttc)
        self.assertAlmostEqual(ttc, 2.5, places=1)
        self.assertAlmostEqual(min_dist, 0.0, places=1)

    def test_astar_planner(self):
        """Verify A* path calculation and smoothing."""
        grid = np.zeros((20, 20), dtype=np.int8)
        # Vertical wall from row 0 to 14 at col 10
        grid[:15, 10] = 1

        planner = AStarPlanner(cell_size=25)
        path = planner.plan(grid, (2, 2), (18, 2))
        self.assertIsNotNone(path)
        self.assertTrue(len(path) > 5)

        # Ensure no path node intersects the wall
        for c, r in path:
            self.assertEqual(grid[r, c], 0)

        # Verify continuous interface
        cont_path = planner.plan_continuous(grid, (50.0, 50.0), (450.0, 50.0))
        self.assertIsNotNone(cont_path)
        self.assertTrue(len(cont_path) >= 2)

    def test_dataset_generator_and_models(self):
        """Verify feature extraction and supervised ML predictions."""
        gen = ObstacleDatasetGenerator(history_steps=5, forecast_steps=5, dt=0.15)
        X, y = gen.generate_trajectory_samples(num_episodes=5, steps_per_episode=30)

        self.assertEqual(X.shape[1], 25)  # 5*4 + 5 features
        self.assertEqual(y.shape[1], 10)  # 5 steps * 2 (x, y)

        # Test PyTorch LSTM forward pass
        lstm = LSTMPredictorWrapper(history_steps=5, forecast_steps=5)
        dummy_seq = [(100.0 + i*5, 100.0 + i*5, 30.0, 30.0) for i in range(5)]
        preds = lstm.predict(dummy_seq)
        self.assertEqual(len(preds), 5)
        for px, py in preds:
            self.assertIsInstance(px, float)
            self.assertIsInstance(py, float)

    def test_adaptive_navigation_planner(self):
        """Verify adaptive decision state and dynamic cost field."""
        env = GridEnvironment()
        env.load_scenario(2)
        astar = AStarPlanner(cell_size=env.cell_size)
        predictor = TrajectoryPredictor()
        bridge = TrajectoryPredictorBridge(predictor)
        planner = AdaptiveNavigationPlanner(planner=astar, predictor_bridge=bridge, mode=NavigationMode.ADAPTNAV)

        success = planner.plan_initial_path(env)
        self.assertTrue(success)
        self.assertTrue(len(env.robot.planned_path) > 1)

        # Evaluate risk
        state = planner.evaluate_and_adapt(env, current_time=0.0)
        self.assertIn(state, [NavigationState.SAFE, NavigationState.WARNING, NavigationState.DANGER])


if __name__ == "__main__":
    unittest.main()
