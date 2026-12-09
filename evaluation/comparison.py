"""
Benchmark Engine for Head-to-Head Evaluation.
Executes automated comparative trials between Traditional A* and AdaptNav
across all 4 academic test scenarios and compiles verified quantitative metrics.
"""

import os
import time
from typing import List, Dict, Any, Tuple, Optional, Callable
import pandas as pd
import numpy as np

from simulation.environment import GridEnvironment
from simulation.robot import NavigationState
from algorithms.astar import AStarPlanner
from algorithms.prediction import TrajectoryPredictorBridge
from algorithms.adaptive_navigation import AdaptiveNavigationPlanner, NavigationMode
from machine_learning.predictor import TrajectoryPredictor, ModelType
from .metrics import NavigationRunMetrics
from .graphs import BenchmarkVisualizer


SCENARIO_NAMES = {
    1: "Scenario 1: Static Environment",
    2: "Scenario 2: Single Crossing Obstacle",
    3: "Scenario 3: Multiple Moving Obstacles",
    4: "Scenario 4: Complex Dynamic Drift"
}


class BenchmarkRunner:
    """Orchestrates headless simulation trials and head-to-head comparison."""

    def __init__(self, models_dir: str = "models", results_dir: str = "results"):
        self.models_dir = models_dir
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

        self.predictor = TrajectoryPredictor(models_dir=models_dir)
        self.visualizer = BenchmarkVisualizer(results_dir=results_dir)

    def run_trial(
        self,
        scenario_id: int,
        mode: NavigationMode,
        max_duration: float = 35.0,
        dt: float = 0.04
    ) -> NavigationRunMetrics:
        """
        Execute a single deterministic headless navigation simulation.
        Does not fabricate data; all metrics accumulate from physical integration.
        """
        env = GridEnvironment()
        env.load_scenario(scenario_id)
        env.is_paused = False

        astar = AStarPlanner(cell_size=env.cell_size)
        bridge = TrajectoryPredictorBridge(self.predictor)
        planner = AdaptiveNavigationPlanner(planner=astar, predictor_bridge=bridge, mode=mode)

        # Compute initial path
        planner.plan_initial_path(env)

        cur_time = 0.0
        steps = int(max_duration / dt)
        eval_interval = 0.10  # Evaluate risk & ML prediction at 10 Hz
        last_eval_time = -1.0

        # Trajectory recorder
        recorded_trajectory = [(env.robot.x, env.robot.y)]

        for _ in range(steps):
            if env.robot.state == NavigationState.REACHED_GOAL:
                break

            # 1. Adapt and evaluate path risk at perception rate
            if (cur_time - last_eval_time) >= eval_interval or last_eval_time < 0:
                planner.evaluate_and_adapt(env, current_time=cur_time)
                last_eval_time = cur_time

            # 2. Step physics and collision checks
            env.update(dt)
            cur_time += dt

            # Record trajectory periodically
            sq_dist = (env.robot.x - recorded_trajectory[-1][0]) ** 2 + (env.robot.y - recorded_trajectory[-1][1]) ** 2
            if sq_dist > 16.0:
                recorded_trajectory.append((env.robot.x, env.robot.y))

        err_metrics = bridge.get_metrics()
        approach_label = "AdaptNav" if mode == NavigationMode.ADAPTNAV else "Traditional A*"
        model_label = self.predictor.active_model_type.value if mode == NavigationMode.ADAPTNAV else "None"

        metrics = NavigationRunMetrics(
            scenario_id=scenario_id,
            scenario_name=SCENARIO_NAMES.get(scenario_id, f"Scenario {scenario_id}"),
            approach=approach_label,
            model_type=model_label,
            path_length=env.robot.distance_traveled,
            navigation_time=env.robot.navigation_time,
            collision_count=env.robot.collision_count,
            replan_count=env.robot.replan_count,
            min_clearance=env.robot.min_obstacle_distance if env.robot.min_obstacle_distance != float('inf') else 999.0,
            prediction_mae=err_metrics["cumulative_mae"] if mode == NavigationMode.ADAPTNAV else 0.0,
            prediction_rmse=err_metrics["cumulative_rmse"] if mode == NavigationMode.ADAPTNAV else 0.0,
            reached_goal=(env.robot.state == NavigationState.REACHED_GOAL),
            trajectory=recorded_trajectory
        )
        return metrics

    def run_full_benchmark(
        self,
        scenarios: List[int] = [1, 2, 3, 4],
        progress_callback: Optional[Any] = None
    ) -> Tuple[pd.DataFrame, str]:
        """
        Execute head-to-head comparison across all scenarios.
        Outputs summary DataFrame and saves publication graphs to results/.
        Optional progress_callback(fraction, status_str) for in-UI live updates.
        """
        print("\n" + "=" * 65, flush=True)
        print("AdaptNav: Executing Head-to-Head Academic Benchmark Suite...", flush=True)
        print("Comparing: Approach A (Traditional A*) vs Approach B (AdaptNav)", flush=True)
        print("=" * 65, flush=True)

        all_runs: List[NavigationRunMetrics] = []
        total_trials = len(scenarios) * 2
        completed_trials = 0

        for sid in scenarios:
            scen_name = SCENARIO_NAMES.get(sid, f"Scenario {sid}")
            print(f"\nEvaluating {scen_name}...", flush=True)

            # 1. Run Traditional A* (Reactive)
            if progress_callback:
                progress_callback(completed_trials / total_trials, f"Running {scen_name} — Traditional A* (Reactive)...")
            print("  -> Running Approach A: Traditional A* (Reactive)...", flush=True)
            res_trad = self.run_trial(scenario_id=sid, mode=NavigationMode.TRADITIONAL_ASTAR)
            all_runs.append(res_trad)
            completed_trials += 1
            print(f"     Time: {res_trad.navigation_time:.1f}s | Path: {res_trad.path_length:.1f}px | Collisions: {res_trad.collision_count} | Replans: {res_trad.replan_count}", flush=True)

            # 2. Run AdaptNav (Predictive)
            if progress_callback:
                progress_callback(completed_trials / total_trials, f"Running {scen_name} — AdaptNav (ML Predictive)...")
            print("  -> Running Approach B: AdaptNav (ML Predictive)...", flush=True)
            res_adapt = self.run_trial(scenario_id=sid, mode=NavigationMode.ADAPTNAV)
            all_runs.append(res_adapt)
            completed_trials += 1
            print(f"     Time: {res_adapt.navigation_time:.1f}s | Path: {res_adapt.path_length:.1f}px | Collisions: {res_adapt.collision_count} | Replans: {res_adapt.replan_count}", flush=True)

        if progress_callback:
            progress_callback(0.92, "Synthesizing benchmark graphs & analytical report...")

        # Assemble DataFrame
        df = pd.DataFrame([r.to_dict() for r in all_runs])
        csv_path = os.path.join(self.results_dir, "benchmark_results.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nRaw benchmark metrics saved to: {csv_path}", flush=True)

        # Generate comparative charts and markdown report
        self.visualizer.generate_all_plots(all_runs, df)
        report_md = self.visualizer.generate_markdown_report(all_runs, df)

        if progress_callback:
            progress_callback(1.0, "Benchmark Complete! All charts and metrics updated.")

        print("=" * 65, flush=True)
        print("Benchmark Complete! Visualizations and Report Generated in:", os.path.abspath(self.results_dir), flush=True)
        print("=" * 65, flush=True)
        return df, report_md
