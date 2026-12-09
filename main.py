"""
AdaptNav: Machine Learning-Based Adaptive Robot Navigation in Dynamic Environments
Main Application Entry Point.

Supports:
- High-DPI Crisp Rendering on Windows / Linux / macOS
- True Fullscreen Mode (F11, button toggle, or --fullscreen flag)
- Fully Resizable & Responsive Layout (pygame.RESIZABLE)
- Interactive 2D Pygame Simulation & Dashboard
- Head-to-Head Benchmark Suite Execution (--benchmark)
- Supervised ML Model Training Pipeline (--train)
"""

import sys
import os
import argparse
import time
import warnings

# Suppress harmless third-party setuptools/pygame deprecation notice
warnings.filterwarnings("ignore", category=UserWarning, module="pygame")

# =========================================================================
# HIGH-DPI INITIALIZATION (CRITICAL FOR WINDOWS CRISP RESOLUTION)
# Prevents Windows DWM from bitmap-stretching the window on 1080p/2K/4K scaling
# =========================================================================
if sys.platform == "win32":
    try:
        import ctypes
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

import pygame

# Ensure current workspace root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from simulation.environment import GridEnvironment
from simulation.robot import NavigationState
from algorithms.astar import AStarPlanner
from algorithms.prediction import TrajectoryPredictorBridge
from algorithms.adaptive_navigation import AdaptiveNavigationPlanner, NavigationMode
from machine_learning.predictor import TrajectoryPredictor, ModelType
from machine_learning.train_model import train_and_save_models
from interface.dashboard import DashboardView
from evaluation.comparison import BenchmarkRunner


def run_training_pipeline():
    """Run supervised training for Random Forest, Ridge, and PyTorch LSTM."""
    models_dir = os.path.join(BASE_DIR, "models")
    print(f"Initiating training pipeline. Models will be stored in: {models_dir}", flush=True)
    train_and_save_models(models_dir=models_dir, num_episodes=150, steps_per_episode=120)


def run_benchmark_suite():
    """Execute head-to-head academic benchmark and generate comparative plots."""
    models_dir = os.path.join(BASE_DIR, "models")
    results_dir = os.path.join(BASE_DIR, "results")

    # Verify models exist, train if missing
    if not os.path.exists(os.path.join(models_dir, "random_forest.joblib")):
        print("Pretrained models not detected. Generating training dataset first...", flush=True)
        run_training_pipeline()

    runner = BenchmarkRunner(models_dir=models_dir, results_dir=results_dir)
    df, report_md = runner.run_full_benchmark(scenarios=[1, 2, 3, 4])
    print("\nBenchmark Execution Completed Successfully.", flush=True)
    return df


def run_interactive_simulation(
    initial_scenario: int = 2,
    initial_mode: str = "adaptnav",
    start_fullscreen: bool = False
):
    """Launch the full Pygame visual simulation with Fullscreen & High-DPI support."""
    pygame.init()
    pygame.display.set_caption("AdaptNav: Machine Learning-Based Adaptive Robot Navigation")

    models_dir = os.path.join(BASE_DIR, "models")
    results_dir = os.path.join(BASE_DIR, "results")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # Auto-train baseline if models directory is completely empty
    rf_weight_path = os.path.join(models_dir, "random_forest.joblib")
    if not os.path.exists(rf_weight_path):
        print("Notice: No saved ML weights found. Training baseline models now...", flush=True)
        train_and_save_models(models_dir=models_dir, num_episodes=100, steps_per_episode=100)

    # Display configuration
    display_info = pygame.display.Info()
    native_w, native_h = display_info.current_w, display_info.current_h

    # Initial window size: comfortable default (or native screen size if fullscreen)
    windowed_w, windowed_h = min(1366, int(native_w * 0.85)), min(768, int(native_h * 0.85))
    is_fullscreen = bool(start_fullscreen)

    if is_fullscreen:
        cur_w, cur_h = native_w, native_h
        screen = pygame.display.set_mode((cur_w, cur_h), pygame.FULLSCREEN)
    else:
        cur_w, cur_h = windowed_w, windowed_h
        screen = pygame.display.set_mode((cur_w, cur_h), pygame.RESIZABLE)

    clock = pygame.time.Clock()

    # Core simulation components
    env = GridEnvironment(cols=30, rows=24, cell_size=25)
    env.load_scenario(initial_scenario)

    astar = AStarPlanner(cell_size=env.cell_size)
    predictor = TrajectoryPredictor(models_dir=models_dir)
    bridge = TrajectoryPredictorBridge(predictor)

    nav_mode = NavigationMode.ADAPTNAV if initial_mode.lower() == "adaptnav" else NavigationMode.TRADITIONAL_ASTAR
    planner = AdaptiveNavigationPlanner(planner=astar, predictor_bridge=bridge, mode=nav_mode)
    planner.plan_initial_path(env)

    # Callbacks
    def on_train_clicked():
        print("\n[UI Event] Training ML models in background...", flush=True)
        import threading
        def worker():
            train_and_save_models(models_dir=models_dir, num_episodes=120, steps_per_episode=100)
            predictor.load_models()
            print("[UI Event] ML Models successfully reloaded into active simulation.", flush=True)
        threading.Thread(target=worker, daemon=True).start()

    def on_benchmark_clicked():
        import threading
        # Immediately open the in-UI benchmark view
        dashboard.show_benchmark_view()
        dashboard.set_benchmark_progress(0.02, "Initializing Academic Benchmark Suite...")

        def worker():
            try:
                runner = BenchmarkRunner(models_dir=models_dir, results_dir=results_dir)
                def progress_cb(pct, msg):
                    dashboard.set_benchmark_progress(pct, msg)
                runner.run_full_benchmark(scenarios=[1, 2, 3, 4], progress_callback=progress_cb)
                dashboard.set_benchmark_progress(1.0, "Benchmark Complete! All tables and charts updated.")
                dashboard.reload_benchmark_data()
            except Exception as e:
                print(f"Benchmark error: {e}", flush=True)
                dashboard.set_benchmark_progress(1.0, f"Error: {e}")

        threading.Thread(target=worker, daemon=True).start()

    def toggle_fullscreen():
        nonlocal is_fullscreen, screen, windowed_w, windowed_h
        is_fullscreen = not is_fullscreen
        if is_fullscreen:
            info = pygame.display.Info()
            scr_w, scr_h = info.current_w, info.current_h
            screen = pygame.display.set_mode((scr_w, scr_h), pygame.FULLSCREEN)
            dashboard.set_fullscreen_state(True)
            dashboard.resize(scr_w, scr_h)
            print(f"[Display] Switched to Fullscreen: {scr_w}x{scr_h} (Native Resolution)", flush=True)
        else:
            screen = pygame.display.set_mode((windowed_w, windowed_h), pygame.RESIZABLE)
            dashboard.set_fullscreen_state(False)
            dashboard.resize(windowed_w, windowed_h)
            print(f"[Display] Switched to Windowed: {windowed_w}x{windowed_h}", flush=True)

    dashboard = DashboardView(
        env=env,
        planner=planner,
        window_size=(cur_w, cur_h),
        on_train_request=on_train_clicked,
        on_benchmark_request=on_benchmark_clicked,
        on_toggle_fullscreen=toggle_fullscreen
    )
    dashboard.set_fullscreen_state(is_fullscreen)

    running = True
    anim_time = 0.0

    print("\n" + "=" * 65, flush=True)
    print("AdaptNav Interactive Simulation Initialized.", flush=True)
    print(f"Screen Resolution: {cur_w}x{cur_h} | High-DPI Aware: Yes", flush=True)
    print("Controls:", flush=True)
    print("  F11 or [Fullscreen] : Toggle Fullscreen / Windowed mode", flush=True)
    print("  SPACE               : Start / Pause simulation", flush=True)
    print("  R                   : Reset scenario", flush=True)
    print("  1, 2, 3, 4          : Switch Scenarios (1: Static, 2: Single, 3: Multi, 4: Complex)", flush=True)
    print("  M                   : Toggle Navigation Mode (AdaptNav vs Traditional A*)", flush=True)
    print("  T                   : Trigger ML Model Training", flush=True)
    print("  B                   : Run Academic Benchmark Suite", flush=True)
    print("  ESC                 : Exit Fullscreen (or Quit)", flush=True)
    print("=" * 65, flush=True)

    while running:
        dt = clock.tick(60) / 1000.0
        # Prevent huge dt jump on window dragging/resizing
        dt = min(0.06, dt)
        anim_time += dt

        # Event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.VIDEORESIZE:
                # Handle window resizing and maximize events
                if not is_fullscreen:
                    windowed_w, windowed_h = event.w, event.h
                    screen = pygame.display.set_mode((windowed_w, windowed_h), pygame.RESIZABLE)
                    dashboard.resize(windowed_w, windowed_h)

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if dashboard.active_view == "BENCHMARK":
                        dashboard.show_simulation_view()
                    elif is_fullscreen:
                        toggle_fullscreen()
                    else:
                        running = False
                elif event.key in (pygame.K_F11, pygame.K_f):
                    toggle_fullscreen()
                elif event.key == pygame.K_b:
                    dashboard.toggle_benchmark_view()
                elif event.key == pygame.K_SPACE:
                    dashboard._toggle_pause()
                elif event.key == pygame.K_r:
                    dashboard._reset_sim()
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    dashboard._select_scenario(event.key - pygame.K_0)
                elif event.key == pygame.K_m:
                    new_mode = (
                        NavigationMode.TRADITIONAL_ASTAR
                        if planner.mode == NavigationMode.ADAPTNAV
                        else NavigationMode.ADAPTNAV
                    )
                    planner.set_mode(new_mode)
                elif event.key == pygame.K_t:
                    on_train_clicked()

            # UI widgets event dispatch
            dashboard.handle_event(event)

        # Simulation update step (when unpaused)
        if not env.is_paused:
            planner.evaluate_and_adapt(env, current_time=env.simulation_time)
            env.update(dt)

        # Render complete high-resolution dashboard
        dashboard.draw(screen, anim_time)
        pygame.display.flip()

    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="AdaptNav: Machine Learning-Based Adaptive Robot Navigation")
    parser.add_argument("--train", action="store_true", help="Run supervised ML training pipeline")
    parser.add_argument("--benchmark", action="store_true", help="Run automated head-to-head benchmark suite")
    parser.add_argument("--scenario", type=int, default=2, choices=[1, 2, 3, 4], help="Initial scenario ID (1 to 4)")
    parser.add_argument("--mode", type=str, default="adaptnav", choices=["adaptnav", "traditional"], help="Navigation mode")
    parser.add_argument("--fullscreen", action="store_true", help="Launch directly in full screen mode")
    parser.add_argument("--headless", action="store_true", help="Run without graphical display")

    args = parser.parse_args()

    if args.train:
        run_training_pipeline()
    elif args.benchmark:
        run_benchmark_suite()
    elif args.headless:
        print("Running headless benchmark check...", flush=True)
        run_benchmark_suite()
    else:
        run_interactive_simulation(
            initial_scenario=args.scenario,
            initial_mode=args.mode,
            start_fullscreen=args.fullscreen
        )


if __name__ == "__main__":
    main()
