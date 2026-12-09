"""
Interactive Dashboard Layout and Control Panel for AdaptNav.
Constructs the responsive UI layout, telemetry cards, buttons, sliders, scenario selector,
real-time prediction sparkline graph, and in-UI Benchmark Analytics integration.
"""

import math
from typing import Tuple, Dict, Any, Optional, Callable
import pygame
import numpy as np

from simulation.environment import GridEnvironment
from simulation.robot import NavigationState
from algorithms.adaptive_navigation import AdaptiveNavigationPlanner, NavigationMode
from machine_learning.predictor import ModelType
from .controls import UIButton, UISlider, UIBadge
from .visualization import SimulationRenderer
from .benchmark_view import BenchmarkView


class DashboardView:
    """Complete dashboard orchestrator combining the simulation viewport with in-UI benchmark analytics."""

    def __init__(
        self,
        env: GridEnvironment,
        planner: AdaptiveNavigationPlanner,
        window_size: Tuple[int, int] = (1240, 720),
        on_train_request: Optional[Callable[[], None]] = None,
        on_benchmark_request: Optional[Callable[[], None]] = None,
        on_toggle_fullscreen: Optional[Callable[[], None]] = None,
        results_dir: str = "results"
    ):
        self.env = env
        self.planner = planner
        self.window_w, self.window_h = window_size
        self.on_train_request = on_train_request
        self.on_benchmark_request = on_benchmark_request
        self.on_toggle_fullscreen = on_toggle_fullscreen
        self.is_fullscreen = False

        # Active primary view: "SIMULATION" or "BENCHMARK"
        self.active_view = "SIMULATION"

        self.renderer = SimulationRenderer(cell_size=env.cell_size)
        self.benchmark_view = BenchmarkView(
            results_dir=results_dir,
            on_close=self.show_simulation_view,
            on_rerun_benchmark=self._handle_benchmark_click
        )

        # Fonts (initialized in setup_fonts)
        self.font_title = None
        self.font_sub = None
        self.font_bold = None
        self.font_regular = None
        self.font_small = None

        # UI Controls
        self.buttons: Dict[str, UIButton] = {}
        self.sliders: Dict[str, UISlider] = {}

        # Initialize widgets and layout
        self.resize(self.window_w, self.window_h)

    def show_benchmark_view(self):
        """Switch primary viewport to Benchmark Analytics view."""
        self.active_view = "BENCHMARK"
        self.benchmark_view.reload_data()

    def show_simulation_view(self):
        """Switch primary viewport to Live Simulation view."""
        self.active_view = "SIMULATION"

    def toggle_benchmark_view(self):
        """Toggle between Live Simulation and Benchmark Analytics views."""
        if self.active_view == "SIMULATION":
            self.show_benchmark_view()
        else:
            self.show_simulation_view()

    def set_benchmark_progress(self, pct: float, msg: str):
        """Pass live benchmark execution progress into in-UI benchmark view."""
        self.benchmark_view.set_progress(pct, msg)

    def reload_benchmark_data(self):
        """Reload updated benchmark tables and charts from disk."""
        self.benchmark_view.reload_data()

    def set_fullscreen_state(self, is_fullscreen: bool):
        """Update internal fullscreen tracking flag and button label."""
        self.is_fullscreen = is_fullscreen
        if "fullscreen" in self.buttons:
            self.buttons["fullscreen"].text = "Windowed" if is_fullscreen else "Fullscreen"
            self.buttons["fullscreen"].is_active = is_fullscreen

    def setup_fonts(self):
        """Initialize system fonts scaled proportionally to UI display height."""
        pygame.font.init()
        scale = getattr(self, "ui_scale", 1.0)
        title_sz = max(16, int(19 * scale))
        bold_sz = max(11, int(13 * scale))
        reg_sz = max(10, int(12 * scale))
        sub_sz = max(11, int(12 * scale))
        small_sz = max(9, int(11 * scale))

        self.font_title = pygame.font.SysFont("Segoe UI, Arial, sans-serif", title_sz, bold=True)
        self.font_sub = pygame.font.SysFont("Segoe UI, Arial, sans-serif", sub_sz)
        self.font_bold = pygame.font.SysFont("Segoe UI, Arial, sans-serif", bold_sz, bold=True)
        self.font_regular = pygame.font.SysFont("Segoe UI, Arial, sans-serif", reg_sz)
        self.font_small = pygame.font.SysFont("Segoe UI, Arial, sans-serif", small_sz)

    def get_fonts_dict(self) -> Dict[str, pygame.font.Font]:
        """Dictionary of current fonts for sub-views."""
        if self.font_title is None:
            self.setup_fonts()
        return {
            "title": self.font_title,
            "sub": self.font_sub,
            "bold": self.font_bold,
            "regular": self.font_regular,
            "small": self.font_small
        }

    def resize(self, new_w: int, new_h: int):
        """
        Dynamically recalculate layout geometries on window resize or fullscreen toggle.
        Adapts simulation aspect ratio and scales sidebar controls.
        """
        self.window_w = max(1000, new_w)
        self.window_h = max(640, new_h)

        # Scale factor relative to baseline 720p
        self.ui_scale = max(0.9, min(1.5, self.window_h / 720.0))
        self.setup_fonts()

        # Responsive sidebar width
        self.side_w = max(420, min(560, int(self.window_w * 0.35)))
        self.side_x = self.window_w - self.side_w - 15

        # Responsive simulation canvas: leave top 38px for view tabs and bottom 40px for status bar
        top_offset = int(42 * self.ui_scale)
        avail_sim_w = self.side_x - 30
        avail_sim_h = self.window_h - top_offset - 45

        fit_scale = min(avail_sim_w / float(self.env.width_px), avail_sim_h / float(self.env.height_px))
        fit_scale = max(0.5, fit_scale)

        sim_w = int(self.env.width_px * fit_scale)
        sim_h = int(self.env.height_px * fit_scale)

        # Center simulation within available left area
        sim_x = 15 + max(0, (avail_sim_w - sim_w) // 2)
        sim_y = top_offset + max(0, (avail_sim_h - sim_h) // 2)

        self.sim_rect = pygame.Rect(sim_x, sim_y, sim_w, sim_h)
        self.sim_scale = fit_scale

        # Benchmark view rect occupies the primary content space
        bench_rect = (15, top_offset, avail_sim_w, avail_sim_h + 30)
        self.benchmark_view.resize(bench_rect, self.ui_scale)

        # Recompute widgets
        self._setup_or_update_widgets()

    def _setup_or_update_widgets(self):
        """Position buttons, sliders, and controls dynamically."""
        sx = self.side_x
        sw = self.side_w
        us = self.ui_scale

        # Top Header View Switcher Tabs (above simulation canvas)
        top_tab_w = max(130, int(160 * us))
        top_tab_h = max(24, int(28 * us))
        r_tab_sim = (15, 8, top_tab_w, top_tab_h)
        r_tab_bench = (15 + top_tab_w + 8, 8, top_tab_w, top_tab_h)

        if "view_sim" not in self.buttons:
            self.buttons["view_sim"] = UIButton(
                r_tab_sim, "🔴 Live Simulation",
                callback=self.show_simulation_view,
                active_color=(30, 110, 210)
            )
            self.buttons["view_bench"] = UIButton(
                r_tab_bench, "📊 Benchmark Analytics",
                callback=self.show_benchmark_view,
                active_color=(120, 50, 180)
            )
        else:
            self.buttons["view_sim"].set_rect(r_tab_sim)
            self.buttons["view_bench"].set_rect(r_tab_bench)

        # Row 1: Primary Actions (Start, Reset, Replan, Fullscreen)
        btn_y = int(96 * us)
        btn_h = int(32 * us)
        btn_w = (sw - 24) // 4

        r_start = (sx, btn_y, btn_w, btn_h)
        r_reset = (sx + btn_w + 8, btn_y, btn_w, btn_h)
        r_replan = (sx + 2 * (btn_w + 8), btn_y, btn_w, btn_h)
        r_full = (sx + 3 * (btn_w + 8), btn_y, btn_w, btn_h)

        if "start_pause" not in self.buttons:
            self.buttons["start_pause"] = UIButton(r_start, "Start", callback=self._toggle_pause, active_color=(25, 140, 70))
            self.buttons["reset"] = UIButton(r_reset, "Reset", callback=self._reset_sim)
            self.buttons["replan"] = UIButton(r_replan, "Replan", callback=self._manual_replan)
            self.buttons["fullscreen"] = UIButton(
                r_full, "Fullscreen", callback=self._handle_fullscreen_click,
                bg_color=(50, 40, 75), active_color=(120, 50, 180)
            )
        else:
            self.buttons["start_pause"].set_rect(r_start)
            self.buttons["reset"].set_rect(r_reset)
            self.buttons["replan"].set_rect(r_replan)
            self.buttons["fullscreen"].set_rect(r_full)

        # Row 2: Scenario Selection (S1 - S4, Rnd)
        scen_y = btn_y + btn_h + int(10 * us)
        scen_h = int(26 * us)
        scen_w = (sw - 24) // 5

        for i in range(1, 5):
            r_sc = (sx + (i - 1) * (scen_w + 6), scen_y, scen_w, scen_h)
            if f"scen_{i}" not in self.buttons:
                self.buttons[f"scen_{i}"] = UIButton(r_sc, f"S{i}", callback=lambda sid=i: self._select_scenario(sid))
            else:
                self.buttons[f"scen_{i}"].set_rect(r_sc)

        r_rnd = (sx + 4 * (scen_w + 6), scen_y, scen_w, scen_h)
        if "scen_rnd" not in self.buttons:
            self.buttons["scen_rnd"] = UIButton(r_rnd, "Rnd", callback=self._random_scenario)
        else:
            self.buttons["scen_rnd"].set_rect(r_rnd)

        # Row 3: Mode Toggle (AdaptNav vs Traditional A*)
        mode_y = scen_y + scen_h + int(8 * us)
        mode_h = int(28 * us)
        mode_w = (sw - 8) // 2

        r_adapt = (sx, mode_y, mode_w, mode_h)
        r_trad = (sx + mode_w + 8, mode_y, mode_w, mode_h)

        if "mode_adapt" not in self.buttons:
            self.buttons["mode_adapt"] = UIButton(r_adapt, "AdaptNav (ML)", callback=lambda: self.planner.set_mode(NavigationMode.ADAPTNAV))
            self.buttons["mode_trad"] = UIButton(r_trad, "Traditional A*", callback=lambda: self.planner.set_mode(NavigationMode.TRADITIONAL_ASTAR))
        else:
            self.buttons["mode_adapt"].set_rect(r_adapt)
            self.buttons["mode_trad"].set_rect(r_trad)

        # Row 4: ML Model Pickers (RandomForest, Ridge, LSTM)
        model_y = mode_y + mode_h + int(8 * us)
        m_h = int(26 * us)
        m_w = (sw - 16) // 3

        r_rf = (sx, model_y, m_w, m_h)
        r_ridge = (sx + m_w + 8, model_y, m_w, m_h)
        r_lstm = (sx + 2 * (m_w + 8), model_y, m_w, m_h)

        if "model_rf" not in self.buttons:
            self.buttons["model_rf"] = UIButton(r_rf, "RandomForest", callback=lambda: self.planner.predictor_bridge.predictor.set_model_type(ModelType.RANDOM_FOREST))
            self.buttons["model_ridge"] = UIButton(r_ridge, "Ridge Reg", callback=lambda: self.planner.predictor_bridge.predictor.set_model_type(ModelType.RIDGE))
            self.buttons["model_lstm"] = UIButton(r_lstm, "LSTM Net", callback=lambda: self.planner.predictor_bridge.predictor.set_model_type(ModelType.LSTM))
        else:
            self.buttons["model_rf"].set_rect(r_rf)
            self.buttons["model_ridge"].set_rect(r_ridge)
            self.buttons["model_lstm"].set_rect(r_lstm)

        # Telemetry and ML Panels dynamic rects
        self.tel_panel_y = model_y + m_h + int(10 * us)
        self.tel_panel_h = int(140 * us)

        self.ml_panel_y = self.tel_panel_y + self.tel_panel_h + int(10 * us)
        self.ml_panel_h = int(112 * us)

        # Sliders
        sl_h = int(30 * us)
        s1_y = self.ml_panel_y + self.ml_panel_h + int(10 * us)
        s2_y = s1_y + sl_h + int(6 * us)

        r_s1 = (sx, s1_y, sw, sl_h)
        r_s2 = (sx, s2_y, sw, sl_h)

        if "robot_speed" not in self.sliders:
            self.sliders["robot_speed"] = UISlider(
                r_s1, "Robot Max Speed", min_val=40.0, max_val=140.0,
                init_val=self.env.robot.max_speed, val_format="{:.0f} px/s",
                on_change=lambda val: setattr(self.env.robot, "max_speed", val)
            )
            self.sliders["obs_speed"] = UISlider(
                r_s2, "Obstacle Speed Multiplier", min_val=0.4, max_val=2.2,
                init_val=1.0, val_format="{:.1f}x",
                on_change=self._update_obstacle_speeds
            )
        else:
            self.sliders["robot_speed"].set_rect(r_s1)
            self.sliders["obs_speed"].set_rect(r_s2)

        # Bottom Actions: Train Model & Benchmark
        act_y = s2_y + sl_h + int(10 * us)
        act_h = int(32 * us)
        act_w = (sw - 8) // 2

        r_train = (sx, act_y, act_w, act_h)
        r_bench = (sx + act_w + 8, act_y, act_w, act_h)

        if "train_ml" not in self.buttons:
            self.buttons["train_ml"] = UIButton(
                r_train, "Train ML Model", callback=self._handle_train_click,
                bg_color=(45, 60, 90), active_color=(60, 110, 190)
            )
            self.buttons["benchmark"] = UIButton(
                r_bench, "📊 Benchmark UI", callback=self._handle_benchmark_click,
                bg_color=(75, 45, 95), active_color=(140, 60, 180)
            )
        else:
            self.buttons["train_ml"].set_rect(r_train)
            self.buttons["benchmark"].set_rect(r_bench)

    def _toggle_pause(self):
        self.env.is_paused = not self.env.is_paused
        self.buttons["start_pause"].text = "Pause" if not self.env.is_paused else "Start"
        self.buttons["start_pause"].is_active = not self.env.is_paused

    def _reset_sim(self):
        self.env.reset()
        self.planner.plan_initial_path(self.env)
        self.env.is_paused = True
        self.buttons["start_pause"].text = "Start"
        self.buttons["start_pause"].is_active = False

    def _manual_replan(self):
        self.planner.planner.plan_continuous(
            occupancy_grid=self.env.occupancy_grid,
            start_pixel=self.env.robot.position,
            goal_pixel=self.env.goal_pos,
            smooth=True
        )

    def _handle_fullscreen_click(self):
        if self.on_toggle_fullscreen:
            self.on_toggle_fullscreen()

    def _select_scenario(self, scenario_id: int):
        self.env.load_scenario(scenario_id)
        self.planner.plan_initial_path(self.env)
        self.env.is_paused = True
        self.buttons["start_pause"].text = "Start"
        self.buttons["start_pause"].is_active = False

    def _random_scenario(self):
        self.env.generate_random_environment()
        self.planner.plan_initial_path(self.env)
        self.env.is_paused = True
        self.buttons["start_pause"].text = "Start"
        self.buttons["start_pause"].is_active = False

    def _update_obstacle_speeds(self, multiplier: float):
        for obs in self.env.dynamic_obstacles:
            current_mag = math.hypot(obs.vx, obs.vy)
            if current_mag > 0:
                target_mag = obs.base_speed * multiplier
                obs.vx = (obs.vx / current_mag) * target_mag
                obs.vy = (obs.vy / current_mag) * target_mag

    def _handle_train_click(self):
        if self.on_train_request:
            self.on_train_request()

    def _handle_benchmark_click(self):
        # Open benchmark view and trigger benchmark execution
        self.show_benchmark_view()
        if self.on_benchmark_request:
            self.on_benchmark_request()

    def handle_event(self, event: pygame.event.Event):
        """Pass input events to buttons, sliders, and active view."""
        # Top view tabs and sidebar controls
        for btn in self.buttons.values():
            btn.handle_event(event)

        for slider in self.sliders.values():
            slider.handle_event(event)

        # Delegate to benchmark view if currently active
        if self.active_view == "BENCHMARK":
            self.benchmark_view.handle_event(event)

    def update_button_states(self):
        """Update toggle visual states."""
        # Active primary view tab
        if "view_sim" in self.buttons:
            self.buttons["view_sim"].is_active = (self.active_view == "SIMULATION")
            self.buttons["view_bench"].is_active = (self.active_view == "BENCHMARK")

        # Scenarios
        for i in range(1, 5):
            if f"scen_{i}" in self.buttons:
                self.buttons[f"scen_{i}"].is_active = (self.env.current_scenario_id == i)
        if "scen_rnd" in self.buttons:
            self.buttons["scen_rnd"].is_active = (self.env.current_scenario_id == 0)

        # Mode
        if "mode_adapt" in self.buttons and "mode_trad" in self.buttons:
            self.buttons["mode_adapt"].is_active = (self.planner.mode == NavigationMode.ADAPTNAV)
            self.buttons["mode_trad"].is_active = (self.planner.mode == NavigationMode.TRADITIONAL_ASTAR)

        # ML Model
        active_m = self.planner.predictor_bridge.predictor.active_model_type
        if "model_rf" in self.buttons:
            self.buttons["model_rf"].is_active = (active_m == ModelType.RANDOM_FOREST)
            self.buttons["model_ridge"].is_active = (active_m == ModelType.RIDGE)
            self.buttons["model_lstm"].is_active = (active_m == ModelType.LSTM)

        if "fullscreen" in self.buttons:
            self.buttons["fullscreen"].is_active = self.is_fullscreen
            self.buttons["fullscreen"].text = "Windowed" if self.is_fullscreen else "Fullscreen"

    def draw(self, surface: pygame.Surface, anim_time: float):
        """Render complete application frame with responsive high-DPI scaling."""
        surface.fill((14, 17, 24))

        if self.font_title is None:
            self.setup_fonts()

        self.update_button_states()

        # Draw top view navigation tabs
        if "view_sim" in self.buttons and "view_bench" in self.buttons:
            self.buttons["view_sim"].draw(surface, self.font_regular)
            self.buttons["view_bench"].draw(surface, self.font_regular)

        # =====================================================================
        # 1. RENDER MAIN VIEWPORT CONTENT (SIMULATION OR BENCHMARK)
        # =====================================================================
        if self.active_view == "BENCHMARK":
            # Draw in-UI benchmark analytics dashboard
            fonts_dict = self.get_fonts_dict()
            self.benchmark_view.draw(surface, fonts_dict, anim_time)

        else:
            # Draw high-resolution simulation canvas
            sim_surf = surface.subsurface(self.sim_rect)
            scale = self.sim_scale

            self.renderer.draw_grid(sim_surf, self.env.cols, self.env.rows, scale=scale)
            self.renderer.draw_dynamic_cost_field(sim_surf, self.planner.dynamic_cost_field, scale=scale)
            self.renderer.draw_static_obstacles(sim_surf, self.env.static_obstacles, scale=scale)
            self.renderer.draw_goal(sim_surf, self.env.goal_pos, anim_time, scale=scale)
            self.renderer.draw_planned_path(sim_surf, self.env.robot.planned_path, self.env.robot.current_waypoint_idx, scale=scale)

            # Draw predicted future trajectories (ML)
            if self.planner.mode == NavigationMode.ADAPTNAV:
                obs_map = {obs.id: obs for obs in self.env.dynamic_obstacles}
                self.renderer.draw_predicted_trajectories(sim_surf, self.planner.active_predicted_trajectories, obs_map, scale=scale)

            self.renderer.draw_dynamic_obstacles(sim_surf, self.env.dynamic_obstacles, self.font_small, scale=scale)
            self.renderer.draw_robot(sim_surf, self.env.robot, anim_time, scale=scale)

            # High-DPI border around viewport
            pygame.draw.rect(surface, (50, 62, 85), self.sim_rect, width=max(1, int(2 * scale)), border_radius=4)

            # Bottom Status Bar info below simulation canvas
            us = self.ui_scale
            bottom_y = self.sim_rect.bottom + max(4, int(8 * us))
            bot_txt = (
                f"Sim Time: {self.env.simulation_time:.1f}s | "
                f"Obstacles Tracked: {len(self.env.dynamic_obstacles)} | "
                f"Path Traveled: {self.env.robot.distance_traveled:.1f}px | "
                f"Replans: {self.env.robot.replan_count} | Collisions: {self.env.robot.collision_count} | "
                f"Viewport: {self.sim_rect.width}x{self.sim_rect.height} (Scale: {scale:.2f}x)"
            )
            b_surf = self.font_small.render(bot_txt, True, (140, 155, 180))
            surface.blit(b_surf, (self.sim_rect.x, bottom_y))

        # =====================================================================
        # 2. RENDER TELEMETRY AND CONTROL SIDEBAR
        # =====================================================================
        sx = self.side_x
        sw = self.side_w
        us = self.ui_scale

        # Title Card
        title_surf = self.font_title.render("AdaptNav: AI Robot Navigation", True, (240, 245, 255))
        sub_surf = self.font_sub.render("Machine Learning-Based Adaptive Collision Avoidance", True, (135, 150, 175))
        surface.blit(title_surf, (sx, int(14 * us)))
        surface.blit(sub_surf, (sx, int(38 * us)))

        # Status Pill Badge
        status_str = self.env.robot.state.value
        badge_w = int(145 * us)
        badge_h = int(26 * us)
        UIBadge.draw(surface, (sx, int(62 * us), badge_w, badge_h), f"STATUS: {status_str}", self.font_bold, status=status_str)

        # Telemetry Quick Tag & Screen Mode tag
        mode_name = "AdaptNav (ML)" if self.planner.mode == NavigationMode.ADAPTNAV else "Traditional A*"
        mode_lbl = self.font_small.render(f"Mode: {mode_name} | Key: F11 / B", True, (160, 175, 200))
        surface.blit(mode_lbl, (sx + badge_w + 12, int(67 * us)))

        # Buttons (Sidebar buttons except top switcher tabs)
        for name, btn in self.buttons.items():
            if name not in ("view_sim", "view_bench"):
                btn.draw(surface, self.font_regular)

        # Section Divider: Telemetry Dashboard
        self._draw_telemetry_panel(surface, sx, self.tel_panel_y, sw, self.tel_panel_h)

        # Section Divider: ML Diagnostics & Error Sparkline
        self._draw_ml_panel(surface, sx, self.ml_panel_y, sw, self.ml_panel_h)

        # Sliders
        for slider in self.sliders.values():
            slider.draw(surface, self.font_regular)

    def _draw_telemetry_panel(self, surface: pygame.Surface, x: int, y: int, w: int, h: int):
        """Draw live kinematics and safety telemetry table."""
        pygame.draw.rect(surface, (22, 27, 38), (x, y, w, h), border_radius=6)
        pygame.draw.rect(surface, (40, 50, 70), (x, y, w, h), width=1, border_radius=6)

        hdr = self.font_bold.render("ROBOT TELEMETRY & KINEMATICS", True, (180, 200, 230))
        surface.blit(hdr, (x + 10, y + 6))

        rx, ry = self.env.robot.x, self.env.robot.y
        gx, gy = self.env.goal_pos
        spd = self.env.robot.current_speed
        min_clear = self.env.robot.min_obstacle_distance
        clear_str = f"{min_clear:.1f} px" if min_clear != float('inf') else "N/A"
        ttc = self.planner.last_ttc
        ttc_str = f"{ttc:.2f} s" if ttc != float('inf') else "None (Safe)"

        col1_x = x + 12
        col2_x = x + w // 2 + 5
        line_h = max(16, int(20 * self.ui_scale))
        cur_y = y + int(28 * self.ui_scale)

        items_col1 = [
            f"Robot Pos: ({rx:.1f}, {ry:.1f})",
            f"Goal Pos:  ({gx:.1f}, {gy:.1f})",
            f"Speed:     {spd:.1f} px/s",
            f"Heading:   {self.env.robot.heading_deg:.1f}°",
            f"Traveled:  {self.env.robot.distance_traveled:.1f} px"
        ]

        items_col2 = [
            f"Min Clear: {clear_str}",
            f"TTC:       {ttc_str}",
            f"Replans:   {self.env.robot.replan_count}",
            f"Contacts:  {self.env.robot.collision_count}",
            f"Nav Time:  {self.env.robot.navigation_time:.1f} s"
        ]

        for i, (txt1, txt2) in enumerate(zip(items_col1, items_col2)):
            t1 = self.font_regular.render(txt1, True, (200, 215, 235))
            t2 = self.font_regular.render(txt2, True, (200, 215, 235))
            surface.blit(t1, (col1_x, cur_y + i * line_h))
            surface.blit(t2, (col2_x, cur_y + i * line_h))

    def _draw_ml_panel(self, surface: pygame.Surface, x: int, y: int, w: int, h: int):
        """Draw real-time ML predictor performance stats and error sparkline."""
        pygame.draw.rect(surface, (22, 27, 38), (x, y, w, h), border_radius=6)
        pygame.draw.rect(surface, (40, 50, 70), (x, y, w, h), width=1, border_radius=6)

        hdr = self.font_bold.render("MACHINE LEARNING DIAGNOSTICS", True, (245, 205, 90))
        surface.blit(hdr, (x + 10, y + 6))

        pred = self.planner.predictor_bridge.predictor
        metrics = pred.get_error_metrics()

        active_str = pred.active_model_type.value
        m_txt = (
            f"Model: {active_str} | Ready: {'YES' if pred.is_model_ready() else 'NO (Linear Fallback)'}\n"
            f"Instant MAE: {metrics['instant_mae']} px | Cumulative MAE: {metrics['cumulative_mae']} px\n"
            f"Instant RMSE: {metrics['instant_rmse']} px | Evaluated: {metrics['samples_evaluated']} samples"
        )

        lines = m_txt.split("\n")
        line_spacing = max(15, int(18 * self.ui_scale))
        for i, line in enumerate(lines):
            l_surf = self.font_regular.render(line, True, (220, 225, 235))
            surface.blit(l_surf, (x + 12, y + int(26 * self.ui_scale) + i * line_spacing))

        # Real-time mini sparkline of recent prediction errors
        recent_errs = list(pred.recent_errors)
        if len(recent_errs) >= 4:
            spark_w = max(80, int(100 * self.ui_scale))
            spark_h = max(35, int(45 * self.ui_scale))
            spark_x = x + w - spark_w - 12
            spark_y = y + int(28 * self.ui_scale)

            pygame.draw.rect(surface, (16, 20, 28), (spark_x, spark_y, spark_w, spark_h), border_radius=3)
            pygame.draw.rect(surface, (45, 55, 75), (spark_x, spark_y, spark_w, spark_h), width=1, border_radius=3)

            slice_errs = recent_errs[-30:]
            max_e = max(20.0, max(slice_errs))
            pts = []
            for idx, err in enumerate(slice_errs):
                px = spark_x + int((idx / (len(slice_errs) - 1)) * (spark_w - 4)) + 2
                py = spark_y + spark_h - int((min(max_e, err) / max_e) * (spark_h - 4)) - 2
                pts.append((px, py))

            if len(pts) >= 2:
                pygame.draw.lines(surface, (255, 210, 60), False, pts, 1)

            spark_lbl = self.font_small.render("Error Trail", True, (130, 140, 160))
            surface.blit(spark_lbl, (spark_x, spark_y + spark_h + 2))
