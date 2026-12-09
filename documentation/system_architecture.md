# AdaptNav: System Architecture & Technical Specification

## 1. High-Level Architecture Overview

AdaptNav is organized into five modular decoupled tiers:

```
+-------------------------------------------------------------------------+
|                              ADAPTNAV GUI                               |
|       (Pygame Viewport + Telemetry Panel + Interactive Controls)         |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                       ADAPTIVE NAVIGATION PLANNER                       |
|   (Proactive Collision Risk Assessment, Decision Rules: SAFE/WARN/DANGER)|
+-------------------+---------------------------------+-------------------+
                    |                                 |
                    v                                 v
+------------------------------------+   +--------------------------------+
|       A* GLOBAL & LOCAL PLANNER    |   |  ML TRAJECTORY PREDICTOR       |
|  - 8-Connected Discrete Grid       |   |  - Random Forest Regressor     |
|  - Dynamic Gaussian Cost Field     |   |  - Ridge Linear Regression     |
|  - Line-of-Sight Raycast Smoothing |   |  - PyTorch LSTM RNN            |
+-------------------+----------------+   +----------------+---------------+
                    |                                     |
                    v                                     v
+-------------------------------------------------------------------------+
|                        SIMULATION & PERCEPTION ENGINE                   |
|  - Continuous Unicycle Kinematics (Mobile Robot)                        |
|  - Dynamic Obstacles (Linear, Harmonic, Circular, Unpredictable)        |
|  - C-Space Obstacle Dilation & Continuous Collision Detection           |
+-------------------------------------------------------------------------+
```

---

## 2. Module Specifications

### Module 1: Simulation & Kinematics (`simulation/`)
- **`environment.py`**:
  - Grid dimensions: $30 \times 24$ cells (cell size $25 \times 25$ px $\to 750 \times 600$ px total map area).
  - C-Space boundary and obstacle dilation: expands all static obstacles by $r_{robot} + \Delta_{clearance}$.
  - Manages the 4 benchmark test scenarios + procedural map generation.
- **`robot.py`**:
  - Smooth unicycle differential drive model: position $(x, y)$, heading $\theta$, linear velocity $v$, yaw rate $\omega$.
  - Heading alignment controller: $\omega = \text{clamp}\left(\frac{\Delta \theta}{\Delta t}, -\omega_{max}, \omega_{max}\right)$.
  - In-place pivot threshold: prevents corner overshooting when turning sharply ($|\Delta \theta| > 0.95$ rad).
- **`obstacles.py`**:
  - Supports 4 motion patterns:
    1. Linear bounce off boundary walls.
    2. Harmonic sinusoidal patrol.
    3. Circular orbit patrol.
    4. Unpredictable Brownian-like inertia drift.
  - Maintains rolling observation queue of past states for ML feature extraction.
- **`collision.py`**:
  - Continuous circle-circle distance: $\|\mathbf{p}_1 - \mathbf{p}_2\| \le r_1 + r_2$.
  - Continuous circle-AABB clearance: Euclidean distance to clamped bounding box.
  - Time-To-Collision (TTC) analytical solver:
    $$t_{closest} = -\frac{(\mathbf{p}_{obs} - \mathbf{p}_{rob}) \cdot (\mathbf{v}_{obs} - \mathbf{v}_{rob})}{\|\mathbf{v}_{obs} - \mathbf{v}_{rob}\|^2}$$

---

### Module 2 & 5: Path Planning & Adaptive Replanning (`algorithms/`)
- **`astar.py`**:
  - Heuristic: Octile metric for diagonal motion.
  - Priority Queue: Min-heap of $(f, h, (c, r))$ tuples.
  - Dynamic cost field integration: $g(n) = g(p) + c(p, n) \cdot (1.0 + C_{risk}(n))$.
  - Path smoothing: Raycast line-of-sight shortcutting between distant waypoints.
- **`adaptive_navigation.py`**:
  - Mode A: Traditional A* (reactive replanning on actual path obstruction).
  - Mode B: AdaptNav (proactive predictive replanning using ML trajectory forecasting).
  - Spatial-temporal trajectory intersection evaluator.
  - Multi-variate Gaussian cost hill generation:
    $$C_{risk}(c, r) = \sum_{k=1}^K W \cdot \exp\left(-\frac{\|\mathbf{x}_{c,r} - \hat{\mathbf{p}}_{obs}(t_k)\|^2}{2\sigma^2}\right)$$

---

### Module 4: Machine Learning (`machine_learning/`)
- **`dataset_generator.py`**:
  - Simulates dynamic obstacles across diverse initial conditions.
  - Formats sliding window sequences into $(X, y)$ matrices.
- **`predictor.py`**:
  - Unified inference engine for Random Forest, Ridge, and PyTorch LSTM.
  - Online real-time ground truth verification buffer.
  - Running Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) trackers.
- **`lstm_model.py`**:
  - 2-layer LSTM sequence-to-vector network with PyTorch tensor pipeline.

---

### Module 6 & 8: Interface and Evaluation (`interface/`, `evaluation/`)
- **`dashboard.py` & `visualization.py`**:
  - Real-time dark-theme dashboard at 60 FPS.
  - Sub-pixel floating rendering, animated destination beacon, sensor radar range, and yellow ML forecast waypoints.
  - Interactive clickable controls and continuous parameter sliders.
  - Live prediction error sparkline graph.
- **`comparison.py` & `graphs.py`**:
  - Automated head-to-head benchmark runner.
  - Headless batch simulation across all 4 scenarios.
  - Automatic generation of grouped bar charts, 2D trajectory overlays, and error progression curves.
