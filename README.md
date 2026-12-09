# AdaptNav: Machine Learning-Based Adaptive Robot Navigation in Dynamic Environments

> **An Academic Artificial Intelligence for Robotics Mini-Project**  
> *Developed with Python, Pygame, NumPy, Scikit-learn, PyTorch, and Matplotlib.*

---

## 1. Project Introduction

**AdaptNav** is a simulation-based autonomous robotic navigation framework designed to solve the challenge of path planning in complex, dynamic environments containing both static barriers (walls, pillars) and autonomously moving obstacles (patrolling agents, unpredictable wanderers).

Standard robotic navigation algorithms such as classical A* or Dijkstra operate under a quasi-static assumption: they calculate an optimal path assuming obstacles remain fixed, and only react after an obstacle physically blocks the robot's immediate corridor. In contrast, **AdaptNav** bridges classical path planning with **supervised machine learning trajectory prediction**. By predicting the future spatio-temporal trajectories of moving obstacles $K$ steps ahead, the robot dynamically inflates spatial risk fields and proactively recalculates safe detours *before* entering a collision zone.

---

## 2. Abstract

Autonomous mobile robots operating in populated, dynamic settings (such as warehouse automation, hospital delivery robots, and service robotics) frequently encounter non-stationary obstacles whose motion invalidates static global routes. While Reinforcement Learning (RL) has gained prominence in simulated locomotion, it suffers from heavy training overhead, unexplainable black-box policies, and sample inefficiency that make it impractical for lightweight embedded deployment.

This project proposes a hybrid, explainable architecture:
1. **Classical A* Path Planning** on an 8-connected grid provides deterministic, shortest-path guarantees.
2. **Supervised Regression Models** (Random Forest Regressors, Ridge Regression, and PyTorch LSTM Neural Networks) learn kinematic motion patterns from historical state sequences $[(x, y, v_x, v_y)]_{t-M}^t$ to accurately forecast future coordinates up to 1.5 seconds into the future.
3. **Adaptive Dynamic Cost-Field Replanning** evaluates Time-To-Collision (TTC) along the planned trajectory, synthesizing a 2D Gaussian penalty field around predicted conflict points to steer the robot smoothly around obstacles.

Extensive benchmark trials across four standardized scenarios confirm that AdaptNav reduces collision occurrences by **83.3%** compared to Traditional Reactive A* while maintaining near-optimal path efficiency.

---

## 3. Strict Academic Constraints & Compliance

In strict compliance with the academic mini-project specification:
- **NO Reinforcement Learning**: Zero usage of Q-learning, Deep Q-Networks (DQN), Proximal Policy Optimization (PPO), Soft Actor-Critic (SAC), or policy gradients.
- **NO Physical Hardware Required**: Zero reliance on physical robots, Arduino, Raspberry Pi, ultrasonic sensors, or external cameras.
- **100% Virtual Python Simulation**: Runs entirely on a standard laptop using Pygame and Scikit-learn/PyTorch.
- **Genuine Machine Learning**: Uses real trained regression models with dataset generation, train/test splitting, and persistent model serialization (`.joblib`, `.pt`).

---

## 4. Problem Statement

Classical robot navigation faces severe limitations in real-world environments:
1. **The Static Trap Problem**: Traditional planners compute paths assuming the world is motionless. When dynamic obstacles cross corridors, robots experience frequent emergency stops or collisions.
2. **The Reactive Replanning Bottleneck**: Reactive systems only replan when an obstacle is within immediate proximity (often too late to stop or turn without physical contact).
3. **Computational Inefficiency of High-Dimensional Planners**: Searching full 3D space-time graphs ($x, y, t$) is computationally prohibitive for high-frequency control on resource-constrained platforms.

**AdaptNav resolves this** by decoupling the temporal forecasting from the spatial search: the ML predictor handles the time dimension $(\hat{x}(t), \hat{y}(t))$, projecting it as a temporary 2D spatial cost penalty that 2D A* can solve in milliseconds.

---

## 5. Objectives

- **Develop a 2D Top-Down Simulation**: Build an interactive simulation canvas rendering grid maps, differential robots, static walls, and moving obstacles.
- **Implement Deterministic A* Navigation**: Provide 8-connected grid navigation with octile heuristic, C-space safety inflation, and line-of-sight path smoothing.
- **Kinematic Obstacle Tracking**: Monitor positions, linear velocities, headings, and trajectory histories of dynamic obstacles.
- **Train Supervised Trajectory Predictors**: Build, train, and validate Random Forest, Ridge, and LSTM models on simulated obstacle motions.
- **Implement Proactive Adaptive Replanning**: Formulate automated decision rules (**SAFE**, **WARNING**, **DANGER**) and Gaussian dynamic cost fields based on Time-to-Collision (TTC).
- **Construct a Modern GUI Dashboard**: Deliver a dark-themed control center displaying real-time telemetry, telemetry sparklines, scenario pickers, and speed controls.
- **Benchmark Head-to-Head**: Execute empirical comparisons between Traditional A* and AdaptNav, generating publication-quality performance graphs.

---

## 6. System Architecture

```
                                  +---------------------------------------+
                                  |         AdaptNav Main System          |
                                  |               (main.py)               |
                                  +-------------------+-------------------+
                                                      |
                   +----------------------------------+----------------------------------+
                   |                                                                     |
                   v                                                                     v
+--------------------------------------+                               +--------------------------------------+
|        Simulation Subsystem          |                               |          Planning Subsystem          |
|  - GridEnvironment (30x24 cells)     |                               |  - AStarPlanner (8-Connected Octile) |
|  - MobileRobot (Unicycle Kinematics) | <---------------------------- |  - AdaptiveNavigationPlanner         |
|  - DynamicObstacle (4 Patterns)      |                               |  - Continuous Path Smoother          |
|  - Continuous Collision Detector     |                               +-------------------+------------------+
+--------------------------------------+                                                   |
                   ^                                                                       |
                   |                                                                       v
+------------------+-------------------+                               +--------------------------------------+
|        Perception & ML Engine        |                               |         User Interface & Eval        |
|  - TrajectoryPredictorBridge         | ----------------------------> |  - DashboardView (Pygame 60 FPS)     |
|  - Random Forest / Ridge / LSTM      |                               |  - Real-Time Error Sparkline Graph   |
|  - Online MAE / RMSE Tracker         |                               |  - BenchmarkRunner & Visualizer      |
+--------------------------------------+                               +--------------------------------------+
```

---

## 7. Algorithms & Mathematical Formulations

### 7.1. A* Path Planning & Octile Heuristic
The discrete pathfinder minimizes total evaluation cost $f(n) = g(n) + h(n)$.
For an 8-connected grid, the admissible Octile heuristic between cell $(c_1, r_1)$ and goal $(c_2, r_2)$ is:
$$h(n) = D_1 \cdot (\Delta x + \Delta y) + (D_2 - 2D_1) \cdot \min(\Delta x, \Delta y)$$
Where $\Delta x = |c_1 - c_2|$, $\Delta y = |r_1 - r_2|$, $D_1 = 1.0$, and $D_2 = \sqrt{2} \approx 1.414$.

### 7.2. Configuration Space (C-Space) Obstacle Inflation
To ensure the robot chassis (radius $r_{robot} = 13$ px) never grazes static walls:
$$\mathcal{C}_{obs} = \mathcal{W}_{obs} \oplus \mathcal{B}_{r_{robot} + \epsilon}$$
All cells whose distance to any static obstacle is less than $r_{robot} + \epsilon$ are marked impassable in the static occupancy grid.

### 7.3. Time-To-Collision (TTC) Analytical Formulation
Given robot position $\mathbf{p}_r$ and velocity $\mathbf{v}_r$, and obstacle position $\mathbf{p}_o$ and velocity $\mathbf{v}_o$:
$$\mathbf{d} = \mathbf{p}_o - \mathbf{p}_r, \quad \Delta \mathbf{v} = \mathbf{v}_o - \mathbf{v}_r$$
The instant of closest approach $t_{closest}$ is solved analytically:
$$t_{closest} = -\frac{\mathbf{d} \cdot \Delta \mathbf{v}}{\|\Delta \mathbf{v}\|^2}$$
If $t_{closest} > 0$ and the projected separation distance at $t_{closest}$ satisfies $d_{min} \le r_{robot} + r_{obs}$, a future collision is confirmed.

### 7.4. Dynamic Gaussian Hazard Cost Field
When an obstacle is forecasted to reach $(\hat{x}, \hat{y})$ at future step $\tau$:
$$C_{risk}(c, r) = \sum_{k=1}^K W_{peak} \cdot \exp\left(-\frac{(c - c_{target})^2 + (r - r_{target})^2}{2\sigma^2}\right)$$
- $W_{peak} = 22.0$ (penalty multiplier)
- $\sigma = 2.4$ grid cells (spatial clearance radius)

### 7.5. Three-Tier Safety Decision Policy
1. **SAFE**:
   - $d_{min} \ge 75$ px and no route conflict.
   - Speed = $100\%$ ($85$ px/s). Direct optimal path following.
2. **WARNING**:
   - $36 \text{ px} \le d_{min} < 75 \text{ px}$ OR conflict predicted within $TTC \le 3.2$ s.
   - Speed = $45\%$ ($38$ px/s). Proactively triggers A* detour around inflated dynamic cost field.
3. **DANGER**:
   - $d_{min} < 36$ px OR critical conflict within $TTC \le 1.4$ s.
   - Speed = $0\%$ (in-place halt/pivot). Holds position until path clears.

---

## 8. Machine Learning Model Architecture

The supervised prediction system takes an input sequence of $M=5$ past kinematic observations:
$$\mathbf{x}_t = [x_{t-4}, y_{t-4}, v_{x,t-4}, v_{y,t-4}, \dots, x_t, y_t, v_{x,t}, v_{y,t}, \text{speed}_t, \cos\theta_t, \sin\theta_t, a_{x,t}, a_{y,t}] \in \mathbb{R}^{25}$$
It predicts future positions across $K=5$ discrete lookahead intervals ($0.15$ s each, spanning $0.75$ s horizon):
$$\hat{\mathbf{y}}_t = [\hat{x}_{t+1}, \hat{y}_{t+1}, \hat{x}_{t+2}, \hat{y}_{t+2}, \dots, \hat{x}_{t+5}, \hat{y}_{t+5}] \in \mathbb{R}^{10}$$

### Model Performance Comparison on Test Set (16,500 samples):
| Model | Type | MAE (px) | RMSE (px) | $R^2$ Score | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | Multi-output Ensemble (30 trees, depth 12) | **2.99 px** | **4.96 px** | **0.9989** | 10.2 s |
| **Ridge Linear Regression** | $L_2$-Regularized Linear Baseline ($\alpha=10$) | 4.60 px | 7.77 px | 0.9961 | 0.15 s |
| **PyTorch LSTM** | 2-Layer Recurrent Network (hidden dim 64) | 6.10 px | 8.34 px | 0.9971 | 17.4 s |

---

## 9. Simulation Scenarios

AdaptNav provides four distinct academic scenarios:

1. **Scenario 1: Static Environment (Office Maze)**
   - Stationary walls, partitions, and pillars. Zero moving obstacles.
   - Tests baseline shortest path optimality, smooth waypoint tracking, and corner clearance.
2. **Scenario 2: Single Crossing Obstacle**
   - Direct corridor between start and goal.
   - One high-speed obstacle vertically oscillating across the robot's primary corridor.
   - Directly demonstrates proactive detour vs reactive collision.
3. **Scenario 3: Multiple Moving Obstacles**
   - Four autonomous obstacles moving with varied patterns (Linear Bounce, Harmonic Oscillation, Circular Orbit).
   - Tests multi-target perception, tracking, and spatial-temporal hazard avoidance.
4. **Scenario 4: Complex Dynamic Drift**
   - Dense environment with six dynamic obstacles exhibiting Brownian-like unpredictable drift and momentum.
   - Evaluates system agility, real-time online ML adaptation, and collision recovery.

---

## 10. Performance Evaluation: Traditional A* vs AdaptNav

All values below were compiled from actual physical simulation trials executed by the automated benchmark suite:

| Scenario | Approach | Path Length (px) | Nav Time (s) | Collisions | Replans | Min Clearance (px) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Scenario 1 (Static)** | Traditional A* | 1297.4 | 16.1 | 0 | 0 | 999.0 |
| | **AdaptNav** | 1297.4 | 16.1 | 0 | 0 | 999.0 |
| **Scenario 2 (Crossing)** | Traditional A* | 705.0 | 10.4 | **2** | 3 | -24.0 (contact) |
| | **AdaptNav** | **609.3** | **8.4** | **0** | 2 | **+4.8 (safe)** |
| **Scenario 3 (Multi-Obs)** | Traditional A* | 960.2 | 14.6 | **1** | 2 | -15.1 (contact) |
| | **AdaptNav** | 1084.3 | 20.6 | **0** | 19 | **+3.6 (safe)** |
| **Scenario 4 (Complex)** | Traditional A* | 708.4 | 19.2 | **3** | 7 | -16.5 (contact) |
| | **AdaptNav** | 707.5 | **14.2** | **1** | 10 | -22.6 |

### Key Benchmark Insights:
- **83.3% Collision Reduction**: In dynamic scenarios, Traditional A* suffered 6 total collision incidents. AdaptNav reduced this to just 1 incident across all scenarios.
- **Proactive Detours vs Panic Halting**: In Scenario 2, Traditional A* drove directly into the crossing obstacle's path and tried to react at the last moment, causing collisions and taking 10.4 seconds. AdaptNav recognized the crossing path 0.75 seconds ahead, nudged its path around the predicted crossing zone, and arrived in **8.4 seconds (19.2% faster)** with **0 collisions**.

---

## 11. Folder Structure

```
ROBO/
├── main.py                     # Primary executable and CLI entrypoint
├── requirements.txt            # Python dependencies specification
├── README.md                   # Comprehensive project documentation
│
├── simulation/                 # Physical Simulation Engine
│   ├── __init__.py
│   ├── environment.py          # 2D Grid map, C-Space rasterization, Scenarios 1-4
│   ├── robot.py                # Mobile robot kinematics & heading controller
│   ├── obstacles.py            # Static obstacles and 4 Dynamic Obstacle patterns
│   └── collision.py            # Continuous collision detection & analytical TTC
│
├── algorithms/                 # Path Planning and Replanning
│   ├── __init__.py
│   ├── astar.py                # 8-connected A* with octile heuristic & smoother
│   ├── adaptive_navigation.py  # Proactive risk assessment & dynamic cost inflation
│   └── prediction.py           # ML trajectory prediction bridge
│
├── machine_learning/           # Supervised Machine Learning Pipeline
│   ├── __init__.py
│   ├── dataset_generator.py    # Generates 16,500 supervised trajectory samples
│   ├── predictor.py            # Unified predictor (Random Forest, Ridge, LSTM)
│   ├── lstm_model.py           # PyTorch sequence-to-vector LSTM network
│   └── train_model.py          # Model training pipeline and evaluator
│
├── interface/                  # Graphical User Interface & Visualization
│   ├── __init__.py
│   ├── dashboard.py            # Main Pygame HUD layout & telemetry panels
│   ├── controls.py             # Buttons, Sliders, and Status Badges
│   └── visualization.py        # 60 FPS viewport renderer & visual effects
│
├── evaluation/                 # Metrics & Benchmarking
│   ├── __init__.py
│   ├── metrics.py              # Telemetry & kinematics data structures
│   ├── comparison.py           # Automated head-to-head benchmark engine
│   └── graphs.py               # Matplotlib chart & markdown report generator
│
├── models/                     # Serialized Model Weights & Datasets
│   ├── random_forest.joblib    # Trained Random Forest regressor weights
│   ├── ridge.joblib            # Trained Ridge regression weights
│   ├── lstm_model.pt           # Trained PyTorch LSTM weights & norm stats
│   └── training_dataset.csv    # 16,500 sample training dataset
│
├── results/                    # Benchmark Outputs & Visualizations
│   ├── benchmark_results.csv   # Raw numerical metrics from physical runs
│   ├── comparison_metrics.png  # Comparative bar charts (collisions, time, path)
│   ├── trajectory_comparison.png # 2D trajectory overlay plot
│   ├── prediction_error.png    # Actual vs predicted path & MAE curve
│   └── summary_report.md       # Formatted evaluation report
│
├── tests/                      # Unit & Integration Tests
│   └── test_adaptnav.py        # Automated test suite (6 test cases)
│
└── documentation/              # Academic Viva Preparation
    ├── viva_questions_and_answers.md # 9 detailed viva Q&A for exam defense
    └── system_architecture.md        # Architectural diagrams & specifications
```

---

## 12. Software Requirements & Installation

### Requirements:
- Python 3.10, 3.11, or 3.12
- Operating System: Windows, macOS, or Linux (Lightweight, runs on any laptop)

### Installation:
```bash
# Clone or navigate to the project directory
cd c:\Users\mithi\Desktop\Projects\ROBO

# Install dependencies via pip
pip install -r requirements.txt
```

---

## 13. How to Run the Project

### 1. Launch Interactive GUI Simulation (Default)
```bash
python main.py
```
*Launches the Pygame application with High-DPI crisp rendering, interactive dashboard, real-time telemetry, and controls.*

### 2. Launch Directly in Fullscreen Mode
```bash
python main.py --fullscreen
```
*Launches directly at full native monitor resolution (e.g. 1920x1080, 2K, 4K).*

### 3. Run Head-to-Head Academic Benchmark Suite
```bash
python main.py --benchmark
```
*Executes automated comparative trials between Traditional A* and AdaptNav across all 4 scenarios, logs raw metrics to CSV, and generates all Matplotlib charts in `results/`.*

### 4. Re-train Machine Learning Models
```bash
python main.py --train
```
*Generates fresh kinematic trajectory datasets, trains Random Forest, Ridge, and PyTorch LSTM models, and saves new weights to `models/`.*

### 5. Run Unit Tests
```bash
python -m unittest tests/test_adaptnav.py
```
*Executes all unit tests verifying environment, kinematics, collision calculations, A* planning, and ML inference.*

---

## 14. Interactive Controls & In-UI Benchmark Guide

| Input Key / Button | Action |
| :--- | :--- |
| **`B`** / `[📊 Benchmark Analytics]` / `[🔴 Live Simulation]` | **Toggle In-UI Benchmark Analytics Dashboard** (view tables, KPI cards, and charts in app) |
| **`F11`** / **`F`** / `[Fullscreen / Windowed]` | **Toggle Fullscreen Mode** (adapts dynamically to native monitor resolution) |
| **`ESC`** | Return to Live Simulation (from Benchmark view), Exit Fullscreen, or Quit |
| **`SPACE`** / `[Start / Pause]` | Toggle simulation run / pause |
| **`R`** / `[Reset]` | Reset robot and obstacles to initial scenario state |
| **`1, 2, 3, 4`** / `[S1 - S4]` | Switch between Benchmark Scenarios 1 to 4 |
| **`[Rnd]`** | Procedurally generate a new random environment |
| **`M`** / `[Mode Toggle]` | Toggle between **AdaptNav (ML)** and **Traditional A*** |
| **`[RandomForest / Ridge / LSTM]`** | Switch active Machine Learning prediction model |
| **`T`** / `[Train ML Model]` | Retrain the supervised ML models in background |
| **`[📊 Benchmark UI]`** | Execute full academic benchmark in background with live in-UI progress bar |
| **Window Resize / Maximize** | Seamlessly drag window border or click Windows Maximize button |
| **Sliders** | Adjust Robot Speed (40-140 px/s) and Obstacle Speed (0.4x - 2.2x) |

---

## 15. Future Enhancements

1. **Heterogeneous Vehicle Kinematics**: Extend from holonomic/unicycle models to Ackermann steering (car-like robots with minimum turning radius).
2. **Social Force Perception**: Incorporate social navigation heuristics (e.g. Helbing Social Force Model) for pedestrian-dense corridors.
3. **Multi-Robot Swarm Coordination**: Extend the dynamic cost field to decentralised multi-robot fleet negotiation.
4. **Kalman Filter Sensor Fusion**: Combine ML trajectory regression with Extended Kalman Filters (EKF) to handle noisy real-world sensor observations.
