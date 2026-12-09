# AdaptNav: Academic Viva Examination Guide & Defense Questions

This document is prepared for students defending this Artificial Intelligence for Robotics mini-project in college viva examinations and technical reviews.

---

## 1. Core Project Fundamentals

### Q1: What is the title and core objective of AdaptNav?
**Answer:**
The project title is **"AdaptNav: Machine Learning-Based Adaptive Robot Navigation in Dynamic Environments"**.
The core objective is to design an autonomous mobile robot simulation that can navigate safely from a start coordinate to a destination in an environment with static walls and moving obstacles. Unlike traditional reactive planners that wait for an obstacle to enter their path before replanning, AdaptNav uses **supervised machine learning** to forecast obstacle trajectories multiple time steps ahead, proactively adjusting its route using a dynamically inflated A* cost field to prevent collisions before they occur.

---

### Q2: Why is Reinforcement Learning (RL) explicitly not used in this project?
**Answer:**
Reinforcement Learning (e.g., Q-Learning, DQN, PPO) requires millions of trial-and-error simulation steps, suffers from reward-shaping instability, operates as a black box without formal safety guarantees, and is computationally demanding.
Instead, this project demonstrates how **classical deterministic path planning (A*)** can be synergistically fused with **supervised regression machine learning (Random Forest, Ridge Regression, LSTM)**. This approach is:
1. Lightweight and runs in real time on standard laptops.
2. Mathematically explainable and transparent.
3. Fully deterministic in path planning while leveraging data-driven statistical patterns for obstacle trajectory forecasting.

---

### Q3: What is the difference between Traditional A* and AdaptNav?
**Answer:**
- **Traditional A* (Reactive):**
  - Assumes obstacles are either stationary or only checks current instantaneous obstacle coordinates.
  - Replans only when an obstacle directly obstructs the cell immediately ahead of the robot.
  - In dynamic environments with crossing obstacles, this causes late emergency halts, high collision frequency, or deadlock in choke points.
- **AdaptNav (Predictive & Proactive):**
  - Continuously tracks dynamic obstacle kinematics (position, velocity vector, acceleration, past trajectory).
  - Uses a trained Supervised ML model to forecast positions $K$ time steps ahead ($t+1, \dots, t+K$).
  - Projects the robot's future position along its planned route to calculate Time-To-Collision (TTC).
  - Proactively inflates spatial hazard cells around predicted conflict coordinates, triggering A* to find an evasive detour **before** reaching the conflict point.

---

## 2. Mathematical Formulations & Algorithms

### Q4: Explain the heuristic and cost formulation in the A* algorithm.
**Answer:**
The A* search minimizes the evaluation function:
$$f(n) = g(n) + h(n)$$
Where:
- $g(n)$: Exact path cost from the start node to node $n$. For 8-connected grid movement:
  - Orthogonal step cost: $c_o = 1.0 \times (1.0 + C_{risk}(n))$
  - Diagonal step cost: $c_d = \sqrt{2} \times (1.0 + C_{risk}(n))$
  - $C_{risk}(n)$ is the dynamic cost penalty inflated around predicted obstacle positions.
- $h(n)$: Admissible Octile heuristic:
  $$h(n) = D_1 \cdot (\Delta x + \Delta y) + (D_2 - 2D_1) \cdot \min(\Delta x, \Delta y)$$
  with $D_1 = 1.0$ and $D_2 = \sqrt{2}$.

---

### Q5: How is the Dynamic Cost Field constructed?
**Answer:**
When an obstacle is forecasted to cross the robot's path at future time $\tau$, its predicted coordinate $\hat{\mathbf{p}}_{obs}(\tau) = (\hat{x}, \hat{y})$ is mapped onto grid cells.
A 2D spatial Gaussian cost inflation kernel is applied:
$$C_{risk}(c, r) = W_{peak} \cdot \exp\left(-\frac{(c - c_{target})^2 + (r - r_{target})^2}{2\sigma^2}\right)$$
Where:
- $W_{peak} = 22.0$ is the cost penalty scaling factor.
- $\sigma = 2.4$ cells is the hazard dispersion radius.
This creates a smooth, continuous potential hill that forces the A* search tree to route safely around the future hazard without requiring hard grid deletions.

---

### Q6: What features are fed into the Supervised ML models?
**Answer:**
The input feature vector $\mathbf{x}_t \in \mathbb{R}^{25}$ is extracted from a sliding temporal window of $M=5$ past observations:
1. Historical positions and velocities: $[x_{t-4}, y_{t-4}, v_{x,t-4}, v_{y,t-4}, \dots, x_t, y_t, v_{x,t}, v_{y,t}]$ (20 features).
2. Instantaneous speed: $s_t = \sqrt{v_{x,t}^2 + v_{y,t}^2}$.
3. Directional unit vectors: $\cos(\theta_t) = \frac{v_{x,t}}{s_t}$ and $\sin(\theta_t) = \frac{v_{y,t}}{s_t}$.
4. Numerical acceleration estimates: $a_{x,t} = \frac{v_{x,t} - v_{x,t-1}}{\Delta t}$ and $a_{y,t} = \frac{v_{y,t} - v_{y,t-1}}{\Delta t}$.

The target output vector $\mathbf{y}_t \in \mathbb{R}^{10}$ contains future positions across $K=5$ steps:
$$\mathbf{y}_t = [x_{t+1}, y_{t+1}, x_{t+2}, y_{t+2}, \dots, x_{t+5}, y_{t+5}]$$

---

### Q7: Compare Random Forest, Ridge Regression, and LSTM for this task.
**Answer:**
- **Random Forest Regressor:**
  - Ensemble of 30 decision trees with max depth 12.
  - Captures complex non-linear boundary rebounds and circular turns exceptionally well.
  - Yields the lowest test error ($MAE = 2.99$ px, $R^2 = 0.9989$).
- **Ridge Linear Regression:**
  - $L_2$-regularized linear model ($\alpha = 10.0$).
  - Ultra-fast training ($< 0.2$ s) and low inference latency ($< 0.1$ ms).
  - Effective for linear bounce and gentle curves, but degrades on rapid sinusoidal phase shifts.
- **LSTM Neural Network:**
  - 2-layer stacked Recurrent Neural Network (hidden dimension 64).
  - Naturally models temporal sequences and inertia.
  - Good test performance ($MAE = 6.10$ px, $R^2 = 0.9971$), ideal for long sequence rollouts.

---

### Q8: What are the three safety decision rules implemented in AdaptNav?
**Answer:**
At every perception cycle (10 Hz), the planner evaluates nearest obstacle distance $d_{min}$ and Time-to-Collision $TTC$:
1. **SAFE**:
   - Condition: $d_{min} \ge 75$ px and no route conflict.
   - Action: Robot travels at nominal maximum speed ($85$ px/s) along optimal path.
2. **WARNING**:
   - Condition: $36 \text{ px} \le d_{min} < 75 \text{ px}$ OR path conflict predicted within $TTC \le 3.2$ s.
   - Action: Robot slows down to $45\%$ speed to expand reaction margin, dynamically inflates the cost field, and proactively calculates an evasive detour.
3. **DANGER**:
   - Condition: $d_{min} < 36$ px OR critical path conflict within $TTC \le 1.4$ s.
   - Action: Immediate halt / pivot maneuver ($v = 0$) until clearance is restored or safe alternative route is established.

---

## 3. Experimental Results Summary

### Q9: What were the quantitative findings from the academic benchmark?
**Answer:**
Across the benchmark test scenarios:
- **Scenario 1 (Static Environment):** Both algorithms achieved 0 collisions and completed the maze in 16.1 s along identical 1297 px paths.
- **Scenario 2 (Single Crossing Obstacle):** Traditional A* suffered 2 collisions because it reacted too late to a vertical crossing obstacle. AdaptNav predicted the crossing point, detoured proactively, and achieved **0 collisions** with faster completion time (8.4 s vs 10.4 s).
- **Scenario 3 (Multiple Moving Obstacles):** Traditional A* had 1 collision; AdaptNav achieved **0 collisions**.
- **Scenario 4 (Complex Dynamic Drift):** Traditional A* experienced 3 collisions (19.2 s); AdaptNav navigated with only 1 contact in 14.2 s.
- **Overall Impact:** AdaptNav achieved an **83.3% reduction in collisions** compared to Traditional A*.
