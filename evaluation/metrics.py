"""
Metrics Data Structures for AdaptNav Performance Evaluation.
Stores detailed run logs, kinematics summaries, and ML prediction fidelity stats.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional


@dataclass
class NavigationRunMetrics:
    """Encapsulates all quantitative outcome metrics of a single navigation run."""
    scenario_id: int
    scenario_name: str
    approach: str                  # "Traditional A*" or "AdaptNav"
    model_type: str                # e.g., "Random Forest", "Ridge", "None"
    path_length: float = 0.0       # Total distance traveled (px)
    navigation_time: float = 0.0   # Total simulation seconds to finish
    collision_count: int = 0       # Number of contact events
    replan_count: int = 0          # Number of dynamic route recalculations
    min_clearance: float = 0.0     # Minimum recorded distance to nearest obstacle
    prediction_mae: float = 0.0    # Mean Absolute Error of ML trajectory prediction
    prediction_rmse: float = 0.0   # Root Mean Squared Error of ML trajectory prediction
    reached_goal: bool = False
    trajectory: List[Tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for CSV and JSON serialization."""
        return {
            "scenario_id": self.scenario_id,
            "scenario_name": self.scenario_name,
            "approach": self.approach,
            "model_type": self.model_type,
            "path_length": round(self.path_length, 2),
            "navigation_time": round(self.navigation_time, 2),
            "collision_count": self.collision_count,
            "replan_count": self.replan_count,
            "min_clearance": round(self.min_clearance, 2),
            "prediction_mae": round(self.prediction_mae, 2),
            "prediction_rmse": round(self.prediction_rmse, 2),
            "reached_goal": self.reached_goal
        }
