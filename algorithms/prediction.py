"""
Trajectory Prediction Bridge for AdaptNav.
Connects dynamic obstacle kinematic buffers with the machine learning inference models.
"""

from typing import List, Dict, Tuple, Any
from simulation.obstacles import DynamicObstacle
from machine_learning.predictor import TrajectoryPredictor, ModelType


class TrajectoryPredictorBridge:
    """
    Manages multi-obstacle batch trajectory predictions and online error tracking.
    """

    def __init__(self, predictor: TrajectoryPredictor):
        self.predictor = predictor

    def predict_all(
        self,
        obstacles: List[DynamicObstacle],
        current_time: float
    ) -> Dict[int, List[Tuple[float, float]]]:
        """
        Generate ML forecasted trajectories for all detected obstacles.

        Returns:
            Dictionary mapping obstacle_id -> list of predicted (x, y) coordinates.
        """
        predicted_trajectories: Dict[int, List[Tuple[float, float]]] = {}

        for obs in obstacles:
            # 1. Register actual position for online error calculation against past predictions
            self.predictor.register_actual_position(obs.id, obs.position, current_time)

            # 2. Extract recent kinematic history
            hist = obs.get_recent_history(n_records=self.predictor.history_steps)

            # 3. Generate ML prediction
            preds = self.predictor.predict(
                obstacle_id=obs.id,
                history_records=hist,
                current_time=current_time
            )
            predicted_trajectories[obs.id] = preds

        return predicted_trajectories

    def get_metrics(self) -> Dict[str, Any]:
        """Retrieve real-time online ML evaluation error metrics."""
        return self.predictor.get_error_metrics()
