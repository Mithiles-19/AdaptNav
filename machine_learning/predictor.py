"""
Supervised Trajectory Predictor for AdaptNav.
Encapsulates Random Forest Regressor, Ridge Regression, and PyTorch LSTM models
with real-time online validation and error metrics tracking (MAE, RMSE).
"""

import os
import math
from collections import deque
from enum import Enum
from typing import Tuple, List, Dict, Optional, Any
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor

from .dataset_generator import ObstacleDatasetGenerator
from .lstm_model import LSTMPredictorWrapper


class ModelType(Enum):
    RANDOM_FOREST = "Random Forest Regressor"
    RIDGE = "Ridge Linear Regression"
    LSTM = "LSTM Neural Network"


class TrajectoryPredictor:
    """
    Unified predictor interface managing active model inference,
    real-time actual-vs-predicted comparison, and error tracking.
    """

    def __init__(
        self,
        models_dir: str = "models",
        history_steps: int = 5,
        forecast_steps: int = 5,
        dt: float = 0.15
    ):
        self.models_dir = models_dir
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.dt = dt

        self.dataset_gen = ObstacleDatasetGenerator(
            history_steps=history_steps,
            forecast_steps=forecast_steps,
            dt=dt
        )

        # Predictor instances
        self.rf_model: Optional[MultiOutputRegressor] = None
        self.ridge_model: Optional[MultiOutputRegressor] = None
        self.lstm_wrapper = LSTMPredictorWrapper(
            history_steps=history_steps,
            forecast_steps=forecast_steps
        )

        # Active algorithm selection
        self.active_model_type = ModelType.RANDOM_FOREST

        # Online prediction verification buffer
        # Map: obstacle_id -> list of {"eval_time": t, "pred_coord": (x, y)}
        self.pending_evaluations: Dict[int, List[Dict[str, Any]]] = {}

        # Error history tracking
        self.recent_errors: deque = deque(maxlen=200)
        self.cumulative_mae: float = 0.0
        self.cumulative_rmse: float = 0.0
        self.total_evaluations_count: int = 0

        # Try to load existing pretrained models if available
        self.load_models()

    def set_model_type(self, model_type: ModelType):
        """Switch active ML model algorithm."""
        self.active_model_type = model_type

    def is_model_ready(self) -> bool:
        """Check if active model has trained weights."""
        if self.active_model_type == ModelType.RANDOM_FOREST:
            return self.rf_model is not None
        elif self.active_model_type == ModelType.RIDGE:
            return self.ridge_model is not None
        elif self.active_model_type == ModelType.LSTM:
            return self.lstm_wrapper.is_trained
        return False

    def predict(
        self,
        obstacle_id: int,
        history_records: List[Tuple[float, float, float, float]],
        current_time: float = 0.0
    ) -> List[Tuple[float, float]]:
        """
        Predict future [(x1, y1), ..., (xK, yK)] positions for a dynamic obstacle.
        Also queues the prediction for online ground-truth verification.
        """
        if len(history_records) < self.history_steps:
            # Pad with earliest available record if history buffer is warming up
            padding = [history_records[0]] * (self.history_steps - len(history_records))
            history_records = padding + list(history_records)

        hist_slice = history_records[-self.history_steps:]
        predictions: List[Tuple[float, float]] = []

        if self.active_model_type == ModelType.LSTM and self.lstm_wrapper.is_trained:
            predictions = self.lstm_wrapper.predict(hist_slice)

        elif self.active_model_type == ModelType.RANDOM_FOREST and self.rf_model is not None:
            feat = self.dataset_gen.extract_features(hist_slice).reshape(1, -1)
            raw_out = self.rf_model.predict(feat)[0]
            for i in range(self.forecast_steps):
                predictions.append((float(raw_out[2 * i]), float(raw_out[2 * i + 1])))

        elif self.active_model_type == ModelType.RIDGE and self.ridge_model is not None:
            feat = self.dataset_gen.extract_features(hist_slice).reshape(1, -1)
            raw_out = self.ridge_model.predict(feat)[0]
            for i in range(self.forecast_steps):
                predictions.append((float(raw_out[2 * i]), float(raw_out[2 * i + 1])))

        else:
            # Kinematic constant-velocity fallback if models not yet trained
            cx, cy, cvx, cvy = hist_slice[-1]
            for i in range(self.forecast_steps):
                t_future = (i + 1) * self.dt
                predictions.append((cx + cvx * t_future, cy + cvy * t_future))

        # Enqueue for online verification against future actual position
        if current_time > 0 and predictions:
            if obstacle_id not in self.pending_evaluations:
                self.pending_evaluations[obstacle_id] = []

            # Store the 3rd step prediction (horizon ~0.45s) for error tracking
            eval_step = min(len(predictions) - 1, 2)
            eval_time = current_time + (eval_step + 1) * self.dt
            self.pending_evaluations[obstacle_id].append({
                "eval_time": eval_time,
                "pred_coord": predictions[eval_step]
            })

        return predictions

    def register_actual_position(self, obstacle_id: int, current_pos: Tuple[float, float], current_time: float):
        """
        Compare actual obstacle position with previously forecasted position at current_time.
        Updates real-time online MAE and RMSE metrics.
        """
        if obstacle_id not in self.pending_evaluations:
            return

        unresolved = []
        for item in self.pending_evaluations[obstacle_id]:
            # If current time is within +/- 0.05s of scheduled verification time
            if abs(current_time - item["eval_time"]) <= 0.06:
                px, py = item["pred_coord"]
                ax, ay = current_pos
                err = math.hypot(px - ax, py - ay)

                self.recent_errors.append(err)
                self.total_evaluations_count += 1
                n = self.total_evaluations_count
                self.cumulative_mae = ((n - 1) * self.cumulative_mae + err) / n
                self.cumulative_rmse = math.sqrt(((n - 1) * (self.cumulative_rmse ** 2) + (err ** 2)) / n)
            elif item["eval_time"] > current_time - 0.06:
                unresolved.append(item)

        self.pending_evaluations[obstacle_id] = unresolved

    def get_error_metrics(self) -> Dict[str, float]:
        """Return real-time online prediction error metrics."""
        recent_list = list(self.recent_errors)
        if not recent_list:
            return {
                "instant_mae": 0.0,
                "instant_rmse": 0.0,
                "cumulative_mae": round(self.cumulative_mae, 2),
                "cumulative_rmse": round(self.cumulative_rmse, 2),
                "samples_evaluated": self.total_evaluations_count
            }

        inst_mae = float(np.mean(recent_list[-20:]))
        inst_rmse = float(np.sqrt(np.mean(np.square(recent_list[-20:]))))

        return {
            "instant_mae": round(inst_mae, 2),
            "instant_rmse": round(inst_rmse, 2),
            "cumulative_mae": round(self.cumulative_mae, 2),
            "cumulative_rmse": round(self.cumulative_rmse, 2),
            "samples_evaluated": self.total_evaluations_count
        }

    def save_models(self):
        """Save all trained models to disk."""
        os.makedirs(self.models_dir, exist_ok=True)
        if self.rf_model is not None:
            joblib.dump(self.rf_model, os.path.join(self.models_dir, "random_forest.joblib"))
        if self.ridge_model is not None:
            joblib.dump(self.ridge_model, os.path.join(self.models_dir, "ridge.joblib"))
        if self.lstm_wrapper.is_trained:
            self.lstm_wrapper.save(os.path.join(self.models_dir, "lstm_model.pt"))

    def load_models(self) -> bool:
        """Load pretrained models from models_dir if present."""
        rf_path = os.path.join(self.models_dir, "random_forest.joblib")
        ridge_path = os.path.join(self.models_dir, "ridge.joblib")
        lstm_path = os.path.join(self.models_dir, "lstm_model.pt")

        loaded_any = False
        if os.path.exists(rf_path):
            try:
                self.rf_model = joblib.load(rf_path)
                loaded_any = True
            except Exception as e:
                print(f"Failed to load RF model: {e}")

        if os.path.exists(ridge_path):
            try:
                self.ridge_model = joblib.load(ridge_path)
                loaded_any = True
            except Exception as e:
                print(f"Failed to load Ridge model: {e}")

        if os.path.exists(lstm_path):
            if self.lstm_wrapper.load(lstm_path):
                loaded_any = True

        return loaded_any
