"""
Training Pipeline for AdaptNav Trajectory Prediction Models.
Trains Random Forest, Ridge Regression, and PyTorch LSTM models on simulated
dynamic obstacle trajectories and saves weights to models/.
"""

import os
import time
from typing import Dict, Any
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
import joblib

from .dataset_generator import ObstacleDatasetGenerator
from .lstm_model import LSTMPredictorWrapper


def train_and_save_models(
    models_dir: str = "models",
    num_episodes: int = 160,
    steps_per_episode: int = 120,
    train_lstm: bool = True
) -> Dict[str, Any]:
    """
    Generate dataset, train all ML models, evaluate on test split, and persist weights.
    """
    os.makedirs(models_dir, exist_ok=True)
    csv_path = os.path.join(models_dir, "training_dataset.csv")

    print("=" * 60)
    print("AdaptNav: Generating Supervised Training Trajectories...")
    print("=" * 60)

    gen = ObstacleDatasetGenerator(history_steps=5, forecast_steps=5, dt=0.15)
    X, y = gen.generate_trajectory_samples(num_episodes=num_episodes, steps_per_episode=steps_per_episode)
    print(f"Dataset generated: {X.shape[0]} samples, {X.shape[1]} input features, {y.shape[1]} output targets.")

    # Save dataset CSV
    gen.save_dataset(csv_path, X, y)

    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results: Dict[str, Any] = {}

    # 1. Train Ridge Linear Regression
    print("\n[1/3] Training Ridge Linear Regression baseline...")
    t0 = time.time()
    ridge = MultiOutputRegressor(Ridge(alpha=10.0))
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    ridge_mae = mean_absolute_error(y_test, ridge_pred)
    ridge_rmse = root_mean_squared_error(y_test, ridge_pred)
    ridge_r2 = r2_score(y_test, ridge_pred)
    ridge_path = os.path.join(models_dir, "ridge.joblib")
    joblib.dump(ridge, ridge_path)
    t_ridge = time.time() - t0

    results["ridge"] = {
        "mae": round(float(ridge_mae), 2),
        "rmse": round(float(ridge_rmse), 2),
        "r2": round(float(ridge_r2), 4),
        "train_time_sec": round(t_ridge, 2),
        "path": ridge_path
    }
    print(f"Ridge -> MAE: {ridge_mae:.2f} px | RMSE: {ridge_rmse:.2f} px | R2: {ridge_r2:.4f} | Time: {t_ridge:.2f}s")

    # 2. Train Random Forest Regressor
    print("\n[2/3] Training Random Forest Regressor...")
    t0 = time.time()
    rf = MultiOutputRegressor(RandomForestRegressor(
        n_estimators=30,
        max_depth=12,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1
    ))
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = root_mean_squared_error(y_test, rf_pred)
    rf_r2 = r2_score(y_test, rf_pred)
    rf_path = os.path.join(models_dir, "random_forest.joblib")
    joblib.dump(rf, rf_path)
    t_rf = time.time() - t0

    results["random_forest"] = {
        "mae": round(float(rf_mae), 2),
        "rmse": round(float(rf_rmse), 2),
        "r2": round(float(rf_r2), 4),
        "train_time_sec": round(t_rf, 2),
        "path": rf_path
    }
    print(f"Random Forest -> MAE: {rf_mae:.2f} px | RMSE: {rf_rmse:.2f} px | R2: {rf_r2:.4f} | Time: {t_rf:.2f}s")

    # 3. Train PyTorch LSTM Model
    if train_lstm:
        print("\n[3/3] Training PyTorch LSTM Recurrent Network...")
        t0 = time.time()
        # Reshape sequential portion of X for LSTM: first 5 * 4 = 20 columns are (x, y, vx, vy)
        seq_features = X[:, :20].reshape(-1, 5, 4)
        seq_train, seq_test, y_seq_train, y_seq_test = train_test_split(
            seq_features, y, test_size=0.2, random_state=42
        )

        lstm_wrapper = LSTMPredictorWrapper(history_steps=5, forecast_steps=5)
        lstm_wrapper.fit(seq_train, y_seq_train, epochs=12, batch_size=64, lr=0.003)

        # Evaluate on test set
        lstm_preds = []
        for i in range(len(seq_test)):
            pred_coords = lstm_wrapper.predict(list(seq_test[i]))
            flat_pred = []
            for px, py in pred_coords:
                flat_pred.extend([px, py])
            lstm_preds.append(flat_pred)

        lstm_preds_arr = np.array(lstm_preds)
        lstm_mae = mean_absolute_error(y_seq_test, lstm_preds_arr)
        lstm_rmse = root_mean_squared_error(y_seq_test, lstm_preds_arr)
        lstm_r2 = r2_score(y_seq_test, lstm_preds_arr)
        lstm_path = os.path.join(models_dir, "lstm_model.pt")
        lstm_wrapper.save(lstm_path)
        t_lstm = time.time() - t0

        results["lstm"] = {
            "mae": round(float(lstm_mae), 2),
            "rmse": round(float(lstm_rmse), 2),
            "r2": round(float(lstm_r2), 4),
            "train_time_sec": round(t_lstm, 2),
            "path": lstm_path
        }
        print(f"LSTM -> MAE: {lstm_mae:.2f} px | RMSE: {lstm_rmse:.2f} px | R2: {lstm_r2:.4f} | Time: {t_lstm:.2f}s")

    print("\n" + "=" * 60)
    print("Model Training Successfully Completed. All Weights Saved to:", os.path.abspath(models_dir))
    print("=" * 60)
    return results


if __name__ == "__main__":
    train_and_save_models()
